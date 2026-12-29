// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <initializer_list>
#include <limits>
#include <optional>

namespace banz::core {

inline constexpr std::uint32_t kMaxRotEngines = 2u;

inline bool core_rot_layout_on() noexcept {
    const char* value = std::getenv("BANZ_CORE_ROT_LAYOUT");
    return value && value[0] == '1' && value[1] == '\0';
}

struct RotWindow {
    std::uint64_t base{}, bytes{};
};

enum class RotMemory { Hbm, Sram };
struct RotBuffer {
    RotMemory memory{};
    std::uint64_t offset{}, bytes{};
};

// Dense outermost-first extents. Transpose swaps the last two axes.
// The two layout conversions transpose C and the flattened spatial plane.
enum class RotKind { Copy, Transpose, NchwToNhwc, NhwcToNchw };
enum class RotVsEdmaChoice { Rot, DirectEdma };

struct RotJob {
    RotKind kind{};
    std::uint32_t rank{}, element_bytes{};
    std::array<std::uint64_t, 4> shape{};
    RotBuffer src{}, dst{};
    // Set only when the consumer explicitly accepts the original ordering.
    bool accept_original_layout{};
};

struct RotPolicy {
    RotWindow hbm{}, sram{};
    std::uint32_t engines{kMaxRotEngines};
    std::uint32_t first_sob{}, generation{};
    // Scheduling estimates in ticks, supplied or calibrated by the caller.
    std::uint64_t alignment{128}, tile_elements{16}, min_rot_bytes{4096};
    std::uint64_t rot_setup{64}, edma_setup{8};
    std::uint64_t rot_bytes_per_tick{128}, edma_bytes_per_tick{32};
};

struct RotCompletion {
    std::uint32_t id{}, generation{};
    constexpr bool operator==(const RotCompletion&) const = default;
};

struct RotAssignment {
    RotVsEdmaChoice choice{};
    std::optional<std::uint32_t> engine{}; // Empty for EDMA.
    RotCompletion sob{};
    std::uint64_t src_va{}, dst_va{}, bytes{}, ticks{};
    std::array<std::uint64_t, 4> output_shape{};
    constexpr bool operator==(const RotAssignment&) const = default;
};

template<std::size_t N>
struct RotPlan {
    std::array<RotAssignment, N> jobs{};
    std::array<std::uint64_t, kMaxRotEngines> load{};
    constexpr bool operator==(const RotPlan&) const = default;
};

namespace rot_detail {
using U = std::uint64_t;
inline constexpr U limit = std::numeric_limits<U>::max();

constexpr bool fits(RotWindow w) noexcept {
    return w.bytes && w.base <= limit - w.bytes;
}

constexpr bool overlap(RotWindow a, RotWindow b) noexcept {
    return a.base <= b.base ? b.base - a.base < a.bytes : a.base - b.base < b.bytes;
}

constexpr U ceil_div(U n, U d) noexcept {
    return n / d + (n % d != 0);
}

constexpr bool valid(const RotPolicy& p) noexcept {
    return p.engines && p.engines <= kMaxRotEngines && p.generation &&
           std::has_single_bit(p.alignment) && std::has_single_bit(p.tile_elements) &&
           p.min_rot_bytes && p.rot_bytes_per_tick && p.edma_bytes_per_tick &&
           fits(p.hbm) && fits(p.sram) && !overlap(p.hbm, p.sram) &&
           p.hbm.base % p.alignment == 0 && p.sram.base % p.alignment == 0;
}

constexpr std::optional<U> address(const RotPolicy& p, RotBuffer b, U bytes) noexcept {
    if (b.memory != RotMemory::Hbm && b.memory != RotMemory::Sram) return {};
    const auto w = b.memory == RotMemory::Hbm ? p.hbm : p.sram;
    if (b.bytes != bytes || b.offset % p.alignment || b.offset > w.bytes ||
        bytes > w.bytes - b.offset) return {};
    return w.base + b.offset;
}

constexpr std::optional<RotAssignment> evaluate(const RotPolicy& p, const RotJob& j) noexcept {
    if ((j.rank != 2 && j.rank != 4) || (j.rank == 2 && (j.shape[2] || j.shape[3])) ||
        (j.element_bytes != 1 && j.element_bytes != 2 && j.element_bytes != 4)) return {};
    U bytes = j.element_bytes;
    for (std::uint32_t i = 0; i < j.rank; ++i) {
        if (!j.shape[i] || j.shape[i] > limit / bytes) return {};
        bytes *= j.shape[i];
    }
    const auto src = address(p, j.src, bytes);
    const auto dst = address(p, j.dst, bytes);
    if (!src || !dst || overlap({*src, bytes}, {*dst, bytes})) return {};

    RotAssignment result{};
    result.src_va = *src;
    result.dst_va = *dst;
    result.bytes = bytes;
    const auto& s = j.shape;
    result.output_shape = s;
    U height = 1, width = 1;
    switch (j.kind) {
    case RotKind::Copy:
        break;
    case RotKind::Transpose:
        height = s[j.rank - 2];
        width = s[j.rank - 1];
        result.output_shape[j.rank - 2] = width;
        result.output_shape[j.rank - 1] = height;
        break;
    case RotKind::NchwToNhwc:
        if (j.rank != 4) return {};
        height = s[1];
        width = s[2] * s[3]; // Subproducts fit after the checked shape product.
        result.output_shape = {s[0], s[2], s[3], s[1]};
        break;
    case RotKind::NhwcToNchw:
        if (j.rank != 4) return {};
        height = s[1] * s[2];
        width = s[3];
        result.output_shape = {s[0], s[3], s[1], s[2]};
        break;
    default:
        return {};
    }

    const bool moves_data = height > 1 && width > 1;
    const bool eligible = moves_data && bytes >= p.min_rot_bytes &&
                          height % p.tile_elements == 0 && width % p.tile_elements == 0;
    const U copy = ceil_div(bytes, p.edma_bytes_per_tick);
    const U rotate = ceil_div(bytes, p.rot_bytes_per_tick);
    if (copy > limit - p.edma_setup || rotate > limit - p.rot_setup) return {};
    const U direct_cost = copy + p.edma_setup;
    const U rot_cost = rotate + p.rot_setup;
    if (eligible && (!j.accept_original_layout || rot_cost < direct_cost)) {
        result.choice = RotVsEdmaChoice::Rot;
        result.ticks = rot_cost;
    } else {
        // A byte copy can never silently stand in for a required permutation.
        if (moves_data && !j.accept_original_layout) return {};
        if (moves_data) result.output_shape = s;
        result.choice = RotVsEdmaChoice::DirectEdma;
        result.ticks = direct_cost;
    }
    return result;
}

constexpr bool conflict(const RotAssignment& a, const RotAssignment& b) noexcept {
    for (U x : {a.src_va, a.dst_va})
        for (U y : {b.src_va, b.dst_va})
            if (overlap({x, a.bytes}, {y, b.bytes})) return true;
    return false;
}
} // namespace rot_detail

// Pure planning is available for offline validation. Gate dispatch with
// core_rot_layout_on() and lease [first_sob, first_sob + N) until retirement.
constexpr std::optional<RotVsEdmaChoice> choose_rot_vs_edma(const RotPolicy& p,
                                                           const RotJob& job) noexcept {
    if (!rot_detail::valid(p)) return {};
    const auto a = rot_detail::evaluate(p, job);
    if (!a) return {};
    return a->choice;
}

template<std::size_t N>
constexpr std::optional<RotPlan<N>> make_rot_layout_plan(
    const RotPolicy& p, const std::array<RotJob, N>& jobs) noexcept {
    if (!N || !rot_detail::valid(p) ||
        N - 1 > std::numeric_limits<std::uint32_t>::max() - p.first_sob) return {};
    RotPlan<N> result{};
    for (std::size_t i = 0; i < N; ++i) {
        auto a = rot_detail::evaluate(p, jobs[i]);
        if (!a) return {};
        for (std::size_t j = 0; j < i; ++j)
            if (rot_detail::conflict(*a, result.jobs[j])) return {};
        a->sob = {p.first_sob + static_cast<std::uint32_t>(i), p.generation};
        if (a->choice == RotVsEdmaChoice::Rot) {
            const std::uint32_t id = p.engines == 2 && result.load[1] < result.load[0] ? 1u : 0u;
            if (a->ticks > rot_detail::limit - result.load[id]) return {};
            result.load[id] += a->ticks;
            a->engine = id;
        }
        result.jobs[i] = *a;
    }
    return result;
}

// Reconstruct the canonical schedule before submission, including every
// address, engine, unique SOB, generation and accumulated latency.
template<std::size_t N>
constexpr bool validate_rot_layout_plan(const RotPolicy& p, const std::array<RotJob, N>& jobs,
                                        const RotPlan<N>& candidate) noexcept {
    const auto expected = make_rot_layout_plan(p, jobs);
    return expected && *expected == candidate;
}

// Minimum pitch in bytes, one color per align_bytes. Pick the smallest
// aligned pitch advancing by one color even when the nominal stride aliases.
// Starts repeat after num_colors slots. The batch API checks full footprints.
constexpr std::optional<std::uint64_t> hbm_channel_color_offset(
    std::uint64_t slot_id, std::uint64_t stride_bytes, std::uint64_t align_bytes,
    std::uint32_t num_colors) noexcept {
    using namespace rot_detail;
    if (!stride_bytes || !std::has_single_bit(align_bytes) || num_colors < 2) return {};
    const U units = ceil_div(stride_bytes, align_bytes);
    const U extra = (U{num_colors} + 1 - units % num_colors) % num_colors;
    if (units > limit / align_bytes || extra > limit / align_bytes - units) return {};
    const U pitch = (units + extra) * align_bytes;
    if (slot_id > limit / pitch) return {};
    return slot_id * pitch;
}

// Aligned contiguous allocations in a stripe-interleaved aperture.
// Color = (absolute byte address / stripe_bytes) % num_colors. Reserve
// every touched stripe, including padding in each allocation's last stripe.
template<std::size_t N>
constexpr std::optional<std::array<std::uint64_t, N>> compute_colored_hbm_layout(
    RotWindow hbm, const std::array<std::uint64_t, N>& sizes,
    std::uint64_t stripe_bytes, std::uint64_t align_bytes, std::uint32_t num_colors) noexcept {
    using namespace rot_detail;
    if (!N || !fits(hbm) || num_colors < 2 || N > num_colors ||
        !std::has_single_bit(align_bytes) || !stripe_bytes || stripe_bytes % align_bytes ||
        hbm.base % stripe_bytes) return {};
    std::array<U, N> offsets{};
    U stripes = 0;
    for (std::size_t i = 0; i < N; ++i) {
        if (!sizes[i]) return {};
        const U count = ceil_div(sizes[i], stripe_bytes);
        if (count > num_colors - stripes || stripes > hbm.bytes / stripe_bytes) return {};
        offsets[i] = stripes * stripe_bytes;
        if (sizes[i] > hbm.bytes - offsets[i]) return {};
        stripes += count;
    }
    return offsets;
}

} // namespace banz::core
