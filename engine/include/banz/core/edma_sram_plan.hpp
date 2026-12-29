// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <optional>
#include <string_view>

namespace ge::edma_sram {

// The usable budget leaves 2 KiB outside the planner in a 48 MiB aperture.
inline constexpr std::uint64_t kSramBudgetBytes = 50'329'600;
inline constexpr std::uint32_t kEcbChunkBytes = 256;

enum class Role {
    WeightsHbmToSram, KvHbmToSram, ActSramToHbm, CollectiveStaging, PrefetchSpill
};
inline constexpr std::array kRoles{
    Role::WeightsHbmToSram, Role::KvHbmToSram, Role::ActSramToHbm,
    Role::CollectiveStaging, Role::PrefetchSpill
};

// Caller supplies the allocator's contiguous bank geometry. Offset zero starts
// at a bank boundary. A partial last bank is usable only up to capacity.
struct SramLayout {
    std::uint64_t base_va{};
    std::uint64_t capacity{};
    std::uint64_t bank_bytes{};
};

struct SramRange {
    std::uint64_t offset{};
    std::uint64_t bytes{};
};

enum class ProgramHome { kUnspecified, kCardOnly, kHost };

// One static and one dynamic list for the whole EDMA scheduler group.
// Core addresses are in a separate address space from tensor VAs.
struct Ecb {
    ProgramHome home{};
    std::uint64_t core_addr{};
    std::uint64_t bytes{};
};

struct EdmaProgram {
    Ecb static_ecb{};
    Ecb dynamic_ecb{};

    [[nodiscard]] constexpr bool single_dynamic_chunk() const noexcept {
        return dynamic_ecb.bytes == kEcbChunkBytes;
    }
};

struct SobIds {
    std::uint32_t tokens_ready{};
    std::uint32_t weights_ready{};
    std::uint32_t compute_done{};
};

struct Engine {
    std::uint32_t id{};
    Role role{};
    std::array<SramRange, 2> slots{};
};

struct EdmaPlan {
    SramLayout sram{};
    EdmaProgram program{};
    SobIds sob{};
    std::array<Engine, kRoles.size()> engines{};
};

enum class Error {
    ok, invalid_layout, program_home, invalid_ecb, alias, duplicate_sob,
    engine_assignment, out_of_bounds, bank_conflict, incompatible_gemm,
    invalid_shape, overflow, insufficient_output
};

namespace detail {

inline constexpr auto max_u64 = std::numeric_limits<std::uint64_t>::max();

constexpr bool valid(SramLayout layout) noexcept {
    return layout.bank_bytes != 0 && layout.bank_bytes <= layout.capacity &&
           layout.capacity <= kSramBudgetBytes && layout.base_va <= max_u64 - layout.capacity;
}

constexpr bool fits(SramLayout layout, SramRange r) noexcept {
    return r.bytes != 0 && r.offset < layout.capacity && r.bytes <= layout.capacity - r.offset;
}

// Half-open intervals. Subtraction avoids constructing a wrapped endpoint.
constexpr bool overlaps(std::uint64_t a, std::uint64_t a_bytes,
                        std::uint64_t b, std::uint64_t b_bytes) noexcept {
    return a <= b ? b - a < a_bytes : a - b < b_bytes;
}

// Both ranges must already fit. Check every touched bank, including the tail.
constexpr Error conflict(SramLayout layout, SramRange a, SramRange b) noexcept {
    if (overlaps(a.offset, a.bytes, b.offset, b.bytes)) return Error::alias;
    const auto last_bank = [layout](SramRange r) {
        return (r.offset + r.bytes - 1) / layout.bank_bytes;
    };
    if (last_bank(a) < b.offset / layout.bank_bytes ||
        last_bank(b) < a.offset / layout.bank_bytes) return Error::ok;
    return Error::bank_conflict;
}

constexpr bool valid_ecb(Ecb ecb) noexcept {
    constexpr auto address_limit = std::uint64_t{1} << 32;
    return ecb.bytes != 0 && ecb.bytes < address_limit &&
           ecb.core_addr <= address_limit - ecb.bytes &&
           ecb.core_addr % kEcbChunkBytes == 0 && ecb.bytes % kEcbChunkBytes == 0;
}

inline bool enabled(const char* key) noexcept {
    const char* value = std::getenv(key);
    if (!value) return false;
    const std::string_view flag{value};
    return flag == "1" || flag == "true" || flag == "on" || flag == "yes";
}

} // namespace detail

[[nodiscard]] inline bool edma_async_sram_from_env() noexcept {
    const char* value = std::getenv("BANZ_CORE_EDMA_ASYNC_SRAM");
    return value && std::string_view{value} == "1";
}

// Separate from the five-role model: all five lanes copy one dense B.
inline constexpr std::uint64_t kLiveWeightBytes = 16ull << 20;
inline constexpr std::uint64_t kLiveTopGuard = 512ull << 10;

struct LiveWindows {
    std::uint64_t first{};
    [[nodiscard]] constexpr std::uint64_t at(std::size_t i) const noexcept {
        return first + (i % 2) * kLiveWeightBytes;
    }
};

// The caller must hold an exclusive arena lease. Only the verified G2
// aperture is admitted. Both ends are relative to SCAL's usable window.
[[nodiscard]] constexpr std::optional<LiveWindows> live_windows(
    std::uint64_t base, std::uint64_t capacity, std::uint64_t bottom,
    std::uint64_t lease, std::uint64_t leased_bytes) noexcept {
    if (!base || base % 256 || capacity != kSramBudgetBytes ||
        base > detail::max_u64 - capacity || bottom < 65536 || bottom > capacity ||
        lease < base + bottom || lease % 256 || lease > base + capacity - kLiveTopGuard ||
        leased_bytes != 2 * kLiveWeightBytes ||
        leased_bytes > base + capacity - kLiveTopGuard - lease) return std::nullopt;
    return LiveWindows{lease};
}

[[nodiscard]] constexpr bool live_shape(std::uint32_t m, std::uint32_t k, std::uint32_t n,
                                        std::uint32_t prompt_rows) noexcept {
    return m == 256 && k == 4096 && n == 4096 && prompt_rows >= 64 && prompt_rows <= m;
}

[[nodiscard]] inline bool mme_dual_output_from_env() noexcept {
    return detail::enabled("BANZ_CORE_MME_DUAL_OUTPUT");
}

[[nodiscard]] constexpr Error validate_edma_plan(const EdmaPlan& plan) noexcept {
    if (!detail::valid(plan.sram)) return Error::invalid_layout;
    const auto& [stat, dyn] = plan.program;
    if (stat.home != ProgramHome::kCardOnly || dyn.home != ProgramHome::kCardOnly)
        return Error::program_home;
    if (!detail::valid_ecb(stat) || !detail::valid_ecb(dyn) ||
        stat.bytes / kEcbChunkBytes > std::numeric_limits<std::uint16_t>::max())
        return Error::invalid_ecb;
    if (detail::overlaps(stat.core_addr, stat.bytes, dyn.core_addr, dyn.bytes)) return Error::alias;
    const auto [tokens, weights, done] = plan.sob;
    if (tokens == weights || tokens == done || weights == done) return Error::duplicate_sob;

    std::array<SramRange, 2 * kRoles.size()> used{};
    std::size_t count = 0;
    for (std::size_t i = 0; i < plan.engines.size(); ++i) {
        const auto& engine = plan.engines[i];
        if (engine.id != i || engine.role != kRoles[i]) return Error::engine_assignment;
        for (const auto slot : engine.slots) {
            if (!detail::fits(plan.sram, slot)) return Error::out_of_bounds;
            for (std::size_t j = 0; j < count; ++j) {
                const auto error = detail::conflict(plan.sram, slot, used[j]);
                if (error != Error::ok) return error;
            }
            used[count++] = slot;
        }
    }
    return Error::ok;
}

// Reserve whole banks per live range. Padding consumes capacity between slots.
[[nodiscard]] constexpr std::optional<EdmaPlan> make_edma_plan(
    SramLayout layout, EdmaProgram program, SobIds sob,
    const std::array<std::uint64_t, kRoles.size()>& bytes_per_role) noexcept {
    if (!detail::valid(layout)) return std::nullopt;
    EdmaPlan plan{layout, program, sob, {}};
    std::uint64_t cursor = 0;
    for (std::size_t i = 0; i < kRoles.size(); ++i) {
        auto& engine = plan.engines[i];
        engine.id = static_cast<std::uint32_t>(i);
        engine.role = kRoles[i];
        for (auto& slot : engine.slots) {
            slot = {cursor, bytes_per_role[i]};
            if (!detail::fits(layout, slot)) return std::nullopt;
            // Both end and bank_bytes are bounded by kSramBudgetBytes.
            const auto end = cursor + slot.bytes;
            cursor = ((end - 1) / layout.bank_bytes + 1) * layout.bank_bytes;
        }
    }
    if (validate_edma_plan(plan) != Error::ok) return std::nullopt;
    return plan;
}

struct SobTag {
    std::uint32_t id;
    std::uint64_t generation;
};

struct Dispatch {
    std::size_t slot;
    SobTag tokens_ready;
    SobTag weights_ready;
    SobTag compute_done;
};

// One ordered stream per SOB. Each compute waits on both ready tags. The
// activation drain waits on compute_done. Retire only after all slot users
// (including the drain, collective and spill) have finished.
class EdmaPipeline {
public:
    [[nodiscard]] static constexpr std::optional<EdmaPipeline> create(
        const EdmaPlan& plan, std::uint64_t last_retired = 0) noexcept {
        if (validate_edma_plan(plan) != Error::ok) return std::nullopt;
        return EdmaPipeline{plan, last_retired};
    }

    [[nodiscard]] constexpr const EdmaPlan& plan() const noexcept { return plan_; }

    [[nodiscard]] constexpr std::optional<Dispatch> issue() noexcept {
        if (issued_ == detail::max_u64 || issued_ - retired_ >= 2) return std::nullopt;
        const auto g = ++issued_;
        const auto& ids = plan_.sob;
        return Dispatch{static_cast<std::size_t>((g - 1) % 2),
                        {ids.tokens_ready, g}, {ids.weights_ready, g}, {ids.compute_done, g}};
    }

    [[nodiscard]] constexpr bool signal(SobTag tag) noexcept {
        const auto g = tag.generation;
        if (g == 0 || g > issued_) return false;
        const auto advance = [g](std::uint64_t& current) {
            if (current != g - 1) return false;
            current = g;
            return true;
        };
        if (tag.id == plan_.sob.tokens_ready) return advance(tokens_);
        if (tag.id == plan_.sob.weights_ready) return advance(weights_);
        return tag.id == plan_.sob.compute_done && tokens_ >= g && weights_ >= g && advance(done_);
    }

    [[nodiscard]] constexpr bool retire(std::uint64_t g) noexcept {
        if (g == 0 || g > done_ || retired_ != g - 1) return false;
        retired_ = g;
        return true;
    }

private:
    constexpr EdmaPipeline(const EdmaPlan& plan, std::uint64_t g) noexcept
        : plan_(plan), issued_(g), tokens_(g), weights_(g), done_(g), retired_(g) {}

    EdmaPlan plan_;
    std::uint64_t issued_, tokens_, weights_, done_, retired_;
};

// Packed, unbatched GEMM. A and B are HBM VAs in the same device VA space as
// layout.base_va. Cout is an allocation relative to that SRAM base. The two
// store ports have distinct bases but share tensor_c and the input/output
// formats. The caller supplies like-formatted views with the same orientation.
struct MmeGemm {
    std::uint32_t m{}, k{}, n{};
    std::uint32_t input_bytes{}, output_bytes{}; // Bytes per element.
    std::uint64_t a{}, b{};
    SramRange cout{};
};

struct DualOutputCheck {
    Error error;
    std::uint64_t eliminated_weight_bytes{};
    std::uint64_t eliminated_activation_bytes{};

    [[nodiscard]] constexpr explicit operator bool() const noexcept { return error == Error::ok; }
    [[nodiscard]] constexpr std::uint64_t eliminated_hbm_bytes() const noexcept {
        return eliminated_weight_bytes + eliminated_activation_bytes;
    }
};

// Savings against two separate GEMMs are one redundant read of each input.
[[nodiscard]] constexpr DualOutputCheck can_use_mme_dual_output(
    SramLayout layout, const MmeGemm& x, const MmeGemm& y) noexcept {
    if (!detail::valid(layout)) return {Error::invalid_layout};
    if (x.m != y.m || x.k != y.k || x.n != y.n || x.a != y.a || x.b != y.b ||
        x.input_bytes != y.input_bytes || x.output_bytes != y.output_bytes)
        return {Error::incompatible_gemm};
    const auto valid_width = [](std::uint32_t w) { return w == 1 || w == 2 || w == 4; };
    if (!x.m || !x.k || !x.n || !x.a || !x.b ||
        !valid_width(x.input_bytes) || !valid_width(x.output_bytes)) return {Error::invalid_shape};

    const auto a_elems = std::uint64_t{x.m} * x.k;
    const auto b_elems = std::uint64_t{x.k} * x.n;
    const auto c_elems = std::uint64_t{x.m} * x.n;
    if (a_elems > detail::max_u64 / x.input_bytes ||
        b_elems > detail::max_u64 / x.input_bytes ||
        c_elems > detail::max_u64 / x.output_bytes) return {Error::overflow};
    const auto a_bytes = a_elems * x.input_bytes;
    const auto b_bytes = b_elems * x.input_bytes;
    const auto c_bytes = c_elems * x.output_bytes;
    if (x.a > detail::max_u64 - a_bytes || x.b > detail::max_u64 - b_bytes ||
        a_bytes > detail::max_u64 - b_bytes) return {Error::overflow};
    if (detail::overlaps(x.a, a_bytes, x.b, b_bytes) ||
        detail::overlaps(x.a, a_bytes, layout.base_va, layout.capacity) ||
        detail::overlaps(x.b, b_bytes, layout.base_va, layout.capacity)) return {Error::alias};
    if (!detail::fits(layout, x.cout) || !detail::fits(layout, y.cout))
        return {Error::out_of_bounds};
    if (x.cout.bytes < c_bytes || y.cout.bytes < c_bytes) return {Error::insufficient_output};
    const auto error = detail::conflict(layout, x.cout, y.cout);
    if (error != Error::ok) return {error};
    return {Error::ok, b_bytes, a_bytes};
}

} // namespace ge::edma_sram
