// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "banz/hw_direct_scal.hpp"

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>

namespace banz::core::decoder::qkv {

inline constexpr char name[] = "core_fused_qkv_rope_kv_write";

struct Shape {
    uint32_t hq, hk, rows, positions, pages;
    float epsilon;
    bool in_place_q = false;
};

struct Buffer {
    uint64_t device_va, available_bytes;
};

// q, k, v, positions, table, at, q_out, k_pages, v_pages
using Buffers = std::array<Buffer, 9>;

namespace detail {
struct View {
    ge::TpcTensorDataType type;
    uint32_t width, height = 1, depth = 1, pages = 1;

    // Bound every dense stride before narrowing, including the trailing unit axis.
    uint64_t bytes() const noexcept {
        uint64_t elements = width;
        for (const uint32_t extent : {height, depth, pages}) {
            elements *= extent;
            if (!elements || elements > std::numeric_limits<int32_t>::max()) return 0;
        }
        return elements * (type == ge::kTpcDtUint8 ? 1u : type == ge::kTpcDtBf16 ? 2u : 4u);
    }

    ge::BlockTpcTensor tensor(uint64_t va) const {
        auto t = ge::make_tpc_tensor_2d(va, type, width, height, false);
        const uint32_t last = pages > 1 ? 3 : depth > 1 ? 2 : height > 1 ? 1 : 0;
        t.tensor_config = (t.tensor_config & ~(7u << 16)) | (last << 16);
        t.dim_2_size = depth;
        t.dim_2_stride = width * height;
        t.dim_3_size = pages;
        t.dim_3_stride = t.dim_2_stride * depth;
        t.dim_4_size = 1;
        t.dim_4_stride = t.dim_3_stride * pages;
        return t;
    }
};
}  // namespace detail

// The caller owns code placement, map uniqueness and the compensated-math gate.
// Only accessed bytes participate in alias checks. Two reads may share storage.
inline bool bind(const Shape& s, const Buffers& buffers, uint64_t kernel_va,
                 uint64_t code_hash, ge::TpcLaunchParams& out) {
    constexpr auto limit = std::numeric_limits<int32_t>::max();
    const auto eps = std::bit_cast<uint32_t>(s.epsilon);
    if (!kernel_va || !eps || eps >= 0x7f800000u || uint64_t{s.hq} + s.hk > limit) return false;

    const std::array<detail::View, 9> views{{
        {ge::kTpcDtBf16, 128, s.hq, s.rows},
        {ge::kTpcDtBf16, 128, s.hk, s.rows},
        {ge::kTpcDtBf16, 128, s.hk, s.rows},
        {ge::kTpcDtInt32, s.rows},
        {ge::kTpcDtFp32, 128, s.positions},
        {ge::kTpcDtInt32, 2, s.hk, s.rows},
        {ge::kTpcDtBf16, 128, s.hq, s.rows},
        {ge::kTpcDtUint8, 256, 34, 1, s.pages},
        {ge::kTpcDtUint8, 256, 34, 1, s.pages},
    }};
    std::array<uint64_t, 9> end{};
    for (std::size_t i = 0; i < views.size(); ++i) {
        const auto [va, capacity] = buffers[i];
        const uint64_t need = views[i].bytes();
        const uint32_t alignment = views[i].type == ge::kTpcDtInt32 ? 4u : 256u;
        if (!va || va % alignment || !need || need > capacity ||
            capacity > std::numeric_limits<uint64_t>::max() - va) return false;
        end[i] = va + need;
        if (va <= kernel_va && kernel_va < end[i]) return false;
        if (i < 6) continue;
        for (std::size_t j = 0; j < i; ++j) {
            // One work item loads the entire Q head before storing that same
            // coordinate. No other item reads it. Never permit a shifted view.
            if (s.in_place_q && i == 6 && j == 0 && va == buffers[0].device_va && end[i] == end[0]) continue;
            if (va < end[j] && buffers[j].device_va < end[i]) return false;
        }
    }

    ge::TpcLaunchParams next{};
    next.kernel_text_hbm_va = kernel_va;
    next.code_hash = code_hash;
    next.small_vlm = false;
    next.tensors.reserve(views.size());
    for (std::size_t i = 0; i < views.size(); ++i)
        next.tensors.push_back(views[i].tensor(buffers[i].device_va));
    next.srfs = {eps};
    for (unsigned i = 0; i < 5; ++i) {
        next.base_cord[i] = 0;
        next.grid_size[i] = i == 0 ? s.hq + s.hk : i == 1 ? s.rows : 1u;
        next.box_size[i] = 1;
    }
    out = std::move(next);
    return true;
}

}  // namespace banz::core::decoder::qkv
