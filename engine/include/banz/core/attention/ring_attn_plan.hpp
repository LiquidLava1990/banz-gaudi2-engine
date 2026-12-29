// SPDX-License-Identifier: Apache-2.0
#pragma once
// Launch plan of the grouped head ring attention (kernels/src/banz_ring_attn_f8_bf16.c), any model with query heads of
// 128 and separate K and V: how many splits a row's keys are cut into, the index spaces, boxes and scalars of the key
// pass and the merge pass, and the scratch bytes between them. A windowed layer gives its ring (window_ring.hpp, rows
// rounded to blocks of 128), a full layer an empty one.

#include "banz/core/attention/window_ring.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>

namespace banz::core::attention {

inline constexpr uint32_t kRingAttnHead     = 128u;  // channels a head
inline constexpr uint32_t kRingAttnBlock    = 128u;  // positions a block
inline constexpr uint32_t kRingAttnBoxHeads = 4u;    // query heads a box
inline constexpr uint32_t kRingAttnCores    = 24u;

struct RingAttnStep {
    uint32_t   heads    = 0u;  // query heads on this card
    uint32_t   kv_heads = 0u;  // key heads on this card
    uint32_t   head_dim = 0u;
    uint32_t   rows     = 0u;  // query rows of the step, free ones included
    uint32_t   longest  = 0u;  // keys of the longest row
    WindowRing ring{};         // empty on a full layer
    float      scale  = 0.0f;  // softmax scale
    uint32_t   splits = 0u;    // 0: the plan picks
};

struct RingAttnPass {
    std::array<uint32_t, 3> grid{};  // query heads, rows, splits
    uint32_t                box_heads = 0u;
    std::array<uint32_t, 6> srfs{};
};

struct RingAttnPlan {
    uint32_t     splits = 0u;  // 1: the key pass writes the result, no merge pass
    RingAttnPass keys{};
    RingAttnPass merge{};
    uint64_t     part_bytes = 0u;
    uint64_t     stat_bytes = 0u;

    constexpr bool valid() const noexcept { return splits > 0u; }
};

constexpr bool ring_attn_covers(const RingAttnStep& s) noexcept {
    const bool ring_ok = s.ring.window == 0u || (s.ring.valid() && s.ring.ring_rows % kRingAttnBlock == 0u);
    return ring_ok && s.head_dim == kRingAttnHead && s.rows > 0u && s.kv_heads > 0u && s.heads % s.kv_heads == 0u &&
           s.heads / s.kv_heads >= kRingAttnBoxHeads && s.heads / s.kv_heads % kRingAttnBoxHeads == 0u;
}

// The split count with the least work on the busiest core, counted in blocks; a merge pass counts as one block.
constexpr uint32_t ring_attn_splits(uint32_t boxes, uint32_t blocks) noexcept {
    const auto up   = [](uint32_t a, uint32_t b) { return (a + b - 1u) / b; };
    uint32_t   best = 1u;
    uint32_t   cost = up(boxes, kRingAttnCores) * blocks;
    for (uint32_t s = 2u; s <= std::min(kRingAttnCores, blocks); ++s) {
        const uint32_t c = up(boxes * s, kRingAttnCores) * up(blocks, s) + 1u;
        if (c < cost) {
            best = s;
            cost = c;
        }
    }
    return best;
}

// Invalid (0 splits) for a step the kernel does not cover.
constexpr RingAttnPlan ring_attn_plan(const RingAttnStep& s) noexcept {
    RingAttnPlan p{};
    if (!ring_attn_covers(s)) return p;
    const uint32_t groups = s.heads / kRingAttnBoxHeads;
    const uint32_t keys   = s.ring.window > 0u ? std::min(s.longest, s.ring.window) : s.longest;
    const uint32_t blocks = std::max(1u, (keys + kRingAttnBlock - 1u) / kRingAttnBlock);
    p.splits              = s.splits > 0u ? s.splits : ring_attn_splits(groups * s.rows, blocks);
    p.keys.grid           = {s.heads, s.rows, p.splits};
    p.keys.box_heads      = kRingAttnBoxHeads;
    p.keys.srfs  = {std::bit_cast<uint32_t>(s.scale), 0u, s.ring.window, s.ring.ring_rows / kRingAttnBlock, s.kv_heads,
                    p.splits};
    p.merge         = p.keys;
    p.merge.grid[2] = 1u;
    p.merge.srfs[1] = 1u;
    const uint64_t row_bytes = 2u * 64u * sizeof(float);
    p.part_bytes             = row_bytes * s.heads * s.rows * p.splits;
    p.stat_bytes             = row_bytes * groups * s.rows * p.splits;
    return p;
}

}  // namespace banz::core::attention
