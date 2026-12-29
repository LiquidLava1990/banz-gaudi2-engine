#pragma once
// Gives a chat its drafter back after steps that wrote its drafter ring no context: which ring blocks to clear, so no
// draft reads the rows of an older position.

#include <cstdint>

namespace banz::core::drafts {

struct RingRearmPlan {
    bool     valid       = false;
    bool     full        = false;  // the gap covers the whole ring
    uint32_t first_block = 0u;     // physical ring block of lost_pos (logical block % ring_blocks)
    uint32_t blocks      = 0u;     // consecutive physical blocks to clear, wrapping at ring_blocks
};

// Every logical block from the one of `lost_pos` (the last ring write) to the one of `now_pos`. The valid positions that
// share lost_pos's block are cleared too (at most block_tokens - 1 positions of context lost).
constexpr RingRearmPlan plan_ring_rearm(uint32_t lost_pos, uint32_t now_pos, uint32_t ring_blocks,
                                        uint32_t block_tokens) noexcept {
    RingRearmPlan p{};
    if (ring_blocks == 0u || block_tokens == 0u || now_pos < lost_pos) return p;
    const uint32_t lb0 = lost_pos / block_tokens;
    const uint32_t gap = now_pos / block_tokens - lb0 + 1u;
    p.valid       = true;
    p.full        = gap >= ring_blocks;
    p.first_block = p.full ? 0u : lb0 % ring_blocks;
    p.blocks      = p.full ? ring_blocks : gap;
    return p;
}

}  // namespace banz::core::drafts
