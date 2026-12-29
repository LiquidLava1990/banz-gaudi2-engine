// The key a step's prepared chain is kept under: padded rows (top 16 bits), the cut length of a cut step (16), the form
// of the step (4) and the segment's first op (28). `form` is 0 unless two forms of a step take turns in one start
// (banz/core/ab_turns.hpp); then each form keeps its own chain, so a change neither rebuilds nor launches the other's.
#pragma once

#include <cstddef>
#include <cstdint>

namespace banz::core {

inline constexpr uint32_t kChainFormBits = 4u;

inline constexpr uint64_t chain_segment_key(uint32_t rows, uint64_t cut, uint32_t form, size_t op_pos) noexcept {
    constexpr uint32_t kOpBits = 32u - kChainFormBits;
    return (static_cast<uint64_t>(rows & 0xFFFFu) << 48u) | (cut << 32u) |
           (static_cast<uint64_t>(form & ((1u << kChainFormBits) - 1u)) << kOpBits) |
           (static_cast<uint64_t>(op_pos) & ((1ull << kOpBits) - 1ull));
}

}  // namespace banz::core
