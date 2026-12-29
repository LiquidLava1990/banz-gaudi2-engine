#pragma once
// Bookkeeping of the attention index by the model's rule (BANZ_QWEN4_IDX_RULE): which launches a prompt piece needs, where the raw
// keys of an unfinished group live, and up to which token a chat's group keys are complete. The kernels are
// banz_qwen4_idx_rule_bf16 (keys and queries) and banz_qwen4_idx_rule_pick_f32 (scores and picks).
#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

#include "banz/core/index_coverage.hpp"

namespace banz::qwen4::idx_rule {

inline constexpr uint32_t kGroup = 4u, kRing = 64u, kKeyDim = 128u, kKeyBytes = kKeyDim * 2u, kLayers = 10u;
inline constexpr uint32_t kOwnTokens = kGroup - 1u;  // a row's unfinished group comes on top of the budget
inline constexpr uint32_t kUseSlots = 1u, kOneChat = 2u, kQueries = 4u, kKeys = 8u, kSaveRing = 16u;

// Entries of a pick table row: the budget, then one 64-wide store that holds the own tokens.
constexpr uint32_t table_width(uint32_t budget) { return budget + 64u; }
// Score lines are read two vectors at a time.
constexpr uint32_t score_width(uint32_t max_seq) { return (max_seq / kGroup + 127u) / 128u * 128u; }

struct Launch { uint32_t first = 0u, grid = 0u, flags = 0u; };

// Keys first, then the raw keys of the last rows: in one launch a row could overwrite a ring entry another row still reads.
constexpr std::array<Launch, 2> prompt_launches(uint32_t rows) {
    const uint32_t tail = std::min(rows, kRing);
    return {Launch{0u, rows, kUseSlots | kOneChat | kKeys}, Launch{rows - tail, tail, kUseSlots | kOneChat | kSaveRing}};
}
constexpr uint32_t step_flags(bool pick) { return kUseSlots | kKeys | kSaveRing | (pick ? kQueries : 0u); }

// The raw keys a chat of `len` tokens needs to finish its last group. They never wrap: a group lies inside the ring.
struct Unfinished { uint64_t ring_offset = 0ULL; uint32_t bytes = 0u; };
constexpr Unfinished unfinished(uint32_t len, uint32_t slot) {
    const uint32_t from = len / kGroup * kGroup;
    return {(uint64_t(slot) * kRing + from % kRing) * kKeyBytes, (len - from) * kKeyBytes};
}
constexpr uint64_t group_key_bytes(uint32_t len) { return uint64_t(len / kGroup) * kKeyBytes; }

// Tokens [0, covered) of each chat went through the key kernel, per QSA layer. Picks are only right for a chat covered up to
// its last token in every layer. The bookkeeping is the common core's (banz/core/index_coverage.hpp).
using Coverage = ::banz::core::IndexCoverage<kGroup, kRing, kLayers>;
using Gap      = ::banz::core::IndexGap;

}  // namespace banz::qwen4::idx_rule
