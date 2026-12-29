// SPDX-License-Identifier: Apache-2.0
// Which part of a dense decoder each card of a tensor split holds: whole query heads, the key/value heads those query
// heads read, FFN columns (dense_stage.hpp) and vocabulary rows of the head on whole FP8 blocks. With fewer key/value
// heads than cards a head is copied: every card holds the one head its query heads read, so attention needs no
// exchange; the price is that the head's chat memory is stored once a copy. The attention output and the FFN output
// are partial sums, so a layer has two sums of the hidden width and nothing else crosses the cards. A vocabulary that
// is not whole blocks is stored with padding rows on the last card; a sampler must not read rows past vocab.count.
// Plan only: nothing here runs on a card. Model free: every number comes from the spec.
#pragma once

#include "banz/core/ffn/dense_stage.hpp"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace banz::core {

struct DenseSplitInput {
    uint32_t        query_heads = 0u;
    uint32_t        kv_heads    = 0u;
    uint32_t        head_dim    = 0u;
    bool            output_gate = false;  // a gate projection as wide as the query projection
    uint32_t        vocab       = 0u;
    DenseStageInput ffn{};                // hidden, FFN width, activation, cards and FP8 block
};

struct SplitSpan {
    uint32_t begin = 0u;
    uint32_t count = 0u;
};

struct DenseSplitCard {
    SplitSpan query{};
    SplitSpan kv{};
    uint32_t  kv_copy      = 0u;  // which copy of its key/value heads this card holds, 0 = the first
    SplitSpan vocab{};            // vocabulary rows that exist
    uint32_t  vocab_stored = 0u;  // rows stored, whole blocks
    uint64_t  attn_bytes   = 0u;  // FP8 values and block scales of query, gate, key, value and output projection
    uint64_t  ffn_bytes    = 0u;
    uint64_t  head_bytes   = 0u;

    uint64_t layer_bytes() const noexcept { return attn_bytes + ffn_bytes; }
};

struct DenseSplitPlan {
    std::vector<DenseSplitCard> card;
    DenseStagePlan              ffn{};
    uint32_t                    kv_copies    = 1u;
    uint32_t                    sums_a_layer = 0u;  // after the output projection and after the FFN's down projection
    uint32_t                    sum_values   = 0u;  // values a row of one sum
};

namespace dense_split_detail {

// FP8 values of rows x cols and one fp32 scale a block.
inline uint64_t fp8_bytes(uint64_t rows, uint64_t cols, uint64_t block) noexcept {
    return rows * cols + dense_stage_detail::blocks_of(rows, block) * dense_stage_detail::blocks_of(cols, block) * 4u;
}

inline bool refuse(std::string& err, const std::string& why) {
    err = "dense split: " + why;
    return false;
}

inline bool check_heads(const DenseSplitInput& in, std::string& err) {
    const uint32_t cards = in.ffn.cards;
    const uint32_t q = in.query_heads, kv = in.kv_heads;
    if (cards == 0u || q == 0u || kv == 0u || in.head_dim == 0u) return refuse(err, "0 cards, heads or head width");
    if (q % kv != 0u) return refuse(err, std::to_string(q) + " query heads do not divide over " + std::to_string(kv) + " key/value heads");
    if (q % cards != 0u) return refuse(err, std::to_string(q) + " query heads do not divide over " + std::to_string(cards) + " cards");
    if (kv % cards != 0u && cards % kv != 0u) {
        return refuse(err, std::to_string(kv) + " key/value heads on " + std::to_string(cards) + " cards would cut a head");
    }
    return true;
}

inline void place_heads(const DenseSplitInput& in, uint32_t rank, uint32_t copies, DenseSplitCard& c) noexcept {
    const uint32_t cards = in.ffn.cards;
    c.query   = {rank * (in.query_heads / cards), in.query_heads / cards};
    c.kv      = copies > 1u ? SplitSpan{rank / copies, 1u} : SplitSpan{rank * (in.kv_heads / cards), in.kv_heads / cards};
    c.kv_copy = rank % copies;
    const uint64_t h = in.ffn.hidden, b = in.ffn.block;
    const uint64_t q = uint64_t(c.query.count) * in.head_dim, kv = uint64_t(c.kv.count) * in.head_dim;
    c.attn_bytes = fp8_bytes(q, h, b) * (in.output_gate ? 3u : 2u) + 2u * fp8_bytes(kv, h, b);
}

// Whole blocks a card, the first cards one more; the rows that do not exist are the last card's tail.
inline void place_vocab(const DenseSplitInput& in, uint32_t rank, DenseSplitCard& c) noexcept {
    const uint32_t cards = in.ffn.cards, block = in.ffn.block;
    const uint32_t blocks = static_cast<uint32_t>(dense_stage_detail::blocks_of(in.vocab, block));
    const uint32_t base = blocks / cards, extra = blocks % cards;
    c.vocab.begin  = (rank * base + (rank < extra ? rank : extra)) * block;
    c.vocab_stored = (base + (rank < extra ? 1u : 0u)) * block;
    c.vocab.count  = c.vocab.begin + c.vocab_stored > in.vocab ? in.vocab - c.vocab.begin : c.vocab_stored;
    c.head_bytes   = fp8_bytes(c.vocab_stored, in.ffn.hidden, block);
}

}  // namespace dense_split_detail

// The split of `in` over in.ffn.cards cards. False with `err` (and `out` untouched) for heads that do not divide, a
// key/value head that would be cut across cards, fewer vocabulary blocks than cards, or what the FFN stage refuses.
inline bool make_dense_split(const DenseSplitInput& in, DenseSplitPlan& out, std::string& err) {
    DenseSplitPlan plan{};
    if (!dense_split_detail::check_heads(in, err) || !make_dense_stage_plan(in.ffn, plan.ffn, err)) return false;
    const uint32_t cards = in.ffn.cards;
    if (dense_stage_detail::blocks_of(in.vocab, in.ffn.block) < cards) {
        return dense_split_detail::refuse(err, "a vocabulary of " + std::to_string(in.vocab) + " has fewer blocks than cards");
    }
    plan.kv_copies    = cards > in.kv_heads ? cards / in.kv_heads : 1u;
    plan.sums_a_layer = cards > 1u ? 2u : 0u;
    plan.sum_values   = in.ffn.hidden;
    for (uint32_t r = 0u; r < cards; ++r) {
        DenseSplitCard c{};
        dense_split_detail::place_heads(in, r, plan.kv_copies, c);
        dense_split_detail::place_vocab(in, r, c);
        c.ffn_bytes = plan.ffn.card[r].weight_bytes;
        plan.card.push_back(c);
    }
    out = std::move(plan);
    return true;
}

}  // namespace banz::core
