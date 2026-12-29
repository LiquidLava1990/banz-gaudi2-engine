// SPDX-License-Identifier: Apache-2.0
// CPU test of the card split of a dense model (engine/include/banz/core/dense_split.hpp): query heads, the key/value
// heads they read (copied where there are fewer heads than cards), FFN columns, vocabulary rows on whole FP8 blocks
// with a padded tail, weight bytes a step reads, sums a layer. No card.
#include "banz/core/dense_split.hpp"

#include <cstdio>
#include <string>

namespace {

namespace core = banz::core;
int g_fail = 0;

void check(bool ok, const std::string& what) {
    if (ok) return;
    std::fprintf(stderr, "FAIL %s\n", what.c_str());
    ++g_fail;
}

core::DenseSplitInput input(uint32_t cards) {
    core::DenseSplitInput in{};
    in.query_heads = 32u;
    in.kv_heads    = 2u;
    in.head_dim    = 128u;
    in.output_gate = true;
    in.vocab       = 202048u;
    in.ffn         = {6656u, 19968u, "silu", cards, 128u};
    return in;
}

core::DenseSplitPlan plan_of(const core::DenseSplitInput& in) {
    core::DenseSplitPlan p{};
    std::string          err;
    check(core::make_dense_split(in, p, err), "plan: " + err);
    return p;
}

// Every query head is on exactly one card, and its key/value head is on that card.
void test_heads_find_their_keys() {
    for (uint32_t cards : {1u, 2u, 4u, 8u}) {
        const auto p    = plan_of(input(cards));
        uint32_t   next = 0u;
        for (const auto& c : p.card) {
            check(c.query.begin == next, "query heads in order");
            next += c.query.count;
            for (uint32_t q = c.query.begin; q < c.query.begin + c.query.count; ++q) {
                const uint32_t kv = q / 16u;
                check(kv >= c.kv.begin && kv < c.kv.begin + c.kv.count, "key/value head on the card of its query");
            }
        }
        check(next == 32u, "all query heads placed");
    }
}

void test_kv_copies() {
    check(plan_of(input(1u)).kv_copies == 1u && plan_of(input(2u)).kv_copies == 1u, "one copy up to 2 cards");
    const auto four = plan_of(input(4u));
    check(four.kv_copies == 2u, "2 heads on 4 cards: 2 copies");
    check(four.card[1].kv.begin == 0u && four.card[2].kv.begin == 1u && four.card[2].kv.count == 1u, "head r / 2 on card r");
    check(four.card[0].kv_copy == 0u && four.card[1].kv_copy == 1u && four.card[2].kv_copy == 0u, "which copy a card holds");
    check(plan_of(input(8u)).kv_copies == 4u, "4 copies on 8 cards");
}

void test_vocab_on_whole_blocks() {
    const auto one = plan_of(input(1u));
    check(one.card[0].vocab.count == 202048u && one.card[0].vocab_stored == 202112u, "1 card: 64 rows of padding");
    const auto four = plan_of(input(4u));
    uint32_t   next = 0u;
    for (const auto& c : four.card) {
        check(c.vocab.begin == next && c.vocab.begin % 128u == 0u, "vocab rows in order, on a block start");
        check(c.vocab_stored % 128u == 0u && c.vocab_stored >= c.vocab.count, "whole blocks stored");
        next += c.vocab.count;
    }
    check(next == 202048u, "all vocab rows placed once");
    check(four.card[0].vocab_stored == 395u * 128u && four.card[3].vocab_stored == 394u * 128u, "1,579 blocks: 395 395 395 394");
    check(four.card[3].vocab.count == 394u * 128u - 64u, "the padding sits on the last card");
}

void test_bytes_and_sums() {
    const auto one  = plan_of(input(1u));
    const auto four = plan_of(input(4u));
    check(one.sums_a_layer == 0u && four.sums_a_layer == 2u && four.sum_values == 6656u, "two sums a layer of the hidden width");
    check(four.ffn.card[0].ffn_cols == 4992u, "FFN 39 blocks a card");
    const uint64_t attn1 = 6656ull * (3ull * 4096u + 2ull * 256u);
    const uint64_t attn4 = 6656ull * (3ull * 1024u + 2ull * 128u);
    check(one.card[0].attn_bytes == attn1 + attn1 / (128u * 128u) * 4u, "attention bytes on 1 card, scales in");
    check(four.card[0].attn_bytes == attn4 + attn4 / (128u * 128u) * 4u, "attention bytes on 4 cards: a copied kv head");
    check(four.card[0].layer_bytes() == four.card[0].attn_bytes + four.ffn.card[0].weight_bytes, "layer bytes");
    auto plain        = input(4u);
    plain.output_gate = false;
    check(plan_of(plain).card[0].attn_bytes < four.card[0].attn_bytes, "no gate, fewer bytes");
}

void refuse(const core::DenseSplitInput& in, const char* what) {
    core::DenseSplitPlan p{};
    std::string          err;
    check(!core::make_dense_split(in, p, err) && !err.empty() && p.card.empty(), std::string("refuses ") + what);
}

void test_refusals() {
    refuse(input(0u), "0 cards");
    refuse(input(3u), "query heads that do not divide");
    auto in     = input(4u);
    in.kv_heads = 3u;
    refuse(in, "query heads that do not divide over the kv heads");
    in             = input(4u);
    in.query_heads = 48u;
    in.kv_heads    = 6u;
    refuse(in, "a kv head cut across cards");
    in       = input(4u);
    in.vocab = 300u;
    refuse(in, "fewer vocab blocks than cards");
    in            = input(4u);
    in.ffn.hidden = 6600u;
    refuse(in, "what the FFN stage refuses");
}

}  // namespace

int main() {
    test_heads_find_their_keys();
    test_kv_copies();
    test_vocab_on_whole_blocks();
    test_bytes_and_sums();
    test_refusals();
    std::printf("core_dense_split: %s (%d failures)\n", g_fail == 0 ? "PASS" : "FAIL", g_fail);
    return g_fail == 0 ? 0 : 1;
}
