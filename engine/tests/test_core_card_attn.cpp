// SPDX-License-Identifier: Apache-2.0
// CPU test of the card attention decisions (engine/include/banz/core/attention/card_attn.hpp): key list groups,
// step admission with its reasons, the row counts a step tries, and the switch.
//
// Build: g++ -std=c++20 -Wall -Wextra -Wpedantic -Werror -O2 -Iengine/include engine/tests/test_core_card_attn.cpp

#include "../include/banz/core/attention/card_attn.hpp"

#include <cstdio>
#include <cstdlib>
#include <set>
#include <string>
#include <vector>

namespace {

int g_fail = 0;

#define CHECK(cond, msg)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, msg); \
            ++g_fail;                                                          \
        }                                                                      \
    } while (0)

using banz::core::CardAttnListKey;
using banz::core::CardAttnRefusal;
using banz::core::CardAttnStepFacts;

CardAttnListKey key_for(uint64_t list, uint64_t meta) {
    CardAttnListKey k{};
    k.list_va          = 0x100000000ULL + list * 0x10000ULL;
    k.seq_meta_va      = 0x200000000ULL + meta * 0x1000ULL;
    k.block_table_va   = 0x300000000ULL + meta * 0x1000ULL;
    k.row_slots_va     = 0x400000000ULL;
    k.window           = 128u;
    k.ring_rows        = 128u;
    k.ring_slots       = 64u;
    k.block_tokens     = 64u;
    k.num_cache_blocks = 4096u;
    k.list_width       = 640u;
    return k;
}

// A 40 layer stack laid out as the list sources of a two ratio model: two window layers with lists of their own,
// three runs of six over their own pools, then five runs of four whose lists differ while the pool is shared.
std::vector<CardAttnListKey> forty_layers() {
    std::vector<CardAttnListKey> keys;
    keys.push_back(key_for(0u, 0u));
    keys.push_back(key_for(1u, 1u));
    for (uint32_t l = 2u; l < 20u; ++l) keys.push_back(key_for(2u + (l - 2u) / 6u * 6u, 2u + (l - 2u) / 6u * 6u));
    for (uint32_t l = 20u; l < 40u; ++l) keys.push_back(key_for(20u + (l - 20u) / 4u * 4u, 20u));
    return keys;
}

void test_groups_follow_equal_inputs() {
    const std::vector<CardAttnListKey> keys = forty_layers();
    const std::vector<uint32_t>        src  = banz::core::card_attn_list_sources(keys);
    CHECK(src.size() == 40u, "one source a layer");
    const std::set<uint32_t> want = {0u, 1u, 2u, 8u, 14u, 20u, 24u, 28u, 32u, 36u};
    std::set<uint32_t>       got;
    for (size_t i = 0u; i < src.size(); ++i) {
        if (src[i] == i) got.insert(static_cast<uint32_t>(i));
        CHECK(src[i] <= i, "a layer reads a list made at or before it");
        CHECK(keys[src[i]].same_list(keys[i]), "a layer reads a list made from its own inputs");
    }
    CHECK(got == want, "ten list makers: two window layers and eight runs");
    CHECK(banz::core::card_attn_source_count(src) == 10u, "source count");
    CHECK(src[7] == 2u && src[13] == 8u && src[23] == 20u && src[39] == 36u, "runs end where their inputs change");
}

void test_any_input_change_starts_a_run() {
    std::vector<CardAttnListKey> keys(3u, key_for(5u, 5u));
    keys[1].ring_slots += 1u;
    std::vector<uint32_t> src = banz::core::card_attn_list_sources(keys);
    CHECK(src[0] == 0u && src[1] == 1u && src[2] == 2u, "a ring change splits, and the old key starts a new run");
    keys = std::vector<CardAttnListKey>(4u, key_for(5u, 5u));
    keys[2].block_tokens = 32u;
    keys[3].row_slots_va += 4u;
    src = banz::core::card_attn_list_sources(keys);
    CHECK(src[1] == 0u && src[2] == 2u && src[3] == 3u, "page rows and row slots are list inputs");
    CHECK(banz::core::card_attn_list_sources({}).empty(), "no layer, no source");
}

CardAttnStepFacts plain_step() {
    CardAttnStepFacts f{};
    f.on          = true;
    f.active_rows = 48u;
    f.bucket_rows = 48u;
    f.window      = 128u;
    f.min_q_pos   = 4000;
    return f;
}

void test_admission_reasons() {
    using banz::core::card_attn_admit;
    CardAttnStepFacts f = plain_step();
    CHECK(card_attn_admit(f) == CardAttnRefusal::kNone, "a plain 48 row step is taken");
    f.on = false;
    CHECK(card_attn_admit(f) == CardAttnRefusal::kOff, "switch off");
    f = plain_step();
    f.tree = true;
    CHECK(card_attn_admit(f) == CardAttnRefusal::kTree, "tree step");
    f = plain_step();
    f.ladder = true;
    CHECK(card_attn_admit(f) == CardAttnRefusal::kLadder, "ladder step");
    f = plain_step();
    f.active_rows = 0u;
    CHECK(card_attn_admit(f) == CardAttnRefusal::kRows, "no active row");
    f = plain_step();
    f.active_rows = 49u;
    CHECK(card_attn_admit(f) == CardAttnRefusal::kRows, "more rows than the bucket");
    f = plain_step();
    f.bucket_rows = 2048u;
    f.active_rows = 150u;
    f.max_rows    = 144u;
    CHECK(card_attn_admit(f) == CardAttnRefusal::kRows, "more rows than the form's top");
    f.active_rows = 144u;
    CHECK(card_attn_admit(f) == CardAttnRefusal::kNone, "144 rows under a 2048 bucket");
    f = plain_step();
    f.min_q_pos = 126;
    CHECK(card_attn_admit(f) == CardAttnRefusal::kShortWindow, "a row inside its first window");
    f.min_q_pos = 127;
    CHECK(card_attn_admit(f) == CardAttnRefusal::kNone, "a full window is enough");
    f.window    = 0u;
    f.min_q_pos = 3;
    CHECK(card_attn_admit(f) == CardAttnRefusal::kNone, "no window, no window rule");
    f.min_q_pos = -1;
    CHECK(card_attn_admit(f) == CardAttnRefusal::kRows, "rows without a position are not a step");
}

void test_refusal_names() {
    std::set<std::string> names;
    for (uint32_t i = 0u; i < static_cast<uint32_t>(CardAttnRefusal::kCount); ++i) {
        const std::string n = banz::core::card_attn_refusal_name(static_cast<CardAttnRefusal>(i));
        CHECK(!n.empty() && n != "unknown", "every reason is named");
        names.insert(n);
    }
    CHECK(names.size() == static_cast<size_t>(CardAttnRefusal::kCount), "names are distinct");
    banz::core::CardAttnCounts c{};
    c.add(CardAttnRefusal::kNone);
    c.add(CardAttnRefusal::kShortWindow);
    c.add(CardAttnRefusal::kCount);
    CHECK(c.taken() == 1u && c.by_reason[static_cast<size_t>(CardAttnRefusal::kShortWindow)] == 1u, "counts");
}

void test_row_tries() {
    using banz::core::card_attn_row_tries;
    CHECK(card_attn_row_tries(12u, 24u) == std::vector<uint32_t>({12u, 24u}), "two chats in the 24 bucket");
    CHECK(card_attn_row_tries(18u, 24u) == std::vector<uint32_t>({18u, 24u}), "three chats");
    CHECK(card_attn_row_tries(8u, 24u) == std::vector<uint32_t>({12u, 24u}), "a part chat rounds up to 6");
    CHECK(card_attn_row_tries(30u, 48u) == std::vector<uint32_t>({30u, 36u, 48u}), "five chats");
    CHECK(card_attn_row_tries(144u, 2048u) == std::vector<uint32_t>({144u}), "twenty four chats");
    CHECK(card_attn_row_tries(48u, 48u) == std::vector<uint32_t>({48u}), "eight chats");
    CHECK(card_attn_row_tries(0u, 24u).empty(), "no rows, no try");
    CHECK(card_attn_row_tries(30u, 30u) == std::vector<uint32_t>({30u}), "none past the bucket");
}

void test_min_position_and_switch() {
    const int32_t pos[6] = {-1, 900, 4000, -1, 127, 5000};
    CHECK(banz::core::card_attn_min_position(pos, 6u) == 127, "smallest held position");
    const int32_t none[2] = {-1, -1};
    CHECK(banz::core::card_attn_min_position(none, 2u) == -1, "no position");
    CHECK(banz::core::card_attn_min_position(nullptr, 4u) == -1, "no table");
    ::unsetenv(banz::core::kEnvCardAttn);
    CHECK(!banz::core::card_attn_on(), "off by default");
    ::setenv(banz::core::kEnvCardAttn, "1", 1);
    CHECK(banz::core::card_attn_on(), "1 turns it on");
    ::setenv(banz::core::kEnvCardAttn, "11", 1);
    CHECK(!banz::core::card_attn_on(), "only 1");
    ::setenv(banz::core::kEnvCardAttn, "0", 1);
    CHECK(!banz::core::card_attn_on(), "0 is off");
    ::unsetenv(banz::core::kEnvCardAttn);
}

// The host planned attention reads its host copy of the row meta and lets the step skip the upload; the key list
// kernel reads the card's copy, so a card form step must upload it.
void test_meta_upload() {
    using banz::core::card_attn_meta_upload;
    CHECK(card_attn_meta_upload(false, false), "host attention covers some layers: upload as today");
    CHECK(!card_attn_meta_upload(true, false), "host attention covers all layers: skip as today");
    CHECK(card_attn_meta_upload(true, true), "card form step: the key list reads the card's row meta");
    CHECK(card_attn_meta_upload(false, true), "card form step with a partial host cover");
}

// The session's step facts: the position scan runs only with the switch on, so an off step pays nothing for it.
void test_step_facts() {
    const int32_t pos[4] = {-1, 900, 127, 5000};
    const CardAttnStepFacts off = banz::core::card_attn_step_facts(false, false, 3u, pos, 4u);
    CHECK(!off.on && off.active_rows == 3u && !off.ladder, "off: switch and rows carried");
    CHECK(off.min_q_pos == -1, "off: positions not scanned");
    const CardAttnStepFacts on = banz::core::card_attn_step_facts(true, true, 3u, pos, 4u);
    CHECK(on.on && on.ladder && on.active_rows == 3u, "on: switch, ladder and rows carried");
    CHECK(on.min_q_pos == 127, "on: smallest held position");
    CHECK(banz::core::card_attn_step_facts(true, false, 0u, nullptr, 0u).min_q_pos == -1, "on, no table");
}

} // namespace

int main() {
    test_groups_follow_equal_inputs();
    test_any_input_change_starts_a_run();
    test_admission_reasons();
    test_refusal_names();
    test_row_tries();
    test_min_position_and_switch();
    test_meta_upload();
    test_step_facts();
    if (g_fail != 0) {
        std::fprintf(stderr, "SUMMARY: %d failed\n", g_fail);
        return 1;
    }
    std::printf("SUMMARY: all passed\n");
    return 0;
}
