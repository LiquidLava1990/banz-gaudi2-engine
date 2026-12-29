// SPDX-License-Identifier: Apache-2.0
// CPU test of the KV group key lists (engine/include/banz/core/attention/kv_group_keys.hpp): groups from the model
// spec, the bound launch check that refuses a layer whose picks or tables differ from its group's, and the switch.
//
// Build: g++ -std=c++20 -Wall -Wextra -Wpedantic -Werror -O2 -Iengine/include engine/tests/test_core_kv_group_keys.cpp

#include "../include/banz/core/attention/kv_group_keys.hpp"

#include <cstdio>
#include <cstdlib>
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
using banz::core::KvGroupPlan;
using banz::core::KvGroupRole;
using banz::core::KvGroupSpecFacts;

// A spec in the shape of the first model's (no name): 40 layers, ratio 0 on L0 and L1, 2 on L2 to L19, 1 on L20 to
// L39; kv sources 2, 8, 14, 20; index sources 2, 8, 14, 20, 24, 28, 32, 36.
struct FakeSpec {
    std::vector<uint32_t> ratios;
    std::vector<uint32_t> kv_sources;
    std::vector<uint32_t> index_sources;

    static bool in(const std::vector<uint32_t>& v, uint32_t x) {
        for (uint32_t y : v) {
            if (y == x) return true;
        }
        return false;
    }
    uint32_t compress_ratio(uint32_t l) const noexcept { return l < ratios.size() ? ratios[l] : 0u; }
    int32_t  last(uint32_t l, const std::vector<uint32_t>& src) const noexcept {
        if (compress_ratio(l) == 0u) return -1;
        for (int64_t s = l; s >= 0; --s) {
            if (in(src, static_cast<uint32_t>(s))) return static_cast<int32_t>(s);
        }
        return -1;
    }
    int32_t kv_source_of(uint32_t l) const noexcept { return last(l, kv_sources); }
    int32_t list_source_of(uint32_t l) const noexcept { return last(l, index_sources); }
};

FakeSpec first_model_shape() {
    FakeSpec s{};
    for (uint32_t l = 0u; l < 40u; ++l) s.ratios.push_back(l < 2u ? 0u : (l < 20u ? 2u : 1u));
    s.kv_sources    = {2u, 8u, 14u, 20u};
    s.index_sources = {2u, 8u, 14u, 20u, 24u, 28u, 32u, 36u};
    return s;
}

// The bound key of layer l as the session builds it: the list is the list source's slice, the block table the kv
// source's, row slots one buffer, seq_meta a slice of its own (its bytes follow window and ratio).
CardAttnListKey bound_key(const FakeSpec& s, uint32_t l) {
    const int32_t   kv  = s.kv_source_of(l);
    const int32_t   li  = s.list_source_of(l);
    CardAttnListKey k{};
    k.list_va          = 0x100000000ULL + static_cast<uint64_t>(li < 0 ? 1000 + l : li) * 0x10000ULL;
    k.seq_meta_va      = 0x200000000ULL + static_cast<uint64_t>(l) * 0x100ULL;
    k.block_table_va   = 0x300000000ULL + static_cast<uint64_t>(kv < 0 ? 1000 + l : kv) * 0x1000ULL;
    k.row_slots_va     = 0x400000000ULL;
    k.window           = 128u;
    k.ring_rows        = 128u;
    k.ring_slots       = 64u;
    k.block_tokens     = 64u;
    k.num_cache_blocks = 4096u;
    k.list_width       = 640u;
    return k;
}

std::vector<CardAttnListKey> bound_keys(const FakeSpec& s) {
    std::vector<CardAttnListKey> v;
    for (uint32_t l = 0u; l < 40u; ++l) v.push_back(bound_key(s, l));
    return v;
}

void test_groups_from_the_spec() {
    const FakeSpec   s     = first_model_shape();
    const auto       facts = banz::core::kv_group_facts_from_spec(s, 40u, true);
    const KvGroupPlan p    = banz::core::kv_group_plan(facts, bound_keys(s));
    CHECK(p.source.size() == 40u && p.role.size() == 40u, "one entry a layer");
    CHECK(p.groups == 8u, "8 groups");
    CHECK(p.reuse == 30u, "30 reuse layers");
    CHECK(p.refused == 0u, "nothing refused");
    const std::vector<uint32_t> firsts = {2u, 8u, 14u, 20u, 24u, 28u, 32u, 36u};
    for (uint32_t l = 0u; l < 40u; ++l) {
        const bool first = FakeSpec::in(firsts, l);
        if (l < 2u) {
            CHECK(p.role[l] == KvGroupRole::kOwn && p.source[l] == l, "window layers keep their own list");
        } else if (first) {
            CHECK(p.role[l] == KvGroupRole::kFirst && p.source[l] == l, "group first makes the list");
        } else {
            CHECK(p.role[l] == KvGroupRole::kReuse && p.source[l] < l, "reuse layer reads an earlier list");
            CHECK(p.source[l] == p.source[l - 1u], "reuse reads its group's maker");
            CHECK(FakeSpec::in(firsts, p.source[l]), "maker is a group first");
        }
        CHECK(banz::core::kv_group_reads_list(p.source, l) == (p.role[l] == KvGroupRole::kReuse), "reads_list");
    }
    CHECK(p.source[7] == 2u && p.source[13] == 8u && p.source[23] == 20u && p.source[39] == 36u, "group edges");
}

void test_layer_whose_picks_differ_is_refused() {
    const FakeSpec s    = first_model_shape();
    auto           keys = bound_keys(s);
    keys[5].list_va += 0x40ULL; // L5 attends another list than its group's
    const KvGroupPlan p = banz::core::kv_group_plan(banz::core::kv_group_facts_from_spec(s, 40u, true), keys);
    CHECK(p.role[5] == KvGroupRole::kRefused && p.source[5] == 5u, "L5 makes its own list");
    CHECK(p.why[5] == banz::core::KvGroupRefusal::kPicksDiffer, "named: picks differ");
    CHECK(std::string(banz::core::kv_group_refusal_name(p.why[5])) == "picks_differ", "refusal name");
    // L5's own list replaced the group's in the shared buffer, so L6 must not read L2's: it makes a new one.
    CHECK(p.role[6] == KvGroupRole::kFirst && p.source[6] == 6u, "layer after a refused one starts over");
    CHECK(p.source[7] == 6u, "and the rest read the new maker");
    CHECK(p.refused == 1u && p.reuse == 28u, "counts");
}

void test_layer_whose_tables_differ_is_refused() {
    const FakeSpec s    = first_model_shape();
    auto           keys = bound_keys(s);
    keys[30].block_table_va += 0x1000ULL;
    keys[33].num_cache_blocks = 2048u;
    const KvGroupPlan p = banz::core::kv_group_plan(banz::core::kv_group_facts_from_spec(s, 40u, true), keys);
    CHECK(p.role[30] == KvGroupRole::kRefused && p.why[30] == banz::core::KvGroupRefusal::kBindingDiffers,
          "block table differs");
    CHECK(p.role[33] == KvGroupRole::kRefused && p.why[33] == banz::core::KvGroupRefusal::kBindingDiffers,
          "pool differs");
    CHECK(p.role[31] == KvGroupRole::kFirst, "starts over after a refused layer");
}

void test_seq_meta_address_alone_does_not_refuse() {
    // Every layer has a seq_meta slice of its own; its bytes follow window and ratio, which the spec and the bound
    // window cover. Only the address differs, so it must not split a group.
    const FakeSpec s = first_model_shape();
    auto           keys = bound_keys(s);
    for (auto& k : keys) k.seq_meta_va += 0x7000ULL;
    const KvGroupPlan p = banz::core::kv_group_plan(banz::core::kv_group_facts_from_spec(s, 40u, true), keys);
    CHECK(p.reuse == 30u, "seq_meta addresses do not split groups");
    keys[9].window = 64u;
    const KvGroupPlan q = banz::core::kv_group_plan(banz::core::kv_group_facts_from_spec(s, 40u, true), keys);
    CHECK(q.role[9] == KvGroupRole::kRefused, "another window changes seq_meta bytes: refused");
}

void test_spec_without_shared_lists_shares_nothing() {
    const FakeSpec s = first_model_shape();
    const KvGroupPlan p = banz::core::kv_group_plan(banz::core::kv_group_facts_from_spec(s, 40u, false), bound_keys(s));
    CHECK(p.reuse == 0u && p.groups == 0u, "no indexer: every layer lists alone");
    FakeSpec r = first_model_shape();
    r.ratios[5] = 1u; // ratio differs from its kv source's group
    const KvGroupPlan q = banz::core::kv_group_plan(banz::core::kv_group_facts_from_spec(r, 40u, true), bound_keys(r));
    CHECK(q.role[5] == KvGroupRole::kFirst && q.role[6] == KvGroupRole::kFirst, "ratio change starts a group");
    CHECK(q.source[7] == 6u, "same ratio again joins the run after it");
}

void test_returning_group_starts_over() {
    // A spec key that comes back after another group never reads the old list (it was overwritten).
    std::vector<KvGroupSpecFacts> f(5u);
    for (auto& x : f) x = KvGroupSpecFacts{2, 2, 1u};
    f[2] = KvGroupSpecFacts{8, 8, 1u};
    std::vector<CardAttnListKey> keys(5u, bound_key(first_model_shape(), 3u));
    keys[2].list_va = 0x900000000ULL;
    const KvGroupPlan p = banz::core::kv_group_plan(f, keys);
    CHECK(p.source[3] == 3u && p.role[3] == KvGroupRole::kFirst, "returning group makes its list again");
    CHECK(p.source[4] == 3u, "then reads it");
}

void test_bad_input_shares_nothing() {
    const FakeSpec s = first_model_shape();
    auto           keys = bound_keys(s);
    keys.pop_back();
    const KvGroupPlan p = banz::core::kv_group_plan(banz::core::kv_group_facts_from_spec(s, 40u, true), keys);
    CHECK(p.reuse == 0u && p.source.size() == 40u, "length mismatch: every layer its own list");
    CHECK(!banz::core::kv_group_reads_list({}, 3u), "empty plan reads nothing");
    CHECK(!banz::core::kv_group_reads_list({0u, 0u}, 5u), "past the plan reads nothing");
    auto zero = bound_keys(s);
    zero[4].list_va = 0ULL;
    zero[3].list_va = 0ULL;
    const KvGroupPlan q = banz::core::kv_group_plan(banz::core::kv_group_facts_from_spec(s, 40u, true), zero);
    CHECK(q.role[4] != KvGroupRole::kReuse, "unbound list never shares");
}

void test_restart_when_a_maker_falls_back() {
    std::vector<uint32_t> src = {0u, 1u, 1u, 1u, 4u, 4u};
    banz::core::kv_group_restart(src, 2u);
    CHECK(src == (std::vector<uint32_t>{0u, 1u, 2u, 2u, 4u, 4u}), "layer 2 makes the lists, layer 3 reads them");
    banz::core::kv_group_restart(src, 9u);
    CHECK(src.size() == 6u && src[5] == 4u, "past the end: unchanged");
    banz::core::kv_group_restart(src, 4u);
    CHECK(src[4] == 4u && src[5] == 4u, "a maker stays a maker");
}

// The card form (card_attn.hpp) keys a run by the seq_meta ADDRESS too, and every bound layer has a slice of its own,
// so its runs hold one layer each. With the switch on it groups as this table does.
void test_card_form_groups_despite_own_seq_meta_slices() {
    const FakeSpec s    = first_model_shape();
    const auto     keys = bound_keys(s); // seq_meta at its own address per layer, as the session binds it
    unsetenv(banz::core::kEnvAttnGroupKeys);
    CHECK(banz::core::card_attn_source_count(banz::core::kv_group_card_sources(keys)) == 40u,
          "off: today's card form, one list maker a layer");
    setenv(banz::core::kEnvAttnGroupKeys, "1", 1);
    const auto src = banz::core::kv_group_card_sources(keys);
    CHECK(banz::core::card_attn_source_count(src) == 10u, "on: two window layers and eight groups");
    const KvGroupPlan p = banz::core::kv_group_plan(banz::core::kv_group_facts_from_spec(s, 40u, true), keys);
    for (uint32_t l = 2u; l < 40u; ++l) CHECK(src[l] == p.source[l], "same runs as the spec table");
    auto moved = keys;
    moved[5].list_va += 0x40ULL;
    const auto m = banz::core::kv_group_card_sources(moved);
    CHECK(m[5] == 5u && m[6] == 6u && m[7] == 6u, "other picks make their own list, the next one starts over");
    unsetenv(banz::core::kEnvAttnGroupKeys);
}

void test_switch() {
    unsetenv(banz::core::kEnvAttnGroupKeys);
    CHECK(!banz::core::attn_group_keys_on(), "unset off");
    setenv(banz::core::kEnvAttnGroupKeys, "0", 1);
    CHECK(!banz::core::attn_group_keys_on(), "0 off");
    setenv(banz::core::kEnvAttnGroupKeys, "10", 1);
    CHECK(!banz::core::attn_group_keys_on(), "10 off");
    setenv(banz::core::kEnvAttnGroupKeys, "1", 1);
    CHECK(banz::core::attn_group_keys_on(), "1 on");
    unsetenv(banz::core::kEnvAttnGroupKeys);
}

} // namespace

int main() {
    test_groups_from_the_spec();
    test_layer_whose_picks_differ_is_refused();
    test_layer_whose_tables_differ_is_refused();
    test_seq_meta_address_alone_does_not_refuse();
    test_spec_without_shared_lists_shares_nothing();
    test_returning_group_starts_over();
    test_bad_input_shares_nothing();
    test_restart_when_a_maker_falls_back();
    test_card_form_groups_despite_own_seq_meta_slices();
    test_switch();
    std::printf("test_core_kv_group_keys: %s (%d failed)\n", g_fail == 0 ? "all passed" : "FAILED", g_fail);
    return g_fail == 0 ? 0 : 1;
}
