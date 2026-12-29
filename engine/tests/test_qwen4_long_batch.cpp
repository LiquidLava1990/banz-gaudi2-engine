// CPU test of which long chats may draft and be checked together (BANZ_QWEN4_BDF2_LONG), against the steps card 6 measured on
// 2026-12-22 (batch_draft_open_20261222_184441): 24 groups of 2 to 8 chats of 40,600 tokens, by the slots in the order they were read.
#include "banz/qwen4_long_batch.hpp"
#include "banz/qwen4_slot_table.hpp"

#include <cstdio>

namespace lb = banz::qwen4::long_batch;
using banz::qwen4::idx_rule::Coverage;
static int failures = 0;
static void check(bool ok, const char* what) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what);
    failures += !ok;
}

struct CardCase { const char* name; std::vector<uint32_t> read_order; std::vector<double> step_ms; };  // step_ms[i]: i + 2 chats
static const std::vector<CardCase> kCard{
    {"guide 2", {0u, 1u}, {23.5}},
    {"math 2", {0u, 1u}, {23.4}},
    {"guide 4", {0u, 2u, 3u, 1u}, {164.5, 170.9, 198.8}},
    {"math 4", {0u, 1u, 2u, 3u}, {24.9, 28.5, 37.9}},
    {"guide 8", {0u, 6u, 7u, 2u, 3u, 4u, 5u, 1u}, {164.5, 170.8, 247.1, 323.3, 328.5, 405.9, 297.9}},
    {"math 8", {0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u}, {24.9, 28.3, 39.7, 42.5, 44.7, 57.5, 57.6}},
    {"read", {0u, 1u, 2u}, {24.7, 27.6}}};
static constexpr uint32_t kPrompt = 40616u, kRows = 4u, kStepsEach = 10u;

// One step of all chats of `group`; returns the path it took.
static lb::CheckPath step(const std::vector<uint32_t>& group, std::vector<uint32_t>& pos, Coverage& keys, bool old_path_writes_keys) {
    std::vector<uint32_t> at;
    for (const uint32_t s : group) at.push_back(pos[s]);
    const lb::CheckPath path = lb::check_path(group, at, keys);
    for (const uint32_t s : group) {
        if (path != lb::CheckPath::kOldPath || old_path_writes_keys) keys.wrote(s, pos[s], kRows);
        pos[s] += kRows;
    }
    return path;
}

// Reads the chats in order and lets each group take steps, all chats together. Returns the path of every group's last step.
static std::vector<lb::CheckPath> replay(const std::vector<uint32_t>& order, bool old_path_writes_keys) {
    Coverage keys;
    keys.configure(8u);
    std::vector<uint32_t> pos(8u, 0u), group;
    std::vector<lb::CheckPath> out;
    for (const uint32_t slot : order) {
        keys.wrote(slot, 0u, kPrompt);
        pos[slot] = kPrompt;
        group.insert(std::upper_bound(group.begin(), group.end(), slot), slot);
        lb::CheckPath path = lb::CheckPath::kOneChain;
        for (uint32_t i = 0u; i < kStepsEach; ++i) path = step(group, pos, keys, old_path_writes_keys);
        if (group.size() > 1u) out.push_back(path);
    }
    return out;
}

static void explains_the_card() {
    size_t groups = 0u, right = 0u;
    for (const CardCase& c : kCard) {
        const auto paths = replay(c.read_order, false);
        for (size_t i = 0u; i < paths.size(); ++i, ++groups) {
            const bool same = (paths[i] == lb::CheckPath::kOneChain) == (c.step_ms[i] < 100.0);
            right += same;
            if (!same) std::printf("  %s, %zu chats: %.1f ms\n", c.name, i + 2u, c.step_ms[i]);
        }
    }
    check(groups == 24u && right == groups, "slots and missing keys explain all 24 measured groups");
    check(replay(kCard[2].read_order, false).back() == lb::CheckPath::kAllTokens,
          "slots 0 to 3, but chats that lost keys on the way: every token is read");
    check(replay(kCard[2].read_order, true).back() == lb::CheckPath::kOneChain,
          "with keys written on the old path the four chats are fast again");
}

static void who_may_join() {
    lb::Gate two(2u), off(0u);
    const auto fast = lb::CheckPath::kOneChain;
    check(two.may_join(2u, 7u, fast), "two chats on the one chain draft together");
    check(!two.may_join(3u, 8u, fast), "three chats stay plain at a limit of two");
    check(!two.may_join(2u, 7u, lb::CheckPath::kOldPath), "chats outside slots 0 and 1 stay plain");
    check(!two.may_join(2u, 7u, lb::CheckPath::kAllTokens), "chats without all keys stay plain");
    check(!off.may_join(2u, 7u, fast), "off by default");
}

static void slow_checks_end_the_group() {
    const auto fast = lb::CheckPath::kOneChain;
    lb::Gate g(2u);
    g.may_join(2u, 7u, fast);
    g.checked(90.0);
    check(g.may_join(2u, 7u, fast), "one slow check may be the first use of a chain");
    g.checked(20.0);
    g.checked(90.0);
    check(g.may_join(2u, 7u, fast), "a fast check in between starts the count again");
    g.checked(90.0);
    check(!g.may_join(2u, 7u, fast), "two slow checks in a row: this group stays plain");
    check(g.may_join(2u, 8u, fast), "another group starts afresh");
}

static void drafters_come_back_once() {
    const auto fast = lb::CheckPath::kOneChain;
    lb::Gate g(2u);
    check(g.may_join(2u, 7u, fast) && g.take_rearm() && !g.take_rearm(), "one re-arm for each new group");
    check(g.may_join(2u, 7u, fast) && !g.take_rearm(), "not again while the group stays the same");
    check(!g.may_join(3u, 9u, fast) && !g.take_rearm(), "never for a group that stays plain");
    check(g.may_join(2u, 7u, fast) && g.take_rearm(), "again after a third chat came and went");
}

static void reads_the_switch() {
    const auto same = [](const char* text, uint32_t most, bool any) {
        const auto r = lb::parse_rule(text);
        return r && r->most_chats == most && r->any_slot == any;
    };
    check(same(nullptr, 0u, false) && same("", 0u, false) && same("0", 0u, false), "not set: off");
    check(same("2", 2u, false), "2: pairs in slots 0 and 1, as in release q4z");
    check(same("2any", 2u, true) && same("8any", 8u, true), "8any: up to 8 chats in any slots");
    check(!lb::parse_rule("9any") && !lb::parse_rule("any") && !lb::parse_rule("2x") && !lb::parse_rule("-1") && !lb::parse_rule("99999999999"),
          "anything else is refused, not guessed");
}

static void any_slot_paths() {
    Coverage keys;
    keys.configure(8u);
    for (const uint32_t s : {0u, 2u, 7u}) keys.wrote(s, 0u, kPrompt);
    check(lb::check_path({0u, 2u}, {kPrompt, kPrompt}, keys, true) == lb::CheckPath::kOneChain, "slots 0 and 2 on the one chain");
    check(lb::check_path({2u, 7u}, {kPrompt, kPrompt}, keys, true) == lb::CheckPath::kOneChain, "slots 2 and 7 on the one chain");
    check(lb::check_path({0u, 3u}, {kPrompt, kPrompt}, keys, true) == lb::CheckPath::kAllTokens, "a chat without keys still reads all tokens");
    check(lb::check_path({0u, 2u}, {kPrompt, kPrompt}, keys, false) == lb::CheckPath::kOldPath, "without the switch: today's path");
}

// A small card: every slot owns its state, the chain sees rows. Each row must read the state of its own chat and write into its own slot.
static void rows_reach_their_own_slot() {
    namespace st = banz::qwen4::slot_table;
    constexpr uint32_t kSeq = 100u, kTokens = 4u;
    const std::vector<uint32_t> slots{1u, 4u, 6u}, pos{10u, 96u, 0u};
    check(st::in_order({0u, 1u, 2u}) && !st::in_order(slots) && !st::in_order({1u, 0u}), "in order means row b is slot b");
    const auto rows = st::kv_rows(slots, pos, kTokens, kSeq);
    check(rows == std::vector<int32_t>({110, 111, 112, 113, 496, 497, 498, 499, 600, 601, 602, 603}), "keys and values go to slot times length plus position");
    const auto table = st::conv_rows(slots, 8u, 3u, [](uint32_t slot) { return slot * 8u; }, [](uint32_t) { return 2u; });
    check(table.size() == 24u && table[0] == 8 && table[1] == 9 && table[2] == -1 && table[8] == 32 && table[16] == 48 && table[23] == -1,
          "each chat saves its convolution state into its own spare rows, and only as many as it owns");
    std::vector<uint32_t> per_slot(8u), bank(st::kMostChats, 99u);
    for (uint32_t s = 0u; s < 8u; ++s) per_slot[s] = 1000u + s;
    for (const auto& c : st::copies(slots)) bank[c.row] = per_slot[c.slot];
    check(bank[0] == 1001u && bank[1] == 1004u && bank[2] == 1006u && bank[3] == 99u, "row b of the bank holds the state of the chat in row b");
}

int main() {
    explains_the_card();
    reads_the_switch();
    any_slot_paths();
    rows_reach_their_own_slot();
    who_may_join();
    slow_checks_end_the_group();
    drafters_come_back_once();
    std::printf("long batch: %d failed\n", failures);
    return failures != 0;
}
