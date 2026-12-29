// CPU proof for qwen4_long_batch.hpp long_step: steps at chat counts outside the draft pay table give the answers of
// cc32d3a's gate code AND leave every chat's drafter in the same state (has one, or lost one to a plain step), also
// right after a phase inside the table; the pay rule keeps the long rule's chat cap, its slow guard and DF2_REARM.
// Live runs BANZ_QWEN4_BDF2_LONG=2any; the pay arm runs 3any with the table for 3 chats.
#include "banz/core/draft_pay.hpp"
#include "banz/qwen4_long_batch.hpp"

#include <cstdio>
#include <map>
#include <vector>

namespace lb = banz::qwen4::long_batch;
namespace dp = banz::core::draft_pay;
static int failures = 0;
static void check(bool ok, const char* what) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what);
    failures += !ok;
}

// cc32d3a's long_chats_may_draft after check_path, word for word: open, and the rearm it does.
static lb::LongStep reference(lb::Gate& gate, size_t chats, uint64_t group, lb::CheckPath path, bool rearm_on) {
    const bool open = gate.may_join(chats, group, path);
    if (!rearm_on || !gate.take_rearm()) return {open, false, false};
    return {open, true, false};
}

struct Lcg {
    uint64_t s;
    uint32_t next(uint32_t n) {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        return uint32_t((s >> 33) % n);
    }
};

// Chat sets that nest, so a pair comes back after a third chat joined and left.
static const std::vector<std::vector<uint64_t>> kSets{
    {1, 2}, {1, 2, 3}, {1, 2}, {1, 2, 3, 4}, {1, 2, 3, 4, 5, 6, 7, 8}, {2, 3}, {2, 3, 4}, {5, 6, 7, 8, 9},
    {5, 6, 7, 8, 9, 10}, {1, 2, 3, 4, 5, 6, 7}, {9, 10}, {9, 10, 11}, {4, 5, 6, 7}, {1, 3}, {3, 4, 5}, {3, 4}};

static uint64_t group_of(const std::vector<uint64_t>& ids) {
    uint64_t g = 14695981039346656037ULL;
    for (const uint64_t id : ids) g = (g ^ (id + 1u)) * 1099511628211ULL;
    return g;
}

// One side of the run: its gate and each chat's drafter (true: has one; false: a plain step took it).
struct Side {
    lb::Gate gate;
    std::map<uint64_t, bool> drafter;
    // The runner's step: rearm gives lost drafters back, the group drafts together when open and all have one, else a
    // plain step takes every drafter. A check the group took is timed by the gate. Returns true when it drafted.
    bool apply(const lb::LongStep& a, const std::vector<uint64_t>& ids, double ms) {
        bool all = true;
        for (const uint64_t id : ids) {
            auto it = drafter.emplace(id, true).first;
            if (a.rearm) it->second = true;
            all = all && it->second;
        }
        const bool drafted = a.open && all;
        for (const uint64_t id : ids) drafter[id] = drafted;
        if (drafted) gate.checked(ms);
        return drafted;
    }
};

struct Tally { uint32_t compared = 0u, answers = 0u, states = 0u, after_phase = 0u, inside_open = 0u; };

static Tally run_mixed(uint32_t ref_cap, uint32_t new_cap, bool rearm_on, const dp::Table* pay, uint32_t steps) {
    Side ref{lb::Gate(ref_cap), {}}, now{lb::Gate(new_cap), {}};
    Lcg rng{ref_cap * 7919u + new_cap * 31u + (rearm_on ? 1u : 0u) + (pay ? 2u : 0u)};
    Tally t;
    bool in_phase = false;
    for (uint32_t i = 0u; i < steps;) {
        const auto& ids = kSets[rng.next(uint32_t(kSets.size()))];
        const uint32_t run = 1u + rng.next(40u);
        for (uint32_t k = 0u; k < run && i < steps; ++k, ++i) {
            const auto path = rng.next(5u) == 0u ? lb::CheckPath::kAllTokens : lb::CheckPath::kOneChain;
            const bool pay_says = rng.next(3u) != 0u;
            const double ms = rng.next(30u) == 0u ? 75.0 : 15.0 + double(rng.next(40u));
            const auto a = reference(ref.gate, ids.size(), group_of(ids), path, rearm_on);
            const auto b = lb::long_step(now.gate, pay, ids.size(), group_of(ids), path, rearm_on, [&] { return pay_says; });
            ref.apply(a, ids, ms);
            now.apply(b, ids, ms);
            const bool inside = pay != nullptr && pay->has(ids.size());
            if (inside) {
                in_phase = true;
                t.inside_open += b.open ? 1u : 0u;
                continue;
            }
            ++t.compared;
            t.answers += (a.open != b.open || a.rearm != b.rearm || b.by_pay) ? 1u : 0u;
            bool same = true;
            for (const uint64_t id : ids) same = same && ref.drafter[id] == now.drafter[id];
            t.states += same ? 0u : 1u;
            t.after_phase += in_phase ? 1u : 0u;
            in_phase = false;
        }
    }
    return t;
}

static void outside_the_table() {
    const auto three = dp::parse_table("3:2.1,3@24576:2.2;try=3");
    const Tally t = run_mixed(2u, 3u, true, &*three, 60000u);
    char what[200];
    std::snprintf(what, sizeof(what),
                  "live 2any against 3any with the table for 3: %u answers and %u drafter states differ in %u steps at 1, 2 and 4 to 8 "
                  "chats (%u right after a 3 chat phase)", t.answers, t.states, t.compared, t.after_phase);
    check(t.answers == 0u && t.states == 0u && t.compared > 40000u && t.after_phase > 300u, what);
}

static void without_a_table() {
    for (const bool rearm : {false, true}) {
        const Tally t = run_mixed(2u, 2u, rearm, nullptr, 30000u);
        check(t.answers == 0u && t.states == 0u && t.compared == 30000u, rearm ? "no table, rearm on: every step as cc32d3a"
                                                                              : "no table, rearm off: every step as cc32d3a");
    }
}

static void rearm_off_keeps_table_counts_plain() {
    const auto three = dp::parse_table("3:2.1;try=3");
    const Tally t = run_mixed(2u, 3u, false, &*three, 60000u);
    check(t.answers == 0u && t.states == 0u && t.inside_open == 0u && t.compared > 40000u,
          "DF2_REARM off: table counts stay plain (as live 2any), every other step and drafter as cc32d3a");
}

static void cap_and_slow_guard() {
    const auto three = dp::parse_table("3:2.1;try=3");
    const std::vector<uint64_t> ids{1u, 2u, 3u};
    bool asked = false;
    lb::Gate two(2u);
    const auto capped = lb::long_step(two, &*three, 3u, group_of(ids), lb::CheckPath::kOneChain, true, [&] { return asked = true; });
    check(!capped.open && !asked, "a table count above BDF2_LONG's cap never opens and the rule is not asked");
    lb::Gate gate(3u);
    const auto first = lb::long_step(gate, &*three, 3u, group_of(ids), lb::CheckPath::kOneChain, true, [] { return true; });
    check(first.open && first.rearm && first.by_pay, "inside the cap: the pay rule opens and gives drafters back");
    gate.checked(75.0);
    gate.checked(75.0);
    asked = false;
    const auto slow = lb::long_step(gate, &*three, 3u, group_of(ids), lb::CheckPath::kOneChain, true, [&] { return asked = true; });
    check(!slow.open && !asked, "two slow checks in a row close the group for the pay rule too");
    asked = false;
    lb::Gate fresh(3u);
    const auto all = lb::long_step(fresh, &*three, 3u, group_of(ids), lb::CheckPath::kAllTokens, true, [&] { return asked = true; });
    check(!all.open && !asked, "a check that would read every token is not asked about");
}

// Review 12-23: Gate::take_rearm gives a group its drafters back once; the pay rule's plain stretches take them again
// and again. Each plain to batch turn of the rule must give them back: yes, no, yes, no, yes in one group all draft.
static void rearm_at_every_turn_back() {
    const auto three = dp::parse_table("3:2.1;try=3");
    const std::vector<uint64_t> ids{1u, 2u, 3u};
    Side side{lb::Gate(3u), {}};
    const bool says[] = {true, false, true, false, true, true};
    uint32_t drafted_yes = 0u, plain_no = 0u;
    for (const bool yes : says) {
        const auto a = lb::long_step(side.gate, &*three, 3u, group_of(ids), lb::CheckPath::kOneChain, true, [&] { return yes; });
        const bool drafted = side.apply(a, ids, 20.0);
        drafted_yes += (yes && drafted) ? 1u : 0u;
        plain_no += (!yes && !drafted) ? 1u : 0u;
    }
    check(drafted_yes == 4u && plain_no == 2u, "yes, no, yes, no, yes, yes in one group: every yes drafts (drafters back each turn)");
}

int main() {
    rearm_at_every_turn_back();
    outside_the_table();
    without_a_table();
    rearm_off_keeps_table_counts_plain();
    cap_and_slow_guard();
    std::printf("%s (%d failed)\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
