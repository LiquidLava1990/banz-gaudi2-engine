// CPU test of the common core's draft pay rule (banz/core/draft_pay.hpp): when a batched draft check pays for the
// chats writing now, what a text that never pays spends, chats that join or end, and the counter line.
#include "banz/core/draft_pay.hpp"

#include <cstdio>
#include <cstring>
#include <vector>

namespace dp = banz::core::draft_pay;
static int failures = 0;
static void check(bool ok, const char* what) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what);
    failures += !ok;
}

static dp::Table table() { return *dp::parse_table("3:2.2,4:2.9,5:3.1,6:2.9,7:4.5,8:4.5;try=6"); }

// `steps` steps of `ids`; each batched step keeps `kept` per chat. Returns the batched steps.
static uint32_t run(dp::Switch& s, const std::vector<uint64_t>& ids, uint32_t kept, uint32_t steps) {
    uint32_t batched = 0u;
    for (uint32_t i = 0u; i < steps; ++i) {
        if (!s.step(ids)) continue;
        s.checked(ids, std::vector<uint32_t>(ids.size(), kept));
        ++batched;
    }
    return batched;
}

static void parses() {
    const auto t = dp::parse_table("3:2.2,8:4.5;try=6");
    check(t && t->need_at(3u, 0u) == 220u && t->need_at(8u, 99999u) == 450u && !t->has(4u) && t->most_try == 6u,
          "a table with a try count parses");
    check(dp::parse_table("4:29") && dp::parse_table("4:29")->need_at(4u, 0u) == 2900u && dp::parse_table("4:29")->most_try == 0u,
          "whole tokens parse; no try count: never try");
    const char* bad[] = {"",           "2:2.0",       "1:1.5",          "9:3.0",       "3:",           "3:x",
                         "3:0.5",      "3:65",        "3:2.25",         "3:2.2,",      "3:2.2;try=9",  "3:2.2;tr=3",
                         "32.2",       "3:2.2;try=6;", "3@100:2.2",     "3:2.1,3@0:2.2", "3:2,3@9:2,3@8:2", "3:2,3@x:2",
                         "3:2,3@1:2,3@2:2,3@3:2,3@4:2", "3:2,3:2.2", "3:2,3@12345678:2"};
    bool all = true;
    for (const char* b : bad) all = all && !dp::parse_table(b);
    check(all, "malformed tables, 1 or 2 chats, counts past 8 and steps out of order are refused");
}

static void need_by_context() {
    const auto t = dp::parse_table("3:2.1,3@24576:2.2;try=3");
    check(t && t->need_at(3u, 8192u) == 210u && t->need_at(3u, 24575u) == 210u && t->need_at(3u, 24576u) == 220u &&
              t->need_at(3u, 40000u) == 220u && !t->has(4u),
          "the need steps up with the longest chat's context");
    check(dp::decide({3u, true, 230u, 0u, 8192u}, *t).batch && !dp::decide({3u, true, 230u, 0u, 8192u}, *t).tried,
          "2.30 pays at 8K (2.10 + 0.20)");
    const auto at40 = dp::decide({3u, true, 230u, 0u, 40000u}, *t);
    check(at40.batch && at40.tried && at40.backoff == dp::kBackoff, "the same kept counts at 40K: only a try");
    dp::Switch s(*t);
    const std::vector<uint64_t> ids{1u, 2u, 3u};
    for (uint32_t i = 0u; i < 4u; ++i) {
        if (s.step(ids, 8192u)) s.checked(ids, {2u, 2u, 3u});  // mean of means 2.33
    }
    check(s.step(ids, 8192u) && s.backoff() == 0u, "the switch passes the context on: pays at 8K");
    check(s.step(ids, 30000u) && s.backoff() == dp::kBackoff, "and tries at 30K");
}

static void pure_rule() {
    const dp::Table t = table();
    check(!dp::decide({2u, true, 900u, 0u}, t).batch, "no entry for 2 chats: never through this rule");
    check(dp::decide({3u, true, 240u, 0u}, t).batch, "3 chats keeping need + margin batch");
    const auto low = dp::decide({3u, true, 239u, 0u}, t);
    check(low.batch && low.backoff == dp::kBackoff, "just under: one try, then the backoff");
    const auto wait = dp::decide({3u, true, 239u, 5u}, t);
    check(!wait.batch && wait.backoff == 4u, "a backoff counts down on plain steps");
    check(dp::decide({3u, true, 240u, 5u}, t).batch, "a mean that pays ends a backoff");
    check(dp::decide({4u, false, 0u, 0u}, t).batch, "no mean yet at 4 chats: batch to learn");
    check(!dp::decide({7u, false, 0u, 0u}, t).batch, "no mean yet at 7 chats: plain, no try past the try count");
    check(!dp::decide({8u, true, 469u, 0u}, t).batch, "not paying at 8 chats: plain, no check spent");
    check(dp::decide({8u, true, 470u, 0u}, t).batch, "paying at 8 chats: batch");
}

static void pays() {
    dp::Switch s(table());
    check(run(s, {1u, 2u, 3u}, 4u, 200u) == 200u, "a group that pays batches every step");
    check(s.counts(3u).switches == 0u, "and never switches");
}

static void never_pays() {
    dp::Switch s(table());
    const uint32_t b = run(s, {1u, 2u, 3u, 4u}, 1u, 5u + 10u * (dp::kBackoff + 1u));
    check(b == dp::kWarmup + 1u + 10u, "never pays: warmup + 1 checks, then one in each backoff + 1 steps");
    dp::Switch s8(table());
    check(run(s8, {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u}, 1u, 500u) == 0u, "never pays at 8 chats: no check at all");
}

static void flips() {
    dp::Switch s(table());
    const std::vector<uint64_t> ids{1u, 2u, 3u};
    check(run(s, ids, 4u, 20u) == 20u, "pays first");
    uint32_t bad = 0u;  // checks of 1 replace the 4s: under 2.40 after 9, then the try
    while (bad < 32u && s.step(ids)) {
        s.checked(ids, {1u, 1u, 1u});
        ++bad;
    }
    check(bad == 10u && s.backoff() == dp::kBackoff - 1u, "turns plain once the window mean falls short, after one try");
    run(s, ids, 8u, 200u);  // two tries of 8 lift the mean back over 2.40
    check(s.step(ids) && s.backoff() == 0u, "flips back to batching once the kept counts pay again");
    check(s.counts(3u).switches == 4u, "each flip is counted");
}

static void join_middle() {
    dp::Switch s(table());
    run(s, {1u, 2u, 3u}, 4u, 20u);
    const std::vector<uint64_t> four{1u, 2u, 3u, 9u};
    check(s.step(four), "a chat joins: the others' means decide at the new count's need");
    dp::Switch low(table());
    check(run(low, {1u, 2u, 3u}, 3u, 30u) == 30u, "3.00 pays at 3 chats");
    check(low.step(four), "a join to a count that needs 3.30: one try");
    low.checked(four, {3u, 3u, 3u, 3u});
    check(!low.step(four), "then plain");
    check(low.counts(4u).steps == 2u && low.counts(3u).steps == 30u, "steps are counted by the count that took them");
}

static void chat_ends() {
    dp::Switch t(*dp::parse_table("3:2.2,4:3.1;try=6"));
    const std::vector<uint64_t> four{1u, 2u, 3u, 4u};
    for (uint32_t i = 0u; i < 5u; ++i) {
        if (t.step(four)) t.checked(four, {4u, 4u, 4u, 1u});
    }
    check(!t.step(four), "one chat that keeps 1 holds four back (mean of means 3.25 against 3.30)");
    check(t.step({1u, 2u, 3u}), "it ends: the rest keep their means and batch");
    check(t.step({1u, 2u, 3u, 9u}), "a new chat joins on their means");
    check(t.step(four) && t.backoff() == 0u, "an id back after its end starts with no counts (pays, no try)");
}

static void counter_line() {
    dp::Switch s(table());
    run(s, {1u, 2u, 3u}, 3u, 10u);
    char buf[256];
    const size_t n = s.format(buf, sizeof(buf));
    check(n == std::strlen(buf) && std::strcmp(buf, " c3=10/10/0/3.00/0/4") == 0,
          "the counter line: steps, batched, plain, kept, switches, tried (4 learning checks)");
    char tiny[6];
    check(s.format(tiny, sizeof(tiny)) == 5u && std::strlen(tiny) == 5u, "a short buffer is cut, not overrun");
}

int main() {
    parses();
    pure_rule();
    need_by_context();
    pays();
    never_pays();
    flips();
    join_middle();
    chat_ends();
    counter_line();
    std::printf("%s (%d failed)\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
