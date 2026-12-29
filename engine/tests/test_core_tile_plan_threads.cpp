// Core tile plan build threads (engine/include/banz/core/attention/tile_plan_threads.hpp). Today's rule pools the
// build of one attention tile plan from 4 query chunks and 64 rows; BANZ_TILE_PLAN_SMALL_POOL=1 also pools the
// smaller plans of 2 chunks or more (48 rows: 3 chunks on 3 threads instead of 1, while every card waits for the
// plan), on at most BANZ_TILE_PLAN_SMALL_THREADS threads (1 to 16, default 3), because every pooled plan wakes that
// many threads on a server that runs other models beside.
// Checks: the off rule equals the rule it replaces at every chunk count to 128 and row count to 2,048; the small
// rule; the thread setting caps only the smaller plans (the wide plans stay as today at every setting) and 1 equals
// the off rule; the setting reads 1 to 16 and nothing else; only "1" turns the switch on; the attention file calls
// the core rule at both places and holds no copy of the old rule (hook point; the file path is the argument, so a
// move of the file moves only the CMake line).
// Usage: test_core_tile_plan_threads <attention file>
#include "banz/core/attention/tile_plan_threads.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>

namespace {

namespace ca = banz::core::attention;

int g_checks = 0;
int g_failures = 0;

constexpr uint32_t kPool = 16u;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (ok) return;
    ++g_failures;
    std::printf("FAIL %s\n", what.c_str());
}

// The rule as the attention file held it twice (pool warm up and build) before it moved into the core.
uint32_t old_rule(uint32_t chunks, uint32_t rows, uint32_t max_threads) {
    return (chunks >= 4u && rows >= 64u) ? std::min<uint32_t>(max_threads, chunks) : 1u;
}

uint32_t old_rule_16(uint32_t chunks, uint32_t rows) { return old_rule(chunks, rows, kPool); }

// Points (chunks to 128, rows to 2,048) where `rule` differs from `want`.
template <typename Want>
uint32_t diffs_against(ca::PlanPoolRule rule, Want want) {
    uint32_t diffs = 0u;
    for (uint32_t c = 0u; c <= 128u; ++c) {
        for (uint32_t r = 0u; r <= 2048u; ++r) {
            if (ca::plan_build_threads(c, r, kPool, rule) != want(c, r)) ++diffs;
        }
    }
    return diffs;
}

void off_rule_is_old_rule() {
    const uint32_t diffs = diffs_against(ca::kPlanPoolRuleWide, old_rule_16);
    check(diffs == 0u, "off rule differs from the old rule at " + std::to_string(diffs) + " points");
}

void small_rule() {
    const auto t = [](uint32_t c, uint32_t r, uint32_t pool) {
        return ca::plan_build_threads(c, r, pool, ca::kPlanPoolRuleSmall);
    };
    check(ca::kPlanPoolRuleSmall.small_threads == 3u, "default small rule: 3 threads");
    check(t(3u, 48u, kPool) == 3u, "48 rows, 3 chunks: 3 threads");
    check(t(3u, 42u, kPool) == 3u, "42 rows, 3 chunks: 3 threads");
    check(t(2u, 32u, kPool) == 2u, "32 rows, 2 chunks: 2 threads");
    check(t(4u, 60u, kPool) == 3u, "60 rows, 4 chunks: below 64 rows, 3 threads");
    check(t(6u, 48u, kPool) == 3u, "48 rows in 6 chunks of 8: 3 threads");
    check(t(1u, 16u, kPool) == 1u, "one chunk: one thread");
    check(t(0u, 0u, kPool) == 1u, "no chunk: one thread");
    check(t(4u, 64u, kPool) == 4u, "64 rows, 4 chunks: as today");
    check(t(40u, 640u, kPool) == 16u, "40 chunks: the pool size");
    check(t(3u, 48u, 2u) == 2u, "pool of two: two threads");
    check(t(3u, 48u, 1u) == 1u, "pool of one: one thread");
    check(t(3u, 48u, 0u) == 1u, "pool of none: one thread");
}

// Every setting 1 to 16: the wide plans as today, a smaller plan on min(setting, chunks) threads, 1 as the off rule.
void small_threads_setting() {
    for (uint32_t n = 1u; n <= ca::kPlanThreadsMax; ++n) {
        const ca::PlanPoolRule rule = ca::small_pool_rule(n);
        const uint32_t diffs = diffs_against(rule, [n](uint32_t c, uint32_t r) {
            if (c >= 4u && r >= 64u) return old_rule_16(c, r);
            return c < 2u ? 1u : std::min(n, c);
        });
        check(diffs == 0u, "setting " + std::to_string(n) + ": differs at " + std::to_string(diffs) + " points");
    }
    const uint32_t off = diffs_against(ca::small_pool_rule(1u), old_rule_16);
    check(off == 0u, "setting 1 differs from the off rule at " + std::to_string(off) + " points");
}

void setting_parse() {
    for (const char* v : {"1", "2", "3", "16"}) {
        uint32_t n = 0u;
        const bool read = ca::small_pool_threads_parse(v, n);
        check(read && n == static_cast<uint32_t>(std::atoi(v)), std::string("'") + v + "' reads");
    }
    for (const char* v : {"", "0", "17", "3x", " 3", "+3", "-1", "abc", "99999999999999999999"}) {
        uint32_t n = 7u;
        check(!ca::small_pool_threads_parse(v, n) && n == 7u, std::string("'") + v + "' refused, value untouched");
    }
    uint32_t n = 7u;
    check(!ca::small_pool_threads_parse(nullptr, n) && n == 7u, "no value refused");
}

void setting_reading() {
    unsetenv("BANZ_TILE_PLAN_SMALL_THREADS");
    check(ca::small_pool_threads_from_env() == 3u, "unset: 3 threads");
    setenv("BANZ_TILE_PLAN_SMALL_THREADS", "2", 1);
    check(ca::small_pool_threads_from_env() == 2u, "'2': 2 threads");
    setenv("BANZ_TILE_PLAN_SMALL_THREADS", "junk", 1);
    check(ca::small_pool_threads_from_env() == 3u, "'junk': the default, 3 threads");
    unsetenv("BANZ_TILE_PLAN_SMALL_THREADS");
}

bool same_rule(ca::PlanPoolRule a, ca::PlanPoolRule b) {
    return a.wide_chunks == b.wide_chunks && a.wide_rows == b.wide_rows && a.small_threads == b.small_threads;
}

void switch_reading() {
    unsetenv("BANZ_TILE_PLAN_SMALL_POOL");
    unsetenv("BANZ_TILE_PLAN_SMALL_THREADS");
    check(same_rule(ca::plan_pool_rule_from_env(), ca::kPlanPoolRuleWide), "unset: today's rule");
    for (const char* v : {"0", "", "yes", "true", "11", " 1"}) {
        setenv("BANZ_TILE_PLAN_SMALL_POOL", v, 1);
        check(same_rule(ca::plan_pool_rule_from_env(), ca::kPlanPoolRuleWide), std::string("'") + v + "': today's rule");
    }
    setenv("BANZ_TILE_PLAN_SMALL_POOL", "1", 1);
    check(same_rule(ca::plan_pool_rule_from_env(), ca::kPlanPoolRuleSmall), "'1': the small rule, 3 threads");
    setenv("BANZ_TILE_PLAN_SMALL_THREADS", "2", 1);
    check(same_rule(ca::plan_pool_rule_from_env(), ca::small_pool_rule(2u)), "'1' with 2 threads: the small rule of 2");
    unsetenv("BANZ_TILE_PLAN_SMALL_POOL");
    check(same_rule(ca::plan_pool_rule_from_env(), ca::kPlanPoolRuleWide), "threads set, switch off: today's rule");
    unsetenv("BANZ_TILE_PLAN_SMALL_THREADS");
}

size_t count_of(const std::string& text, const std::string& what) {
    size_t n = 0u;
    for (size_t at = text.find(what); at != std::string::npos; at = text.find(what, at + what.size())) ++n;
    return n;
}

void hook_point(const char* path) {
    std::ifstream f(path);
    check(f.good(), std::string("attention file readable: ") + path);
    std::stringstream ss;
    ss << f.rdbuf();
    const std::string src = ss.str();
    const size_t calls = count_of(src, "core::attention::plan_build_threads(");
    check(calls == 2u, "attention file calls the core rule " + std::to_string(calls) + " times, want 2");
    check(count_of(src, "n_qchunks >= 4u && eff_rows >= 64u") == 0u, "a copy of the old rule is left");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("usage: test_core_tile_plan_threads <attention file>\n");
        return 2;
    }
    off_rule_is_old_rule();
    small_rule();
    small_threads_setting();
    setting_parse();
    setting_reading();
    switch_reading();
    hook_point(argv[1]);
    std::printf("%s: %d checks, %d failures\n", g_failures == 0 ? "PASS" : "FAIL", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
