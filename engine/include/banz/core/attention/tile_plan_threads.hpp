// Tile plan build threads: how many threads build one attention tile plan from its query chunks.
//
// Why the thread count cannot change what the card reads: every chunk's tiles follow from that chunk's rows alone
// (its union table is reset and its flat tables take a new epoch per chunk), each chunk is built whole by the
// thread that claimed it, and the chunks are joined in chunk order; the card copies each tile in that order. The
// one word a build leaves as its slab held it is the key word of an empty slot, which the gather never reads (slot
// word negative), on one thread as on many. BANZ_TILE_PLAN_VERIFY=1 (tile_plan_verify.hpp) checks it on cards.
//
// Why a small pool: below 4 chunks or 64 rows one thread builds the plan while every card waits for it (48 rows:
// 3 chunks of 16 rows, 0.8 to 0.9 ms a plan with all cards idle, 8 plans a step at 8 chats, measured on t48b).
// BANZ_TILE_PLAN_SMALL_POOL=1 (off by default) pools those plans too, from 2 chunks.
//
// Why a thread setting: each pooled small plan wakes up to BANZ_TILE_PLAN_SMALL_THREADS threads (1 to 16, default
// 3: the 48 row plan's 3 chunks, as measured on cards) on a server that runs other models beside; 1 keeps every
// small plan on one thread. The wide plans keep the pool as before at any setting.
#pragma once

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace banz::core::attention {

// A plan of at least `wide_chunks` chunks and `wide_rows` rows is pooled over every thread it may use, as the
// attention file always did; a smaller plan of 2 chunks or more gets at most `small_threads` (1: one thread).
struct PlanPoolRule {
    uint32_t wide_chunks = 4u;
    uint32_t wide_rows = 64u;
    uint32_t small_threads = 1u;
};

// The most threads one plan may ask for, and the small pool's default.
inline constexpr uint32_t kPlanThreadsMax = 16u;
inline constexpr uint32_t kSmallPoolThreadsDefault = 3u;

// Switch off: the rule as it stood in the attention file.
inline constexpr PlanPoolRule kPlanPoolRuleWide{4u, 64u, 1u};

// BANZ_TILE_PLAN_SMALL_POOL=1: the smaller plans on at most `threads` threads.
constexpr PlanPoolRule small_pool_rule(uint32_t threads) noexcept { return PlanPoolRule{4u, 64u, threads}; }
inline constexpr PlanPoolRule kPlanPoolRuleSmall = small_pool_rule(kSmallPoolThreadsDefault);

// Threads for one plan of `chunks` query chunks over `rows` rows, at most `max_threads` (callers included).
constexpr uint32_t plan_build_threads(uint32_t chunks, uint32_t rows, uint32_t max_threads,
                                      PlanPoolRule rule) noexcept {
    if (max_threads < 2u || chunks < 2u) return 1u;
    const bool wide = chunks >= rule.wide_chunks && rows >= rule.wide_rows;
    const uint32_t cap = wide ? max_threads : std::min(max_threads, rule.small_threads);
    return std::max(1u, std::min(cap, chunks));
}

// A thread count of 1 to kPlanThreadsMax in plain digits; `out` stays as it was when `v` is anything else.
inline bool small_pool_threads_parse(const char* v, uint32_t& out) noexcept {
    if (v == nullptr || v[0] < '0' || v[0] > '9') return false;
    char* end = nullptr;
    errno = 0;
    const unsigned long n = std::strtoul(v, &end, 10);
    if (errno != 0 || end == v || *end != '\0' || n < 1u || n > kPlanThreadsMax) return false;
    out = static_cast<uint32_t>(n);
    return true;
}

// Reads BANZ_TILE_PLAN_SMALL_THREADS now; unset or unreadable gives the default (an unreadable value is named).
inline uint32_t small_pool_threads_from_env() noexcept {
    const char* v = std::getenv("BANZ_TILE_PLAN_SMALL_THREADS");
    uint32_t n = kSmallPoolThreadsDefault;
    if (v != nullptr && !small_pool_threads_parse(v, n)) {
        std::fprintf(stderr, "[TILE_PLAN] BANZ_TILE_PLAN_SMALL_THREADS='%s' is not 1 to %u: using %u\n", v,
                     kPlanThreadsMax, kSmallPoolThreadsDefault);
    }
    return n;
}

// Reads the switch now; only "1" turns the small rule on.
inline PlanPoolRule plan_pool_rule_from_env() noexcept {
    const char* v = std::getenv("BANZ_TILE_PLAN_SMALL_POOL");
    const bool on = v != nullptr && std::strcmp(v, "1") == 0;
    return on ? small_pool_rule(small_pool_threads_from_env()) : kPlanPoolRuleWide;
}

// The rule of this process, read once.
inline PlanPoolRule plan_pool_rule() noexcept {
    static const PlanPoolRule rule = plan_pool_rule_from_env();
    return rule;
}

// Threads for one plan under this process's rule.
inline uint32_t plan_build_threads(uint32_t chunks, uint32_t rows, uint32_t max_threads) noexcept {
    return plan_build_threads(chunks, rows, max_threads, plan_pool_rule());
}

}  // namespace banz::core::attention
