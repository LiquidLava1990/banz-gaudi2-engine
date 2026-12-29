// SPDX-License-Identifier: Apache-2.0
// Core keep rule of prepared prompt attention plans and the SRAM window room (banz/core/attention/plan_keep.hpp).
// CPU only, no card.
//   1. KeepClock stamps rise by one from 1.
//   2. evict_oldest frees and erases the entry with the oldest stamp (the first one met on a tie), false on empty.
//   3. stamp rule against the old deque rule (touch moves a key to the back, the victim is the front) over 20,000
//      random touch, insert, erase and evict steps: the same victim every time.
//   4. sram_avail_from: bytes from a base to the window end, 0 for a base outside the window; budget > avail is the
//      same verdict as base + budget > end for every base inside the floor.
#include "banz/core/attention/plan_keep.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <random>
#include <string>
#include <unordered_map>

namespace {

int g_fail = 0;
int g_pass = 0;

void check(bool ok, const std::string& what) {
    if (ok) {
        ++g_pass;
    } else {
        ++g_fail;
        std::printf("FAIL %s\n", what.c_str());
    }
}

struct Entry {
    uint64_t last_use = 0ULL;
    int      freed    = 0;
};

using Map = std::unordered_map<uint64_t, Entry>;

uint64_t stamp_of(const Entry& e) { return e.last_use; }

void check_clock() {
    banz::core::KeepClock c{};
    check(c.next() == 1ULL && c.next() == 2ULL && c.next() == 3ULL, "clock: 1, 2, 3");
}

void check_evict_basic() {
    Map m;
    int freed = 0;
    auto free_entry = [&](Entry& e) { ++e.freed; ++freed; };
    check(!banz::core::evict_oldest(m, stamp_of, free_entry), "evict on empty: false");
    m[7] = Entry{5ULL, 0};
    m[9] = Entry{2ULL, 0};
    m[4] = Entry{8ULL, 0};
    check(banz::core::evict_oldest(m, stamp_of, free_entry), "evict: true");
    check(freed == 1 && m.size() == 2u && m.count(9) == 0u, "evict: the stamp 2 entry goes");
    check(banz::core::evict_oldest(m, stamp_of, free_entry) && m.count(7) == 0u, "evict: then stamp 5");
    check(banz::core::evict_oldest(m, stamp_of, free_entry) && m.empty() && freed == 3, "evict: then the last");
    Map tie;
    tie[1] = Entry{3ULL, 0};
    tie[2] = Entry{3ULL, 0};
    const uint64_t first = tie.begin()->first;
    check(banz::core::oldest_entry(tie, stamp_of)->first == first, "tie: the first one met");
}

// The old rule (deque of keys, touch moves to the back, victim at the front) beside the stamp rule.
struct OldRule {
    std::deque<uint64_t> order;
    void touch(uint64_t k) {
        auto it = std::find(order.begin(), order.end(), k);
        if (it != order.end()) order.erase(it);
        order.push_back(k);
    }
    void erase(uint64_t k) {
        auto it = std::find(order.begin(), order.end(), k);
        if (it != order.end()) order.erase(it);
    }
};

void check_against_old_rule() {
    std::mt19937_64 rng(1224ULL);
    Map m;
    OldRule old{};
    banz::core::KeepClock clock{};
    int same = 0, steps_evict = 0;
    for (int step = 0; step < 20000; ++step) {
        const uint64_t k = rng() % 48ULL;
        const unsigned op = static_cast<unsigned>(rng() % 10ULL);
        if (op < 4u) {  // hit or insert
            m[k].last_use = clock.next();
            old.touch(k);
        } else if (op < 6u) {  // erase by key (a plan that failed)
            m.erase(k);
            old.erase(k);
        } else if (!m.empty()) {  // evict the oldest
            ++steps_evict;
            const uint64_t want = old.order.front();
            uint64_t got = ~0ULL;
            auto free_entry = [&](Entry&) {};
            const auto v = banz::core::oldest_entry(m, stamp_of);
            got = v->first;
            (void)banz::core::evict_oldest(m, stamp_of, free_entry);
            old.order.pop_front();
            same += (got == want) ? 1 : 0;
        }
    }
    check(steps_evict > 1000 && same == steps_evict,
          "stamp rule = old deque rule: " + std::to_string(same) + " of " + std::to_string(steps_evict));
    check(m.size() == old.order.size(), "same entry count at the end");
}

void check_sram() {
    const uint64_t b = 0x7FF0000000ULL, e = b + (48ULL << 20);
    check(banz::core::sram_avail_from(b, e, b) == (48ULL << 20), "avail from the window base");
    check(banz::core::sram_avail_from(b, e, b + 4096u) == (48ULL << 20) - 4096u, "avail from inside");
    check(banz::core::sram_avail_from(b, e, b - 1u) == 0ULL, "below the window: 0");
    check(banz::core::sram_avail_from(b, e, e) == 0ULL, "at the end: 0");
    check(banz::core::sram_avail_from(b, e, e + 7u) == 0ULL, "past the end: 0");
    bool all = true;
    const uint64_t floor = b + 65536u;
    for (uint64_t base = floor; base < e + (8ULL << 20); base += 3ULL << 18) {
        for (uint64_t budget = 4ULL << 20; budget <= (64ULL << 20); budget += 1ULL << 20) {
            const bool old_fail = base + budget > e;
            const bool new_fail = budget > banz::core::sram_avail_from(b, e, base);
            all = all && (old_fail == new_fail);
        }
    }
    check(all, "budget > avail is base + budget > end for every base from the floor");
}

}  // namespace

int main() {
    check_clock();
    check_evict_basic();
    check_against_old_rule();
    check_sram();
    std::printf("core_plan_keep: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
