// SPDX-License-Identifier: Apache-2.0
// Keep rule of prepared prompt attention plans and the SRAM window room, one version for every model's prompt pass.
// A plan cache stamps an entry from its KeepClock on every hit and insert; when it needs room, evict_oldest frees the
// entry with the oldest stamp (a hit costs one store, the rare eviction one walk of the map; a key order list costs a
// walk on every hit and picks the same victim). sram_avail_from gives the bytes a plan may lay out from a base to the
// end of the card's SRAM window (0 for a base outside it).
#pragma once

#include <cstdint>
#include <utility>

namespace banz::core {

// Use stamps of one cache: 1, 2, 3, ... (0 is never handed out).
struct KeepClock {
    uint64_t tick = 0ULL;
    uint64_t next() noexcept { return ++tick; }
};

// The entry with the oldest stamp (the first one met on a tie); end() for an empty map.
template <class Map, class StampOf>
typename Map::iterator oldest_entry(Map& m, StampOf&& stamp_of) {
    auto victim = m.begin();
    for (auto it = m.begin(); it != m.end(); ++it) {
        if (stamp_of(it->second) < stamp_of(victim->second)) victim = it;
    }
    return victim;
}

// Frees (free_entry) and erases the entry with the oldest stamp; false when the map is empty.
template <class Map, class StampOf, class FreeFn>
bool evict_oldest(Map& m, StampOf&& stamp_of, FreeFn&& free_entry) {
    if (m.empty()) return false;
    const auto victim = oldest_entry(m, std::forward<StampOf>(stamp_of));
    free_entry(victim->second);
    m.erase(victim);
    return true;
}

// Bytes from `base` to the window end `win_end`; 0 when `base` is outside [win_base, win_end).
inline uint64_t sram_avail_from(uint64_t win_base, uint64_t win_end, uint64_t base) noexcept {
    return (base >= win_base && base < win_end) ? (win_end - base) : 0ULL;
}

}  // namespace banz::core
