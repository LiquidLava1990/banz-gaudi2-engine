// Kept launches of a prepared launch cache (core, any model, any layout; BANZ_CORE_LAUNCH_KEEP=1, off by default).
// A cache of prepared card launches (the key index launches of a step, say) holds kMainCap entries. Today a new key in
// a full cache throws out the least used launch and, when the card's queue may still read it, first waits for the
// whole queue: a launch image is read in place at dispatch (UPDATE_RECIPE_BASE to its address), so it may be freed only
// when no queued launch can still read it. Patching a kept image with a new range in place has the same limit (a
// queued launch would read the patched bytes), so the switch keeps every launch's bytes and changes only who is
// thrown out and when it is freed:
//   1. range launches (the rows of one part of a step) keep their own pool of kRangeCap entries, so a new range
//      throws out only an older range, never one of the step's main launches;
//   2. a thrown out launch is parked instead of waited for, and the parked launches are freed at the next miss that
//      finds the card idle (no queued launch left, so none can read them);
//   3. the cache waits once, as today, only when kParkCap launches are parked or a prepare finds no room while
//      launches are parked.
// The same key prepares the same launch in both states. Counter line, every kLinePieces steps of rank 0:
//   "[KEEP] key index launch cache: steps S entries E ranges R prepared N throw outs T waits W parked P freed late F
//    keep on|off" (one line; both states count, the caller counts `misses` and, switch off, its own throw outs and
//    waits)
// Header only; a cache is used by the thread that owns it (one rank), like the rest of the rank's state.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

namespace banz::core::launch_keep {

inline constexpr size_t   kMainCap    = 512u;   // today's cap of the whole cache, kept for the main launches
inline constexpr size_t   kRangeCap   = 64u;    // range launches, their own pool
inline constexpr size_t   kParkCap    = 256u;   // parked launches before one wait frees them all
inline constexpr uint64_t kLinePieces = 1000u;  // steps between two counter lines

inline bool read_on(const char* v) noexcept { return v != nullptr && v[0] == '1' && v[1] == '\0'; }

inline size_t read_clamped_cap(const char* v, size_t fallback, size_t lo, size_t hi) noexcept {
    if (v == nullptr || v[0] < '0' || v[0] > '9') return fallback;
    char*               end = nullptr;
    const unsigned long n   = std::strtoul(v, &end, 10);
    if (end == v || *end != '\0') return fallback;
    if (n < lo) return lo;
    if (n > hi) return hi;
    return static_cast<size_t>(n);
}

// BANZ_CORE_LAUNCH_KEEP=1, read once a process.
inline bool on() noexcept {
    static const bool v = read_on(std::getenv("BANZ_CORE_LAUNCH_KEEP"));
    return v;
}

// Main pool cap (default 512, clamped 512..16384), read once a process.
inline size_t main_cap() noexcept {
    static const size_t v = read_clamped_cap(std::getenv("BANZ_CORE_LAUNCH_KEEP_MAIN_CAP"), kMainCap, kMainCap, 16384u);
    return v;
}

// Parked launch cap before wait (default 256, clamped 256..4096), read once a process.
inline size_t park_cap() noexcept {
    static const size_t v = read_clamped_cap(std::getenv("BANZ_CORE_LAUNCH_KEEP_PARK_CAP"), kParkCap, kParkCap, 4096u);
    return v;
}

struct Counts {
    uint64_t steps      = 0u;  // steps that ran the cache's owner (pieces and decode steps)
    uint64_t misses     = 0u;  // launches prepared anew
    uint64_t throw_outs = 0u;  // entries thrown out to make room
    uint64_t waits      = 0u;  // waits for the card's queue a throw out or a full park cost
    uint64_t freed_late = 0u;  // parked launches freed with the card idle (no wait)
    size_t   ranges     = 0u;  // range entries held now
};

// The counter line's text.
inline std::string line(const Counts& c, size_t entries, size_t parked, bool keep) {
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "[KEEP] key index launch cache: steps %llu entries %zu ranges %zu prepared %llu throw outs %llu waits "
                  "%llu parked %zu freed late %llu keep %s\n",
                  static_cast<unsigned long long>(c.steps), entries, c.ranges,
                  static_cast<unsigned long long>(c.misses),
                  static_cast<unsigned long long>(c.throw_outs), static_cast<unsigned long long>(c.waits), parked,
                  static_cast<unsigned long long>(c.freed_late), keep ? "on" : "off");
    return std::string(buf);
}

// One step of the cache's owner; rank 0 prints the counter line every kLinePieces steps.
inline void note_step(Counts& c, uint32_t rank, size_t entries, size_t parked, bool keep) noexcept {
    ++c.steps;
    if (rank != 0u || c.steps % kLinePieces != 0u) return;
    std::fputs(line(c, entries, parked, keep).c_str(), stderr);
}

// The cards side, as the cache needs it: `bool busy()` (a queued launch may still run), `bool wait(std::string*)`
// (the whole queue done) and `void free(Launch&)`. A map value has `pl` (with `valid()`), `last_use` and `range`.

// Frees every parked launch when the card is idle; never waits.
template <class Launch, class Card>
void reap(std::vector<Launch>& parked, Card& card, Counts& c) {
    if (parked.empty() || card.busy()) return;
    for (Launch& pl : parked) card.free(pl);
    c.freed_late += parked.size();
    parked.clear();
}

// Waits once and frees every parked launch.
template <class Launch, class Card>
bool flush(std::vector<Launch>& parked, Card& card, Counts& c, std::string* err) {
    if (parked.empty()) return true;
    if (!card.wait(err)) return false;
    ++c.waits;
    for (Launch& pl : parked) card.free(pl);
    parked.clear();
    return true;
}

// The least used entry of the range pool (`range`), of the main pool, or of both (`any`).
template <class Map>
typename Map::iterator least_used(Map& m, bool range, bool any) {
    auto victim = m.end();
    for (auto it = m.begin(); it != m.end(); ++it) {
        if (!any && it->second.range != range) continue;
        if (victim == m.end() || it->second.last_use < victim->second.last_use) victim = it;
    }
    return victim;
}

// Erases one entry; its launch is parked, and a full park waits once and frees them all.
template <class Map, class Launch, class Card>
bool throw_out(Map& m, typename Map::iterator victim, std::vector<Launch>& parked, Card& card, Counts& c,
               std::string* err) {
    if (victim->second.range && c.ranges > 0u) --c.ranges;
    Launch pl = std::move(victim->second.pl);
    m.erase(victim);
    ++c.throw_outs;
    if (!pl.valid()) return true;
    parked.push_back(std::move(pl));
    return parked.size() < park_cap() || flush(parked, card, c, err);
}

// Drops an entry of the key whose launch is gone (its slot is prepared again).
template <class Map>
void drop_stale(Map& m, typename Map::iterator it, Counts& c) {
    if (it == m.end()) return;
    if (it->second.range && c.ranges > 0u) --c.ranges;
    m.erase(it);
}

// Room in the pool of a new entry, before its prepare: parked launches freed if the card is idle, then the pool's
// least used entry thrown out when the pool is full.
template <class Map, class Launch, class Card>
bool make_room(Map& m, bool range, std::vector<Launch>& parked, Card& card, Counts& c, std::string* err) {
    reap(parked, card, c);
    const size_t held = range ? c.ranges : m.size() - c.ranges;
    if (held < (range ? kRangeCap : main_cap())) return true;
    const auto victim = least_used(m, range, false);
    return victim == m.end() || throw_out(m, victim, parked, card, c, err);
}

// A prepare found no room: 1 when card memory was freed (parked launches after one wait, else the least used entry of
// either pool, waited for), 0 when nothing is left to free, -1 on a failed wait.
template <class Map, class Launch, class Card>
int free_for_prepare(Map& m, std::vector<Launch>& parked, Card& card, Counts& c, std::string* err) {
    if (parked.empty()) {
        if (m.empty()) return 0;
        const auto victim = least_used(m, false, true);
        if (!throw_out(m, victim, parked, card, c, err)) return -1;
    }
    return flush(parked, card, c, err) ? 1 : -1;
}

// Inserts a prepared entry under its key and counts a range entry.
template <class Map, class Entry>
typename Map::iterator insert(Map& m, uint64_t key, Entry&& ent, Counts& c) {
    if (ent.range) ++c.ranges;
    return m.insert_or_assign(key, std::forward<Entry>(ent)).first;
}

// Every parked launch freed (cache cleared); with `card_open` false they are only dropped.
template <class Launch, class Card>
void clear(std::vector<Launch>& parked, Card& card, Counts& c, bool card_open) {
    if (card_open) {
        for (Launch& pl : parked) card.free(pl);
    }
    parked.clear();
    c.ranges = 0u;
}

}  // namespace banz::core::launch_keep
