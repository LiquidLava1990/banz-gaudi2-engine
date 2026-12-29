// Common core: into how many key ranges a paged attention launch cuts each box (BANZ_CORE_KEY_SPLIT, off unless 1 or on).
//
// A box is one row's head group; it reads all keys of its chat on one vector core. With fewer boxes than cores the rest of
// the card waits, and with a few boxes over a whole wave the last wave is nearly empty. Cutting every box into S key ranges
// gives boxes x S pieces of 1/S the work, so a launch takes ceil(boxes x S / cores) / S of an uncut box's time; one small
// fold launch then joins the parts. The rule takes the fewest ranges within 5 percent of the best time. The caller's count
// of today can be fixed by the card layout alone (two cards: no cut at any row count, 12-25 session cq4tp).
// The parts are joined in FP32, so another S gives sums in another order: answers differ in the last bit.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace banz::core::attention {

struct KeySplitCard {
    uint32_t cores      = 24u;   // vector cores of a card
    uint32_t max_splits = 24u;   // the partial sums' room, in splits a box
    uint32_t min_keys   = 256u;  // fewest keys worth a split of their own
};

// "1" and "on" are on; unset, empty, "0", "off" and anything else are off.
inline bool parse_key_split_switch(const char* v) noexcept {
    return v != nullptr && (std::strcmp(v, "1") == 0 || std::strcmp(v, "on") == 0);
}

inline bool key_split_from_env() noexcept {
    static const bool on = parse_key_split_switch(std::getenv("BANZ_CORE_KEY_SPLIT"));
    return on;
}

// Time of `boxes` boxes cut into `splits` ranges each, in uncut boxes one after the other.
inline double key_split_time(uint32_t boxes, uint32_t splits, uint32_t cores) noexcept {
    const uint64_t pieces = uint64_t(boxes) * splits;
    return double((pieces + cores - 1u) / cores) / double(splits);
}

// Ranges a box for a launch of `boxes` boxes over chats of up to `keys` keys; 1 is no cut.
inline uint32_t pick_key_splits(uint32_t boxes, uint32_t keys, const KeySplitCard& card) noexcept {
    if (boxes == 0u || card.cores == 0u) return 1u;
    const uint32_t most = std::min(card.max_splits, keys / std::max(1u, card.min_keys));
    double best = key_split_time(boxes, 1u, card.cores);
    for (uint32_t s = 2u; s <= most; ++s) best = std::min(best, key_split_time(boxes, s, card.cores));
    for (uint32_t s = 1u; s < most; ++s) {
        if (key_split_time(boxes, s, card.cores) <= best * 1.05) return s;
    }
    return std::max(1u, most);
}

}  // namespace banz::core::attention
