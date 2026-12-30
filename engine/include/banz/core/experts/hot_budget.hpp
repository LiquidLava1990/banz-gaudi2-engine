#pragma once
// BANZ_DSV41_HOT_CHAT_FIRST=1 (off by default): the card memory order of the FP8 hot expert set under
// BANZ_DSV41_HOT_EXPERT_FP8_MIB=auto. Chat memory comes first, at least the owner's floor of the card layout
// (1,638,400 tokens on four cards), then a fixed scratch for what the start allocates after the hot set, then the
// hot set from what is left. A card where the floor and the scratch do not fit refuses the start with its numbers.
// Off, the hot set keeps today's reserve of 4 GiB under free memory.
// BANZ_CORE_HOT_SCRATCH_MIB gives that scratch by number (unset: 4,096 MiB), so memory the start never takes can hold second expert copies
// (BANZ_CORE_HOLDER_LIST: they come with the weights, before this order, and are no longer free here).
// BANZ_CORE_HOT_SKEW_ALLOC=1 (off by default) shares the hot slots between the layers by use (hot_decode.hpp) and keeps
// 2.2 GiB free on top of the chat memory and the scratch: the scratch is taken by the start after the set, so a floor
// inside it would not be there once the serve runs.
#include "banz/core/kv_card_bytes.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace banz::core::experts::hot_budget {

inline constexpr const char* kEnvSwitch    = "BANZ_DSV41_HOT_CHAT_FIRST";
inline constexpr const char* kEnvScratch   = "BANZ_CORE_HOT_SCRATCH_MIB";
inline constexpr const char* kEnvSkew      = "BANZ_CORE_HOT_SKEW_ALLOC";
inline constexpr uint64_t    kMiB          = 1024ull * 1024ull;
inline constexpr uint64_t    kFixedScratch = 4096ull * kMiB;  // today's auto reserve: what the start takes after the set
inline constexpr uint64_t    kSkewFreeFloor = 2253ull * kMiB;  // 2.2 GiB, up to a whole MiB: free once the start is done
inline constexpr uint64_t    kProbeStep    = 64ull * kMiB;
inline constexpr uint64_t    kProbeMax     = 128ull * 1024ull * kMiB;

// The fixed scratch `text` names in MiB (1,024 to 4,096); unset or empty is kFixedScratch. False with the reason otherwise.
inline bool scratch_from(const char* text, uint64_t& bytes, std::string& why) {
    bytes = kFixedScratch;
    if (text == nullptr || text[0] == '\0') return true;
    const std::string s(text);
    const bool        number = s.size() == 4u && s.find_first_not_of("0123456789") == std::string::npos;
    const uint64_t    mib    = number ? std::strtoull(text, nullptr, 10) : 0u;
    if (mib < 1024u || mib > 4096u) return (why = std::string(kEnvScratch) + "=" + s + ": a number of MiB from 1024 to 4096", false);
    return (bytes = mib * kMiB), true;
}
inline bool scratch_from_env(uint64_t& bytes, std::string& why) { return scratch_from(std::getenv(kEnvScratch), bytes, why); }

inline bool on(const char* sw) noexcept { return sw != nullptr && std::strcmp(sw, "1") == 0; }

// BANZ_CORE_HOT_SKEW_ALLOC, read at the start only.
inline bool skew_on() noexcept { return on(std::getenv(kEnvSkew)); }

// One card's memory in the order the switch keeps.
struct Card {
    uint64_t floor_tokens = 0u;             // the owner's floor of the layout, 0 where there is none
    uint64_t chat_floor   = 0u;             // this card's bytes of that floor for the serve's chats (pages and rings)
    uint64_t chat_held    = 0u;             // chat memory the card already holds
    uint64_t scratch      = kFixedScratch;  // fixed scratch the start takes after the hot set
    uint64_t free         = 0u;             // card memory free after the chat memory held
    uint64_t free_floor   = 0u;             // free memory kept past the scratch (skewed hot slots), 0: none
};

// The card of a serve of layout `key` and chat memory `shape` (both from the model) with `chats` chat slots that
// holds `chat_held` bytes of chat memory.
inline Card card(const banz::core::LayoutKey& key, const banz::core::KvShape& shape, uint32_t chats,
                 uint64_t chat_held) {
    Card                          c{};
    banz::core::CardLayout        layout{};
    c.floor_tokens = banz::core::owner_guaranteed_floor(key);
    c.chat_held    = chat_held;
    c.free_floor   = skew_on() ? kSkewFreeFloor : 0u;
    if (c.floor_tokens > 0u && banz::core::make_layout(key, 0u, layout, nullptr)) {
        c.chat_floor = banz::core::pool_card_bytes(shape, layout, c.floor_tokens, chats);
    }
    return c;
}

// Chat memory still owed to reach the floor.
inline uint64_t chat_owed(const Card& c) noexcept { return c.chat_floor > c.chat_held ? c.chat_floor - c.chat_held : 0u; }

// What the hot set leaves free: the chat memory owed, then the fixed scratch, then the free floor where there is one.
inline uint64_t guard(const Card& c) noexcept { return chat_owed(c) + c.scratch + c.free_floor; }

inline bool fits(const Card& c) noexcept { return c.free >= guard(c); }

// Card memory the hot set may take.
inline uint64_t hot_room(const Card& c) noexcept { return fits(c) ? c.free - guard(c) : 0u; }

inline std::string gib(uint64_t bytes) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.2f GiB", static_cast<double>(bytes) / static_cast<double>(1024u * kMiB));
    return buf;
}

// The floor and its bytes as both texts give them.
inline std::string floor_text(const Card& c) {
    return "the chat floor of " + std::to_string(c.floor_tokens) + " tokens needs " + gib(c.chat_floor) +
           " on this card (" + gib(c.chat_held) + " held, " + gib(chat_owed(c)) + " owed), then the fixed scratch " +
           gib(c.scratch) + (c.free_floor > 0u ? ", then " + gib(c.free_floor) + " kept free" : std::string());
}

inline std::string refusal(const Card& c, uint32_t rank) {
    return std::string(kEnvSwitch) + "=1: rank " + std::to_string(rank) + ": " + floor_text(c) + ", but " +
           gib(c.free) + " free";
}

// Second expert copies come before the hot set, so a list may take the set's last room: a start with copies refuses a card
// that cannot give the set one slot in every layer (`slots`: its bytes), here by the plan's numbers and after the warm-up
// by what the set really got (hot_set.hpp slot_missing).
inline bool slots_fit(const Card& c, uint64_t slots) noexcept { return hot_room(c) >= slots; }

inline std::string slots_refusal(const Card& c, uint32_t rank, uint64_t slots) {
    return "BANZ_CORE_HOLDER_LIST: rank " + std::to_string(rank) + ": the second expert copies leave the hot expert set " +
           gib(hot_room(c)) + " of " + gib(c.free) + " free, one slot in every layer needs " + gib(slots) +
           "; use a shorter list or a smaller " + kEnvScratch;
}

inline std::string plan_line(const Card& c) {
    return "[INFO] hot_chat_first: " + floor_text(c) + "; hot set room " + gib(hot_room(c)) + " of " +
           gib(c.free) + " free";
}

// A part the start places after this plan (`bytes`: a row split's weight bank and workspace) takes the hot set's
// room, never the chat memory owed nor the fixed scratch.
inline bool part_fits(const Card& c, uint64_t bytes) noexcept { return c.free >= bytes && c.free - bytes >= guard(c); }

// The hot set's room once that part is placed.
inline uint64_t hot_room_after(const Card& c, uint64_t bytes) noexcept {
    return part_fits(c, bytes) ? c.free - bytes - guard(c) : 0u;
}

// The card at its `chats` slots with the part placed, as the start line and the refusal give it.
inline std::string part_text(const Card& c, const std::string& part, uint64_t bytes, uint32_t chats) {
    return part + " " + gib(bytes) + " of " + gib(c.free) + " free at " + std::to_string(chats) + " slots; " +
           floor_text(c) + "; hot set room " + gib(hot_room_after(c, bytes)) + " (" + gib(hot_room(c)) + " without it)";
}

// The largest block `dev` gives (alloc_hbm and free_hbm), to `step`: the card's free memory where it is not split.
// Every block is freed before the next.
template <class Dev>
inline uint64_t probe_free(Dev& dev, uint64_t step = kProbeStep, uint64_t max = kProbeMax) {
    uint64_t lo = 0u;
    uint64_t hi = max / step;
    while (lo < hi) {
        const uint64_t mid   = lo + (hi - lo + 1u) / 2u;
        auto           block = dev.alloc_hbm(mid * step, nullptr);
        if (block.valid()) {
            dev.free_hbm(block);
            lo = mid;
        } else {
            hi = mid - 1u;
        }
    }
    return lo * step;
}

}  // namespace banz::core::experts::hot_budget
