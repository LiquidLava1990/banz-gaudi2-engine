// Core score room of a rows split round: while a card sums an index's head shards in a fixed order it holds one
// partial score plane a shard, [slots, rows] values each, and the sum needs all of them at once (it adds them in FP32
// and rounds once, so one plane reused by the shards would change the bits). Today the room covers 16,384 score slots,
// so a round whose rank reaches past position 16,384 at compression 1 is refused. BANZ_CORE_SPLIT_REACH sizes the room
// from a position reach instead, off by default (unset or "0": today's room):
//   "<positions>"  the room covers a rank reaching that position (never past the positions a chat may hold);
//   "max"          the positions a chat may hold (the server's longest prompt).
// A round reaching past the room is refused before any row is written, as before. Model free, header only.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <string>

namespace banz::core {

inline constexpr const char* kSplitReachEnv     = "BANZ_CORE_SPLIT_REACH";
inline constexpr uint32_t    kSplitTodaySlots   = 16384u;  // today's room: score slots a plane covers
inline constexpr uint32_t    kSplitSlotGrid     = 128u;    // the score launch's slot tile
inline constexpr uint32_t    kSplitTightFrom    = 2048u;   // tight rounding applies above this many slots
inline constexpr uint32_t    kSplitTightGrid    = 512u;
inline constexpr uint32_t    kSplitMaxPositions = 1u << 30u;

struct SplitReach {
    bool        on        = false;
    bool        to_max    = false;  // "max": the positions a chat may hold
    uint32_t    positions = 0u;
    std::string why;  // a value it could not read (the room stays today's), else empty
};

// The reach of a switch value; a value it cannot read keeps today's room and says why.
inline SplitReach parse_split_reach(const char* v) {
    SplitReach out;
    if (v == nullptr || v[0] == '\0' || std::string(v) == "0") return out;
    if (std::string(v) == "max") {
        out.on     = true;
        out.to_max = true;
        return out;
    }
    const std::string s(v);
    const bool        digits = s.size() <= 10u && s.find_first_not_of("0123456789") == std::string::npos;
    const unsigned long long n = digits ? std::strtoull(v, nullptr, 10) : 0ULL;
    if (n == 0ULL || n > kSplitMaxPositions) {
        out.why = std::string(kSplitReachEnv) + ": cannot read \"" + v + "\" (want a position count from 1 to " +
                  std::to_string(kSplitMaxPositions) + ", or max); the score room stays at " +
                  std::to_string(kSplitTodaySlots) + " slots";
        return out;
    }
    out.on        = true;
    out.positions = static_cast<uint32_t>(n);
    return out;
}

// The positions the room covers on a server whose chats hold `chat_positions` (0: unknown, no clamp); 0 when off.
inline uint32_t split_reach_positions(const SplitReach& reach, uint32_t chat_positions) noexcept {
    if (!reach.on) return 0u;
    if (reach.to_max) return chat_positions;
    return chat_positions > 0u ? std::min(reach.positions, chat_positions) : reach.positions;
}

// The slots a score launch runs for `need` slots, never past `cap` (the slots its plan compiled): 128 * 2^k, or with
// `tight` above 2,048 slots the next multiple of 512. Both stay on the 128 slot grid when `cap` does.
inline uint32_t split_round_slots(uint32_t need, bool tight, uint32_t cap) noexcept {
    if (tight && need > kSplitTightFrom) {
        const uint64_t up = (uint64_t(need) + kSplitTightGrid - 1u) / kSplitTightGrid * kSplitTightGrid;
        return static_cast<uint32_t>(std::min<uint64_t>(up, cap));
    }
    uint32_t s = kSplitSlotGrid;
    while (s < need && s < cap && s <= (std::numeric_limits<uint32_t>::max() >> 1u)) s <<= 1u;
    return std::min(s, cap);
}

// The slots a plane needs for a rank reaching `reach` positions at compression `ratio` (0 counts as 1), with the
// launch's rounding, capped at the slots a chat of `chat_positions` compiles (0: no cap).
inline uint32_t split_reach_slots(uint32_t reach, uint32_t ratio, bool tight, uint32_t chat_positions) noexcept {
    const uint32_t r    = std::max(1u, ratio);
    const uint32_t need = static_cast<uint32_t>((uint64_t(reach) + r - 1u) / r);
    uint32_t       cap  = std::numeric_limits<uint32_t>::max();
    if (chat_positions > 0u) {
        const uint64_t comp = (uint64_t(chat_positions) + r - 1u) / r;
        cap = static_cast<uint32_t>((comp + kSplitSlotGrid - 1u) / kSplitSlotGrid * kSplitSlotGrid);
    }
    return split_round_slots(need, tight, cap);
}

// Bytes of `planes` planes of `slots` x `rows` values of `elem_bytes` each.
inline uint64_t split_score_room_bytes(uint32_t planes, uint32_t slots, uint32_t rows, uint32_t elem_bytes) noexcept {
    return uint64_t(planes) * slots * rows * elem_bytes;
}

}  // namespace banz::core
