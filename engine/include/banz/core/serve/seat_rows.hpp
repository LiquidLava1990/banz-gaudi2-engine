// The rows of one write step against the seats their chats hold. A step's rows are 0..B-1; a chat's kept state lies at
// its seat. When a low seat's chat left, the seats have a gap and row b is not seat b. These rules let such a step run
// as ONE batch: a launch that reads and writes state by row runs once for every stretch of neighbouring seats, with its
// state at the stretch's first seat, and the block table of the attention gets one line a row that names its seat's
// blocks. Seats 0..B-1 in order give one stretch at seat 0: the launches of a step without a gap stay as they are.
//
// BANZ_CORE_SEAT_ROWS=1 turns it on where a runner asks for it (off by default: a step with a gap runs a call a chat).
#pragma once

#include "banz/core/switch_text.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace banz::core::serve {

inline bool seat_rows_on_from_env() noexcept { return ::banz::core::sw::is_one("BANZ_CORE_SEAT_ROWS"); }

// Rows row..row+n-1 of the step hold seats seat..seat+n-1.
struct SeatStretch {
    uint32_t row = 0u, seat = 0u, n = 0u;
    bool operator==(const SeatStretch&) const = default;
};

// Row b sits on seat b for every row.
inline bool seats_without_gap(std::span<const uint32_t> seats) noexcept {
    for (size_t b = 0u; b < seats.size(); ++b)
        if (seats[b] != b) return false;
    return true;
}

// Every seat is one of `max_seats` and holds one row: only then may the rows run together.
inline bool seats_fit_one_step(std::span<const uint32_t> seats, uint32_t max_seats) {
    std::vector<uint8_t> held(max_seats, 0u);
    for (const uint32_t s : seats) {
        if (s >= max_seats || held[s] != 0u) return false;
        held[s] = 1u;
    }
    return !seats.empty();
}

inline std::vector<SeatStretch> seat_stretches(std::span<const uint32_t> seats) {
    std::vector<SeatStretch> out;
    for (uint32_t b = 0u; b < seats.size(); ++b) {
        if (!out.empty() && seats[b] == out.back().seat + out.back().n) {
            ++out.back().n;
        } else {
            out.push_back({b, seats[b], 1u});
        }
    }
    return out;
}

// One past the highest seat: how far into the kept rooms the step reaches.
inline uint32_t seats_reach(std::span<const uint32_t> seats) noexcept {
    return seats.empty() ? 0u : *std::max_element(seats.begin(), seats.end()) + 1u;
}

// The block table of the step, `blocks` entries a row: entry i of row b is block i of its seat.
inline std::vector<int32_t> seat_block_table(std::span<const uint32_t> seats, uint32_t blocks) {
    std::vector<int32_t> table;
    table.reserve(seats.size() * blocks);
    for (const uint32_t s : seats)
        for (uint32_t i = 0u; i < blocks; ++i) table.push_back(int32_t(s * blocks + i));
    return table;
}

}  // namespace banz::core::serve
