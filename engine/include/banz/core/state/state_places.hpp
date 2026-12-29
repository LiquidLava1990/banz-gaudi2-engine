// SPDX-License-Identifier: Apache-2.0
// The places of the chats' moving recurrent state. A step that tries drafts writes the state after each tried row to a
// place of its own, so going back over refused rows is picking another place, not a copy. Every chat has one place more
// than it may try rows; the first chats may try more rows than the others, since each place costs a whole state.
#pragma once

#include <cstdint>

namespace banz::core::state {

struct StatePlaces {
    uint32_t chats       = 1u;
    uint32_t first       = 0u;  // this many chats from seat 0 on may try `first_tries` rows, the others `tries`
    uint32_t first_tries = 0u;
    uint32_t tries       = 0u;

    constexpr uint32_t tries_of(uint32_t seat) const noexcept { return seat < first ? first_tries : tries; }
    constexpr uint32_t most_tries() const noexcept { return first > 0u ? first_tries : tries; }
    // The chat's first place of all, and its first in a buffer that holds tried rows only.
    constexpr uint32_t place(uint32_t seat) const noexcept { return seat + try_place(seat); }
    constexpr uint32_t try_place(uint32_t seat) const noexcept {
        return seat <= first ? seat * first_tries : first * first_tries + (seat - first) * tries;
    }
    constexpr uint32_t places() const noexcept { return place(chats); }
    constexpr uint32_t try_places() const noexcept { return try_place(chats); }
};

}  // namespace banz::core::state
