// SPDX-License-Identifier: Apache-2.0
// BANZ_CORE_SEATS_BY_READ: chats that wait together take their seats in the order they are read. Read shortest first but
// seated as they came, a chat still reading can sit between chats that write; a plain step over seats with such a gap
// runs row by row on a card whose batch is the seats from 0 on, each row on a chain of its own seat. Seated in reading
// order the reader is always the next seat past the writers. A loop that reads prompts in turn, a piece of each, ends them
// by their number of pieces, so the same order serves it. Who gets a seat does not change, only which one of those free
// now. The serve loop uses it in batch_loop.hpp admit_pending. No model here.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iterator>

namespace banz::core::serve::seat_order {

inline constexpr const char* kEnvSwitch = "BANZ_CORE_SEATS_BY_READ";

// On at exactly "1"; unset or anything else is off.
inline bool on_of(const char* raw) noexcept { return raw != nullptr && std::strcmp(raw, "1") == 0; }

// Orders the first `seats` waiting chats of [first, last) by prompt length, equal ones as they came; true when that
// changed their order.
template <class It, class Len>
bool by_read(It first, It last, uint32_t seats, Len len) {
    const auto n     = std::min<std::ptrdiff_t>(std::distance(first, last), std::ptrdiff_t(seats));
    const auto less  = [&len](const auto& a, const auto& b) { return len(a) < len(b); };
    const auto until = std::next(first, n);
    if (std::is_sorted(first, until, less)) return false;
    std::stable_sort(first, until, less);
    return true;
}

// The proof that the switch took hold: one line at the first group whose order changed.
inline void say_once(bool& said) {
    if (said) return;
    said = true;
    std::fprintf(stderr, "[SEAT_ORDER] on: waiting chats take their seats in reading order\n");
}

}  // namespace banz::core::serve::seat_order
