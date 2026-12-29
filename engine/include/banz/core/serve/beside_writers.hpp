// SPDX-License-Identifier: Apache-2.0
// Two rules for steps that carry prompt pieces beside writing chats. Without them a chat that asks its next question beside a
// long prompt takes turns with it, a step each, and writers get one token a step for as long as anyone reads.
//   BANZ_CORE_SHORT_BESIDE=1: while chats write, the prompt with the fewest rows left is read first, but every kOldestTurn-th
//   step goes to the prompt that came first: fast writers that ask again and again would hold a long prompt back for good
//   (SchedConfig::shortest_beside). While nobody writes prompts take turns as before.
//   BANZ_CORE_DRAFT_BESIDE=1: a drafter that plans its own depths checks drafts beside prompt pieces too (DraftSource::
//   fits_beside). It fits them into the rows the pieces leave, so the loop keeps one row a writer free, not a whole check.
// Both off by default. No model here.
#pragma once

#include <cstdint>
#include <cstdlib>
#include <string_view>

namespace banz::core::serve::beside_writers {

inline constexpr uint32_t kOldestTurn = 4u;

inline bool is_one(const char* v) noexcept { return v != nullptr && std::string_view(v) == "1"; }
inline bool short_first_asked() noexcept { return is_one(std::getenv("BANZ_CORE_SHORT_BESIDE")); }
// SchedConfig::shortest_beside as the switch asks for it.
inline uint32_t shortest_beside() noexcept { return short_first_asked() ? kOldestTurn : 0u; }
inline bool drafts_asked() noexcept { return is_one(std::getenv("BANZ_CORE_DRAFT_BESIDE")); }

}  // namespace banz::core::serve::beside_writers
