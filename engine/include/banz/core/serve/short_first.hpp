// SPDX-License-Identifier: Apache-2.0
// BANZ_CORE_SHORT_FIRST: a prompt whose length is no whole number of pieces has one short piece. Today it is the last
// one, which runs every layer; the full piece before it ends close enough to the prompt's end to run most upper layers
// too. Read first, the short piece runs the lower layers only, the last piece is a full one and the piece before it
// ends a full piece from the end, so under the per launch prompt ladder (banz/core/prompt_pass.hpp) it needs fewer
// layers. The launches stay as many and keep their row buckets. The serve loop (batch_loop.hpp note_ladder) sets the
// rows of a fresh prompt that runs the ladder; the scheduler (batch_sched.hpp) uses them only for a lone reader with a
// whole piece's room, since chats that read together already fill the short piece's launch. This header knows no model.
#pragma once

#include "banz/core/ab_switch.hpp"

#include <cstdint>
#include <cstring>

namespace banz::core::serve::short_first {

inline constexpr const char* kEnvSwitch = "BANZ_CORE_SHORT_FIRST";

// On at exactly "1"; unset or anything else is off.
inline bool on_of(const char* raw) noexcept { return raw != nullptr && std::strcmp(raw, "1") == 0; }

// Off and on may take turns in one start (core/ab_turns.hpp): read once a prompt, at its admission.
inline ab::Live<bool> g_turns{kEnvSwitch, ab::parse_01};

// The rows of the first piece of a `plen` row prompt read in pieces of `piece` rows: the short piece rounded up to a
// page (`page` rows, a divisor of `piece`), so every later piece starts on a page edge and the last one is full but for
// less than a page. 0 (today's order): one piece or whole pieces only, or a rest under a page, whose own small launch
// at the end costs less than a page's launch at the front.
constexpr uint32_t first_rows(uint32_t plen, uint32_t piece, uint32_t page) noexcept {
    if (page == 0u || piece == 0u || piece % page != 0u || plen <= piece) return 0u;
    const uint32_t rest = plen % piece;
    if (rest < page) return 0u;
    const uint32_t rows = (rest + page - 1u) / page * page;
    return rows < piece ? rows : 0u;
}

}  // namespace banz::core::serve::short_first
