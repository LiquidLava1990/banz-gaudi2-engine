// SPDX-License-Identifier: Apache-2.0
// BANZ_CORE_SOLO_PIECE: the rows of a solo piece, the larger prompt piece the serve scheduler
// (banz/core/serve/batch_sched.hpp, SchedConfig::solo_piece_rows) gives a lone reader while no other chat writes, waits
// on its end or reads; the fixed costs of a piece (launches, expert weight passes, the host's per piece work) are paid
// once for its rows instead of once a base piece. Unset or 0: off, today's pieces. The model's runner checks the
// rows against its launch shape (its largest row bucket, its rings); this header knows no model.
#pragma once

#include "banz/core/serve/batch_sched.hpp"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>

namespace banz::core::serve::solo_piece {

inline constexpr const char* kEnvSwitch = "BANZ_CORE_SOLO_PIECE";
inline constexpr uint32_t    kMinRows   = 2u;
inline constexpr uint32_t    kMaxRows   = 65536u;

// The switch's rows in `rows` (0: off); false naming the switch when `raw` is not a whole count from kMinRows to
// kMaxRows, 0 or empty.
inline bool rows_of(const char* raw, uint32_t& rows, std::string& err) {
    rows = 0u;
    if (raw == nullptr || raw[0] == '\0') return true;
    const size_t len    = std::strlen(raw);
    const bool   digits = len <= 6u && std::strspn(raw, "0123456789") == len;
    const unsigned long value = digits ? std::strtoul(raw, nullptr, 10) : 0ul;
    if (digits && value == 0ul) return true;
    if (!digits || value < kMinRows || value > kMaxRows) {
        err = std::string(kEnvSwitch) + "=" + raw + " is not a row count from " + std::to_string(kMinRows) + " to " +
              std::to_string(kMaxRows) + " (unset or 0 for off)";
        return false;
    }
    rows = static_cast<uint32_t>(value);
    return true;
}

// The position solo pieces of a chat end at or below: its ladder's start `from` (rows below it run only the lower
// layers) aligned down to the base piece `base`, so the pieces from there on keep today's borders and layers;
// kSoloPieceAnywhere when the chat has no ladder (`from` 0), `from` itself when no base piece is known.
inline uint32_t until_of(uint32_t from, uint32_t base) noexcept {
    if (from == 0u) return sched::kSoloPieceAnywhere;
    return base == 0u ? from : from / base * base;
}

}  // namespace banz::core::serve::solo_piece
