// SPDX-License-Identifier: Apache-2.0
#pragma once
// BANZ_CORE_TABLE_ROW_FILL=1 (core, any model; off by default): a launch's block tables where a long run of rows goes to
// one chat. All rows of such a run hold the same words, so the host sends the run's first kSeedRows rows of each table
// and the card copies them on by doubling (card_copy, a wait each), instead of every row over the host link.
//
// Who reads the words, until when: only launches of the table's own row bucket, and the launch before has ended when a
// step's tables are written (launch_steps.hpp, launch_inputs). The first word is written at the same place in the step
// as without the switch, and the last copy has ended before the launch goes out, so no reader sees a row half way.
//
// The host copy of filled rows is not written: BucketPlan::host_stale says so from then on, and nobody reads or sends a
// row of it that this rewrite did not write itself.
#include "banz/core/ab_switch.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace banz::core::session {

inline constexpr const char* kRowFillEnv   = "BANZ_CORE_TABLE_ROW_FILL";
inline constexpr size_t      kSeedRows     = 64u;       // rows of 4 byte words: always whole 256 byte vectors
inline constexpr size_t      kFillMinRows  = 256u;      // a shorter run goes over the host link whole
inline constexpr size_t      kFillMinBytes = 1u << 18u;  // so does a table whose run is small
inline ab::Live<bool>        g_row_fill_turns{kRowFillEnv, ab::parse_01};

// Read once a process, or this block's side when the two forms take turns (BANZ_CORE_AB).
inline bool row_fill_on() noexcept {
    static const bool own = [] {
        const char* v = std::getenv(kRowFillEnv);
        return v != nullptr && std::strcmp(v, "1") == 0;
    }();
    return g_row_fill_turns.pick(own);
}

// The rows the host sends of a run of `rows` equal rows of `row_bytes` bytes that starts at card address `va`.
inline size_t rows_sent(bool fill, uint64_t va, size_t row_bytes, size_t rows) noexcept {
    const bool long_run = fill && rows >= kFillMinRows && rows * row_bytes >= kFillMinBytes;
    return long_run && va % 256u == 0u ? kSeedRows : rows;
}

// The rest of that run on the card: `sent` rows stand there, copy(to, from, bytes) ends before it returns.
template <class Copy>
inline bool spread_rows(uint64_t va, size_t row_bytes, size_t rows, size_t sent, const Copy& copy) {
    for (size_t have = sent; have < rows;) {
        const size_t n = std::min(have, rows - have);
        if (!copy(va + have * row_bytes, va, n * row_bytes)) return false;
        have += n;
    }
    return true;
}

inline void say_row_fill(size_t rows, size_t sent, size_t copies) {
    static const bool once = (std::fprintf(stderr, "[INFO] %s: launch tables of %zu rows, %zu rows of a run sent, %zu "
                                           "copies on the card\n", kRowFillEnv, rows, sent, copies), true);
    (void)once;
}

}  // namespace banz::core::session
