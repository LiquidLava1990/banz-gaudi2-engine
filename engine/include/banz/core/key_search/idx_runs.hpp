#pragma once
// Key index scoring by runs of one chat slot (`BANZ_DSV41_IDX_RUNS`, "1" = on, default off). Pure host parts only;
// nothing calls them yet.
//
// The MME indexer refuses a step whose rows come from several chats (verify_uniform_bt_and_reach), so the whole step
// takes the slow TPC score. Split into runs of one slot, each run can be scored on its own, its per-row tensors
// moved by r0 rows. A matrix launch covers its rows rounded up to the 256 row tile and so writes scores into the rows
// after its run. plan() keeps those rows from standing: matrix runs go first by row (a later run rewrites the rows an
// earlier one wrote past its end), then the slow score of every other run; a run whose rounding would pass the plan's
// rows goes slow. order_safe() checks any order against that rule. The scheduler puts decode rows before prompt rows,
// so the small decode runs sit before the matrix runs and are never written past.

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "banz/core/switch_text.hpp"
#include "run_windows.hpp"

namespace banz::core::key_search::idx_runs {

inline bool on() {
    static const bool v = [] {
        return ::banz::core::sw::is_one("BANZ_DSV41_IDX_RUNS");
    }();
    return v;
}

// A run of one slot and the split into runs live in the core (run_windows.hpp).
using Run = ::banz::core::key_search::RowRun;
using ::banz::core::key_search::split_runs;

// Device addresses of the per-row tensors of one indexer launch, and their bytes per row.
struct RowAddrs {
    uint64_t q = 0u, w = 0u, positions = 0u, block_tables = 0u, cand = 0u, scores = 0u;
};
struct RowStrides {
    uint64_t q = 0u, w = 0u, positions = 0u, block_tables = 0u, cand = 0u, scores = 0u;  // scores: s_act * 2
};

inline RowAddrs moved(const RowAddrs& base, const RowStrides& st, uint32_t r0) {
    const uint64_t r = r0;
    return RowAddrs{base.q + r * st.q,           base.w + r * st.w,       base.positions + r * st.positions,
                    base.block_tables + r * st.block_tables, base.cand + r * st.cand, base.scores + r * st.scores};
}

struct Launch {
    Run      run{};
    bool     matrix = false;
    uint32_t padded = 0u;  // rows the launch writes from run.r0 (the run's rows on the slow score)
};

inline uint32_t round_up(uint32_t rows, uint32_t tile) {
    return tile == 0u ? rows : ((rows + tile - 1u) / tile) * tile;
}

// Matrix launches (runs of at least `min_rows` whose rounded rows stay within `plan_rows`) first by row, then the
// slow score of every other run by row.
inline std::vector<Launch> plan(const std::vector<Run>& runs, uint32_t min_rows, uint32_t plan_rows, uint32_t tile) {
    std::vector<Launch> matrix, slow;
    for (const Run& r : runs) {
        const uint32_t padded = round_up(r.rows, tile);
        if (r.rows >= min_rows && uint64_t(r.r0) + padded <= plan_rows) {
            matrix.push_back(Launch{r, true, padded});
        } else {
            slow.push_back(Launch{r, false, r.rows});
        }
    }
    const auto by_row = [](const Launch& a, const Launch& b) { return a.run.r0 < b.run.r0; };
    std::sort(matrix.begin(), matrix.end(), by_row);
    std::sort(slow.begin(), slow.end(), by_row);
    matrix.insert(matrix.end(), slow.begin(), slow.end());
    return matrix;
}

inline bool overlaps(uint64_t a0, uint64_t a1, uint64_t b0, uint64_t b1) {
    return a0 < b1 && b0 < a1;
}

// True when no launch writes past its run into the rows of a run launched before it (those rows would then hold the
// spill, not their own scores).
inline bool order_safe(const std::vector<Launch>& launches) {
    for (size_t i = 0u; i < launches.size(); ++i) {
        const Launch&  l      = launches[i];
        const uint64_t spill0 = uint64_t(l.run.r0) + l.run.rows, spill1 = uint64_t(l.run.r0) + l.padded;
        for (size_t j = 0u; j < i && spill1 > spill0; ++j) {
            const Run& e = launches[j].run;
            if (overlaps(spill0, spill1, e.r0, uint64_t(e.r0) + e.rows)) return false;
        }
    }
    return true;
}

}  // namespace banz::core::key_search::idx_runs
