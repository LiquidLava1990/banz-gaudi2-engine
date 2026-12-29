#pragma once
// Key index launches of a step whose rows come from several chat slots, in whole row tiles (pure host plan).
//
// A matrix index launch serves rows of one slot only (one block table row) and writes whole row tiles. A step that
// holds a prompt beside writing chats therefore went to the slow score for every row. plan_windows() splits the step's
// real rows into runs of one slot and gives each run of at least one tile windows of whole tiles inside the run: one
// window of floor(rows / tile) tiles from the run's first row and, when the run is not whole tiles, one more tile that
// ends on the run's last row. The rows read twice belong to the same slot and get the same scores, so the order of
// the launches does not matter and no launch writes a row of another run or past the step's rows.
// Runs shorter than a tile (writing chats' rows, a prompt's first or last rows) stay on the slow score, each alone
// wherever it sits (touching ones in one range), so one bad run never sends the whole step there. Any card count: the
// index heads are split over the cards, the rows are not, so every card plans the same windows.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace banz::core::key_search {

struct RowRun {
    uint32_t r0   = 0u;  // first row of the run in the step
    uint32_t rows = 0u;
    int32_t  slot = -1;
};

// Consecutive real rows of one slot among the first `r_real` rows; a padding row (position -1) ends a run and is in
// none. No slot table: no runs (the caller keeps today's way).
inline std::vector<RowRun> split_runs(const int32_t* slots, size_t slots_count, const int32_t* pos, size_t pos_count,
                                      uint32_t r_real) {
    std::vector<RowRun> runs;
    if (slots == nullptr) return runs;
    const uint32_t n    = static_cast<uint32_t>(std::min<size_t>(r_real, slots_count));
    bool           open = false;
    for (uint32_t r = 0u; r < n; ++r) {
        const bool pad = pos != nullptr && r < pos_count && pos[r] < 0;
        if (pad) {
            open = false;
            continue;
        }
        if (open && runs.back().slot == slots[r]) {
            ++runs.back().rows;
            continue;
        }
        runs.push_back(RowRun{r, 1u, slots[r]});
        open = true;
    }
    return runs;
}

using RowWindow = RowRun;  // a launch: `rows` is a whole number of tiles, all of slot `slot`

struct WindowPlan {
    bool                   ok  = false;
    std::vector<RowRun>    slow;       // row ranges kept on the slow score, by row (slot -1: rows of several slots)
    std::vector<RowWindow> windows;    // matrix launches, any order
    const char*            why = "";   // reason when refused
};

// Whole tile windows inside one run of at least one tile; empty for a shorter run or a zero tile.
inline std::vector<RowWindow> run_windows(const RowRun& run, uint32_t tile) {
    std::vector<RowWindow> out;
    if (tile == 0u || run.rows < tile) return out;
    const uint32_t whole = (run.rows / tile) * tile;
    out.push_back(RowWindow{run.r0, whole, run.slot});
    if (whole != run.rows) out.push_back(RowWindow{run.r0 + run.rows - tile, tile, run.slot});
    return out;
}

// Ranges sorted by row with touching or overlapping ones joined (one slow launch scores rows of any slots); a joined
// range of two slots has slot -1.
inline std::vector<RowRun> merge_ranges(std::vector<RowRun> ranges) {
    std::sort(ranges.begin(), ranges.end(), [](const RowRun& a, const RowRun& b) { return a.r0 < b.r0; });
    std::vector<RowRun> out;
    for (const RowRun& r : ranges) {
        if (r.rows == 0u) continue;
        if (out.empty() || out.back().r0 + out.back().rows < r.r0) {
            out.push_back(r);
            continue;
        }
        RowRun&        last = out.back();
        const uint32_t end  = std::max(last.r0 + last.rows, r.r0 + r.rows);
        last.slot           = last.slot == r.slot ? last.slot : -1;
        last.rows           = end - last.r0;
    }
    return out;
}

// Runs of at least a tile get windows; every shorter run stays on the slow score alone (wherever it sits), never the
// whole step. Refused (today's slow score for the whole step) only without a tile, without rows, with more real rows
// than the plan, or with no run of a whole tile.
inline WindowPlan plan_windows(const int32_t* slots, size_t slots_count, const int32_t* pos, size_t pos_count,
                               uint32_t r_real, uint32_t tile, uint32_t plan_rows) {
    WindowPlan plan;
    if (tile == 0u || r_real == 0u || r_real > plan_rows) {
        plan.why = "no tile, no rows or more rows than the plan";
        return plan;
    }
    std::vector<RowRun> slow;
    for (const RowRun& r : split_runs(slots, slots_count, pos, pos_count, r_real)) {
        const std::vector<RowWindow> w = run_windows(r, tile);
        if (w.empty()) slow.push_back(r);
        plan.windows.insert(plan.windows.end(), w.begin(), w.end());
    }
    plan.slow = merge_ranges(std::move(slow));
    plan.ok   = !plan.windows.empty();
    plan.why  = plan.ok ? "" : "no run of a whole tile";
    return plan;
}

inline bool covers(const RowRun& r, uint32_t row) {
    return row >= r.r0 && row < r.r0 + r.rows;
}

// The plan's promise, checked on the runs: every window is whole tiles inside one run of its slot and inside the
// plan's rows, no slow range meets a window, and every real row is in a window or a slow range.
inline bool plan_sound(const WindowPlan& plan, const std::vector<RowRun>& runs, uint32_t tile, uint32_t plan_rows) {
    if (!plan.ok) return true;
    for (const RowWindow& w : plan.windows) {
        const auto inside = [&](const RowRun& r) {
            return r.slot == w.slot && w.r0 >= r.r0 && w.r0 + w.rows <= r.r0 + r.rows;
        };
        const auto meets = [&](const RowRun& s) { return s.r0 < w.r0 + w.rows && w.r0 < s.r0 + s.rows; };
        if (w.rows == 0u || w.rows % tile != 0u || w.r0 + w.rows > plan_rows) return false;
        if (std::none_of(runs.begin(), runs.end(), inside) || std::any_of(plan.slow.begin(), plan.slow.end(), meets)) {
            return false;
        }
    }
    for (const RowRun& r : runs) {
        for (uint32_t row = r.r0; row < r.r0 + r.rows; ++row) {
            const auto has = [row](const RowRun& w) { return covers(w, row); };
            if (std::none_of(plan.windows.begin(), plan.windows.end(), has) &&
                std::none_of(plan.slow.begin(), plan.slow.end(), has)) {
                return false;
            }
        }
    }
    return true;
}

}  // namespace banz::core::key_search
