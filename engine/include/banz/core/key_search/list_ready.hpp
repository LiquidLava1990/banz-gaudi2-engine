#pragma once
// Matrix attention: when the list a layer's tiles are built from is complete, and the check that the
// list as read holds the picks it must hold.
//
// The tile builder (MmeAttnCache::run_layer) copies the layer's list to the host and may wait only for a recorded
// compute0 target ("early wake") instead of the whole chain. That target stands for "list written" only when the
// launch it belongs to ends with idx_emit: the fused select and emit chain. A lone idx_select (the active index path's
// kind 2) leaves idx_emit to its own trace op, later on compute0, so a list copied at the select's target holds the
// host window prefix and -1 where the picks go (attention probe p2, 12-23: 34 of 40 layers attended the window only).
//
// What idx_emit writes for a row (kernels/src/banz_dsv41_idx_select_bf16.c:3,10 and banz_dsv41_idx_emit_i32.c:4-7,80):
// K = min(topk, C) entries from slot `window` on, C = (pos + 1) / ratio; the host seq_meta count is window + min(C,
// 512), so K = count - window. Without candidates the items are the slots s < C, so all K entries are positions below
// C. With candidates the items are 8 * ceil(C / 8) slots of ascending candidate blocks: a pick in the last, partial
// block may be a position at or past C, which emits -1, so up to 7 trailing entries may legitimately be -1.
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

namespace banz::core::key_search::list_ready {

inline constexpr size_t   kLayers    = 128u;
inline constexpr uint32_t kCandSlack = 7u;    // candidate block of 8 slots: at most 7 positions past C
inline constexpr uint64_t kFullEvery = 64u;   // the full row scan runs on every 64th step; the ends every step

// Records `target` as layer `lid`'s list-ready target when the launch ends with idx_emit; otherwise clears it, so the
// builder waits for the whole chain.
inline void note_launch(std::array<uint64_t, kLayers>& targets, int32_t lid, uint64_t target, bool ends_with_emit) noexcept {
    if (lid < 0 || static_cast<size_t>(lid) >= targets.size()) return;
    targets[static_cast<size_t>(lid)] = (ends_with_emit && target != 0ULL) ? target : 0ULL;
}

// The layer's list as the builder sees it.
struct ListShape {
    uint32_t list_width = 0u;
    uint32_t window     = 0u;
    bool     cand       = false;   // the list's source layer selects through candidate blocks
};

struct Missing {
    uint32_t rows  = 0u;   // rows that expect picks and lost some
    uint32_t want  = 0u;   // rows that expect picks
    int32_t  first = -1;   // first such row
    uint32_t holes = 0u;   // -1 entries of the first such row inside its pick slots (full scan; 0 on the ends check)
};

// The row's -1 entries inside [w, w + k) beyond the legitimate tail: full scan, or the ends (the first slot and the
// last slot that must hold a pick) when `full` is false. 0 means the row holds its picks.
// Candidate entries are ascending, so the legitimate -1 run is the last <= 7 pick slots: with k above 7 the first slot
// and slot w + k - 8 must hold picks; with k of 7 or less every pick may lie past C, so nothing can be required.
inline uint32_t row_holes(const int32_t* row, uint32_t w, uint32_t k, bool cand, bool full) noexcept {
    const uint32_t slack = cand ? kCandSlack : 0u;
    if (k <= slack) return 0u;
    if (!full) {
        const uint32_t last = w + k - 1u - slack;
        return (row[w] < 0 ? 1u : 0u) + (last != w && row[last] < 0 ? 1u : 0u);
    }
    uint32_t neg = 0u;
    for (uint32_t s = w; s < w + k; ++s) neg += row[s] < 0 ? 1u : 0u;
    return neg > slack ? neg : 0u;
}

// Rows [q0, q1) that expect picks (q_pos >= 0, kv_len above the window, count above the window) and lost some.
// seq_meta: [rows, 4] (kv_len, q_pos, tree, count) from row 0; list: rows from `list_q0`, list_width ints a row.
inline Missing rows_missing_picks(const int32_t* seq_meta, const int32_t* list, uint32_t list_q0, uint32_t q0,
                                  uint32_t q1, const ListShape& shape, bool full) noexcept {
    Missing m;
    if (seq_meta == nullptr || list == nullptr || q0 < list_q0 || shape.window >= shape.list_width) return m;
    const auto w = static_cast<int32_t>(shape.window), lw = static_cast<int32_t>(shape.list_width);
    for (uint32_t q = q0; q < q1; ++q) {
        const int32_t* sm = seq_meta + size_t(q) * 4u;
        const int32_t  sc = sm[3] < lw ? sm[3] : lw;
        if (sm[1] < 0 || sm[0] <= w || sc <= w) continue;
        ++m.want;
        const int32_t* row   = list + size_t(q - list_q0) * shape.list_width;
        const uint32_t holes = row_holes(row, shape.window, static_cast<uint32_t>(sc - w), shape.cand, full);
        if (holes == 0u) continue;
        if (m.rows++ == 0u) {
            m.first = static_cast<int32_t>(q);
            m.holes = full ? holes : 0u;
        }
    }
    return m;
}

// The guard: false with an actionable error when any row of [q0, q1) lost picks.
inline bool check_picks(const int32_t* seq_meta, const int32_t* list, uint32_t list_q0, uint32_t q0, uint32_t q1,
                        const ListShape& shape, bool full, int32_t lid, std::string* err) {
    const Missing m = rows_missing_picks(seq_meta, list, list_q0, q0, q1, shape, full);
    if (m.rows == 0u) return true;
    if (err != nullptr) {
        *err = "mme_attn layer " + std::to_string(lid) + ": " + std::to_string(m.rows) + " of " +
               std::to_string(m.want) + " rows lost picks in the list as read (first row " + std::to_string(m.first) +
               (full ? ", " + std::to_string(m.holes) + " entries -1" : std::string(", an end slot -1")) +
               "); the list was copied before idx_emit wrote it, so the step is refused instead of attending a part "
               "of it (check the list-ready target, banz_dsv41_list_ready.hpp)";
    }
    return false;
}

}  // namespace banz::core::key_search::list_ready
