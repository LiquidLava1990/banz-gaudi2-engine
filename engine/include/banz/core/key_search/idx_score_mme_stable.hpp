// SPDX-License-Identifier: Apache-2.0
#pragma once
// Decode score records that stay the same from step to step, so a caller that stages its card chains by op list
// reuses one staged chain while every row stays inside its 128 slot tile (a 6 row chat at compress ratio 4 keeps its
// records for about 500 tokens). The step's real -inf bounds travel in the bound arrays, a tensor the caller uploads
// each step, never in the ops. Built on banz/core/key_search/idx_score_mme_jobs.hpp:
//   - Tile launch: every scored row's position moved to the last position whose compressed count is the row's tile end
//     (its reach rounded up to 128). Scored rows, row ends, groups, key tiles and fills stay those of the real launch;
//     only the gathers' row limit (the key row's tile end in place of its C) and the bounds differ.
//   - Real bounds: each bound array entry above 0 (a row the reduce scores) becomes the row's real valid count; 0 (the
//     -inf fill) and -1 (untouched) stay. Bound arrays are compared by their pattern of -1, 0 and above 0 only, so
//     the array count and indices are those of the tile launch too.
//   - Exact: a gather reads its key row's pool rows up to the tile end. The rows of a group share one block table, so
//     below a row's valid count every row reads the same pool rows, written before the score; from the chat's newest
//     row on the pool is stale (in the chat's own blocks, or +0 off the table), and every slot from a row's valid count
//     on is written -inf by its bound, so the scores are the bytes of the real launch's records.
// Dense layers only: with candidates the valid count depends on candidate lists the card writes in the step. A row
// whose tile end lies past its block table is refused (the real valid count would be capped by the table).
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "banz/core/key_search/idx_score_mme_jobs.hpp"

namespace banz {

struct IdxMmeStable {
    IdxMmeJobs jobs;     // ready with the real bounds, or not ready with the reason (the TPC kernel stays)
    uint64_t   sig = 0u;  // the records without the bound values; never 0 when ready
};

// The launch with every scored row moved to its tile end.
inline IdxMmeLaunch idx_mme_tile_launch(const IdxMmeLaunch& l) {
    IdxMmeLaunch t = l;
    for (uint32_t r = 0u; r < idx_rows(l); ++r) {
        const uint32_t end = idx_row_end(l, r);
        if (end > 0u) t.positions[r] = static_cast<int32_t>(uint64_t(end) * l.ratio - 1u);
    }
    return t;
}

// Why the stable records cannot serve this launch; empty when they can.
inline std::string idx_mme_stable_refusal(const IdxMmeLaunch& l) {
    if (l.use_cand) return "stable records: candidate lists are written on the card";
    const uint64_t cover = uint64_t(l.table_width) * l.block_rows;
    for (uint32_t r = 0u; r < idx_rows(l); ++r) {
        if (idx_row_end(l, r) > cover)
            return "stable records: tile end " + std::to_string(idx_row_end(l, r)) + " of row " + std::to_string(r) +
                   " past its block table of " + std::to_string(cover) + " rows";
    }
    return {};
}

inline uint64_t idx_mme_sig_mix(uint64_t h, uint64_t v) noexcept { return (h ^ v) * 1099511628211ull; }

// Signature of records without the bound values (each entry as -1, 0 or above 0); 0 only for records not ready.
inline uint64_t idx_mme_jobs_sig(const IdxMmeJobs& j) {
    if (!j.ready) return 0u;
    uint64_t h = idx_mme_sig_mix(14695981039346656037ull, (uint64_t(j.heads) << 32u) | j.rows);
    for (const IdxMmeGatherRec& g : j.gathers) {
        h = idx_mme_sig_mix(h, (uint64_t(g.key_row) << 32u) | g.s_start);
        h = idx_mme_sig_mix(h, (uint64_t(g.s_tile) << 32u) | g.c_limit);
    }
    for (const IdxMmeMatRec& m : j.mats) {
        h = idx_mme_sig_mix(h, (uint64_t(m.gather) << 32u) | m.r_start);
        h = idx_mme_sig_mix(h, (uint64_t(m.r_span) << 40u) | (uint64_t(m.shape.m) << 20u) | m.shape.n);
    }
    for (const IdxMmeReduceRec& rd : j.reduces) {
        h = idx_mme_sig_mix(h, (uint64_t(rd.mat) << 32u) | rd.bounds);
        h = idx_mme_sig_mix(h, (uint64_t(rd.r_start) << 32u) | rd.r_tile);
        h = idx_mme_sig_mix(h, (uint64_t(rd.s_start) << 32u) | rd.s_tile);
        h = idx_mme_sig_mix(h, rd.dots_off);
    }
    for (const int32_t b : j.bounds) h = idx_mme_sig_mix(h, b < 0 ? 0u : b == 0 ? 1u : 2u);
    return h | 1u;
}

// Records of the tile launch carrying the real launch's bounds; not ready (with the reason) when the TPC stays.
inline IdxMmeStable idx_mme_stable_jobs(const IdxMmeLaunch& l, bool on, uint32_t min_slots) {
    IdxMmeStable st;
    st.jobs.why = idx_mme_refusal(l, on, min_slots);
    if (st.jobs.why.empty()) st.jobs.why = idx_mme_stable_refusal(l);
    if (!st.jobs.why.empty()) return st;
    const IdxMmeLaunch t = idx_mme_tile_launch(l);
    st.jobs              = build_idx_mme_jobs(t, plan_idx_score_mme(t, on, min_slots), idx_mme_bounds_valid(t));
    if (!st.jobs.ready) return st;
    const std::vector<uint32_t> real = idx_mme_bounds_valid(l);
    for (size_t i = 0u; i < st.jobs.bounds.size(); ++i) {
        int32_t& b = st.jobs.bounds[i];
        if (b > 0) b = static_cast<int32_t>(real[i % st.jobs.rows]);
    }
    st.sig = idx_mme_jobs_sig(st.jobs);
    return st;
}

// True when row r reads the keys row k reads at every slot where k reads one: the same block table row and, with
// candidates, the same block wherever k's candidate row holds one (r may hold more: a longer row of the same chat).
inline bool idx_mme_row_covers(const IdxMmeLaunch& l, uint32_t r, uint32_t k) noexcept {
    const size_t w = l.table_width;
    if (!std::equal(l.block_tables.begin() + std::ptrdiff_t(size_t(k) * w),
                    l.block_tables.begin() + std::ptrdiff_t(size_t(k + 1u) * w),
                    l.block_tables.begin() + std::ptrdiff_t(size_t(r) * w)))
        return false;
    for (size_t g = 0u; l.use_cand && g < l.cand_blocks; ++g) {
        const int32_t kc = l.cand[size_t(k) * l.cand_blocks + g];
        if (kc >= 0 && l.cand[size_t(r) * l.cand_blocks + g] != kc) return false;
    }
    return true;
}

// Gathers made the same step to step, for callers that key a staged chain by the records:
//   - row limit: each gather reads to its tile end (s_start + s_tile) in place of its key row's C, which moves every
//     `ratio` tokens;
//   - key row: the last real row (position at least 0; a padding row's table is whatever it held before) of `l` that
//     covers the plan's key row (idx_mme_row_covers). The plan takes the first of the rows with the largest valid
//     count, and which of a chat's rows that is moves with every accepted token (rows p to p + 5 tie in C by position
//     mod ratio); the last row of a chat holds the largest C, so it covers the others, at every step.
// Exact: a gather's bytes depend only on the table and candidate rows it reads, its slots and its row limit. Below
// each group row's valid count the new key row reads what the plan's did; past it the reduce writes -inf from the
// row's real bound on.
inline void idx_mme_steady_gathers(const IdxMmeLaunch& l, IdxMmeJobs& j) {
    std::vector<int64_t> last(idx_rows(l), -1);  // the last covering row of a key row, found once
    for (IdxMmeGatherRec& g : j.gathers) {
        g.c_limit = g.s_start + g.s_tile;
        if (g.key_row >= last.size()) continue;
        int64_t& to = last[g.key_row];
        for (uint32_t r = idx_rows(l); to < 0 && r-- > g.key_row;) {
            if (r == g.key_row || (l.positions[r] >= 0 && idx_mme_row_covers(l, r, g.key_row))) to = r;
        }
        g.key_row = static_cast<uint32_t>(to);
    }
}

// True when row r's candidate row is the identity list of its C (block g is g below the row's block count, -1 past
// it), the lists the wide hook builds on the host.
inline bool idx_mme_cand_identity(const IdxMmeLaunch& l, uint32_t r) noexcept {
    const uint32_t nb = (idx_row_compressed(l, r) + kIdxMmeCandBlock - 1u) / kIdxMmeCandBlock;
    for (uint32_t g = 0u; g < l.cand_blocks; ++g) {
        if (l.cand[size_t(r) * l.cand_blocks + g] != (g < nb ? int32_t(g) : -1)) return false;
    }
    return true;
}

// The launch with each scored row moved to its coarse end: its tile end rounded up to `granule` slots, at most the
// scores' slots (and, dense, at least its tile end and at most its table's rows past that). Identity candidate rows
// follow their new C; a row with other candidates keeps its position. A step moves a coarse end once a granule.
inline IdxMmeLaunch idx_mme_coarse_launch(const IdxMmeLaunch& l, uint32_t granule) {
    IdxMmeLaunch   t     = l;
    const uint32_t g     = granule == 0u ? kIdxMmeSlotTile : granule;
    const uint32_t table = l.table_width * l.block_rows / kIdxMmeSlotTile * kIdxMmeSlotTile;
    for (uint32_t r = 0u; r < idx_rows(l); ++r) {
        if (!idx_row_scored(l, r) || (l.use_cand && !idx_mme_cand_identity(l, r))) continue;
        const uint32_t end = idx_row_end(l, r);
        uint32_t       ce  = std::min((end + g - 1u) / g * g, l.slots);
        if (!l.use_cand) ce = std::min(ce, std::max(end, table));
        ce               = std::max(ce, end);
        t.positions[r]   = static_cast<int32_t>(uint64_t(ce) * l.ratio - 1u);
        if (!l.use_cand) continue;
        const uint32_t nb = std::min((ce + kIdxMmeCandBlock - 1u) / kIdxMmeCandBlock, l.cand_blocks);
        for (uint32_t b = 0u; b < l.cand_blocks; ++b) t.cand[size_t(r) * l.cand_blocks + b] = b < nb ? int32_t(b) : -1;
    }
    return t;
}

// Records for a wide decode launch keyed by a staged chain: built on the coarse launch (idx_mme_coarse_launch, one
// granule of slots a row, a key tile by default), the real valid counts in the bound arrays, steady gathers on the
// real rows. Records then change when a row's coarse end moves (about once every granule x ratio tokens a chat) in
// place of every step. Scores below each row's tile end are today's bytes; from its valid count to its coarse end the
// row gets -inf (today's kernel leaves the slots past its tile end untouched; nothing reads past a row's reach).
inline IdxMmeJobs idx_mme_wide_jobs(const IdxMmeLaunch& l, uint32_t min_slots, uint32_t granule = kIdxMmeKeyTile) {
    IdxMmeJobs j;
    j.why = idx_mme_refusal(l, true, min_slots);
    if (!j.why.empty()) return j;
    const IdxMmeLaunch t = idx_mme_coarse_launch(l, granule);
    j                    = build_idx_mme_jobs(t, plan_idx_score_mme(t, true, min_slots), idx_mme_bounds_valid(t));
    if (!j.ready) return j;
    const std::vector<uint32_t> real = idx_mme_bounds_valid(l);
    for (size_t i = 0u; i < j.bounds.size(); ++i) {
        int32_t& b = j.bounds[i];
        if (b > 0) b = static_cast<int32_t>(real[i % j.rows]);
    }
    idx_mme_steady_gathers(l, j);
    return j;
}

}  // namespace banz
