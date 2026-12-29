// SPDX-License-Identifier: Apache-2.0
// Records of one decode scoring launch on the matrix engine, built from banz/core/key_search/idx_score_mme.hpp's plan
// (BANZ_DECODE_IDX_MME, off by default). Per group of rows that read the same keys:
//   - gather: one key tile of the group's key row, slots [s_start, s_start + s_tile) (at most 1,024, a multiple of
//     128), into SRAM as BF16 [s_tile, 128]; compressed rows at or past the key row's C (c_limit) are written +0. The
//     prompt path's key gather, mode 0, with bt_row = key_row.
//   - matrix job: the q rows of a row span [r_start, r_start + r_span), all heads of the card (M = r_span x heads, at
//     most 256), times the gathered tile: FP32 dots [M, N], N = s_tile. One template a shape (M, N).
//   - reduce: the prompt path's reduce with an I32 bound array [rows] in place of positions (its POS_IS_NVALID flag):
//     relu, bf16 weights, ordered FP32 head sum; slots below a row's bound get the score, slots from the bound to the
//     record's end -inf, rows with bound -1 untouched. A fill (no matrix job) writes -inf without dots, for slots past
//     the group's key tiles.
// The bound is a parameter: idx_mme_bounds_valid gives today's (each row's valid count, exact at C, never rounded up to
// a candidate block of 8); a bound past a row's valid count is refused, no key lies there. Records stop at each row's
// tile end (its reach rounded up to 128), so bytes past it stay untouched, as the TPC kernel leaves them; rows of a span
// outside the group (padding, another chat) are untouched by that span's records. Scores keep the TPC kernel's layout
// BF16 [S, R], slot fastest, so the cross card sum and the pick read them as they are.
#pragma once

#include "banz/core/key_search/idx_score_mme.hpp"
#include "banz/native_mme_desc.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace banz {

inline constexpr uint32_t kIdxMmeNoMat = UINT32_MAX;  // a reduce record without dots: the -inf fill

struct IdxMmeShape {
    uint32_t m = 0u;  // q rows: span rows x heads
    uint32_t n = 0u;  // keys of the tile
    bool     operator==(const IdxMmeShape&) const = default;
};

struct IdxMmeGatherRec {
    uint32_t key_row = 0u;  // the row whose block table (and candidates) the gather reads
    uint32_t s_start = 0u;
    uint32_t s_tile  = 0u;
    uint32_t c_limit = 0u;  // compressed rows below it are keys: the key row's C
};

struct IdxMmeMatRec {
    uint32_t    gather  = 0u;
    uint32_t    r_start = 0u;  // first row of the span; its q rows start at r_start x heads
    uint32_t    r_span  = 0u;
    IdxMmeShape shape;
};

struct IdxMmeReduceRec {
    uint32_t mat      = kIdxMmeNoMat;
    uint32_t r_start  = 0u;
    uint32_t r_tile   = 0u;
    uint32_t s_start  = 0u;  // first slot written, a multiple of 128
    uint32_t s_tile   = 0u;  // slots written, a multiple of 128
    uint32_t dots_off = 0u;  // dots column of s_start inside the matrix job's tile
    uint32_t bounds   = 0u;  // index of the record's bound array
};

struct IdxMmeJobs {
    bool                         ready = false;
    std::string                  why;  // refusal reason when not ready (the TPC kernel stays)
    uint32_t                     heads = 0u;
    uint32_t                     rows  = 0u;
    std::vector<IdxMmeGatherRec> gathers;
    std::vector<IdxMmeMatRec>    mats;
    std::vector<IdxMmeReduceRec> reduces;
    std::vector<int32_t>         bounds;  // bound arrays [count, rows]; -1: the row is untouched by the record
    std::vector<IdxMmeShape>     shapes;  // distinct templates in first use order
};

// Slot end of what the TPC kernel writes for a row: its reach rounded up to 128; 0 for a row it skips.
inline uint32_t idx_row_end(const IdxMmeLaunch& l, uint32_t r) noexcept {
    if (!idx_row_scored(l, r)) return 0u;
    return (idx_row_reach(l, r) + kIdxMmeSlotTile - 1u) / kIdxMmeSlotTile * kIdxMmeSlotTile;
}

// Today's bounds: each scored row's valid count (the TPC kernel's -inf start), 0 for the other rows.
inline std::vector<uint32_t> idx_mme_bounds_valid(const IdxMmeLaunch& l) {
    std::vector<uint32_t> b(idx_rows(l), 0u);
    for (uint32_t r = 0u; r < idx_rows(l); ++r) b[r] = idx_row_scored(l, r) ? idx_row_valid(l, r) : 0u;
    return b;
}

// Refusal reason of a bound list, empty when it has one bound a row and none past its row's valid count.
inline std::string idx_mme_bounds_refusal(const IdxMmeLaunch& l, const std::vector<uint32_t>& bound) {
    if (bound.size() != idx_rows(l))
        return "bounds: " + std::to_string(bound.size()) + " for " + std::to_string(idx_rows(l)) + " rows";
    for (uint32_t r = 0u; r < idx_rows(l); ++r) {
        if (idx_row_scored(l, r) && bound[r] > idx_row_valid(l, r))
            return "bound " + std::to_string(bound[r]) + " of row " + std::to_string(r) + " past its " +
                   std::to_string(idx_row_valid(l, r)) + " valid keys";
    }
    return {};
}

// Rows of one matrix job: the q rows [r_start, r_start + r_span) are read as one block.
struct IdxMmeSpan {
    uint32_t              r_start = 0u;
    uint32_t              r_span  = 0u;
    std::vector<uint32_t> rows;  // the group's rows inside the span, ascending
};

// The group's rows ascending, cut into spans of at most kIdxMmeMaxM / heads rows.
inline std::vector<IdxMmeSpan> idx_mme_spans(const IdxMmeGroup& g, uint32_t heads) {
    std::vector<uint32_t> rows = g.rows;
    std::sort(rows.begin(), rows.end());
    const uint32_t          cap = kIdxMmeMaxM / heads;
    std::vector<IdxMmeSpan> out;
    for (const uint32_t r : rows) {
        if (out.empty() || r - out.back().r_start >= cap) out.push_back({r, 0u, {}});
        out.back().rows.push_back(r);
        out.back().r_span = r - out.back().r_start + 1u;
    }
    return out;
}

// The group's key tile gathers; returns the index of the first.
inline uint32_t idx_mme_add_gathers(const IdxMmeLaunch& l, const IdxMmeGroup& g, IdxMmeJobs& j) {
    const uint32_t first = static_cast<uint32_t>(j.gathers.size());
    for (uint32_t t = 0u; t < g.jobs; ++t) {
        const uint32_t s0   = t * kIdxMmeKeyTile;
        const uint32_t left = std::min(kIdxMmeKeyTile, g.keys - s0);
        const uint32_t n    = (left + kIdxMmeSlotTile - 1u) / kIdxMmeSlotTile * kIdxMmeSlotTile;
        j.gathers.push_back({g.key_row, s0, n, idx_row_compressed(l, g.key_row)});
    }
    return first;
}

// One matrix job a key tile of the group for the span; returns the index of the first.
inline uint32_t idx_mme_add_mats(uint32_t gather0, uint32_t tiles, const IdxMmeSpan& sp, IdxMmeJobs& j) {
    const uint32_t first = static_cast<uint32_t>(j.mats.size());
    for (uint32_t t = 0u; t < tiles; ++t) {
        const IdxMmeShape shape{sp.r_span * j.heads, j.gathers[gather0 + t].s_tile};
        j.mats.push_back({gather0 + t, sp.r_start, sp.r_span, shape});
        if (std::find(j.shapes.begin(), j.shapes.end(), shape) == j.shapes.end()) j.shapes.push_back(shape);
    }
    return first;
}

// Record edges of a span: 0, the key tile edges and the end of the gathered keys below the span's last row end, and
// each row's end. Between two edges every row of the span is either written whole or untouched.
inline std::vector<uint32_t> idx_mme_edges(const IdxMmeLaunch& l, const IdxMmeSpan& sp, uint32_t key_end) {
    std::vector<uint32_t> e{0u};
    uint32_t              top = 0u;
    for (const uint32_t r : sp.rows) {
        e.push_back(idx_row_end(l, r));
        top = std::max(top, e.back());
    }
    for (uint32_t s = kIdxMmeKeyTile; s < std::min(key_end, top); s += kIdxMmeKeyTile) e.push_back(s);
    e.push_back(std::min(key_end, top));
    std::sort(e.begin(), e.end());
    e.erase(std::unique(e.begin(), e.end()), e.end());
    return e;
}

// Index of a bound array, an existing equal one when there is one.
inline uint32_t idx_mme_bound_array(IdxMmeJobs& j, const std::vector<int32_t>& a) {
    const size_t n = j.rows, count = j.bounds.size() / n;
    for (size_t i = 0u; i < count; ++i) {
        if (std::equal(a.begin(), a.end(), j.bounds.begin() + std::ptrdiff_t(i * n))) return static_cast<uint32_t>(i);
    }
    j.bounds.insert(j.bounds.end(), a.begin(), a.end());
    return static_cast<uint32_t>(count);
}

// Reduce and fill records of a span: one between each two edges, for the span's rows whose end reaches past it.
inline void idx_mme_add_reduces(const IdxMmeLaunch& l, const IdxMmeSpan& sp, uint32_t mat0, uint32_t key_end,
                                const std::vector<uint32_t>& bound, IdxMmeJobs& j) {
    const std::vector<uint32_t> e = idx_mme_edges(l, sp, key_end);
    for (size_t i = 0u; i + 1u < e.size(); ++i) {
        const bool           fill = e[i] >= key_end;
        std::vector<int32_t> a(j.rows, -1);
        for (const uint32_t r : sp.rows) {
            if (idx_row_end(l, r) >= e[i + 1u]) a[r] = fill ? 0 : static_cast<int32_t>(bound[r]);
        }
        IdxMmeReduceRec rec;
        rec.mat      = fill ? kIdxMmeNoMat : mat0 + e[i] / kIdxMmeKeyTile;
        rec.r_start  = sp.r_start;
        rec.r_tile   = sp.r_span;
        rec.s_start  = e[i];
        rec.s_tile   = e[i + 1u] - e[i];
        rec.dots_off = fill ? 0u : e[i] % kIdxMmeKeyTile;
        rec.bounds   = idx_mme_bound_array(j, a);
        j.reduces.push_back(rec);
    }
}

inline void idx_mme_add_group(const IdxMmeLaunch& l, const IdxMmeGroup& g, const std::vector<uint32_t>& bound,
                              IdxMmeJobs& j) {
    const uint32_t g0      = idx_mme_add_gathers(l, g, j);
    const uint32_t key_end = g.jobs == 0u ? 0u : j.gathers.back().s_start + j.gathers.back().s_tile;
    for (const IdxMmeSpan& sp : idx_mme_spans(g, j.heads)) {
        const uint32_t m0 = idx_mme_add_mats(g0, g.jobs, sp, j);
        idx_mme_add_reduces(l, sp, m0, key_end, bound, j);
    }
}

// Records of a planned launch with the -inf bound of each row; not ready (with the reason) when the TPC kernel stays.
inline IdxMmeJobs build_idx_mme_jobs(const IdxMmeLaunch& l, const IdxMmePlan& p, const std::vector<uint32_t>& bound) {
    IdxMmeJobs j;
    j.why = p.ready ? idx_mme_bounds_refusal(l, bound) : p.why;
    if (j.why.empty() && (p.heads == 0u || p.heads > kIdxMmeMaxM)) j.why = "heads of one card outside 1 to 256";
    if (!j.why.empty()) return j;
    j.heads = p.heads;
    j.rows  = idx_rows(l);
    for (const IdxMmeGroup& g : p.groups) idx_mme_add_group(l, g, bound, j);
    j.ready = true;
    return j;
}

// Shape key of a matrix job: q BF16 [m, 128] times the tile BF16 [n, 128] transposed, FP32 dots [m, n].
inline ::ge::MmeShapeKey idx_mme_shape_key(const IdxMmeShape& s) noexcept {
    ::ge::MmeShapeKey key{};
    key.m         = s.m;
    key.k         = kIdxMmeDim;
    key.n         = s.n;
    key.dtype     = ::ge::MmeDType::BF16;
    key.trans_a   = 0u;
    key.trans_b   = 1u;
    key.out_dtype = ::ge::MmeDType::FP32;
    key.batch     = 1u;
    return key;
}

// Template of a matrix job (q from HBM, tile and dots in SRAM), compiled and validated; false with the reason.
inline bool idx_mme_compile(const IdxMmeShape& s, ::ge::MmeDescriptorTemplate& out, std::string* err = nullptr) {
    const bool shape_ok = s.m >= 1u && s.m <= kIdxMmeMaxM && s.n >= kIdxMmeSlotTile && s.n <= kIdxMmeKeyTile &&
                          s.n % kIdxMmeSlotTile == 0u;
    std::string why = shape_ok ? std::string{} : "matrix job " + std::to_string(s.m) + " x " + std::to_string(s.n) +
                                                     " outside 1..256 rows or 128..1024 keys by 128";
    ::ge::NativeMmeOptions opts{};
    opts.mem_a = ::ge::MmeMemorySpace::HBM;
    opts.mem_b = ::ge::MmeMemorySpace::SRAM;
    opts.mem_c = ::ge::MmeMemorySpace::SRAM;
    ::ge::NativeMmeCompileResult cr;
    if (why.empty()) cr = ::ge::compile_gaudi2_mme_descriptor(idx_mme_shape_key(s), opts);
    if (why.empty() && (!cr.ok || cr.tmpl.descs.empty())) why = "matrix job compile: " + cr.error;
    if (why.empty() && !::ge::validate_gaudi2_mme_desc(cr.tmpl, &why)) why = "matrix job validate: " + why;
    if (!why.empty()) {
        if (err != nullptr) *err = why;
        return false;
    }
    out = std::move(cr.tmpl);
    return true;
}

}  // namespace banz
