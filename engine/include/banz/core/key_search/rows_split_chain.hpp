// The attention's shard decision: which rows of a key index layer's list each card reads back and builds.
//
// With the tile plan built in shards each rank reads and builds only its own rows of the list, then the plans are
// shared on the host. The shard cut is work weighted over query chunks from the host seq meta, so it is known before
// the search.
// Model agnostic: seq meta rows of 4 ints (keys, position, unused, list slots), sizes and counts only.
#pragma once

#include "banz/core/key_search/early_shard.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <utility>

namespace banz::core::key_search {

// One piece's inputs to the shard cut.
struct ShardCutIn {
    const int32_t* seq_meta   = nullptr;  // 4 ints a row: keys, position (< 0 pad), unused, list slots
    uint32_t       eff_rows   = 0u;
    uint32_t       bq         = 0u;       // query rows a chunk
    uint32_t       world      = 0u;
    int32_t        window     = 0;        // sliding window keys (read without the list)
    int32_t        list_width = 0;
};

// Chunk cuts of `world` cards: card r takes chunks [cuts[r], cuts[r + 1]).
template <uint32_t MaxQ, uint32_t MaxW>
struct ShardCuts {
    std::array<uint64_t, MaxQ + 1u> pref{};
    std::array<uint32_t, MaxW + 1u> cuts{};
    uint32_t                        world  = 0u;
    uint32_t                        chunks = 0u;
};

namespace shard_cut_detail {

// List keys a row reads past the window, plus 1 a chunk (an empty chunk still costs a little).
inline uint64_t chunk_weight(const ShardCutIn& in, uint32_t q0, uint32_t q1) noexcept {
    uint64_t w = 1ULL;
    for (uint32_t q = q0; q < q1; ++q) {
        const int32_t kvl = in.seq_meta[size_t(q) * 4u + 0u];
        const int32_t qp  = in.seq_meta[size_t(q) * 4u + 1u];
        if (qp < 0 || kvl <= in.window) continue;
        const int32_t sc = std::min<int32_t>(in.seq_meta[size_t(q) * 4u + 3u], in.list_width);
        const int32_t ce = std::min(sc, kvl) - in.window;
        if (ce > 0) w += static_cast<uint64_t>(ce);
    }
    return w;
}

inline uint64_t distance(uint64_t a, uint64_t b) noexcept { return a >= b ? a - b : b - a; }

// The chunk in [lo, hi] whose prefix is nearest to `tgt`, the first on a tie.
template <size_t N>
uint32_t nearest_chunk(const std::array<uint64_t, N>& pref, uint64_t tgt, uint32_t lo, uint32_t hi) noexcept {
    uint32_t best = lo;
    for (uint32_t qc = lo + 1u; qc <= hi; ++qc) {
        if (distance(pref[qc], tgt) < distance(pref[best], tgt)) best = qc;
    }
    return best;
}

}  // namespace shard_cut_detail

// Contiguous chunk cut balancing the list keys over `world` cards, every card at least one chunk. False (and `out`
// with world 0) when there are no cards, more than MaxW, fewer chunks than cards or more than MaxQ, or no seq meta.
template <uint32_t MaxQ, uint32_t MaxW>
bool work_weighted_cuts(const ShardCutIn& in, ShardCuts<MaxQ, MaxW>& out) noexcept {
    out = ShardCuts<MaxQ, MaxW>{};
    if (in.seq_meta == nullptr || in.bq == 0u || in.world == 0u || in.world > MaxW) return false;
    const uint32_t nqc = (in.eff_rows + in.bq - 1u) / in.bq;
    if (nqc < in.world || nqc > MaxQ) return false;
    for (uint32_t qc = 0u; qc < nqc; ++qc) {
        const uint32_t q0  = qc * in.bq;
        out.pref[qc + 1u] = out.pref[qc] + shard_cut_detail::chunk_weight(in, q0, std::min(q0 + in.bq, in.eff_rows));
    }
    const uint64_t tot = out.pref[nqc];
    out.cuts[in.world] = nqc;
    for (uint32_t r = 1u; r < in.world; ++r) {
        const uint64_t tgt = (tot * uint64_t(r)) / uint64_t(in.world);
        out.cuts[r] = shard_cut_detail::nearest_chunk(out.pref, tgt, out.cuts[r - 1u] + 1u, nqc - (in.world - r));
    }
    out.world  = in.world;
    out.chunks = nqc;
    return true;
}

// Rows of card `rank` under a cut: its chunks times `bq`, the last card ends at the real rows.
template <uint32_t MaxQ, uint32_t MaxW>
RowSpan shard_rows(const ShardCuts<MaxQ, MaxW>& c, uint32_t rank, uint32_t bq, uint32_t eff_rows) noexcept {
    if (rank >= c.world) return RowSpan{};
    return RowSpan{c.cuts[rank] * bq, std::min(c.cuts[rank + 1u] * bq, eff_rows)};
}

// The attention's one pass over a piece's seq meta before it picks the shard build: which rows read keys past the
// window (and so a list), and whether every such row reads all its compressed keys (the dense compressed path, no list).
struct ShardScanIn {
    const int32_t* seq_meta           = nullptr;
    uint32_t       eff_rows           = 0u;
    int32_t        window             = 0;
    int32_t        list_width         = 0;
    bool           dense_emit         = false;  // the dense compressed path is on and the source emits on the card
    uint32_t       idx_ratio          = 0u;
    uint32_t       idx_topk           = 0u;
    uint32_t       idx_full_slots     = 0u;
    bool           idx_use_cand       = false;
    uint32_t       idx_cand_mc        = 0u;
    uint32_t       idx_cand_src_slots = 0u;
};

struct ShardScan {
    bool     needs_bt = false;  // a row reads keys past the window
    bool     dense    = false;  // every such row reads all its compressed keys
    int32_t  max_kvl  = 0;
    int32_t  max_cc   = 0;
    uint32_t first_bt = 0u;     // first real row past the window (eff_rows when none)
    uint32_t last_bt  = 0u;
};

namespace shard_cut_detail {

// Whether a row with `c_cnt` compressed keys at position `qp` reads all of them (no list needed).
inline bool row_dense(const ShardScanIn& in, int32_t c_cnt, int32_t qp, int32_t slots) noexcept {
    const bool    p2    = in.idx_ratio > 0u && (in.idx_ratio & (in.idx_ratio - 1u)) == 0u;
    const int32_t c_pos = p2 ? ((qp + 1) >> static_cast<uint32_t>(__builtin_ctz(in.idx_ratio)))
                             : ((qp + 1) / static_cast<int32_t>(in.idx_ratio));
    const int32_t sc    = std::min<int32_t>(slots, in.list_width);
    if (c_cnt != c_pos || c_cnt > static_cast<int32_t>(in.idx_topk) || c_cnt > sc - in.window ||
        c_cnt > static_cast<int32_t>(in.idx_full_slots)) {
        return false;
    }
    if (!in.idx_use_cand) return true;
    const uint32_t nb = (static_cast<uint32_t>(c_cnt) + 7u) / 8u;
    return nb <= in.idx_cand_mc && nb * 8u <= in.idx_full_slots && static_cast<uint32_t>(c_cnt) <= in.idx_cand_src_slots;
}

}  // namespace shard_cut_detail

inline ShardScan shard_scan(const ShardScanIn& in) noexcept {
    ShardScan o;
    o.first_bt = in.eff_rows;
    if (in.seq_meta == nullptr) return o;
    bool dense = in.dense_emit && in.window > 0 && in.idx_ratio > 0u;
    for (uint32_t q = 0u; q < in.eff_rows; ++q) {
        const int32_t kvl = in.seq_meta[size_t(q) * 4u + 0u];
        const int32_t qp  = in.seq_meta[size_t(q) * 4u + 1u];
        o.max_kvl         = std::max(o.max_kvl, kvl);
        if (kvl <= in.window) continue;
        o.needs_bt = true;
        if (qp < 0) continue;
        o.first_bt          = std::min(o.first_bt, q);
        o.last_bt           = q;
        const int32_t c_cnt = kvl - in.window;
        o.max_cc            = std::max(o.max_cc, c_cnt);
        dense = dense && shard_cut_detail::row_dense(in, c_cnt, qp, in.seq_meta[size_t(q) * 4u + 3u]);
    }
    o.dense = dense && o.needs_bt && o.first_bt < in.eff_rows;
    return o;
}

// The rest of the shard decision: the chunk rows (deep chunks for long keys) and the chunk count bounds.
struct ShardTakeIn {
    uint32_t eff_rows    = 0u;
    uint32_t world       = 0u;
    uint32_t bq          = 0u;
    uint32_t deep_bq     = 0u;
    bool     deep_usable = false;
    uint32_t plan_rows   = 0u;  // the layer plan's rows (deep chunks need 256 or more)
    int32_t  deep_kv_min = 0;
    bool     bq_override = false;
};

inline uint32_t shard_bq(const ShardScan& s, const ShardTakeIn& t) noexcept {
    const bool deep = t.deep_usable && t.plan_rows >= 256u && !t.bq_override && s.max_kvl >= t.deep_kv_min;
    return deep ? t.deep_bq : t.bq;
}

// Whether the attention builds this layer in shards (each card reads only its rows of the list).
inline bool shard_take(const ShardScan& s, const ShardTakeIn& t, uint32_t max_chunks) noexcept {
    const uint32_t bq = shard_bq(s, t);
    if (bq == 0u || !s.needs_bt || s.dense || s.first_bt >= t.eff_rows) return false;
    const uint32_t nqc = (t.eff_rows + bq - 1u) / bq;
    return nqc >= std::max<uint32_t>(t.world, 4u) && nqc <= max_chunks;
}

// The attention's whole shard decision for one layer of a piece: its gate, the scan, the take and the cut, so the
// attention (at the layer) and the key search split (before the layer's search) read one function.
struct ShardPlanIn {
    bool        build_on       = false;  // shard build switched on
    bool        have_row_slots = false;  // the step's host row slots are known
    bool        has_list       = false;  // the layer reads a list (mask address) and has a sliding window
    uint32_t    max_ranks      = 0u;     // most cards the shard build takes
    uint32_t    rank           = 0u;
    uint32_t    max_chunks     = 0u;
    ShardScanIn scan;                    // seq_meta nullptr: no host seq meta for the layer
    ShardTakeIn take;
};

struct ShardPlan {
    bool        scanned = false;  // the gate passed and the seq meta was scanned
    ShardScan   scan;
    bool        taken   = false;  // the layer builds in shards
    uint32_t    bq      = 0u;
    uint32_t    chunk_b = 0u, chunk_e = 0u;
    RowSpan     rows{};           // this card's rows
    const char* why     = "";     // why not taken
};

inline const char* shard_gate_refusal(const ShardPlanIn& in, uint32_t max_w) noexcept {
    if (!in.build_on) return "attention shard build off";
    if (in.take.world > in.max_ranks || in.take.world > max_w || in.rank >= in.take.world) return "cards past the shard build";
    if (in.take.eff_rows < 64u) return "under 64 rows";
    if (!in.have_row_slots) return "no host row slots";
    if (!in.has_list) return "no list or no sliding window";
    if (in.scan.seq_meta == nullptr) return "no host seq meta";
    return nullptr;
}

template <uint32_t MaxQ, uint32_t MaxW>
ShardPlan shard_plan(const ShardPlanIn& in) noexcept {
    ShardPlan p;
    if (const char* why = shard_gate_refusal(in, MaxW); why != nullptr) {
        p.why = why;
        return p;
    }
    p.scan    = shard_scan(in.scan);
    p.scanned = true;
    if (!shard_take(p.scan, in.take, in.max_chunks)) {
        p.why = "attention not in shard mode (dense path, no row past the window, or chunk count)";
        return p;
    }
    p.bq = shard_bq(p.scan, in.take);
    ShardCutIn cut;
    cut.seq_meta   = in.scan.seq_meta;
    cut.eff_rows   = in.take.eff_rows;
    cut.bq         = p.bq;
    cut.world      = in.take.world;
    cut.window     = in.scan.window;
    cut.list_width = in.scan.list_width;
    ShardCuts<MaxQ, MaxW> c;
    if (!work_weighted_cuts(cut, c)) {
        p.why = "no work weighted cut";
        return p;
    }
    p.taken   = true;
    p.chunk_b = c.cuts[in.rank];
    p.chunk_e = c.cuts[in.rank + 1u];
    p.rows    = shard_rows(c, in.rank, p.bq, in.take.eff_rows);
    return p;
}

}  // namespace banz::core::key_search
