// SPDX-License-Identifier: Apache-2.0
// Decode scoring of a sparse indexer on the matrix engine. BANZ_DECODE_IDX_MME set to exactly "1" picks it; unset or
// any other value keeps the TPC dot kernel (default). This header holds the switch, the plan of one decode launch's
// scoring and the rule the swap rests on:
//   - Plan: the scored rows of a launch in groups that read the same keys for every slot below their reach, so one
//     key gather and one matrix job per key tile serve the group (M = rows x heads of one card); key tiles past every
//     row's reach of a group are skipped. The scores keep the TPC kernel's layout, so the cross card sum, the select
//     and the emit stay as they are.
//   - Exactness: a dot whose 128 products are all multiples of one power of two 2^g with magnitudes summing below
//     2^(g + 24) has every partial sum exact in FP32, in any order (idx_dot_order_free). The TPC lane tree and the
//     matrix engine then give the same FP32 dot, hence the same BF16 dot and score. What stays for the card: the
//     matrix engine forms exact BF16 products and keeps 24 bits below its largest term while it adds them.
// The TPC kernel's contract (row reach, valid slots, the rows it skips) is restated here as functions so the plan and
// its tests share one statement of it. What a launch needs comes from the spec and the step: index heads and the cards
// they are split over, compress ratio, pool block rows, candidate blocks a row, the scores' slots, and each row's
// position, block table and candidate list. No layout is written out.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace banz {

inline constexpr const char* kIdxScoreMmeEnv         = "BANZ_DECODE_IDX_MME";
inline constexpr const char* kIdxScoreMmeMinSlotsEnv = "BANZ_DECODE_IDX_MME_MIN_SLOTS";
inline constexpr uint32_t    kIdxMmeDim              = 128u;   // indexer head dim the kernels take
inline constexpr uint32_t    kIdxMmeSlotTile         = 128u;   // TPC score tile: the scores' slot granule
inline constexpr uint32_t    kIdxMmeKeyTile          = 1024u;  // keys a matrix job (N)
inline constexpr uint32_t    kIdxMmeMaxM             = 256u;   // rows x heads a matrix job (M)
inline constexpr uint32_t    kIdxMmeCandBlock        = 8u;     // slots a candidate block
inline constexpr uint32_t    kIdxMmeDefaultMinSlots  = 4096u;

// True only for the switch value "1".
inline bool idx_score_mme_on(const char* v) noexcept { return v != nullptr && std::strcmp(v, "1") == 0; }

inline bool idx_score_mme_on() noexcept {
    static const bool on = idx_score_mme_on(std::getenv(kIdxScoreMmeEnv));
    return on;
}

// Slots below which the TPC kernel stays: a multiple of 128 from 128 to 1,048,576, else the default 4096.
inline uint32_t idx_score_mme_min_slots(const char* v) noexcept {
    if (v == nullptr || v[0] == '\0') return kIdxMmeDefaultMinSlots;
    char*               end = nullptr;
    const unsigned long n   = std::strtoul(v, &end, 10);
    const bool          ok  = end != nullptr && *end == '\0' && n >= kIdxMmeSlotTile && n <= (1ul << 20u) &&
                    n % kIdxMmeSlotTile == 0u;
    return ok ? static_cast<uint32_t>(n) : kIdxMmeDefaultMinSlots;
}
// Launch rows above which a decode step keeps the TPC score (BANZ_DECODE_IDX_MME_MAX_ROWS): 1 to 4096, anything
// else (unset, 0, not a whole number) is 0, no limit, today's behaviour.
inline constexpr const char* kIdxScoreMmeMaxRowsEnv = "BANZ_DECODE_IDX_MME_MAX_ROWS";
inline constexpr uint32_t    kIdxMmeMaxRowsCap      = 4096u;
inline uint32_t idx_score_mme_max_rows(const char* v) noexcept {
    if (v == nullptr || v[0] < '0' || v[0] > '9') return 0u;
    char*               end = nullptr;
    const unsigned long n   = std::strtoul(v, &end, 10);
    return (end != nullptr && *end == '\0' && n <= kIdxMmeMaxRowsCap) ? static_cast<uint32_t>(n) : 0u;
}
// True when a step of `rows` launch rows may take the matrix score under `max_rows` (0: no limit).
inline bool idx_score_mme_rows_allowed(uint32_t rows, uint32_t max_rows) noexcept {
    return max_rows == 0u || rows <= max_rows;
}

// One decode launch of an indexer layer as the step knows it. Tables are row major: block_tables [rows, table_width],
// cand [rows, cand_blocks].
struct IdxMmeLaunch {
    uint32_t             world       = 1u;  // cards the index heads are split over
    uint32_t             index_heads = 0u;
    uint32_t             ratio       = 1u;  // compress ratio of the layer's keys
    uint32_t             block_rows  = 0u;  // compressed rows a pool block
    uint32_t             slots       = 0u;  // slots of the launch's scores (a multiple of 128)
    bool                 use_cand    = false;
    uint32_t             cand_blocks = 0u;  // MC
    uint32_t             table_width = 0u;  // MB
    std::vector<int32_t> positions;         // -1: padding row
    std::vector<int32_t> block_tables;
    std::vector<int32_t> cand;
};

inline uint32_t idx_rows(const IdxMmeLaunch& l) noexcept { return static_cast<uint32_t>(l.positions.size()); }

// Compressed rows of a row: (pos + 1) / ratio, 0 for padding.
inline uint32_t idx_row_compressed(const IdxMmeLaunch& l, uint32_t r) noexcept {
    const int32_t pos = l.positions[r];
    return pos < 0 || l.ratio == 0u ? 0u : static_cast<uint32_t>(pos + 1) / l.ratio;
}

// Reach n of a row (the select reads slots below it): C, or 8 * min(ceil(C / 8), MC) with candidates.
inline uint32_t idx_row_reach(const IdxMmeLaunch& l, uint32_t r) noexcept {
    const uint32_t c = idx_row_compressed(l, r);
    if (!l.use_cand) return c;
    const uint32_t nb = (c + kIdxMmeCandBlock - 1u) / kIdxMmeCandBlock;
    return kIdxMmeCandBlock * std::min(nb, l.cand_blocks);
}

// The TPC kernel scores a row only when it is not padding and its tiles fit the scores.
inline bool idx_row_scored(const IdxMmeLaunch& l, uint32_t r) noexcept {
    const uint32_t tiles = (idx_row_reach(l, r) + kIdxMmeSlotTile - 1u) / kIdxMmeSlotTile;
    return l.positions[r] >= 0 && tiles > 0u && tiles * kIdxMmeSlotTile <= l.slots;
}

// Compressed row behind slot s of row r, -1 when none: no candidate block (or -1), at or past C, or past the table.
inline int64_t idx_slot_row(const IdxMmeLaunch& l, uint32_t r, uint32_t s) noexcept {
    int64_t ci = s;
    if (l.use_cand) {
        const uint32_t g  = s / kIdxMmeCandBlock;
        const int32_t  cb = g < l.cand_blocks ? l.cand[size_t(r) * l.cand_blocks + g] : -1;
        ci                = cb < 0 ? -1 : int64_t(cb) * kIdxMmeCandBlock + s % kIdxMmeCandBlock;
    }
    const bool ok = ci >= 0 && ci < int64_t(idx_row_compressed(l, r)) && l.block_rows > 0u &&
                    ci / l.block_rows < int64_t(l.table_width);
    return ok ? ci : -1;
}

// Valid slots of a row: the slots below its reach that hold a key, a prefix (the TPC kernel's per tile counts).
// Slots from here to the reach get -inf.
inline uint32_t idx_row_valid(const IdxMmeLaunch& l, uint32_t r) noexcept {
    const uint32_t c = idx_row_compressed(l, r);
    if (!l.use_cand) return std::min(c, l.table_width * l.block_rows);
    const uint32_t n     = idx_row_reach(l, r);
    uint32_t       valid = 0u;
    for (uint32_t s = 0u; s < n; s += kIdxMmeCandBlock) {
        if (idx_slot_row(l, r, s) < 0) break;
        valid = s + std::min(kIdxMmeCandBlock, c - static_cast<uint32_t>(idx_slot_row(l, r, s)));
    }
    return valid;
}

// Pool row (physical block * block_rows + offset) behind slot s of row r, -1 when none.
inline int64_t idx_slot_pool_row(const IdxMmeLaunch& l, uint32_t r, uint32_t s) noexcept {
    const int64_t ci = idx_slot_row(l, r, s);
    if (ci < 0) return -1;
    const int32_t blk = l.block_tables[size_t(r) * l.table_width + size_t(ci / l.block_rows)];
    return blk < 0 ? -1 : int64_t(blk) * l.block_rows + ci % l.block_rows;
}

// True when row b reads the same pool rows as row a for every slot below b's valid count. Checked a candidate block
// or a pool block at a time, so it costs table entries, not slots.
inline bool idx_rows_share_keys(const IdxMmeLaunch& l, uint32_t a, uint32_t b) noexcept {
    const uint32_t valid = idx_row_valid(l, b);
    if (valid > idx_row_valid(l, a)) return false;
    const uint32_t step = l.use_cand ? kIdxMmeCandBlock : l.block_rows;
    for (uint32_t s = 0u; s < valid; s += step) {
        if (idx_slot_pool_row(l, a, s) != idx_slot_pool_row(l, b, s)) return false;
    }
    return true;
}

struct IdxMmeGroup {
    uint32_t              key_row = 0u;  // the row whose keys the group gathers (largest valid count)
    std::vector<uint32_t> rows;          // key_row first
    uint32_t              keys    = 0u;  // slots gathered: key_row's valid count
    uint32_t              jobs    = 0u;  // matrix jobs: key tiles up to keys
};

struct IdxMmePlan {
    bool                     ready = false;
    std::string              why;           // refusal reason when not ready (the TPC kernel stays)
    uint32_t                 heads = 0u;    // index heads of one card
    std::vector<IdxMmeGroup> groups;
    uint32_t                 jobs  = 0u;
};

// The launch's refusal reason, empty when the plan may go on.
inline std::string idx_mme_refusal(const IdxMmeLaunch& l, bool on, uint32_t min_slots) {
    const uint32_t rows = idx_rows(l);
    if (!on) return "switch off";
    if (l.world == 0u || l.index_heads == 0u || l.index_heads % l.world != 0u)
        return "index heads " + std::to_string(l.index_heads) + " do not split evenly over " +
               std::to_string(l.world) + " cards";
    if (l.index_heads / l.world > kIdxMmeMaxM) return "index heads of one card above the matrix job rows";
    if (l.slots % kIdxMmeSlotTile != 0u || l.slots < min_slots)
        return "slots " + std::to_string(l.slots) + " below " + std::to_string(min_slots) + " or not a multiple of 128";
    if (l.ratio == 0u || l.block_rows == 0u || l.block_rows % kIdxMmeCandBlock != 0u)
        return "compress ratio or pool block rows not usable";
    if (l.use_cand && (l.cand_blocks == 0u || l.cand_blocks % 16u != 0u || l.cand.size() != size_t(rows) * l.cand_blocks))
        return "candidate table not usable";
    if (rows == 0u || l.block_tables.size() != size_t(rows) * l.table_width) return "launch tables do not match rows";
    return {};
}

// Adds row r to the first group that shares its keys and has room, else opens a group with r as its key row.
inline void idx_mme_place(const IdxMmeLaunch& l, uint32_t r, uint32_t heads, std::vector<IdxMmeGroup>& groups) {
    for (IdxMmeGroup& g : groups) {
        if ((g.rows.size() + 1u) * heads <= kIdxMmeMaxM && idx_rows_share_keys(l, g.key_row, r)) {
            g.rows.push_back(r);
            return;
        }
    }
    IdxMmeGroup g;
    g.key_row = r;
    g.rows.push_back(r);
    g.keys = idx_row_valid(l, r);
    g.jobs = (g.keys + kIdxMmeKeyTile - 1u) / kIdxMmeKeyTile;
    groups.push_back(std::move(g));
}

// Plan of one decode launch; not ready (with the reason) when the TPC kernel must stay.
inline IdxMmePlan plan_idx_score_mme(const IdxMmeLaunch& l, bool on, uint32_t min_slots) {
    IdxMmePlan p;
    p.why = idx_mme_refusal(l, on, min_slots);
    if (!p.why.empty()) return p;
    p.heads = l.index_heads / l.world;
    std::vector<uint32_t> order;
    for (uint32_t r = 0u; r < idx_rows(l); ++r) {
        if (idx_row_scored(l, r)) order.push_back(r);
    }
    if (order.empty()) {
        p.why = "no row scored";
        return p;
    }
    // Largest valid count first, so a group's key row covers every row added to it.
    std::stable_sort(order.begin(), order.end(),
                     [&l](uint32_t a, uint32_t b) { return idx_row_valid(l, a) > idx_row_valid(l, b); });
    for (const uint32_t r : order) idx_mme_place(l, r, p.heads, p.groups);
    for (const IdxMmeGroup& g : p.groups) p.jobs += g.jobs;
    p.ready = true;
    return p;
}

// One BF16 value as sign, integer significand and exponent (value = (-1)^neg * m * 2^e); false for NaN, Inf and
// subnormals (an engine may flush a subnormal input to zero, so its product is not known exactly).
struct IdxBf16Parts {
    bool     neg = false;
    uint32_t m   = 0u;
    int32_t  e   = 0;
};

inline bool idx_bf16_parts(uint16_t b, IdxBf16Parts& out) noexcept {
    const uint32_t ex = (b >> 7u) & 0xFFu, fr = b & 0x7Fu;
    if (ex == 0xFFu || (ex == 0u && fr != 0u)) return false;
    out.neg = (b & 0x8000u) != 0u;
    out.m   = ex == 0u ? 0u : (fr | 0x80u);
    out.e   = int32_t(ex) - 127 - 7;
    return true;
}

// Grid of the order rule: every nonzero partial sum is a multiple of 2^g, so g >= -126 keeps it a normal FP32 number
// (no underflow, nothing for a flush to zero), and g <= 104 keeps the sum below 2^(g + 24) <= 2^128.
inline constexpr int32_t kIdxMmeMinGrid = -126;
inline constexpr int32_t kIdxMmeMaxGrid = 104;

// True when every partial sum of the products q[d] * k[d], d < n, in any order, is exact in FP32 (see the header).
inline bool idx_dot_order_free(const uint16_t* q, const uint16_t* k, uint32_t n = kIdxMmeDim) noexcept {
    uint32_t m[kIdxMmeDim];
    int32_t  e[kIdxMmeDim];
    int32_t  g = INT32_MAX;
    for (uint32_t d = 0u; d < n && d < kIdxMmeDim; ++d) {
        IdxBf16Parts a, b;
        if (!idx_bf16_parts(q[d], a) || !idx_bf16_parts(k[d], b)) return false;
        m[d] = a.m * b.m;
        e[d] = a.e + b.e;
        for (; m[d] != 0u && (m[d] & 1u) == 0u; m[d] >>= 1u) ++e[d];
        if (m[d] != 0u) g = std::min(g, e[d]);
    }
    if (g == INT32_MAX) return true;  // every product is zero
    if (g < kIdxMmeMinGrid || g > kIdxMmeMaxGrid) return false;
    uint64_t sum = 0u;
    for (uint32_t d = 0u; d < n && d < kIdxMmeDim; ++d) {
        if (m[d] == 0u) continue;
        if (e[d] - g > 24) return false;  // that one term alone is at least 2^24 units of 2^g
        sum += uint64_t(m[d]) << uint32_t(e[d] - g);
    }
    return sum < (1ull << 24u);
}

}  // namespace banz
