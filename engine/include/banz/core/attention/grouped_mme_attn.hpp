// SPDX-License-Identifier: Apache-2.0
#pragma once
// Decode attention on the matrix engine for grouped heads of 128 with separate K and V in FP8 or in 4 bit pages
// (GroupedMmeBuffers::pages; either is widened to BF16 tiles in SRAM, never in card memory), any model, and the
// choice between it and the vector form (ring_attn_plan.hpp); both read the same memory and the same block table and
// row meta. Heads of 256 and 512 keep their own dispatch (mme_attn_dispatch.hpp, dd_mme_attn.hpp).
//
// A unit is one row's query heads on one key head, or those of `share` rows of one chat (a prompt piece: the rows read the
// same tiles, each through its own mask): one matrix pass serves them all. The keys of every unit are cut into
// tiles, and a wave holds kGroupedMmeItems tiles of any units, so chats of different lengths share a wave. Per wave:
//   gather keys   vector   K tile BF16, key mask, queries (kernels/src/banz_grouped_mme_tile_bf16.c)
//   QK            matrix   batch = items: queries x K tile to scores FP32
//   gather values vector   V tile BF16, under this wave's QK
//   softmax       vector   banz_mme_dsa_softmax_bf16: weights BF16 and {log2 maximum, sum} a query head
//   PV            matrix   batch = items: weights x V tile to values FP32
//   merge         vector   joins the items of a unit to its running sums, the last wave writes the result
// Two banks: QK of wave w and PV of wave w - 1 run while the vector engine gathers the keys of w + 1 and the values of w
// and merges w - 2. K and V widen to BF16 because the BF16 softmax is 2.7 times as fast on the card as the FP8 one.
//
// The item and unit rows are the host's; they stay right until a row outgrows its tiles. The merge
// checks them against the row meta on the card and gives NaN when keys are missing. No switch here: the caller's.

#include "banz/core/attention/kv_page_fp4.hpp"
#include "banz/core/attention/mme_attn_dispatch.hpp"
#include "banz/core/attention/ring_attn_plan.hpp"
#include "banz/core/chain/mme_footprint.hpp"
#include "banz/native_mme_desc.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <string>
#include <vector>

namespace banz::core::attention {

// 12 items: the softmax rows, the gather blocks and the merge fill 24 cores, and PV (128 columns) fills the 4 matrix
// cores, which take one batch item each.
inline constexpr uint32_t                kGroupedMmeItems = 12u;
inline constexpr std::array<uint32_t, 4> kGroupedMmeTiles = {512u, 1024u, 2048u, 4096u};
inline constexpr int32_t                 kGroupedMmeFirst = 1;
inline constexpr int32_t                 kGroupedMmeLast  = 2;
inline constexpr uint32_t                kGroupedMmeLine  = 16u;  // heads of one vector of the merge by lines

// Costs in ns. vector_ns_key: one key and 4 query heads on one core, 33.9 cycles (simulator) x 1.2 at 1.8 GHz. The matrix
// form's are estimates at their dear end until a card run gives them.
struct GroupedAttnRates {
    double vector_ns_key   = 22.6;
    double matrix_ns_key   = 0.5;    // gather of one key's K and V, all cores
    double matrix_ns_score = 0.030;  // softmax of one score, all cores
    double wave_ns         = 6000.0;
    double launch_ns       = 4000.0;
    double vector_ns_box   = 0.0;    // start of one box of the vector form on its core
    double matrix_ns_start = 0.0;    // the first gather and the last merge, beside the waves
    double matrix_ns_head  = 0.0;    // one unit's query head in the merge of one wave
    double matrix_ns_slot  = 0.0;    // the gather of one key slot of a wave, full or empty: its blocks are dealt to the cores in order
};

// Rows in FP8, measured: least squares over the 44 whole cells of card bench gm1 (8 and 32 query heads, 1 to 16 rows, 2,048
// to 131,072 keys, 12-25), every price within 15.5 percent.
inline constexpr GroupedAttnRates kGroupedRatesRows{.vector_ns_key   = 18.1,
                                                    .matrix_ns_key   = 0.0,
                                                    .matrix_ns_score = 0.0350,
                                                    .wave_ns         = 22714.0,
                                                    .launch_ns       = 144.0,
                                                    .vector_ns_box   = 3306.0,
                                                    .matrix_ns_start = 8313.0,
                                                    .matrix_ns_head  = 32.4,
                                                    .matrix_ns_slot  = 0.409};
// 4 bit pages, derived, no bench of their own: the vector form from its launches alone at 1 to 16 rows and the growth of a
// one row step (ms1c), the matrix form 1.25 times the rows' rates, as the steps of 1 to 16 rows grow (mf1).
inline constexpr GroupedAttnRates kGroupedRatesPages{.vector_ns_key   = 35.0,
                                                     .matrix_ns_key   = 0.0,
                                                     .matrix_ns_score = 0.0438,
                                                     .wave_ns         = 28393.0,
                                                     .launch_ns       = 144.0,
                                                     .vector_ns_box   = 40000.0,
                                                     .matrix_ns_start = 10391.0,
                                                     .matrix_ns_head  = 40.5,
                                                     .matrix_ns_slot  = 0.511};

struct GroupedMmeStep {
    uint32_t              heads    = 0u;  // query heads on this card
    uint32_t              kv_heads = 0u;  // key heads on this card
    uint32_t              head_dim = 0u;
    std::vector<uint32_t> row_keys;       // keys each query row reads, 0: a free row
    WindowRing            ring{};         // empty on a full layer
    float                 scale           = 0.0f;
    uint64_t              sram_bytes      = 0u;
    uint32_t              max_waves_chain = 32u;
    uint32_t              share           = 1u;  // rows a unit holds: rows g x share on are one chat's, positions rising
    uint32_t              splits          = 0u;  // the vector form's, 0: its plan picks
    bool                  window_tile     = false;  // a tile may hold a whole window, which is one block more than its keys
    bool                  merge_spread = false;  // boxes of a merge by the units its wave holds: their heads fill all cores
    bool                  merge_lines = false;  // the merge of banz_grouped_merge_lines.h where it covers: 16 heads at a time,
                                                // only the units with items in the wave. The code is then the kernel's GM_LINES build
};

struct GroupedMmePlan {
    uint32_t units = 0u, heads_item = 0u, kv_heads = 0u, tile_keys = 0u, waves = 0u;  // heads_item: of all its rows
    uint32_t share = 1u;
    bool     lines = false;           // merges by lines
    std::vector<uint32_t> covered;    // blocks a unit's tiles hold
    std::vector<int32_t>  item_rows;  // [2, items, waves]: unit (below 0: empty), first block
    std::vector<int32_t>  unit_rows;  // [4, units, waves]: first item, items, blocks covered, with `lines` 1 in its first wave + 2 in its last
    // Scratch offsets, two banks each.
    std::array<uint64_t, 2> k{}, v{}, mask{}, queries{}, scores{}, weights{}, values{}, stats{};
    uint64_t sums = 0u, run = 0u, sram_bytes = 0u;

    bool valid() const noexcept { return waves > 0u; }
};

struct GroupedMmeBuffers {
    uint64_t q = 0u, k = 0u, k_scales = 0u, v = 0u, v_scales = 0u;  // as banz_ring_attn_f8_bf16.c binds them
    uint64_t table = 0u, meta = 0u, out = 0u;
    uint64_t items = 0u, units = 0u;  // the plan's item_rows and unit_rows
    uint32_t blocks = 0u, cols = 0u;  // blocks of the pool, columns of the block table
    bool     pages  = false;          // k and v are 4 bit pages, one a block and key head; code: the kernel's FP4 build
    uint64_t sram = 0u, code = 0u, softmax_code = 0u;
};

struct GroupedMmeTemplates {
    ge::MmeDescriptorTemplate qk{}, pv{};
};

enum class GroupedForm : uint8_t { kNone, kVector, kMatrix };

struct GroupedAttnChoice {
    GroupedForm form      = GroupedForm::kNone;
    double      vector_ns = 0.0, matrix_ns = 0.0;
    GroupedMmePlan plan{};  // the matrix form's, invalid when it does not cover the step
};

namespace grouped_detail {

constexpr uint32_t up(uint32_t a, uint32_t b) noexcept { return a / b + (a % b != 0u ? 1u : 0u); }

inline uint32_t blocks_of(const GroupedMmeStep& s, uint32_t keys) noexcept {
    if (keys == 0u) return 0u;
    // A full window that does not start on a block's edge touches one block more.
    const uint32_t window = s.ring.window;
    return window > 0u && keys >= window ? up(window + s.share - 1u, kRingAttnBlock) + 1u : up(keys, kRingAttnBlock);
}

// The most keys a row of group `g` reads.
inline uint32_t group_keys(const GroupedMmeStep& s, size_t g) noexcept {
    const auto from = s.row_keys.begin() + static_cast<std::ptrdiff_t>(g * s.share);
    return *std::max_element(from, from + s.share);
}

inline RingAttnStep vector_step(const GroupedMmeStep& s) noexcept {
    RingAttnStep r{};
    r.heads    = s.heads;
    r.kv_heads = s.kv_heads;
    r.head_dim = s.head_dim;
    r.rows     = static_cast<uint32_t>(s.row_keys.size());
    for (const uint32_t k : s.row_keys) r.longest = std::max(r.longest, k);
    r.ring  = s.ring;
    r.scale = s.scale;
    r.splits = s.splits;
    return r;
}

inline void lay_out(GroupedMmePlan& p) noexcept {
    uint64_t   at   = 0u;
    const auto take = [&](uint64_t bytes) {
        const uint64_t here = at;
        at += (bytes + 255u) / 256u * 256u;
        return here;
    };
    const uint64_t keys = uint64_t(p.tile_keys) * kGroupedMmeItems, rows = uint64_t(p.heads_item) * kGroupedMmeItems;
    const uint64_t cells = rows * p.tile_keys, unit_heads = uint64_t(p.heads_item) * p.units;
    for (size_t b = 0u; b < 2u; ++b) {
        p.k[b]       = take(keys * kRingAttnHead * 2u);
        p.v[b]       = take(keys * kRingAttnHead * 2u);
        p.mask[b]    = take(keys / 8u * p.share);
        p.queries[b] = take(rows * kRingAttnHead * 2u);
        p.scores[b]  = take(cells * 4u);
        p.weights[b] = take(cells * 2u);
        p.values[b]  = take(rows * kRingAttnHead * 4u);
        p.stats[b]   = take(rows * 16u);
    }
    p.sums       = take(unit_heads * kRingAttnHead * 4u);
    p.run        = take(unit_heads * (p.lines ? 16u : 8u));
    p.sram_bytes = at;
}

// The tiles of every unit in order, kGroupedMmeItems a wave; a unit's items of one wave lie side by side.
inline void deal_items(GroupedMmePlan& p) {
    const uint32_t tile = p.tile_keys / kRingAttnBlock;
    p.item_rows.assign(size_t(2u) * kGroupedMmeItems * p.waves, -1);
    p.unit_rows.assign(size_t(4u) * p.units * p.waves, 0);
    uint32_t item = 0u;
    for (uint32_t u = 0u; u < p.units; ++u) {
        for (uint32_t w = 0u; w < p.waves; ++w) p.unit_rows[4u * (size_t(w) * p.units + u) + 2u] = int32_t(p.covered[u]);
        for (uint32_t first = 0u; first < p.covered[u]; first += tile, ++item) {
            int32_t* row = &p.unit_rows[4u * (size_t(item / kGroupedMmeItems) * p.units + u)];
            if (row[1]++ == 0) row[0] = int32_t(item % kGroupedMmeItems);
            if (p.lines) row[3] |= (first == 0u ? kGroupedMmeFirst : 0) | (first + tile >= p.covered[u] ? kGroupedMmeLast : 0);
            p.item_rows[2u * size_t(item)]      = int32_t(u);
            p.item_rows[2u * size_t(item) + 1u] = int32_t(first);
        }
    }
}

inline GroupedMmePlan plan_with(const GroupedMmeStep& s, uint32_t tile_keys) {
    GroupedMmePlan p{};
    const uint32_t tile = tile_keys / kRingAttnBlock;
    const size_t groups = s.row_keys.size() / s.share;
    p.share             = s.share;
    p.units             = static_cast<uint32_t>(groups) * s.kv_heads;
    p.kv_heads          = s.kv_heads;
    p.heads_item        = s.heads / s.kv_heads * s.share;
    p.tile_keys         = tile_keys;
    uint32_t tiles      = 0u;
    for (size_t g = 0u; g < groups; ++g) {
        const uint32_t n = up(blocks_of(s, group_keys(s, g)), tile);
        tiles += n * s.kv_heads;
        p.covered.insert(p.covered.end(), s.kv_heads, n * tile);
    }
    p.waves = up(tiles, kGroupedMmeItems);
    // A unit without keys has no wave of its own that would write its zero rows.
    p.lines = s.merge_lines && s.heads / s.kv_heads % kGroupedMmeLine == 0u && std::count(p.covered.begin(), p.covered.end(), 0u) == 0;
    lay_out(p);
    if (p.sram_bytes > s.sram_bytes) p.waves = 0u;
    return p;
}

inline double matrix_ns(const GroupedMmePlan& p, const GroupedAttnRates& r) noexcept {
    uint64_t keys = 0u;
    for (const uint32_t c : p.covered) keys += uint64_t(c) * kRingAttnBlock;
    const double wave = r.wave_ns + double(p.units) * p.heads_item * r.matrix_ns_head +
                        double(kGroupedMmeItems) * p.tile_keys * r.matrix_ns_slot;
    return r.launch_ns + r.matrix_ns_start + p.waves * wave + double(keys) * (r.matrix_ns_key + p.heads_item * r.matrix_ns_score);
}

inline double vector_ns(const GroupedMmeStep& s, const GroupedAttnRates& r) noexcept {
    const RingAttnPlan p     = ring_attn_plan(vector_step(s));
    uint64_t           total = 0u;
    uint32_t           most  = 0u;
    for (const uint32_t keys : s.row_keys) {
        const uint32_t b = blocks_of(s, keys);
        total += uint64_t(b) * (s.heads / kRingAttnBoxHeads);
        most = std::max(most, b);
    }
    const double blocks = std::max(double(total) / kRingAttnCores, double(up(most, p.splits)));
    const uint32_t boxes = s.heads / kRingAttnBoxHeads * static_cast<uint32_t>(s.row_keys.size()) * p.splits;
    return r.launch_ns + up(boxes, kRingAttnCores) * r.vector_ns_box +
           (blocks + (p.splits > 1u ? 1.0 : 0.0)) * kRingAttnBlock * r.vector_ns_key;
}

inline std::vector<uint32_t> tile_sizes(const GroupedMmeStep& s) {
    std::vector<uint32_t> tiles(kGroupedMmeTiles.begin(), kGroupedMmeTiles.end());
    if (s.window_tile && s.ring.window > 0u) tiles.push_back(blocks_of(s, s.ring.window) * kRingAttnBlock);
    return tiles;
}

}  // namespace grouped_detail

inline bool grouped_mme_covers(const GroupedMmeStep& s) noexcept {
    const uint64_t units = uint64_t(s.row_keys.size()) * s.kv_heads;
    return s.share > 0u && s.row_keys.size() % s.share == 0u && ring_attn_covers(grouped_detail::vector_step(s)) &&
           s.max_waves_chain > 0u && units <= 1024u * uint64_t(s.share) &&
           std::any_of(s.row_keys.begin(), s.row_keys.end(), [](uint32_t k) { return k > 0u; });
}

// The cheapest tile size that fits the scratch. Invalid (0 waves) when the form does not cover the step.
inline GroupedMmePlan grouped_mme_plan(const GroupedMmeStep& s, const GroupedAttnRates& r = {}) {
    GroupedMmePlan best{};
    if (!grouped_mme_covers(s)) return best;
    for (const uint32_t tile : grouped_detail::tile_sizes(s)) {
        GroupedMmePlan p = grouped_detail::plan_with(s, tile);
        if (!p.valid()) continue;
        if (!best.valid() || grouped_detail::matrix_ns(p, r) < grouped_detail::matrix_ns(best, r)) best = std::move(p);
    }
    if (best.valid()) grouped_detail::deal_items(best);
    return best;
}

// The form with the lower price. kNone: neither covers the step (another head size).
inline GroupedAttnChoice grouped_attn_choice(const GroupedMmeStep& s, const GroupedAttnRates& r = {}) {
    GroupedAttnChoice c{};
    if (!ring_attn_covers(grouped_detail::vector_step(s))) return c;
    c.form      = GroupedForm::kVector;
    c.vector_ns = grouped_detail::vector_ns(s, r);
    c.plan      = grouped_mme_plan(s, r);
    if (!c.plan.valid()) return c;
    c.matrix_ns = grouped_detail::matrix_ns(c.plan, r);
    if (c.matrix_ns < c.vector_ns) c.form = GroupedForm::kMatrix;
    return c;
}

// The rows whose windows fill whole waves (window_tile: one item a key head): the smallest such count from `rows` on. A
// step padded to it runs no more waves than its own rows need.
constexpr uint32_t grouped_wave_rows(uint32_t rows, uint32_t kv_heads) noexcept {
    const uint32_t wave = kv_heads > 0u && kGroupedMmeItems % kv_heads == 0u ? kGroupedMmeItems / kv_heads : 1u;
    return grouped_detail::up(rows, wave) * wave;
}

inline ge::MmeShapeKey grouped_qk_key(const GroupedMmePlan& p) noexcept {
    return {p.heads_item, kRingAttnHead, p.tile_keys, ge::MmeDType::BF16, 0u, 1u, ge::MmeDType::FP32, kGroupedMmeItems};
}

inline ge::MmeShapeKey grouped_pv_key(const GroupedMmePlan& p) noexcept {
    return {p.heads_item, p.tile_keys, kRingAttnHead, ge::MmeDType::BF16, 0u, 0u, ge::MmeDType::FP32, kGroupedMmeItems};
}

// One matrix job's descriptor; refused when it could touch more than its tensors hold.
inline bool exact_mme_template(const ge::MmeShapeKey& key, ge::MmeDescriptorTemplate& out, std::string& err) {
    ge::NativeMmeCompileResult r = ge::compile_gaudi2_mme_descriptor(key);
    if (!r.ok || !ge::validate_gaudi2_mme_desc(r.tmpl, &err)) {
        if (err.empty()) err = r.error;
        return false;
    }
    constexpr uint64_t kAt = 1ull << 40u;
    const auto         f   = ge::mme_footprint::footprint(r.tmpl, kAt, 2u * kAt, 3u * kAt);
    const bool exact = f.unknown.empty() && f.reads.size() == 2u && f.writes.size() == 1u && f.reads[0].exact &&
                       f.reads[1].exact && f.writes[0].exact && f.reads[0].lo == kAt && f.reads[1].lo == 2u * kAt &&
                       f.writes[0].lo == 3u * kAt;
    if (!exact) err = "a matrix job's range is not its tensors'";
    out = std::move(r.tmpl);
    return exact;
}

inline bool grouped_mme_templates(const GroupedMmePlan& p, GroupedMmeTemplates& t, std::string& err) {
    return p.valid() && exact_mme_template(grouped_qk_key(p), t.qk, err) && exact_mme_template(grouped_pv_key(p), t.pv, err);
}

// Which tensors of one of this form's vector launches are written.
inline std::vector<bool> grouped_mme_writes(const ge::TpcLaunchParams& l, const GroupedMmeBuffers& b) {
    if (l.kernel_text_hbm_va == b.softmax_code) return {false, false, true, true};
    if (l.srfs[0] != 0u) return {false, false, false, false, false, true, true, false, true};
    const bool keys = l.srfs[1] == 0u;
    return {false, false, false, false, false, true, keys, false, keys};
}

namespace grouped_detail {

using Wait = ge::ChainBarrierMode;

struct OpMaker {
    const GroupedMmePlan&      p;
    const GroupedMmeStep&      s;
    const GroupedMmeBuffers&   b;
    const GroupedMmeTemplates& t;

    ge::BlockTpcTensor tensor(uint64_t va, ge::TpcTensorDataType dt, uint32_t d0, uint32_t d1, uint32_t d2 = 1u,
                              uint32_t d3 = 1u) const noexcept {
        return banz_mme_attn::make_tpc_4d(va, dt, d0, d1, d2, d3);
    }
    uint64_t at(const std::array<uint64_t, 2>& bank, uint32_t wave) const noexcept { return b.sram + bank[wave & 1u]; }
    uint64_t items(uint32_t wave) const noexcept { return b.items + uint64_t(wave) * 2u * kGroupedMmeItems * 4u; }
    uint64_t units(uint32_t wave) const noexcept { return b.units + uint64_t(wave) * 4u * p.units * 4u; }

    static ge::ChainOpSpec vector_op(ge::TpcLaunchParams launch, Wait wait) {
        ge::ChainOpSpec op{};
        op.engine_group = ge::kScalGroupTpc;
        op.wait_before  = wait;
        op.tpc          = std::move(launch);
        return op;
    }
    static ge::ChainOpSpec matrix_op(const ge::MmeDescriptorTemplate& t, uint64_t a, uint64_t b, uint64_t c, Wait wait) {
        ge::ChainOpSpec op{};
        op.engine_group = ge::kScalGroupMme;
        op.wait_before  = wait;
        op.mme_tmpl     = &t;
        op.mme_addr_a   = a;
        op.mme_addr_b   = b;
        op.mme_addr_c   = c;
        return op;
    }
    ge::TpcLaunchParams launch(uint64_t code, uint32_t grid0, uint32_t grid1) const {
        ge::TpcLaunchParams l{};
        l.kernel_text_hbm_va = code;
        l.grid_size[0]       = grid0;
        l.grid_size[1]       = grid1;
        l.box_size[0]        = std::min(grid0, up(grid0 * grid1, kRingAttnCores));
        l.box_size[1]        = 1u;
        return l;
    }
    std::vector<uint32_t> scalars(uint32_t mode, uint32_t side) const {
        return {mode, side, p.tile_keys / kRingAttnBlock, s.ring.window, s.ring.ring_rows / kRingAttnBlock, s.kv_heads,
                s.share};
    }

    ge::ChainOpSpec gather(uint32_t w, bool values, Wait wait) const {
        const uint32_t rows = static_cast<uint32_t>(s.row_keys.size()), n = kGroupedMmeItems;
        const auto     none = tensor(items(w), ge::kTpcDtInt32, 2u, n);
        auto           l    = launch(b.code, p.tile_keys / kRingAttnBlock * n, 1u);
        l.srfs              = scalars(0u, values ? 1u : 0u);
        const uint64_t rows_va = values ? b.v : b.k;
        const auto     kept    = b.pages ? tensor(rows_va, ge::kTpcDtUint8, kKvqLine, kvq_key_lines(kRingAttnBlock),
                                                  1u, s.kv_heads * b.blocks)
                                         : tensor(rows_va, ge::kTpcDtFp8_143, 128u, 128u, s.kv_heads, b.blocks);
        l.tensors = {kept,
                     b.pages ? kept : tensor(values ? b.v_scales : b.k_scales, ge::kTpcDtFp32, 128u, s.kv_heads, b.blocks),
                     none,
                     tensor(b.table, ge::kTpcDtInt32, b.cols, rows),
                     tensor(b.meta, ge::kTpcDtInt32, 4u, rows),
                     tensor(at(values ? p.v : p.k, w), ge::kTpcDtBf16, 128u, p.tile_keys * n),
                     values ? none : tensor(at(p.mask, w), ge::kTpcDtInt32, p.tile_keys / 32u, n * p.share),
                     values ? none : tensor(b.q, ge::kTpcDtBf16, 128u, s.heads, rows),
                     values ? none : tensor(at(p.queries, w), ge::kTpcDtBf16, 128u, p.heads_item, n)};
        return vector_op(std::move(l), wait);
    }

    ge::ChainOpSpec softmax(uint32_t w) const {
        const uint32_t rows = p.heads_item * kGroupedMmeItems, keys = p.tile_keys;
        auto           l    = launch(b.softmax_code, rows, 1u);
        l.srfs    = {keys, 0u, 0u, kGroupedMmeItems * p.share, keys, 0u, p.heads_item / p.share, 0u, std::bit_cast<uint32_t>(s.scale * 1.4426950408889634f)};
        l.tensors = {tensor(at(p.scores, w), ge::kTpcDtFp32, keys, rows),
                     tensor(at(p.mask, w), ge::kTpcDtInt32, keys / 32u, kGroupedMmeItems * p.share),
                     tensor(at(p.weights, w), ge::kTpcDtBf16, keys, rows),
                     tensor(at(p.stats, w), ge::kTpcDtFp32, 4u, rows)};
        return vector_op(std::move(l), Wait::kWaitAll);
    }

    // The heads a box of wave w's merge joins so that those of the units with items in it fill all cores; a unit
    // without items costs next to nothing, yet boxes of whole units put each unit with items on one core.
    uint32_t merge_box(uint32_t w, uint32_t most) const noexcept {
        const int32_t* row  = &p.unit_rows[size_t(4u) * w * p.units];
        uint32_t       busy = 0u;
        for (uint32_t u = 0u; u < p.units; ++u) busy += row[4u * u + 1u] > 0 ? 1u : 0u;
        return std::min(most, std::bit_floor(std::max(1u, up(p.heads_item * busy, kRingAttnCores))));
    }

    // The merge by lines: {lines of 16 heads, units with items in wave w}. Those lie side by side: tiles are dealt unit by unit.
    void take_lines(uint32_t w, ge::TpcLaunchParams& l) const {
        const int32_t* row  = &p.unit_rows[size_t(4u) * w * p.units];
        uint32_t       from = 0u, end = p.units;
        while (from + 1u < end && row[4u * from + 1u] == 0) ++from;
        while (end > from + 1u && row[4u * (end - 1u) + 1u] == 0) --end;
        l.grid_size[0] = p.heads_item / kGroupedMmeLine;
        l.grid_size[1] = end - from;
        l.box_size[0]  = std::min(l.grid_size[0], up(l.grid_size[0] * l.grid_size[1], kRingAttnCores));
        l.srfs[0]      = 2u;
        l.srfs[1]      = 0u;
        l.srfs[2]      = from;
        l.tensors[1]   = tensor(at(p.stats, w), ge::kTpcDtFp32, 4u * p.heads_item, kGroupedMmeItems);
        l.tensors[6]   = tensor(b.sram + p.run, ge::kTpcDtFp32, 4u * p.heads_item, p.units);
    }

    ge::ChainOpSpec merge(uint32_t w, Wait wait) const {
        const uint32_t rows = static_cast<uint32_t>(s.row_keys.size()), n = kGroupedMmeItems, h = p.heads_item;
        const auto     unit_rows = tensor(units(w), ge::kTpcDtInt32, 4u, p.units);
        const int32_t  flags     = (w == 0u ? kGroupedMmeFirst : 0) | (w + 1u == p.waves ? kGroupedMmeLast : 0);
        auto           l         = launch(b.code, h, p.units);
        if (s.merge_spread) l.box_size[0] = merge_box(w, l.box_size[0]);
        l.srfs                   = scalars(1u, static_cast<uint32_t>(flags));
        l.tensors = {tensor(at(p.values, w), ge::kTpcDtFp32, 128u, h, n),
                     tensor(at(p.stats, w), ge::kTpcDtFp32, 4u, h, n),
                     unit_rows,
                     unit_rows,
                     tensor(b.meta, ge::kTpcDtInt32, 4u, rows),
                     tensor(b.sram + p.sums, ge::kTpcDtFp32, 128u, h, p.units),
                     tensor(b.sram + p.run, ge::kTpcDtFp32, 2u, h, p.units),
                     unit_rows,
                     tensor(b.out, ge::kTpcDtBf16, 128u, s.heads, rows)};
        if (p.lines) take_lines(w, l);
        return vector_op(std::move(l), wait);
    }

    ge::ChainOpSpec qk(uint32_t w) const {
        return matrix_op(t.qk, at(p.queries, w), at(p.k, w), at(p.scores, w), Wait::kWaitTpc);
    }
    ge::ChainOpSpec pv(uint32_t w, Wait wait) const {
        return matrix_op(t.pv, at(p.weights, w), at(p.v, w), at(p.values, w), wait);
    }

    // Waves first to end - 1 as one chain; it leaves nothing in flight.
    std::vector<ge::ChainOpSpec> chain(uint32_t first, uint32_t end) const {
        std::vector<ge::ChainOpSpec> ops{gather(first, false, Wait::kNone)};
        for (uint32_t w = first; w < end; ++w) {
            ops.push_back(qk(w));
            if (w > first) ops.push_back(pv(w - 1u, Wait::kNone));
            ops.push_back(gather(w, true, Wait::kWaitTpc));
            if (w + 1u < end) ops.push_back(gather(w + 1u, false, Wait::kNone));
            if (w > first + 1u) ops.push_back(merge(w - 2u, Wait::kNone));
            ops.push_back(softmax(w));
        }
        ops.push_back(pv(end - 1u, Wait::kWaitTpc));
        if (end - first > 1u) ops.push_back(merge(end - 2u, Wait::kWaitTpc));
        ops.push_back(merge(end - 1u, Wait::kWaitAll));
        return ops;
    }
};

}  // namespace grouped_detail

// The step's launches, one list a chain, to run one after the other. `t` must outlive them.
inline std::vector<std::vector<ge::ChainOpSpec>> grouped_mme_ops(const GroupedMmePlan& p, const GroupedMmeStep& s,
                                                                 const GroupedMmeBuffers& b, const GroupedMmeTemplates& t) {
    std::vector<std::vector<ge::ChainOpSpec>> chains;
    const grouped_detail::OpMaker             make{p, s, b, t};
    for (uint32_t w = 0u; w < p.waves; w += s.max_waves_chain) {
        chains.push_back(make.chain(w, std::min(p.waves, w + s.max_waves_chain)));
    }
    return chains;
}

}  // namespace banz::core::attention
