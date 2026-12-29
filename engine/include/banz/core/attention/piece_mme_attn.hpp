// SPDX-License-Identifier: Apache-2.0
#pragma once
// Attention of a piece of a prompt on the matrix engine for grouped heads of 128: many rows of one chat (positions
// rising), any model. Same memory and buffers as grouped_mme_attn.hpp; that form deals tiles to groups of a few rows, and
// each group widens the keys again. Here a tile of keys and values is widened once for the whole piece; the piece is cut
// into blocks of rows, and a block's heads on one key head are the rows of one matrix product. Per tile and block:
//   QK      matrix   batch = key heads: queries x keys to scores FP32
//   weigh   vector   kernels/src/banz_piece_attn_bf16.c: weights BF16 against the row's top so far (keys as pairs), their sum a row
//   PV      matrix   weights x values to values FP32
//   join    vector   adds them to the rows' sums, the last tile writes the results
// These four run one step apart, each step waits once for all before it:
//   step g: gather of a tile to come, QK of g - 1, weigh of g - 2, PV of g - 3, join of g - 4.
// No switch here: the caller's (banz/core/decoder/decoder_matrix_attn.hpp).

#include "banz/core/attention/grouped_mme_attn.hpp"

namespace banz::core::attention {

inline constexpr uint32_t                kPieceRows      = 256u;  // the most rows that share a tile: their sums stay on chip
inline constexpr uint32_t                kPieceQuad      = 4u;    // heads a vector launch takes at once
inline constexpr std::array<uint32_t, 5> kPieceBlockRows = {16u, 32u, 64u, 128u, 256u};
inline constexpr std::array<uint32_t, 7> kPieceTiles     = {512u, 768u, 1024u, 1280u, 1536u, 1792u, 2048u};

// ns, estimates until a card run gives them: the vector passes from the simulator at 1.65 GHz over 24 cores (weigh: 15 cycles
// a vector of 64 scores and 360 a quad, join 326 a quad), the matrix jobs from the scratch's 2.6 TB/s a direction, the wait
// from the row decoder's steps.
struct PieceAttnRates {
    double weigh_ns_score  = 0.0059;
    double weigh_ns_row    = 2.3;  // a row and head of one tile
    double join_ns_row     = 2.1;
    double matrix_ns_score = 0.0040;  // QK and PV
    double gather_ns_key   = 1.0;     // one key slot, K and V
    double wait_ns         = 4000.0;
};

struct PieceMmePlan {
    uint32_t rows = 0u, block_rows = 0u, blocks = 0u, kv_heads = 0u, heads_row = 0u;  // heads_row: of a row on one key head
    uint32_t tile_keys = 0u, tiles = 0u, covered = 0u;                                // covered: blocks of 128 keys the tiles hold
    std::vector<int32_t> item_rows;  // [2, key heads, tiles]: key head, first block; the gather's items
    // Scratch offsets. A bank of a tile or of a step; the sums, runs and queries of a block of rows lie side by side.
    std::array<uint64_t, 3> k{}, v{}, step{};
    std::array<uint64_t, 2> scores{}, weights{}, values{};
    uint64_t queries = 0u, sums = 0u, run = 0u, sram_bytes = 0u;
    double   ns = 0.0;
    bool     packed_pv = false;  // P and V together, including the matching join

    bool     valid() const noexcept { return tiles > 0u; }
    uint32_t heads_item() const noexcept { return block_rows * heads_row; }  // rows of one matrix product
    uint32_t lines() const noexcept { return heads_item() * kv_heads; }      // of a block
    uint32_t steps() const noexcept { return tiles * blocks; }
    uint32_t pv_bytes() const noexcept { return packed_pv ? 1u : 2u; }
};

namespace piece_detail {

using grouped_detail::up;

// Card 4 Gate A: +0.14..+0.38 us at 512..1024, -1.39/-1.40 us at 1792/2048.
// These are policy limits. The descriptor and its exact footprint still have to pass.
inline bool fp8_shape(const PieceMmePlan& p, bool all_tiles) noexcept {
    return p.heads_item() <= 1024u && p.tile_keys <= (all_tiles ? 2048u : 1024u) &&
           std::find(kPieceTiles.begin(), kPieceTiles.end(), p.tile_keys) != kPieceTiles.end();
}

inline void lay_out(PieceMmePlan& p) noexcept {
    uint64_t   at   = 0u;
    const auto take = [&](uint64_t bytes) {
        const uint64_t here = at;
        at += (bytes + 255u) / 256u * 256u;
        return here;
    };
    const uint64_t lines = p.lines(), cells = lines * p.tile_keys, keys = uint64_t(p.tile_keys) * p.kv_heads;
    const uint64_t pv_bytes = p.pv_bytes();
    for (uint64_t& a : p.k) a = take(keys * kRingAttnHead * 2u);
    for (uint64_t& a : p.v) a = take(keys * kRingAttnHead * pv_bytes);
    for (uint64_t& a : p.step) a = take(lines / kPieceQuad * 256u);
    for (uint64_t& a : p.scores) a = take(cells * 4u);
    for (uint64_t& a : p.weights) a = take(cells * pv_bytes);
    for (uint64_t& a : p.values) a = take(lines * kRingAttnHead * 4u);
    p.queries    = take(lines * p.blocks * kRingAttnHead * 2u);
    p.sums       = take(lines * p.blocks * kRingAttnHead * 4u);
    p.run        = take(lines * p.blocks / kPieceQuad * 512u);
    p.sram_bytes = at;
}

inline double price(const PieceMmePlan& p, const PieceAttnRates& r) noexcept {
    const double lines = p.lines(), cells = lines * p.tile_keys;
    // Traffic estimates relative to BF16: read FP32 scores and write P, gather K and V.
    // Keep the fixed row work, FP32 output and pipeline waits at their original rates.
    const double score_cost = (4.0 + p.pv_bytes()) / 6.0;
    const double kv_cost = (2.0 + p.pv_bytes()) / 4.0;
    const double vector = cells * r.weigh_ns_score * score_cost + lines * (r.weigh_ns_row + r.join_ns_row) +
                          double(p.tile_keys) * p.kv_heads * r.gather_ns_key * kv_cost / p.blocks;
    const double matrix = cells * r.matrix_ns_score * score_cost;
    return p.steps() * (std::max(vector, matrix) + r.wait_ns) + 4.0 * r.wait_ns;
}

inline PieceMmePlan plan_with(const GroupedMmeStep& s, uint32_t tile_keys, uint32_t block_rows,
                              bool packed_pv = false, bool all_tiles = false) {
    PieceMmePlan p{};
    p.rows       = static_cast<uint32_t>(s.row_keys.size());
    p.block_rows = block_rows;
    p.blocks     = p.rows / block_rows;
    p.kv_heads   = s.kv_heads;
    p.heads_row  = s.heads / s.kv_heads;
    p.tile_keys  = tile_keys;
    p.packed_pv  = packed_pv;
    if (packed_pv && !fp8_shape(p, all_tiles)) return p;
    p.tiles      = up(grouped_detail::blocks_of(s, grouped_detail::group_keys(s, 0u)), tile_keys / kRingAttnBlock);
    p.covered    = p.tiles * (tile_keys / kRingAttnBlock);
    lay_out(p);
    if (p.sram_bytes > s.sram_bytes) p.tiles = 0u;
    return p;
}

}  // namespace piece_detail

// `s.share` rows are the whole piece.
inline bool piece_mme_covers(const GroupedMmeStep& s) noexcept {
    return s.row_keys.size() == s.share && s.share <= kPieceRows && s.share % kPieceBlockRows[0] == 0u && grouped_mme_covers(s) &&
           s.heads / s.kv_heads % kPieceQuad == 0u;
}

// The cheapest cut that fits the scratch; invalid when the form does not cover the step.
inline PieceMmePlan piece_mme_plan(const GroupedMmeStep& s, bool packed_pv, bool all_tiles, const PieceAttnRates& r = {}) {
    PieceMmePlan best{};
    if (!piece_mme_covers(s)) return best;
    for (const uint32_t tile : kPieceTiles) {
        for (const uint32_t rows : kPieceBlockRows) {
            if (s.share % rows != 0u) continue;
            PieceMmePlan p = piece_detail::plan_with(s, tile, rows, packed_pv, all_tiles);
            if (!p.valid()) continue;
            p.ns = piece_detail::price(p, r);
            if (!best.valid() || p.ns < best.ns) best = std::move(p);
        }
    }
    for (uint32_t t = 0u; t < best.tiles; ++t) {
        for (uint32_t h = 0u; h < best.kv_heads; ++h) {
            best.item_rows.push_back(int32_t(h));
            best.item_rows.push_back(int32_t(t * (best.tile_keys / kRingAttnBlock)));
        }
    }
    return best;
}

inline PieceMmePlan piece_mme_plan(const GroupedMmeStep& s, bool packed_pv = false) {
    return piece_mme_plan(s, packed_pv, false);
}

inline PieceMmePlan piece_mme_plan(const GroupedMmeStep& s, const PieceAttnRates& r) {
    return piece_mme_plan(s, false, false, r);
}

inline bool piece_mme_templates(const PieceMmePlan& p, GroupedMmeTemplates& t, std::string& err) {
    const auto bf = ge::MmeDType::BF16, f32 = ge::MmeDType::FP32;
    const auto pv = p.packed_pv ? ge::MmeDType::FP8_143 : bf;
    return p.valid() &&
           exact_mme_template({p.heads_item(), kRingAttnHead, p.tile_keys, bf, 0u, 1u, f32, p.kv_heads}, t.qk, err) &&
           exact_mme_template({p.heads_item(), p.tile_keys, kRingAttnHead, pv, 0u, 0u, f32, p.kv_heads}, t.pv, err);
}

// Keep the selected cut. No packed offsets or descriptors escape a rejected trial.
inline bool try_piece_fp8(PieceMmePlan& p, GroupedMmeTemplates& jobs, bool all_tiles = false) {
    if (!p.valid() || !piece_detail::fp8_shape(p, all_tiles)) return false;
    GroupedMmeTemplates candidate{};
    std::string why;
    if (p.packed_pv) {
        if (!piece_mme_templates(p, candidate, why)) return false;
    } else {
        PieceMmePlan trial = p;
        trial.packed_pv = true;
        if (!piece_mme_templates(trial, candidate, why)) return false;
        piece_detail::lay_out(trial);
        p = std::move(trial);
    }
    jobs = std::move(candidate);
    return true;
}

struct PieceMmeCode {
    uint64_t keys  = 0u;  // the keys' gather: banz_grouped_mme_pairs_fp4_bf16
    uint64_t piece = 0u;  // banz_piece_attn_bf16
};

namespace piece_detail {

struct OpMaker {
    const PieceMmePlan&        p;
    const GroupedMmeStep&      s;
    const GroupedMmeBuffers&   b;  // 4 bit pages; code: the values' gather; items: the plan's item_rows
    const GroupedMmeTemplates& t;
    PieceMmeCode               code;

    using Dt = ge::TpcTensorDataType;
    static ge::BlockTpcTensor tensor(uint64_t va, Dt dt, uint32_t d0, uint32_t d1, uint32_t d2 = 1u, uint32_t d3 = 1u) noexcept {
        return banz_mme_attn::make_tpc_4d(va, dt, d0, d1, d2, d3);
    }
    Dt pv_type() const noexcept { return p.packed_pv ? ge::kTpcDtUint8 : ge::kTpcDtBf16; }
    uint32_t quads() const noexcept { return p.lines() / kPieceQuad; }
    uint32_t tile_of(uint32_t n) const noexcept { return n / p.blocks; }
    uint32_t block_of(uint32_t n) const noexcept { return n % p.blocks; }
    template <size_t N>
    uint64_t bank(const std::array<uint64_t, N>& at, uint32_t n) const noexcept { return b.sram + at[n % N]; }
    uint64_t of_block(uint64_t at, uint32_t block, uint64_t line_bytes) const noexcept {
        return b.sram + at + uint64_t(block) * p.lines() * line_bytes;
    }

    static ge::ChainOpSpec vector_op(ge::TpcLaunchParams l) {
        ge::ChainOpSpec op{};
        op.engine_group = ge::kScalGroupTpc;
        op.tpc          = std::move(l);
        return op;
    }
    static ge::TpcLaunchParams launch(uint64_t text, uint32_t grid) {
        ge::TpcLaunchParams l{};
        l.kernel_text_hbm_va = text;
        l.grid_size[0]       = grid;
        l.grid_size[1]       = 1u;
        l.box_size[0]        = up(grid, kRingAttnCores);
        l.box_size[1]        = 1u;
        return l;
    }

    // The keys or values of a tile, by the grouped form's gather with one item a key head. Its side 1 for both: a block the
    // chat has lost reads NaN, and it writes no masks and no queries.
    ge::ChainOpSpec gather(uint32_t tile, bool values) const {
        const uint32_t n = p.kv_heads, blocks = p.tile_keys / kRingAttnBlock;
        const uint64_t rows_va = values ? b.v : b.k;
        const auto     items = tensor(b.items + uint64_t(tile) * n * 8u, ge::kTpcDtInt32, 2u, n);
        auto           l     = launch(values ? b.code : code.keys, blocks * n);
        const auto     kept  = tensor(rows_va, ge::kTpcDtUint8, kKvqLine, kvq_key_lines(kRingAttnBlock), 1u, n * b.blocks);
        l.srfs    = {0u, 1u, blocks, s.ring.window, s.ring.ring_rows / kRingAttnBlock, n, p.rows};
        l.tensors = {kept,
                     kept,
                     items,
                     tensor(b.table, ge::kTpcDtInt32, b.cols, p.rows),
                     tensor(b.meta, ge::kTpcDtInt32, 4u, p.rows),
                     tensor(bank(values ? p.v : p.k, tile), values ? pv_type() : ge::kTpcDtBf16, 128u, p.tile_keys * n),
                     items,
                     items,
                     items};
        return vector_op(std::move(l));
    }

    ge::ChainOpSpec piece(uint32_t mode, uint32_t tile, uint32_t block, std::vector<ge::BlockTpcTensor> tensors) const {
        auto           l     = launch(code.piece, quads());
        const uint32_t flags = (tile == 0u ? 1u : 0u) | (tile + 1u == p.tiles ? 2u : 0u);
        l.srfs = {mode, flags, block * p.block_rows, s.ring.window, tile * (p.tile_keys / kRingAttnBlock), p.heads_row / kPieceQuad,
                  p.kv_heads, p.covered, std::bit_cast<uint32_t>(s.scale * 1.4426950408889634f)};
        l.tensors = std::move(tensors);
        return vector_op(std::move(l));
    }
    ge::BlockTpcTensor meta() const { return tensor(b.meta, ge::kTpcDtInt32, 4u, p.rows); }
    ge::BlockTpcTensor rows_of(uint64_t va, uint32_t block) const {
        const uint64_t row = uint64_t(s.heads) * kRingAttnHead * 2u;
        return tensor(va + uint64_t(block) * p.block_rows * row, ge::kTpcDtBf16, 128u, s.heads, p.block_rows);
    }
    ge::BlockTpcTensor run(uint32_t block) const { return tensor(of_block(p.run, block, 512u / kPieceQuad), ge::kTpcDtFp32, 64u, 2u, quads()); }
    ge::BlockTpcTensor step(uint32_t n) const { return tensor(bank(p.step, n), ge::kTpcDtFp32, 64u, quads()); }

    ge::ChainOpSpec queries(uint32_t block) const {
        const auto q = rows_of(b.q, block);
        return piece(0u, 0u, block, {q, q, q, q, meta(), tensor(of_block(p.queries, block, 256u), ge::kTpcDtBf16, 128u, p.lines())});
    }
    ge::ChainOpSpec weigh(uint32_t n) const {
        const auto x = tensor(bank(p.scores, n), ge::kTpcDtFp32, p.tile_keys, p.lines());
        return piece(1u, tile_of(n), block_of(n),
                     {x, tensor(bank(p.weights, n), pv_type(), p.tile_keys, p.lines()), run(block_of(n)), step(n), meta(), x});
    }
    ge::ChainOpSpec join(uint32_t n) const {
        const uint32_t block = block_of(n);
        const bool     last  = tile_of(n) + 1u == p.tiles;  // only then the kernel reads the runs, and no weigh writes them
        return piece(2u, tile_of(n), block,
                     {tensor(bank(p.values, n), ge::kTpcDtFp32, 128u, p.lines()),
                      tensor(of_block(p.sums, block, 512u), ge::kTpcDtFp32, 128u, p.lines()), last ? run(block) : step(n), step(n), meta(),
                      rows_of(b.out, block)});
    }
    ge::ChainOpSpec qk(uint32_t n) const {
        return grouped_detail::OpMaker::matrix_op(t.qk, of_block(p.queries, block_of(n), 256u), bank(p.k, tile_of(n)), bank(p.scores, n),
                                                  ge::ChainBarrierMode::kNone);
    }
    ge::ChainOpSpec pv(uint32_t n) const {
        return grouped_detail::OpMaker::matrix_op(t.pv, bank(p.weights, n), bank(p.v, tile_of(n)), bank(p.values, n), ge::ChainBarrierMode::kNone);
    }

    // What runs side by side in step g.
    std::vector<ge::ChainOpSpec> group(uint32_t g) const {
        std::vector<ge::ChainOpSpec> ops;
        const auto                   runs = [&](uint32_t after) { return g >= after && g - after < p.steps(); };
        if (runs(1u)) ops.push_back(qk(g - 1u));
        if (runs(3u)) ops.push_back(pv(g - 3u));
        if (runs(2u)) ops.push_back(weigh(g - 2u));
        if (runs(4u)) ops.push_back(join(g - 4u));
        for (uint32_t c = 0u; g == 0u && c < p.blocks; ++c) ops.push_back(queries(c));
        if (runs(0u) && block_of(g) == 0u) ops.push_back(gather(tile_of(g), false));
        if (runs(1u) && block_of(g - 1u) == 0u) ops.push_back(gather(tile_of(g - 1u), true));
        return ops;
    }
};

}  // namespace piece_detail

// The launches in groups: those of one group may run side by side, each group waits for all before it. Keys and
// values are 4 bit pages. The ops point into `t`.
inline std::vector<std::vector<ge::ChainOpSpec>> piece_mme_ops(const PieceMmePlan& p, const GroupedMmeStep& s, const GroupedMmeBuffers& b,
                                                               const GroupedMmeTemplates& t, const PieceMmeCode& code) {
    std::vector<std::vector<ge::ChainOpSpec>> groups;
    if (!b.pages) return groups;
    const piece_detail::OpMaker               make{p, s, b, t, code};
    for (uint32_t g = 0u; g < p.steps() + 4u; ++g) groups.push_back(make.group(g));
    return groups;
}

// Which tensors of one of this form's vector launches are written.
inline std::vector<bool> piece_mme_writes(const ge::TpcLaunchParams& l, const PieceMmeCode& code) {
    if (l.kernel_text_hbm_va != code.piece) return {false, false, false, false, false, true, false, false, false};
    if (l.srfs[0] == 0u) return {false, false, false, false, false, true};
    const bool weigh = l.srfs[0] == 1u;
    return {false, true, weigh, weigh, false, !weigh};
}

}  // namespace banz::core::attention
