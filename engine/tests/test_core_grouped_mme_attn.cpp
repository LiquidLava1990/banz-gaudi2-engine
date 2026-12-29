// CTest core_grouped_mme_attn: the matrix form of decode attention for grouped heads of 128
// (banz/core/attention/grouped_mme_attn.hpp). Every key of every row lies in exactly one item, launches that may overlap
// never touch each other's bytes, every matrix job stays inside its buffers by its own descriptor, refusals, and the
// choice between the vector and the matrix form. The form for whole prompt pieces (piece_mme_attn.hpp) by the same checks.
// Planted faults must be found by the same checks. No card.
#include "banz/core/attention/piece_mme_attn.hpp"
#include "banz/core/chain/mme_footprint.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <map>

namespace {

namespace at   = banz::core::attention;
int g_failures = 0;

void check(bool ok, const std::string& what) {
    if (ok) return;
    ++g_failures;
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
}

struct Span {
    uint64_t lo, hi;
};

at::GroupedMmeStep step(uint32_t heads, uint32_t kv, std::vector<uint32_t> keys, uint64_t sram = 40ull << 20u) {
    at::GroupedMmeStep s{};
    s.heads      = heads;
    s.kv_heads   = kv;
    s.head_dim   = 128u;
    s.row_keys   = std::move(keys);
    s.scale      = 0.0883883f;
    s.sram_bytes = sram;
    return s;
}

at::GroupedMmeBuffers buffers() {
    at::GroupedMmeBuffers b{};
    uint64_t              va = 0x1001000000000000ull;
    for (uint64_t* p : {&b.q, &b.k, &b.k_scales, &b.v, &b.v_scales, &b.table, &b.meta, &b.items, &b.units, &b.out}) {
        *p = va;
        va += 1ull << 36u;
    }
    b.blocks = 4096u;
    b.cols   = 1100u;
    b.sram   = 0x1000FFFFFD000000ull;
    b.code   = 0x1001800000000000ull;
    b.softmax_code = 0x1001800000100000ull;
    return b;
}

bool overlap(const Span& a, const Span& b) { return a.lo < b.hi && b.lo < a.hi; }

uint64_t tensor_bytes(const ge::BlockTpcTensor& t) {
    static const std::map<uint32_t, uint64_t> kSize = {{2u, 4u}, {3u, 1u}, {6u, 2u}, {7u, 4u}, {10u, 1u}, {12u, 4u}};
    const auto it = kSize.find(t.tensor_config & 0xFu);
    const uint64_t e = it == kSize.end() ? 4u : it->second;
    return e * t.dim_0_size * t.dim_1_size * t.dim_2_size * t.dim_3_size;
}

struct Access {
    std::vector<Span> reads, writes;
};

Span tensor_span(const ge::BlockTpcTensor& t) {
    const uint64_t va = uint64_t(t.base_addr_low) | uint64_t(t.base_addr_high) << 32u;
    return {va, va + tensor_bytes(t)};
}

constexpr at::PieceMmeCode kPieceCode{0x1001800000200000ull, 0x1001800000300000ull};

std::vector<bool> writes_of(const ge::TpcLaunchParams& l, const at::GroupedMmeBuffers& b, bool piece) {
    return piece ? at::piece_mme_writes(l, kPieceCode) : at::grouped_mme_writes(l, b);
}

Access access_of(const ge::ChainOpSpec& op, const at::GroupedMmeBuffers& b, bool piece = false) {
    Access a;
    if (op.engine_group == ge::kScalGroupMme) {
        const auto f = ge::mme_footprint::footprint(*op.mme_tmpl, op.mme_addr_a, op.mme_addr_b, op.mme_addr_c);
        check(f.unknown.empty(), "matrix job with an unknown range: " + f.unknown);
        for (const auto& s : f.reads) a.reads.push_back({s.lo, s.hi});
        for (const auto& s : f.writes) a.writes.push_back({s.lo, s.hi});
        return a;
    }
    const auto writes = writes_of(op.tpc, b, piece);
    for (size_t i = 0; i < op.tpc.tensors.size(); ++i) {
        const Span s = tensor_span(op.tpc.tensors[i]);
        a.reads.push_back(s);
        if (writes[i]) a.writes.push_back(s);
    }
    return a;
}

bool clash(const Access& a, const Access& b) {  // one writes what the other touches
    bool       hit  = false;
    const auto meet = [&](const std::vector<Span>& x, const std::vector<Span>& y) {
        for (const auto& m : x)
            for (const auto& n : y) hit = hit || overlap(m, n);
    };
    meet(a.writes, b.reads), meet(a.writes, b.writes), meet(a.reads, b.writes);
    return hit;
}

// Pairs of launches with no wait between them where one writes what the other touches. A launch waits for all earlier
// ones of the engine it names; what those had waited for is done as well.
uint32_t races(const std::vector<ge::ChainOpSpec>& ops, const at::GroupedMmeBuffers& b) {
    std::vector<Access>            acc;
    std::vector<std::vector<bool>> done(ops.size(), std::vector<bool>(ops.size(), false));
    std::vector<bool>              before(ops.size(), false);
    uint32_t                       bad = 0u;
    for (const auto& op : ops) acc.push_back(access_of(op, b));
    std::map<uint8_t, std::vector<bool>> floor;  // what the last wait of an engine's launch covered
    for (size_t i = 0; i < ops.size(); ++i) {
        auto& known = floor.try_emplace(ops[i].engine_group, ops.size(), false).first->second;
        const auto w = ops[i].wait_before;
        for (size_t j = 0; j < i; ++j) {
            const bool tpc = ops[j].engine_group == ge::kScalGroupTpc;
            if (w == ge::ChainBarrierMode::kWaitAll || (tpc ? w == ge::ChainBarrierMode::kWaitTpc : w == ge::ChainBarrierMode::kWaitMme)) {
                known[j] = true;
                for (size_t k = 0; k < j; ++k) known[k] = known[k] || done[j][k];
            }
        }
        done[i] = known;
        for (size_t j = 0; j < i; ++j) {
            if (known[j]) continue;
            bad += clash(acc[i], acc[j]) ? 1u : 0u;
        }
    }
    return bad;
}

// Every block of every row and key head in exactly one item, and the unit rows name exactly the items of their unit.
bool covers(const at::GroupedMmePlan& p, const at::GroupedMmeStep& s) {
    std::vector<std::vector<uint32_t>> seen;
    for (const uint32_t keys : s.row_keys)
        for (uint32_t kv = 0; kv < s.kv_heads; ++kv) seen.emplace_back((keys + 127u) / 128u, 0u);
    bool ok = seen.size() == p.units;
    for (uint32_t w = 0; w < p.waves && ok; ++w) {
        for (uint32_t u = 0; u < p.units; ++u) {
            const int32_t* e = &p.unit_rows[4u * (w * p.units + u)];
            ok = ok && e[0] >= 0 && e[1] >= 0 && uint32_t(e[0] + e[1]) <= at::kGroupedMmeItems;
            ok = ok && uint32_t(e[2]) >= seen[u].size();
            for (int32_t i = e[0]; ok && i < e[0] + e[1]; ++i) ok = p.item_rows[2u * (w * at::kGroupedMmeItems + uint32_t(i))] == int32_t(u);
        }
        for (uint32_t i = 0; i < at::kGroupedMmeItems; ++i) {
            const int32_t* e = &p.item_rows[2u * (w * at::kGroupedMmeItems + i)];
            if (e[0] < 0) continue;
            const int32_t* u = &p.unit_rows[4u * (w * p.units + uint32_t(e[0]))];
            ok = ok && int32_t(i) >= u[0] && int32_t(i) < u[0] + u[1];
            for (uint32_t b = 0; ok && b < p.tile_keys / 128u; ++b)
                if (size_t(e[1]) + b < seen[size_t(e[0])].size()) ++seen[size_t(e[0])][size_t(e[1]) + b];
        }
    }
    for (const auto& unit : seen)
        for (const uint32_t n : unit) ok = ok && n == 1u;
    return ok;
}

bool inside_sram(const std::vector<ge::ChainOpSpec>& ops, const at::GroupedMmeBuffers& b, uint64_t bytes, bool piece = false) {
    const Span sram{b.sram, b.sram + bytes};
    bool       ok = true;
    for (const auto& op : ops) {
        const Access a = access_of(op, b, piece);
        for (const auto* list : {&a.reads, &a.writes})
            for (const auto& s : *list) {
                const bool scratch = s.lo >= sram.lo && s.lo < 0x1001000000000000ull;
                ok = ok && (!scratch || s.hi <= sram.hi);
            }
    }
    return ok;
}

void check_plan(const char* name, const at::GroupedMmeStep& s) {
    const auto p = at::grouped_mme_plan(s);
    const auto b = buffers();
    check(p.valid(), std::string(name) + ": a plan");
    if (!p.valid()) return;
    check(p.sram_bytes <= s.sram_bytes, std::string(name) + ": inside the scratch it was given");
    check(covers(p, s), std::string(name) + ": every block in one item");
    check(p.heads_item * at::kGroupedMmeItems % 24u == 0u && (s.window_tile || p.tile_keys / 128u * at::kGroupedMmeItems % 24u == 0u),
          std::string(name) + ": whole cores");
    at::GroupedMmeTemplates t;
    std::string             err;
    check(at::grouped_mme_templates(p, t, err), std::string(name) + ": templates " + err);
    const auto parts = at::grouped_mme_ops(p, s, b, t);
    check(parts.size() == (p.waves + s.max_waves_chain - 1u) / s.max_waves_chain, std::string(name) + ": chains");
    for (const auto& ops : parts) {
        check(races(ops, b) == 0u, std::string(name) + ": launches that may overlap touch the same bytes");
        check(inside_sram(ops, b, p.sram_bytes), std::string(name) + ": a launch leaves the scratch");
    }
}

void check_planted() {
    const auto s = step(32u, 2u, {30000u});
    auto       p = at::grouped_mme_plan(s);
    const auto b = buffers();
    at::GroupedMmeTemplates t;
    std::string             err;
    if (!p.valid() || !at::grouped_mme_templates(p, t, err)) return check(false, "planted: no plan");
    auto one_bank  = p;
    one_bank.k[1]  = one_bank.k[0];
    check(races(at::grouped_mme_ops(one_bank, s, b, t)[0], b) > 0u, "planted: one key bank for two waves is found");
    auto ops = at::grouped_mme_ops(p, s, b, t)[0];
    for (auto& op : ops) op.wait_before = ge::ChainBarrierMode::kNone;
    check(races(ops, b) > 0u, "planted: missing waits are found");
    check(!inside_sram(at::grouped_mme_ops(p, s, b, t)[0], b, p.sram_bytes - 4096u), "planted: a short scratch is found");
    auto lost = p;
    lost.item_rows[1] += 1;
    check(!covers(lost, s), "planted: an item that starts one block late is found");
}

void check_refusals() {
    auto s     = step(32u, 2u, {5000u});
    s.head_dim = 256u;
    check(!at::grouped_mme_plan(s).valid(), "heads of 256 keep their own dispatch");
    check(!at::grouped_mme_plan(step(32u, 3u, {5000u})).valid(), "heads not divided by the key heads");
    check(!at::grouped_mme_plan(step(32u, 2u, {})).valid(), "no rows");
    check(!at::grouped_mme_plan(step(32u, 2u, {0u, 0u})).valid(), "only free rows");
    check(!at::grouped_mme_plan(step(32u, 2u, {5000u}, 1u << 20u)).valid(), "1 MiB of scratch");
    s                 = step(32u, 2u, {5000u});
    s.max_waves_chain = 0u;
    check(!at::grouped_mme_plan(s).valid(), "no waves a chain");
}

// A full window rarely starts on a block's edge: 2048 keys lie in 17 blocks, not 16. The plan knows only the count.
void check_window() {
    auto s  = step(32u, 2u, {2047u, 2048u, 300u});
    s.ring  = at::make_window_ring(2048u, 1u, 128u);
    const auto p = at::grouped_mme_plan(s);
    check(p.valid() && p.covered[0] >= 16u && p.covered[2] >= 17u && p.covered[4] >= 3u, "a full window: one block more");
    check(at::grouped_detail::blocks_of(s, 2047u) == 16u, "a window not yet full starts at position 0");
}

void check_choice() {
    using F = at::GroupedForm;
    const auto pick = [](uint32_t heads, uint32_t kv, uint32_t chats, uint32_t keys) {
        return at::grouped_attn_choice(step(heads, kv, std::vector<uint32_t>(chats, keys))).form;
    };
    check(pick(32u, 2u, 1u, 256u) == F::kVector, "1 chat of 256 keys: vector");
    check(pick(32u, 2u, 1u, 131072u) == F::kMatrix, "1 chat of 128K: matrix");
    check(pick(32u, 2u, 8u, 14336u) == F::kMatrix, "8 chats of 14K: matrix");
    check(pick(8u, 1u, 8u, 131072u) == F::kMatrix, "4 cards, 8 chats of 128K: matrix");
    auto s     = step(32u, 2u, {131072u});
    s.head_dim = 256u;
    check(at::grouped_attn_choice(s).form == F::kNone, "heads of 256: neither form");
    s = step(32u, 2u, {131072u}, 1u << 20u);
    check(at::grouped_attn_choice(s).form == F::kVector, "no scratch: vector");
    at::GroupedAttnRates slow{};
    slow.matrix_ns_key = 1000.0;
    check(at::grouped_attn_choice(step(32u, 2u, {131072u}), slow).form == F::kVector, "measured rates decide");
}

// Card bench gm1 (12-25, one card, FP8 rows): both forms' times over heads, rows, keys and window.
struct Measured {
    uint32_t heads, kv, rows, keys, window, splits, tile, waves;
    double   vector_us, matrix_us;
};
constexpr Measured kBench[] = {
    {32u, 2u, 1u, 2048u, 0u, 3u, 512u, 1u, 19.55, 34.67},
    {32u, 2u, 4u, 2048u, 0u, 8u, 2048u, 1u, 89.40, 55.33},
    {32u, 2u, 8u, 2048u, 0u, 16u, 2048u, 2u, 241.28, 102.60},
    {32u, 2u, 1u, 14336u, 0u, 3u, 2048u, 2u, 93.12, 81.95},
    {32u, 2u, 4u, 14336u, 0u, 3u, 2048u, 5u, 364.12, 256.14},
    {32u, 2u, 8u, 14336u, 0u, 16u, 2048u, 10u, 839.90, 549.09},
    {32u, 2u, 1u, 40960u, 0u, 3u, 2048u, 4u, 253.24, 174.53},
    {32u, 2u, 4u, 40960u, 0u, 3u, 2048u, 14u, 1004.45, 726.09},
    {32u, 2u, 8u, 40960u, 0u, 3u, 2048u, 27u, 2005.61, 1639.77},
    {32u, 2u, 1u, 131072u, 0u, 3u, 2048u, 11u, 796.15, 489.85},
    {32u, 2u, 4u, 131072u, 0u, 3u, 2048u, 43u, 3175.15, 2295.19},
    {32u, 2u, 8u, 131072u, 0u, 3u, 2048u, 86u, 6345.89, 5347.70},
    {8u, 1u, 1u, 2048u, 0u, 8u, 512u, 1u, 10.46, 33.55},
    {8u, 1u, 8u, 2048u, 0u, 16u, 2048u, 1u, 63.25, 51.82},
    {8u, 1u, 1u, 14336u, 0u, 12u, 2048u, 1u, 28.94, 46.05},
    {8u, 1u, 8u, 14336u, 0u, 3u, 2048u, 5u, 181.88, 220.02},
    {8u, 1u, 1u, 131072u, 0u, 12u, 2048u, 6u, 204.62, 245.13},
    {8u, 1u, 8u, 131072u, 0u, 3u, 2048u, 43u, 1587.74, 1910.74},
    {32u, 2u, 1u, 5000u, 2048u, 3u, 512u, 1u, 19.58, 44.35},
    {32u, 2u, 8u, 5000u, 2048u, 16u, 1024u, 4u, 248.40, 191.01},
    {32u, 2u, 16u, 5000u, 2048u, 8u, 1024u, 8u, 359.08, 381.02},
    {32u, 2u, 4u, 14336u, 0u, 3u, 2048u, 5u, 363.87, 255.95},
};

at::GroupedMmeStep bench_step(const Measured& m) {
    auto s = step(m.heads, m.kv, {});
    for (uint32_t r = 0u; r < m.rows; ++r) {
        const uint32_t keys = m.keys - 13u * r;
        s.row_keys.push_back(m.window > 0u ? std::min(keys, m.window) : keys);
    }
    s.ring = at::make_window_ring(m.window, 1u, 128u);
    return s;
}

// The measured rates choose the faster form, and never one that is more than 5 percent slower.
void check_bench() {
    uint32_t right = 0u;
    for (const Measured& m : kBench) {
        const auto        s = bench_step(m);
        const auto        c = at::grouped_attn_choice(s, at::kGroupedRatesRows);
        const bool        matrix = c.form == at::GroupedForm::kMatrix;
        const double      took = matrix ? m.matrix_us : m.vector_us, best = std::min(m.vector_us, m.matrix_us);
        const std::string cell = std::to_string(m.heads) + " heads, " + std::to_string(m.rows) + " rows, " + std::to_string(m.keys) + " keys";
        right += took == best ? 1u : 0u;
        check(took <= 1.05 * best, "bench, " + cell + ": the slower form by " + std::to_string(took / best));
        const auto   measured  = at::grouped_detail::plan_with(s, m.tile);
        const double matrix_us = at::grouped_detail::matrix_ns(measured, at::kGroupedRatesRows) / 1e3;
        check(measured.waves == m.waves && c.matrix_ns / 1e3 <= matrix_us, "bench, " + cell + ": the tiles that were measured");
        check(at::ring_attn_plan(at::grouped_detail::vector_step(s)).splits == m.splits, "bench, " + cell + ": the splits that were measured");
        check(std::abs(c.vector_ns / 1e3 / m.vector_us - 1.0) < 0.15 && std::abs(matrix_us / m.matrix_us - 1.0) < 0.155,
              "bench, " + cell + ": prices " + std::to_string(c.vector_ns / 1e3) + " and " + std::to_string(matrix_us) + " us");
    }
    std::printf("bench gm1: the faster form in %u of %zu pairs\n", right, std::size(kBench));
    check(right + 1u >= std::size(kBench), "bench: more than one pair wrong");
}

// A window's blocks in one tile: 12 rows on 2 key heads are two waves in place of six, 8 rows two in place of four.
void check_window_tile() {
    for (const uint32_t rows : {1u, 6u, 8u, 12u, 16u}) {
        auto s = step(32u, 2u, std::vector<uint32_t>(rows, 2048u));
        s.ring = at::make_window_ring(2048u, 1u, 128u);
        const auto before = at::grouped_mme_plan(s, at::kGroupedRatesPages);
        s.window_tile     = true;
        const auto after  = at::grouped_mme_plan(s, at::kGroupedRatesPages);
        const uint32_t waves = (2u * rows + 11u) / 12u;
        check(after.valid() && after.waves == waves && after.waves <= before.waves, "window tile, " + std::to_string(rows) + " rows: waves");
        check(rows > 1u || after.tile_keys == 512u, "window tile, 1 row: small tiles, a wide one keeps all blocks on 4 cores");
        check(rows < 6u || (after.tile_keys == 2176u && after.waves < before.waves), "window tile, " + std::to_string(rows) + " rows: one tile a window");
        check_plan("window tile", s);
    }
    check(at::grouped_wave_rows(9u, 2u) == 12u && at::grouped_wave_rows(12u, 2u) == 12u && at::grouped_wave_rows(13u, 1u) == 24u &&
              at::grouped_wave_rows(7u, 5u) == 7u, "rows that fill whole waves");
}

}  // namespace

// The merges of a plan: the most query heads with items that one core joins, over its even share, at the worst wave.
double merge_skew(const at::GroupedMmePlan& p, const std::vector<ge::ChainOpSpec>& ops) {
    double   worst = 0.0;
    uint32_t wave  = 0u;
    for (const auto& op : ops) {
        if (op.engine_group != ge::kScalGroupTpc || op.tpc.tensors.size() != 9u || op.tpc.srfs[0] != 1u) continue;
        const int32_t*           units = &p.unit_rows[size_t(4u) * p.units * wave++];
        std::array<uint32_t, 24> core{};
        uint32_t                 box = 0u, all = 0u;
        for (uint32_t u = 0u; u < p.units; ++u) {
            for (uint32_t h = 0u; h < p.heads_item; h += op.tpc.box_size[0], ++box) {
                const uint32_t n = units[4u * u + 1u] > 0 ? std::min(op.tpc.box_size[0], p.heads_item - h) : 0u;
                core[box % 24u] += n, all += n;
            }
        }
        if (all > 0u) worst = std::max(worst, *std::max_element(core.begin(), core.end()) * 24.0 / all);
    }
    return worst;
}

// merge_spread: the heads of the few units a wave holds go over all cores; nothing but the merges' boxes changes.
void check_merge_spread() {
    for (const uint32_t groups : {1u, 8u, 16u, 32u}) {
        auto s  = step(32u, 2u, std::vector<uint32_t>(16u * groups, 1024u));
        s.share = 16u;
        const at::GroupedMmePlan p = at::grouped_mme_plan(s);
        at::GroupedMmeTemplates  t;
        std::string              err;
        const auto               b = buffers();
        const std::string        cell = "merge spread, " + std::to_string(groups) + " groups: ";
        if (!p.valid() || !at::grouped_mme_templates(p, t, err)) return check(false, cell + "no plan");
        const auto off = at::grouped_mme_ops(p, s, b, t)[0];
        s.merge_spread = true;
        const auto on  = at::grouped_mme_ops(p, s, b, t)[0];
        check(merge_skew(p, on) <= 1.51, cell + "a core joins " + std::to_string(merge_skew(p, on)) + " of its even share");
        check(groups == 1u || merge_skew(p, off) > 3.9, cell + "off, a unit stays on one core");
        check(on.size() == off.size(), cell + "the same launches");
        for (size_t i = 0u; i < on.size(); ++i) {
            const auto &x = on[i].tpc, &y = off[i].tpc;
            const bool  merge = x.tensors.size() == 9u && x.srfs[0] != 0u;
            const auto  same  = [](const auto& a, const auto& c) { return std::equal(std::begin(a), std::end(a), std::begin(c)); };
            check(x.srfs == y.srfs && same(x.grid_size, y.grid_size) && (merge || same(x.box_size, y.box_size)) &&
                      x.box_size[0] <= y.box_size[0] && x.box_size[0] > 0u, cell + "only boxes of merges shrink");
        }
    }
}

at::GroupedMmeStep piece_step(uint32_t heads, uint32_t kv, uint32_t rows, uint32_t keys, uint32_t window) {
    auto s  = step(heads, kv, std::vector<uint32_t>(rows, window > 0u ? std::min(window, keys) : keys), 50329600u);
    s.share = rows;
    s.ring  = at::make_window_ring(window, 272u, 128u);
    return s;
}

// Launches of one group run side by side: pairs that touch the same bytes.
uint32_t group_races(const std::vector<std::vector<ge::ChainOpSpec>>& groups, const at::GroupedMmeBuffers& b) {
    uint32_t bad = 0u;
    for (const auto& ops : groups) {
        std::vector<Access> acc;
        for (const auto& op : ops) acc.push_back(access_of(op, b, true));
        for (size_t i = 0u; i < acc.size(); ++i)
            for (size_t j = 0u; j < i; ++j) bad += clash(acc[i], acc[j]) ? 1u : 0u;
    }
    return bad;
}

void check_piece(const at::GroupedMmeStep& s, const std::string& name) {
    const auto              p = at::piece_mme_plan(s);
    at::GroupedMmeTemplates t;
    std::string             err;
    auto                    b = buffers();
    b.pages = true;
    if (!at::piece_mme_templates(p, t, err)) return check(false, name + ": no plan " + err);
    const uint32_t blocks = at::grouped_detail::blocks_of(s, at::grouped_detail::group_keys(s, 0u));
    check(p.covered >= blocks && p.item_rows.size() == size_t(2u) * p.tiles * p.kv_heads && p.blocks * p.block_rows == p.rows, name + ": every key and row");
    const auto groups = at::piece_mme_ops(p, s, b, t, kPieceCode);
    std::array<uint32_t, 2> jobs{};  // matrix, vector
    for (const auto& ops : groups) {
        check(inside_sram(ops, b, p.sram_bytes, true), name + ": a launch leaves the scratch");
        for (const auto& op : ops) ++jobs[op.engine_group == ge::kScalGroupMme ? 0u : 1u];
    }
    check(group_races(groups, b) == 0u, name + ": launches side by side touch the same bytes");
    check(jobs[0] == 2u * p.steps() && jobs[1] == 2u * p.steps() + 2u * p.tiles + p.blocks, name + ": launches");
    auto short_of = p;  // planted
    short_of.scores[1] = short_of.scores[0];
    check(p.steps() < 2u || group_races(at::piece_mme_ops(short_of, s, b, t, kPieceCode), b) > 0u, name + ": planted, one bank of scores is found");
    short_of = p, short_of.k[1] = short_of.k[0], short_of.k[2] = short_of.k[0];
    check(p.tiles < 2u || p.blocks > 1u || group_races(at::piece_mme_ops(short_of, s, b, t, kPieceCode), b) > 0u, name + ": planted, one bank of keys is found");
}

void check_pieces() {
    for (const uint32_t rows : {16u, 32u, 64u, 128u, 256u})
        for (const uint32_t keys : {300u, 2048u, 14336u, 102400u})
            for (const uint32_t window : {0u, 2048u}) {
                const std::string cell = "piece of " + std::to_string(rows) + " rows, " + std::to_string(keys) + " keys, window " + std::to_string(window);
                check_piece(piece_step(32u, 2u, rows, keys, window), cell);
                check_piece(piece_step(8u, 1u, rows, keys, window), cell + ", 4 cards");
            }
    // Every key bucket a quarter of a power of two apart, and contexts that end inside one.
    for (uint32_t keys = 5120u; keys <= 262144u; keys += std::bit_floor(keys - 1u) / 4u)
        for (const uint32_t rows : {16u, 64u, 256u})
            for (const uint32_t all : {keys, keys - 512u}) {
                const auto p = at::piece_mme_plan(piece_step(32u, 2u, rows, all, 0u));
                check(p.valid() && p.covered * 128u >= all, "piece: tiles for a bucket of " + std::to_string(all) + " keys, " + std::to_string(rows) + " rows");
            }
    auto s = piece_step(32u, 2u, 256u, 14336u, 0u);
    check(at::piece_mme_plan(s).valid(), "piece: covered");
    s.share = 16u;
    check(!at::piece_mme_plan(s).valid(), "piece: a share that is not the whole piece");
    check(!at::piece_mme_plan(piece_step(32u, 2u, 24u, 14336u, 0u)).valid(), "piece: rows that are not blocks of 16");
    check(!at::piece_mme_plan(piece_step(32u, 2u, 512u, 14336u, 0u)).valid(), "piece: more rows than their sums' scratch");
    check(!at::piece_mme_plan(piece_step(2u, 1u, 64u, 14336u, 0u)).valid(), "piece: heads that make no quad");
    s = piece_step(32u, 2u, 256u, 14336u, 0u), s.sram_bytes = 1u << 20u;
    check(!at::piece_mme_plan(s).valid(), "piece: 1 MiB of scratch");
}

// 4 bit pages change what the gather reads, and nothing else.
void check_pages() {
    const auto              s = step(32u, 2u, {5000u, 300u});
    const at::GroupedMmePlan p = at::grouped_mme_plan(s);
    at::GroupedMmeTemplates t;
    std::string             err;
    at::GroupedMmeBuffers   b = buffers();
    if (!p.valid() || !at::grouped_mme_templates(p, t, err)) return check(false, "pages: no plan");
    const auto rows = at::grouped_mme_ops(p, s, b, t)[0];
    b.pages         = true;
    const auto pages = at::grouped_mme_ops(p, s, b, t)[0];
    uint32_t   seen  = 0u;
    check(rows.size() == pages.size(), "pages: the same launches");
    for (size_t i = 0u; i < std::min(rows.size(), pages.size()); ++i) {
        const auto &a = rows[i].tpc, &c = pages[i].tpc;
        check(a.srfs == c.srfs && a.tensors.size() == c.tensors.size(), "pages: the same scalars");
        const bool gather = !c.srfs.empty() && c.tensors.size() == 9u && c.srfs[0] == 0u;
        for (size_t k = gather ? 2u : 0u; k < a.tensors.size(); ++k) {
            check(std::memcmp(&a.tensors[k], &c.tensors[k], sizeof(a.tensors[k])) == 0, "pages: a tensor beside the rows moved");
        }
        if (!gather) continue;
        const auto& page = c.tensors[0];
        check((page.tensor_config & 0xFu) == ge::kTpcDtUint8 && page.dim_0_size == 256u && page.dim_1_size == 34u &&
                  page.dim_2_size == 1u && page.dim_3_size == 2u * b.blocks && page.base_addr_low == a.tensors[0].base_addr_low,
              "pages: a page of 34 lines a block and key head");
        ++seen;
    }
    check(seen == 2u * p.waves, "pages: two gathers a wave");
}

// merge_lines: the merges' launches change and nothing else; each unit starts and ends once, every visited unit has items,
// no launch overlaps one it may run beside; a step with a free row or another count of heads keeps the other merge.
void check_merge_lines() {
    const std::vector<std::vector<uint32_t>> steps = {std::vector<uint32_t>(16u, 1024u), std::vector<uint32_t>(256u, 2048u),
                                                      std::vector<uint32_t>(256u, 20000u), {5000u, 100u, 2049u}};
    for (const auto& keys : steps) {
        auto s  = step(32u, 2u, keys);
        s.share = keys.size() % 16u == 0u ? 16u : 1u;
        const auto old_plan = at::grouped_mme_plan(s);
        s.merge_lines       = true;
        const auto              p = at::grouped_mme_plan(s);
        at::GroupedMmeTemplates t;
        std::string             err;
        const auto              b    = buffers();
        const std::string       cell = "merge by lines, " + std::to_string(keys.size()) + " rows: ";
        if (!p.lines || !at::grouped_mme_templates(p, t, err)) return check(false, cell + "no plan");
        check(p.waves == old_plan.waves && p.tile_keys == old_plan.tile_keys && !old_plan.lines && p.item_rows == old_plan.item_rows, cell + "the same tiles");
        std::vector<int32_t> state(p.units, 0);  // 0 not begun, 1 running, 2 done
        uint32_t             w = 0u, seen = 0u;
        for (const auto& ops : at::grouped_mme_ops(p, s, b, t)) {
            check(races(ops, b) == 0u && inside_sram(ops, b, p.sram_bytes), cell + "no race, inside the scratch");
            for (const auto& op : ops) {
                if (op.tpc.srfs.size() != 7u || op.tpc.srfs[0] != 2u) continue;
                for (uint32_t u = op.tpc.srfs[2]; u < op.tpc.srfs[2] + op.tpc.grid_size[1]; ++u, ++seen) {
                    const int32_t* e = &p.unit_rows[4u * (w * p.units + u)];
                    check(e[1] > 0 && state[u] == ((e[3] & 1) != 0 ? 0 : 1), cell + "a unit begins once and has items");
                    state[u] = (e[3] & 2) != 0 ? 2 : 1;
                }
                ++w;
            }
        }
        uint32_t with_items = 0u;
        for (size_t i = 1u; i < p.unit_rows.size(); i += 4u) with_items += p.unit_rows[i] > 0 ? 1u : 0u;
        check(w == p.waves && seen == with_items, cell + "every wave, every unit with items");
        check(std::all_of(state.begin(), state.end(), [](int32_t x) { return x == 2; }), cell + "every unit ends");
    }
    for (auto s : {step(32u, 2u, {500u, 0u}), step(8u, 1u, {500u})}) {
        s.merge_lines = true;
        check(at::grouped_mme_plan(s).valid() && !at::grouped_mme_plan(s).lines, "a free row or 8 heads: the other merge");
    }
}

int main() {
    check_pages();
    check_plan("1 card, 1 chat, 14K", step(32u, 2u, {14336u}));
    check_plan("1 card, 1 chat, 128K", step(32u, 2u, {131072u}));
    check_plan("1 card, 8 chats of different lengths", step(32u, 2u, {1u, 128u, 129u, 0u, 9000u, 14336u, 2047u, 40000u}));
    check_plan("4 cards, 4 chats", step(8u, 1u, {5000u, 14336u, 300u, 131072u}));
    check_plan("8 cards, 2 chats", step(4u, 1u, {3000u, 2999u}));
    check_plan("small scratch", step(32u, 2u, {14336u, 700u}, 18ull << 20u));
    check_planted();
    check_refusals();
    check_window();
    check_choice();
    check_bench();
    check_window_tile();
    check_merge_spread();
    check_merge_lines();
    check_pieces();
    std::printf("core_grouped_mme_attn: %d failures\n", g_failures);
    return g_failures == 0 ? 0 : 1;
}
