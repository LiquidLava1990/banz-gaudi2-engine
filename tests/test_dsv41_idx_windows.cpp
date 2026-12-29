// BANZ_DSV41_IDX_RUNS (banz/core/key_search/idx_windows_launch.hpp, run_windows.hpp, the hook in mme_indexer.hpp
// run_plan and slot_launch.hpp): a step with rows of several chats scored by matrix
// windows of one chat plus slow ranges. Shown on the host:
//  1. tensors move by exact row strides; a window or range of the whole step changes nothing (byte equal);
//  2. the chain of a moved window touches no address outside its rows, and a whole step window builds today's ops;
//  3. picks equal: the windows (matrix reference) plus the slow ranges (slow score reference) give the slow score's
//     scores bit for bit on every row, for writers before, after and on both sides of the prompt rows, two prompts in
//     one piece, 24 chats (more runs than windows), keys of every chat spread over many pool ranges, index heads over
//     1, 2, 4 and 8 cards; candidate layers on the dense path equal each chat scored alone; two controls fail;
//  4. the bound of one layer's launches for 16 and 24 chats, known before boot, and the real chain op counts;
//  5. the hooks: guarded by the switch, off leaves every call as before.
#include "banz/core/key_search/idx_cand_dense.hpp"
#include "banz/core/key_search/idx_runs.hpp"
#include "banz/core/key_search/idx_windows_launch.hpp"
#include "banz/core/key_search/mme_indexer.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace {

namespace ks  = banz::core::key_search;
namespace ref = banz::core::key_search::mme_indexer_ref;
namespace cd  = banz::core::key_search::cand_dense;
using banz::core::key_search::MmeIndexerLayerPlan;

int g_checks = 0, g_fails = 0;
void check(bool ok, const std::string& what) {
    ++g_checks;
    if (ok) return;
    ++g_fails;
    std::printf("FAIL %s\n", what.c_str());
}

uint64_t va_of(const ::ge::BlockTpcTensor& t) {
    return (uint64_t(t.base_addr_high) << 32u) | t.base_addr_low;
}

bool same_tensor(const ::ge::BlockTpcTensor& a, const ::ge::BlockTpcTensor& b) {
    return std::memcmp(&a, &b, sizeof(a)) == 0;
}

// ---- 1. moves ----

MmeIndexerLayerPlan step_plan(uint32_t rows, uint32_t heads) {
    MmeIndexerLayerPlan lp{};
    lp.layer_idx   = 2;
    lp.rows        = rows;
    lp.heads_local = heads;
    lp.full_slots  = 1024u;
    lp.q_va        = 0x200000000ULL;
    lp.scores_va   = 0x210000000ULL;
    lp.w_t         = ::ge::make_tpc_tensor_2d(0x201000000ULL, ::ge::kTpcDtBf16, heads, rows);
    lp.positions_t = ::ge::make_tpc_tensor_2d(0x202000000ULL, ::ge::kTpcDtInt32, rows, 1u);
    lp.bt_t        = ::ge::make_tpc_tensor_2d(0x203000000ULL, ::ge::kTpcDtInt32, 64u, rows);
    lp.keys_t      = ::ge::make_tpc_tensor_2d(0x204000000ULL, ::ge::kTpcDtBf16, 128u, 64u);
    lp.cand_t      = ::ge::make_tpc_tensor_2d(0x205000000ULL, ::ge::kTpcDtInt32, 64u, rows);
    return lp;
}

bool same_plan(const MmeIndexerLayerPlan& a, const MmeIndexerLayerPlan& b) {
    return a.layer_idx == b.layer_idx && a.rows == b.rows && a.heads_local == b.heads_local &&
           a.full_slots == b.full_slots && a.ratio == b.ratio && a.use_cand == b.use_cand &&
           a.w_scale_bits == b.w_scale_bits && a.q_va == b.q_va && a.scores_va == b.scores_va &&
           same_tensor(a.w_t, b.w_t) && same_tensor(a.positions_t, b.positions_t) && same_tensor(a.bt_t, b.bt_t) &&
           same_tensor(a.keys_t, b.keys_t) && same_tensor(a.cand_t, b.cand_t);
}

void test_moves() {
    const MmeIndexerLayerPlan lp = step_plan(2048u, 8u);
    MmeIndexerLayerPlan       w{};
    check(ks::window_layer(lp, 1024u, 512u, 256u, w), "window of 256 rows at row 512 moves");
    check(w.q_va == lp.q_va + 512ULL * 8u * 128u * 2u && w.scores_va == lp.scores_va + 512ULL * 1024u * 2u,
          "q and scores move by heads x 128 x 2 and s_act x 2 bytes a row");
    check(va_of(w.w_t) == va_of(lp.w_t) + 512u * 8u * 2u && va_of(w.positions_t) == va_of(lp.positions_t) + 512u * 4u &&
              va_of(w.bt_t) == va_of(lp.bt_t) + 512u * 64u * 4u && va_of(w.cand_t) == va_of(lp.cand_t) + 512u * 64u * 4u,
          "w, positions, block tables and candidates move by their own row strides");
    check(w.rows == 256u && w.w_t.dim_1_size == 256u && w.positions_t.dim_0_size == 256u && w.bt_t.dim_1_size == 256u &&
              same_tensor(w.keys_t, lp.keys_t),
          "the window holds its rows, the key pool stays");
    MmeIndexerLayerPlan whole{};
    check(ks::window_layer(lp, 1024u, 0u, 2048u, whole) && same_plan(whole, lp),
          "a window of the whole step is the step's plan byte for byte");
    check(!ks::window_layer(lp, 1024u, 1920u, 256u, w), "a window past the plan is refused");
    MmeIndexerLayerPlan shared = lp;
    shared.bt_t = ::ge::make_tpc_tensor_2d(0x203000000ULL, ::ge::kTpcDtInt32, 64u, 1u);
    check(ks::window_layer(shared, 1024u, 512u, 256u, w) && same_tensor(w.bt_t, shared.bt_t),
          "a block table of one row is shared by all rows and stays");
    shared.bt_t.dim_1_size = 7u;
    check(!ks::window_layer(shared, 1024u, 512u, 256u, w), "a block table of another row count is refused");
}

std::vector<::ge::BlockTpcTensor> score_op_tensors(uint32_t rows) {
    ::ge::BlockTpcTensor q = ::ge::make_tpc_tensor_2d(0x300000000ULL, ::ge::kTpcDtBf16, 128u, 4u);
    q.dim_2_size   = rows;
    q.dim_2_stride = 128u * 4u;
    return {q, ::ge::make_tpc_tensor_2d(0x301000000ULL, ::ge::kTpcDtBf16, 4u, rows),
            ::ge::make_tpc_tensor_2d(0x302000000ULL, ::ge::kTpcDtInt32, rows, 1u),
            ::ge::make_tpc_tensor_2d(0x303000000ULL, ::ge::kTpcDtInt32, 32u, rows),
            ::ge::make_tpc_tensor_2d(0x304000000ULL, ::ge::kTpcDtBf16, 128u, 64u),
            ::ge::make_tpc_tensor_2d(0x305000000ULL, ::ge::kTpcDtInt32, 48u, rows),
            ::ge::make_tpc_tensor_2d(0x306000000ULL, ::ge::kTpcDtBf16, 640u, rows)};
}

void test_score_op_moves() {
    const auto base = score_op_tensors(512u);
    auto       ts   = base;
    check(ks::move_score_rows(ts, 512u, 18u, 6u), "slow range of 6 rows at row 18 moves");
    const uint64_t want[7] = {18u * 4u * 128u * 2u, 18u * 4u * 2u, 18u * 4u, 18u * 32u * 4u, 0u, 18u * 48u * 4u,
                              18u * 640u * 2u};
    bool moved = true;
    for (size_t i = 0u; i < 7u; ++i) moved = moved && va_of(ts[i]) == va_of(base[i]) + want[i];
    check(moved, "every per-row tensor of the score op moves by its row stride, the key pool stays");
    check(ts[0].dim_2_size == 6u && ts[1].dim_1_size == 6u && ts[2].dim_0_size == 6u && ts[6].dim_1_size == 6u,
          "the range holds its rows");
    auto whole = base;
    check(ks::move_score_rows(whole, 512u, 0u, 512u) &&
              std::equal(whole.begin(), whole.end(), base.begin(), same_tensor),
          "a range of the whole step is the op's tensors byte for byte");
    auto bad = base;
    bad[6].dim_1_size = 511u;
    check(!ks::move_score_rows(bad, 512u, 18u, 6u) && same_tensor(bad[0], base[0]),
          "a tensor of another row count refuses the move and leaves the op unchanged");
}

// ---- 2. chains of moved windows ----

constexpr uint64_t kSramBase = 0x00007FFC00000000ULL;

struct ChainRig {
    banz::core::key_search::MmeIndexerCache     cache{};
    banz::core::key_search::MmeIndexerPlanIndex pi{};
    bool                             ok = false;
    ChainRig() {
        cache.sram    = banz::core::key_search::MmeIndexerSramPlan::build(kSramBase, 47ULL << 20u, 2048u, 1024u, false);
        cache.kg_va   = 0x100010000ULL;
        cache.red_va  = 0x100020000ULL;
        pi.r_tile     = 256u;
        pi.s_tile_cap = 256u;
        std::string err;
        ok = cache.sram.ready && pi.tmpls.compile_all(256u * 8u, false, &err);
    }
    std::vector<::ge::ChainOpSpec> ops(const MmeIndexerLayerPlan& lp, uint32_t s_act) const {
        std::vector<uint32_t> reach(lp.rows / pi.r_tile, s_act);
        const auto args = cache.layer_chain_args(pi, lp, s_act, s_act, 0u, 0u, lp.scores_va, reach);
        std::vector<::ge::ChainOpSpec> out;
        std::string err;
        if (!banz::core::key_search::build_mme_indexer_chain_ops(args, out, nullptr, &err)) out.clear();
        return out;
    }
};

bool same_op(const ::ge::ChainOpSpec& a, const ::ge::ChainOpSpec& b) {
    bool same = a.engine_group == b.engine_group && a.flags == b.flags && a.signal_sob_slot == b.signal_sob_slot &&
                a.wait_sob_mask == b.wait_sob_mask && a.mme_addr_a == b.mme_addr_a && a.mme_addr_b == b.mme_addr_b &&
                a.mme_addr_c == b.mme_addr_c && a.tpc.srfs == b.tpc.srfs &&
                a.tpc.tensors.size() == b.tpc.tensors.size();
    for (size_t i = 0u; same && i < a.tpc.tensors.size(); ++i) same = same_tensor(a.tpc.tensors[i], b.tpc.tensors[i]);
    for (size_t i = 0u; same && i < 3u; ++i) same = a.tpc.grid_size[i] == b.tpc.grid_size[i];
    return same;
}

// The bytes a tensor reaches from its base: one element plus every dimension's last step.
uint64_t reach_end(const ::ge::BlockTpcTensor& t) {
    const uint32_t sz[5] = {t.dim_0_size, t.dim_1_size, t.dim_2_size, t.dim_3_size, t.dim_4_size};
    const uint32_t st[5] = {t.dim_0_stride, t.dim_1_stride, t.dim_2_stride, t.dim_3_stride, t.dim_4_stride};
    uint64_t last = 0u;
    for (int i = 0; i < 5; ++i) last += uint64_t(sz[i] == 0u ? 0u : sz[i] - 1u) * st[i];
    return va_of(t) + (last + 1u) * ks::tpc_elem_bytes(t.tensor_config);
}

struct Buf {
    uint64_t base, row_bytes;
};

// Every op address that falls in one of the step's per-row buffers stays inside rows [r0, r0 + rows) of it.
bool ops_inside(const std::vector<::ge::ChainOpSpec>& ops, const std::vector<Buf>& bufs, uint32_t plan_rows,
                uint32_t r0, uint32_t rows, uint64_t m_bytes) {
    const auto inside = [&](uint64_t lo, uint64_t hi) {
        for (const Buf& b : bufs) {
            if (lo < b.base || lo >= b.base + plan_rows * b.row_bytes) continue;
            return lo >= b.base + r0 * b.row_bytes && hi <= b.base + (r0 + rows) * b.row_bytes;
        }
        return true;
    };
    for (const auto& op : ops) {
        if (op.engine_group == ::ge::kScalGroupMme && !inside(op.mme_addr_a, op.mme_addr_a + m_bytes)) return false;
        for (const auto& t : op.tpc.tensors) {
            if (!inside(va_of(t), reach_end(t))) return false;
        }
    }
    return true;
}

void test_chain_inside() {
    ChainRig rig;
    check(rig.ok, "templates and SRAM plan for the chain test");
    const MmeIndexerLayerPlan lp = step_plan(2048u, 8u);
    const uint32_t            s_act = 1024u;
    const std::vector<Buf>    bufs  = {{lp.q_va, 8u * 128u * 2u},      {va_of(lp.w_t), 8u * 2u},
                                       {va_of(lp.positions_t), 4u},    {va_of(lp.bt_t), 64u * 4u},
                                       {va_of(lp.cand_t), 64u * 4u},   {lp.scores_va, uint64_t(s_act) * 2u}};
    for (const auto& [r0, rows] : {std::pair{512u, 256u}, std::pair{256u, 1536u}, std::pair{1792u, 256u}}) {
        MmeIndexerLayerPlan w{};
        const bool moved = ks::window_layer(lp, s_act, r0, rows, w);
        const auto ops   = moved ? rig.ops(w, s_act) : std::vector<::ge::ChainOpSpec>{};
        check(!ops.empty() && ops_inside(ops, bufs, 2048u, r0, rows, 256ULL * 8u * 128u * 2u),
              "window at row " + std::to_string(r0) + " of " + std::to_string(rows) + " rows: every address inside");
    }
    MmeIndexerLayerPlan whole{};
    ks::window_layer(lp, s_act, 0u, 2048u, whole);
    const auto a = rig.ops(lp, s_act), b = rig.ops(whole, s_act);
    check(!a.empty() && a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin(), same_op),
          "a window of the whole step builds today's chain op for op");
    const std::vector<Buf> wrong = {{lp.scores_va, uint64_t(s_act) * 2u}};
    check(!ops_inside(a, wrong, 2048u, 512u, 256u, 0u), "control: the whole step's chain is outside one window");
}

// ---- 3. picks equal on the references ----

constexpr uint32_t kHeads = 8u, kB = 16u, kMB = 16u, kS = 256u, kRows = 512u, kTile = 128u, kChats = 24u;
constexpr float    kWScale = 1.0f / 32.0f;

struct Step {
    std::vector<int32_t> slots, pos;
};

void add_run(Step& s, int32_t slot, uint32_t rows, int32_t p0) {
    for (uint32_t i = 0u; i < rows; ++i) {
        s.slots.push_back(slot);
        s.pos.push_back(p0 < 0 ? -1 : p0 + static_cast<int32_t>(i));
    }
}

Step padded(Step s) {
    add_run(s, 0, kRows - static_cast<uint32_t>(s.pos.size()), -1);
    return s;
}

struct Data {
    std::vector<uint16_t> q, w, keys;  // q [R, H, 128], w [R, H], keys [N, B, 128]
    std::vector<int32_t>  bt;          // [R, MB]: each row its own chat's table
};

// Every chat's logical block lb in pool block lb * kChats + chat: each chat's keys in kMB separate pool ranges.
Data make_data(const Step& s, uint32_t seed) {
    std::mt19937                    g(seed);
    std::normal_distribution<float> n(0.0f, 1.0f);
    Data d;
    d.q.resize(size_t(kRows) * kHeads * 128u);
    d.w.resize(size_t(kRows) * kHeads);
    d.keys.resize(size_t(kMB) * kChats * kB * 128u);
    for (auto* v : {&d.q, &d.w, &d.keys})
        for (auto& x : *v) x = ref::f32_to_bf16_rhne(n(g));
    for (uint32_t r = 0u; r < kRows; ++r)
        for (uint32_t lb = 0u; lb < kMB; ++lb) d.bt.push_back(int32_t(lb * kChats + uint32_t(s.slots[r])));
    return d;
}

// One card's heads [h0, h0 + hl) of q and w, as that card holds them.
Data rank_part(const Data& d, uint32_t h0, uint32_t hl) {
    Data p = d;
    p.q.assign(size_t(kRows) * hl * 128u, 0u);
    p.w.assign(size_t(kRows) * hl, 0u);
    for (uint32_t r = 0u; r < kRows; ++r) {
        std::memcpy(&p.q[size_t(r) * hl * 128u], &d.q[(size_t(r) * kHeads + h0) * 128u], size_t(hl) * 128u * 2u);
        std::memcpy(&p.w[size_t(r) * hl], &d.w[size_t(r) * kHeads + h0], size_t(hl) * 2u);
    }
    return p;
}

// The slow score of rows [r0, r0 + rows) (pointers moved there, as move_score_rows moves the op).
void slow_rows(const Data& p, const Step& s, uint32_t hl, uint32_t r0, uint32_t rows, std::vector<uint16_t>& out) {
    ref::idx_score_bf16_cpu_ref(&p.q[size_t(r0) * hl * 128u], &p.w[size_t(r0) * hl], &s.pos[r0], &p.bt[size_t(r0) * kMB],
                                p.keys.data(), nullptr, &out[size_t(r0) * kS], rows, hl, kS, kB, kMB, 0u, 4u, false,
                                kWScale);
}

// A matrix window (pointers moved by window_layer's strides, block table row 0 of the window).
void window_rows(const Data& p, const Step& s, uint32_t hl, const ks::RowWindow& w, std::vector<uint16_t>& out) {
    ref::mme_indexer_bf16_cpu_ref(&p.q[size_t(w.r0) * hl * 128u], &p.w[size_t(w.r0) * hl], &s.pos[w.r0],
                                  &p.bt[size_t(w.r0) * kMB], p.keys.data(), nullptr, &out[size_t(w.r0) * kS], w.rows,
                                  hl, kS, kB, kMB * kChats, kMB, 0u, 4u, false, kWScale, kTile, kTile, 0u);
}

// Values differing between the slow score of the whole step and windows plus slow ranges, summed over the cards.
size_t split_diff(const Step& s, const Data& d, const std::vector<ks::RowWindow>& wins,
                  const std::vector<ks::RowRun>& slow, uint32_t world) {
    size_t         bad = 0u;
    const uint32_t hl  = kHeads / world;
    for (uint32_t rank = 0u; rank < world; ++rank) {
        const Data            p = rank_part(d, rank * hl, hl);
        std::vector<uint16_t> want(size_t(kRows) * kS, 0x7FC1u), got(want);
        slow_rows(p, s, hl, 0u, kRows, want);
        for (const auto& w : wins) window_rows(p, s, hl, w, got);
        for (const auto& r : slow) slow_rows(p, s, hl, r.r0, r.rows, got);
        for (size_t i = 0u; i < want.size(); ++i) bad += want[i] != got[i] ? 1u : 0u;
    }
    return bad;
}

std::vector<std::pair<const char*, Step>> cases() {
    Step before, after, both, two, many;
    for (int32_t c = 1; c <= 3; ++c) add_run(before, c, 6u, 900 - 100 * c);
    add_run(before, 0, 494u, 300);
    add_run(after, 0, 300u, 0);
    add_run(after, 1, 6u, 900);
    add_run(after, 2, 6u, 800);
    add_run(both, 1, 6u, 950);
    add_run(both, 0, 260u, 500);
    add_run(both, 2, 6u, 700);
    add_run(two, 4, 200u, 700);
    add_run(two, 5, 300u, 0);
    add_run(two, 6, 6u, 990);
    for (int32_t c = 0; c < 23; ++c) add_run(many, c, 6u, 600 + 15 * c);
    add_run(many, 23, 374u, 100);
    return {{"writers before the prompt", padded(before)}, {"writers after the prompt", padded(after)},
            {"writers on both sides", padded(both)},       {"two prompts and a writer", padded(two)},
            {"24 chats, more runs than windows", padded(many)}};
}

void test_picks_equal() {
    uint32_t seed = 7u;
    for (const auto& [name, s] : cases()) {
        const auto plan = ks::plan_windows(s.slots.data(), s.slots.size(), s.pos.data(), s.pos.size(), kRows, kTile,
                                           kRows);
        const auto runs = ks::split_runs(s.slots.data(), s.slots.size(), s.pos.data(), s.pos.size(), kRows);
        check(plan.ok && ks::plan_sound(plan, runs, kTile, kRows), std::string(name) + ": plan ok and sound");
        const Data d = make_data(s, seed++);
        for (uint32_t world : {1u, 2u, 4u, 8u}) {
            const size_t bad = split_diff(s, d, plan.windows, plan.slow, world);
            std::printf("%s, heads over %u cards: %zu values differ (windows %zu, slow ranges %zu)\n", name, world,
                        bad, plan.windows.size(), plan.slow.size());
            check(bad == 0u, std::string(name) + ": windows plus slow ranges equal the slow score, " +
                                 std::to_string(world) + " cards");
        }
    }
}

void test_controls() {
    const Step s    = cases()[3].second;  // two prompts: slot 4 rows 0..199, slot 5 rows 200..499
    const Data d    = make_data(s, 99u);
    const auto plan = ks::plan_windows(s.slots.data(), s.slots.size(), s.pos.data(), s.pos.size(), kRows, kTile, kRows);
    std::vector<ks::RowWindow> cross = {{128u, 128u, 4}, {0u, 128u, 4}, {256u, 128u, 5}, {372u, 128u, 5}};
    check(split_diff(s, d, cross, plan.slow, 2u) > 0u, "control: a window across two chats changes scores");
    auto stale = plan.windows;
    stale.pop_back();
    check(split_diff(s, d, stale, plan.slow, 1u) > 0u, "control: a run's last tile left out changes scores");
}

// Candidate layers (ratio 1) on the dense path: each window's dense matrix score gathered by its own rows' lists
// equals each chat scored alone the same way; the slow ranges are the slow score itself.
constexpr uint32_t kMC = 32u, kCS = 8u * kMC, kSd = 640u, kCB = 64u, kCMB = 10u;

struct CandData {
    std::vector<uint16_t> q, w, keys;
    std::vector<int32_t>  bt, cand;
};

CandData make_cand(const Step& s) {
    std::mt19937                    g(31u);
    std::normal_distribution<float> n(0.0f, 1.0f);
    CandData d;
    d.q.resize(size_t(kRows) * 2u * 128u);
    d.w.resize(size_t(kRows) * 2u);
    d.keys.resize(size_t(kCMB) * 8u * kCB * 128u);
    for (auto* v : {&d.q, &d.w, &d.keys})
        for (auto& x : *v) x = ref::f32_to_bf16_rhne(n(g));
    for (uint32_t r = 0u; r < kRows; ++r) {
        for (uint32_t lb = 0u; lb < kCMB; ++lb) d.bt.push_back(int32_t(lb * 8u + uint32_t(s.slots[r])));
        const uint32_t nb = s.pos[r] < 0 ? 1u : (uint32_t(s.pos[r]) + 8u) / 8u;
        for (uint32_t c = 0u; c < kMC; ++c) d.cand.push_back(c < nb ? int32_t((c * 7u + r) % nb) : -1);
        std::sort(d.cand.end() - kMC, d.cand.end() - kMC + std::min(kMC, nb));
    }
    return d;
}

void dense_rows(const CandData& d, const Step& s, uint32_t r0, uint32_t rows, std::vector<uint16_t>& out) {
    std::vector<uint16_t> dense(size_t(rows) * kSd, 0u);
    ref::mme_indexer_bf16_cpu_ref(&d.q[size_t(r0) * 256u], &d.w[size_t(r0) * 2u], &s.pos[r0], &d.bt[size_t(r0) * kCMB],
                                  d.keys.data(), nullptr, dense.data(), rows, 2u, kSd, kCB, kCMB * 8u, kCMB, 0u, 1u,
                                  false, kWScale, rows < kTile ? rows : kTile, 128u, 0u);
    const cd::GatherShape sh{rows, kCS, kSd, kMC, kCB, kCMB, 1u};
    cd::gather_ref(dense.data(), &s.pos[r0], &d.cand[size_t(r0) * kMC], &out[size_t(r0) * kCS], sh);
}

void test_cand_dense() {
    Step s;
    add_run(s, 1, 6u, 600);
    add_run(s, 0, 300u, 200);
    add_run(s, 2, 6u, 500);
    s = padded(s);
    const CandData d    = make_cand(s);
    const auto     plan = ks::plan_windows(s.slots.data(), s.slots.size(), s.pos.data(), s.pos.size(), kRows, kTile,
                                           kRows);
    std::vector<uint16_t> alone(size_t(kRows) * kCS, 0x7FC1u), got(alone), slow(alone);
    for (uint32_t r = 0u; r < kRows; ++r) dense_rows(d, s, r, 1u, alone);
    for (const auto& w : plan.windows) dense_rows(d, s, w.r0, w.rows, got);
    ref::idx_score_bf16_cpu_ref(d.q.data(), d.w.data(), s.pos.data(), d.bt.data(), d.keys.data(), d.cand.data(),
                                slow.data(), kRows, 2u, kCS, kCB, kCMB, kMC, 1u, true, kWScale);
    size_t bad = 0u, info = 0u;
    for (const auto& r : plan.slow) std::copy_n(&slow[size_t(r.r0) * kCS], size_t(r.rows) * kCS, &got[size_t(r.r0) * kCS]);
    for (const auto& r : plan.slow) std::copy_n(&slow[size_t(r.r0) * kCS], size_t(r.rows) * kCS, &alone[size_t(r.r0) * kCS]);
    for (size_t i = 0u; i < got.size(); ++i) bad += got[i] != alone[i] ? 1u : 0u;
    for (size_t i = 0u; i < got.size(); ++i) info += got[i] != slow[i] ? 1u : 0u;
    std::printf("candidate dense windows: %zu values differ from each chat alone; %zu of %zu from the slow score "
                "(matrix rounding of the dense path, as test_dsv41_idx_cand_dense prints; info)\n",
                bad, info, got.size());
    check(plan.ok && plan.windows.size() == 2u && bad == 0u, "candidate dense windows equal each chat alone");
}

// ---- 4. bound before boot ----

void test_bound() {
    for (const auto& [rows, tile, chats] : {std::tuple{2048u, 256u, 16u}, std::tuple{2048u, 256u, 24u},
                                            std::tuple{2048u, 128u, 16u}, std::tuple{2048u, 128u, 24u}}) {
        const ks::WindowBound b = ks::window_bound(rows, tile, chats);
        std::printf("bound %u rows, tile %u, %u chats: at most %u windows, %u row tiles (today %u), %u slow ranges, "
                    "%llu extra card bytes a layer\n", rows, tile, chats, b.windows, b.tiles, b.today_tiles,
                    b.slow_ranges, static_cast<unsigned long long>(b.extra_hbm_bytes));
        check(b.tiles <= 2u * b.today_tiles && b.extra_hbm_bytes == 0u, "bound: at most twice today's tiles, no HBM");
    }
    ChainRig        rig;
    Step            s;
    for (int32_t c = 0; c < 7; ++c) add_run(s, c, 257u, 0);
    for (int32_t c = 7; c < 24; ++c) add_run(s, c, 14u, 3000);
    add_run(s, 0, 2048u - static_cast<uint32_t>(s.pos.size()), -1);
    const auto plan = ks::plan_windows(s.slots.data(), s.slots.size(), s.pos.data(), s.pos.size(), 2037u, 256u, 2048u);
    const MmeIndexerLayerPlan lp = step_plan(2048u, 8u);
    size_t today = rig.ops(lp, 4096u).size(), windows = 0u;
    for (const auto& w : plan.windows) {
        MmeIndexerLayerPlan wl{};
        windows += ks::window_layer(lp, 4096u, w.r0, w.rows, wl) ? rig.ops(wl, 4096u).size() : 100000u;
    }
    const ks::WindowBound b = ks::window_bound(2048u, 256u, 24u);
    std::printf("24 chats, 7 runs of 257 rows and 17 writers, s_act 4096 (16 key tiles): today's chain %zu ops (bound "
                "%llu), windows %zu ops in %zu chains (bound %llu), slow ranges %zu\n", today,
                static_cast<unsigned long long>(b.today_ops(16u)), windows, plan.windows.size(),
                static_cast<unsigned long long>(b.chain_ops(16u)), plan.slow.size());
    check(plan.ok && today == b.today_ops(16u) && windows <= b.chain_ops(16u),
          "24 chats: the windows' ops stay within the bound known before boot (a key gather a chain and key tile)");
}

// ---- 5. hooks ----

std::string read_source(const std::string& rel) {
    std::ifstream     src(std::string(BANZ_SOURCE_DIR) + "/" + rel);
    std::stringstream ss;
    ss << src.rdbuf();
    return ss.str();
}

void test_hooks() {
    const std::string idx = read_source("engine/include/banz/core/key_search/mme_indexer.hpp");
    const std::string ses = read_source("engine/include/banz/core/key_search/slot_launch.hpp");
    const size_t      at  = idx.find("bool run_plan(");
    const std::string plan = at == std::string::npos ? std::string() : idx.substr(at, idx.find("\n    }\n", at) - at);
    const size_t      hook = plan.find("if (slow_out != nullptr && idx_runs::on() &&");
    check(hook != std::string::npos && hook < plan.find("rows of several chats"),
          "the hook sits at the several chats refusal, guarded by the switch and the caller's out value");
    check(idx.find("rank, err, async_launch, path_chats, s_act == eff_s_act ? slow_out : nullptr);") != std::string::npos,
          "run_layer hands the out value only when the score rows have the requested slots");
    check(idx.find("rank, &werr, async_launch, 0u, nullptr);") != std::string::npos,
          "a window runs run_plan without counting and without nesting windows");
    check(ses.find("r.rank, &why, ask.async, &slow)) {") != std::string::npos &&
              ses.find("part.range_r0   = s.r0;\n            part.range_rows = s.rows;\n            if (!launch(lo, part, err)) return false;") !=
                  std::string::npos,
          "the launch takes the slow ranges and scores each on the slow score alone");
    check(ses.find("SlotAsk part{0u, ask.s_act, lo.rows, ask.async};") != std::string::npos &&
              ses.find("(uint64_t(ask.range_rows) << 20u)") != std::string::npos &&
              ses.find("range_rows : idx_rows::launch_rows(") == std::string::npos,
          "a slow range launches with the bucket's rows as real rows (no real rows cut, no first cut line), its "
          "rows and start in its own key; the real rows switch's hook lines stay as they were");
    check(ses.find("if (ask.range_rows != 0u) {\n            key = ActiveIdxCache::mix(") != std::string::npos &&
              ses.find("!move_score_rows(params.tensors, lo.rows, ask.range_r0, ask.range_rows)") !=
                  std::string::npos,
          "a slow range has its own launch key and its tensors moved; no range keeps today's key and op");
    const size_t fall = ses.find("say_range_fallback(op.op_name, ask.range_r0, ask.range_rows);");
    check(fall != std::string::npos &&
              ses.find("return whole = true;", fall) == ses.find('\n', fall) + 13u &&
              ses.find("if (whole) return launch(lo, plain(ask), err);") != std::string::npos &&
              ses.find("cannot move\";") == std::string::npos,
          "a range that cannot move takes today's slow score for the whole step, never an error");
    check(ses.find("if (range_fallbacks() != falls) break;") != std::string::npos,
          "after a whole step fallback no further range of the op is launched");
    check(!banz::core::key_search::idx_runs::on(), "BANZ_DSV41_IDX_RUNS unset: off");
}

// A range whose tensors cannot move: the op is left as it was (the whole step launch uses it unmoved) and the
// thread's fallback count rises, which ends the launch's range loop.
void test_range_fallback() {
    auto       ts   = score_op_tensors(512u);
    const auto base = ts;
    ts[0].dim_2_size = 300u;
    const uint64_t before = ks::range_fallbacks();
    const bool     moved  = ks::move_score_rows(ts, 512u, 18u, 6u);
    if (!moved) ks::say_range_fallback("idx_score", 18u, 6u);
    check(!moved && va_of(ts[1]) == va_of(base[1]) && ts[6].dim_1_size == 512u,
          "fallback: an op that cannot move stays whole (today's slow score for the whole step)");
    check(ks::range_fallbacks() == before + 1u, "fallback: counted on this thread");
}

}  // namespace

int main() {
    test_moves();
    test_score_op_moves();
    test_chain_inside();
    test_picks_equal();
    test_controls();
    test_cand_dense();
    test_bound();
    test_hooks();
    test_range_fallback();
    std::printf("dsv41_idx_windows: %d checks, %d failed\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
