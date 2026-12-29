// CPU unit test: one expert job program for every model (banz/core/experts/job_program.hpp).
//
// Its callers must give, launch for launch, what the code it replaced gave (frozen at ca4ef45 in
// core_job_program_frozen.hpp):
//   1. the many row expert loop's single tile path (DeepSeek): up and down tiles, hot (resident) experts, replica slots,
//      banks there or not, FP8 and BF16, overlap on and off, sub ranges of the runs, at 1, 2, 4 and 8 cards: every
//      unpack job (list, index, source, bank place, pipe step, bank) and every matrix job (template, A, B, C, step, bank)
//      in the same order;
//   2. the grouped matrix decode builder (Qwen4 4 card decode step, GLM): today's op loop (switch off) and the job
//      program (BANZ_CORE_EXPERT_JOBS=1) give the frozen op lists, fused and separate gate up, BF16 and FP8, the down
//      job straight into the output (rmw) and the dual output, 1, 2 and 4 cards.
// Also: emit_jobs equals the job loops, refuses a short array; a control sees a changed number. Host time a call, old
// against new, is printed as [info] lines (M).

#include "banz/core/experts/job_program.hpp"
#include "banz/core/experts/mme_dispatch.hpp"
#include "banz/core/experts/tight_m_plan.hpp"
#include "core_job_program_frozen.hpp"

#include <chrono>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

namespace {

namespace ex = banz::core::experts;
namespace fj = frozen_jobs;
namespace mm = banz_moe_mme;

int g_checks = 0;
int g_fails  = 0;

void check(bool cond, const std::string& msg) {
    ++g_checks;
    if (!cond) {
        ++g_fails;
        if (g_fails <= 25) std::printf("FAIL: %s\n", msg.c_str());
    }
}

using Tile = ex::ExpertTile<fj::Exps>;

// A layer of the many row loop: n_local experts, reps replica slots, random expand lengths (some empty), some source
// places 0, hot experts by a share.
fj::DsLayer make_layer(std::mt19937& rng, uint32_t n_local, uint32_t reps, bool banks, bool fp8, int hot_pct) {
    fj::DsLayer lp;
    lp.n_local = n_local;
    lp.hidden  = 4096u;
    lp.inter   = 2304u;
    lp.use_fp8 = fp8;
    std::uniform_int_distribution<int> len(0, 3), pct(0, 99), zero(0, 15);
    const auto place = [&](uint64_t base) { return zero(rng) == 0 ? 0ULL : base + uint64_t(rng() & 0xFFFFu) * 256u; };
    lp.up_expands.resize(2u * n_local);
    lp.down_expands.resize(n_local);
    for (auto& x : lp.up_expands) x.assign(size_t(len(rng)), 1);
    for (auto& x : lp.down_expands) x.assign(size_t(len(rng)), 2);
    for (uint32_t i = 0u; i < 2u * n_local; ++i) lp.up_bank_vas.push_back(place(0x10000000ULL));
    for (uint32_t i = 0u; i < n_local; ++i) lp.down_bank_vas.push_back(place(0x20000000ULL));
    if (banks) {
        lp.up_bank_vas[0] = lp.down_bank_vas[0] = 0x7000000000ULL;
        lp.up_bank_vas[1] = lp.down_bank_vas[1] = 0x7001000000ULL;
    }
    lp.reps.resize(reps);
    for (auto& r : lp.reps) {
        r.w1_expands.assign(size_t(len(rng)), 3);
        r.w3_expands.assign(size_t(len(rng)), 4);
        r.w2_expands.assign(size_t(len(rng)), 5);
        r.up_w1_bank_va = place(0x30000000ULL);
        r.up_w3_bank_va = place(0x31000000ULL);
        r.dn_w2_bank_va = place(0x32000000ULL);
    }
    lp.hot.resize(n_local + reps);
    for (auto& h : lp.hot) h = fj::Hot{pct(rng) < hot_pct, place(0x40000000ULL), place(0x41000000ULL), place(0x42000000ULL)};
    lp.x_f8_va = 0x100000000ULL, lp.x_bkt_va = 0x110000000ULL, lp.moe_gu_va = 0x120000000ULL;
    lp.act_f8_va = 0x130000000ULL, lp.moe_act_va = 0x140000000ULL, lp.moe_rout_va = 0x150000000ULL;
    return lp;
}

// What the many row loop's caller passes to the job program (compact_loop.hpp after this cut).
struct DsCaller {
    const fj::DsLayer&       lp;
    const ex::SlotPlan&      plan;
    std::vector<fj::Launch>& out;
    bool                     pipe_on;
    std::vector<Tile>        tiles;

    ex::ExpertSpec spec() const {
        ex::ExpertSpec s;
        s.hidden = lp.hidden, s.inter = lp.inter, s.up_parts = 2u, s.a_bytes = lp.use_fp8 ? 1u : 2u, s.c_bytes = 2u;
        return s;
    }
    ex::JobBuffers bufs() const {
        return ex::JobBuffers{lp.use_fp8 ? lp.x_f8_va : lp.x_bkt_va, lp.moe_gu_va, 0u,
                              lp.use_fp8 ? lp.act_f8_va : lp.moe_act_va, lp.moe_rout_va};
    }
    void source_up(uint32_t e, uint32_t p, const fj::Exps*& x, uint64_t& src) const {
        if (e < lp.n_local) {
            x = &lp.up_expands[e * 2u + p], src = lp.up_bank_vas[e * 2u + p];
            return;
        }
        const fj::Rep& r = lp.reps[e - lp.n_local];
        x = p != 0u ? &r.w3_expands : &r.w1_expands, src = p != 0u ? r.up_w3_bank_va : r.up_w1_bank_va;
    }
    void source_dn(uint32_t e, const fj::Exps*& x, uint64_t& src) const {
        if (e < lp.n_local) {
            x = &lp.down_expands[e], src = lp.down_bank_vas[e];
            return;
        }
        x = &lp.reps[e - lp.n_local].w2_expands, src = lp.reps[e - lp.n_local].dn_w2_bank_va;
    }
    void emit() {
        const ex::ExpertSpec s = spec();
        const ex::JobBuffers b = bufs();
        ex::emit_tile_jobs(
            s, b, plan.chunks.data(), tiles.data(), tiles.size(), pipe_on,
            [&](const Tile& t, size_t j, ex::TileStep st, uint8_t bank) {
                out.push_back(fj::Launch{0u, t.unpack, j, t.src_va, t.weight_va, uint8_t(st), bank, 0, 0u, 0u, 0u});
            },
            [&](const Tile& t, uint32_t c, ex::TileStep st, uint8_t bank, uint64_t a, uint64_t cc) {
                const int tmpl = ex::tight_m_bucket_idx(plan.chunks[c].m_rows) * 4 + (t.resident ? 2 : 0) + (t.is_up ? 1 : 0);
                out.push_back(fj::Launch{1u, nullptr, 0u, 0u, 0u, uint8_t(st), bank, tmpl, a, t.weight_va, cc});
            });
    }
    uint32_t up(uint32_t beg, uint32_t end, bool can_hot) {
        const bool banks = lp.up_bank_vas.size() >= 2u && lp.up_bank_vas[0] != 0u && lp.up_bank_vas[1] != 0u &&
                           lp.up_bank_vas[0] != lp.up_bank_vas[1];
        const ex::WeightRule rule{banks ? ex::WeightPick::kBankFixed : ex::WeightPick::kSource, {0u, 0u}, 0u,
                                  {banks ? lp.up_bank_vas[0] : 0u, banks ? lp.up_bank_vas[1] : 0u}};
        uint32_t hits = 0u;
        ex::build_tiles<fj::Exps>(
            2u, true, plan.groups.data(), beg, end, rule,
            [&](uint32_t e, uint64_t va[2]) {
                if (!can_hot || !lp.hot[e].on) return false;
                va[0] = lp.hot[e].w1_va, va[1] = lp.hot[e].w3_va;
                ++hits;
                return true;
            },
            [&](uint32_t e, uint32_t p, const fj::Exps*& x, uint64_t& src) { source_up(e, p, x, src); }, tiles);
        emit();
        return hits;
    }
    void down(uint32_t beg, uint32_t end, bool can_hot) {
        const bool banks = lp.down_bank_vas.size() >= 2u && lp.down_bank_vas[0] != 0u && lp.down_bank_vas[1] != 0u &&
                           lp.down_bank_vas[0] != lp.down_bank_vas[1];
        const ex::WeightRule rule{banks ? ex::WeightPick::kBankAlternate : ex::WeightPick::kSource, {0u, 0u}, 0u,
                                  {banks ? lp.down_bank_vas[0] : 0u, banks ? lp.down_bank_vas[1] : 0u}};
        ex::build_tiles<fj::Exps>(
            1u, false, plan.groups.data(), beg, end, rule,
            [&](uint32_t e, uint64_t va[2]) {
                if (!can_hot || !lp.hot[e].on) return false;
                va[0] = lp.hot[e].w2_va;
                return true;
            },
            [&](uint32_t e, uint32_t, const fj::Exps*& x, uint64_t& src) { source_dn(e, x, src); }, tiles);
        emit();
    }
};

std::vector<uint32_t> make_counts(std::mt19937& rng, uint32_t n, uint32_t routes) {
    std::vector<uint32_t> c(n, 0u);
    if (n == 0u) return c;
    std::uniform_int_distribution<uint32_t> pick(0u, n - 1u);
    const uint32_t hot_e = pick(rng);
    for (uint32_t r = 0u; r < routes; ++r) ++c[(r % 7u == 0u) ? hot_e : pick(rng)];
    return c;
}

// One layer case: frozen against core over the whole run range and a sub range, every hot and pipe setting.
void ds_case(std::mt19937& rng, uint32_t cards, uint32_t reps, uint32_t routes, uint8_t mask, bool banks, bool fp8,
             int hot_pct) {
    const uint32_t n_local = 384u / cards;
    const fj::DsLayer lp   = make_layer(rng, n_local, reps, banks, fp8, hot_pct);
    const std::vector<uint32_t> counts = make_counts(rng, n_local + reps, routes);
    ex::TightMPackPlan plan;
    if (!ex::build_tight_m_plan(n_local + reps, 1u << 20, mask, counts.data(), plan, reps > 0u ? n_local : 0u)) return;
    const uint32_t n = plan.active_experts;
    const uint32_t ranges[3][2] = {{0u, n}, {0u, n / 2u}, {n / 3u, n}};
    for (const auto& rg : ranges) {
        for (int v = 0; v < 4; ++v) {
            const bool pipe = (v & 1) != 0, can_hot = (v & 2) != 0;
            std::vector<fj::Launch> a, b;
            fj::DsFrozen fz{lp, plan, a, pipe};
            DsCaller nw{lp, plan, b, pipe, {}};
            const uint32_t ha = fz.up(rg[0], rg[1], can_hot), hb = nw.up(rg[0], rg[1], can_hot);
            fz.down(rg[0], rg[1], can_hot);
            nw.down(rg[0], rg[1], can_hot);
            const std::string tag = "ds cards " + std::to_string(cards) + " reps " + std::to_string(reps) + " routes " +
                                    std::to_string(routes) + " v " + std::to_string(v);
            check(a == b, tag + ": launches " + std::to_string(a.size()) + " against " + std::to_string(b.size()));
            check(ha == hb, tag + ": hot hits");
        }
    }
}

void test_ds() {
    std::mt19937 rng(20261224u);
    const uint8_t masks[3] = {ex::kTightMAllMask, ex::kTightMNoM4Mask, uint8_t(0x3Cu)};
    int cases = 0;
    for (uint32_t cards : {1u, 2u, 4u, 8u}) {
        for (uint32_t reps : {0u, 8u}) {
            for (uint32_t routes : {48u, 288u, 576u, 3072u}) {
                for (int k = 0; k < 6; ++k) {
                    ds_case(rng, cards, reps, routes, masks[k % 3], (k & 1) == 0, k < 4, (k * 37) % 101);
                    ++cases;
                }
            }
        }
    }
    std::printf("[info] many row loop tiles: %d layer cases x 3 ranges x 4 settings\n", cases);
}

// A grouped decode plan from the core slot planner (heights 1 to 128 as the decode menu); slot_tok for rmw rows.
mm::MoeBucketPlan make_grouped_plan(std::mt19937& rng, uint32_t experts, uint32_t rows, uint32_t top_k) {
    ex::SlotRule rule;
    const uint32_t heights[8] = {1u, 2u, 4u, 8u, 16u, 32u, 64u, 128u};
    ex::make_slot_menu(heights, 8u, rule.menu);
    rule.max_chunk = 128u;
    rule.keep_runs = false;
    ex::SlotPlan sp;
    ex::SlotPlanScratch sc;
    const std::vector<uint32_t> counts = make_counts(rng, experts, rows * top_k);
    ex::plan_slots(rule, counts.data(), experts, sp, sc);
    mm::MoeBucketPlan plan;
    plan.m_tot = sp.total_packed_rows;
    for (const ex::SlotChunk& c : sp.chunks) plan.buckets.push_back(mm::ExpertBucket{c.local_e, c.row_off, c.real_cnt, c.m_rows});
    plan.slot_tok.assign(plan.m_tot, -1);
    for (const auto& b : plan.buckets) {
        if (b.count > 0u) plan.slot_tok[b.slot_start] = (rng() % 5u == 0u) ? -1 : int32_t(rng() % rows);
    }
    return plan;
}

const ge::MmeDescriptorTemplate* fake_tmpl(const ge::MmeShapeKey& k) {
    if (k.m == 3u) return nullptr;  // never a menu height: a missing template
    const uintptr_t id = 0x1000u + (uintptr_t(k.m) << 20) + (uintptr_t(k.k) << 4) + uintptr_t(k.n % 13u);
    return reinterpret_cast<const ge::MmeDescriptorTemplate*>(id);
}

bool same_ops(const std::vector<mm::MmeOpItem>& a, const std::vector<mm::MmeOpItem>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        const auto &x = a[i], &y = b[i];
        if (x.tmpl != y.tmpl || x.addr_a != y.addr_a || x.addr_b != y.addr_b || x.addr_c != y.addr_c ||
            x.addr_cout1 != y.addr_cout1 || x.rmw_bf16_add != y.rmw_bf16_add || x.dual_out_03ff != y.dual_out_03ff) {
            return false;
        }
    }
    return true;
}

mm::GroupedMoeLayerAddrs grouped_vas() {
    mm::GroupedMoeLayerAddrs va;
    va.w_gate_va = 0x1000000000ULL, va.w_up_va = 0x1100000000ULL, va.w_down_va = 0x1200000000ULL;
    va.x_bkt_va = 0x2000000000ULL, va.gu_bkt_va = 0x2100000000ULL, va.up_bkt_va = 0x2200000000ULL;
    va.mid_bkt_va = 0x2300000000ULL, va.dn_bkt_va = 0x2400000000ULL, va.out_va = 0x2500000000ULL;
    va.cout1_va = 0x2600000000ULL;
    return va;
}

void grouped_case(std::mt19937& rng, const mm::MoeGeometry& g, uint32_t rows, ge::MmeDType dt, int flags) {
    const mm::MoeBucketPlan plan = make_grouped_plan(rng, g.num_experts, rows, g.top_k);
    const mm::GroupedMoeLayerAddrs va = grouped_vas();
    const bool rmw = (flags & 1) != 0, dual = (flags & 2) != 0;
    std::vector<mm::MmeOpItem> fg, fd, og, od, cg, cd;
    std::string err_o, err_c;
    const bool fz = fj::decode_ops(fake_tmpl, g, plan, va, dt, rmw, dual, fg, fd);
    const bool ok_o = mm::grouped_decode_ops(fake_tmpl, g, plan, va, dt, rmw, dual, og, od, &err_o);
    const bool ok_c = mm::grouped_ops_core(fake_tmpl, g, plan, va, dt, rmw, dual, mm::kDecodeMissing, cg, cd, &err_c);
    const std::string tag = "grouped H " + std::to_string(g.hidden_size) + " I " + std::to_string(g.inter_size) +
                            " sep " + std::to_string(int(g.separate_gate_up)) + " rows " + std::to_string(rows) +
                            " flags " + std::to_string(flags);
    check(fz && ok_o && ok_c, tag + ": built");
    check(same_ops(fg, og) && same_ops(fd, od), tag + ": today's loop equals the frozen one");
    check(same_ops(fg, cg) && same_ops(fd, cd), tag + ": job program equals the frozen loop");
}

void test_grouped() {
    std::mt19937 rng(7u);
    int cases = 0;
    for (uint32_t inter : {512u, 256u, 128u}) {  // 1, 2 and 4 cards
        for (int sep = 0; sep < 2; ++sep) {
            mm::MoeGeometry g;
            g.hidden_size = sep ? 4096u : 2048u, g.inter_size = inter, g.separate_gate_up = sep != 0;
            g.num_experts = sep ? 288u : 256u;
            for (uint32_t rows : {1u, 2u, 8u, 16u, 64u}) {
                for (int flags = 0; flags < 4; ++flags) {
                    grouped_case(rng, g, rows, ge::MmeDType::BF16, flags);
                    grouped_case(rng, g, rows, ge::MmeDType::FP8_143, flags);
                    cases += 2;
                }
            }
        }
    }
    std::printf("[info] grouped decode builder: %d cases\n", cases);
}

void test_missing_template() {
    std::mt19937 rng(3u);
    mm::MoeGeometry g;
    mm::MoeBucketPlan plan = make_grouped_plan(rng, 256u, 8u, 8u);
    plan.buckets.back().m_pad = 3u;
    std::vector<mm::MmeOpItem> og, od, cg, cd;
    std::string eo, ec;
    const bool o = mm::grouped_decode_ops(fake_tmpl, g, plan, grouped_vas(), ge::MmeDType::BF16, false, false, og, od, &eo);
    const bool c = mm::grouped_ops_core(fake_tmpl, g, plan, grouped_vas(), ge::MmeDType::BF16, false, false, mm::kDecodeMissing, cg, cd, &ec);
    check(!o && !c, "a missing template refuses both builders");
    check(eo == ec && eo.find("missing template for M=3") != std::string::npos, "same refusal text: " + eo + " / " + ec);
}

void prefill_case(std::mt19937& rng, const mm::MoeGeometry& g, uint32_t rows, mm::BlockScaleMode mode) {
    const mm::MoeBucketPlan plan = make_grouped_plan(rng, g.num_experts, rows, g.top_k);
    const mm::GroupedMoeLayerAddrs va = grouped_vas();
    const ge::MmeDType dt = mm::prefill_mme_dt(mode);
    std::vector<mm::MmeOpItem> fg, fd, og, od, cg, cd;
    std::string err_o, err_c;
    const bool fz = fj::prefill_ops(fake_tmpl, g, plan, va, dt, fg, fd);
    const bool ok_o = mm::grouped_prefill_ops(fake_tmpl, g, plan, va, mode, og, od, &err_o);
    const bool ok_c = mm::grouped_ops_core(fake_tmpl, g, plan, va, dt, false, false, mm::kPrefillMissing, cg, cd, &err_c);
    const std::string tag = "prefill H " + std::to_string(g.hidden_size) + " I " + std::to_string(g.inter_size) +
                            " sep " + std::to_string(int(g.separate_gate_up)) + " rows " + std::to_string(rows) +
                            " mode " + std::to_string(int(mode));
    check(fz && ok_o && ok_c, tag + ": built");
    check(same_ops(fg, og) && same_ops(fd, od), tag + ": today's loop equals the frozen one");
    check(same_ops(fg, cg) && same_ops(fd, cd), tag + ": job program equals the frozen loop");
}

void test_prefill() {
    std::mt19937 rng(17u);
    int cases = 0;
    for (uint32_t inter : {512u, 256u, 128u}) {
        for (int sep = 0; sep < 2; ++sep) {
            mm::MoeGeometry g;
            g.hidden_size = sep ? 4096u : 2048u, g.inter_size = inter, g.separate_gate_up = sep != 0;
            g.num_experts = sep ? 288u : 256u;
            for (uint32_t rows : {16u, 64u, 256u, 1024u}) {
                for (mm::BlockScaleMode m : {mm::BlockScaleMode::kSramBf16Dequant, mm::BlockScaleMode::kPerNBlock128Fp8}) {
                    prefill_case(rng, g, rows, m);
                    ++cases;
                }
            }
        }
    }
    std::printf("[info] grouped prefill builder: %d cases\n", cases);
    // Split K keeps today's loop: one op a 128 wide K chunk.
    mm::MoeGeometry g;
    g.hidden_size = 2048u, g.inter_size = 256u, g.num_experts = 256u;
    const mm::MoeBucketPlan plan = make_grouped_plan(rng, 256u, 16u, 8u);
    std::vector<mm::MmeOpItem> sg, sd;
    std::string e;
    check(mm::grouped_prefill_ops(fake_tmpl, g, plan, grouped_vas(), mm::BlockScaleMode::kSplitK128Fp8, sg, sd, &e) &&
              sg.size() == plan.buckets.size() * 16u && sd.size() == plan.buckets.size() * 2u,
          "split K: one op a K chunk");
    // Refusal text: gate up first; a missing down template only names down.
    mm::MoeBucketPlan bad = plan;
    bad.buckets.back().m_pad = 3u;
    std::vector<mm::MmeOpItem> og, od, cg, cd;
    std::string eo, ec;
    const mm::GroupedMoeLayerAddrs va = grouped_vas();
    const bool o = mm::grouped_prefill_ops(fake_tmpl, g, bad, va, mm::BlockScaleMode::kSramBf16Dequant, og, od, &eo);
    const bool c = mm::grouped_ops_core(fake_tmpl, g, bad, va, ge::MmeDType::BF16, false, false, mm::kPrefillMissing, cg, cd, &ec);
    check(!o && !c && eo == ec && eo.find("missing gate_up MME template M=3") != std::string::npos,
          "prefill refusal text, gate up: " + eo + " / " + ec);
    const auto no_down = [&](const ge::MmeShapeKey& k) {
        return (k.m == 5u && k.k == g.inter_size) ? nullptr : fake_tmpl(k);
    };
    bad.buckets.back().m_pad = 5u;
    eo.clear(), ec.clear();
    const bool o2 = mm::grouped_prefill_ops(no_down, g, bad, va, mm::BlockScaleMode::kSramBf16Dequant, og, od, &eo);
    const bool c2 = mm::grouped_ops_core(no_down, g, bad, va, ge::MmeDType::BF16, false, false, mm::kPrefillMissing, cg, cd, &ec);
    check(!o2 && !c2 && eo == ec && eo.find("missing down_proj MME template M=5") != std::string::npos,
          "prefill refusal text, down: " + eo + " / " + ec);
}

void test_emit_jobs_and_control() {
    ex::ExpertSpec s;
    s.hidden = 2048u, s.inter = 128u, s.up_parts = 1u;
    const ex::JobBuffers b{0x1000u, 0x2000000u, 0u, 0x4000000u, 0x5000000u};
    const ex::WeightRule up{ex::WeightPick::kStride, {0x9000000000ULL, 0u}, 2048u * 256u * 2u, {0u, 0u}};
    const ex::WeightRule dn{ex::WeightPick::kStride, {0xA000000000ULL, 0u}, 128u * 2048u * 2u, {0u, 0u}};
    std::vector<ex::SlotChunk> chunks = {{3u, 0u, 8u, 5u}, {9u, 8u, 16u, 11u}, {3u, 24u, 4u, 2u}};
    const uint32_t slots[3] = {0u, 1u, 0u};
    std::vector<ex::MatrixJob> out(6u);
    check(ex::emit_jobs(s, b, up, dn, chunks.data(), 3u, slots, out.data(), 5u) == 0u, "a short array is refused");
    check(ex::emit_jobs(s, b, up, dn, chunks.data(), 3u, slots, out.data(), 6u) == 6u, "six jobs written");
    check(out[1].kind == ex::JobKind::kUp && out[1].a == 0x1000u + 8u * 2048u * 2u &&
              out[1].b == up.base[0] + up.stride && out[1].c == 0x2000000u + 8u * 256u * 2u,
          "up job of chunk 1");
    check(out[5].kind == ex::JobKind::kDown && out[5].a == 0x4000000u + 24u * 128u * 2u && out[5].b == dn.base[0] &&
              out[5].c == 0x5000000u + 24u * 2048u * 2u,
          "down job of chunk 2");
    ex::ExpertSpec s2 = s;
    s2.up_parts = 2u, s2.part_place = ex::PartPlace::kBuffer;
    const ex::JobBuffers b2{0x1000u, 0x2000000u, 0x3000000u, 0x4000000u, 0x5000000u};
    check(ex::up_c_va(s2, b2, 8u, 1u) == 0x3000000u + 8u * 128u * 2u, "part 1 in its own buffer");
    check(ex::up_c_va(s2, b2, 8u, 1u) != ex::up_c_va(s, b, 8u, 0u), "control: a changed part place moves C");
}

template <class F>
double best_ns(int reps, F&& f) {
    double best = 1e30;
    for (int r = 0; r < 5; ++r) {
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < reps; ++i) f();
        const double ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count();
        if (ns / reps < best) best = ns / reps;
    }
    return best;
}

void time_ds(uint32_t routes) {
    std::mt19937 rng(11u);
    const fj::DsLayer lp = make_layer(rng, 96u, 0u, true, true, 10);
    const std::vector<uint32_t> counts = make_counts(rng, 96u, routes);
    ex::TightMPackPlan plan;
    ex::build_tight_m_plan(96u, 1u << 20, ex::kTightMAllMask, counts.data(), plan, 0u);
    std::vector<fj::Launch> a, b;
    a.reserve(4096u), b.reserve(4096u);
    DsCaller nw{lp, plan, b, true, {}};
    const uint32_t n = plan.active_experts;
    const double old_ns = best_ns(2000, [&] { a.clear(); fj::DsFrozen fz{lp, plan, a, true}; fz.up(0u, n, true); fz.down(0u, n, true); });
    const double new_ns = best_ns(2000, [&] { b.clear(); nw.up(0u, n, true); nw.down(0u, n, true); });
    std::printf("[info] time tiles routes %u (%u experts): old %.0f ns, new %.0f ns a layer call\n", routes, n, old_ns, new_ns);
}

void time_grouped(uint32_t rows) {
    std::mt19937 rng(13u);
    mm::MoeGeometry g;
    g.inter_size = 128u;
    const mm::MoeBucketPlan plan = make_grouped_plan(rng, 256u, rows, 8u);
    const mm::GroupedMoeLayerAddrs va = grouped_vas();
    std::vector<mm::MmeOpItem> og, od, cg, cd;
    std::string e;
    const double old_ns = best_ns(4000, [&] { (void)mm::grouped_decode_ops(fake_tmpl, g, plan, va, ge::MmeDType::BF16, false, false, og, od, &e); });
    const double new_ns = best_ns(4000, [&] { (void)mm::grouped_ops_core(fake_tmpl, g, plan, va, ge::MmeDType::BF16, false, false, mm::kDecodeMissing, cg, cd, &e); });
    std::printf("[info] time decode ops rows %u (%zu buckets): old %.0f ns, new %.0f ns a layer call\n", rows,
                plan.buckets.size(), old_ns, new_ns);
}

}  // namespace

int main() {
    test_ds();
    test_grouped();
    test_missing_template();
    test_prefill();
    test_emit_jobs_and_control();
    for (uint32_t r : {48u, 288u, 576u}) time_ds(r);
    for (uint32_t r : {8u, 16u, 64u}) time_grouped(r);
    std::printf("core_job_program: %d checks, %d failures\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
