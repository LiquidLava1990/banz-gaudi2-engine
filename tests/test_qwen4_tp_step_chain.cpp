// CTest qwen4_tp_step_chain: the Qwen4 TP writing step recorded from its command buffer segments and run as core
// step list chains. A plan of segments (sum after, no sum, attention plan host step, sums, matrix MoE host step, the
// last segment) with barrier groups of registered launches. At 1, 2, 4 and 8 cards, in barrier and dependency order:
// the chains carry the registry's chain op of every launch in the plan's order (launch_equal), the host steps stay in
// place between runs, a sum follows each segment that sums today except the last, footprints come from the launch
// tensors (the dummy scratch ignored); a step launches every chain, drains before each host step and at the end.
// A group with a launch the registry does not know (the KV write launches the input upload patches) stays a raw group
// the host compiles and submits in place, the chains split around it. Refusals: a DMA group, records that differ.
// Value 3 (q4attn): resident attention plans and raw groups go on the ordered queue with no drain.
#include "banz_qwen4_tp_step_chain.hpp"

#include <cstdio>
#include <fstream>
#include <algorithm>
#include <sstream>
#include <unordered_map>
#include <string>
#include <vector>

namespace {

namespace scc = banz::core::chain;
namespace icr = banz::inchain_roce;
namespace q4  = banz_qwen4_tp;

int g_checks   = 0;
int g_failures = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

constexpr uint64_t kHbm    = 0x1001000100000000ull;
constexpr uint64_t kSubOut = kHbm + 0x3000000ull;
constexpr uint64_t kDummy  = kHbm + 0x2F00000ull;
constexpr uint32_t kNumTpc = 24u;

struct Barrier {
    std::vector<const ge::PreparedLaunch*> ops;
    uint8_t                                eng_mask = 0u;
};

ge::ChainSyncConfig sm1_sync() {
    ge::ChainSyncConfig cfg{};
    cfg.num_tpc      = kNumTpc;
    cfg.num_mme      = 2u;
    cfg.sm_index     = 1u;
    cfg.sm_base_addr = icr::kG2Dcore0SmObjsBase + icr::kG2DcoreStride;
    for (uint32_t k = 0u; k < 16u; ++k) cfg.tpc_sobs[k] = static_cast<uint16_t>(2544u + k);
    for (uint32_t k = 0u; k < 8u; ++k) cfg.mme_sobs[k] = static_cast<uint16_t>(2536u + k);
    for (uint32_t i = 0u; i < 24u; ++i) cfg.mon_tpc[i] = static_cast<uint16_t>(384u + i);
    for (uint32_t j = 0u; j < 2u; ++j) cfg.mon_mme[j] = static_cast<uint16_t>(408u + j);
    return cfg;
}

struct Fixture {
    banz_pchain::ChainRegistry      reg;
    std::vector<ge::PreparedLaunch> keys = std::vector<ge::PreparedLaunch>(64u);
    uint32_t                        next = 0u;

    const ge::PreparedLaunch* tpc(uint32_t id) {
        const ge::PreparedLaunch* k = &keys[next++];
        ge::TpcLaunchParams       p{};
        p.kernel_text_hbm_va = kHbm + 0x100000ull * (id + 1u);
        p.code_hash          = 0xA000u + id;
        p.grid_size[0]       = 24u;
        p.box_size[0]        = 1u;
        p.srfs               = {id};
        p.tensors.push_back(ge::make_tpc_tensor_2d(kHbm + 0x4000000ull + id * 0x10000ull, ge::kTpcDtBf16, 2048u, 4u));
        p.tensors.push_back(ge::make_tpc_tensor_2d(kSubOut, ge::kTpcDtBf16, 2048u, 4u));
        p.tensors.push_back(ge::make_tpc_tensor_2d(kDummy, ge::kTpcDtBf16, 16u, 1u));
        reg.register_tpc(k, p);
        return k;
    }
};

struct Plan {
    std::vector<std::vector<Barrier>> normal;    // recorded segments
    std::vector<bool>                 sum_after;
    std::vector<bool>                 host_seg;  // plan segments
};

// seg 0 sum, seg 1 no sum, seg 2 host (attention plan), seg 3 sum, seg 4 sum, seg 5 host (MoE), seg 6 last.
Plan make_plan(Fixture& f) {
    Plan     p;
    uint32_t id = 0u;
    auto add = [&](bool sum) {
        std::vector<Barrier> segs;
        segs.push_back(Barrier{{f.tpc(id), f.tpc(id + 1u)}, 2u});
        segs.push_back(Barrier{{f.tpc(id + 2u)}, 2u});
        id += 3u;
        p.normal.push_back(std::move(segs));
        p.sum_after.push_back(sum);
        p.host_seg.push_back(false);
    };
    add(true);
    add(false);
    p.host_seg.push_back(true);
    add(true);
    add(true);
    p.host_seg.push_back(true);
    add(true);
    return p;
}

scc::SumChainPlan sum_plan(uint32_t cards) {
    scc::SumChainPlan p{};
    p.world_size       = cards;
    p.sums_per_step    = 4096u;
    p.max_rows         = 4u;
    p.ring_banks       = 128u;
    p.max_sum_bytes    = 65536u;
    p.sum_elems        = 4u * 2048u;
    p.num_tpc          = kNumTpc;
    p.sobs             = scc::SumChainSobs{13, 14, 15};
    p.point[0]         = scc::SumChainBuffer{kSubOut, kSubOut};
    p.point[1]         = scc::SumChainBuffer{kSubOut, kSubOut};
    p.reduce.hbm_va    = kHbm;
    p.reduce.code_hash = 0xC0DEu;
    return p;
}

scc::SumChainCard make_card(uint32_t cards, uint32_t& prepared) {
    scc::SumChainCard c{};
    if (cards < 2u) return c;
    c.rank                = 0u;
    c.world_size          = cards;
    c.provisioned_links   = 3u;
    c.single_link_bytes   = 0u;
    c.small_ring128_ready = true;
    c.has_rwq             = true;
    c.num_endpoints       = std::min<uint32_t>(scc::kSumChainMaxDoorbells, (cards - 1u) * 3u);
    for (uint32_t i = 0u; i < c.num_endpoints; ++i) {
        c.ep_db_fifo_lbw64[i] = icr::kG2Nic0Umr0Doorbell0Base + i * icr::kG2NicUmrPageStride;
        c.ep_db_dw1[i]        = (i << 24u) | (3000u + i);
    }
    for (uint32_t k = 0u; k < scc::kSumChainRingBanks; ++k) c.small_sob_id[k] = static_cast<uint16_t>(2100u + k);
    c.prepare_batch_fn = [&prepared, cards](const uint64_t* src, const uint64_t* dst, uint32_t n, size_t elems,
                                            std::vector<scc::SumChainSlotPatch>& out, std::string* err) {
        out.assign(n, scc::SumChainSlotPatch{});
        const uint32_t peers = cards - 1u;
        for (uint32_t k = 0u; k < n; ++k) {
            auto& p         = out[k];
            p.bank          = 40u + k;
            p.rx_sob_lbw64  = 0x7000000000ull + k * 4u;
            p.num_doorbells = peers * std::min(3u, std::max(1u, scc::kSumChainMaxDoorbells / peers));
            bool tx = false;
            if (!icr::resolve_ksob_effective_tx_sync(true, true, src[k], dst[k], elems * 2u, tx, err)) return false;
            p.wait_target = static_cast<uint16_t>(tx ? 2u * p.num_doorbells : p.num_doorbells);
            for (uint32_t r = 0u; r < cards; ++r) p.rank_rx_va[r] = kHbm + 0x8000000ull + r * 0x100000ull;
        }
        prepared += n;
        return true;
    };
    return c;
}

struct Card {
    uint32_t launches  = 0u;
    uint32_t waits     = 0u;
    bool     wait_fails = false;
};

scc::ChainBackend make_backend(Card& card) {
    scc::ChainBackend b{};
    b.num_tpc    = kNumTpc;
    b.compile_fn = [](const std::vector<ge::ChainOpSpec>& ops, const ge::ChainBuildOptions& o,
                      ge::CompiledChainImages& out, std::string* err) {
        return ge::compile_chain_images(ops, sm1_sync(), o, out, err);
    };
    b.launch_async_fn = [&card](const ge::PreparedChain&, std::string*) {
        ++card.launches;
        return true;
    };
    b.wait_chain_fn = [&card](double, std::string* e) {
        ++card.waits;
        if (card.wait_fails && e != nullptr) *e = "card wait timed out";
        return !card.wait_fails;
    };
    return b;
}

// The fixture's kernels are all on the tensor only list unless a test says otherwise.
q4::TpFootprintRule all_tensor_only() {
    q4::TpFootprintRule rule{};
    rule.ignore_va = kDummy;
    for (uint32_t id = 0u; id < 64u; ++id) rule.tensor_only.insert(kHbm + 0x100000ull * (id + 1u));
    return rule;
}

q4::TpStepChainRecord record(const Fixture& f, const Plan& p, bool sums,
                             const q4::TpFootprintRule& rule = all_tensor_only()) {
    q4::TpStepChainRecord rec;
    for (size_t i = 0u; i < p.normal.size(); ++i) q4::record_tp_segment(f.reg, p.normal[i], sums && p.sum_after[i], rule, rec);
    return rec;
}

// Review 2: a TPC launch whose kernel is not on the tensor only list has an unknown footprint (it may read or write
// memory its tensors do not name), so dependency order makes it wait on everything before it.
void check_tensor_only_rule() {
    Fixture    f;
    const Plan p = make_plan(f);
    q4::TpFootprintRule none{};
    none.ignore_va = kDummy;
    const auto rec = record(f, p, true, none);
    bool all_unknown = true;
    for (const auto& seg : rec.segs)
        for (const auto& part : seg)
            for (const auto& g : part.piece.groups)
                for (const auto& op : g) all_unknown &= !op.known;
    check(rec.ok && rec.unknown == 15u && all_unknown, "kernels off the tensor only list have unknown footprints");
    auto one = all_tensor_only();
    one.tensor_only.erase(kHbm + 0x100000ull * 1u);  // the first launch's kernel
    const auto rec1 = record(f, p, true, one);
    check(rec1.unknown == 1u && !rec1.segs[0][0].piece.groups[0][0].known && rec1.segs[0][0].piece.groups[0][1].known,
          "only the unlisted kernel's launch is unknown");
}

std::vector<ge::ChainOpSpec> registry_ops(const Fixture& f, const Plan& p) {
    std::vector<ge::ChainOpSpec> out;
    for (const auto& seg : p.normal)
        for (const auto& b : seg)
            for (const auto* pl : b.ops) out.push_back(f.reg.find(pl)->spec);
    return out;
}

void check_cards(uint32_t cards, scc::StepListOrder order) {
    const std::string n = std::to_string(cards) + " cards" + (order == scc::StepListOrder::kDeps ? " deps" : " barrier");
    Fixture           f;
    const Plan        p   = make_plan(f);
    const auto        rec = record(f, p, cards > 1u);
    check(rec.ok && rec.segs.size() == p.normal.size() && rec.segs[0].size() == 1u, n + ": records every segment");
    const auto& fp = rec.segs[0][0].piece.groups[0][0];
    check(fp.known && fp.writes.size() == 2u && fp.writes[1].lo == kSubOut && fp.writes[1].hi == kSubOut + 4u * 2048u * 2u,
          n + ": footprint from the launch tensors, dummy ignored");
    uint32_t           prepared = 0u;
    Card               card;
    const auto         sc_card = make_card(cards, prepared);
    const auto         back    = make_backend(card);
    q4::TpStepChainInputs in{};
    in.rec               = &rec;
    in.host_seg          = &p.host_seg;
    in.plan              = (cards > 1u) ? sum_plan(cards) : scc::SumChainPlan{};
    in.card              = &sc_card;
    in.opts.order        = order;
    in.backend           = &back;
    in.chain_opts.in_chain_sob_reset = true;
    in.world             = cards;
    q4::TpStepChain tc;
    tc.arena.init_cpu(1u << 20u);
    std::string err;
    const bool  ok = q4::build_tp_step_chain(in, tc, &err);
    check(ok && tc.ready, n + ": builds (" + err + ")");
    if (!ok) return;
    const uint32_t want_sums = (cards > 1u) ? 3u : 0u;  // segs 0, 3, 4 (the last does not sum)
    check(tc.sums == want_sums && tc.host == 2u && tc.items.size() == 5u && tc.items[1].host_seg == 2 &&
              tc.items[3].host_seg == 5,
          n + ": runs and host steps in place, " + std::to_string(want_sums) + " sums");
    std::vector<ge::ChainOpSpec> launched;
    // The staged chains keep no op list: rebuild the recorded pieces without sums to compare launches in order.
    std::vector<scc::StepListChain> built;
    std::vector<scc::StepListPiece> all;
    for (const auto& seg : rec.segs)
        for (const auto& part : seg) all.push_back(part.piece);
    for (auto& pc : all) pc.sum_after = false;
    check(scc::build_step_list_chains(all, scc::SumChainPlan{}, scc::SumChainCard{}, in.opts, built, &err), n + ": rebuild");
    for (const auto& c : built)
        for (const auto& op : c.ops) launched.push_back(op);
    const auto want = registry_ops(f, p);
    bool same = launched.size() == want.size() && tc.launches == want.size();
    for (size_t i = 0u; same && i < want.size(); ++i) same = scc::launch_equal(launched[i], want[i]);
    check(same, n + ": every launch is the registry's chain op, in plan order");
    scc::ChainQueue     q;
    std::vector<size_t> host_calls;
    const bool ran = q4::run_tp_step_chain(tc, sc_card, q, back, 1000.0,
                                           [&](size_t s) { host_calls.push_back(s); return true; },
                                           [](q4::TpRawGroup&) { return false; }, &err);
    check(ran, n + ": a step runs (" + err + ")");
    check(card.launches == tc.chains.size() && host_calls == std::vector<size_t>{2u, 5u} && card.waits == 3u,
          n + ": every chain launched, drains before each host step and at the end");
    check(prepared == want_sums, n + ": every sum staged once a step");
}

q4::TpStepChainInputs inputs(const q4::TpStepChainRecord& rec, const std::vector<bool>& hs, const scc::SumChainCard& c,
                             const scc::ChainBackend& back, uint32_t& compiled) {
    q4::TpStepChainInputs in{};
    in.rec         = &rec;
    in.host_seg    = &hs;
    in.plan        = sum_plan(4u);
    in.card        = &c;
    in.backend     = &back;
    in.world       = 4u;
    in.compile_raw = [&compiled](q4::TpRawGroup& g, std::string*) {
        g.pkt.assign(16u, 0u);
        g.barriers = 1u;
        ++compiled;
        return true;
    };
    return in;
}

void check_raw_group() {
    Fixture            f;
    Plan               p = make_plan(f);
    ge::PreparedLaunch stranger{};
    p.normal[3][1].ops.push_back(&stranger);
    const auto rec = record(f, p, true);
    check(rec.ok && rec.segs[3].size() == 3u && rec.segs[3][1].raw && rec.segs[3][1].raw_ops.back() == &stranger &&
              rec.segs[3][1].raw_mask == 2u && !rec.segs[3][0].piece.sum_after && rec.segs[3][2].piece.sum_after,
          "a group with an unknown launch is a raw part in place, the sum after the segment kept");
    uint32_t   prepared = 0u, compiled = 0u;
    Card       card;
    const auto c    = make_card(4u, prepared);
    const auto back = make_backend(card);
    const auto in   = inputs(rec, p.host_seg, c, back, compiled);
    q4::TpStepChain tc;
    tc.arena.init_cpu(1u << 20u);
    std::string err;
    check(q4::build_tp_step_chain(in, tc, &err) && compiled == 1u && tc.raw.size() == 1u && tc.items.size() == 7u &&
              tc.items[3].raw == 0 && tc.launches == 14u && tc.sums == 3u,
          "the raw group is compiled once and sits between two runs (" + err + ")");
    scc::ChainQueue q;
    uint32_t        raws = 0u;
    auto run_raw = [&](q4::TpRawGroup& g) {
        raws += (g.ops.back() == &stranger) ? 1u : 0u;
        return true;
    };
    const bool ran = q4::run_tp_step_chain(tc, c, q, back, 1000.0, [](size_t) { return true; }, run_raw, &err);
    check(ran && raws == 1u && card.waits == 4u, "a step submits the raw group after a drain");
}

void check_release() {
    Fixture    f;
    const Plan p   = make_plan(f);
    const auto rec = record(f, p, true);
    uint32_t   prepared = 0u, compiled = 0u, freed = 0u;
    Card       card;
    const auto c    = make_card(4u, prepared);
    auto       back = make_backend(card);
    back.free_hbm_chain_fn = [&freed](ge::PreparedChain&) { ++freed; };
    const auto in = inputs(rec, p.host_seg, c, back, compiled);
    {
        q4::TpStepChain tc;
        tc.arena.init_cpu(1u << 20u);
        std::string err;
        check(q4::build_tp_step_chain(in, tc, &err) && tc.chains.size() >= 2u, "builds for the release check");
        static uint8_t fake_img = 0u;
        tc.chains[1].chain.prepared.mme_scal_buf = &fake_img;
        check(freed == 0u, "nothing given back while the step chain lives");
    }
    check(freed == 1u, "the step chain gives back its HBM staged images when it goes");
}

// Review 5: a drain that fails stops the peers (abort_collective_fn) and the error names the item, the chain, its sum
// parts and their ring slots.
void check_failed_drain() {
    Fixture    f;
    const Plan p   = make_plan(f);
    const auto rec = record(f, p, true);
    uint32_t   prepared = 0u, compiled = 0u, aborts = 0u;
    Card       card;
    auto       c = make_card(4u, prepared);
    c.abort_collective_fn = [&aborts](const std::string&) { ++aborts; };
    const auto back = make_backend(card);
    const auto in   = inputs(rec, p.host_seg, c, back, compiled);
    q4::TpStepChain tc;
    tc.arena.init_cpu(1u << 20u);
    std::string err;
    check(q4::build_tp_step_chain(in, tc, &err), "builds for the drain check");
    card.wait_fails = true;
    scc::ChainQueue q;
    const bool ran = q4::run_tp_step_chain(tc, c, q, back, 1000.0, [](size_t) { return true; },
                                           [](q4::TpRawGroup&) { return true; }, &err);
    check(!ran && aborts == 1u, "a failed drain stops the peers");
    for (const char* word : {"item 0", "chain 0", "sum parts 1", "ring slots 40", "card wait timed out"})
        check(err.find(word) != std::string::npos, std::string("the drain error names ") + word + " (" + err + ")");
}

// Coordinator 12-24: the step chain arenas live under the core chain pool budget. 16 chats with block lengths changing
// each step (and a plain step between): a small pool forces evictions; no chain is dropped while it may still be in
// flight (its last launch not waited for) or while the running step holds it, and a dropped plan builds again.
struct FakeGauge final : banz::core::PoolGauge {
    uint64_t                  total = 0u;
    std::function<uint64_t()> used;
    bool read(uint64_t& t, uint64_t& f) const noexcept override {
        const uint64_t u = used();
        t                = total;
        f                = u > total ? 0u : total - u;
        return true;
    }
};

struct FakeClock final : banz::core::DeviceClock {
    uint64_t sub = 0u, done = 0u;
    uint64_t submitted() const noexcept override { return sub; }
    bool     wait_done(uint64_t target) noexcept override {
        done = std::max(done, target);
        return true;
    }
};

struct PoolPlan {
    std::shared_ptr<q4::TpStepChain> step_chain;
    uint64_t                         last_target = 0u;
};

void check_pool_budget() {
    constexpr uint64_t kSlab = 4ull << 20u;
    std::unordered_map<uint64_t, PoolPlan> plans;
    FakeGauge g;
    g.total = 6u * kSlab;
    g.used  = [&plans] {
        uint64_t u = 0u;
        for (const auto& [k, pl] : plans) u += pl.step_chain ? pl.step_chain->arena.capacity_bytes() : 0u;
        return u;
    };
    FakeClock  clk;
    const auto budget = std::make_shared<banz::core::ChainPoolBudget>(&g, &clk, banz::core::ChainPoolLimits{85u, 75u},
                                                                      "test pool");
    banz::core::ChainHolderLink link;
    uint32_t drops = 0u, bad = 0u, builds = 0u;
    q4::tie_tp_step_chains(link, budget, plans, [&](uint64_t key, const q4::TpStepChain& tc) {
        ++drops;
        if (plans[key].last_target > clk.done || tc.use_step >= budget->step()) ++bad;
    });
    for (uint32_t i = 0u; i < 96u; ++i) {
        banz::core::StepScope step(budget.get());
        const uint64_t        key = (i % 3u == 2u) ? 16u : 16u * 8u + 1u + (i * 5u) % 8u;  // plain 16 rows, or 16 x blk
        PoolPlan&             pl  = plans[key];
        if (!pl.step_chain) {
            auto tc = std::make_shared<q4::TpStepChain>();
            tc->arena.set_budget(budget.get());
            check(tc->arena.init_cpu(kSlab), "a step chain arena takes its slab under the budget");
            pl.step_chain = std::move(tc);
            ++builds;
        }
        q4::stamp_tp_step_chain(*pl.step_chain, budget.get());
        pl.last_target = ++clk.sub;  // the step's launch, in flight until the budget waits for it
    }
    check(bad == 0u, "no step chain dropped in flight or held by the running step");
    check(drops > 0u && builds > 9u, "a small pool evicts idle step chains and dropped plans build again");
    check(budget->stats().evicted == drops, "every eviction went through the step chain holder");
}

void check_refusals() {
    Fixture f;
    Plan    dma = make_plan(f);
    dma.normal[0][0].eng_mask = 4u;
    check(!record(f, dma, true).ok, "a DMA group refuses the record");
    Plan       good = make_plan(f);
    const auto gr   = record(f, good, true);
    uint32_t   prepared = 0u, compiled = 0u;
    Card       card;
    const auto c    = make_card(4u, prepared);
    const auto back = make_backend(card);
    std::vector<bool> fewer = good.host_seg;
    fewer.push_back(false);
    const auto      in = inputs(gr, fewer, c, back, compiled);
    q4::TpStepChain tc;
    tc.arena.init_cpu(1u << 20u);
    std::string err;
    check(!q4::build_tp_step_chain(in, tc, &err) && err.find("differ") != std::string::npos,
          "recorded segments that differ from the plan are refused");
}

// q4attn (BANZ_CORE_TP_STEP_CHAIN=3): a resident attention plan (its own packets) and a raw group (the KV write launches,
// compiled once as an ordered compute0 CCB) go on the step chain's ordered queue with no drain; the matrix MoE (it reads
// routes from the card) and the end stay host stops, each waiting for the chains and the ordered targets once. A plan
// whose attention was demoted to a deferred build (no packets) falls back to a drain and the host step. A failed
// ordered submit waits for what is in flight and stops the peers. A dropped chain rebuilt from its record has the same
// items. At 1, 2, 4 and 8 cards, plain steps of 1 to 16 chats and checks of drafts (chats x block 4 rows, sums split
// above 16 rows).
struct OrderedCard {
    std::vector<std::string> events;
    bool                     fail_ccb = false;
};

scc::ChainBackend ordered_backend(OrderedCard& oc) {
    scc::ChainBackend b{};
    b.num_tpc    = kNumTpc;
    b.compile_fn = [](const std::vector<ge::ChainOpSpec>& ops, const ge::ChainBuildOptions& o,
                      ge::CompiledChainImages& out, std::string* err) {
        return ge::compile_chain_images(ops, sm1_sync(), o, out, err);
    };
    b.launch_async_fn = [&oc](const ge::PreparedChain&, std::string*) {
        oc.events.push_back("chain");
        return true;
    };
    b.wait_chain_fn = [&oc](double, std::string*) {
        oc.events.push_back("wait");
        return true;
    };
    b.submit_ccb_fn = [&oc](const std::vector<uint8_t>& pkt, uint64_t* t, std::string* e) {
        if (oc.fail_ccb) {
            if (e != nullptr) *e = "card refused the CCB";
            return false;
        }
        oc.events.push_back("ccb" + std::to_string(pkt.empty() ? 0u : pkt[0]));
        if (t != nullptr) *t = 1000u + oc.events.size();
        return true;
    };
    b.wait_target_fn = [&oc](uint64_t, double, std::string*) {
        oc.events.push_back("target");
        return true;
    };
    return b;
}

// Events with each run of chain launches folded to one "chains".
std::vector<std::string> folded(const std::vector<std::string>& ev) {
    std::vector<std::string> out;
    for (const auto& e : ev) {
        const std::string f = (e == "chain") ? "chains" : e;
        if (f == "chains" && !out.empty() && out.back() == "chains") continue;
        out.push_back(f);
    }
    return out;
}

struct OrderedSetup {
    Fixture            f;
    Plan               p;
    ge::PreparedLaunch stranger{};
    std::vector<bool>  ordered_seg;
};

void make_ordered_setup(OrderedSetup& s) {
    s.p = make_plan(s.f);
    s.p.normal[3][1].ops.push_back(&s.stranger);  // seg 3 (plan seg 4) carries the raw group
    s.ordered_seg = std::vector<bool>(s.p.host_seg.size(), false);
    s.ordered_seg[2] = true;                      // plan seg 2: the attention plan; plan seg 5 (MoE) is not ordered
}

q4::TpStepChainInputs ordered_inputs(const q4::TpStepChainRecord& rec, const OrderedSetup& s, const scc::SumChainCard& c,
                                     const scc::ChainBackend& back, uint32_t cards, uint32_t rows, uint32_t& compiled) {
    q4::TpStepChainInputs in{};
    in.rec         = &rec;
    in.host_seg    = &s.p.host_seg;
    in.ordered_seg = &s.ordered_seg;
    in.ordered_raw = true;
    if (cards > 1u) {
        in.plan           = sum_plan(cards);
        in.plan.max_rows  = rows;
        in.plan.sum_elems = rows * 2048u;
    }
    in.card       = &c;
    in.opts.order = scc::StepListOrder::kDeps;
    in.backend    = &back;
    in.world      = cards;
    in.chain_opts.in_chain_sob_reset = true;
    in.compile_raw = [&compiled](q4::TpRawGroup& g, std::string* e) {
        if (!g.ordered) {
            if (e != nullptr) *e = "the raw group was not marked ordered";
            return false;
        }
        g.pkt.assign(256u, 7u);  // the ordered group CCB (tag 7)
        g.barriers = 1u;
        ++compiled;
        return true;
    };
    return in;
}

void check_ordered(uint32_t cards, uint32_t rows, const char* kind) {
    const std::string n = std::string(kind) + " " + std::to_string(rows) + " rows, " + std::to_string(cards) + " cards";
    OrderedSetup      s;
    make_ordered_setup(s);
    const auto  rec      = record(s.f, s.p, cards > 1u);
    uint32_t    prepared = 0u, compiled = 0u, aborts = 0u;
    OrderedCard oc;
    auto        c = make_card(cards, prepared);
    c.abort_collective_fn = [&aborts](const std::string&) { ++aborts; };
    const auto back = ordered_backend(oc);
    const auto in   = ordered_inputs(rec, s, c, back, cards, rows, compiled);
    q4::TpStepChain tc;
    tc.arena.init_cpu(1u << 20u);
    std::string err;
    check(q4::build_tp_step_chain(in, tc, &err) && compiled == 1u && tc.ordered == 2u && tc.stops == 2u,
          n + ": builds, the attention plan and the raw group ordered, 2 stops a step (" + err + ")");
    const std::vector<std::vector<uint8_t>> attn{std::vector<uint8_t>(256u, 1u), std::vector<uint8_t>(256u, 2u)};
    std::vector<size_t>                     host_calls;
    uint32_t                                raw_calls = 0u;
    bool                                    demoted   = false;
    auto host  = [&](size_t seg) { host_calls.push_back(seg); return true; };
    auto raw   = [&](q4::TpRawGroup&) { ++raw_calls; return true; };
    auto pkts  = [&](size_t seg) -> const std::vector<std::vector<uint8_t>>* {
        return (seg == 2u && !demoted) ? &attn : nullptr;
    };
    scc::ChainQueue q;
    check(q4::run_tp_step_chain(tc, c, q, back, 1000.0, host, raw, pkts, &err), n + ": a step runs (" + err + ")");
    // One card has no sum after plan seg 4, so its empty tail goes and the KV group is the last item before the MoE
    // stop: the target wait alone covers it.
    const std::vector<std::string> want =
        (cards > 1u) ? std::vector<std::string>{"chains", "ccb1", "ccb2", "chains", "ccb7", "chains", "wait", "target",
                                                "chains", "wait"}
                     : std::vector<std::string>{"chains", "ccb1", "ccb2", "chains", "ccb7", "wait", "target", "chains",
                                                "wait"};
    check(folded(oc.events) == want && host_calls == std::vector<size_t>{5u} && raw_calls == 0u && tc.last_stops == 2u,
          n + ": attention packets and the KV group in order with no drain; one wait (chains, then the ordered target) "
              "before the MoE and one at the end");
    check(prepared == ((cards > 1u) ? 3u * scc::step_list_sum_parts(rows * 2048u, 65536u) : 0u),
          n + ": every sum part staged once a step");
    oc.events.clear();
    host_calls.clear();
    demoted = true;
    const std::vector<std::string> want_demoted =
        (cards > 1u) ? std::vector<std::string>{"chains", "wait", "chains", "ccb7", "chains", "wait", "target", "chains",
                                                "wait"}
                     : std::vector<std::string>{"chains", "wait", "chains", "ccb7", "wait", "target", "chains", "wait"};
    check(q4::run_tp_step_chain(tc, c, q, back, 1000.0, host, raw, pkts, &err) &&
              host_calls == std::vector<size_t>{2u, 5u} && tc.last_stops == 3u && folded(oc.events) == want_demoted,
          n + ": a demoted attention plan falls back to a drain and its host step");
    q4::TpStepChain again;
    again.arena.init_cpu(1u << 20u);
    bool same = q4::build_tp_step_chain(in, again, &err) && again.items.size() == tc.items.size();
    for (size_t i = 0u; same && i < tc.items.size(); ++i) {
        same = again.items[i].ordered == tc.items[i].ordered && again.items[i].host_seg == tc.items[i].host_seg &&
               again.items[i].raw == tc.items[i].raw && again.items[i].n_chains == tc.items[i].n_chains;
    }
    check(same, n + ": a dropped chain rebuilt from its record has the same items");
    oc.fail_ccb = true;
    oc.events.clear();
    demoted = false;
    err.clear();
    check(!q4::run_tp_step_chain(tc, c, q, back, 1000.0, host, raw, pkts, &err) && aborts == 1u &&
              err.find("ordered") != std::string::npos && err.find("item 1") != std::string::npos &&
              folded(oc.events) == std::vector<std::string>{"chains", "wait"},
          n + ": a refused ordered submit waits for what is in flight, stops the peers and names the item (" + err + ")");
}

// Value 2 (no ordered inputs) keeps every host item a stop: the q4chain form.
void check_ordered_off() {
    OrderedSetup s;
    make_ordered_setup(s);
    const auto  rec      = record(s.f, s.p, true);
    uint32_t    prepared = 0u, compiled = 0u;
    OrderedCard oc;
    const auto  c    = make_card(4u, prepared);
    const auto  back = ordered_backend(oc);
    auto        in   = inputs(rec, s.p.host_seg, c, back, compiled);
    q4::TpStepChain tc;
    tc.arena.init_cpu(1u << 20u);
    std::string err;
    check(q4::build_tp_step_chain(in, tc, &err) && tc.ordered == 0u && tc.stops == 4u, "value 2: no ordered item, 4 stops");
    std::vector<size_t> host_calls;
    scc::ChainQueue     q;
    const bool ran = q4::run_tp_step_chain(tc, c, q, back, 1000.0,
                                           [&](size_t sg) { host_calls.push_back(sg); return true; },
                                           [](q4::TpRawGroup&) { return true; }, &err);
    check(ran && host_calls == std::vector<size_t>{2u, 5u} && tc.last_stops == 4u &&
              std::count(oc.events.begin(), oc.events.end(), "ccb7") == 0,
          "value 2: drains before every host item, the raw group through the host");
}

}  // namespace

// The runner's hook points (they must survive base updates): the switch read only through the core, each segment
// recorded before its compile, the chain attached after the plan is cached, the step run as chains only when every
// rank holds one, today's loop untouched otherwise.
void check_runner_hooks() {
    std::ifstream f(std::string(BANZ_SRC_DIR) + "/tools/banz_qwen4_tp_runner.cpp");
    std::stringstream ss;
    ss << f.rdbuf();
    const std::string src = ss.str();
    check(!src.empty(), "the runner source is readable");
    const char* hooks[] = {
        "banz::core::chain::tp_step_chain_mode()",
        "banz_qwen4_tp::record_tp_segment(pchain_reg, async_stream.staged_barriers,",
        "if (record_step_chain) attach_step_chain(*plan, step_rec, B, kDecodeRun);",
        "const bool ran_chain = step_chain_go(sp);",
        "if (record_step_chain_v) attach_step_chain(*plan, step_rec_v, T, kVerifyRun);",
        "ar_after && geom.tp_size > 1u, step_rule, step_rec_v);",
        "if (!run_plan(*plan, B, kv_len, kDecodeRun)) return refuse_step(",
        "if (!run_plan(*plan, T, max_kv, kVerifyRun)) return false;",
        "if (step_bind_state <= 0) return false;",
        "comm->ksob[geom.rank].ready() && !step_queue.faulted()",
        "const bool all = step_chain_vote(ok);",
        "inline constexpr const char* kTensorOnlyKernels[] = {",
        "ar_after && geom.tp_size > 1u, step_rule, step_rec);",
        "note_step_chain(rows, ran_chain, sp, how);",
        "tie_tp_step_chains(step_link, card.chain_pool_budget_shared(), step_plans,",
        "the step chain needs BANZ_CHAIN_POOL_BUDGET=1",
        "tc.arena.set_budget(card.chain_pool_budget());",
        "if (!sp.step_chain && sp.step_rec) attach_step_chain(sp, *sp.step_rec, rows, how);",
        "banz_qwen4_tp::stamp_tp_step_chain(*sp.step_chain, card.chain_pool_budget());",
        "core step chain count %s B=%u plan_steps=%llu chain_steps=%llu chains=%llu",
        "for (size_t s = 0; !ran_chain && s < nseg; ++s) {",
        "sp.step_chain.reset();",
        // q4attn: value 3 orders the resident attention plans and the KV write groups on the step chain's queue.
        "const bool ordered = banz::core::chain::step_list_ordered_hosts(step_chain_mode);",
        "in.ordered_seg         = &ordered_seg;",
        "if (g.ordered) return compile_ordered_raw(g, e);",
        "if (!banz::core::chain::build_ordered_group_ccb(card, g.ops, g.pkt, e)) return false;",
        "return attn_ready ? &seg.attn_plan->seg_pkts : nullptr;",
        "host_steps=%u raw_groups=%zu arena_used=%zu arena_bytes=%zu rank_arena_bytes=%zu ",
        "pool_drops=%llu ordered=%u stops=%u\\n",
        "core step chain stops %s B=%u chain_steps=%llu stops=%llu ordered=%llu",
        "the card cannot take ordered CCBs (submit_ccb_fn, wait_target_fn)",
    };
    for (const char* h : hooks) check(src.find(h) != std::string::npos, std::string("runner hook: ") + h);
    // Both plan builders (the plain step and the verify block) record their segments and run through one loop.
    const auto count = [&src](const std::string& what) {
        size_t n = 0u;
        for (size_t at = src.find(what); at != std::string::npos; at = src.find(what, at + 1u)) ++n;
        return n;
    };
    check(count("banz_qwen4_tp::record_tp_segment(pchain_reg, async_stream.staged_barriers,") == 2u,
          "both plan builders record their segments");
    check(count("for (size_t s = 0; s < nseg; ++s) {") == 0u, "no plan loop outside run_plan");
    check(count("banz::core::StepScope pool_step(step_bind_state > 0 ? card.chain_pool_budget() : nullptr);") == 2u,
          "both plan runs open a chain pool step");
    check(count("kTpStepChainBudgetBytes") == 0u, "no count cap beside the chain pool budget");
    check(src.find("\"BANZ_CORE_TP_STEP_CHAIN\"") == std::string::npos, "the runner does not read the switch itself");
}

int main() {
    for (const uint32_t cards : {1u, 2u, 4u, 8u}) {
        check_cards(cards, scc::StepListOrder::kBarrier);
        check_cards(cards, scc::StepListOrder::kDeps);
    }
    check_tensor_only_rule();
    check_raw_group();
    check_release();
    check_failed_drain();
    check_pool_budget();
    check_refusals();
    for (const uint32_t cards : {1u, 2u, 4u, 8u}) {
        for (const uint32_t chats : {1u, 2u, 4u, 8u, 12u, 16u}) {
            check_ordered(cards, chats, "plain step");
            check_ordered(cards, chats * 4u, "check of drafts, block 4,");
        }
    }
    check_ordered_off();
    check_runner_hooks();
    std::printf("qwen4_tp_step_chain: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
