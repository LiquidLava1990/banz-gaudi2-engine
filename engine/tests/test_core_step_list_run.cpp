// CTest core_step_list_run: the chains of a step list staged in a Host-ECB arena and run a step at a time. On 2, 4
// and 8 cards: each chain compiles once, its TPC image is host patched (one binding a sum, the sum sites scanned);
// a step stages the sends of each chain's sums through the card's prepare_batch_fn, writes the patches into the image
// (MON_ARM value and the SOB reset address of every sum), launches the chain on the queue and commits the target. A
// failed send stage or launch calls the card's abort and launches nothing more. The switch reads 0, 1, 2 or 3 (off,
// barrier order, dependency order, dependency order with ordered host items); anything else is off. An ordered group
// CCB has fixed bytes. Model free.
#include "fake_sum_card.hpp"

#include "banz/core/chain/ordered_group.hpp"
#include "banz/core/chain/step_list_run.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

namespace sc  = banz::core::chain;

int g_checks   = 0;
int g_failures = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

using banz::testing::CardLog;
using banz::testing::kHbm;
using banz::testing::kNumTpc;
using banz::testing::make_card;
using banz::testing::sm1_sync;

constexpr uint64_t kSubOut = kHbm + 0x3000000ull;

sc::SumChainPlan make_plan(uint32_t cards, uint32_t elems) {
    sc::SumChainPlan p{};
    p.world_size       = cards;
    p.sums_per_step    = 512u;
    p.max_rows         = 80u;
    p.ring_banks       = 128u;
    p.max_sum_bytes    = 65536u;
    p.sum_elems        = elems;
    p.num_tpc          = kNumTpc;
    p.sobs             = sc::SumChainSobs{13, 14, 15};
    p.point[0]         = sc::SumChainBuffer{kSubOut, kSubOut};
    p.point[1]         = sc::SumChainBuffer{kSubOut, kSubOut};
    p.reduce.hbm_va    = kHbm;
    p.reduce.code_hash = 0xC0DEu;
    return p;
}

struct Launches {
    uint32_t n         = 0u;
    bool     fail_next = false;
};

sc::ChainBackend make_backend(Launches& l) {
    sc::ChainBackend b{};
    b.num_tpc    = kNumTpc;
    b.compile_fn = [](const std::vector<ge::ChainOpSpec>& ops, const ge::ChainBuildOptions& opts,
                      ge::CompiledChainImages& out, std::string* err) {
        return ge::compile_chain_images(ops, sm1_sync(), opts, out, err);
    };
    b.launch_async_fn = [&l](const ge::PreparedChain&, std::string* err) {
        if (l.fail_next) {
            if (err != nullptr) *err = "launch refused";
            return false;
        }
        ++l.n;
        return true;
    };
    b.wait_chain_fn = [](double, std::string*) { return true; };
    return b;
}

sc::StepListOp tpc_launch(uint32_t id) {
    sc::StepListOp s{};
    s.op.engine_group           = ge::kScalGroupTpc;
    s.op.tpc.kernel_text_hbm_va = kHbm + 0x100000ull * (id + 1u);
    s.op.tpc.code_hash          = 0xA000u + id;
    s.op.tpc.grid_size[0]       = 24u;
    s.op.tpc.box_size[0]        = 1u;
    s.op.tpc.srfs               = {id};
    s.op.tpc.tensors.push_back(ge::make_tpc_tensor_2d(kSubOut, ge::kTpcDtBf16, 2048u, 4u));
    return s;  // unknown footprint: waits on all
}

std::vector<sc::StepListPiece> pieces(uint32_t n_sums) {
    std::vector<sc::StepListPiece> out;
    for (uint32_t i = 0u; i < n_sums; ++i) {
        sc::StepListPiece p{};
        p.groups.push_back({tpc_launch(2u * i), tpc_launch(2u * i + 1u)});
        p.sum_after = true;
        out.push_back(std::move(p));
    }
    sc::StepListPiece tail{};
    tail.groups.push_back({tpc_launch(999u)});
    out.push_back(std::move(tail));
    return out;
}

uint32_t rd32(const uint8_t* p, uint32_t off) {
    uint32_t v = 0u;
    std::memcpy(&v, p + off, sizeof(v));
    return v;
}

void check_run(uint32_t cards, uint32_t elems, uint32_t want_chains, uint32_t want_sums) {
    const std::string n = std::to_string(cards) + " cards " + std::to_string(elems / 2048u) + " rows";
    CardLog           log;
    Launches          launches;
    const auto        card = make_card(cards, cards - 1u, log);
    const auto        back = make_backend(launches);
    sc::StepListOptions o{};
    o.order          = sc::StepListOrder::kBarrier;
    o.sums_per_chain = 8u;
    std::vector<sc::StepListChain> chains;
    std::string                    err;
    if (!sc::build_step_list_chains(pieces(6u), make_plan(cards, elems), card, o, chains, &err)) {
        check(false, n + ": builds (" + err + ")");
        return;
    }
    banz::core::HostEcbArena arena;
    check(arena.init_cpu(1u << 20u), n + ": arena");
    std::vector<sc::StepListStaged> staged;
    ge::ChainBuildOptions           copts{};
    copts.in_chain_sob_reset = true;
    const bool ok = sc::stage_step_list_chains(chains, back, arena, copts, cards, staged, &err);
    check(ok && staged.size() == want_chains, n + ": stages " + std::to_string(want_chains) + " chains (" + err + ")");
    if (!ok) return;
    uint32_t sums = 0u;
    bool     writable = true;
    for (const auto& s : staged) {
        sums += static_cast<uint32_t>(s.ar_bindings.size());
        writable &= s.chain.tpc_writable() && s.ar_src_vas.size() == s.ar_bindings.size();
    }
    check(sums == want_sums && writable, n + ": one binding a sum, host patched TPC images");
    sc::ChainQueue q;
    sc::StepWalk   w(back, q, {});
    if (!sc::launch_step_list_chains(staged.data(), staged.size(), card, w, &err)) {
        check(false, n + ": launch (" + err + ")");
        return;
    }
    check(launches.n == want_chains && q.pending() == want_chains, n + ": every chain launched on the queue");
    check(log.prepared == want_sums && log.committed == want_sums && log.aborted == 0u,
          n + ": every sum staged and committed once");
    bool patched = true;
    for (auto& s : staged) {
        const uint8_t* img = s.chain.tpc_mutable_ptr();
        for (const auto& b : s.ar_bindings) {
            patched &= (rd32(img, b.dw0_value_offsets[0]) & 0xFF000000u) == 0xAB000000u;
            uint64_t reset = 0ULL;
            std::memcpy(&reset, img + b.sob_reset_addr_offset, sizeof(reset));
            patched &= (reset >> 32u) == 0x70u;
        }
    }
    check(patched, n + ": doorbells and SOB reset addresses patched into every chain");
    check(q.drain(back, 1000.0, &err) && q.pending() == 0u, n + ": drain");
    log.fail_prep = true;
    check(!sc::launch_step_list_chains(staged.data(), 1u, card, w, &err) && log.aborted == 1u && launches.n == want_chains,
          n + ": a refused send stage aborts and launches nothing");
    log.fail_prep      = false;
    launches.fail_next = true;
    check(!sc::launch_step_list_chains(staged.data(), 1u, card, w, &err) && log.aborted == 2u,
          n + ": a refused launch aborts");
}

void check_switch() {
    struct Case {
        const char*      v;
        sc::StepListMode want;
    };
    const Case cases[] = {{nullptr, sc::StepListMode::kOff},     {"0", sc::StepListMode::kOff},
                          {"1", sc::StepListMode::kBarrier},     {"2", sc::StepListMode::kDeps},
                          {"3", sc::StepListMode::kDepsOrdered}, {"4", sc::StepListMode::kOff},
                          {"on", sc::StepListMode::kOff}};
    for (const auto& c : cases) {
        if (c.v == nullptr) ::unsetenv("BANZ_CORE_TP_STEP_CHAIN");
        else ::setenv("BANZ_CORE_TP_STEP_CHAIN", c.v, 1);
        check(sc::tp_step_chain_mode() == c.want, std::string("switch value ") + (c.v ? c.v : "unset"));
    }
    ::unsetenv("BANZ_CORE_TP_STEP_CHAIN");
    check(sc::step_list_order_of(sc::StepListMode::kBarrier) == sc::StepListOrder::kBarrier &&
              sc::step_list_order_of(sc::StepListMode::kDeps) == sc::StepListOrder::kDeps &&
              sc::step_list_order_of(sc::StepListMode::kDepsOrdered) == sc::StepListOrder::kDeps,
          "value 3 keeps dependency order inside the chains");
    check(!sc::step_list_ordered_hosts(sc::StepListMode::kOff) && !sc::step_list_ordered_hosts(sc::StepListMode::kBarrier) &&
              !sc::step_list_ordered_hosts(sc::StepListMode::kDeps) &&
              sc::step_list_ordered_hosts(sc::StepListMode::kDepsOrdered),
          "only value 3 puts host items on the ordered queue");
}

// q4attn: a group of prepared launches as one ordered compute0 CCB, built once: one all engine barrier on the card's
// compute completion group, every launch with its own recipe base and its cold static chunks (no host tracker read, so
// the bytes do not depend on what ran before), then the barrier's dispatch, padded to 256 bytes.
struct FakeCompute0 {
    uint32_t cmd_align = 64u;
    uint32_t cg        = 3u;
    uint16_t target    = 7u;
    uint32_t compute_cmd_align() const noexcept { return cmd_align; }
    uint32_t compute_cg_index() const noexcept { return cg; }
    uint16_t compute_barrier_target_all() const noexcept { return target; }
};

void check_ordered_group() {
    std::vector<ge::PreparedLaunch> pl(3u);
    for (uint32_t i = 0u; i < 3u; ++i) {
        pl[i].engine_group       = ge::kScalGroupTpc;
        pl[i].exec_dev_va        = kHbm + 0x10000ull * (i + 1u);
        pl[i].dyn_core_addr      = 0x100u + i;
        pl[i].static_chunks      = static_cast<uint16_t>(9u + i);
        pl[i].warm_static_chunks = 4u;
        pl[i].single_static      = true;
        pl[i].single_dynamic     = true;
        pl[i].eng_offset_chunks  = static_cast<uint16_t>(i);
    }
    pl[2].engine_group = ge::kScalGroupMme;
    const std::vector<const ge::PreparedLaunch*> ops{&pl[0], &pl[1], &pl[2]};
    FakeCompute0         card;
    std::vector<uint8_t> got;
    std::string          err;
    check(sc::build_ordered_group_ccb(card, ops, got, &err), "an ordered group builds (" + err + ")");
    ge::CommandStreamBuilder want;
    want.set_command_alignment(64u);
    const uint8_t all[4] = {ge::kScalGroupMme, ge::kScalGroupTpc, ge::kScalGroupEdma, ge::kScalGroupRtr};
    want.emit_alloc_barrier_v2(3u, 7u, all, 4u, true, true, 1u, false);
    for (const auto* p : ops) {
        want.emit_update_recipe_base0(p->exec_dev_va, &p->engine_group, 1u);
        want.emit_dispatch_ecb_v3(p->engine_group, p->dyn_core_addr, p->static_chunks, p->single_static,
                                  p->single_dynamic, p->eng_offset_chunks);
    }
    want.emit_dispatch_barrier(all, 4u);
    want.pad_to_256();
    check(got == want.bytes() && got.size() % 256u == 0u,
          "one all engine barrier, a recipe base and cold chunks for every launch, 256 byte padded");
    std::vector<uint8_t> again;
    check(sc::build_ordered_group_ccb(card, ops, again, &err) && again == got, "the same bytes on every build");
    check(!sc::build_ordered_group_ccb(card, {}, again, &err) && err.find("empty") != std::string::npos,
          "an empty group is refused");
    check(!sc::build_ordered_group_ccb(card, {&pl[0], nullptr}, again, &err) && err.find("null") != std::string::npos,
          "a null launch is refused");
}

}  // namespace

int main() {
    for (const uint32_t cards : {2u, 4u, 8u}) {
        check_run(cards, 4u * 2048u, 1u, 6u);    // 6 sums, cap 8: one chain
        check_run(cards, 80u * 2048u, 4u, 30u);  // 6 sums x 5 parts = 30, cap 8: 4 chains
    }
    check_switch();
    check_ordered_group();
    {
        CardLog    log;
        Launches   launches;
        const auto card = make_card(4u, 3u, log);
        auto       back = make_backend(launches);
        int        compile_calls = 0;
        const auto base_compile  = back.compile_fn;
        back.compile_fn = [&](const std::vector<ge::ChainOpSpec>& ops, const ge::ChainBuildOptions& opts,
                              ge::CompiledChainImages& out, std::string* err) {
            if (++compile_calls == 2) {
                if (err != nullptr) *err = "injected chain 1 compile failure";
                return false;
            }
            return base_compile(ops, opts, out, err);
        };
        sc::StepListOptions o{};
        o.order          = sc::StepListOrder::kBarrier;
        o.sums_per_chain = 2u;
        std::vector<sc::StepListChain> chains;
        std::string                    err;
        if (sc::build_step_list_chains(pieces(6u), make_plan(4u, 2048u), card, o, chains, &err) && chains.size() >= 2u) {
            banz::core::HostEcbArena arena;
            check(arena.init_cpu(1u << 20u), "rollback test arena");
            std::vector<sc::StepListStaged> staged;
            ge::ChainBuildOptions           copts{};
            copts.in_chain_sob_reset = true;
            const bool ok = sc::stage_step_list_chains(chains, back, arena, copts, 4u, staged, &err);
            check(!ok && staged.empty() && arena.used_bytes() == 0u,
                  "stage_step_list_chains releases host slices of earlier chains on failure");
        } else {
            check(false, "rollback test setup needs >=2 chains");
        }
    }
    std::printf("core_step_list_run: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
