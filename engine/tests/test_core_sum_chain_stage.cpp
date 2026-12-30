// CTest core_sum_chain_stage: a planned chain with sums built, staged and launched for a made up model on 2, 4 and 8
// cards. The launches equal a plain walk over the plan (stitch, sum, stitch) on random models; every image is staged
// host patched with one binding a sum; a refusal anywhere gives back what was staged; a chain with more sums than
// doorbell credits is refused; one step stages the sends, patches, launches and commits in that order, and names the
// part that refused. Model free.
#include "fake_sum_card.hpp"

#include "banz/core/chain/sum_chain_stage.hpp"

#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

namespace sc = banz::core::chain;
using banz::testing::CardLog;
using banz::testing::kHbm;
using banz::testing::kNumTpc;
using banz::testing::make_card;
using banz::testing::sm1_sync;

int g_checks   = 0;
int g_failures = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (ok) return;
    ++g_failures;
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
}

constexpr uint64_t kPart  = kHbm + 0x3000000ull;
constexpr uint64_t kTotal = kHbm + 0x3800000ull;

struct Chain {
    std::vector<uint8_t> tpc_cpu_copy;
    banz::core::HostEcbSlice tpc_host_slice{};
    banz::core::HostEcbSlice mme_host_slice{};
    uint8_t*                 tpc_host_ptr = nullptr;
    uint8_t*                 mme_host_ptr = nullptr;
    ge::PreparedChain    prepared{};
    sc::StepListNoPatch  patches{};
    uint32_t             op_count = 0u, tpc_op_count = 0u, mme_op_count = 0u, barrier_count = 0u;
    bool                 valid = false;
    uint8_t*             tpc_mutable_ptr() noexcept { return tpc_host_ptr; }
};

struct Segment : sc::SumChainSegment {
    Chain    chain{};
    uint32_t sublayers = 0u;
};

sc::SumChainPlan make_plan(uint32_t cards, uint32_t rows, uint32_t sums) {
    sc::SumChainPlan p{};
    p.world_size       = cards;
    p.sums_per_step    = sums;
    p.max_rows         = 8u;
    p.ring_banks       = 128u;
    p.max_sum_bytes    = 65536u;
    p.sum_elems        = rows * 2048u;
    p.num_tpc          = kNumTpc;
    p.sobs             = sc::SumChainSobs{13, 14, 15};
    p.point[0]         = sc::SumChainBuffer{kPart, kTotal};
    p.point[1]         = sc::SumChainBuffer{kPart + 0x10000u, kTotal + 0x10000u};
    p.reduce.hbm_va    = kHbm;
    p.reduce.code_hash = 0xC0DEu;
    return p;
}

// A made up model: 1 to 4 launches a sublayer, some already ordered by the model, one tensor at the layer's address.
struct Model {
    uint32_t              seed         = 0u;
    int                   refuse_step  = -1;  // the sublayer call that refuses
    int                   refuse_scan  = -1;  // the scan call that refuses
    bool                  drop_binding = false;
    const sc::ChainBackend* back       = nullptr;
    int                   steps = 0, scans = 0;
    std::vector<std::vector<ge::ChainOpSpec>> seen;

    static std::vector<ge::ChainOpSpec> launches(uint32_t seed, const sc::SumChainStepEntry& st) {
        std::mt19937 rng(seed * 7919u + st.layer_id * 31u + static_cast<uint32_t>(st.kind));
        std::vector<ge::ChainOpSpec> out(1u + rng() % 4u);
        for (uint32_t i = 0u; i < out.size(); ++i) {
            ge::ChainOpSpec& op       = out[i];
            op.engine_group           = ge::kScalGroupTpc;
            op.tpc.kernel_text_hbm_va = kHbm + 0x100000ull * (1u + rng() % 9u);
            op.tpc.code_hash          = 0xA000u + rng() % 9u;
            op.tpc.grid_size[0]       = 24u;
            op.tpc.srfs               = {static_cast<uint32_t>(rng() % 100u)};
            op.tpc.tensors.push_back(
                ge::make_tpc_tensor_2d(sc::make_sum_layer_a_sentinel(st.layer_id), ge::kTpcDtBf16, 2048u, 4u));
            if (i > 0u && rng() % 2u == 0u) {
                op.wait_sob_mask            = 1u << (i - 1u);
                out[i - 1u].signal_after    = true;
                out[i - 1u].signal_sob_slot = static_cast<uint8_t>(i - 1u);
            }
        }
        return out;
    }

    bool sublayer(Segment& seg, const sc::SumChainStepEntry& st, std::vector<ge::ChainOpSpec>& ops, std::string* err) {
        if (steps++ == refuse_step) return *err = "sublayer refused", false;
        ops = launches(seed, st);
        ++seg.sublayers;
        return true;
    }
    ge::ChainBuildOptions options(const Segment&) const { return sc::step_chain_options({}); }
    bool compile(Segment&, const std::vector<ge::ChainOpSpec>& ops, const ge::ChainBuildOptions& opts,
                 ge::CompiledChainImages& out, std::string* err) {
        seen.push_back(ops);
        if (!ge::compile_chain_images(ops, sm1_sync(), opts, out, err)) return false;
        if (drop_binding) out.roce_inchain_ar_bindings.pop_back();
        return true;
    }
    bool scan(Segment& seg, ge::CompiledChainImages& img, std::string* err) {
        if (scans++ == refuse_scan) return *err = "scan refused", false;
        seg.chain.prepared.mme_scal_buf = reinterpret_cast<decltype(seg.chain.prepared.mme_scal_buf)>(&g_checks);
        return sc::scan_sum_chain_sites(img.tpc_img, img.tpc_stat_chunks, img.tpc_eng_off_chunks, kNumTpc, 2u,
                                        seg.va_sites, err);
    }
};

struct Rig {
    CardLog                  log;
    sc::SumChainCard         card;
    sc::ChainBackend         back{};
    banz::core::HostEcbArena arena;
    uint32_t                 freed = 0u;

    explicit Rig(uint32_t cards) : card(make_card(cards, cards - 1u, log)) {
        back.num_tpc           = kNumTpc;
        back.free_hbm_chain_fn = [this](ge::PreparedChain&) { ++freed; };
        check(arena.init_cpu(64u << 20u), "arena");
    }
};

std::vector<sc::SumChainLayer> random_layers(std::mt19937& rng, uint32_t n) {
    std::vector<sc::SumChainLayer> out(n);
    for (auto& l : out) {
        l.starts_segment  = rng() % 6u == 0u;
        l.split_attn      = rng() % 5u == 0u;
        l.hook_after_attn = rng() % 7u == 0u;
        l.hook_after_sum  = rng() % 7u == 0u;
    }
    return out;
}

// The plain walk the staged launches must equal.
sc::SumSegmentOps plain_walk(const sc::SumChainPlannedSegment& ps, const sc::SumChainPlan& plan,
                             const sc::SumChainCard& card, uint32_t seed) {
    sc::SumSegmentOps out;
    out.sum_specs.reserve(sc::kSumChainMaxSlots);
    uint32_t mask  = 0u;
    bool     after = false;
    for (size_t i = 0u; i < ps.steps.size(); ++i) {
        const auto& st  = ps.steps[i];
        const bool  ffn = st.kind == sc::SumChainStepKind::kFfnAr;
        if (ffn || st.kind == sc::SumChainStepKind::kAttnAr) {
            const uint64_t off = ffn ? 0x10000u : 0u;
            check(sc::append_chain_sum(out.ops, out.sum_specs, card, plan, st.ar_slot, kPart + off, kTotal + off, mask, nullptr), "plain sum");
            after = true;
            continue;
        }
        auto       sub  = Model::launches(seed, st);
        const bool next = i + 1u < ps.steps.size() && (ps.steps[i + 1u].kind == sc::SumChainStepKind::kAttnAr ||
                                                       ps.steps[i + 1u].kind == sc::SumChainStepKind::kFfnAr);
        mask = sc::stitch_into_sum_chain(out.ops, sub, after, next, plan.sobs);
    }
    return out;
}

bool same_image(const std::vector<ge::ChainOpSpec>& ops, const Segment& seg) {
    ge::CompiledChainImages img{};
    return ge::compile_chain_images(ops, sm1_sync(), sc::step_chain_options({}), img, nullptr) &&
           img.tpc_img.size() == seg.chain.prepared.tpc_image_bytes &&
           std::memcmp(img.tpc_img.data(), seg.chain.tpc_host_ptr, img.tpc_img.size()) == 0;
}

void check_random(uint32_t seed) {
    std::mt19937      rng(seed);
    const uint32_t    cards  = 2u << (rng() % 3u);
    const uint32_t    n      = 1u + rng() % 8u;
    const std::string name   = "seed " + std::to_string(seed);
    const auto        plan   = make_plan(cards, 1u + rng() % 8u, 2u * n);
    const auto        layers = random_layers(rng, n);
    Rig               rig(cards);
    rig.card.min_fifo_usable_credits = 2u * (1u + rng() % 8u) + rng() % 2u;
    const uint32_t cap = sc::sum_chain_layer_cap(1u + rng() % 8u, rig.card.min_fifo_usable_credits);
    const auto     planned = sc::plan_sum_chain_segments(layers, cap);
    Model          model{};
    model.seed = seed;
    std::vector<Segment> segs;
    std::string          err;
    const bool ok = sc::stage_sum_chain(planned, plan, rig.card, rig.back, rig.arena, model, segs, &err);
    check(ok && segs.size() == planned.size(), name + ": stages every segment (" + err + ")");
    if (!ok) return;
    size_t host = 0u;
    for (size_t i = 0u; i < segs.size(); ++i) {
        const auto want = plain_walk(planned[i], plan, rig.card, seed);
        check(same_image(want.ops, segs[i]), name + ": image equals the plain walk's");
        check(segs[i].pre_hooks.size() == planned[i].pre_hooks.size() && segs[i].steps.size() == planned[i].steps.size() &&
                  segs[i].ar_bindings.size() == want.sum_specs.size() && segs[i].chain.valid,
              name + ": hooks, steps and one binding a sum");
        for (size_t k = 0u; k < segs[i].ar_src_vas.size(); ++k) {
            check(segs[i].ar_dst_vas[k] - segs[i].ar_src_vas[k] == kTotal - kPart, name + ": a sum's two buffers");
        }
        host += segs[i].chain.prepared.tpc_image_bytes;
    }
    const auto t = sc::sum_chain_totals(segs);
    check(t.sums == 2u * n && t.host_bytes == host && t.card_bytes == 0u && rig.freed == 0u, name + ": totals");
    sc::release_sum_chain(rig.back, segs);
    check(segs.empty() && rig.freed == planned.size(), name + ": release gives every segment back");
}

// Three segments; the refusal of the last gives back the two before it.
void check_refusals() {
    const auto plan    = make_plan(4u, 2u, 6u);
    const auto planned = sc::plan_sum_chain_segments(std::vector<sc::SumChainLayer>(3u), 1u);
    const auto run     = [&](Model m, uint32_t credits, uint32_t want_freed, const std::string& want) {
        Rig rig(4u);
        rig.card.min_fifo_usable_credits = credits;
        std::vector<Segment> segs;
        std::string          err;
        const bool ok = sc::stage_sum_chain(planned, plan, rig.card, rig.back, rig.arena, m, segs, &err);
        check(!ok && segs.empty() && rig.freed == want_freed && err.find(want) != std::string::npos,
              want + ": refused, " + std::to_string(rig.freed) + " given back (" + err + ")");
    };
    Model sub{};
    sub.refuse_step = 5;
    run(sub, 0u, 2u, "sublayer refused");
    Model scan{};
    scan.refuse_scan = 1;
    run(scan, 0u, 1u, "scan refused");
    Model drop{};
    drop.drop_binding = true;
    run(drop, 0u, 0u, "compiled sum bindings");
    run(Model{}, 1u, 0u, "doorbell credits");
}

void check_launch() {
    Rig         rig(4u);
    const auto  plan = make_plan(4u, 2u, 2u);
    Model       model{};
    std::string err;
    std::vector<Segment> segs;
    check(sc::stage_sum_chain(sc::plan_sum_chain_segments(std::vector<sc::SumChainLayer>(1u), 1u), plan, rig.card,
                              rig.back, rig.arena, model, segs, &err), "one segment (" + err + ")");
    std::vector<sc::SumChainSlotPatch> scratch(7u);
    std::string order;
    const auto  go = [&](bool patch_ok, bool launch_ok) {
        order.clear();
        const char* why = sc::launch_sum_segment(
            segs[0], rig.card, plan.sum_elems, scratch,
            [&](const std::vector<sc::SumChainSlotPatch>& p, std::string*) {
                order += "p" + std::to_string(p.size()) + std::to_string(rig.log.prepared) + std::to_string(rig.log.committed);
                return patch_ok;
            },
            [&](std::string*) { return order += "L" + std::to_string(rig.log.committed), launch_ok; }, &err);
        return std::string(why == nullptr ? "ok" : why);
    };
    check(go(true, true) == "ok" && order == "p220L0" && rig.log.committed == 2u, "sends, patch, launch, commit: " + order);
    check(go(false, true) == "patch failed" && order == "p242" && rig.log.committed == 2u, "a refused patch: " + order);
    check(go(true, false) == "launch failed" && rig.log.committed == 2u, "a refused launch commits nothing");
    rig.log.fail_prep = true;
    check(go(true, true) == "send stage failed" && order.empty(), "a refused send stage patches nothing");
    check(!sc::abort_sum_chain(rig.card, &err, "x") && rig.log.last_abort == "send stage refused", "abort with the error");
    err.clear();
    check(!sc::abort_sum_chain(rig.card, &err, "x") && rig.log.last_abort == "x" && rig.log.aborted == 2u, "abort fallback");
    rig.log.fail_prep = false;
    segs[0].ar_src_vas.clear();
    check(go(true, true) == "ok" && order == "p062L2" && scratch.empty(), "no sums: no sends, no commit: " + order);
}

void check_small_parts() {
    check(sc::sum_chain_layer_cap(40u, 0u) == 40u && sc::sum_chain_layer_cap(40u, 61u) == 30u &&
              sc::sum_chain_layer_cap(0u, 0u) == 1u && sc::sum_chain_layer_cap(10u, 61u) == 10u &&
              sc::sum_chain_layer_cap(10u, 1u) == 1u, "layer cap");
    std::vector<ge::ChainOpSpec> ops(3u);
    ops[0].engine_group = ge::kScalGroupTpc;
    ops[0].tpc.tensors.assign(2u, ge::make_tpc_tensor_2d(kHbm + 0x1234567800ull, ge::kTpcDtBf16, 8u, 8u));
    ops[1].engine_group = ge::kScalGroupMme;
    ops[1].mme_addr_a = 1u, ops[1].mme_addr_b = 2u, ops[1].mme_addr_c = 3u, ops[1].mme_addr_cout1 = 4u;
    ops[2].kind         = ge::ChainOpKind::kRoceInChainAr;
    ops[2].mme_addr_a   = 9u;
    uint32_t tpc = 0u, mme = 0u;
    sc::for_each_launch_address(ops, [&](uint64_t& va, bool is_mme) { ++(is_mme ? mme : tpc), va += 0x100000001ull; });
    const auto& t = ops[0].tpc.tensors[1];
    const uint64_t got = t.base_addr_low | (static_cast<uint64_t>(t.base_addr_high) << 32u);
    check(tpc == 2u && mme == 4u && got == kHbm + 0x1234567800ull + 0x100000001ull &&
              ops[1].mme_addr_cout1 == 0x100000005ull && ops[2].mme_addr_a == 9u, "every address of the launches");
}

}  // namespace

int main() {
    for (uint32_t s = 1u; s <= 120u; ++s) check_random(s);
    check_refusals();
    check_launch();
    check_small_parts();
    std::printf("core_sum_chain_stage: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
