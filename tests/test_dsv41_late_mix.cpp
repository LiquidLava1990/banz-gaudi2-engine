// CTest dsv41_late_mix: BANZ_CORE_LATE_MIX on the hc_mixes hooks (addons/dsv41/runner/banz_dsv41_hc_mixes_mme.hpp). Both stages of a
// layer (attention: the q projection upstream expands is the host; FFN: the router's TPC op behind a plain matrix op)
// go through the real planner and the real chain emission without a card. Checked: which stages turn late and which
// refuse, the split launches (norm without bit 4, the standalone Sinkhorn on the slab's mixes and the fused form's
// outputs), the chain against the verifier with the footprints of the launches, and a lost Sinkhorn failing loudly.
#include "banz_dsv41_hc_mixes_mme.hpp"
#include "banz_pchain_adapter.hpp"

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

using Cache = banz::dsv41::HcMixesMmeCache;
using Rec   = banz::OpDispatchRecord;
using Mode  = ge::ChainBarrierMode;
namespace cc = banz::core::chain;
namespace res = banz::core::residual;

constexpr uint32_t kRows = 16u, kH = 5120u;
constexpr uint64_t kSlabMix = 0x900000000ULL, kSlabMs = 0x901000000ULL;

int g_checks = 0, g_failures = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (ok) return;
    ++g_failures;
    std::printf("[FAIL] %s\n", what.c_str());
}

// Buffer `n` of stage `s`, 16 MiB apart.
uint64_t va(uint32_t s, uint32_t n) { return 0x100000000ULL + (uint64_t(s) * 32u + n) * 0x1000000ULL; }
enum Buf : uint32_t { kX, kPreIn, kW, kOut, kOutQ, kMix, kMs, kScale, kBase, kPre, kPost, kComb, kFn, kNextW, kNextOut, kEnd };

ge::MmeDescriptorTemplate gemm(uint32_t m, uint32_t k, uint32_t n) {
    ge::MmeDescriptorTemplate t{};
    t.key = ge::MmeShapeKey{m, k, n, ge::MmeDType::BF16, 0u, 0u, ge::MmeDType::BF16, 1u};
    return t;
}

Rec rec(const char* name, const char* kernel, banz::StepOpKind kind, uint32_t idx) {
    Rec r{};
    r.op_name         = name;
    r.tpc_kernel_name = kernel;
    r.op_kind         = kind;
    r.dispatch_idx    = idx;
    r.layer_idx       = 3;
    r.rows            = kRows;
    r.tpc_grid_x      = 24u;
    return r;
}

std::vector<Rec> layer_ops() {
    using K = banz::StepOpKind;
    return {rec("mhc_pre_attn_collapse/mix", "mix", K::TPC, 0u),    rec("mhc_pre_attn_collapse/sink", "sink", K::TPC, 1u),
            rec("mhc_pre_attn_collapse/norm", "norm", K::TPC, 2u),  rec("mla_qkv_a_proj", "", K::MME, 3u),
            rec("mhc_pre_ffn_collapse/mix", "mix", K::TPC, 4u),     rec("mhc_pre_ffn_collapse/sink", "sink", K::TPC, 5u),
            rec("mhc_pre_ffn_collapse/norm", "norm", K::TPC, 6u),   rec("router_proj", "", K::MME, 7u),
            rec("moe_route", "route", K::TPC, 8u),                  rec("moe_pack", "pack", K::TPC, 9u)};
}

ge::BlockTpcTensor f32(uint64_t at, uint32_t a, uint32_t b) { return ge::make_tpc_tensor_2d(at, ge::kTpcDtFp32, a, b); }

// The four streams [H, 4, rows].
ge::BlockTpcTensor streams(uint32_t s) {
    ge::BlockTpcTensor t = ge::make_tpc_tensor_2d(va(s, kX), ge::kTpcDtBf16, kH, 4u);
    t.dim_2_size         = kRows;
    t.dim_2_stride       = kH * 4u;
    return t;
}

std::vector<ge::BlockTpcTensor> sink_tensors(uint32_t s) {
    return {f32(va(s, kMix), kRows, 24u), f32(va(s, kMs), kRows, 1u),  f32(va(s, kScale), 3u, 1u), f32(va(s, kBase), 24u, 1u),
            f32(va(s, kPre), kRows, 4u),  f32(va(s, kPost), kRows, 4u), f32(va(s, kComb), kRows, 16u)};
}

// The step's own binder: the standalone Sinkhorn and the router op.
bool bind(const Rec& r, ge::TpcLaunchParams& p, std::string*) {
    const uint32_t s = r.dispatch_idx < 4u ? 0u : 1u;
    if (r.tpc_kernel_name == "sink") {
        p.tensors      = sink_tensors(s);
        p.srfs         = {1u, 2u, 3u, 4u, 20u};
        p.grid_size[0] = 1u;
    } else {
        p.tensors      = {f32(va(s, kNextOut), 384u, kRows), f32(va(s, kEnd), 6u, kRows)};
        p.srfs         = {6u};
        p.grid_size[0] = kRows;
    }
    return true;
}

// Today's fused norm of stage `s`.
ge::TpcLaunchParams fused_norm(uint32_t s) {
    ge::TpcLaunchParams p{};
    p.kernel_text_hbm_va = 0x7000000ULL;
    p.grid_size[0]       = kRows;
    p.tensors            = {streams(s), f32(va(s, kPreIn), kRows, 4u),
                            ge::make_tpc_tensor_2d(va(s, kW), ge::kTpcDtBf16, kH, 1u),
                            ge::make_tpc_tensor_2d(va(s, kOut), ge::kTpcDtBf16, kH, kRows),
                            ge::make_tpc_tensor_2d(va(s, kOutQ), ge::kTpcDtBf16, kH, kRows)};
    for (const auto& t : sink_tensors(s)) p.tensors.push_back(t);
    p.srfs = {9u, 7u | 16u, 1u, 2u, 3u, 4u, 20u};
    return p;
}

res::MixPlan todays_plan(size_t n) {
    res::MixPlan b{};
    b.role_by_dispatch.assign(n, res::kRoleNone);
    b.use_scratch_by_dispatch.assign(n, 0u);
    b.fused_idx_by_dispatch.assign(n, -1);
    for (uint32_t s : {0u, 1u}) {
        b.role_by_dispatch[s * 4u]           = res::kRoleExpandMmeOnly;
        b.role_by_dispatch[s * 4u + 1u]      = res::kRoleFusedSinkhorn;
        b.role_by_dispatch[s * 4u + 2u]      = res::kRoleFusedNormSerial;
        b.fused_idx_by_dispatch[s * 4u + 2u] = static_cast<int32_t>(b.fused_entries.size());
        b.fused_entries.push_back({1u, fused_norm(s)});
    }
    return b;
}

struct Rig {
    Cache                   cache;
    ge::TpcKernelSlot       slot{};
    std::vector<Rec>        ops  = layer_ops();
    res::MixPlan plan = todays_plan(10u);
    ge::MmeDescriptorTemplate mix = banz::core::residual::compile_stream_mix_template(24u, 20480u, kRows).value(), next = gemm(kRows, kH, 384u);

    Rig() {
        slot.loaded = true;
        slot.hbm_va = 0x8000000ULL;
        cache.scratch_mixes_va    = kSlabMix;
        cache.scratch_mixes_bytes = 4096u * 24u * 4u;
        cache.scratch_ms_va       = kSlabMs;
        cache.scratch_ms_bytes    = 16384u;
        cache.model_mixes         = 24u;
    }

    static bool upstream(const Rec& r) { return r.op_name == "mla_qkv_a_proj"; }

    template <typename Untouched>
    size_t turn(const Untouched& untouched) {
        return cache.plan_late_mix([this](const std::string&) { return &slot; }, bind, ops, upstream, untouched, plan);
    }
};

const auto kFree = [](size_t, size_t, uint64_t, uint64_t) { return true; };

struct Chain {
    std::vector<ge::ChainOpSpec>             ops;
    std::vector<banz_pchain::OpMemFootprint> feet;
    uint64_t                                 sig = 1u;
    uint8_t                                  prev = 0xFFu;
};

ge::ChainOpSpec mme_op(const ge::MmeDescriptorTemplate& t, uint64_t a, uint64_t b, uint64_t c, uint8_t prev) {
    ge::ChainOpSpec op{};
    op.engine_group = ge::kScalGroupMme;
    op.wait_before  = prev == ge::kScalGroupTpc ? Mode::kWaitTpc : Mode::kNone;
    op.mme_tmpl     = &t;
    op.mme_addr_a   = a;
    op.mme_addr_b   = b;
    op.mme_addr_c   = c;
    return op;
}

// One stage as the executor walks it: scatter, mixing GEMM, norm, next GEMM (upstream with its rescale), host.
bool emit_stage(Rig& r, Chain& c, uint32_t s, std::string* err) {
    ge::ChainOpSpec scatter{};
    scatter.engine_group     = ge::kScalGroupTpc;
    scatter.wait_before      = c.prev == 0xFFu ? Mode::kNone : Mode::kWaitTpc;
    scatter.tpc.grid_size[0] = kRows;
    scatter.tpc.tensors      = {streams(s)};
    c.ops.push_back(scatter);
    c.ops.push_back(mme_op(r.mix, va(s, kFn), va(s, kX), kSlabMix, ge::kScalGroupTpc));
    c.prev = ge::kScalGroupMme;
    const Rec& norm = r.ops[s * 4u + 2u];
    if (!r.cache.expand_late_norm(*r.plan.fused_entry_for(norm), norm.dispatch_idx, c.prev, c.ops, c.sig, c.prev, err)) {
        return false;
    }
    const auto next = [&]() {
        c.ops.push_back(mme_op(r.next, va(s, kOutQ), va(s, kNextW), va(s, kNextOut), c.prev));
        c.prev = ge::kScalGroupMme;
        if (s == 1u) return true;
        ge::ChainOpSpec rescale{};
        rescale.engine_group     = ge::kScalGroupTpc;
        rescale.wait_before      = Mode::kWaitMme;
        rescale.tpc.grid_size[0] = 24u;
        rescale.tpc.tensors      = {f32(va(s, kNextOut), 384u, kRows), f32(va(s, kEnd), 6u, kRows)};
        c.ops.push_back(rescale);
        c.prev = ge::kScalGroupTpc;
        return true;
    };
    if (s == 1u) next();
    const Rec& host = r.ops[s == 0u ? 3u : 8u];
    return r.cache.expand_late_host(r.plan.late_hosts.at(host.dispatch_idx), c.prev, c.ops, c.sig, c.prev, err, next);
}

// A dense matrix job's bytes from its shape: [m, k] and [k, n] read, [m, n] written.
banz_pchain::OpMemFootprint gemm_foot(const ge::ChainOpSpec& op) {
    const auto&    k   = op.mme_tmpl->key;
    const uint64_t in  = banz_pchain::detail::mme_dtype_bytes(k.dtype), out = banz_pchain::detail::mme_dtype_bytes(k.out_dtype);
    banz_pchain::OpMemFootprint f{};
    f.reads  = {{op.mme_addr_a, op.mme_addr_a + uint64_t(k.m) * k.k * in}, {op.mme_addr_b, op.mme_addr_b + uint64_t(k.k) * k.n * in}};
    f.writes = {{op.mme_addr_c, op.mme_addr_c + uint64_t(k.m) * k.n * out}};
    return f;
}

// Footprints from the launches: a TPC op writes the listed tensors, all it names it reads.
void add_feet(Chain& c, const std::vector<uint32_t>& write_masks) {
    size_t tpc = 0u;
    for (const auto& op : c.ops) {
        c.feet.push_back(op.engine_group == ge::kScalGroupMme
                             ? gemm_foot(op)
                             : banz_pchain::detail::extract_tpc_footprint(op.tpc, write_masks.at(tpc++)));
    }
}

banz_pchain::VerifyResult verify(const Chain& c) {
    std::vector<uint32_t> bars(c.ops.size());
    for (size_t i = 0u; i < bars.size(); ++i) bars[i] = static_cast<uint32_t>(i);
    return banz_pchain::verify_chain_schedule(c.ops, c.feet, bars, 24u, 2u, false, true);
}

void test_plan() {
    Rig r;
    check(r.turn(kFree) == 2u, "both stages turn late");
    check(r.plan.role_for(r.ops[2]) == res::kRoleLateNorm && r.plan.role_for(r.ops[3]) == res::kRoleLateHost &&
              !r.plan.late_hosts.at(3u).own_op, "attention: the expanded q projection is the host");
    check(r.plan.role_for(r.ops[6]) == res::kRoleLateNorm && r.plan.role_for(r.ops[7]) == res::kRoleNone &&
              r.plan.role_for(r.ops[8]) == res::kRoleLateHost && r.plan.late_hosts.at(8u).own_op,
          "FFN: the TPC op behind the plain router GEMM is the host");
    check(r.plan.use_scratch_by_dispatch[0] == 1u && r.plan.use_scratch_by_dispatch[4] == 1u, "mixes go to the slab");
    const auto& n = r.plan.fused_entry_for(r.ops[2])->tpc;
    check(n.tensors.size() == 5u && n.srfs.size() == 2u && n.srfs[1] == 7u, "the norm loses the Sinkhorn and only that");
    const auto& side = r.plan.late_hosts.at(8u).side.tpc;
    check(Cache::tensor_va(side.tensors[0]) == kSlabMix && Cache::tensor_va(side.tensors[1]) == va(1u, kMs) &&
              Cache::tensor_va(side.tensors[4]) == va(1u, kPre) && Cache::tensor_va(side.tensors[6]) == va(1u, kComb),
          "the Sinkhorn reads the slab's mixes and writes the stage's own weights");
}

void test_refusals() {
    Rig busy;
    check(busy.turn([](size_t, size_t, uint64_t at, uint64_t) { return at != va(0u, kPost); }) == 1u &&
              busy.plan.role_for(busy.ops[2]) == res::kRoleFusedNormSerial, "weights touched on the way: today's form");
    Rig alias;
    alias.plan.fused_entries[0].tpc.tensors[3] = ge::make_tpc_tensor_2d(va(0u, kX), ge::kTpcDtBf16, kH, kRows);
    check(alias.turn(kFree) == 1u, "a norm over the streams the mix reads: today's form");
    Rig small;
    small.cache.scratch_mixes_bytes = 64u;
    check(small.turn(kFree) == 0u, "no room for the mixes: today's form");
    Rig far;
    far.ops[7].op_kind = banz::StepOpKind::TPC;
    check(far.turn(kFree) == 1u, "no matrix op behind the norm: today's form");
    Rig other;
    other.plan.fused_entries[1].tpc.tensors[9] = f32(va(1u, kEnd), kRows, 4u);
    check(other.turn(kFree) == 1u, "a Sinkhorn that writes elsewhere than the fused one: today's form");
}

void test_chain() {
    Rig         r;
    Chain       c;
    std::string err;
    r.turn(kFree);
    check(emit_stage(r, c, 0u, &err) && emit_stage(r, c, 1u, &err) && r.cache.late_ledger.idle(), "both stages emit: " + err);
    check(c.ops.size() == 12u, "six launches a stage, got " + std::to_string(c.ops.size()));
    // scatter x | norm out, out_q | Sinkhorn pre, post, comb | host: last tensor
    add_feet(c, {1u, 0x18u, 0x70u, 2u, 1u, 0x18u, 0x70u, 2u});
    const auto v = verify(c);
    check(v.ok, "the late chain is safe: " + v.reason);
    check(v.concurrent_mme_tpc_pairs >= 4u, "mix beside norm and Sinkhorn beside the next GEMM, both stages, got " +
                                                std::to_string(v.concurrent_mme_tpc_pairs));
    c.ops[4].wait_before = Mode::kNone;
    check(!verify(c).ok, "a Sinkhorn that skips the mix is caught");
}

void test_lost_sinkhorn() {
    Rig         r;
    Chain       c;
    std::string err;
    r.turn(kFree);
    const auto& e = *r.plan.fused_entry_for(r.ops[2]);
    check(r.cache.expand_late_norm(e, 2u, 0xFFu, c.ops, c.sig, c.prev, &err), "first norm");
    check(!r.cache.expand_late_norm(e, 6u, c.prev, c.ops, c.sig, c.prev, &err) && !err.empty(),
          "a second norm before the first stage's Sinkhorn fails the step");
}

}  // namespace

// The two orders taking turns in one start (BANZ_CORE_AB).
void test_turns() {
    namespace ab = banz::core::ab;
    check(!cc::late_mix_on(), "off without a word");
    ab::Entry*  e = ab::find(cc::kLateMixEnv);
    std::string why;
    check(e != nullptr && e->open("1", "0", why), "the late mix may take turns");
    if (e == nullptr) return;
    check(cc::late_mix_on(), "side a late");
    e->turn(1u);
    check(!cc::late_mix_on(), "side b today's order");
    e->close();
    check(!cc::late_mix_on(), "closed: off again");
}

int main() {
    test_turns();
    test_plan();
    test_refusals();
    test_chain();
    test_lost_sinkhorn();
    std::printf("dsv41_late_mix: %d checks, %d failed\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
