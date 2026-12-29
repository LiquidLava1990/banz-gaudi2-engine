// CTest core_mix_stages: the plan of a collapse stage (core/residual/mix_stages.hpp) on one made up stage with no card
// and no model's names: [scatter] [mix] [balance] [norm]. Which ops become one, where the mean squares and the mixes go,
// and each thing that must leave the stage as it was.
#include "banz/core/residual/mix_stages.hpp"

#include <cstdio>
#include <functional>
#include <string>
#include <vector>

namespace {

namespace act = banz::act;
namespace cc  = banz::core::chain;
namespace po  = banz::core::part_ops;
namespace res = banz::core::residual;
using Rec     = banz::OpDispatchRecord;
using Launch  = ge::TpcLaunchParams;
using R       = act::Role;

int g_checks = 0, g_failures = 0;

void check(bool ok, const char* what) {
    ++g_checks;
    if (ok) return;
    ++g_failures;
    std::printf("[FAIL] %s\n", what);
}

constexpr uint32_t kRows = 16u, kWidth = 256u;  // four streams of 64
constexpr uint64_t kArena = 0x100000u, kStep = 0x10000u, kSlabMix = 0x900000u, kSlabMs = 0x980000u;
enum Buf : uint32_t { kX, kMix, kMs, kPre, kPost, kComb, kMean, kQuant, kFrom, kPreIn, kBufs };
enum Op : uint32_t { kScatter, kMixOp, kBalance, kNorm, kOps };

uint64_t at(uint32_t buffer) { return kArena + buffer * kStep; }
ge::BlockTpcTensor f32(uint64_t va, uint32_t a, uint32_t b) { return ge::make_tpc_tensor_2d(va, ge::kTpcDtFp32, a, b); }
ge::BlockTpcTensor bf(uint64_t va, uint32_t a, uint32_t b) { return ge::make_tpc_tensor_2d(va, ge::kTpcDtBf16, a, b); }

bool is_mix(std::string_view op) { return op == "mix"; }
bool is_scatter(std::string_view op) { return op == "scatter"; }
bool balance_of(std::string_view mix, std::string_view op) { return mix == "mix" && op == "balance"; }
bool norm_of(std::string_view balance, std::string_view op) { return balance == "balance" && op == "norm"; }
std::string key_of(int32_t layer, std::string_view op) { return std::to_string(layer) + "." + std::string(op); }

struct Stage {
    res::MixStages          part{res::StreamMixForm{{}, "balance", is_mix, key_of}, {"made up", balance_of, norm_of, is_scatter}};
    std::vector<Rec>        ops;
    act::ActivationPlan     aplan;
    std::vector<Launch>     launches;
    banz::LiveStepBuffers   bufs;
    res::MixPlan            built;
    res::MixStages::Wants   want{true, true, true, true, false, 1u, 1u};
    res::MixStages::Counts  n;
    size_t                  first_op = 0u;

    Stage() {
        part.ready = part.kernels_ready = true, part.init_rank = 1u;
        part.ms = {0x10u, 1u, false}, part.sinkhorn = {0x20u, 2u, false}, part.hc_norm = {0x30u, 3u, false};
        part.hc_mixes_tpc = {0x40u, 4u, false}, part.mhc_post = {0x50u, 5u, false};
        part.scratch_mixes_va = kSlabMix, part.scratch_mixes_bytes = 0x10000u, part.scratch_ms_va = kSlabMs, part.scratch_ms_bytes = 0x1000u;
        part.by_key["2.mix"] = {"2.mix", 0x60u, 0x70u, 24u, kWidth};
        aplan.buffers.resize(kBufs);
        for (uint32_t b = 0u; b < kBufs; ++b) aplan.buffers[b].offset = b * kStep, aplan.buffers[b].bytes = kStep;
        op("scatter", {}, {{"y", kX}}), op("mix", {{"x", kX}}, {{"mixes", kMix}, {"ms", kMs}});
        op("balance", {{"mixes_t", kMix}, {"ms", kMs}}, {{"pre", kPre}, {"post", kPost}, {"comb", kComb}});
        op("norm", {{"x", kX}, {"pre", kPreIn}}, {{"out", kMean}, {"out_q", kQuant}});
        launches = {scatter(), mix(), balance(), norm()};
        bufs.tpc_params_cb = [this](const Rec& r, Launch& p, std::string*) {
            const uint64_t kernel = p.kernel_text_hbm_va;
            p = launches[r.dispatch_idx], p.kernel_text_hbm_va = kernel;
            return true;
        };
    }
    Stage(const Stage&) = delete;
    Stage& operator=(const Stage&) = delete;

    using Binds = std::vector<std::pair<const char*, uint32_t>>;
    void op(const char* name, const Binds& in, const Binds& out) {
        Rec r{};
        r.op_name = name, r.dispatch_idx = uint32_t(ops.size()), r.layer_idx = 2, r.op_kind = banz::StepOpKind::TPC, r.rows = kRows;
        ops.push_back(r), aplan.records.emplace_back();
        for (const auto& [io, role] : {std::pair{&in, R::In}, std::pair{&out, R::Out}}) {
            for (const auto& [param, buffer] : *io) {
                act::ParamBinding b;
                b.param = param, b.role = role, b.buffer = buffer;
                aplan.records.back().params.push_back(b);
            }
        }
    }
    static Launch scatter() {
        Launch p;
        auto   y = bf(at(kX), kWidth / 4u, 4u);
        y.dim_2_size = kRows, y.dim_2_stride = kWidth;
        p.tensors = {bf(at(kFrom), 8u, 8u), bf(at(kFrom), 8u, 8u), f32(at(kFrom), 8u, 8u), f32(at(kFrom), 8u, 8u), y}, p.srfs = {0u, 0u};
        return p;
    }
    static Launch mix() {
        Launch p;
        p.tensors = {bf(at(kX), kWidth, kRows), f32(0x60u, kWidth, 24u), f32(at(kMix), kRows, 24u), f32(at(kMs), kRows, 1u)}, p.srfs = {1u};
        return p;
    }
    static Launch balance() {
        Launch p;
        p.tensors = {f32(at(kMix), kRows, 24u), f32(at(kMs), kRows, 1u), f32(0x1000u, 3u, 1u), f32(0x2000u, 24u, 1u),
                     f32(at(kPre), kRows, 4u), f32(at(kPost), kRows, 4u), f32(at(kComb), kRows, 16u)};
        p.srfs    = {1u, 2u, 3u, 4u, 20u};
        return p;
    }
    static Launch norm() {
        Launch p;
        p.tensors      = {bf(at(kX), kWidth, kRows), f32(at(kPreIn), kRows, 4u), bf(0x3000u, kWidth / 4u, 1u), bf(at(kMean), kWidth / 4u, kRows),
                          bf(at(kQuant), kWidth / 4u, kRows)};
        p.srfs         = {9u, 7u};
        p.grid_size[0] = kRows, p.box_size[0] = 1u;
        return p;
    }
    void plan() {
        built.size_for(ops);
        res::MixStages::Planning s{bufs, ops, aplan, kArena, first_op, want, built};
        part.fill_plan(s);
        n = s.n;
    }
    uint8_t role(Op o) const { return built.role_for(ops[o]); }
    // What the plan runs instead of the op, twelve empty tensors when nothing.
    Launch run(Op o) const {
        Launch none;
        none.tensors.resize(12u), none.srfs.resize(7u);
        const res::FusedOpEntry* e = built.fused_entry_for(ops[o]);
        return e != nullptr && e->tpc.tensors.size() >= 3u ? e->tpc : none;
    }
};

void test_whole_stage() {
    Stage s;
    s.plan();
    check(s.n.stages == 1u && s.n.fused == 1u && s.n.ms_fused == 1u && s.n.redir == 0u, "one stage, everything fused");
    check(s.role(kScatter) == res::kRoleFusedMsPost && s.role(kMixOp) == res::kRoleExpandMmeOnly &&
              s.role(kBalance) == res::kRoleFusedSinkhorn && s.role(kNorm) == res::kRoleFusedNormSerial, "the scatter sums, the norm balances");
    const Launch norm = s.run(kNorm);
    check(norm.tensors.size() == 12u && norm.srfs == std::vector<uint32_t>({9u, 23u, 1u, 2u, 3u, 4u, 20u}) &&
              norm.kernel_text_hbm_va == 0x30u, "the norm with the balance's tensors and numbers");
    const Launch post = s.run(kScatter);
    check(post.tensors.size() == 6u && post.srfs[0] == 3u && po::block_va(post.tensors.back()) == at(kMs) && post.grid_size[1] == kRows,
          "the mean squares in the scatter, at their own place");
    check(s.built.post_ms_va_for(kScatter) == at(kMs), "and a part that takes the scatter over can ask");
}

void test_mean_squares() {
    const auto roles = [](const char* what, uint8_t mix, uint8_t norm, const std::function<void(Stage&)>& change) {
        Stage s;
        change(s), s.plan();
        check(s.role(kScatter) == res::kRoleNone && s.role(kMixOp) == mix && s.role(kNorm) == norm, what);
    };
    using namespace banz::core::residual;
    roles("not wanted: beside the matrix job", kRoleExpandOverlap, kRoleFusedNormOverlap, [](Stage& s) { s.want.fuse_ms_post = false; });
    roles("no overlap: behind it", kRoleExpandSerial, kRoleFusedNormSerial, [](Stage& s) { s.want.fuse_ms_post = s.want.overlap = false; });
    roles("a scatter the step never ran", kRoleExpandOverlap, kRoleFusedNormOverlap, [](Stage& s) { s.first_op = 1u; });
    roles("a scatter somebody claims", kRoleExpandOverlap, kRoleFusedNormOverlap,
          [](Stage& s) { s.bufs.op_hooks.skip = [](const Rec& r) { return r.op_name == "scatter"; }; });
    roles("a stream turned before the mix", kRoleExpandOverlap, kRoleFusedNormOverlap,
          [](Stage& s) { s.bufs.op_hooks.lead_pred = [](const Rec& r) { return r.op_name == "mix"; }; });
    roles("a scatter in another mode", kRoleExpandOverlap, kRoleFusedNormOverlap, [](Stage& s) { s.launches[kScatter].srfs[0] = 1u; });
    Stage busy;  // their place lies on what the scatter reads: the slab
    busy.launches[kScatter].tensors[0] = bf(at(kMs), 8u, 8u);
    busy.plan();
    check(busy.n.ms_scratch == 1u && busy.built.post_ms_va_for(kScatter) == kSlabMs, "the slab when their place is taken");
    check(po::block_va(busy.run(kNorm).tensors[6]) == kSlabMs, "the norm reads them there");
}

void test_places() {
    Stage s;  // the mixes lie on the norm's output: both go to the slab
    s.launches[kNorm].tensors[3] = bf(at(kMix), kWidth / 4u, kRows);
    s.plan();
    check(s.n.redir == 1u && s.built.use_scratch_for(s.ops[kMixOp]), "mixes in the way: the slab");
    check(po::block_va(s.run(kNorm).tensors[5]) == kSlabMix, "the norm reads them there");
    Stage tpc;  // no matrix for this layer: the mixing kernel itself writes to the slab
    tpc.part.by_key.clear(), tpc.launches[kNorm].tensors[3] = bf(at(kMix), kWidth / 4u, kRows);
    tpc.plan();
    check(tpc.role(kMixOp) == res::kRoleTpcMixRedirect && po::block_va(tpc.run(kMixOp).tensors[2]) == kSlabMix,
          "the FP32 mixing kernel onto the slab");
    check(po::block_va(tpc.run(kMixOp).tensors[3]) == kSlabMs, "its mean squares too");
    Stage full;
    full.launches[kNorm].tensors[3] = bf(at(kMix), kWidth / 4u, kRows), full.part.scratch_mixes_bytes = 16u;
    full.plan();
    check(full.n.va_blocked == 1u && full.n.fused == 0u && full.role(kNorm) == res::kRoleNone, "no room there: today's ops");
    Stage hit;
    hit.launches[kBalance].tensors[5] = f32(at(kX), kRows, 4u);
    hit.plan();
    check(hit.n.va_blocked == 1u && hit.role(kNorm) == res::kRoleNone, "an output on the stream: today's ops");
}

void test_plain() {
    const auto plain = [](const char* what, uint8_t mix, uint8_t balance, const std::function<void(Stage&)>& change) {
        Stage s;
        s.want.fuse_ms_post = false;
        change(s), s.plan();
        check(s.n.fused == 0u && s.role(kMixOp) == mix && s.role(kBalance) == balance && s.role(kNorm) == res::kRoleNone, what);
    };
    using namespace banz::core::residual;
    plain("no fusing wanted", kRoleExpandOverlap, kRoleOverlapSinkhorn, [](Stage& s) { s.want.fuse_sinkhorn = false; });
    plain("another layer's norm", kRoleExpandOverlap, kRoleOverlapSinkhorn, [](Stage& s) { s.ops[kNorm].layer_idx = 3; });
    plain("fewer rows in the norm", kRoleExpandOverlap, kRoleOverlapSinkhorn, [](Stage& s) { s.ops[kNorm].rows = 4u; });
    plain("a norm of another type", kRoleExpandOverlap, kRoleOverlapSinkhorn, [](Stage& s) { s.launches[kNorm].tensors[1] = bf(at(kPreIn), kRows, 4u); });
    plain("a balance somebody claims", kRoleExpandSerial, kRoleNone,
          [](Stage& s) { s.bufs.op_hooks.replace_pred = [](const Rec& r) { return r.op_name == "balance"; }; });
    plain("not in the chain", kRoleReplaceOnly, kRoleNone, [](Stage& s) { s.want.fuse_sinkhorn = s.want.in_chain = false; });
    plain("too few rows for the matrix job", kRoleNone, kRoleNone, [](Stage& s) { s.want.fuse_sinkhorn = false, s.want.min_rows = 99u; });
}

// The norm another part already took into the chain (FP8 rows out) keeps that part's launch.
void test_upstream_norm() {
    Stage s;
    s.bufs.op_hooks.expand_pred = [](const Rec& r) { return r.op_name == "norm"; };
    s.bufs.op_hooks.expand_fn   = [](const Rec&, uint8_t, std::vector<ge::MmeDescriptorTemplate>&, std::vector<ge::ChainOpSpec>& ops, uint64_t&,
                                   uint8_t&, std::string*) {
        ge::ChainOpSpec o{};
        o.engine_group = ge::kScalGroupTpc, o.tpc = Stage::norm();
        o.tpc.kernel_text_hbm_va = 0x30u, o.tpc.srfs[1] = 9u;
        o.tpc.tensors[4]            = ge::make_tpc_tensor_2d(at(kQuant), ge::kTpcDtFp8_143, kWidth / 4u, kRows);
        o.tpc.tensors[4].dim_2_size = 2u, o.tpc.tensors[4].dim_2_stride = 0x800u;
        ops.push_back(o);
        return true;
    };
    s.plan();
    check(s.n.fp8 == 1u && s.run(kNorm).srfs[1] == 25u, "the FP8 form with the balance in it");
}

}  // namespace

int main() {
    test_whole_stage();
    test_mean_squares();
    test_places();
    test_plain();
    test_upstream_norm();
    std::printf("core_mix_stages: %d checks, %d failed\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
