// CTest core_neighbour_plans: the core parts that let one op do a neighbour's work, on a small made up plan and no card:
// who reads and writes a buffer (core/chain/act_readers.hpp), the dense FP8 GEMMs' left out quant and rescale
// (core/ffn/quant_skip_plan.hpp) and the mixing product's roles and hooks (core/residual/stream_mix.hpp).
#include "banz/core/chain/act_readers.hpp"
#include "banz/core/ffn/quant_skip_plan.hpp"
#include "banz/core/residual/stream_mix.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace {

namespace act = banz::act;
namespace cc  = banz::core::chain;
namespace ffn = banz::core::ffn;
namespace res = banz::core::residual;
using Rec     = banz::OpDispatchRecord;

int g_checks = 0, g_failures = 0;

void check(bool ok, const char* what) {
    ++g_checks;
    if (ok) return;
    ++g_failures;
    std::printf("[FAIL] %s\n", what);
}

act::ParamBinding bound(const char* param, act::Role role, uint32_t buffer) {
    act::ParamBinding b;
    b.param  = param;
    b.role   = role;
    b.buffer = buffer;
    return b;
}

// Ops: 0 writes a | 1 reads a, writes b | 2 reads b as a weight (no arena) | 3 reads b | 4 writes a again | 5 reads a.
// Buffer c lies on the second half of a.
act::ActivationPlan small_plan() {
    using R = act::Role;
    act::ActivationPlan p;
    p.buffers.resize(3u);
    for (uint32_t i = 0u; i < 3u; ++i) p.buffers[i].bytes = 256u;
    p.buffers[1].offset = 1024u;
    p.buffers[2].offset = 128u;
    p.records.resize(6u);
    p.records[0].params = {bound("out", R::Out, 0u)};
    p.records[1].params = {bound("x", R::In, 0u), bound("out", R::Out, 1u)};
    p.records[2].params = {bound("w", R::Weight, 1u)};
    p.records[3].params = {bound("x", R::In, 1u)};
    p.records[4].params = {bound("out", R::Out, 0u)};
    p.records[5].params = {bound("x", R::In, 0u)};
    return p;
}

void test_readers() {
    act::ActivationPlan p = small_plan();
    check(cc::sole_reader(p, 0u, "out") == 1u, "one reader up to the next writer");
    check(cc::sole_reader(p, 1u, "out") == 3u, "a weight is no reader");
    check(cc::sole_reader(p, 0u, "none") == cc::kNoOp && cc::sole_reader(p, 9u, "out") == cc::kNoOp, "no such output");
    p.records[2].params.push_back(bound("y", act::Role::In, 0u));
    check(cc::sole_reader(p, 0u, "out") == cc::kNoOp, "two readers");
    std::vector<size_t> all;
    cc::collect_readers(p, 0u, cc::out_buffer_of(p, 0u, "out"), all);
    check(all == std::vector<size_t>({1u, 2u}), "both of them, not the one behind the next writer");
}

void test_spans() {
    constexpr uint64_t        kArena = 0x1000u;
    const act::ActivationPlan p      = small_plan();
    check(!cc::span_untouched(p, kArena, 1u, 4u, kArena + 1024u, 64u), "read in between");
    check(cc::span_untouched(p, kArena, 2u, 3u, kArena + 1024u, 64u), "a weight use does not count");
    check(!cc::span_untouched(p, kArena, 2u, 3u, kArena + 1024u, 0u), "no bytes: no promise");
    check(cc::span_unwritten(p, kArena, 2u, 4u, kArena + 1024u, 64u), "read only is unwritten");
    check(!cc::span_unwritten(p, kArena, 1u, 5u, kArena + 200u, 64u), "written by op 4");
    check(cc::last_writer_before(p, 0u, 5u, "x") == 4u && cc::last_writer_before(p, 0u, 1u, "x") == 0u, "the nearest writer");
    check(cc::last_writer_before(p, 1u, 1u, "x") == cc::kNoOp, "a step that begins past the writer has none");
    act::ActivationPlan over  = p;
    over.records[2].params    = {bound("out", act::Role::Out, 2u)};
    over.records[4].params    = {};
    check(cc::last_writer_before(over, 0u, 5u, "x") == 2u, "another buffer on the same bytes counts as the writer");
}

Rec rec(const char* name, uint32_t idx, banz::StepOpKind kind) {
    Rec r{};
    r.op_name      = name;
    r.dispatch_idx = idx;
    r.layer_idx    = 2;
    r.rows         = 8u;
    r.op_kind      = kind;
    return r;
}

void test_quant_skip() {
    ffn::QuantSkipPlan plan;
    const Rec          norm = rec("norm", 0u, banz::StepOpKind::TPC), up = rec("up", 1u, banz::StepOpKind::MME);
    plan.size_for(2u);
    plan.produce(norm, 7u, ge::TpcLaunchParams{});
    plan.feed(up, 0x100u, 0x200u);
    ffn::DenseFp8Gemms::DispatchArgs a{};
    check(!plan.apply_to_dispatch(up, a) && plan.find_producer(norm) == nullptr, "nothing before the plan is usable");
    plan.usable = true;
    check(plan.apply_to_dispatch(up, a) && a.skip_input_quant && !a.skip_post_rescale && a.a_f8_va == 0x100u &&
              a.row_scale_va == 0x200u, "a fed GEMM leaves out its quant");
    plan.leave_rescale(up, 0x999u);
    a = {};
    check(plan.apply_to_dispatch(up, a) && a.skip_post_rescale && a.row_scale_va == 0x200u, "and its rescale, on the scales it was fed");
    Rec other       = up;
    other.layer_idx = 3;
    check(!plan.apply_to_dispatch(other, a), "another layer's op at the same place is not it");
}

void test_mix_roles() {
    const std::vector<Rec> ops = {rec("mix", 0u, banz::StepOpKind::TPC), rec("sink", 1u, banz::StepOpKind::TPC),
                                  rec("norm", 2u, banz::StepOpKind::TPC), rec("plain", 5u, banz::StepOpKind::TPC)};
    res::MixPlan plan;
    plan.size_for(ops);
    plan.set_role(ops[0], res::kRoleReplaceOnly, true);
    plan.set_role(ops[1], res::kRoleFusedSinkhorn);
    ge::TpcLaunchParams p{};
    p.srfs = {5u};
    plan.run_instead(ops[2], res::kRoleFusedNormSerial, res::fused_entry(1u, ops[2], p));
    check(plan.role_by_dispatch.size() == 6u && plan.use_scratch_for(ops[0]) && !plan.use_scratch_for(ops[1]), "roles by dispatch index");
    check(plan.fused_entry_for(ops[2]) != nullptr && plan.fused_entry_for(ops[0]) == nullptr, "launches by dispatch index");

    res::StreamMixMme    part{res::StreamMixForm{}};
    ge::DirectScalCard   card;
    banz::StepOpHooks    hooks;
    const res::TpcParamsCb cb = [](const Rec&, ge::TpcLaunchParams&, std::string*) { return true; };
    hooks.expand_pred = [](const Rec& r) { return r.op_name == "plain"; };
    hooks.expand_fn   = [](const Rec&, uint8_t, std::vector<ge::MmeDescriptorTemplate>&, std::vector<ge::ChainOpSpec>&, uint64_t& sig,
                         uint8_t&, std::string*) { return sig = 77u, true; };
    part.install_plan_hooks(card, hooks, 1u, &plan, &cb);
    check(!hooks.expand_pred(ops[0]) && hooks.replace_pred(ops[0]), "replace only stays out of the chain");
    check(hooks.expand_pred(ops[1]) && hooks.expand_pred(ops[2]) && hooks.expand_pred(ops[3]), "its own and the earlier part's ops");
    std::vector<ge::MmeDescriptorTemplate> t;
    std::vector<ge::ChainOpSpec>           out;
    uint64_t                               sig = 1u;
    uint8_t                                last = 9u;
    std::string                            err;
    check(hooks.expand_fn(ops[1], ge::kScalGroupMme, t, out, sig, last, &err) && out.empty() && last == ge::kScalGroupMme,
          "an absorbed op launches nothing and keeps the wait");
    check(hooks.expand_fn(ops[2], ge::kScalGroupMme, t, out, sig, last, &err) && out.size() == 1u && out[0].tpc.srfs == p.srfs &&
              out[0].wait_before == ge::ChainBarrierMode::kWaitMme, "the planned launch behind the matrix job");
    check(hooks.expand_fn(ops[3], 0u, t, out, sig, last, &err) && sig == 77u, "the earlier part keeps its op");
    Rec stray = rec("stray", 4u, banz::StepOpKind::TPC);
    check(!hooks.expand_fn(stray, 0u, t, out, sig, last, &err) && !err.empty(), "an op nobody claimed is refused");
}

}  // namespace

int main() {
    test_readers();
    test_spans();
    test_quant_skip();
    test_mix_roles();
    std::printf("core_neighbour_plans: %d checks, %d failed\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
