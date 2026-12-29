// SPDX-License-Identifier: Apache-2.0
// Host tests for CoreChainAutoFuser (BANZ_CORE_CHAIN_AUTOFUSE): barrier reduction across all 3 chain kinds,
// cross-layer/lane/non-TPC/unlinked refusals, and byte-exact off-path parity.
#include "banz/core/decoder/chain_autofuse.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace dec = banz::core::decoder;
namespace act = banz::act;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool ok, const std::string& label) {
    if (ok) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", label.c_str());
    }
}

struct GraphBuilder {
    banz::StepExecTrace trace;
    act::ActivationPlan plan;

    uint32_t add_buf(const char* name) {
        act::PlannedBuffer b{};
        b.name   = name;
        b.kind   = act::Role::Out;
        b.dtype  = ge::kTpcDtBf16;
        b.bytes  = 4096u;
        b.offset = uint64_t(plan.buffers.size()) * 4096u;
        plan.buffers.push_back(b);
        return static_cast<uint32_t>(plan.buffers.size() - 1u);
    }

    void add_op(int32_t layer, uint8_t lane, uint32_t rows, banz::StepOpKind kind, const char* kernel,
                std::vector<uint32_t> ins, std::vector<uint32_t> outs) {
        banz::OpDispatchRecord r{};
        r.dispatch_idx    = static_cast<uint32_t>(trace.ops.size());
        r.layer_idx       = layer;
        r.microbatch_lane = lane;
        r.rows            = rows;
        r.op_kind         = kind;
        r.tpc_kernel_name = kernel;
        trace.ops.push_back(r);

        act::RecordBinding rb{};
        rb.routed = true;
        for (uint32_t b : ins) {
            act::ParamBinding p{};
            p.param  = "in";
            p.role   = act::Role::In;
            p.buffer = b;
            rb.params.push_back(p);
        }
        for (uint32_t b : outs) {
            act::ParamBinding p{};
            p.param  = "out";
            p.role   = act::Role::Out;
            p.buffer = b;
            rb.params.push_back(p);
        }
        plan.records.push_back(std::move(rb));
    }
};

void test_off_path_parity() {
    unsetenv(dec::kChainAutofuseEnv);
    check(!dec::chain_autofuse_from_env(), "env unset defaults off");

    GraphBuilder g;
    const uint32_t b0 = g.add_buf("b0"), b1 = g.add_buf("b1"), b2 = g.add_buf("b2"), b3 = g.add_buf("b3");
    g.add_op(0, 0, 4, banz::StepOpKind::TPC, ge::kBlockScaleKernel, {b0}, {b1});
    g.add_op(0, 0, 4, banz::StepOpKind::TPC, "rms_norm_bf16", {b1}, {b2});
    g.add_op(0, 0, 4, banz::StepOpKind::TPC, ge::kRowQuantPlainKernel, {b2}, {b3});

    const auto before_ops  = g.trace.ops.size();
    const auto before_bufs = g.plan.buffers.size();
    const auto rep = dec::CoreChainAutoFuser{}.analyze(g.trace, g.plan, false);
    check(!rep.enabled && rep.groups.empty() && rep.barriers_removed == 0u && rep.fused_launches() == 0u,
          "disabled analyze returns empty report");
    check(g.trace.ops.size() == before_ops && g.plan.buffers.size() == before_bufs,
          "disabled analyze leaves trace and plan untouched");
    const auto env_rep = dec::autofuse_chains(g.trace, g.plan);
    check(!env_rep.enabled && env_rep.groups.empty(), "env-off autofuse_chains is no-op");
}

void test_all_three_chain_kinds() {
    GraphBuilder g;
    // Chain 1: scale -> norm -> quant (3 ops, 2 barriers removed)
    const uint32_t a0 = g.add_buf("a0"), a1 = g.add_buf("a1"), a2 = g.add_buf("a2"), a3 = g.add_buf("a3");
    g.add_op(0, 0, 8, banz::StepOpKind::TPC, ge::kBlockScaleKernel, {a0}, {a1});
    g.add_op(0, 0, 8, banz::StepOpKind::TPC, "rms_norm_bf16", {a1}, {a2});
    g.add_op(0, 0, 8, banz::StepOpKind::TPC, ge::kRowQuantPlainKernel, {a2}, {a3});

    // Chain 2: q_rope -> k_rope -> k_write -> v_write (4 ops, 3 barriers removed)
    const uint32_t q = g.add_buf("q"), qo = g.add_buf("qo"), k = g.add_buf("k"), kr = g.add_buf("kr"), v = g.add_buf("v");
    g.add_op(0, 0, 8, banz::StepOpKind::TPC, ge::kRopeTailKernel, {q}, {qo});
    g.add_op(0, 0, 8, banz::StepOpKind::TPC, ge::kRopeTailKernel, {k}, {kr});
    g.add_op(0, 0, 8, banz::StepOpKind::TPC, ge::kRingWriteKernel, {kr}, {});
    g.add_op(0, 0, 8, banz::StepOpKind::TPC, ge::kRingWriteKernel, {v}, {});

    // Chain 3: residual_add -> rms_norm (2 ops, 1 barrier removed)
    const uint32_t r0 = g.add_buf("r0"), r1 = g.add_buf("r1"), r2 = g.add_buf("r2");
    g.add_op(1, 0, 8, banz::StepOpKind::TPC, "residual_add_bf16", {r0}, {r1});
    g.add_op(1, 0, 8, banz::StepOpKind::TPC, "rms_norm_bf16", {r1}, {r2});

    const auto rep = dec::CoreChainAutoFuser{}.analyze(g.trace, g.plan, true);
    check(rep.enabled, "enabled report marks enabled");
    check(rep.scale_norm_quant == 1u, "1 scale+norm+quant chain");
    check(rep.qkv_rope_kv_write == 1u, "1 QKV+RoPE+KV write chain");
    check(rep.residual_norm == 1u, "1 residual+norm chain");
    check(rep.fused_launches() == 3u, "3 fused groups total");
    check(rep.barriers_removed == 6u, "2 + 3 + 1 = 6 redundant SOB barriers removed");
}

void test_refusals() {
    // Cross-layer
    {
        GraphBuilder g;
        const uint32_t b0 = g.add_buf("b0"), b1 = g.add_buf("b1"), b2 = g.add_buf("b2");
        g.add_op(0, 0, 4, banz::StepOpKind::TPC, "residual_add_bf16", {b0}, {b1});
        g.add_op(1, 0, 4, banz::StepOpKind::TPC, "rms_norm_bf16", {b1}, {b2});
        const auto rep = dec::CoreChainAutoFuser{}.analyze(g.trace, g.plan, true);
        check(rep.groups.empty(), "refuse cross-layer chain");
    }
    // Cross-lane
    {
        GraphBuilder g;
        const uint32_t b0 = g.add_buf("b0"), b1 = g.add_buf("b1"), b2 = g.add_buf("b2");
        g.add_op(0, 0, 4, banz::StepOpKind::TPC, "residual_add_bf16", {b0}, {b1});
        g.add_op(0, 1, 4, banz::StepOpKind::TPC, "rms_norm_bf16", {b1}, {b2});
        const auto rep = dec::CoreChainAutoFuser{}.analyze(g.trace, g.plan, true);
        check(rep.groups.empty(), "refuse cross-lane chain");
    }
    // Unlinked buffers
    {
        GraphBuilder g;
        const uint32_t b0 = g.add_buf("b0"), b1 = g.add_buf("b1"), b2 = g.add_buf("b2"), b3 = g.add_buf("b3");
        g.add_op(0, 0, 4, banz::StepOpKind::TPC, "residual_add_bf16", {b0}, {b1});
        g.add_op(0, 0, 4, banz::StepOpKind::TPC, "rms_norm_bf16", {b2}, {b3});
        const auto rep = dec::CoreChainAutoFuser{}.analyze(g.trace, g.plan, true);
        check(rep.groups.empty(), "refuse unlinked producer/consumer");
    }
    // Non-TPC op in the middle
    {
        GraphBuilder g;
        const uint32_t b0 = g.add_buf("b0"), b1 = g.add_buf("b1"), b2 = g.add_buf("b2");
        g.add_op(0, 0, 4, banz::StepOpKind::TPC, "residual_add_bf16", {b0}, {b1});
        g.add_op(0, 0, 4, banz::StepOpKind::MME, "gemm", {b1}, {b1});
        g.add_op(0, 0, 4, banz::StepOpKind::TPC, "rms_norm_bf16", {b1}, {b2});
        const auto rep = dec::CoreChainAutoFuser{}.analyze(g.trace, g.plan, true);
        check(rep.groups.empty(), "refuse chain interrupted by MME op");
    }
}

}  // namespace

int main() {
    test_off_path_parity();
    test_all_three_chain_kinds();
    test_refusals();
    std::printf("test_core_chain_autofuse: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}

