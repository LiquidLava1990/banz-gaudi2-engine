// SPDX-License-Identifier: Apache-2.0
// Offline CPU Unit & Numerical Parity Tests for DeepSeek-V4.1 1-User Hardware Roofline Speedup:
//   D2) EP4 Ping-Pong stage/barrier optimization: dependency-only SOB wait audit, tighter k_sram
//       (12/14/16/18/24), slim follow-on QMAN stages (`BANZ_DSV41_DD_EP4_PP_SLIM_QMAN=1`), and
//       overflow-safe dual-tier fallback (`attach_ep4_pingpong_fallback` + `promote_ep4_pingpong_to_fallback`).

#include "banz/core/chain/dyn_hbm_qman.hpp"
#include "banz/hw_direct_scal.hpp"
#include "banz/native_mme_desc.hpp"
#include "banz_dsv41_direct_decode.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

namespace dd  = banz::dsv41;

int g_pass = 0;
int g_fail = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, line, expr);
    }
}

#define CHECK(c) check_impl((c), #c, __LINE__)

constexpr uint64_t kSramBase = 0x1000FFFFFD000000ULL;
constexpr uint64_t kSramBytes = dd::kDirectDecodeG2TotalSramBytes;
constexpr uint64_t kHbmBase = 0x1001600140000000ULL;

ge::MmeDescriptorTemplate compile_mme_or_die(uint32_t m, uint32_t k, uint32_t n,
                                             ge::MmeDType dt, ge::MmeDType out_dt,
                                             uint8_t tb = 1u, uint32_t batch = 1u) {
    ge::MmeShapeKey key{};
    key.m = m; key.k = k; key.n = n; key.batch = batch;
    key.dtype = dt; key.out_dtype = out_dt;
    key.trans_a = 0u; key.trans_b = tb;
    ge::NativeMmeOptions opts{};
    if (dt == ge::MmeDType::FP8_143) {
        opts.fp8_bias_a = 7u;
        opts.fp8_bias_b = 7u;
    }
    auto res = ge::compile_gaudi2_mme_descriptor(key, opts);
    CHECK(res.ok);
    std::string verr;
    CHECK(ge::validate_gaudi2_mme_desc(res.tmpl, &verr));
    return std::move(res.tmpl);
}

dd::DirectDecodeKernelBank make_dummy_kernels() {
    dd::DirectDecodeKernelBank kb{};
    uint64_t va = kHbmBase + 0x00100000ULL;
    auto next = [&]() {
        dd::DirectDecodeKernelEntry e{};
        e.hbm_va    = va;
        e.code_hash = va;
        e.small_vlm = true;
        va += 0x10000ULL;
        return e;
    };
    kb.hc_fused_fp8      = next();
    kb.attn_glue_bf16    = next();
    kb.dq_pcie_send_bf16 = next();
    kb.mla_pv_oq_bf16    = next();
    kb.route_rmw_i32     = next();
    kb.rmw_2op_f8        = next();
    kb.bf16_to_f8_row    = next();
    kb.hc_sinkhorn_f32   = next();
    kb.shared_mid_f8     = next();
    kb.router_f32        = next();
    kb.hc_norm_q32       = next();
    return kb;
}

dd::DirectDecodeMmeBank make_real_mme_bank(uint32_t rows, const dd::DirectDecodeDims& d) {
    dd::DirectDecodeMmeBank mb{};
    const uint32_t sh_i = d.shared_inter;
    mb.qkv_a       = compile_mme_or_die(rows, d.hidden_size, d.qa_kv_dim, ge::MmeDType::FP8_143, ge::MmeDType::BF16);
    mb.q_b         = compile_mme_or_die(rows, d.q_lora_rank, d.qb_dim, ge::MmeDType::FP8_143, ge::MmeDType::BF16);
    mb.o_a         = compile_mme_or_die(rows, d.o_group_in, d.o_lora_rank, ge::MmeDType::FP8_143, ge::MmeDType::BF16,
                                        1u, d.o_local_groups);
    mb.o_b         = compile_mme_or_die(rows, d.wob_in, d.hidden_size, ge::MmeDType::FP8_143, ge::MmeDType::BF16);
    mb.shared_up   = compile_mme_or_die(rows, d.hidden_size, 2u * sh_i, ge::MmeDType::FP8_143, ge::MmeDType::BF16);
    mb.shared_down = compile_mme_or_die(rows, sh_i, d.hidden_size, ge::MmeDType::FP8_143, ge::MmeDType::BF16);
    mb.router_bf16 = compile_mme_or_die(rows, d.hidden_size, d.num_routed_experts, ge::MmeDType::BF16, ge::MmeDType::FP32);
    mb.mla_qk_w256_bf16 = compile_mme_or_die(d.num_local_heads, d.head_dim, d.window_buf_cap, ge::MmeDType::BF16,
                                             ge::MmeDType::BF16, 1u, rows);
    mb.mla_pv_w256_bf16 = compile_mme_or_die(d.num_local_heads, d.window_buf_cap, d.head_dim, ge::MmeDType::BF16,
                                             ge::MmeDType::FP32, 0u, rows);
    mb.mla_qk_w512_bf16 = compile_mme_or_die(d.num_local_heads, d.head_dim, d.comp_tile_w, ge::MmeDType::BF16,
                                             ge::MmeDType::BF16, 1u, rows);
    mb.mla_pv_w512_bf16 = compile_mme_or_die(d.num_local_heads, d.comp_tile_w, d.head_dim, ge::MmeDType::BF16,
                                             ge::MmeDType::FP32, 0u, rows);
    mb.moe_w13_cap8  = compile_mme_or_die(8u, d.hidden_size, 2u * d.rank_moe_inter(), ge::MmeDType::FP8_143, ge::MmeDType::BF16);
    mb.moe_w2_cap8   = compile_mme_or_die(8u, d.rank_moe_inter(), d.hidden_size, ge::MmeDType::FP8_143, ge::MmeDType::BF16);
    mb.moe_w13_cap32 = compile_mme_or_die(32u, d.hidden_size, 2u * d.rank_moe_inter(), ge::MmeDType::FP8_143, ge::MmeDType::BF16);
    mb.moe_w2_cap32  = compile_mme_or_die(32u, d.rank_moe_inter(), d.hidden_size, ge::MmeDType::FP8_143, ge::MmeDType::BF16);
    return mb;
}

std::vector<dd::DirectDecodeLayerWeights> make_ep4_layers(const dd::DirectDecodeDims& d) {
    std::vector<dd::DirectDecodeLayerWeights> layers(d.num_layers);
    uint64_t va = kHbmBase + 0x04000000ULL;
    auto bump = [&](uint64_t sz) {
        const uint64_t r = va;
        va = dd::dd_align_up(va + sz, 256ULL);
        return r;
    };
    const uint64_t w1_bytes = uint64_t(d.moe_inter) * (d.hidden_size / 2u);
    const uint64_t s1_bytes = uint64_t(d.moe_inter) * (d.hidden_size / 32u);
    const uint64_t w2_bytes = uint64_t(d.hidden_size) * (d.moe_inter / 2u);
    const uint64_t s2_bytes = uint64_t(d.hidden_size) * (d.moe_inter / 32u);
    for (uint32_t li = 0u; li < d.num_layers; ++li) {
        auto& lw = layers[li];
        lw.attn_norm_va      = bump(16384);
        lw.q_norm_va         = bump(16384);
        lw.kv_norm_va        = bump(16384);
        lw.attn_sink_va      = bump(16384);
        lw.qkv_a_w_va        = bump(65536);
        lw.qkv_a_s_va        = bump(16384);
        lw.q_b_w_va          = bump(65536);
        lw.q_b_s_va          = bump(16384);
        lw.o_a_w_va          = bump(65536);
        lw.o_a_s_va          = bump(16384);
        lw.o_b_w_va          = bump(65536);
        lw.o_b_s_va          = bump(16384);
        lw.ffn_norm_va       = bump(16384);
        lw.gate_weight_va    = bump(65536);
        lw.gate_bias_va      = bump(16384);
        lw.gate_bias_vl_va   = lw.gate_bias_va;
        lw.shared_up_w_va    = bump(65536);
        lw.shared_up_s_va    = bump(16384);
        lw.shared_down_w_va  = bump(65536);
        lw.shared_down_s_va  = bump(16384);
        lw.expert_start_idx  = 0u;
        lw.local_n_experts   = d.local_experts;
        lw.fp4_contiguous_w13 = true;
        lw.fp4_w13_stride    = static_cast<uint32_t>(2ULL * w1_bytes);
        lw.fp4_s13_stride    = static_cast<uint32_t>(2ULL * s1_bytes);
        lw.fp4_w2_stride     = static_cast<uint32_t>(w2_bytes);
        lw.fp4_s2_stride     = static_cast<uint32_t>(s2_bytes);
        lw.fp4_pk13_va       = bump(2ULL * w1_bytes * d.local_experts);
        lw.fp4_st13_va       = bump(2ULL * s1_bytes * d.local_experts);
        lw.fp4_cc13_va       = bump(65536);
        lw.fp4_cs13_va       = bump(65536);
        lw.fp4_pk2_va        = bump(w2_bytes * d.local_experts);
        lw.fp4_st2_va        = bump(s2_bytes * d.local_experts);
        lw.fp4_cc2_va        = bump(65536);
        lw.fp4_cs2_va        = bump(65536);
        lw.win_kv_base_va    = bump(65536);
    }
    return layers;
}

dd::DirectDecodeWorkspaceVas make_dummy_ws(uint32_t max_rows, const dd::DirectDecodeDims& d) {
    dd::DirectDecodeWorkspaceVas ws{};
    uint64_t va = kHbmBase + 0x20000000ULL;
    auto bump = [&](uint64_t sz) {
        const uint64_t r = va;
        va = dd::dd_align_up(va + std::max<uint64_t>(256ULL, sz), 256ULL);
        return r;
    };
    ws.x_res_va          = bump(uint64_t(max_rows) * d.hc_mult * d.hidden_size * 2ULL);
    ws.hc_raw_mixes_va   = bump(4096);
    ws.hc_ms_va          = bump(4096);
    ws.pre_mix_va        = bump(4096);
    ws.attn_hc_pre_va    = bump(4096);
    ws.attn_hc_post_va   = bump(4096);
    ws.attn_hc_comb_va   = bump(4096);
    ws.ffn_hc_post_va    = bump(4096);
    ws.ffn_hc_comb_va    = bump(4096);
    ws.rope_pos_va       = bump(4096);
    ws.kv_pos_va         = bump(4096);
    ws.row_slots_va      = bump(4096);
    ws.is_image_va       = bump(4096);
    ws.rope_base_tab_va  = bump(65536);
    ws.rope_yarn_tab_va  = ws.rope_base_tab_va;
    ws.win_mask_va       = bump(65536);
    ws.comp_mask_r1_va   = bump(65536);
    ws.comp_mask_r2_va   = bump(65536);
    ws.ffn_x_fp8_va      = bump(uint64_t(max_rows) * d.hidden_size);
    ws.ffn_x_scale_va    = ws.ffn_x_fp8_va + uint64_t(max_rows) * d.hidden_size; // Plane 1 right behind fp8 (for Q32 fold)
    ws.se_out_hbm_va     = bump(uint64_t(max_rows) * d.hidden_size * 2ULL);
    ws.se_hs_hbm_va      = bump(4096);
    ws.topk_idx_va       = bump(4096);
    ws.topk_w_va         = bump(4096);
    ws.dev_route_meta_va = bump(256);
    ws.rmw_meta_cap8_va  = bump(8192);
    ws.rmw_w_cap8_va     = bump(8192);
    ws.rmw_meta_cap32_va = bump(16384);
    ws.rmw_w_cap32_va    = bump(16384);
    ws.comm_acc_f32_va   = bump(uint64_t(max_rows) * d.hidden_size * 4ULL);
    ws.comm_tx_hbm_va    = bump(uint64_t(max_rows) * d.hidden_size * 2ULL);
    ws.comm_rx_hbm_va    = bump(uint64_t(max_rows) * d.hidden_size * 2ULL);
    ws.zero_post_va      = bump(4096);
    return ws;
}

ge::ChainSyncConfig make_sync_cfg() {
    ge::ChainSyncConfig sc{};
    return sc;
}

dd::DirectDecodeBackend make_real_chain_backend() {
    dd::DirectDecodeBackend b = dd::DirectDecodeBackend::make_cpu_mock();
    const ge::ChainSyncConfig sc = make_sync_cfg();
    b.compile_fn = [sc](const std::vector<ge::ChainOpSpec>& ops,
                        const ge::ChainBuildOptions& opts,
                        ge::CompiledChainImages& out,
                        std::string* err) -> bool {
        return ge::compile_chain_images(ops, sc, opts, out, err);
    };
    return b;
}

// ============================================================================
// Test D2: EP4 Ping-Pong Stage & Barrier Optimization + Dual-Tier Fallback
// ============================================================================
void test_d2_ep4_pingpong_opt() {
    std::printf("--- Test D2: EP4 Ping-Pong Stage/Barrier Opt & Dual-Tier Fallback ---\n");
    dd::DirectDecodeDims d{};
    const auto kb = make_dummy_kernels();
    const auto mb = make_real_mme_bank(6u, d);
    const auto layers = make_ep4_layers(d);
    const auto ws = make_dummy_ws(6u, d);

    dd::DirectDecodeAttnSramLayout attn_sram{};
    std::string err;
    CHECK(dd::DirectDecodeAttnSramLayout::build(kSramBase, kSramBytes, 6u, d, attn_sram, &err));

    dd::Ep4PingPongKernels ppk{};
    uint64_t pp_va = kHbmBase + 0x00800000ULL;
    auto mk_pp = [&]() {
        dd::DirectDecodeKernelEntry e{};
        e.hbm_va    = pp_va;
        e.code_hash = pp_va;
        pp_va += 0x10000ULL;
        return e;
    };
    ppk.pack_qman      = mk_pp();
    ppk.deq_batched_f8 = mk_pp();
    ppk.sram_swiglu_f8 = mk_pp();
    ppk.mme_reduce_f8  = mk_pp();

    // 1. Verify k_sram = 12, 14, 16, 18, 24 AND slim_qman_override = 1 (2.4x smaller follow-on stages)
    for (uint32_t ks : {12u, 14u, 16u, 18u, 24u}) {
        dd::DirectDecodeEp4PingPongBinding bind{};
        bind.kernels = ppk;
        CHECK(dd::Ep4PingPongSramLayout::build(kSramBase, kSramBytes, attn_sram, bind.sram, &err));
        const auto lay = dd::Ep4PingPongWorkspaceLayout::compute(6u, false);
        bind.ws = lay.bind(kHbmBase + 0x40000000ULL, true, kHbmBase + 0x48000000ULL);

        dd::Ep4PingPongQmanPlan plan_full{}, plan_slim{};
        CHECK(dd::Ep4PingPongQmanPlan::build(mb.moe_w13_cap8, mb.moe_w2_cap8, bind.ws, bind.sram, 0u,
                                             plan_full, &err, true, 4u, ks, /*slim_qman_override=*/0));
        CHECK(dd::Ep4PingPongQmanPlan::build(mb.moe_w13_cap8, mb.moe_w2_cap8, bind.ws, bind.sram, 0u,
                                             plan_slim, &err, true, 4u, ks, /*slim_qman_override=*/1));
        CHECK(plan_full.k_sram == ks);
        CHECK(plan_slim.k_sram == ks);
        CHECK(plan_full.w13_size[0][0] == 1288u);
        CHECK(plan_slim.w13_size[0][0] == 1288u);
        CHECK(plan_slim.w13_size[1][0] < plan_full.w13_size[1][0]);
        CHECK(plan_slim.w13_size[1][0] <= 560u);
        CHECK(plan_slim.w2_size[0][0] == 1288u);
        CHECK(plan_slim.w2_size[1][0] <= 560u);
        if (ks == 14u) {
            CHECK(plan_full.swiglu_wave_a == 10u && plan_full.swiglu_wave_b == 4u);
            std::printf("  D2 k_sram=14 (wave %u+%u): full_w13=%u B vs slim_w13[s>0]=%u B (%.2fx smaller)\n",
                        plan_slim.swiglu_wave_a, plan_slim.swiglu_wave_b, plan_full.w13_size[1][0],
                        plan_slim.w13_size[1][0],
                        double(plan_full.w13_size[1][0]) / double(plan_slim.w13_size[1][0]));
        }
    }

    // 2. Audit strictly dependency-only SOB waits in `build_ffn_pingpong_ops` (k_sram = 14)
    {
        dd::DirectDecodeEp4PingPongBinding bind{};
        bind.kernels = ppk;
        CHECK(dd::Ep4PingPongSramLayout::build(kSramBase, kSramBytes, attn_sram, bind.sram, &err));
        const auto lay = dd::Ep4PingPongWorkspaceLayout::compute(6u, false);
        bind.ws = lay.bind(kHbmBase + 0x40000000ULL, true, kHbmBase + 0x48000000ULL);
        CHECK(dd::Ep4PingPongQmanPlan::build(mb.moe_w13_cap8, mb.moe_w2_cap8, bind.ws, bind.sram, 0u,
                                             bind.plan, &err, true, 4u, 14u, 1));
        dd::DirectDecodeConfig cfg{};
        cfg.enabled      = true;
        cfg.ep4_pingpong = true;
        const auto ops = dd::detail_dag::build_ffn_pingpong_ops(
            6u, 0u, d, cfg, attn_sram, kb, mb, layers[0], ws, bind,
            ws.comm_rx_hbm_va, ws.comm_tx_hbm_va, true, true, &err);
        CHECK(!ops.empty());
        // Verify zero ops use global barrier mode; all use explicit dependency-only wait_sob_mask!
        uint32_t deq_w13_seen = 0u, deq_w13_wait_pack = 0u;
        bool     pack_checked = false, reduce_checked = false;
        for (const auto& op : ops) {
            CHECK(op.wait_before == ge::ChainBarrierMode::kNone);
            if (op.engine_group == ge::kScalGroupTpc) {
                if (op.tpc.kernel_text_hbm_va == ppk.pack_qman.hbm_va &&
                    op.signal_sob_slot == dd::detail_dag::kPingPongPackSlot) {
                    // pack_qman MUST wait ONLY on kFfnT2_Topk + the single SOB producing ffn_x_fp8!
                    const uint32_t m_fold = dd::detail_dag::tpc_sob_bit(dd::detail_dag::kFfnT2_Topk) |
                                            dd::detail_dag::tpc_sob_bit(dd::detail_dag::kFfnT0_Norm);
                    const uint32_t m_nofd = dd::detail_dag::tpc_sob_bit(dd::detail_dag::kFfnT2_Topk) |
                                            dd::detail_dag::tpc_sob_bit(dd::detail_dag::kFfnT5_NormQ);
                    CHECK(op.wait_sob_mask == m_fold || op.wait_sob_mask == m_nofd);
                    pack_checked = true;
                } else if (op.tpc.kernel_text_hbm_va == ppk.deq_batched_f8.hbm_va &&
                           op.tpc.srfs.size() >= 2u && op.tpc.srfs[1] == dd::kEp4PingPongW13Batch) {
                    const bool waits_pack =
                        (op.wait_sob_mask & dd::detail_dag::tpc_sob_bit(dd::detail_dag::kPingPongPackSlot)) != 0u;
                    if (deq_w13_seen < 2u) CHECK(waits_pack);
                    else CHECK(!waits_pack); // Stages s >= 2 transitively depend on pack_qman!
                    if (waits_pack) ++deq_w13_wait_pack;
                    ++deq_w13_seen;
                } else if (op.tpc.kernel_text_hbm_va == ppk.mme_reduce_f8.hbm_va) {
                    const uint32_t expected = dd::detail_dag::mme_sob_bit(dd::detail_dag::kPingPongDoneSlot);
                    CHECK(op.wait_sob_mask == expected);
                    reduce_checked = true;
                }
            }
        }
        CHECK(pack_checked && reduce_checked);
        CHECK(deq_w13_seen == 14u);
        CHECK(deq_w13_wait_pack == 2u); // Saved 12 redundant SOB waits at k=14 (16 at k=18)!
    }

    // 3. Dual-tier overflow failover: primary k_sram=14 + fallback k_sram=24
    {
        dd::DirectDecodeConfig cfg{};
        cfg.enabled        = true;
        cfg.ep4_pingpong   = true;
        dd::DirectDecodeEngine eng;
        auto ar = [](uint64_t, uint64_t, size_t, std::string*) { return true; };
        CHECK(eng.init(cfg, d, make_real_chain_backend(), kb, mb, layers, ws, ar, {6u}, &err, 0u));

        dd::DirectDecodeEp4PingPongBinding primary{};
        primary.kernels = ppk;
        CHECK(dd::Ep4PingPongSramLayout::build(kSramBase, kSramBytes, eng.bucket_state(6u)->attn_sram, primary.sram, &err));
        const auto lay = dd::Ep4PingPongWorkspaceLayout::compute(6u, false);
        primary.ws = lay.bind(kHbmBase + 0x40000000ULL, true, kHbmBase + 0x48000000ULL);
        CHECK(dd::Ep4PingPongQmanPlan::build(mb.moe_w13_cap8, mb.moe_w2_cap8, primary.ws, primary.sram, 0u,
                                             primary.plan, &err, true, 4u, 14u, 1));
        CHECK(eng.attach_ep4_pingpong(primary, &err));
        CHECK(eng.ep4_pingpong_active(6u));
        CHECK(!eng.ep4_pingpong_using_fallback(6u));

        dd::DirectDecodeEp4PingPongBinding fb = primary;
        fb.ws.qman_hbm_va = kHbmBase + 0x49000000ULL;
        fb.ws.cfg_u32_va  = kHbmBase + 0x49100000ULL;
        CHECK(dd::Ep4PingPongQmanPlan::build(mb.moe_w13_cap8, mb.moe_w2_cap8, fb.ws, fb.sram, 0u,
                                             fb.plan, &err, true, 4u, 24u, 1));
        CHECK(eng.attach_ep4_pingpong_fallback(fb, &err));
        CHECK(eng.promote_ep4_pingpong_to_fallback(6u));
        CHECK(eng.ep4_pingpong_using_fallback(6u));

        // Execute 40-layer step on promoted fallback tier
        dd::DirectDecodeStepRequest req{};
        req.bucket_rows = 6u;
        req.active_rows = 6u;
        req.world_size  = 4u;
        dd::DirectDecodeStepStats st{};
        CHECK(eng.try_step(req, &st, &err));
        CHECK(st.ep4_pp_layers == 40u);
        CHECK(st.route_reads == 0u);
    }
}

} // namespace

int main() {
    test_d2_ep4_pingpong_opt();
    std::printf("\n=== test_dsv41_1u_roof_w1: %d passed, %d failed ===\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
