// SPDX-License-Identifier: Apache-2.0
// Offline CPU Unit Tests for DeepSeek V4.1 Single-Chain In-Chain RoCEv2 AllReduce
// (`BANZ_DSV41_DD_SINGLE_CHAIN_AR=1`):
//   1) Real `ge::compile_chain_images` compilation of 40-layer EP4 Ping-Pong DirectDecode (`b=6`)
//      with 80 in-chain `ChainOpKind::kRoceInChainAr` ops (QMAN MSG_LONG NIC UMR doorbells +
//      SM1 kSob MON_ARM/FENCE3 wait + causal SOB_RX=0 reset + wake signal), verifying:
//        - Exact chain count drop: 80+80 -> 1 single unbroken mega-chain (max_layers=40),
//          4 mega-chains (max_layers=10), and 11 mega-chains with full live Engram+KV-source hooks
//          (0 separate RoCE CCBs, 0 Attn->FFN chain exits!).
//        - Exact MME `hbm_shared` footprint and Host-ECB TPC footprint well within SCAL limits,
//          plus `validate_dyn_hbm_qman_pair` exact hi32 match on every segment.
//   2) Multi-step 128-bank SMALL_RING128 cycling across 5 steps (400 ARs total, zero intra-step wrap
//      or alias) with byte-level verification of every patched `dw0` (`wqe_pi`), `dw1`, `MON_ARM`,
//      `QmanPacketFence(id=3)`, and `SOB_RESET` in live Host-ECB memory.
//   3) The 80 canonical `banz_roce_reduce_bf16` TPC
//      ops in-chain with 240 per-step peer slot VA patches.
//   4) Full live hook profile (`has_engram=true`, `has_kv_sources=true`, paged split layers
//      L2,8,14,20,24,28,32,36) verifying hook ordering, and
//      per-layer `win_kv` patching.
//   5) Fail-closed safety guards: default env OFF, SOB collision with compute SOBs, msb_sid crossing,
//      invalid/unaligned NIC UMR LBW address, and `promote_ep4_pingpong_to_fallback` detachment.
//   6) The single chain taking the bucket's matrix attention (`BANZ_DSV41_DD_MME_ATTN` with on-card key
//      lists): op census, SOB slots clear of the in-chain AR, baked lists, fallbacks, off bytes.

#include "banz/hw_direct_scal.hpp"
#include "banz/native_mme_desc.hpp"
#include "banz/roce_inchain_doorbell.hpp"
#include "banz_dsv41_direct_decode.hpp"
#include "banz_dsv41_ep4_pingpong.hpp"
#include "banz/core/exchange_ksob.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <string>
#include <thread>
#include <vector>

namespace {

namespace dd = banz::dsv41;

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

constexpr uint64_t kSramBase   = 0x1000FFFFFD000000ULL;
constexpr uint64_t kSramBytes  = dd::kDirectDecodeG2TotalSramBytes;
constexpr uint64_t kHbmBase    = 0x1001600140000000ULL;
constexpr uint64_t kHostShared = 0xFFF0000010000000ULL;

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

// Matches live Gaudi 2 SM1 `network_gp_sos_2` (base=2048, size=512 -> top 24 compute SOBs = 2536..2559).
ge::ChainSyncConfig make_sm1_sync_cfg() {
    ge::ChainSyncConfig cfg{};
    cfg.num_tpc      = 24u;
    cfg.num_mme      = 2u;
    cfg.sm_index     = 1u;
    cfg.sm_base_addr = banz::inchain_roce::kG2Dcore0SmObjsBase + banz::inchain_roce::kG2DcoreStride;
    for (uint32_t k = 0u; k < 4u; ++k) cfg.tpc_sobs[k] = static_cast<uint16_t>(2554u + k);
    for (uint32_t k = 4u; k < 16u; ++k) cfg.tpc_sobs[k] = static_cast<uint16_t>(2542u + (k - 4u));
    cfg.mme_sobs[0] = 2558u;
    cfg.mme_sobs[1] = 2559u;
    for (uint32_t k = 2u; k < 8u; ++k) cfg.mme_sobs[k] = static_cast<uint16_t>(2536u + (k - 2u));
    for (uint32_t i = 0u; i < 24u; ++i) cfg.mon_tpc[i] = static_cast<uint16_t>(384u + i);
    for (uint32_t j = 0u; j < 2u; ++j)  cfg.mon_mme[j] = static_cast<uint16_t>(408u + j);
    return cfg;
}

dd::DirectDecodeDims make_ep4_dims() {
    dd::DirectDecodeDims d{};
    d.moe_tp_sharded = false;
    return d;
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
    kb.kv_prep_fused_bf16 = next();
    return kb;
}

dd::Ep4PingPongKernels make_dummy_ep4_kernels() {
    dd::Ep4PingPongKernels k{};
    uint64_t va = kHbmBase + 0x00800000ULL;
    auto next = [&]() {
        dd::DirectDecodeKernelEntry e{};
        e.hbm_va    = va;
        e.code_hash = va;
        e.small_vlm = true;
        va += 0x10000ULL;
        return e;
    };
    k.pack_qman      = next();
    k.deq_batched_f8 = next();
    k.sram_swiglu_f8 = next();
    k.mme_reduce_f8  = next();
    return k;
}

dd::DirectDecodeMmeBank make_ep4_mme_bank(uint32_t rows) {
    dd::DirectDecodeMmeBank mb{};
    mb.qkv_a            = compile_mme_or_die(rows, 5120u, 1792u, ge::MmeDType::FP8_143, ge::MmeDType::BF16);
    mb.q_b              = compile_mme_or_die(rows, 1280u, 8192u, ge::MmeDType::FP8_143, ge::MmeDType::BF16);
    mb.o_a              = compile_mme_or_die(rows, 4096u, 1024u, ge::MmeDType::FP8_143, ge::MmeDType::BF16, 1u, 2u);
    mb.o_b              = compile_mme_or_die(rows, 2048u, 5120u, ge::MmeDType::FP8_143, ge::MmeDType::BF16);
    mb.shared_up        = compile_mme_or_die(rows, 5120u, 4608u, ge::MmeDType::FP8_143, ge::MmeDType::BF16);
    mb.shared_down      = compile_mme_or_die(rows, 2304u, 5120u, ge::MmeDType::FP8_143, ge::MmeDType::BF16);
    mb.router_bf16      = compile_mme_or_die(rows, 5120u, 384u,  ge::MmeDType::BF16,    ge::MmeDType::FP32);
    mb.hc_proj_bf16     = compile_mme_or_die(24u,  20480u, rows, ge::MmeDType::BF16,    ge::MmeDType::FP32);
    mb.mla_qk_w256_bf16 = compile_mme_or_die(16u,  512u,  256u,  ge::MmeDType::BF16,    ge::MmeDType::BF16, 1u, rows);
    mb.mla_pv_w256_bf16 = compile_mme_or_die(16u,  256u,  512u,  ge::MmeDType::BF16,    ge::MmeDType::FP32, 0u, rows);
    mb.mla_qk_w512_bf16 = compile_mme_or_die(16u,  512u,  512u,  ge::MmeDType::BF16,    ge::MmeDType::BF16, 1u, rows);
    mb.mla_pv_w512_bf16 = compile_mme_or_die(16u,  512u,  512u,  ge::MmeDType::BF16,    ge::MmeDType::FP32, 0u, rows);
    mb.moe_w13_cap8     = compile_mme_or_die(8u,   5120u, 4608u, ge::MmeDType::FP8_143, ge::MmeDType::BF16);
    mb.moe_w2_cap8      = compile_mme_or_die(8u,   2304u, 5120u, ge::MmeDType::FP8_143, ge::MmeDType::BF16);
    return mb;
}

dd::DirectDecodeLayerWeights make_ep4_layer(uint32_t li) {
    dd::DirectDecodeLayerWeights lw{};
    uint64_t va = kHbmBase + 0x10000000ULL + static_cast<uint64_t>(li) * 0x00400000ULL;
    auto next = [&](uint64_t sz = 0x10000ULL) {
        const uint64_t cur = va;
        va += sz;
        return cur;
    };
    lw.attn_norm_va      = next();
    lw.q_norm_va         = next();
    lw.kv_norm_va        = next();
    lw.attn_sink_va      = next();
    lw.qkv_a_w_va        = next();
    lw.qkv_a_s_va        = next();
    lw.q_b_w_va          = next();
    lw.q_b_s_va          = next();
    lw.o_a_w_va          = next();
    lw.o_a_s_va          = next();
    lw.o_b_w_va          = next();
    lw.o_b_s_va          = next();
    lw.ffn_norm_va       = next();
    lw.gate_weight_va    = next();
    lw.gate_bias_va      = next();
    lw.shared_up_w_va    = next();
    lw.shared_up_s_va    = next();
    lw.shared_down_w_va  = next();
    lw.shared_down_s_va  = next();
    lw.hc_attn_fn_va     = next();
    lw.hc_attn_scale_va  = next();
    lw.hc_attn_base_va   = next();
    lw.hc_ffn_fn_va      = next();
    lw.hc_ffn_scale_va   = next();
    lw.hc_ffn_base_va    = next();
    lw.local_n_experts   = dd::kEp4PingPongLocalExperts;
    lw.fp4_cc13_va       = next(0x10000ULL);
    lw.fp4_cs13_va       = next(0x10000ULL);
    lw.fp4_cc2_va        = next(0x10000ULL);
    lw.fp4_cs2_va        = next(0x10000ULL);
    lw.win_kv_base_va    = next();
    lw.comp_kv_base_va   = next();
    lw.fp4_contiguous_w13 = true;
    lw.fp4_pk13_va       = kHbmBase + 0x40000000ULL + static_cast<uint64_t>(li) * 0x01000000ULL;
    lw.fp4_st13_va       = kHbmBase + 0x90000000ULL + static_cast<uint64_t>(li) * 0x00100000ULL;
    lw.fp4_pk2_va        = kHbmBase + 0xA0000000ULL + static_cast<uint64_t>(li) * 0x01000000ULL;
    lw.fp4_st2_va        = kHbmBase + 0xF0000000ULL + static_cast<uint64_t>(li) * 0x00100000ULL;
    return lw;
}

dd::DirectDecodeWorkspaceVas make_ws() {
    dd::DirectDecodeWorkspaceVas ws{};
    uint64_t va = kHbmBase + 0x02000000ULL;
    auto next = [&](uint64_t sz = 0x100000ULL) {
        const uint64_t cur = va;
        va += sz;
        return cur;
    };
    ws.x_res_va           = next();
    ws.hc_raw_mixes_va    = next();
    ws.hc_ms_va           = next();
    ws.pre_mix_va         = next();
    ws.attn_hc_pre_va     = next();
    ws.attn_hc_post_va    = next();
    ws.attn_hc_comb_va    = next();
    ws.ffn_hc_post_va     = next();
    ws.ffn_hc_comb_va     = next();
    ws.rope_pos_va        = next();
    ws.kv_pos_va          = ws.rope_pos_va;
    ws.row_slots_va       = next();
    ws.is_image_va        = next();
    ws.rope_base_tab_va   = next();
    ws.rope_yarn_tab_va   = ws.rope_base_tab_va;
    ws.win_mask_va        = next();
    ws.comp_mask_r1_va    = next();
    ws.comp_mask_r2_va    = next();
    ws.ffn_x_fp8_va       = next();
    ws.ffn_x_scale_va     = next();
    ws.se_out_hbm_va      = next();
    ws.se_hs_hbm_va       = next();
    ws.topk_idx_va        = next();
    ws.topk_w_va          = next();
    ws.rmw_meta_cap8_va   = next();
    ws.rmw_w_cap8_va      = next();
    ws.dev_route_meta_va  = next();
    ws.comm_acc_f32_va    = next();
    ws.comm_tx_hbm_va     = next();
    ws.comm_rx_hbm_va     = next();
    ws.zero_post_va       = next();
    return ws;
}

dd::DirectDecodeEp4PingPongBinding make_ep4_binding(const dd::DirectDecodeMmeBank& mb,
                                                    const dd::DirectDecodeAttnSramLayout& attn_sram,
                                                    uint32_t k_sram = dd::kEp4PingPongDefaultKSram) {
    dd::DirectDecodeEp4PingPongBinding b{};
    b.kernels = make_dummy_ep4_kernels();
    CHECK(dd::Ep4PingPongSramLayout::build(kSramBase, kSramBytes, attn_sram, b.sram));
    const auto lay = dd::Ep4PingPongWorkspaceLayout::compute(k_sram);
    const uint64_t qman_va = kHbmBase + 0x01000000ULL; // 256B-aligned in hbm_shared hi32
    b.ws = lay.bind(kHbmBase + 0x08000000ULL, /*with_tok_active=*/true, qman_va);
    std::string perr;
    CHECK(dd::Ep4PingPongQmanPlan::build(mb.moe_w13_cap8, mb.moe_w2_cap8, b.ws, b.sram, /*rank=*/0u, b.plan, &perr, /*ep_strided=*/false, k_sram));
    if (!perr.empty()) std::fprintf(stderr, "Ep4PingPongQmanPlan::build err=%s\n", perr.c_str());
    return b;
}

// Synthetic 128-bank SMALL_RING128 hardware state tracking exact monotonic wqe_pi and bank cycling.
struct MockSmallRing128State {
    static constexpr uint32_t kWqDepth = 1024u;
    static constexpr uint32_t kWqMask  = kWqDepth - 1u;
    uint32_t rank              = 0u;
    uint32_t ring_call_seq     = 0u;
    std::array<uint32_t, 3> wqe_pi = {0u, 0u, 0u};
    std::array<uint64_t, 3> db_lbw64{};
    std::array<uint32_t, 3> db_dw1{};
    std::array<uint16_t, 128> small_sob_id{};
    std::array<uint64_t, 128> small_sob_lbw64{};
    std::array<std::array<uint64_t, 4>, 128> small_rx_va{};
    uint32_t total_prepared_ars = 0u;
    uint32_t total_commits      = 0u;
    std::vector<dd::SingleChainArSlotPatch> last_step_patches;

    void init(uint32_t my_rank = 0u) {
        rank = my_rank;
        dd::ksob_detail::KsobSmallRingSobLayout sob_lay{};
        CHECK(dd::ksob_detail::validate_and_plan_small_ring128_sobs(1u, 2048u, 512u, sob_lay));
        CHECK(sob_lay.valid);
        for (uint32_t b = 0u; b < 128u; ++b) {
            small_sob_id[b]    = sob_lay.sob_id[b];
            small_sob_lbw64[b] = sob_lay.sob_lbw64[b];
            const uint64_t bank_base = kHbmBase + 0x05000000ULL + static_cast<uint64_t>(b) * (3ULL * 65536ULL);
            uint32_t slot = 0u;
            for (uint32_t r = 0u; r < 4u; ++r) {
                small_rx_va[b][r] = (r == rank) ? 0ULL : (bank_base + static_cast<uint64_t>(slot++) * 65536ULL);
            }
        }
        // Valid Node B module 0 scale-up NIC UMR doorbell LBW addresses (peers 1, 2, 3 -> link 0).
        for (uint32_t i = 0u; i < 3u; ++i) {
            const uint32_t peer_mod = (rank + 1u + i) % 4u;
            const auto links = banz::hls2_scaleup_links(rank, peer_mod);
            CHECK(links[0].valid());
            uint64_t lbw64 = 0ULL;
            uint32_t lbu32 = 0u;
            uint8_t  rmod  = 0xFFu;
            CHECK(banz::inchain_roce::derive_and_validate_db_fifo_lbw(
                rank, links[0].local_nic, 1u, 0x00u, banz::inchain_roce::kNodeBModuleMask,
                /*allow_node_b=*/true, 0ULL, lbw64, lbu32, rmod));
            db_lbw64[i] = lbw64;
            db_dw1[i]   = (static_cast<uint32_t>(links[0].local_nic) << 24u) | (1000u + i);
        }
    }

    dd::DirectDecodeSingleChainArBinding make_binding(bool has_engram,
                                                      bool has_kv_sources,
                                                      bool has_target_taps,
                                                      uint32_t max_layers,
                                                      bool with_reduce_kern = true) {
        dd::DirectDecodeSingleChainArBinding b{};
        b.rank                       = rank;
        b.world_size                 = 4u;
        b.sm_dcore                   = 1u;
        b.provisioned_links          = 1u;
        b.single_link_bytes          = 65536u;
        b.small_ring128_ready        = true;
        b.tx_sync_cfg                = true;
        b.has_rwq                    = true;
        b.num_endpoints              = 3u;
        for (uint32_t i = 0u; i < 3u; ++i) {
            b.ep_db_fifo_lbw64[i] = db_lbw64[i];
            b.ep_db_dw1[i]        = db_dw1[i];
        }
        for (uint32_t k = 0u; k < 128u; ++k) {
            b.small_sob_id[k]    = small_sob_id[k];
            b.small_sob_lbw64[k] = small_sob_lbw64[k];
        }
        b.small_rx_peer_stride_bytes = 65536ULL;
        if (with_reduce_kern) {
            b.bf16_reduce_kernel.hbm_va    = kHbmBase + 0x00990000ULL;
            b.bf16_reduce_kernel.code_hash = 0xBEEFCAFE12345678ULL;
            b.bf16_reduce_kernel.small_vlm = false;
        }
        b.has_engram           = has_engram;
        b.has_kv_sources       = has_kv_sources;
        b.has_target_taps      = has_target_taps;
        b.max_layers_per_chain = max_layers;
        b.prepare_batch_fn = [this](const uint64_t* src_vas,
                                    const uint64_t*,
                                    uint32_t num_ars,
                                    size_t elems_bf16,
                                    std::vector<dd::SingleChainArSlotPatch>& out_patches,
                                    std::string* err) -> bool {
            if (num_ars == 0u || num_ars > 128u || elems_bf16 * 2u > 65536u) {
                if (err) *err = "mock prepare_batch_fn invalid args";
                return false;
            }
            out_patches.resize(num_ars);
            for (uint32_t k = 0u; k < num_ars; ++k) {
                const uint32_t bank = (ring_call_seq++) & 127u;
                dd::SingleChainArSlotPatch& p = out_patches[k];
                p.bank          = bank;
                p.rx_sob_id     = small_sob_id[bank];
                p.rx_sob_lbw64  = small_sob_lbw64[bank];
                p.num_doorbells = 3u;
                p.wait_target   = 6u;  // each doorbell's receive and its send completion
                for (uint32_t i = 0u; i < 3u; ++i) {
                    const uint32_t next_pi = (wqe_pi[i] + 1u) & kWqMask;
                    wqe_pi[i] = next_pi;
                    p.dw0[i]  = next_pi;
                }
                for (uint32_t r = 0u; r < 4u; ++r) {
                    if (r == rank) {
                        p.rank_rx_va[r] = src_vas[k];
                    } else {
                        p.rank_rx_va[r] = small_rx_va[bank][r];
                    }
                }
                last_step_patches.push_back(p);
                ++total_prepared_ars;
            }
            return true;
        };
        b.commit_target_fn = [this](const std::vector<dd::SingleChainArSlotPatch>&) {
            ++total_commits;
        };
        return b;
    }
};


// Word for word proof of the plan driven single chain sum (corechain3): after every attach and step, one FNV-1a line
// over every staged segment of every bucket (TPC image bytes as patched by the last step, MME host bytes when kept,
// and the prepared chain's counts and SOBs). This file builds against the old tree too; equal lines = equal bytes.
uint64_t sc_fold(uint64_t h, const void* p, size_t n) {
    const auto* b = static_cast<const uint8_t*>(p);
    for (size_t i = 0u; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
    return h;
}

template <typename Engine>
void digest_engine(const Engine& eng, int line) {
    uint64_t h = 1469598103934665603ull;
    uint32_t segs = 0u;
    for (uint32_t rows = 1u; rows <= 64u; ++rows) {
        const auto* bs = eng.bucket_state(rows);
        if (bs == nullptr || !bs->single_chain_ready) continue;
        for (const auto& seg : bs->single_chain_plan.segments) {
            const auto&    ch  = seg.chain;
            const uint8_t* tpc = ch.tpc_host_ptr != nullptr ? ch.tpc_host_ptr
                                                             : (ch.tpc_cpu_copy.empty() ? nullptr : ch.tpc_cpu_copy.data());
            const uint8_t* mme = ch.mme_host_ptr != nullptr ? ch.mme_host_ptr
                                                             : (ch.mme_cpu_copy.empty() ? nullptr : ch.mme_cpu_copy.data());
            const ge::PreparedChain& pc = ch.prepared;
            const uint32_t facts[] = {rows, pc.tpc_image_bytes, pc.mme_image_bytes, pc.op_count, pc.tpc_op_count,
                                      pc.mme_op_count, pc.barrier_count, pc.dyn_hbm_qman_count,
                                      static_cast<uint32_t>(seg.ar_src_vas.size()),
                                      static_cast<uint32_t>(seg.va_sites.size())};
            h = sc_fold(h, facts, sizeof(facts));
            if (!pc.used_sobs.empty()) h = sc_fold(h, pc.used_sobs.data(), pc.used_sobs.size() * sizeof(uint16_t));
            if (tpc != nullptr) h = sc_fold(h, tpc, pc.tpc_image_bytes);
            if (mme != nullptr) h = sc_fold(h, mme, pc.mme_image_bytes);
            h = sc_fold(h, seg.ar_src_vas.data(), seg.ar_src_vas.size() * sizeof(uint64_t));
            h = sc_fold(h, seg.ar_dst_vas.data(), seg.ar_dst_vas.size() * sizeof(uint64_t));
            ++segs;
        }
    }
    std::printf("SCDIGEST L%d segs=%u %016llx\n", line, segs, static_cast<unsigned long long>(h));
}

// Real-compiler CPU backend: runs genuine `ge::compile_chain_images` on every PreparedChain!
dd::DirectDecodeBackend make_real_compile_backend(const ge::ChainSyncConfig& sync_cfg,
                                                  uint32_t& launch_counter,
                                                  uint32_t& drain_counter) {
    dd::DirectDecodeBackend b = dd::DirectDecodeBackend::make_cpu_mock(
        [&launch_counter](const ge::PreparedChain& ch, std::string*) -> bool {
            CHECK(ch.valid());
            ++launch_counter;
            return true;
        },
        [&drain_counter](double, std::string*) -> bool {
            ++drain_counter;
            return true;
        });
    b.sram_base = kSramBase;
    b.sram_bytes = kSramBytes;
    b.collective_orders_after_chains = true;
    b.compile_fn = [sync_cfg](const std::vector<ge::ChainOpSpec>& ops,
                              const ge::ChainBuildOptions& opts,
                              ge::CompiledChainImages& out,
                              std::string* err) -> bool {
        return ge::compile_chain_images(ops, sync_cfg, opts, out, err);
    };
    return b;
}

// ============================================================================
// Test 1 & 2: Full 40-Layer Mega-Chain (1 Chain, 80 ARs) + 5-Step 128-Bank Cycling
// ============================================================================
void test_single_chain_40layer_real_compile_and_128bank_cycling() {
    std::printf("--- Test 1 & 2: Real compile_chain_images 40-layer b=6 Mega-Chain (80 ARs -> 1 chain) ---\n");
    const uint32_t rows = 6u;
    const ge::ChainSyncConfig sync_cfg = make_sm1_sync_cfg();
    const auto dims = make_ep4_dims();
    const auto kb   = make_dummy_kernels();
    auto mb         = make_ep4_mme_bank(rows);
    std::vector<dd::DirectDecodeLayerWeights> layers(dims.num_layers);
    for (uint32_t li = 0u; li < dims.num_layers; ++li) layers[li] = make_ep4_layer(li);
    auto ws = make_ws();

    dd::DirectDecodeConfig cfg{};
    cfg.enabled                      = true;
    cfg.max_rows                     = 6u;
    cfg.drain_before_roce_ar         = false;
    cfg.ep4_pingpong                 = true;
    cfg.single_chain_ar              = true;
    cfg.single_chain_max_layers      = 40u;

    uint32_t launches = 0u, drains = 0u;
    auto backend = make_real_compile_backend(sync_cfg, launches, drains);

    uint32_t old_roce_calls = 0u;
    dd::DirectDecodeRoceArFn roce_fn = [&](uint64_t, uint64_t, size_t, std::string*) -> bool {
        ++old_roce_calls;
        return true;
    };

    dd::DirectDecodeEngine eng;
    std::string err;
    std::unordered_map<uint32_t, dd::DirectDecodeMmeBank> banks;
    banks.emplace(rows, mb);
    CHECK(eng.init_multi_bucket(cfg, dims, backend, kb, banks, layers, ws, roce_fn, {rows}, 0u, &err));
    if (!err.empty()) std::fprintf(stderr, "init err=%s\n", err.c_str());

    const auto* bs0 = eng.bucket_state(rows);
    CHECK(bs0 != nullptr && bs0->ready);
    auto ep4_bind = make_ep4_binding(mb, bs0->attn_sram);
    CHECK(eng.attach_ep4_pingpong(ep4_bind, &err));
    if (!err.empty()) std::fprintf(stderr, "attach_ep4 err=%s\n", err.c_str());

    // Baseline measurement BEFORE attaching single_chain_ar: 80 separate compute chains + 80 separate RoCE calls!
    dd::DirectDecodeStepRequest req{};
    req.bucket_rows             = rows;
    req.active_rows             = rows;
    req.world_size              = 4u;
    req.rank                    = 0u;
    req.require_full_step_hooks = false;
    req.has_engram              = false;
    req.has_kv_sources          = false;
    req.has_target_taps         = false;

    dd::DirectDecodeStepStats base_stats{};
    launches = 0u; drains = 0u; old_roce_calls = 0u;
    CHECK(eng.try_step(req, &base_stats, &err));
    digest_engine(eng, __LINE__);
    CHECK(launches == 80u);       // 40 attn + 40 ep4_pp FFN
    CHECK(old_roce_calls == 80u); // 80 separate RoCE CCBs!
    const uint32_t baseline_total_ccbs = launches + old_roce_calls;
    std::printf("  Baseline (single_chain_ar=0): compute_chains=%u + separate_roce_ccbs=%u = %u CCBs/step\n",
                launches, old_roce_calls, baseline_total_ccbs);

    // Attach Single-Chain AR (1 mega-chain for all 40 layers, 80 in-chain ARs!).
    MockSmallRing128State ring;
    ring.init(/*my_rank=*/0u);
    auto sc_bind = ring.make_binding(/*has_engram=*/false, /*has_kv_sources=*/false,
                                     /*has_target_taps=*/false, /*max_layers=*/40u);
    CHECK(eng.attach_single_chain_ar(sc_bind, &err));
    digest_engine(eng, __LINE__);
    if (!err.empty()) std::fprintf(stderr, "attach_single_chain_ar err=%s\n", err.c_str());
    CHECK(eng.single_chain_ar_active(rows));
    CHECK(eng.single_chain_segment_count(rows) == 1u);

    const size_t mme_hbm_b  = eng.single_chain_mme_hbm_bytes(rows);
    const size_t tpc_host_b = eng.single_chain_tpc_host_bytes(rows);
    std::printf("  Single-Chain (max_layers=40): segments=%u, inchain_ars=80, mme_hbm=%.1f KiB (%.2f MiB), tpc_host=%.1f KiB (%.2f MiB)\n",
                eng.single_chain_segment_count(rows),
                static_cast<double>(mme_hbm_b) / 1024.0, static_cast<double>(mme_hbm_b) / (1024.0 * 1024.0),
                static_cast<double>(tpc_host_b) / 1024.0, static_cast<double>(tpc_host_b) / (1024.0 * 1024.0));
    // Must stay far below 200 MiB SCAL hbm_shared pool!
    CHECK(mme_hbm_b > 0u && mme_hbm_b < 64u * 1024u * 1024u);
    CHECK(tpc_host_b > 0u && tpc_host_b < 64u * 1024u * 1024u);

    // Run 5 consecutive steps (= 400 ARs across 128-bank ring) and byte-verify EVERY patched packet!
    const auto* bs_sc = eng.bucket_state(rows);
    CHECK(bs_sc != nullptr && bs_sc->single_chain_plan.segments.size() == 1u);
    const auto& seg0 = bs_sc->single_chain_plan.segments[0];
    CHECK(seg0.ar_bindings.size() == 80u);
    CHECK(ge::validate_dyn_hbm_qman_pair(seg0.chain.prepared.mme_exec_dev_va,
                                         seg0.chain.prepared.mme_rw_qman_hbm_va));

    const uint64_t sm1_base = sync_cfg.sm_base_addr;
    const uint64_t mon0_arm = sm1_base + banz::inchain_roce::kG2SmMonArmOff + 4ULL * static_cast<uint64_t>(sync_cfg.mon_tpc[0]);

    for (uint32_t step = 0u; step < 5u; ++step) {
        ring.last_step_patches.clear();
        launches = 0u; old_roce_calls = 0u;
        dd::DirectDecodeStepStats sc_stats{};
        CHECK(eng.try_step(req, &sc_stats, &err));
        digest_engine(eng, __LINE__);
        if (!err.empty()) std::fprintf(stderr, "step %u err=%s\n", step, err.c_str());

        CHECK(launches == 1u);                        // 80 compute chains -> 1 SINGLE MEGA-CHAIN!
        CHECK(old_roce_calls == 0u);                  // 80 separate RoCE CCBs -> 0!
        CHECK(sc_stats.single_chain_segments_run == 1u);
        CHECK(sc_stats.single_chain_inchain_ars == 80u);
        CHECK(sc_stats.layers_executed == 40u);
        CHECK(sc_stats.ep4_pp_layers == 40u);
        CHECK(ring.last_step_patches.size() == 80u);

        // Verify 80 distinct banks in [0..127] (zero intra-step bank wrap/alias!) and exact binary QMAN bytes!
        std::set<uint32_t> seen_banks;
        const uint8_t* tpc_mem = seg0.chain.tpc_host_ptr;
        CHECK(tpc_mem != nullptr);
        for (uint32_t ai = 0u; ai < 80u; ++ai) {
            const uint32_t expected_bank = (step * 80u + ai) & 127u;
            const auto& p = ring.last_step_patches[ai];
            const auto& b = seg0.ar_bindings[ai];
            CHECK(p.bank == expected_bank);
            CHECK(seen_banks.insert(p.bank).second); // Strictly distinct within step!

            // Inspect patched MSG_LONG doorbell pairs directly in Host-ECB memory.
            for (uint32_t di = 0u; di < 3u; ++di) {
                ge::QmanPacketMsgLong pkt0{}, pkt1{};
                std::memcpy(&pkt0, tpc_mem + b.dw0_value_offsets[di], sizeof(pkt0));
                std::memcpy(&pkt1, tpc_mem + b.dw0_value_offsets[di] + 16u, sizeof(pkt1));
                const uint32_t expect_pi = (step * 80u + ai + 1u) & MockSmallRing128State::kWqMask;
                CHECK(pkt0.opcode == ge::kQmanMsgLong);
                CHECK(pkt0.value == expect_pi);
                CHECK(pkt0.addr == ring.db_lbw64[di]);
                CHECK(pkt0.weakly_ordered == 0u && pkt0.msg_barrier == 1u);
                CHECK(pkt0.eng_barrier == (di == 0u ? 1u : 0u));
                CHECK(pkt1.opcode == ge::kQmanMsgLong);
                CHECK(pkt1.value == ring.db_dw1[di]);
                CHECK(pkt1.addr == ring.db_lbw64[di] + 4ULL);
                CHECK(pkt1.weakly_ordered == 0u && pkt1.msg_barrier == 1u);
            }

            // Inspect patched MON_ARM + QmanPacketFence(3) + SOB_RESET directly in Host-ECB memory.
            ge::QmanPacketMsgLong arm_pkt{}, rst_pkt{};
            ge::QmanPacketFence   fnc_pkt{};
            std::memcpy(&arm_pkt, tpc_mem + b.mon_arm_value_offset, sizeof(arm_pkt));
            std::memcpy(&fnc_pkt, tpc_mem + b.mon_arm_value_offset + 16u, sizeof(fnc_pkt));
            std::memcpy(&rst_pkt, tpc_mem + b.sob_reset_addr_offset - 8u, sizeof(rst_pkt));
            const uint32_t expect_arm = ge::make_g2_mon_arm(ring.small_sob_id[expected_bank], 6u, false);
            CHECK(arm_pkt.opcode == ge::kQmanMsgLong && arm_pkt.addr == mon0_arm && arm_pkt.value == expect_arm);
            CHECK(fnc_pkt.opcode == ge::kQmanFence && fnc_pkt.id == banz::inchain_roce::kG2ChainQmanFenceId &&
                  fnc_pkt.target_val == 1u && fnc_pkt.dec_val == 1u);
            CHECK(rst_pkt.opcode == ge::kQmanMsgLong && rst_pkt.value == 0u &&
                  rst_pkt.addr == ring.small_sob_lbw64[expected_bank]);
        }
        CHECK(seen_banks.size() == 80u);
    }
    CHECK(ring.total_prepared_ars == 400u);
    CHECK(ring.total_commits == 5u);

    // Also test 4-segment mode (`max_layers_per_chain = 10` -> 4 mega-chains x 20 ARs = 80 ARs).
    auto sc_bind4 = ring.make_binding(false, false, false, /*max_layers=*/10u);
    CHECK(eng.attach_single_chain_ar(sc_bind4, &err));
    digest_engine(eng, __LINE__);
    CHECK(eng.single_chain_segment_count(rows) == 4u);
    launches = 0u; old_roce_calls = 0u;
    dd::DirectDecodeStepStats sc4_stats{};
    CHECK(eng.try_step(req, &sc4_stats, &err));
    digest_engine(eng, __LINE__);
    CHECK(launches == 4u && old_roce_calls == 0u && sc4_stats.single_chain_inchain_ars == 80u);
    std::printf("  4-Chain mode (max_layers=10): segments=%u, inchain_ars=%u, mme_hbm=%.1f KiB\n",
                eng.single_chain_segment_count(rows), sc4_stats.single_chain_inchain_ars,
                static_cast<double>(eng.single_chain_mme_hbm_bytes(rows)) / 1024.0);
    std::printf("[PASS] test_single_chain_40layer_real_compile_and_128bank_cycling\n");
}

// ============================================================================
// Test 3: The In-Chain Reduce (Canonical `banz_roce_reduce_bf16`)
// ============================================================================
void test_inchain_reduce() {
    std::printf("--- Test 3: in-chain reduce (80 in-chain banz_roce_reduce_bf16 ops) ---\n");
    const uint32_t rows = 6u;
    const ge::ChainSyncConfig sync_cfg = make_sm1_sync_cfg();
    const auto dims = make_ep4_dims();
    const auto kb   = make_dummy_kernels();
    auto mb         = make_ep4_mme_bank(rows);
    std::vector<dd::DirectDecodeLayerWeights> layers(dims.num_layers);
    for (uint32_t li = 0u; li < dims.num_layers; ++li) layers[li] = make_ep4_layer(li);
    auto ws = make_ws();

    dd::DirectDecodeConfig cfg{};
    cfg.enabled                 = true;
    cfg.max_rows                = 6u;
    cfg.ep4_pingpong            = true;
    cfg.single_chain_ar         = true;
    cfg.single_chain_max_layers = 40u;

    uint32_t launches = 0u, drains = 0u;
    auto backend = make_real_compile_backend(sync_cfg, launches, drains);
    dd::DirectDecodeRoceArFn roce_fn = [](uint64_t, uint64_t, size_t, std::string*) { return true; };

    dd::DirectDecodeEngine eng;
    std::string err;
    std::unordered_map<uint32_t, dd::DirectDecodeMmeBank> banks;
    banks.emplace(rows, mb);
    CHECK(eng.init_multi_bucket(cfg, dims, backend, kb, banks, layers, ws, roce_fn, {rows}, 0u, &err));
    auto ep4_bind = make_ep4_binding(mb, eng.bucket_state(rows)->attn_sram);
    CHECK(eng.attach_ep4_pingpong(ep4_bind, &err));

    MockSmallRing128State ring;
    ring.init(0u);
    auto sc_bind = ring.make_binding(false, false, false, 40u, /*with_reduce_kern=*/true);
    CHECK(eng.attach_single_chain_ar(sc_bind, &err));
    digest_engine(eng, __LINE__);
    CHECK(eng.single_chain_ar_active(rows));
    CHECK(eng.single_chain_segment_count(rows) == 1u);

    const auto* bs = eng.bucket_state(rows);
    CHECK(bs != nullptr);
    // 80 ARs x 3 peer input slots x 24 active TPCs = 5,760 kArReduce patch sites inside the 1 mega-chain!
    uint32_t red_sites = 0u;
    for (const auto& s : bs->single_chain_plan.segments[0].va_sites) {
        if (s.kind == ::banz::core::chain::SumChainPatchKind::kArReduce) ++red_sites;
    }
    CHECK(red_sites == 80u * 3u * 24u);

    dd::DirectDecodeStepRequest req{};
    req.bucket_rows = rows; req.active_rows = rows; req.world_size = 4u; req.rank = 0u;
    dd::DirectDecodeStepStats stats{};
    launches = 0u;
    CHECK(eng.try_step(req, &stats, &err));
    digest_engine(eng, __LINE__);
    CHECK(launches == 1u);
    CHECK(stats.single_chain_segments_run == 1u);
    CHECK(stats.single_chain_inchain_ars == 80u);
    CHECK(stats.roce_pl_reduce_calls == 80u);
    // Byte-verify all 5,760 patched kArReduce peer VAs in live Host-ECB TPC memory match small_rx_va[bank][rank]!
    {
        const uint8_t* tpc_mem = bs->single_chain_plan.segments[0].chain.tpc_host_ptr;
        CHECK(tpc_mem != nullptr);
        for (const auto& s : bs->single_chain_plan.segments[0].va_sites) {
            if (s.kind != ::banz::core::chain::SumChainPatchKind::kArReduce) continue;
            uint32_t lo = 0u, hi = 0u;
            std::memcpy(&lo, tpc_mem + s.offset_lo, 4u);
            std::memcpy(&hi, tpc_mem + s.offset_hi, 4u);
            const uint64_t got_va = static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32u);
            const uint64_t exp_va = ring.last_step_patches[s.index].rank_rx_va[s.sub];
            CHECK(got_va == exp_va);
        }
    }
    std::printf("  1-Chain: segments=%u, inchain_ars=%u, reduce_peer_sites=%u\n",
                stats.single_chain_segments_run, stats.single_chain_inchain_ars, red_sites);
    std::printf("[PASS] test_inchain_reduce\n");
}

// ============================================================================
// Test 4: Full Live Serving Hook Profile (Engram L1/L14 + 8 Split KV-Source Layers)
// ============================================================================
void test_live_hooks_paged_split_profile() {
    std::printf("--- Test 4: Live Serving Hook Profile (Engram L1/L14 + 8 Paged Split KV-Source Hooks) ---\n");
    const uint32_t rows = 6u;
    const ge::ChainSyncConfig sync_cfg = make_sm1_sync_cfg();
    const auto dims = make_ep4_dims();
    const auto kb   = make_dummy_kernels();
    auto mb         = make_ep4_mme_bank(rows);
    std::vector<dd::DirectDecodeLayerWeights> layers(dims.num_layers);
    for (uint32_t li = 0u; li < dims.num_layers; ++li) layers[li] = make_ep4_layer(li);
    auto ws = make_ws();

    dd::DirectDecodeConfig cfg{};
    cfg.enabled                      = true;
    cfg.max_rows                     = 6u;
    cfg.ep4_pingpong                 = true;
    cfg.single_chain_ar              = true;
    cfg.single_chain_max_layers      = 40u;

    uint32_t launches = 0u, drains = 0u;
    auto backend = make_real_compile_backend(sync_cfg, launches, drains);
    dd::DirectDecodeRoceArFn roce_fn = [](uint64_t, uint64_t, size_t, std::string*) { return true; };

    dd::DirectDecodeEngine eng;
    std::string err;
    std::unordered_map<uint32_t, dd::DirectDecodeMmeBank> banks;
    banks.emplace(rows, mb);
    CHECK(eng.init_multi_bucket(cfg, dims, backend, kb, banks, layers, ws, roce_fn, {rows}, 0u, &err));

    // Attach live paged attention (split on the 8 KV-source layers: L2,8,14,20,24,28,32,36).
    std::vector<dd::DirectDecodePagedAttnLayer> paged(dims.num_layers);
    for (uint32_t li = 0u; li < dims.num_layers; ++li) {
        auto& pa = paged[li];
        pa.split_for_idx = dd::DirectDecodeTopology::is_index_source(li);
        pa.attn_in_va    = kHbmBase + 0x06000000ULL + static_cast<uint64_t>(li) * 0x10000ULL;
        pa.mla_attn.kernel_text_hbm_va = kHbmBase + 0x00700000ULL;
        pa.mla_attn.code_hash          = 0x11223344ULL;
        pa.mla_attn.small_vlm          = true;
        pa.mla_attn.grid_size[0]       = 24u;
        pa.mla_attn.box_size[0]        = 1u;
        for (uint32_t ti = 0u; ti < 11u; ++ti) {
            pa.mla_attn.tensors.push_back(
                ge::make_tpc_tensor_2d(kHbmBase + 0x06600000ULL + static_cast<uint64_t>(ti) * 0x10000ULL,
                                       ge::kTpcDtBf16, 512u, 96u));
        }
        pa.mla_attn.srfs = {rows, 16u, 128u, 512u, 0u};
    }
    CHECK(eng.attach_paged_bucket(rows, paged, &err));
    if (!err.empty()) std::fprintf(stderr, "attach_paged_bucket err=%s\n", err.c_str());

    auto ep4_bind = make_ep4_binding(mb, eng.bucket_state(rows)->attn_sram);
    CHECK(eng.attach_ep4_pingpong(ep4_bind, &err));

    MockSmallRing128State ring;
    ring.init(0u);
    auto sc_bind = ring.make_binding(/*has_engram=*/true, /*has_kv_sources=*/true,
                                     /*has_target_taps=*/false, /*max_layers=*/40u);
    sc_bind.has_index_sources = true;
    CHECK(eng.attach_single_chain_ar(sc_bind, &err));
    digest_engine(eng, __LINE__);
    if (!err.empty()) std::fprintf(stderr, "attach_single_chain_ar(hooks) err=%s\n", err.c_str());
    CHECK(eng.single_chain_ar_active(rows));
    const uint32_t n_segs = eng.single_chain_segment_count(rows);
    CHECK(n_segs == 11u); // L0 | L1..2p | 2q..8p | 8q..13 | 14p | 14q..20p | 20q..24p | 24q..28p | 28q..32p | 32q..36p | 36q..39

    std::vector<uint32_t> fired_engram;
    std::vector<uint32_t> fired_kv;

    dd::DirectDecodeStepRequest req{};
    req.bucket_rows             = rows;
    req.active_rows             = rows;
    req.world_size              = 4u;
    req.rank                    = 0u;
    req.require_full_step_hooks = true;
    req.has_engram              = true;
    req.has_kv_sources          = true;
    req.has_index_sources       = true;
    req.hooks.before_layers_fn  = [](std::string*) { return true; };
    req.hooks.engram_layer_fn   = [&](uint32_t li, std::string*) {
        fired_engram.push_back(li);
        return true;
    };
    req.hooks.kv_source_layer_fn = [&](uint32_t li, std::string*) {
        fired_kv.push_back(li);
        return true;
    };
    req.hooks.after_layers_fn = [](std::string*) { return true; };

    launches = 0u;
    dd::DirectDecodeStepStats stats{};
    CHECK(eng.try_step(req, &stats, &err));
    digest_engine(eng, __LINE__);
    if (!err.empty()) std::fprintf(stderr, "live-hook step err=%s\n", err.c_str());
    CHECK(launches == 11u);
    CHECK(stats.single_chain_segments_run == 11u);
    CHECK(stats.single_chain_inchain_ars == 80u);
    CHECK(stats.engram_hooks_run == 2u);
    CHECK(stats.kv_source_hooks_run == 8u);
    CHECK(fired_engram == std::vector<uint32_t>({1u, 14u}));
    CHECK(fired_kv == std::vector<uint32_t>({2u, 8u, 14u, 20u, 24u, 28u, 32u, 36u}));
    std::printf("  Live-Hook Paged Profile: 99+80 -> %u mega-chains (all 80 ARs IN-CHAIN), mme_hbm=%.1f KiB\n",
                n_segs, static_cast<double>(eng.single_chain_mme_hbm_bytes(rows)) / 1024.0);
    std::printf("[PASS] test_live_hooks_paged_split_profile\n");
}

// ============================================================================
// Test 4b: Rank 0 of a DSpark run (`BANZ_DSV41_DD_SINGLE_CHAIN_R0_TAPS`). The runner binds rank 0's tap sink
// after boot has staged the single chain, so the boot plan had no target taps while every step asks for them:
// rank 0 fell back to per-layer chains and host-posted all-reduces on every step (live b6 trace and PROF_DD).
// ============================================================================

struct R0TapStep {
    dd::DirectDecodeStepStats stats{};
    std::vector<uint32_t>     taps;
    uint32_t                  segments = 0u;
    bool                      ok       = false;
};

// Paged attention as live: split on the 8 index-source layers (L2, 8, 14, 20, 24, 28, 32, 36).
std::vector<dd::DirectDecodePagedAttnLayer> make_live_paged_layers(uint32_t n_layers, uint32_t rows) {
    std::vector<dd::DirectDecodePagedAttnLayer> paged(n_layers);
    for (uint32_t li = 0u; li < n_layers; ++li) {
        auto& pa = paged[li];
        pa.split_for_idx = dd::DirectDecodeTopology::is_index_source(li);
        pa.attn_in_va    = kHbmBase + 0x06000000ULL + static_cast<uint64_t>(li) * 0x10000ULL;
        pa.mla_attn.kernel_text_hbm_va = kHbmBase + 0x00700000ULL;
        pa.mla_attn.code_hash          = 0x11223344ULL;
        pa.mla_attn.small_vlm          = true;
        pa.mla_attn.grid_size[0]       = 24u;
        pa.mla_attn.box_size[0]        = 1u;
        for (uint32_t ti = 0u; ti < 11u; ++ti) {
            pa.mla_attn.tensors.push_back(
                ge::make_tpc_tensor_2d(kHbmBase + 0x06600000ULL + static_cast<uint64_t>(ti) * 0x10000ULL,
                                       ge::kTpcDtBf16, 512u, 96u));
        }
        pa.mla_attn.srfs = {rows, 16u, 128u, 512u, 0u};
    }
    return paged;
}

// A serving step on rank 0 once the runner has bound the tap sink: the session asks for the L37..L39 taps.
dd::DirectDecodeStepRequest make_rank0_dspark_request(uint32_t rows, std::vector<uint32_t>& taps) {
    dd::DirectDecodeStepRequest req{};
    req.bucket_rows              = rows;
    req.active_rows              = rows;
    req.world_size               = 4u;
    req.rank                     = 0u;
    req.require_full_step_hooks  = true;
    req.has_engram               = true;
    req.has_kv_sources           = true;
    req.has_index_sources        = true;
    req.has_target_taps          = true;
    req.hooks.before_layers_fn   = [](std::string*) { return true; };
    req.hooks.engram_layer_fn    = [](uint32_t, std::string*) { return true; };
    req.hooks.kv_source_layer_fn = [](uint32_t, std::string*) { return true; };
    req.hooks.after_layers_fn    = [](std::string*) { return true; };
    req.hooks.target_tap_fn      = [&taps](uint32_t li, std::string*) {
        taps.push_back(li);
        return true;
    };
    return req;
}

// Rank 0 of the live b6 shape: paged split layers, Engram + KV-source + index hooks, canonical in-chain reduce.
struct Rank0DsparkRig {
    static constexpr uint32_t kRows = 6u;
    uint32_t                  launches = 0u;
    uint32_t                  drains   = 0u;
    MockSmallRing128State     ring;          // prepare_batch_fn captures it; steps call it
    dd::DirectDecodeConfig    cfg{};
    dd::DirectDecodeEngine    eng;
    std::string               err;

    // Boot: engine, paged attention, EP4 ping-pong, then single-chain staging before the tap sink is bound.
    bool boot(bool plan_taps_ahead) {
        const auto dims = make_ep4_dims();
        const auto mb   = make_ep4_mme_bank(kRows);
        std::vector<dd::DirectDecodeLayerWeights> layers(dims.num_layers);
        for (uint32_t li = 0u; li < dims.num_layers; ++li) layers[li] = make_ep4_layer(li);
        cfg.enabled                 = true;
        cfg.max_rows                = kRows;
        cfg.ep4_pingpong            = true;
        cfg.single_chain_ar         = true;
        cfg.single_chain_max_layers = 40u;
        cfg.single_chain_r0_taps    = plan_taps_ahead;
        std::unordered_map<uint32_t, dd::DirectDecodeMmeBank> banks;
        banks.emplace(kRows, mb);
        dd::DirectDecodeRoceArFn roce_fn = [](uint64_t, uint64_t, size_t, std::string*) { return true; };
        if (!eng.init_multi_bucket(cfg, dims, make_real_compile_backend(make_sm1_sync_cfg(), launches, drains),
                                   make_dummy_kernels(), banks, layers, make_ws(), roce_fn, {kRows},
                                   0u, &err) ||
            !eng.attach_paged_bucket(kRows, make_live_paged_layers(dims.num_layers, kRows), &err) ||
            !eng.attach_ep4_pingpong(make_ep4_binding(mb, eng.bucket_state(kRows)->attn_sram), &err)) {
            return false;
        }
        ring.init(0u);
        const bool plan_taps = dd::dd_single_chain_plans_target_taps(/*sink_bound=*/false,
                                                                     /*rank0_tap_expected=*/true, cfg);
        auto sc_bind = ring.make_binding(true, true, plan_taps, 40u, /*with_reduce_kern=*/true);
        sc_bind.has_index_sources = true;
        return eng.attach_single_chain_ar(sc_bind, &err);
    }
};

R0TapStep run_rank0_dspark_step(bool plan_taps_ahead) {
    R0TapStep out;
    Rank0DsparkRig rig;
    if (!rig.boot(plan_taps_ahead)) {
        std::fprintf(stderr, "rank0 dspark boot err=%s\n", rig.err.c_str());
        return out;
    }
    out.segments = rig.eng.single_chain_segment_count(Rank0DsparkRig::kRows);
    const dd::DirectDecodeStepRequest req = make_rank0_dspark_request(Rank0DsparkRig::kRows, out.taps);
    out.ok = rig.eng.try_step(req, &out.stats, &rig.err);
    digest_engine(rig.eng, __LINE__);
    if (!out.ok) std::fprintf(stderr, "rank0 dspark step err=%s\n", rig.err.c_str());
    return out;
}

void test_rank0_dspark_taps_keep_single_chain() {
    std::printf("--- Test 4b: Rank 0 DSpark taps planned at boot keep the single chain ---\n");
    CHECK(!dd::dd_single_chain_plans_target_taps(false, true, dd::DirectDecodeConfig{})); // default off
    CHECK(dd::dd_single_chain_plans_target_taps(true, false, dd::DirectDecodeConfig{}));  // bound sink: as before

    const R0TapStep today = run_rank0_dspark_step(/*plan_taps_ahead=*/false);
    CHECK(today.ok);
    CHECK(today.segments == 11u);
    CHECK(today.stats.single_chain_segments_run == 0u); // per-layer fallback: the defect, unchanged when off
    CHECK(today.stats.layers_executed == 40u);
    CHECK(today.taps == std::vector<uint32_t>({37u, 38u, 39u}));

    const R0TapStep fixed = run_rank0_dspark_step(/*plan_taps_ahead=*/true);
    CHECK(fixed.ok);
    CHECK(fixed.segments == 14u); // the 11 live segments, each of L37, L38, L39 split after its attention AR
    CHECK(fixed.stats.single_chain_segments_run == 14u);
    CHECK(fixed.stats.single_chain_inchain_ars == 80u);
    CHECK(fixed.stats.target_tap_hooks_run == 3u);
    CHECK(fixed.stats.layers_executed == 40u);
    CHECK(fixed.taps == std::vector<uint32_t>({37u, 38u, 39u}));
    std::printf("[PASS] test_rank0_dspark_taps_keep_single_chain\n");
}

// ============================================================================
// Test 5: Fail-Closed Guards (Env Default OFF, SOB Collision, msb_sid, Bad LBW, Fallback Detach)
// ============================================================================
void test_fail_closed_guards() {
    std::printf("--- Test 5: Fail-Closed Safety Guards ---\n");
    const ge::ChainSyncConfig sync_cfg = make_sm1_sync_cfg();
    ge::ChainBuildOptions opts{};
    opts.in_chain_sob_reset = true;

    auto make_valid_ar_spec = [&]() {
        ge::RoceInChainArOpSpec rs{};
        rs.ar_index        = 0u;
        rs.num_doorbells   = 3u;
        rs.sm_dcore        = 1u;
        rs.rx_sob_id       = 2097u; // small_ring128 bank 0 on SM1 (msb_sid=1, disjoint from 2536..2559)
        rs.wait_target     = 3u;
        rs.db_fifo_lbw64   = {0x1000007FFD400000ULL, 0x1000007FFD480000ULL, 0x1000007FFD500000ULL};
        rs.db_dw1          = {(0u << 24u) | 1000u, (2u << 24u) | 1001u, (4u << 24u) | 1002u};
        return rs;
    };

    // 5a. Valid standalone kRoceInChainAr compiles & verifies cleanly.
    {
        auto rs = make_valid_ar_spec();
        ge::ChainOpSpec op{};
        op.engine_group    = ge::kScalGroupTpc;
        op.kind            = ge::ChainOpKind::kRoceInChainAr;
        op.flags           = ge::kChainOpExplicitSobSlots;
        op.signal_after    = true;
        op.signal_sob_slot = 14u;
        op.roce_inchain_ar = &rs;
        ge::CompiledChainImages out{};
        std::string err;
        CHECK(ge::compile_chain_images({op}, sync_cfg, opts, out, &err));
        CHECK(out.roce_inchain_ar_count == 1u && out.roce_inchain_ar_bindings.size() == 1u);
    }

    // 5b. SOB collision with PreparedChain compute SOB (2554) MUST fail closed.
    {
        auto rs = make_valid_ar_spec();
        rs.rx_sob_id = sync_cfg.tpc_sobs[0];
        ge::ChainOpSpec op{};
        op.engine_group    = ge::kScalGroupTpc;
        op.kind            = ge::ChainOpKind::kRoceInChainAr;
        op.roce_inchain_ar = &rs;
        ge::CompiledChainImages out{};
        std::string err;
        CHECK(!ge::compile_chain_images({op}, sync_cfg, opts, out, &err));
    }

    // 5c. SOB crossing 2048-SOB msb_sid boundary (e.g. 100 vs 2554) MUST fail closed.
    {
        auto rs = make_valid_ar_spec();
        rs.rx_sob_id = 100u;
        ge::ChainOpSpec op{};
        op.engine_group    = ge::kScalGroupTpc;
        op.kind            = ge::ChainOpKind::kRoceInChainAr;
        op.roce_inchain_ar = &rs;
        ge::CompiledChainImages out{};
        std::string err;
        CHECK(!ge::compile_chain_images({op}, sync_cfg, opts, out, &err));
    }

    // 5d. Unaligned or out-of-window NIC UMR LBW address MUST fail closed.
    {
        auto rs = make_valid_ar_spec();
        rs.db_fifo_lbw64[1] = 0x1000007FFD480004ULL; // Not 8B aligned!
        ge::ChainOpSpec op{};
        op.engine_group    = ge::kScalGroupTpc;
        op.kind            = ge::ChainOpKind::kRoceInChainAr;
        op.roce_inchain_ar = &rs;
        ge::CompiledChainImages out{};
        std::string err;
        CHECK(!ge::compile_chain_images({op}, sync_cfg, opts, out, &err));

        rs.db_fifo_lbw64[1] = 0x1000007FF8000000ULL; // Outside NIC UMR window!
        CHECK(!ge::compile_chain_images({op}, sync_cfg, opts, out, &err));
    }

    // 5e. Default DirectDecodeConfig has single_chain_ar == false.
    {
        dd::DirectDecodeConfig def_cfg{};
        CHECK(!def_cfg.single_chain_ar);
    }
    std::printf("[PASS] test_fail_closed_guards\n");
}

// ============================================================================
// Test 6: NIC DB FIFO Credit Polling After 80 Prior Small Calls + Depth Auto-Cap
// ============================================================================
void test_db_fifo_credit_polling_after_80_small_calls() {
    std::printf("--- Test 6: DB FIFO Credit Polling After 80 Small Calls + Mega-Chain Cap ---\n");

    // 6a. Exact usable DB FIFO credit calculation for Gaudi 2 64-entry User DB FIFO.
    CHECK(dd::ksob_detail::ksob_usable_db_fifo_credits(64u) == 61u);
    CHECK(dd::ksob_detail::ksob_usable_db_fifo_credits(128u) == 61u);
    CHECK(dd::ksob_detail::ksob_usable_db_fifo_credits(32u) == 30u);
    CHECK(dd::ksob_detail::ksob_usable_db_fifo_credits(0u) == 0u);
    CHECK(dd::ksob_detail::ksob_usable_db_fifo_credits(48u) == 0u); // non-power-of-2

    // 6b. Reproduce `prewarm: bucket=1 (80 small_calls) -> prewarm: bucket=6`:
    // After 80 small_calls on a 64-entry DB FIFO, `live_pi = 80 & 63 = 16`, while hardware
    // `live_ci` briefly lags at `18` (`used = 62`, `avail = 2`, 0 free credits after guard=2).
    // `wait_single_ep_db_fifo_credits` must spin until hardware drains `live_ci` to `16`,
    // set `waited == true`, and return `true` cleanly for `needed_entries = 11` (live b=6 segment)
    // and `needed_entries = 60` (max auto-capped 30-layer segment).
    {
        constexpr uint32_t kFifoMax = 64u;
        const uint32_t     live_pi  = 80u & (kFifoMax - 1u); // 16
        volatile uint32_t  hw_ci    = 18u;                   // used=62 -> 0 free credits!
        CHECK(!banz::inchain_roce::has_db_fifo_credit_fast(kFifoMax, live_pi, hw_ci, 1u));

        // The drain starts only once the waiter is seen spinning (its abort check runs), so the waiter always meets
        // the lagging ci first, however late either thread is scheduled; no sleep decides the outcome.
        std::atomic<uint32_t> polls{0u};
        std::thread nic_drain_thread([&]() {
            const auto give_up = std::chrono::steady_clock::now() + std::chrono::seconds(5);
            auto wait_polls = [&](uint32_t n) {
                while (polls.load(std::memory_order_acquire) < n && std::chrono::steady_clock::now() < give_up) {}
            };
            // Simulate hardware NIC draining the remaining entries of bucket=1's 80 small_calls.
            wait_polls(1u);
            hw_ci = 8u;  // partial drain: used=8, free=54 -> enough for 11, not yet 60
            wait_polls(polls.load(std::memory_order_acquire) + 2u);
            hw_ci = live_pi; // full drain: used=0, free=61 -> enough for 60
        });

        bool        waited = false;
        std::string abort_msg;
        std::string ferr;
        const bool  ok = dd::ksob_detail::wait_single_ep_db_fifo_credits(
            /*hw_nic=*/2u, kFifoMax, live_pi, &hw_ci, /*needed_entries=*/60u,
            /*timeout_ms=*/10000.0, [&]() { polls.fetch_add(1u, std::memory_order_acq_rel); return false; },
            &abort_msg, waited, &ferr);
        nic_drain_thread.join();
        CHECK(ok);
        CHECK(waited);
        CHECK(ferr.empty());
    }

    // 6c. Fail-closed timeout when hardware `live_ci` stays stuck after 80 small_calls.
    {
        constexpr uint32_t kFifoMax = 64u;
        const uint32_t     live_pi  = 80u & (kFifoMax - 1u);
        volatile uint32_t  stuck_ci = 18u;
        bool               waited   = false;
        std::string        abort_msg;
        std::string        ferr;
        const bool         ok = dd::ksob_detail::wait_single_ep_db_fifo_credits(
            /*hw_nic=*/2u, kFifoMax, live_pi, &stuck_ci, /*needed_entries=*/11u,
            /*timeout_ms=*/5.0, []() { return false; }, &abort_msg, waited, &ferr);
        CHECK(!ok);
        CHECK(waited);
        CHECK(ferr.find("timed out waiting for 11 NIC DB FIFO credits") != std::string::npos);
        CHECK(ferr.find("pi=16 ci=18 max=64") != std::string::npos);
    }

    // 6d. Auto-cap mega-chain depth in `attach_single_chain_ar` when `min_fifo_usable_credits=61`:
    // Even if `max_layers_per_chain=40` (80 ARs > 61 DB FIFO credits), `attach_single_chain_ar`
    // auto-caps `max_layers` to `61 / 2 = 30` -> 2 mega-chains (60 ARs + 20 ARs = 80 ARs),
    // guaranteeing no single mega-chain ever exceeds the NIC DB FIFO credit window.
    {
        constexpr uint32_t          rows     = 6u;
        const ge::ChainSyncConfig   sync_cfg = make_sm1_sync_cfg();
        const auto                  dims     = make_ep4_dims();
        const auto                  kb       = make_dummy_kernels();
        auto                        mb       = make_ep4_mme_bank(rows);
        std::vector<dd::DirectDecodeLayerWeights> layers(dims.num_layers);
        for (uint32_t li = 0u; li < dims.num_layers; ++li) layers[li] = make_ep4_layer(li);
        auto     ws       = make_ws();

        dd::DirectDecodeConfig cfg{};
        cfg.enabled                      = true;
        cfg.max_rows                     = 6u;
        cfg.ep4_pingpong                 = true;
        cfg.single_chain_ar              = true;
        cfg.single_chain_max_layers      = 40u;

        uint32_t launches = 0u, drains = 0u;
        auto     backend = make_real_compile_backend(sync_cfg, launches, drains);
        dd::DirectDecodeRoceArFn roce_fn = [](uint64_t, uint64_t, size_t, std::string*) { return true; };

        dd::DirectDecodeEngine eng;
        std::string            err;
        std::unordered_map<uint32_t, dd::DirectDecodeMmeBank> banks;
        banks.emplace(rows, mb);
        CHECK(eng.init_multi_bucket(cfg, dims, backend, kb, banks, layers, ws, roce_fn, {rows}, 1u, &err));
        auto ep4_bind = make_ep4_binding(mb, eng.bucket_state(rows)->attn_sram);
        CHECK(eng.attach_ep4_pingpong(ep4_bind, &err));

        MockSmallRing128State ring;
        ring.init(1u); // Rank 1
        // Simulate 80 prior small_calls from `prewarm: bucket=1` before attaching/running `bucket=6`!
        ring.ring_call_seq = 80u;
        for (auto& pi : ring.wqe_pi) pi = 80u;

        auto sc_bind = ring.make_binding(/*has_engram=*/false, /*has_kv_sources=*/false,
                                         /*has_target_taps=*/false, /*max_layers=*/40u);
        sc_bind.min_fifo_usable_credits = dd::ksob_detail::ksob_usable_db_fifo_credits(64u); // 61
        CHECK(sc_bind.min_fifo_usable_credits == 61u);
        CHECK(eng.attach_single_chain_ar(sc_bind, &err));
        digest_engine(eng, __LINE__);
        if (!err.empty()) std::fprintf(stderr, "attach_single_chain_ar(fifo_cap) err=%s\n", err.c_str());
        CHECK(eng.single_chain_ar_active(rows));
        // 40 layers capped at floor(61/2) = 30 layers/chain -> 2 chains (L0..29 = 60 ARs, L30..39 = 20 ARs)!
        CHECK(eng.single_chain_segment_count(rows) == 2u);

        dd::DirectDecodeStepRequest req{};
        req.bucket_rows = rows;
        req.active_rows = rows;
        req.world_size  = 4u;
        req.rank        = 1u;
        dd::DirectDecodeStepStats stats{};
        launches = 0u;
        CHECK(eng.try_step(req, &stats, &err));
        digest_engine(eng, __LINE__);
        CHECK(launches == 2u);
        CHECK(stats.single_chain_segments_run == 2u);
        CHECK(stats.single_chain_inchain_ars == 80u);
        CHECK(ring.ring_call_seq == 160u); // 80 (bucket=1) + 80 (bucket=6) = 160 cleanly wrapped across 128 banks!
        std::printf("  DB FIFO Auto-Cap (61 credits after 80 prior small_calls): 40 layers -> %u chains (<=60 ARs/chain, ring_pos 80->%u)\n",
                    eng.single_chain_segment_count(rows), ring.ring_call_seq);
    }

    std::printf("[PASS] test_db_fifo_credit_polling_after_80_small_calls\n");
}

// ============================================================================
// Test 7: Live kernel_epoch Bump (Prefill Lazy-Load / Mid-Step Hook) + Fast Peer Abort
// ============================================================================
void test_kernel_epoch_bump_sync_and_peer_abort() {
    std::printf("--- Test 7: kernel_epoch Bump Auto-Sync + Fast Peer Abort ---\n");
    constexpr uint32_t        rows     = 6u;
    const ge::ChainSyncConfig sync_cfg = make_sm1_sync_cfg();
    const auto                dims     = make_ep4_dims();
    const auto                kb       = make_dummy_kernels();
    auto                      mb       = make_ep4_mme_bank(rows);
    std::vector<dd::DirectDecodeLayerWeights> layers(dims.num_layers);
    for (uint32_t li = 0u; li < dims.num_layers; ++li) layers[li] = make_ep4_layer(li);
    auto     ws       = make_ws();

    dd::DirectDecodeConfig cfg{};
    cfg.enabled                      = true;
    cfg.max_rows                     = 6u;
    cfg.ep4_pingpong                 = true;
    cfg.single_chain_ar              = true;
    cfg.single_chain_max_layers      = 40u;

    uint64_t live_epoch        = 1ULL;
    bool     inject_launch_err = false;
    uint32_t launches          = 0u;
    uint32_t drains            = 0u;
    uint64_t last_seen_epoch   = 0ULL;

    dd::DirectDecodeBackend backend = dd::DirectDecodeBackend::make_cpu_mock(
        [&](const ge::PreparedChain& ch, std::string* err) -> bool {
            CHECK(ch.valid());
            if (inject_launch_err) {
                if (err != nullptr) *err = "injected launch failure for peer abort test";
                return false;
            }
            if (ch.kernel_epoch != live_epoch) {
                if (err != nullptr) {
                    *err = "Stale PreparedChain kernel_epoch mismatch (re-prepare after hot-swap)";
                }
                return false;
            }
            last_seen_epoch = ch.kernel_epoch;
            ++launches;
            return true;
        },
        [&drains](double, std::string*) -> bool {
            ++drains;
            return true;
        });
    backend.sram_base                      = kSramBase;
    backend.sram_bytes                     = kSramBytes;
    backend.collective_orders_after_chains = true;
    backend.kernel_epoch                   = live_epoch;
    backend.live_kernel_epoch_fn           = [&live_epoch]() noexcept -> uint64_t { return live_epoch; };
    backend.compile_fn                     = [sync_cfg](const std::vector<ge::ChainOpSpec>& ops,
                                    const ge::ChainBuildOptions& opts,
                                    ge::CompiledChainImages& out,
                                    std::string* err) -> bool {
        return ge::compile_chain_images(ops, sync_cfg, opts, out, err);
    };

    dd::DirectDecodeRoceArFn roce_fn = [](uint64_t, uint64_t, size_t, std::string*) { return true; };

    dd::DirectDecodeEngine eng;
    std::string            err;
    std::unordered_map<uint32_t, dd::DirectDecodeMmeBank> banks;
    banks.emplace(rows, mb);
    CHECK(eng.init_multi_bucket(cfg, dims, backend, kb, banks, layers, ws, roce_fn, {rows}, 1u, &err));

    // Attach paged attention with live split hooks so we can also test mid-step epoch bump.
    std::vector<dd::DirectDecodePagedAttnLayer> paged(dims.num_layers);
    for (uint32_t li = 0u; li < dims.num_layers; ++li) {
        auto& pa = paged[li];
        pa.split_for_idx               = dd::DirectDecodeTopology::is_index_source(li);
        pa.attn_in_va                  = kHbmBase + 0x06000000ULL + static_cast<uint64_t>(li) * 0x10000ULL;
        pa.mla_attn.kernel_text_hbm_va = kHbmBase + 0x00700000ULL;
        pa.mla_attn.code_hash          = 0x11223344ULL;
        pa.mla_attn.small_vlm          = true;
        pa.mla_attn.grid_size[0]       = 24u;
        pa.mla_attn.box_size[0]        = 1u;
        for (uint32_t ti = 0u; ti < 11u; ++ti) {
            pa.mla_attn.tensors.push_back(
                ge::make_tpc_tensor_2d(kHbmBase + 0x06600000ULL + static_cast<uint64_t>(ti) * 0x10000ULL,
                                       ge::kTpcDtBf16, 512u, 96u));
        }
        pa.mla_attn.srfs = {rows, 16u, 128u, 512u, 0u};
    }
    CHECK(eng.attach_paged_bucket(rows, paged, &err));
    auto ep4_bind = make_ep4_binding(mb, eng.bucket_state(rows)->attn_sram);
    CHECK(eng.attach_ep4_pingpong(ep4_bind, &err));

    MockSmallRing128State ring;
    ring.init(1u);
    uint32_t    abort_calls = 0u;
    std::string last_abort_reason;
    auto        sc_bind = ring.make_binding(/*has_engram=*/true, /*has_kv_sources=*/true,
                                     /*has_target_taps=*/false, /*max_layers=*/40u);
    sc_bind.has_index_sources       = true;
    sc_bind.min_fifo_usable_credits = 61u;
    sc_bind.abort_collective_fn     = [&](const std::string& why) {
        ++abort_calls;
        last_abort_reason = why;
    };
    CHECK(eng.attach_single_chain_ar(sc_bind, &err));
    digest_engine(eng, __LINE__);
    CHECK(eng.single_chain_segment_count(rows) == 11u);

    bool bump_epoch_mid_step = false;
    dd::DirectDecodeStepRequest req{};
    req.bucket_rows             = rows;
    req.active_rows             = rows;
    req.world_size              = 4u;
    req.rank                    = 1u;
    req.require_full_step_hooks = true;
    req.has_engram              = true;
    req.has_kv_sources          = true;
    req.has_index_sources       = true;
    req.hooks.before_layers_fn  = [](std::string*) { return true; };
    req.hooks.engram_layer_fn   = [](uint32_t, std::string*) { return true; };
    req.hooks.kv_source_layer_fn = [&](uint32_t li, std::string*) {
        if (bump_epoch_mid_step && li == 8u) {
            // Simulate an unrelated accelerator ELF loading mid-step inside a hook!
            live_epoch = 3ULL;
        }
        return true;
    };
    req.hooks.after_layers_fn = [](std::string*) { return true; };

    // Step 1 at live_epoch = 1.
    dd::DirectDecodeStepStats stats{};
    CHECK(eng.try_step(req, &stats, &err));
    digest_engine(eng, __LINE__);
    CHECK(launches == 11u && last_seen_epoch == 1ULL && ring.ring_call_seq == 80u && abort_calls == 0u);

    // Simulate 8K_COLD prefill lazy-loading a prefill ELF: live_epoch bumps 1 -> 2.
    live_epoch = 2ULL;
    eng.sync_kernel_epoch(live_epoch);
    launches = 0u;
    stats    = {};
    CHECK(eng.try_step(req, &stats, &err));
    digest_engine(eng, __LINE__);
    if (!err.empty()) std::fprintf(stderr, "epoch=2 step err=%s\n", err.c_str());
    CHECK(launches == 11u && last_seen_epoch == 2ULL && ring.ring_call_seq == 160u && abort_calls == 0u);

    // Step 3: mid-step epoch bump 2 -> 3 inside L8 kv_source hook (without external sync_kernel_epoch call!).
    bump_epoch_mid_step = true;
    launches            = 0u;
    stats               = {};
    CHECK(eng.try_step(req, &stats, &err));
    digest_engine(eng, __LINE__);
    if (!err.empty()) std::fprintf(stderr, "epoch=3 mid-step err=%s\n", err.c_str());
    CHECK(launches == 11u && last_seen_epoch == 3ULL && ring.ring_call_seq == 240u && abort_calls == 0u);

    // Step 4: injected launch error must fire abort_collective_fn immediately so peers never hang in kSob.
    inject_launch_err = true;
    err.clear();
    CHECK(!eng.try_step(req, &stats, &err));
    CHECK(abort_calls == 1u);
    CHECK(last_abort_reason.find("injected launch failure") != std::string::npos);

    std::printf("  kernel_epoch 1->2 (8K_COLD prefill) & 2->3 (mid-step hook): 0 stale-epoch errors, ring_pos 0->%u, fast peer abort verified\n",
                ring.ring_call_seq);
    std::printf("[PASS] test_kernel_epoch_bump_sync_and_peer_abort\n");
}

void test_champion_stack_composition() {
    std::printf("[TEST] test_champion_stack_composition (1-chain + CORE_PLUS_SINKHORN + LATE_SHARED + paged)\n");

    const uint32_t rows = 6u;
    auto dims = make_ep4_dims();
    auto kb   = make_dummy_kernels();
    // Populate the fused TPC op kernels (CORE_PLUS_SINKHORN: hc_stage_q32 + dq_sinkhorn + reduce_sinkhorn).
    kb.hc_stage_q32.hbm_va       = kHbmBase + 0x00410000ULL;
    kb.hc_stage_q32.code_hash    = kb.hc_stage_q32.hbm_va;
    kb.hc_stage_q32.small_vlm    = true;
    kb.dq_sinkhorn_bf16.hbm_va   = kHbmBase + 0x00420000ULL;
    kb.dq_sinkhorn_bf16.code_hash = kb.dq_sinkhorn_bf16.hbm_va;
    kb.dq_sinkhorn_bf16.small_vlm = true;

    auto mb = make_ep4_mme_bank(rows);
    std::vector<dd::DirectDecodeLayerWeights> layers;
    layers.reserve(dims.num_layers);
    for (uint32_t li = 0u; li < dims.num_layers; ++li) layers.push_back(make_ep4_layer(li));
    auto     ws      = make_ws();

    // Run both non-paged (1 mega-chain) and paged+live-hooks (11 mega-chains, BANZ_UNIFIED_KV_POOL compatible).
    for (int mode = 0; mode < 2; ++mode) {
        const bool paged_mode = (mode == 1);

        dd::DirectDecodeConfig cfg{};
        cfg.enabled                      = true;
        cfg.max_rows                     = rows;
        cfg.ep4_pingpong                 = true;
        cfg.single_chain_ar              = true;
        cfg.single_chain_max_layers      = 40u;
        cfg.fused_tpc_ops                = true;
        cfg.fused_sinkhorn               = true;
        cfg.late_shared                  = true;

        const uint64_t reduce_sink_va = kHbmBase + 0x00850000ULL;
        uint32_t n_hc_stage       = 0u;
        uint32_t n_dq_sinkhorn    = 0u;
        uint32_t n_reduce_sink    = 0u;
        uint32_t n_standalone_snk = 0u;
        uint32_t n_oa_mode4       = 0u;
        uint32_t n_inchain_ar     = 0u;
        uint32_t launches         = 0u;
        uint32_t drains           = 0u;
        bool     counting_sc      = false;

        ge::ChainSyncConfig sync_cfg = make_sm1_sync_cfg();
        dd::DirectDecodeBackend backend = dd::DirectDecodeBackend::make_cpu_mock(
            [&](const ge::PreparedChain& ch, std::string*) -> bool {
                CHECK(ch.valid());
                ++launches;
                return true;
            },
            [&drains](double, std::string*) -> bool {
                ++drains;
                return true;
            });
        backend.sram_base                      = kSramBase;
        backend.sram_bytes                     = kSramBytes;
        backend.collective_orders_after_chains = true;
        backend.kernel_epoch                   = 1ULL;
        backend.live_kernel_epoch_fn           = []() noexcept { return 1ULL; };
        backend.compile_fn = [&](const std::vector<ge::ChainOpSpec>& ops,
                                       const ge::ChainBuildOptions& opts,
                                       ge::CompiledChainImages& out,
                                       std::string* err) -> bool {
            // Count ops ONLY during attach_single_chain_ar mega-chain compilation.
            if (counting_sc) {
                for (const auto& op : ops) {
                    if (op.kind == ge::ChainOpKind::kRoceInChainAr) {
                        ++n_inchain_ar;
                    } else if (op.kind == ge::ChainOpKind::kNormal && op.engine_group == ge::kScalGroupTpc) {
                        const uint64_t kva = op.tpc.kernel_text_hbm_va;
                        if (kva == kb.hc_stage_q32.hbm_va) ++n_hc_stage;
                        else if (kva == kb.dq_sinkhorn_bf16.hbm_va) ++n_dq_sinkhorn;
                        else if (kva == reduce_sink_va) ++n_reduce_sink;
                        else if (kva == kb.hc_sinkhorn_f32.hbm_va) ++n_standalone_snk;
                        else if (kva == kb.bf16_to_f8_row.hbm_va && !op.tpc.srfs.empty() && op.tpc.srfs[0] == 4u) {
                            ++n_oa_mode4;
                        }
                    }
                }
            }
            return ge::compile_chain_images(ops, sync_cfg, opts, out, err);
        };


        auto roce_fn = [](uint64_t, uint64_t, size_t, std::string*) -> bool {
            CHECK(false && "legacy RoCE fallback must not execute when single_chain_ar is active");
            return false;
        };

        dd::DirectDecodeEngine eng;
        std::string            err;
        std::unordered_map<uint32_t, dd::DirectDecodeMmeBank> banks;
        banks.emplace(rows, mb);
        // Test Rank 0 so late_shared (`defer_shared_tail`) is active on every layer!
        CHECK(eng.init_multi_bucket(cfg, dims, backend, kb, banks, layers, ws, roce_fn, {rows}, /*rank=*/0u, &err));
        if (!err.empty()) std::fprintf(stderr, "champion init err=%s\n", err.c_str());

        if (paged_mode) {
            std::vector<dd::DirectDecodePagedAttnLayer> paged(dims.num_layers);
            for (uint32_t li = 0u; li < dims.num_layers; ++li) {
                auto& pa = paged[li];
                pa.split_for_idx               = dd::DirectDecodeTopology::is_index_source(li);
                pa.attn_in_va                  = kHbmBase + 0x06000000ULL + static_cast<uint64_t>(li) * 0x10000ULL;
                pa.mla_attn.kernel_text_hbm_va = kHbmBase + 0x00700000ULL;
                pa.mla_attn.code_hash          = 0x11223344ULL;
                pa.mla_attn.small_vlm          = true;
                pa.mla_attn.grid_size[0]       = 24u;
                pa.mla_attn.box_size[0]        = 1u;
                for (uint32_t ti = 0u; ti < 11u; ++ti) {
                    pa.mla_attn.tensors.push_back(
                        ge::make_tpc_tensor_2d(kHbmBase + 0x06600000ULL + static_cast<uint64_t>(ti) * 0x10000ULL,
                                               ge::kTpcDtBf16, 512u, 96u));
                }
                pa.mla_attn.srfs = {rows, 16u, 128u, 512u, 0u};
            }
            CHECK(eng.attach_paged_bucket(rows, paged, &err));
        }

        auto ep4_bind = make_ep4_binding(mb, eng.bucket_state(rows)->attn_sram);
        ep4_bind.kernels.reduce_sinkhorn_f8.hbm_va    = reduce_sink_va;
        ep4_bind.kernels.reduce_sinkhorn_f8.code_hash = reduce_sink_va;
        ep4_bind.kernels.reduce_sinkhorn_f8.small_vlm = true;
        CHECK(eng.attach_ep4_pingpong(ep4_bind, &err));

        MockSmallRing128State ring;
        ring.init(0u);
        auto sc_bind = ring.make_binding(/*has_engram=*/paged_mode, /*has_kv_sources=*/paged_mode,
                                         /*has_target_taps=*/false, /*max_layers=*/40u);
        sc_bind.has_index_sources       = paged_mode;
        sc_bind.min_fifo_usable_credits = paged_mode ? 61u : 80u;
        counting_sc = true;
        CHECK(eng.attach_single_chain_ar(sc_bind, &err));
        digest_engine(eng, __LINE__);
        counting_sc = false;
        if (!err.empty()) std::fprintf(stderr, "champion attach_single_chain_ar err=%s\n", err.c_str());

        // Verify ALL Champion fused kernels are active inside the mega-chain!
        CHECK(n_inchain_ar == 80u);
        CHECK(n_hc_stage == (paged_mode ? 80u : 40u)); // paged: 40 Attn + 40 FFN; nonpaged: 40 FFN (Attn already 1-op Mode 2)
        CHECK(n_dq_sinkhorn == 40u);    // 40 Attn fused dq+sinkhorn ops
        CHECK(n_reduce_sink == 40u);    // 40 FFN fused ep4_reduce+sinkhorn ops
        CHECK(n_standalone_snk == 0u);  // 0 standalone mhc_sinkhorn_f32 launches!
        CHECK(n_oa_mode4 == 40u);       // 40 Attn fused bf16_to_f8_row mode 4 ops

        // Every sum is reduced in the chain: 80 x 3 peer slots x 24 TPCs.
        const dd::DirectDecodeBucketState* bs = eng.bucket_state(rows);
        CHECK(bs != nullptr && bs->single_chain_ready);
        uint32_t total_peer_sites = 0u;
        for (const auto& seg : bs->single_chain_plan.segments) {
            for (const auto& site : seg.va_sites) {
                if (site.kind == ::banz::core::chain::SumChainPatchKind::kArReduce) ++total_peer_sites;
            }
        }
        CHECK(total_peer_sites == 80u * 3u * 24u);

        // Execute 2 decode steps to prove full per-step patching + bank cycling + 0 fallbacks.
        dd::DirectDecodeStepRequest req{};
        req.bucket_rows             = rows;
        req.active_rows             = rows;
        req.world_size              = 4u;
        req.rank                    = 0u;
        req.require_full_step_hooks = true;
        req.has_engram              = paged_mode;
        req.has_kv_sources          = paged_mode;
        req.has_index_sources       = paged_mode;
        req.hooks.before_layers_fn  = [](std::string*) { return true; };
        req.hooks.after_layers_fn   = [](std::string*) { return true; };
        if (paged_mode) {
            req.hooks.engram_layer_fn    = [](uint32_t, std::string*) { return true; };
            req.hooks.kv_source_layer_fn = [](uint32_t, std::string*) { return true; };
        }
        for (int step = 0; step < 2; ++step) {
            dd::DirectDecodeStepStats stats{};
            CHECK(eng.try_step(req, &stats, &err));
            digest_engine(eng, __LINE__);
            if (!err.empty()) std::fprintf(stderr, "champion step %d err=%s\n", step, err.c_str());
            CHECK(stats.single_chain_inchain_ars == 80u);
            CHECK(stats.roce_pl_reduce_calls == 80u);
            CHECK(stats.layers_executed == 40u);
        }
        std::printf("  mode=%s: segs=%u hc_stage=%u dq_sink=%u red_sink=%u standalone_sink=%u oa_m4=%u reduce_sites=%u ars=%u OK\n",
                    paged_mode ? "paged_live_hooks" : "1chain_nonpaged",
                    eng.single_chain_segment_count(rows),
                    n_hc_stage, n_dq_sinkhorn, n_reduce_sink, n_standalone_snk, n_oa_mode4,
                    total_peer_sites, n_inchain_ar);
    }
    std::printf("[PASS] test_champion_stack_composition\n");
}

} // namespace

// ============================================================================
// Step 9: every chain the direct decode compiles goes through StepExecutor (BANZ_DSV41_STEP_ROUTE, off by default):
// a whole step part holds the engine's final op list and build options, StepExecutor plans and prepares it, and the
// route's port compiles it with the engine's own compile. On ranks 0 to 3 at 6 rows the 40 layer mega-chain
// compiles to the same options and images, and its patched TPC image after a first and a second step (the kept
// chain launched again) is the same, route off and on.
// ============================================================================
std::string repo_root() {
    const std::string here = __FILE__;  // <repo>/tests/test_dsv41_single_chain_ar.cpp
    const size_t      cut  = here.rfind("/tests/");
    return cut == std::string::npos ? std::string(".") : here.substr(0u, cut);
}

// One chain compiled: its build options as raw bytes, then its TPC and MME images.
std::string compiled_text(const ge::ChainBuildOptions& opts, const ge::CompiledChainImages& out) {
    std::string s(reinterpret_cast<const char*>(&opts), sizeof(opts));
    s.append(reinterpret_cast<const char*>(out.tpc_img.data()), out.tpc_img.size());
    s.append(reinterpret_cast<const char*>(out.mme_img.data()), out.mme_img.size());
    return s;
}

struct RouteRun {
    bool                     ok = false;
    std::string              error;
    std::vector<std::string> compiles;  // every chain the engine compiled, in order
    std::vector<std::string> steps;     // the mega-chain's patched TPC image after each step
    uint64_t                 handoffs = 0u;
};

// Everything one engine reads while it runs (the ring's callbacks and the backend's counters live here).
struct RouteRig {
    static constexpr uint32_t                 kRows = 6u;
    ge::ChainSyncConfig                       sync_cfg = make_sm1_sync_cfg();
    dd::DirectDecodeDims                      dims     = make_ep4_dims();
    dd::DirectDecodeMmeBank                   mb       = make_ep4_mme_bank(kRows);
    std::vector<dd::DirectDecodeLayerWeights> layers;
    uint32_t                                  launches = 0u, drains = 0u;
    MockSmallRing128State                     ring;
    dd::DirectDecodeEngine                    eng;
};

// `rig.eng` booted on `rank` with the route over `spec` (empty: off); `flip` plants a build option fault.
bool boot_routed(RouteRig& rig, uint32_t rank, const std::string& spec, bool flip, RouteRun& r) {
    for (uint32_t li = 0u; li < rig.dims.num_layers; ++li) rig.layers.push_back(make_ep4_layer(li));
    dd::DirectDecodeConfig cfg{};
    cfg.enabled = true, cfg.max_rows = RouteRig::kRows,    cfg.drain_before_roce_ar = false, cfg.ep4_pingpong = true;
    cfg.single_chain_ar = true, cfg.single_chain_max_layers = 40u;
    cfg.step_route_spec = spec;
    auto backend        = make_real_compile_backend(rig.sync_cfg, rig.launches, rig.drains);
    backend.compile_fn  = [sync = rig.sync_cfg, &r, flip](const std::vector<ge::ChainOpSpec>& ops,
                                                         const ge::ChainBuildOptions& opts,
                                                         ge::CompiledChainImages& out, std::string* err) {
        ge::ChainBuildOptions o = opts;
        if (flip) o.enable_qman_compaction = !o.enable_qman_compaction;
        if (!ge::compile_chain_images(ops, sync, o, out, err)) return false;
        r.compiles.push_back(compiled_text(o, out));
        return true;
    };
    std::unordered_map<uint32_t, dd::DirectDecodeMmeBank> banks;
    banks.emplace(RouteRig::kRows, rig.mb);
    dd::DirectDecodeRoceArFn roce_fn = [](uint64_t, uint64_t, size_t, std::string*) { return true; };
    if (!rig.eng.init_multi_bucket(cfg, rig.dims, backend, make_dummy_kernels(), banks, rig.layers,
                                   make_ws(), roce_fn, {RouteRig::kRows}, rank, &r.error)) {
        return false;
    }
    const auto* bs = rig.eng.bucket_state(RouteRig::kRows);
    if (bs == nullptr || !rig.eng.attach_ep4_pingpong(make_ep4_binding(rig.mb, bs->attn_sram), &r.error)) return false;
    rig.ring.init(rank);
    return rig.eng.attach_single_chain_ar(rig.ring.make_binding(false, false, false, 40u), &r.error);
}

RouteRun route_run(uint32_t rank, const std::string& spec, bool flip = false) {
    RouteRun r;
    RouteRig rig;
    if (!boot_routed(rig, rank, spec, flip, r)) return r;
    dd::DirectDecodeStepRequest req{};
    req.bucket_rows = RouteRig::kRows, req.active_rows = RouteRig::kRows, req.world_size = 4u, req.rank = rank;
    req.require_full_step_hooks = false, req.has_engram = false, req.has_kv_sources = false;
    req.has_target_taps         = false;
    const auto*  bs    = rig.eng.bucket_state(RouteRig::kRows);
    const size_t bytes = rig.eng.single_chain_tpc_host_bytes(RouteRig::kRows);
    for (uint32_t step = 0u; step < 2u; ++step) {
        dd::DirectDecodeStepStats stats{};
        if (!rig.eng.try_step(req, &stats, &r.error)) return r;
        digest_engine(rig.eng, __LINE__);
        const uint8_t* img = bs->single_chain_plan.segments[0].chain.tpc_host_ptr;
        r.steps.emplace_back(reinterpret_cast<const char*>(img), img == nullptr ? 0u : bytes);
    }
    r.handoffs = rig.eng.step_route_handoffs();
    r.ok       = true;
    return r;
}

void test_step_route_byte_equal() {
    std::printf("--- Step 9: direct decode chains through StepExecutor, ranks 0 to 3 at 6 rows ---\n");
    const std::string spec = repo_root() + "/models/deepseek_v4_1_flash_1214.json";
    RouteRun          off0;
    for (uint32_t rank = 0u; rank < 4u; ++rank) {
        const RouteRun off = route_run(rank, "");
        const RouteRun on  = route_run(rank, spec);
        if (!off.ok || !on.ok) std::fprintf(stderr, "rank %u: off %s / on %s\n", rank, off.error.c_str(), on.error.c_str());
        CHECK(off.ok && on.ok);
        CHECK(!off.compiles.empty() && on.compiles == off.compiles);  // same options and images, every chain
        CHECK(on.steps.size() == 2u && on.steps == off.steps && !on.steps[1].empty());
        CHECK(off.handoffs == 0u && on.handoffs == on.compiles.size());  // every chain went through the route
        if (rank == 0u) off0 = off;
    }
    const RouteRun flipped = route_run(0u, "", true);
    CHECK(flipped.ok && flipped.compiles != off0.compiles);  // the compare sees one build option changed
    const RouteRun bad = route_run(0u, "/nonexistent/spec.json");
    CHECK(!bad.ok && bad.error.find("/nonexistent/spec.json") != std::string::npos);
    CHECK(dd::DirectDecodeConfig{}.step_route_spec.empty());
    ::unsetenv("BANZ_DSV41_STEP_ROUTE");
    CHECK(dd::DirectDecodeConfig::from_env().step_route_spec.empty());  // off by default
}

// ============================================================================
// The single chain takes the bucket's matrix attention (BANZ_DSV41_DD_MME_ATTN with on-card key lists). Every paged
// layer's TPC sink launch becomes key list, gather, QK, softmax, PV and merge inside the mega-chains of the live hook
// profile (engram, KV and index sources). The key lists and the mask sit at their workspace VAs
// (one chain, no host write between layers), the block's SOB slots stay clear of the in-chain AR's TPC slots 13
// to 15, and one step counts 40 matrix layers in one launch a segment. A step that moves a layer's lists runs
// the per-layer chains; host-staged key lists keep the single chain off. Off (the flag off, or on with no matrix
// plan) compiles the same bytes; the hashes printed here are compared across commits.
// ============================================================================
namespace sc_mme {

constexpr uint32_t kRows     = 6u;
constexpr uint32_t kKeys     = 640u;
constexpr uint64_t kPbVa     = kHbmBase + 0x05000000ULL;
constexpr uint64_t kSlVa     = kHbmBase + 0x05100000ULL;
constexpr uint64_t kMaskVa   = kHbmBase + 0x05200000ULL;
constexpr uint64_t kSinkText = kHbmBase + 0x00700000ULL;
constexpr uint64_t kListB    = uint64_t(kKeys) * kRows * sizeof(int32_t);

struct Opts {
    bool mme_flag     = true;  // BANZ_DSV41_DD_MME_ATTN
    bool mme_tmpl     = true;  // the bank holds the QK and PV templates the matrix plan needs
    bool keylist      = true;  // the on-card key list ELF is loaded
    bool single_chain = true;  // attach the single chain after the paged bucket
    enum Lists { kScalar, kVector, kTurns } lists = kScalar;  // key list kernel: today's, the vector one, both by turns
};

// What one compiled op list holds of the matrix block.
struct ChainFacts {
    uint32_t keylist = 0u, gather = 0u, softmax = 0u, merge = 0u, sink = 0u, qk = 0u, pv = 0u;
    bool     slots_clear = true;  // key list, gather, softmax signal TPC 10 to 12, merge 3, QK and PV MME 3, 4 or 7
    bool     lists_at_ws = true;  // key list, gather and softmax address the workspace lists, never a sentinel
    bool     kv_patched  = true;  // the gather's KV pool and ring carry the single chain's per-layer sentinels

    void add(const ChainFacts& o) noexcept {
        keylist += o.keylist, gather += o.gather, softmax += o.softmax, merge += o.merge;
        sink += o.sink, qk += o.qk, pv += o.pv;
        slots_clear = slots_clear && o.slots_clear;
        lists_at_ws = lists_at_ws && o.lists_at_ws;
        kv_patched  = kv_patched && o.kv_patched;
    }
};

dd::DirectDecodeKernelEntry kernel_at(uint64_t va) {
    dd::DirectDecodeKernelEntry e{};
    e.hbm_va    = va;
    e.code_hash = va;
    e.small_vlm = true;
    return e;
}

uint64_t keylist_text() { return kHbmBase + 0x00900000ULL; }
uint64_t vector_list_text() { return kHbmBase + 0x00980000ULL; }
uint64_t gather_text() { return kHbmBase + 0x00910000ULL; }
uint64_t softmax_text() { return kHbmBase + 0x00920000ULL; }
uint64_t merge_text() { return kHbmBase + 0x00930000ULL; }

dd::DirectDecodeKernelBank kernels_with_mme(bool keylist) {
    dd::DirectDecodeKernelBank kb = make_dummy_kernels();
    if (keylist) kb.dd_kv_keylist = kernel_at(keylist_text());
    kb.kv_gather_bf16         = kernel_at(gather_text());
    kb.mme_dsa_softmax_bf16   = kernel_at(softmax_text());
    kb.mme_prefill_flash_sink = kernel_at(merge_text());
    return kb;
}

// The 6 row matrix shape over the engine's own attention SRAM layout.
dd::DdMmeAttnShape plan_shape() {
    dd::DirectDecodeAttnSramLayout attn{};
    dd::DdMmeAttnShape             shape{};
    CHECK(dd::DirectDecodeAttnSramLayout::build(kSramBase, kSramBytes, kRows, make_ep4_dims(), attn));
    CHECK(dd::DdMmeAttnShape::plan(make_ep4_dims().mme_attn, kRows, kKeys, dd::DdMmeAttnSramLayout::free_after(attn),
                                   shape));
    return shape;
}

ge::MmeDescriptorTemplate sram_mme(const ge::MmeShapeKey& key) {
    ge::NativeMmeOptions o{};
    o.mem_a  = ge::MmeMemorySpace::SRAM;
    o.mem_b  = ge::MmeMemorySpace::SRAM;
    o.mem_c  = ge::MmeMemorySpace::SRAM;
    auto res = ge::compile_gaudi2_mme_descriptor(key, o);
    CHECK(res.ok);
    return std::move(res.tmpl);
}

dd::DirectDecodeMmeBank bank(bool with_mme_attn, const dd::DdMmeAttnShape& shape) {
    dd::DirectDecodeMmeBank mb = make_ep4_mme_bank(kRows);
    if (!with_mme_attn) return mb;
    mb.dd_mme_attn_keys = kKeys;
    mb.dd_mme_attn_qk   = sram_mme(shape.qk_key());
    mb.dd_mme_attn_pv   = sram_mme(shape.pv_key());
    return mb;
}

dd::DirectDecodeWorkspaceVas ws_with_lists() {
    dd::DirectDecodeWorkspaceVas ws = make_ws();
    ws.dd_mme_attn_pb_va    = kPbVa;
    ws.dd_mme_attn_sl_va    = kSlVa;
    ws.dd_mme_attn_mask_va  = kMaskVa;
    ws.dd_mme_attn_max_keys = kKeys;
    return ws;
}

// A sparse (mask mode 3) sink launch whose KV tensors sit at the layer's pool and ring, as the session binds them.
dd::DirectDecodePagedAttnLayer paged_layer(uint32_t li, const dd::DirectDecodeLayerWeights& lw) {
    dd::DirectDecodePagedAttnLayer pa{};
    pa.split_for_idx       = dd::DirectDecodeTopology::is_index_source(li);
    pa.attn_in_va          = kHbmBase + 0x06000000ULL + static_cast<uint64_t>(li) * 0x10000ULL;
    ge::TpcLaunchParams& m = pa.mla_attn;
    m.kernel_text_hbm_va   = kSinkText;
    m.code_hash            = 0x11223344ULL;
    m.small_vlm            = true;
    m.grid_size[0]         = 24u;
    m.box_size[0]          = 1u;
    const uint64_t t       = kHbmBase + 0x06600000ULL;
    m.tensors.resize(11u);
    m.tensors[0]  = dd::tpc_tensor_3d(t, ge::kTpcDtBf16, 512u, 16u, kRows);
    m.tensors[1]  = dd::tpc_tensor_4d(lw.comp_kv_base_va, ge::kTpcDtBf16, 512u, 128u, 1u, 64u);
    m.tensors[2]  = m.tensors[1];
    m.tensors[3]  = dd::tpc_tensor_2d(t + 0x10000ULL, ge::kTpcDtInt32, 64u, kRows);
    m.tensors[4]  = dd::tpc_tensor_2d(t + 0x20000ULL, ge::kTpcDtInt32, 4u, kRows);
    m.tensors[5]  = dd::tpc_tensor_2d(t + 0x30000ULL, ge::kTpcDtInt32, kKeys, kRows);
    m.tensors[6]  = dd::tpc_tensor_3d(t + 0x40000ULL, ge::kTpcDtBf16, 512u, 16u, kRows);
    m.tensors[7]  = dd::tpc_tensor_2d(t + 0x50000ULL, ge::kTpcDtFp32, 16u, kRows);
    m.tensors[8]  = dd::tpc_tensor_1d(t + 0x60000ULL, ge::kTpcDtFp32, 16u);
    m.tensors[9]  = dd::tpc_tensor_4d(lw.win_kv_base_va, ge::kTpcDtBf16, 512u, 128u, 1u, 3u);
    m.tensors[10] = dd::tpc_tensor_1d(t + 0x70000ULL, ge::kTpcDtInt32, kRows);
    m.srfs        = {dd::dd_f32_bits(make_ep4_dims().softmax_scale), 3u, 128u, 0u, 1u, 0u, 0u, 0u};
    return pa;
}

bool va_in(uint64_t va, uint64_t base, uint64_t bytes) noexcept {
    return va >= base && va < base + bytes;
}

bool in_band(uint64_t va, uint64_t base) noexcept {
    return va >= base && va < base + 64ULL * ::banz::core::chain::kSumChainSentinelStride;
}

bool pooled_slot(const ge::ChainOpSpec& op) noexcept {
    return op.signal_after && op.signal_sob_slot >= 10u && op.signal_sob_slot <= 12u;
}

void tally_tpc(const ge::ChainOpSpec& op, ChainFacts& f) {
    const uint64_t text = op.tpc.kernel_text_hbm_va;
    const auto     va   = [&op](size_t i) { return i < op.tpc.tensors.size() ? dd::tpc_tensor_va(op.tpc.tensors[i]) : 0ULL; };
    if (text == keylist_text()) {
        ++f.keylist;
        f.slots_clear = f.slots_clear && pooled_slot(op);
        f.lists_at_ws = f.lists_at_ws && va(4u) == kPbVa && va(5u) == kSlVa && va(6u) == kMaskVa;
    } else if (text == gather_text()) {
        ++f.gather;
        f.slots_clear = f.slots_clear && pooled_slot(op);
        f.lists_at_ws = f.lists_at_ws && va_in(va(2u), kPbVa, kListB) && va_in(va(3u), kSlVa, kListB);
        f.kv_patched  = f.kv_patched && in_band(va(0u), banz::core::chain::kSumChainLayerBSentinel) &&
                        in_band(va(1u), ::banz::core::chain::kSumChainLayerASentinel);
    } else if (text == softmax_text()) {
        ++f.softmax;
        f.slots_clear = f.slots_clear && pooled_slot(op);
        f.lists_at_ws = f.lists_at_ws && va_in(va(1u), kMaskVa, kListB / 32u);
    } else if (text == merge_text()) {
        ++f.merge;
        f.slots_clear = f.slots_clear && op.signal_after && op.signal_sob_slot == 3u;
    } else if (text == kSinkText) {
        ++f.sink;
    }
}

void tally_mme(const ge::ChainOpSpec& op, const dd::DdMmeAttnShape& shape, ChainFacts& f) {
    if (op.mme_tmpl == nullptr) return;
    const bool qk = op.mme_tmpl->key == shape.qk_key();
    const bool pv = op.mme_tmpl->key == shape.pv_key();
    if (!qk && !pv) return;
    ++(qk ? f.qk : f.pv);
    const uint8_t s = op.signal_sob_slot;
    f.slots_clear   = f.slots_clear && op.signal_after && (s == 3u || s == 4u || s == 7u);
}

ChainFacts facts_of(const std::vector<ge::ChainOpSpec>& ops, const dd::DdMmeAttnShape& shape) {
    ChainFacts f{};
    for (const ge::ChainOpSpec& op : ops) {
        if (op.kind != ge::ChainOpKind::kNormal) continue;
        if (op.engine_group == ge::kScalGroupTpc) tally_tpc(op, f);
        if (op.engine_group == ge::kScalGroupMme) tally_mme(op, shape, f);
    }
    return f;
}

// Everything one engine reads while it runs; every chain it compiles leaves its facts and its bytes here.
struct Rig {
    ge::ChainSyncConfig                       sync_cfg = make_sm1_sync_cfg();
    dd::DirectDecodeDims                      dims     = make_ep4_dims();
    dd::DdMmeAttnShape                        shape    = plan_shape();
    std::vector<dd::DirectDecodeLayerWeights> layers;
    uint32_t                                  launches = 0u, drains = 0u;
    std::vector<ChainFacts>                   facts;
    std::vector<std::string>                  images;
    size_t                                    single_chain_from = 0u;  // first compile of the single chain attach
    MockSmallRing128State                     ring;
    dd::DirectDecodeEngine                    eng;
    std::string                               err;
};

dd::DirectDecodeConfig rig_config(const Opts& o) {
    dd::DirectDecodeConfig cfg{};
    cfg.enabled = true, cfg.max_rows = kRows, cfg.ep4_pingpong = true;
    cfg.single_chain_ar = o.single_chain, cfg.single_chain_max_layers = 40u, cfg.batched_mme_attn = o.mme_flag;
    return cfg;
}

dd::DirectDecodeBackend rig_backend(Rig& rig) {
    dd::DirectDecodeBackend b = make_real_compile_backend(rig.sync_cfg, rig.launches, rig.drains);
    b.compile_fn = [&rig](const std::vector<ge::ChainOpSpec>& ops, const ge::ChainBuildOptions& opts,
                          ge::CompiledChainImages& out, std::string* err) {
        if (!ge::compile_chain_images(ops, rig.sync_cfg, opts, out, err)) return false;
        rig.facts.push_back(facts_of(ops, rig.shape));
        rig.images.push_back(compiled_text(opts, out));
        return true;
    };
    return b;
}

// Boots rank 0 at 6 rows: paged attention on all 40 layers (split on the index sources), EP4 Ping-Pong, then the
// single chain over the live hook profile, targeted at the 6 row bucket.
bool boot(Rig& rig, const Opts& o) {
    for (uint32_t li = 0u; li < rig.dims.num_layers; ++li) rig.layers.push_back(make_ep4_layer(li));
    const dd::DirectDecodeMmeBank mb = bank(o.mme_tmpl, rig.shape);
    std::unordered_map<uint32_t, dd::DirectDecodeMmeBank> banks;
    banks.emplace(kRows, mb);
    dd::DirectDecodeRoceArFn roce_fn = [](uint64_t, uint64_t, size_t, std::string*) { return true; };
    dd::DirectDecodeKernelBank kb = kernels_with_mme(o.keylist);
    if (o.lists != Opts::kScalar) (o.lists == Opts::kVector ? kb.dd_kv_keylist : kb.dd_kv_keylist_turn) = kernel_at(vector_list_text());
    if (!rig.eng.init_multi_bucket(rig_config(o), rig.dims, rig_backend(rig), kb, banks,
                                   rig.layers, ws_with_lists(), roce_fn, {kRows}, 0u, &rig.err)) {
        return false;
    }
    std::vector<dd::DirectDecodePagedAttnLayer> paged;
    for (uint32_t li = 0u; li < rig.dims.num_layers; ++li) paged.push_back(paged_layer(li, rig.layers[li]));
    if (!rig.eng.attach_paged_bucket(kRows, paged, &rig.err)) return false;
    const auto* bs = rig.eng.bucket_state(kRows);
    if (bs == nullptr || !rig.eng.attach_ep4_pingpong(make_ep4_binding(mb, bs->attn_sram), &rig.err)) return false;
    if (!o.single_chain) return true;
    rig.ring.init(0u);
    auto bind = rig.ring.make_binding(/*has_engram=*/true, /*has_kv_sources=*/true, /*has_target_taps=*/false, 40u,
                                      /*with_reduce_kern=*/true);
    bind.has_index_sources = true;
    rig.single_chain_from  = rig.facts.size();
    return rig.eng.attach_single_chain_ar(bind, &rig.err, kRows);
}

dd::DirectDecodeStepRequest step_request() {
    dd::DirectDecodeStepRequest req{};
    req.bucket_rows = kRows, req.active_rows = kRows, req.world_size = 4u, req.rank = 0u;
    req.require_full_step_hooks = true, req.has_engram = true, req.has_kv_sources = true;
    req.has_index_sources       = true;
    req.hooks.before_layers_fn   = [](std::string*) { return true; };
    req.hooks.engram_layer_fn    = [](uint32_t, std::string*) { return true; };
    req.hooks.kv_source_layer_fn = [](uint32_t, std::string*) { return true; };
    req.hooks.after_layers_fn    = [](std::string*) { return true; };
    return req;
}

ChainFacts single_chain_facts(const Rig& rig) {
    ChainFacts sum{};
    for (size_t i = rig.single_chain_from; i < rig.facts.size(); ++i) sum.add(rig.facts[i]);
    return sum;
}

uint64_t fnv64(const std::vector<std::string>& texts) {
    uint64_t h = 1469598103934665603ULL;
    for (const std::string& s : texts) {
        for (unsigned char c : s) h = (h ^ c) * 1099511628211ULL;
    }
    return h;
}

// The staged TPC image of every segment of the single chain after one step on side `side` of the turns.
std::vector<std::vector<uint8_t>> stepped_images(Opts::Lists lists, uint32_t side) {
    Opts o{};
    o.lists = lists;
    Rig rig;
    CHECK(boot(rig, o));
    banz::core::g_slot_list_turns.turn(side);
    dd::DirectDecodeStepStats stats{};
    CHECK(rig.eng.try_step(step_request(), &stats, &rig.err));
    std::vector<std::vector<uint8_t>> out;
    const auto*                       bs = rig.eng.bucket_state(kRows);
    if (bs == nullptr) return out;
    size_t sided = 0u;
    for (const auto& seg : bs->single_chain_plan.segments) {
        auto           chain = seg.chain;  // the view of the staged image is not const
        const uint8_t* p     = chain.tpc_mutable_ptr();
        out.emplace_back(p, p + seg.chain.prepared.tpc_image_bytes);
        sided += seg.slot_lists.empty() ? 0u : 1u;
    }
    CHECK((sided != 0u) == (lists == Opts::kTurns) && sided <= out.size());  // a segment without a key list has no sides
    return out;
}

// BANZ_KV_SLOT_LIST_VECTOR by turns inside one start: a step of side 0 leaves the bytes of a start with the switch off,
// a step of side 1 those of a start with it on.
void test_slot_list_turns() {
    std::printf("--- Key list kernels by turns in the single chain: each side's image is its own start's ---\n");
    const auto  off = stepped_images(Opts::kScalar, 0u), on = stepped_images(Opts::kVector, 0u);
    std::string why;
    CHECK(banz::core::g_slot_list_turns.open("0", "1", why));
    const auto a = stepped_images(Opts::kTurns, 0u), b = stepped_images(Opts::kTurns, 1u);
    banz::core::g_slot_list_turns.close();
    CHECK(!off.empty() && off != on);
    CHECK(a == off);
    CHECK(b == on);
}

void test_single_chain_takes_mme_attn() {
    std::printf("--- Single chain takes the matrix attention (6 rows, live hook profile) ---\n");
    Rig        rig;
    const bool booted = boot(rig, Opts{});
    if (!booted) std::fprintf(stderr, "boot: %s\n", rig.err.c_str());
    CHECK(booted);
    const auto* bs = rig.eng.bucket_state(kRows);
    CHECK(bs != nullptr && bs->mme_attn_active && bs->mme_attn_ondev_keylist);
    CHECK(bs != nullptr && bs->mme_attn_layer_mask == ((1ULL << 40u) - 1ULL));
    const uint32_t segs = rig.eng.single_chain_segment_count(kRows);
    CHECK(rig.eng.single_chain_ar_active(kRows) && segs >= 1u);
    const ChainFacts f = single_chain_facts(rig);
    CHECK(f.keylist == 40u && f.gather == 40u && f.softmax == 40u && f.merge == 40u);
    CHECK(f.qk == 40u && f.pv == 40u && f.sink == 0u);
    CHECK(f.slots_clear && f.lists_at_ws && f.kv_patched);
    dd::DirectDecodeStepStats stats{};
    rig.launches = 0u;
    CHECK(rig.eng.try_step(step_request(), &stats, &rig.err));
    digest_engine(rig.eng, __LINE__);
    if (!rig.err.empty()) std::fprintf(stderr, "step: %s\n", rig.err.c_str());
    CHECK(rig.launches == segs && stats.single_chain_segments_run == segs && stats.mme_attn_layers == 40u);
    std::printf("  key lists %u, gathers %u, QK %u, PV %u, sink launches %u; step: %u of %u segments, %u matrix layers\n",
                f.keylist, f.gather, f.qk, f.pv, f.sink, stats.single_chain_segments_run, segs,
                stats.mme_attn_layers);
}

void test_single_chain_mme_attn_fallbacks() {
    std::printf("--- Single chain matrix attention: moved lists and host-staged key lists ---\n");
    Rig rig;
    CHECK(boot(rig, Opts{}));
    dd::DirectDecodeStepRequest req = step_request();
    req.layer_dd_attn_pb_va.assign(40u, 0ULL);
    req.layer_dd_attn_pb_va[5] = kPbVa + 0x8000ULL;  // a list the baked mega-chain cannot read
    dd::DirectDecodeStepStats stats{};
    CHECK(rig.eng.try_step(req, &stats, &rig.err));
    digest_engine(rig.eng, __LINE__);
    if (!rig.err.empty()) std::fprintf(stderr, "moved-list step: %s\n", rig.err.c_str());
    CHECK(stats.single_chain_segments_run == 0u && stats.mme_attn_layers == 40u);
    Rig  host;
    Opts o{};
    o.keylist = false;  // no on-card key list: the host writes every layer's lists between layers
    CHECK(!boot(host, o));
    CHECK(host.err.find("key list") != std::string::npos);
    std::printf("  moved list: %u single chain launches, %u matrix layers; host lists: %s\n",
                stats.single_chain_segments_run, stats.mme_attn_layers, host.err.c_str());
}

void test_single_chain_mme_attn_off_bytes() {
    std::printf("--- Single chain matrix attention off: same bytes ---\n");
    Rig  off, idle, multi;
    Opts o_off{}, o_idle{}, o_multi{};
    o_off.mme_flag       = false;  // the flag off
    o_idle.mme_tmpl      = false;  // the flag on, no matrix plan: the bank lacks the QK and PV templates
    o_multi.single_chain = false;  // the matrix attention in per-layer chains, no single chain
    CHECK(boot(off, o_off) && boot(idle, o_idle) && boot(multi, o_multi));
    CHECK(!off.images.empty() && idle.images == off.images);
    CHECK(!multi.images.empty() && multi.images != off.images);
    std::printf("  OFF_BYTES single_chain=%016llx chains=%zu matrix_per_layer=%016llx chains=%zu\n",
                static_cast<unsigned long long>(fnv64(off.images)), off.images.size(),
                static_cast<unsigned long long>(fnv64(multi.images)), multi.images.size());
}

} // namespace sc_mme

// ============================================================================
// Optional steering in direct decode (BANZ_CORE_STEER). A steered step runs its own set of chains: the launch that
// opens a layer's attention and ends the layer before it is the steered stage kernel, every other op is the plain
// chain's. A step without a steered row runs the plain chains, whose bytes do not depend on steering being bound.
// ============================================================================
namespace sc_steer {

namespace st = banz::core::steer;

constexpr uint64_t kStageText  = kHbmBase + 0x00410000ULL;  // the plain stage kernel (BANZ_DSV41_FUSED_TPC_OPS)
constexpr uint64_t kSteerText  = kHbmBase + 0x00A00000ULL;
constexpr uint64_t kSteerTable = kHbmBase + 0x07000000ULL;

struct Opts {
    uint32_t rows         = 6u;
    bool     bind         = true;   // BANZ_CORE_STEER names a settings file
    bool     stage_kernel = true;   // the steered stage kernel is loaded
    bool     fused        = true;   // BANZ_DSV41_FUSED_TPC_OPS
    bool     single_chain = true;
    int      skip_layer   = -1;     // a layer without a rule
};

struct Rig {
    ge::ChainSyncConfig                       sync_cfg = make_sm1_sync_cfg();
    dd::DirectDecodeDims                      dims     = make_ep4_dims();
    std::vector<dd::DirectDecodeLayerWeights> layers;
    uint32_t                                  drains = 0u;
    std::vector<std::vector<ge::ChainOpSpec>> chains;    // every op list the engine compiled, in order
    std::vector<std::string>                  images;    // and its compiled bytes
    std::vector<const ge::PreparedChain*>     launched;  // since the last step began
    st::Card                                  card;
    MockSmallRing128State                     ring;
    dd::DirectDecodeEngine                    eng;
    std::string                               err;
};

std::shared_ptr<const st::Plan> steer_plan(const dd::DirectDecodeDims& d, int skip_layer) {
    std::string v = "[1", layers;
    for (uint32_t i = 1u; i < d.hidden_size; ++i) v += ",0";
    for (int l = 0; l < int(d.num_layers); ++l) {
        if (l != skip_layer) layers += (layers.empty() ? "" : ",") + std::to_string(l);
    }
    std::string err;
    std::shared_ptr<const st::Plan> p = st::Plan::from_text(
        R"({"format": "banz-patch-1", "vectors": {"d": {"values": )" + v + R"(], "normalize": true}}, "dynamic_rules": [{"id": "a", "layers": ")" +
            layers + R"(", "op": "add", "vector": "d", "strength": 0.5}]})",
        "test", {d.hidden_size, d.num_layers, d.hc_mult, 96u}, {}, &err);
    if (p == nullptr) std::fprintf(stderr, "steer plan: %s\n", err.c_str());
    CHECK(p != nullptr);
    return p;
}

void open_card(Rig& rig, const Opts& o) {
    st::CardPort port;
    port.alloc = [](uint64_t, uint64_t& va, std::string*) { return (va = kSteerTable, true); };
    port.put   = [](uint64_t, const void*, uint64_t, std::string*) { return true; };
    CHECK(rig.card.open(steer_plan(rig.dims, o.skip_layer), {st::kKernelName, kSteerText + 0x10000ULL, false, 1u}, 24u, port, &rig.err));
    if (o.stage_kernel) rig.card.set_stage_kernel({st::kStageKernelName, kSteerText, false, kSteerText});
    rig.eng.bind_steer(&rig.card);
}

dd::DirectDecodeBackend rig_backend(Rig& rig) {
    dd::DirectDecodeBackend b = dd::DirectDecodeBackend::make_cpu_mock(
        [&rig](const ge::PreparedChain& ch, std::string*) { return (rig.launched.push_back(&ch), true); },
        [&rig](double, std::string*) { return (++rig.drains, true); });
    b.sram_base = kSramBase, b.sram_bytes = kSramBytes, b.collective_orders_after_chains = true;
    b.read_route_meta_fn = [](const ::banz::core::chain::CountedRead& rq, ::banz::core::chain::LayerCounts& out, std::string*) {
        out = {};  // a pack kernel that knows the two tiers of 24 rows and more, and routed nothing
        out[0].tag = rq.two_tier ? dd::kDirectDecodeRouteAbiTwoTier : 0u;
        for (auto& set : out) set.tag = out[0].tag;
        return true;
    };
    b.compile_fn = [&rig](const std::vector<ge::ChainOpSpec>& ops, const ge::ChainBuildOptions& opts,
                          ge::CompiledChainImages& out, std::string* err) {
        if (!ge::compile_chain_images(ops, rig.sync_cfg, opts, out, err)) return false;
        rig.chains.push_back(ops);
        rig.images.push_back(compiled_text(opts, out));
        return true;
    };
    return b;
}

dd::DirectDecodeMmeBank rig_bank(uint32_t rows) {
    dd::DirectDecodeMmeBank mb = make_ep4_mme_bank(rows);
    mb.moe_w13_cap32 = compile_mme_or_die(32u, 5120u, 4608u, ge::MmeDType::FP8_143, ge::MmeDType::BF16);
    mb.moe_w2_cap32  = compile_mme_or_die(32u, 2304u, 5120u, ge::MmeDType::FP8_143, ge::MmeDType::BF16);
    return mb;
}

// The live form: paged attention split on the index sources, EP4 ping pong and the single chain up to 6 rows.
bool boot(Rig& rig, const Opts& o) {
    for (uint32_t li = 0u; li < rig.dims.num_layers; ++li) rig.layers.push_back(make_ep4_layer(li));
    const bool small = o.rows <= dd::whole_chain::max_rows(dd::DirectDecodeDims{});
    dd::DirectDecodeConfig cfg{};
    cfg.enabled = true, cfg.max_rows = o.rows, cfg.fused_tpc_ops = o.fused;
    cfg.ep4_pingpong = small, cfg.single_chain_ar = small && o.single_chain, cfg.single_chain_max_layers = 40u;
    dd::DirectDecodeKernelBank kb = make_dummy_kernels();
    kb.hc_stage_q32     = sc_mme::kernel_at(kStageText);
    kb.dq_sinkhorn_bf16 = sc_mme::kernel_at(kStageText + 0x10000ULL);
    const dd::DirectDecodeMmeBank mb = rig_bank(o.rows);
    std::unordered_map<uint32_t, dd::DirectDecodeMmeBank> banks;
    banks.emplace(o.rows, mb);
    dd::DirectDecodeRoceArFn roce_fn = [](uint64_t, uint64_t, size_t, std::string*) { return true; };
    dd::DirectDecodeWorkspaceVas ws = make_ws();
    ws.rmw_meta_cap32_va = kHbmBase + 0x07100000ULL, ws.rmw_w_cap32_va = kHbmBase + 0x07200000ULL;
    if (!rig.eng.init_multi_bucket(cfg, rig.dims, rig_backend(rig), kb, banks, rig.layers, ws,
                                   roce_fn, {o.rows}, 0u, &rig.err)) {
        return false;
    }
    if (o.bind) open_card(rig, o);
    if (!rig.eng.attach_paged_bucket(o.rows, make_live_paged_layers(rig.dims.num_layers, o.rows), &rig.err)) return false;
    if (!small) return true;
    const auto* bs = rig.eng.bucket_state(o.rows);
    if (!rig.eng.attach_ep4_pingpong(make_ep4_binding(mb, bs->attn_sram), &rig.err)) return false;
    if (!cfg.single_chain_ar) return true;
    rig.ring.init(0u);
    auto bind = rig.ring.make_binding(true, true, false, 40u, /*with_reduce_kern=*/true);
    bind.has_index_sources = true;
    return rig.eng.attach_single_chain_ar(bind, &rig.err, o.rows);
}

bool booted(Rig& rig, const Opts& o) {
    const bool ok = boot(rig, o);
    if (!ok) std::fprintf(stderr, "steer boot rows=%u: %s\n", o.rows, rig.err.c_str());
    CHECK(ok);
    return ok;
}

// The chains of `on` that hold a steered launch, each held against the chain of the plain boot it stands for.
struct Compared {
    size_t                plain = 0u;  // chains of the plain boot found byte for byte, in its order
    std::vector<uint32_t> layers;      // the layers whose output a steered launch ends
    uint32_t              other = 0u;  // chains that are neither: a steered one off its plain chain, or a new one
};

bool same_op(const ge::ChainOpSpec& a, const ge::ChainOpSpec& b) {
    bool ok = a.kind == b.kind && a.engine_group == b.engine_group && a.wait_before == b.wait_before &&
              a.signal_after == b.signal_after && a.signal_sob_slot == b.signal_sob_slot && (a.mme_tmpl == nullptr) == (b.mme_tmpl == nullptr) &&
              (a.mme_tmpl == nullptr || a.mme_tmpl->key == b.mme_tmpl->key) &&
              a.mme_addr_a == b.mme_addr_a && a.mme_addr_b == b.mme_addr_b && a.mme_addr_c == b.mme_addr_c &&
              a.tpc.kernel_text_hbm_va == b.tpc.kernel_text_hbm_va && a.tpc.srfs == b.tpc.srfs &&
              std::equal(std::begin(a.tpc.grid_size), std::end(a.tpc.grid_size), std::begin(b.tpc.grid_size)) &&
              std::equal(std::begin(a.tpc.box_size), std::end(a.tpc.box_size), std::begin(b.tpc.box_size)) &&
              a.tpc.tensors.size() == b.tpc.tensors.size();
    for (size_t i = 0; ok && i < a.tpc.tensors.size(); ++i)
        ok = std::memcmp(&a.tpc.tensors[i], &b.tpc.tensors[i], sizeof(a.tpc.tensors[i])) == 0;
    return ok;
}

// The plain launch a steered one was made from.
ge::ChainOpSpec unsteered(ge::ChainOpSpec op) {
    op.tpc.kernel_text_hbm_va = kStageText;
    op.tpc.code_hash          = kStageText;
    op.tpc.small_vlm          = true;
    op.tpc.tensors.resize(10u);
    op.tpc.srfs.resize(3u);
    return op;
}

Compared compare(const Rig& on, const Rig& off, const Opts& o) {
    Compared out;
    const std::shared_ptr<const st::Plan> plan = steer_plan(on.dims, o.skip_layer);
    for (size_t c = 0u; c < on.chains.size(); ++c) {
        std::vector<ge::ChainOpSpec> ops = on.chains[c];
        uint32_t steered = 0u;
        for (ge::ChainOpSpec& op : ops) {
            if (op.tpc.kernel_text_hbm_va != kSteerText) continue;
            const uint64_t gate = dd::tpc_tensor_va(op.tpc.tensors.at(12u));
            for (const uint32_t l : plan->layers()) {
                ::ge::TpcLaunchParams probe = unsteered(op).tpc;
                std::string why;
                CHECK(on.card.steer_stage(l, o.rows, probe, &why));
                if (dd::tpc_tensor_va(probe.tensors.at(12u)) == gate) out.layers.push_back(l);
            }
            op = unsteered(op);
            ++steered;
        }
        if (steered == 0u && out.plain < off.images.size() && on.images[c] == off.images[out.plain]) {
            ++out.plain;
            continue;
        }
        bool found = false;
        for (const auto& p : off.chains) {
            found = found || (p.size() == ops.size() && std::equal(p.begin(), p.end(), ops.begin(), same_op));
        }
        out.other += found ? 0u : 1u;
    }
    return out;
}

// The layers whose output ends in the attention launch of the layer behind (0, 13 and the last end in a hook's chain).
std::vector<uint32_t> fused_layers(int skip_layer) {
    std::vector<uint32_t> out;
    for (uint32_t l = 1u; l < 39u; ++l) {
        if (l != 13u && int(l) != skip_layer) out.push_back(l);
    }
    return out;
}

dd::DirectDecodeStepRequest request(uint32_t rows, bool steered) {
    dd::DirectDecodeStepRequest req = sc_mme::step_request();
    req.bucket_rows = req.active_rows = rows;
    req.steered = steered;
    return req;
}

// How many of the chains one step launches are the bucket's steered ones.
int steered_launches(Rig& rig, uint32_t rows, bool steered, dd::DirectDecodeStepStats& stats) {
    rig.launched.clear();
    const bool ok = rig.eng.try_step(request(rows, steered), &stats, &rig.err);
    if (!ok) std::fprintf(stderr, "steer step rows=%u: %s\n", rows, rig.err.c_str());
    CHECK(ok && stats.layers_executed == 40u);
    const dd::DirectDecodeSteeredSet& s = rig.eng.bucket_state(rows)->steered;
    int n = 0;
    for (const ge::PreparedChain* ch : rig.launched) {
        for (const auto& a : s.attn_chains) n += ch == &a.prepared ? 1 : 0;
        for (const auto& g : s.single_chain_plan.segments) n += ch == &g.chain.prepared ? 1 : 0;
    }
    return n;
}

void test_steered_chains(const Opts& o) {
    Opts plain = o;
    plain.bind = false;
    Rig on, off;
    if (!booted(on, o) || !booted(off, plain)) return;
    const Compared c = compare(on, off, o);
    CHECK(c.plain == off.images.size() && c.plain > 0u);  // the plain chains, byte for byte, in the same order
    CHECK(c.other == 0u);  // a steered chain is its plain chain but for the steered launch
    std::vector<uint32_t> want = fused_layers(o.skip_layer), got = c.layers;
    const uint32_t sets = on.eng.single_chain_ar_active(o.rows) ? 2u : 1u;
    std::sort(got.begin(), got.end());
    std::vector<uint32_t> all;
    for (const uint32_t l : want) all.insert(all.end(), sets, l);
    CHECK(got == all);
    CHECK(on.eng.steers_bucket(o.rows) && !off.eng.steers_bucket(o.rows));
    dd::DirectDecodeStepStats plain_step{}, steered_step{};
    CHECK(steered_launches(on, o.rows, false, plain_step) == 0);
    const size_t n_plain = on.launched.size();
    const int    n       = steered_launches(on, o.rows, true, steered_step);
    CHECK(n == int(sets == 2u ? on.launched.size() : want.size()));
    CHECK(on.launched.size() == n_plain);  // no chain and no launch more than the plain step
    std::string err;
    CHECK(!off.eng.try_step(request(o.rows, true), nullptr, &err) && err.empty());  // not bound: the planned step's
    std::printf("  rows=%u single_chain=%d: %zu plain chains equal, %zu steered launches, %d of %zu chains steered\n",
                o.rows, sets == 2u ? 1 : 0, c.plain, c.layers.size(), n, on.launched.size());
}

// Without the kernel, or with attention that does not open with the stage launch, a steered step goes to the planned
// step and a plain step stays here.
void test_steer_declines() {
    for (const bool kernel : {false, true}) {
        Opts o;
        o.stage_kernel = kernel;
        o.fused        = !kernel;
        Rig rig;
        if (!booted(rig, o)) continue;
        std::string err;
        CHECK(!rig.eng.steers_bucket(o.rows) && !rig.eng.try_step(request(o.rows, true), nullptr, &err) && err.empty());
        dd::DirectDecodeStepStats stats{};
        CHECK(steered_launches(rig, o.rows, false, stats) == 0);
    }
}

// A kernel reload stamps the steered chains as well, and leaving the single chain leaves its steered form.
void test_steer_epoch_and_detach() {
    Rig rig;
    if (!booted(rig, Opts{})) return;
    rig.eng.sync_kernel_epoch(77ULL);
    const auto* bs = rig.eng.bucket_state(6u);
    bool all = true;
    for (const auto& ch : bs->steered.attn_chains) all = all && (!ch.valid || ch.prepared.kernel_epoch == 77ULL);
    for (const auto& s : bs->steered.single_chain_plan.segments) all = all && s.chain.prepared.kernel_epoch == 77ULL;
    CHECK(all && !bs->steered.single_chain_plan.segments.empty());
    rig.eng.detach_single_chain_ar();
    CHECK(bs->steered.single_chain_plan.segments.empty() && bs->steered.ready);
    dd::DirectDecodeStepStats stats{};
    CHECK(steered_launches(rig, 6u, true, stats) == int(fused_layers(-1).size()) && stats.single_chain_segments_run == 0u);
}

void test_direct_steer() {
    std::printf("--- Optional steering in direct decode: 6 to 96 rows ---\n");
    test_steered_chains(Opts{});
    Opts o;
    o.single_chain = false;
    o.skip_layer   = 7;
    test_steered_chains(o);
    for (const uint32_t rows : {8u, 12u, 16u, 24u, 48u, 64u, 72u, 96u}) {
        o      = Opts{};
        o.rows = rows;
        test_steered_chains(o);
    }
    test_steer_declines();
    test_steer_epoch_and_detach();
}

}  // namespace sc_steer

int main() {
    sc_steer::test_direct_steer();
    test_step_route_byte_equal();
    sc_mme::test_single_chain_takes_mme_attn();
    sc_mme::test_slot_list_turns();
    sc_mme::test_single_chain_mme_attn_fallbacks();
    sc_mme::test_single_chain_mme_attn_off_bytes();
    test_single_chain_40layer_real_compile_and_128bank_cycling();
    test_inchain_reduce();
    test_live_hooks_paged_split_profile();
    test_rank0_dspark_taps_keep_single_chain();
    test_fail_closed_guards();
    test_db_fifo_credit_polling_after_80_small_calls();
    test_kernel_epoch_bump_sync_and_peer_abort();
    test_champion_stack_composition();
    std::printf("\n=== test_dsv41_single_chain_ar SUMMARY: pass=%d fail=%d ===\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
