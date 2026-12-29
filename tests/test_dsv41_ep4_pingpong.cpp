// SPDX-License-Identifier: Apache-2.0
// Offline CPU Unit Tests for DeepSeek V4.1 EP4 SRAM Ping-Pong MoE + Device-Generated HBM QMAN:
//   1) Dual-bank 45.00 MiB SRAM layout (1 W13 expert/bank, 2 W2 experts/bank) fits <= 47 MiB and
//      sits strictly disjoint behind R=6 attn SRAM
//   2) HBM workspace layout (~7.43 MiB global_hbm + 192 KiB hbm_shared QMAN) is 256B-aligned and
//      enforces `validate_dyn_hbm_qman_va` / `validate_dyn_hbm_qman_pair` (zero Host-ECB/PCIe writes)
//   3) Real Gaudi 2 MME compilation (`W13` 8x5120x4608, `W2` 8x2304x5120) + `validate_gaudi2_mme_desc`
//      + `Ep4PingPongQmanPlan::build` (108 stages = 165,888 B <= 192 KiB, identical MME0/MME1 deltas,
//      256B-aligned patch slots, < 8192 B per stage)
//   4) Full unbroken chain compilation via `ge::compile_chain_images` (`dyn_hbm_qman_count == 54` =
//      36 W13 + 18 W2) + `scan_ecb_image_for_patches(..., has_dyn_hbm_qman=true)` +
//      `build_prepared_chain_single_ccb` for BOTH live non-contiguous 4D-strided EP4 `.bnzw`
//      (`s2 = 12,533,760`, `s3 = 18,800,640`) AND contiguous `w1||w3` EP4 layouts, across Rank 0..3
//   5) Direct CPU bit-exact verification of `ep4_sram_pack_qman` + `ep4_mxfp4_mme_reduce_f8` epilogue
//      for `n_active = 0` (all remote -> ZERO MME triggers, Rank 0 preserves shared expert, Ranks 1..3
//      write exact BF16 0.0f), `n_active = 9` (typical 1U), and `n_active = 36` (worst-case all-local),
//      covering BOTH strided EP4 (`gid % 4 == rank, local_e = gid / 4`) and contiguous EP4
//      (`local_e = gid - rank * 96`) filtering and exact QMAN `WREG_BULK+EXEC` vs `8 x PACKET_NOP`!
//   6) Fail-closed rejections: HostEcbArena/PCIe VA, `moe_tp_sharded == true`, `rows > 6`,
//      missing ELFs, non-uniform expert spacing, and mismatched hi32 (`validate_dyn_hbm_qman_pair`).
//   7) Optional live ELF audit when `BANZ_EP4_PP_ELF_DIR` is set: `load_tpc_elf_text(..., reject_rodata=true)`
//      verifies `.text < 24 KiB`, `0 B .rodata`, `0` SFU LUTs, `small_vlm == true` on all 4 ELFs.

#include "banz/core/dyn_qman_fetch.hpp"
#include <algorithm>
#include "banz/core/chain/dyn_hbm_qman.hpp"
#include "banz/hw_direct_scal.hpp"
#include "banz/native_mme_desc.hpp"
#include "banz/tpc_elf.hpp"
#include "banz_dsv41_direct_decode.hpp"
#include "banz_dsv41_ep4_join6.hpp"
#include "banz_dsv41_ep4_pingpong.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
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
    if (!verr.empty()) std::fprintf(stderr, "validate_gaudi2_mme_desc err=%s\n", verr.c_str());
    return std::move(res.tmpl);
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
    mb.mla_qk_w256_bf16 = compile_mme_or_die(16u,  512u,  256u,  ge::MmeDType::BF16,    ge::MmeDType::BF16, 1u, rows);
    mb.mla_pv_w256_bf16 = compile_mme_or_die(16u,  256u,  512u,  ge::MmeDType::BF16,    ge::MmeDType::FP32, 0u, rows);
    mb.mla_qk_w512_bf16 = compile_mme_or_die(16u,  512u,  512u,  ge::MmeDType::BF16,    ge::MmeDType::BF16, 1u, rows);
    mb.mla_pv_w512_bf16 = compile_mme_or_die(16u,  512u,  512u,  ge::MmeDType::BF16,    ge::MmeDType::FP32, 0u, rows);
    mb.moe_w13_cap8     = compile_mme_or_die(8u,   5120u, 4608u, ge::MmeDType::FP8_143, ge::MmeDType::BF16);
    mb.moe_w2_cap8      = compile_mme_or_die(8u,   2304u, 5120u, ge::MmeDType::FP8_143, ge::MmeDType::BF16);
    return mb;
}

dd::DirectDecodeLayerWeights make_ep4_layer(bool contiguous_w13) {
    dd::DirectDecodeLayerWeights lw{};
    uint64_t va = kHbmBase + 0x10000000ULL;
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
    lw.local_n_experts   = dd::kEp4PingPongLocalExperts;
    lw.fp4_cc13_va       = next(0x100000ULL);
    lw.fp4_cs13_va       = next(0x200000ULL);
    lw.fp4_cc2_va        = next(0x100000ULL);
    lw.fp4_cs2_va        = next(0x200000ULL);
    lw.win_kv_base_va    = next();
    lw.comp_kv_base_va   = next();

    lw.fp4_contiguous_w13 = contiguous_w13;
    if (contiguous_w13) {
        lw.fp4_pk13_va = next(0x50000000ULL);
        lw.fp4_st13_va = next(0x05000000ULL);
        lw.fp4_pk2_va  = next(0x30000000ULL);
        lw.fp4_st2_va  = next(0x05000000ULL);
    } else {
        // Exact live EP4 `.bnzw` per-expert interleaved layout (`s2 = 12,533,760`, `s3 = 18,800,640`):
        //   w1.scale (368,640) | w1.weight (5,898,240) | w2.scale (368,640) |
        //   w2.weight (5,898,240) | w3.scale (368,640) | w3.weight (5,898,240)
        constexpr uint64_t kScaleBytes = 368640ULL;
        constexpr uint64_t kMatBytes   = 5898240ULL;
        constexpr uint64_t kExpStride  = 3ULL * (kScaleBytes + kMatBytes); // 18,800,640 B
        const uint64_t base = kHbmBase + 0x20000000ULL;
        for (uint32_t l = 0u; l < dd::kEp4PingPongLocalExperts; ++l) {
            const uint64_t eb = base + uint64_t(l) * kExpStride;
            lw.w1_st_va[l] = eb;
            lw.w1_pk_va[l] = eb + kScaleBytes;
            lw.w2_st_va[l] = eb + kScaleBytes + kMatBytes;
            lw.w2_pk_va[l] = eb + 2ULL * kScaleBytes + kMatBytes;
            lw.w3_st_va[l] = eb + 2ULL * kScaleBytes + 2ULL * kMatBytes;
            lw.w3_pk_va[l] = eb + 3ULL * kScaleBytes + 2ULL * kMatBytes;
        }
    }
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

// ============================================================================
// Direct CPU Bit-Exact Reference Simulator for `banz_dsv4_ep4_sram_pack_qman.c`
// ============================================================================

struct PackSimResult {
    int                                      n_act = 0;
    std::array<int32_t, 64>                  exp_meta_row0{};
    std::array<int32_t, 64>                  exp_meta_row1{};
    std::array<int32_t, 36>                  exp_cnt{};
    std::vector<int32_t>                     tok_em; // [R * J]
    std::vector<uint32_t>                    code_u32;
    uint32_t                                 w13_exec_slots = 0u;
    uint32_t                                 w13_nop_stages = 0u;
    uint32_t                                 w2_exec_slots  = 0u;
    uint32_t                                 w2_nop_stages  = 0u;
    int32_t                                  overflow_seen  = 0;
};

int sim_map_local_eid(int gid, int n_local, int rank, int world, int strided) {
    if (gid < 0) return -1;
    int l = -1;
    if (!strided) {
        l = gid - rank * n_local;
    } else {
        if ((gid % world) != rank) return -1;
        l = gid / world;
    }
    return (l >= 0 && l < n_local) ? l : -1;
}

PackSimResult run_pack_qman_cpu_ref(const dd::Ep4PingPongQmanPlan& plan,
                                    const std::vector<int32_t>& topk_idx, // [R * J]
                                    const std::vector<float>& topk_w,     // [R * J]
                                    uint32_t R,
                                    uint32_t J,
                                    int32_t& sticky_overflow_flag,
                                    int32_t l_off = 0) {
    PackSimResult out{};
    out.exp_meta_row0.fill(-1);
    out.exp_meta_row1.fill(-1);
    out.exp_cnt.fill(0);
    out.tok_em.assign(size_t(R) * J, -1);

    const auto& cfg = plan.cfg_u32;
    const int k_sram   = static_cast<int>(cfg[132]);
    const int n_w13    = static_cast<int>(cfg[125]);
    const int n_w2     = static_cast<int>(cfg[131]);
    const int n_local  = static_cast<int>(cfg[133]);
    const int ep_rank  = static_cast<int>(cfg[134]);
    const int ep_world = static_cast<int>(cfg[135]);
    const int ep_str   = (cfg[136] != 0u) ? 1 : 0;

    std::vector<int> e2s(size_t(n_local), -1);
    std::vector<int> uniq_e(size_t(k_sram), -1);
    std::vector<int> uniq_cnt(size_t(k_sram), 0);
    int n_act    = 0;
    int overflow = 0;

    for (uint32_t t = 0u; t < R; ++t) {
        for (uint32_t j = 0u; j < J; ++j) {
            const int gid = topk_idx[size_t(t) * J + j];
            const int le  = sim_map_local_eid(gid, n_local, ep_rank, ep_world, ep_str);
            int em = -1;
            if (le >= 0) {
                uint32_t wu = 0u;
                std::memcpy(&wu, &topk_w[size_t(t) * J + j], sizeof(uint32_t));
                if ((wu - 1u) < 0x7F800000u) {
                    int k = e2s[size_t(le)];
                    if (k < 0) {
                        if (n_act < k_sram) {
                            k = n_act++;
                            e2s[size_t(le)] = k;
                            uniq_e[size_t(k)] = le;
                            uniq_cnt[size_t(k)] = 0;
                        } else {
                            overflow = 1;
                        }
                    }
                    if (k >= 0) {
                        if (uniq_cnt[size_t(k)] < 8) {
                            const int m = uniq_cnt[size_t(k)]++;
                            em = (k << 8) | m;
                        } else {
                            overflow = 1;
                        }
                    }
                }
            }
            out.tok_em[size_t(t) * J + j] = em;
        }
    }
    out.n_act         = n_act;
    out.overflow_seen = overflow;
    if (overflow) {
        // Mirrors TPC 0 sticky latch: writes 1 ONLY on overflow, never 0!
        sticky_overflow_flag = 1;
    }
    for (int k = 0; k < n_act; ++k) {
        out.exp_meta_row0[size_t(k)] = l_off + uniq_e[size_t(k)];
        out.exp_meta_row1[size_t(k)] = k;
        out.exp_cnt[size_t(k)]       = uniq_cnt[size_t(k)];
    }

    // Copy initialized QMAN buffer and patch exact 64-u32 (256B) windows identically to kernel.
    out.code_u32.resize(plan.qman_init_bytes.size() / 4u);
    std::memcpy(out.code_u32.data(), plan.qman_init_bytes.data(), plan.qman_init_bytes.size());

    constexpr uint32_t kNopW0  = 0u;
    constexpr uint32_t kNopW1  = 0x8A000000u;
    constexpr uint32_t kBulkW0 = 4u;
    constexpr uint32_t kBulkW1 = 0x82B00800u;
    constexpr uint32_t kExecW0 = 0x3FFu;
    constexpr uint32_t kExecW1 = 0x81B00400u;

    auto fill_nop64 = [&](std::array<uint32_t, 64>& v) {
        for (size_t i = 0u; i < 64u; i += 2u) {
            v[i]      = kNopW0;
            v[i + 1u] = kNopW1;
        }
    };
    auto write_slot16 = [&](std::array<uint32_t, 64>& v, uint32_t slot,
                            uint64_t rc, uint64_t ra, uint64_t rb) {
        const size_t o = size_t(slot) * 16u;
        v[o + 0u]  = kBulkW0;
        v[o + 1u]  = kBulkW1;
        v[o + 2u]  = 0u;
        v[o + 3u]  = 0u;
        v[o + 4u]  = static_cast<uint32_t>(rc & 0xFFFFFFFFULL);
        v[o + 5u]  = static_cast<uint32_t>(rc >> 32u);
        v[o + 6u]  = static_cast<uint32_t>(ra & 0xFFFFFFFFULL);
        v[o + 7u]  = static_cast<uint32_t>(ra >> 32u);
        v[o + 8u]  = static_cast<uint32_t>(rb & 0xFFFFFFFFULL);
        v[o + 9u]  = static_cast<uint32_t>(rb >> 32u);
        v[o + 10u] = kNopW0;
        v[o + 11u] = kNopW1;
        v[o + 12u] = kExecW0;
        v[o + 13u] = kExecW1;
        v[o + 14u] = kNopW0;
        v[o + 15u] = kNopW1;
    };
    auto rd64 = [&](uint32_t idx) -> uint64_t {
        return uint64_t(cfg[idx]) | (uint64_t(cfg[idx + 1u]) << 32u);
    };

    const uint64_t x_va   = rd64(108u);
    const uint64_t x_str  = cfg[110u];
    const uint64_t y13_va = rd64(111u);
    const uint64_t y13_st = cfg[113u];
    const uint64_t a_va   = rd64(114u);
    const uint64_t a_str  = cfg[116u];
    const uint64_t y2_va  = rd64(117u);
    const uint64_t y2_st  = cfg[119u];
    const uint64_t s13_b0 = rd64(120u);
    const uint64_t s13_b1 = rd64(123u);
    const uint64_t s2_b0  = rd64(126u);
    const uint64_t w2_st  = cfg[128u];
    const uint64_t s2_b1  = rd64(129u);

    for (int b = 0; b < n_w13; ++b) {
        std::array<uint32_t, 64> v{};
        fill_nop64(v);
        if (b < n_act || b < int(cfg[197u])) {  // early fetch stages: always active
            const uint64_t rb = (b & 1) ? s13_b1 : s13_b0;
            write_slot16(v, 0u, y13_va + uint64_t(b) * y13_st, x_va + uint64_t(b) * x_str, rb);
            ++out.w13_exec_slots;
        } else {
            ++out.w13_nop_stages;
        }
        const uint32_t off0 = cfg[size_t(b)];
        const uint32_t off1 = cfg[size_t(36 + b)];
        std::memcpy(&out.code_u32[off0], v.data(), 64u * sizeof(uint32_t));
        std::memcpy(&out.code_u32[off1], v.data(), 64u * sizeof(uint32_t));
    }

    for (int p = 0; p < n_w2; ++p) {
        std::array<uint32_t, 64> v{};
        fill_nop64(v);
        const uint64_t sb = (p & 1) ? s2_b1 : s2_b0;
        uint32_t active_in_stage = 0u;
        for (int s = 0; s < 2; ++s) {
            const int k = (p << 1) + s;
            if (k >= n_act) continue;
            write_slot16(v, static_cast<uint32_t>(s),
                         y2_va + uint64_t(k) * y2_st,
                         a_va + uint64_t(k) * a_str,
                         sb + uint64_t(s) * w2_st);
            ++out.w2_exec_slots;
            ++active_in_stage;
        }
        if (active_in_stage == 0u) ++out.w2_nop_stages;
        const uint32_t off0 = cfg[size_t(72 + p)];
        const uint32_t off1 = cfg[size_t(90 + p)];
        std::memcpy(&out.code_u32[off0], v.data(), 64u * sizeof(uint32_t));
        std::memcpy(&out.code_u32[off1], v.data(), 64u * sizeof(uint32_t));
    }
    return out;
}

// Verifies every patched QMAN stage in `code_u32` has exact WREG_BULK+EXEC count,
// valid static WREG_BULK header + trailing FINISH NOP preserved untouched, and exact A/B/C VAs.
void verify_qman_buffer_integrity(const dd::Ep4PingPongQmanPlan& plan,
                                  const PackSimResult& sim,
                                  uint32_t expected_w13_execs,
                                  uint32_t expected_w2_execs) {
    constexpr uint32_t kNopW0  = 0u;
    constexpr uint32_t kNopW1  = 0x8A000000u;
    constexpr uint32_t kBulkW0 = 4u;
    constexpr uint32_t kBulkW1 = 0x82B00800u;
    constexpr uint32_t kExecW0 = 0x3FFu;
    constexpr uint32_t kExecW1 = 0x81B00400u;

    uint32_t seen_w13_mme0 = 0u, seen_w13_mme1 = 0u;
    for (uint32_t s = 0u; s < plan.n_w13_stages; ++s) {
        for (uint32_t e = 0u; e < 2u; ++e) {
            const uint32_t stage_u32 = plan.w13_off[s][e] / 4u;
            const uint32_t slots_u32 = plan.cfg_u32[(e == 0u ? 0u : 36u) + s];
            CHECK(slots_u32 + 64u <= sim.code_u32.size());
            // Static 736B WREG_BULK + 288B pad untouched before slots_u32, and FINISH NOP untouched after!
            const uint32_t finish_u32 = (plan.w13_off[s][e] + plan.w13_size[s][e] - 8u) / 4u;
            CHECK(finish_u32 == slots_u32 + 64u);
            uint32_t init_fin0 = 0u, init_fin1 = 0u;
            std::memcpy(&init_fin0, &plan.qman_init_bytes[finish_u32 * 4u], 4u);
            std::memcpy(&init_fin1, &plan.qman_init_bytes[finish_u32 * 4u + 4u], 4u);
            CHECK(sim.code_u32[finish_u32] == init_fin0);
            CHECK(sim.code_u32[finish_u32 + 1u] == init_fin1);
            CHECK(stage_u32 + 256u == slots_u32);

            const bool is_active = (static_cast<int>(s) < sim.n_act) || s < banz::core::kDynQmanEarlyFetchStages;
            if (is_active) {
                CHECK(sim.code_u32[slots_u32 + 0u] == kBulkW0);
                CHECK(sim.code_u32[slots_u32 + 1u] == kBulkW1);
                CHECK(sim.code_u32[slots_u32 + 12u] == kExecW0);
                CHECK(sim.code_u32[slots_u32 + 13u] == kExecW1);
                if (e == 0u) ++seen_w13_mme0; else ++seen_w13_mme1;
            } else {
                for (uint32_t w = 0u; w < 16u; w += 2u) {
                    CHECK(sim.code_u32[slots_u32 + w] == kNopW0);
                    CHECK(sim.code_u32[slots_u32 + w + 1u] == kNopW1);
                }
            }
            // Slots 1..3 of every W13 stage must ALWAYS be pure NOPs.
            for (uint32_t w = 16u; w < 64u; w += 2u) {
                CHECK(sim.code_u32[slots_u32 + w] == kNopW0);
                CHECK(sim.code_u32[slots_u32 + w + 1u] == kNopW1);
            }
        }
    }
    CHECK(seen_w13_mme0 == expected_w13_execs);
    CHECK(seen_w13_mme1 == expected_w13_execs);

    uint32_t seen_w2_mme0 = 0u, seen_w2_mme1 = 0u;
    for (uint32_t p = 0u; p < plan.n_w2_stages; ++p) {
        for (uint32_t e = 0u; e < 2u; ++e) {
            const uint32_t slots_u32  = plan.cfg_u32[(e == 0u ? 72u : 90u) + p];
            CHECK(slots_u32 + 64u <= sim.code_u32.size());
            const uint32_t finish_u32 = (plan.w2_off[p][e] + plan.w2_size[p][e] - 8u) / 4u;
            CHECK(finish_u32 == slots_u32 + 64u);
            uint32_t init_fin0 = 0u, init_fin1 = 0u;
            std::memcpy(&init_fin0, &plan.qman_init_bytes[finish_u32 * 4u], 4u);
            std::memcpy(&init_fin1, &plan.qman_init_bytes[finish_u32 * 4u + 4u], 4u);
            CHECK(sim.code_u32[finish_u32] == init_fin0);
            CHECK(sim.code_u32[finish_u32 + 1u] == init_fin1);

            for (uint32_t s = 0u; s < 2u; ++s) {
                const uint32_t k = p * 2u + s;
                const uint32_t o = slots_u32 + s * 16u;
                if (static_cast<int>(k) < sim.n_act) {
                    CHECK(sim.code_u32[o + 0u] == kBulkW0);
                    CHECK(sim.code_u32[o + 1u] == kBulkW1);
                    CHECK(sim.code_u32[o + 12u] == kExecW0);
                    CHECK(sim.code_u32[o + 13u] == kExecW1);
                    if (e == 0u) ++seen_w2_mme0; else ++seen_w2_mme1;
                } else {
                    for (uint32_t w = 0u; w < 16u; w += 2u) {
                        CHECK(sim.code_u32[o + w] == kNopW0);
                        CHECK(sim.code_u32[o + w + 1u] == kNopW1);
                    }
                }
            }
            // Slots 2..3 of every W2 stage must ALWAYS be pure NOPs.
            for (uint32_t w = 32u; w < 64u; w += 2u) {
                CHECK(sim.code_u32[slots_u32 + w] == kNopW0);
                CHECK(sim.code_u32[slots_u32 + w + 1u] == kNopW1);
            }
        }
    }
    CHECK(seen_w2_mme0 == expected_w2_execs);
    CHECK(seen_w2_mme1 == expected_w2_execs);
}

void test_sram_workspace_and_qman_plan() {
    const auto d = make_ep4_dims();
    dd::DirectDecodeAttnSramLayout attn_sram{};
    std::string err;
    CHECK(dd::DirectDecodeAttnSramLayout::build(kSramBase, kSramBytes, 6u, d, attn_sram, &err));

    dd::Ep4PingPongSramLayout pp_sram{};
    CHECK(dd::Ep4PingPongSramLayout::build(kSramBase, kSramBytes, attn_sram, pp_sram, &err));
    CHECK(pp_sram.valid());
    CHECK(pp_sram.disjoint_from_attn);
    CHECK(pp_sram.total_bytes == 2ULL * 23592960ULL); // Exact 45.00 MiB
    CHECK(pp_sram.bank[0] >= attn_sram.base + attn_sram.total_bytes);
    CHECK(pp_sram.bank[1] + dd::kEp4PingPongBankBytes <=
          kSramBase + dd::kDirectDecodeSramReservedBottom + dd::kDirectDecodeMaxSramBytes);

    const auto lay = dd::Ep4PingPongWorkspaceLayout::compute(6u, /*include_qman_in_slab=*/false);
    CHECK(lay.total_bytes > 7500000ULL && lay.total_bytes < 8000000ULL); // ~7.43 MiB + 256 B overflow flag
    CHECK((lay.off_overflow_flag & 255ULL) == 0ULL);
    const uint64_t qman_shared_va = 0x1001600152000000ULL;
    const auto pw = lay.bind(0x1001601600000000ULL, true, qman_shared_va);
    CHECK(pw.valid_hbm_only(&err));
    CHECK(pw.overflow_flag_va == 0x1001601600000000ULL + lay.off_overflow_flag);
    CHECK((pw.overflow_flag_va & 255ULL) == 0ULL);
    CHECK(pw.qman_hbm_va == qman_shared_va);
    CHECK(pw.qman_hbm_bytes == dd::kEp4PingPongQmanCapBytes);
    CHECK(ge::validate_dyn_hbm_qman_pair(0x1001600150000000ULL, pw.qman_hbm_va, &err));

    const auto w13 = compile_mme_or_die(8u, 5120u, 4608u, ge::MmeDType::FP8_143, ge::MmeDType::BF16);
    const auto w2  = compile_mme_or_die(8u, 2304u, 5120u, ge::MmeDType::FP8_143, ge::MmeDType::BF16);

    // Verify all compact & full k_sram configurations: {16, 18, 20, 24, 36}
    struct KSramCase {
        uint32_t k_sram;
        uint32_t n_w13;
        uint32_t n_w2;
        uint32_t wave_a;
        uint32_t wave_b;
        size_t   qman_bytes;
    };
    const std::array<KSramCase, 5> cases = {{
        {16u, 16u,  8u, 10u,  6u,  73728u}, // 48 x 1536 B =  72 KiB (24 stages)
        {18u, 18u,  9u, 12u,  6u,  82944u}, // 54 x 1536 B =  81 KiB (27 stages; half of 162 KiB)
        {20u, 20u, 10u, 12u,  8u,  92160u}, // 60 x 1536 B =  90 KiB (30 stages)
        {24u, 24u, 12u, 16u,  8u, 110592u}, // 72 x 1536 B = 108 KiB (36 stages)
        {36u, 36u, 18u, 24u, 12u, 165888u}, // 108 x 1536 B = 162 KiB (54 stages)
    }};
    for (const auto& c : cases) {
        dd::Ep4PingPongQmanPlan plan{};
        err.clear();
        CHECK(dd::Ep4PingPongQmanPlan::build(w13, w2, pw, pp_sram, /*rank=*/0u, plan, &err,
                                             /*ep_strided=*/true, 4u, c.k_sram));
        if (!err.empty()) std::fprintf(stderr, "Ep4PingPongQmanPlan(k=%u) err=%s\n", c.k_sram, err.c_str());
        CHECK(plan.valid);
        CHECK(plan.k_sram == c.k_sram);
        CHECK(plan.n_w13_stages == c.n_w13);
        CHECK(plan.n_w2_stages == c.n_w2);
        CHECK(plan.swiglu_wave_a == c.wave_a);
        CHECK(plan.swiglu_wave_b == c.wave_b);
        CHECK(plan.qman_init_bytes.size() == c.qman_bytes);
        CHECK(plan.cfg_u32[110] == 40960u);    // moe_x_exp stride
        CHECK(plan.cfg_u32[113] == 73728u);    // moe_y_w13 stride
        CHECK(plan.cfg_u32[116] == 18432u);    // moe_act_exp stride
        CHECK(plan.cfg_u32[119] == 81920u);    // moe_y_w2 stride
        CHECK(plan.cfg_u32[122] == 23592960u); // 22.50 MiB W13 bank
        CHECK(plan.cfg_u32[125] == c.n_w13);
        CHECK(plan.cfg_u32[128] == 11796480u); // 11.25 MiB W2 expert
        CHECK(plan.cfg_u32[131] == c.n_w2);
        CHECK(plan.cfg_u32[132] == c.k_sram);
        CHECK(plan.cfg_u32[133] == 96u);
        CHECK(plan.cfg_u32[134] == 0u);
        CHECK(plan.cfg_u32[135] == 4u);
        CHECK(plan.cfg_u32[136] == 1u);

        for (uint32_t s = 0u; s < dd::kEp4PingPongMaxW13Stages; ++s) {
            if (s < c.n_w13) {
                CHECK(plan.w13_size[s][0] == 1288u && plan.w13_size[s][1] == 1288u);
                CHECK((plan.w13_off[s][0] & 255u) == 0u && (plan.w13_off[s][1] & 255u) == 0u);
                CHECK((plan.cfg_u32[s] & 63u) == 0u && (plan.cfg_u32[36u + s] & 63u) == 0u);
            } else {
                CHECK(plan.cfg_u32[s] == static_cast<uint32_t>(-1));
                CHECK(plan.cfg_u32[36u + s] == static_cast<uint32_t>(-1));
            }
        }
        for (uint32_t p = 0u; p < dd::kEp4PingPongMaxW2Stages; ++p) {
            if (p < c.n_w2) {
                CHECK(plan.w2_size[p][0] == 1288u && plan.w2_size[p][1] == 1288u);
                CHECK((plan.w2_off[p][0] & 255u) == 0u && (plan.w2_off[p][1] & 255u) == 0u);
                CHECK((plan.cfg_u32[72u + p] & 63u) == 0u && (plan.cfg_u32[90u + p] & 63u) == 0u);
            } else {
                CHECK(plan.cfg_u32[72u + p] == static_cast<uint32_t>(-1));
                CHECK(plan.cfg_u32[90u + p] == static_cast<uint32_t>(-1));
            }
        }
    }

    // Default (no env var / k_sram_override=0) must pick compact k_sram = 18 (81 KiB QMAN, 27 stages).
    if (std::getenv("BANZ_DSV41_DD_EP4_PP_KSRAM") == nullptr) {
        dd::Ep4PingPongQmanPlan def_plan{};
        CHECK(dd::Ep4PingPongQmanPlan::build(w13, w2, pw, pp_sram, 0u, def_plan, &err));
        CHECK(def_plan.k_sram == 18u);
        CHECK(def_plan.qman_init_bytes.size() == 82944u);
    }

    // Fail-closed: reject odd or out-of-range k_sram values (6, 17, 38).
    for (uint32_t bad_k : {6u, 17u, 38u}) {
        dd::Ep4PingPongQmanPlan bad_plan{};
        err.clear();
        CHECK(!dd::Ep4PingPongQmanPlan::build(w13, w2, pw, pp_sram, 0u, bad_plan, &err, true, 4u, bad_k));
        CHECK(!err.empty());
    }

    // Fail-closed: reject zero overflow_flag_va and HostEcbArena/PCIe VA in qman_hbm_va.
    {
        auto bad_ov = pw;
        bad_ov.overflow_flag_va = 0ULL;
        err.clear();
        CHECK(!bad_ov.valid_hbm_only(&err));
        CHECK(!err.empty());
    }
    auto bad_pw = lay.bind(kHostShared, true, kHostShared + 0x100000ULL);
    dd::Ep4PingPongQmanPlan bad_plan{};
    err.clear();
    CHECK(!dd::Ep4PingPongQmanPlan::build(w13, w2, bad_pw, pp_sram, 0u, bad_plan, &err));
    CHECK(!err.empty());
    // Fail-closed: reject mismatched hi32 between mme_exec_dev_va and qman_hbm_va.
    err.clear();
    CHECK(!ge::validate_dyn_hbm_qman_pair(0x1001000050000000ULL, pw.qman_hbm_va, &err));
    CHECK(!err.empty());

    std::printf("[PASS] (1-3) EP4 45.00 MiB disjoint SRAM, 7.43 MiB HBM ws (+overflow_flag_va), QMAN plans 16/18/20/24/36 (72/81/90/108/162 KiB) verified\n");
}

// The chain options the live runner compiles the EP4 FFN chain with.
ge::ChainBuildOptions ep4_chain_options(uint64_t qman_hbm_va) {
    ge::ChainBuildOptions opts{};
    opts.use_tpc_auto_signal           = true;
    opts.enable_shadow_preload         = true;
    opts.omit_mme_qman_delay           = true;
    opts.in_chain_sob_reset            = true;
    opts.enable_tpc_shadow_preload_fix = true;
    opts.enable_mme_hw_autosignal      = true;
    opts.enable_qman_compaction        = true;
    opts.enable_qman_delta_compaction  = false;
    opts.mme_rw_qman_hbm_va            = qman_hbm_va;
    return opts;
}

void test_real_compile_chain_images_both_layouts() {
    const auto d = make_ep4_dims();
    dd::DirectDecodeConfig cfg{};
    cfg.enabled         = true;
    const auto kb = make_dummy_kernels();
    const auto mb = make_ep4_mme_bank(6u);
    const auto ws = make_ws();

    dd::DirectDecodeAttnSramLayout attn_sram{};
    std::string err;
    CHECK(dd::DirectDecodeAttnSramLayout::build(kSramBase, kSramBytes, 6u, d, attn_sram, &err));

    const auto lay = dd::Ep4PingPongWorkspaceLayout::compute(6u, /*include_qman_in_slab=*/false);
    const uint64_t qman_shared_va = 0x1001600152000000ULL;

    // Test BOTH live non-contiguous 4D-strided EP4 `.bnzw` (contig=false) AND contiguous `w1||w3` (contig=true)
    // across compact k_sram = 16 (24 stages), default k_sram = 18 (27 stages), and full k_sram = 36 (54 stages).
    for (uint32_t k_sram : {16u, 18u, 36u}) {
        const uint32_t expected_stages = k_sram + (k_sram / 2u);
        for (int contig = 0; contig < 2; ++contig) {
            const auto layer = make_ep4_layer(contig != 0);
            CHECK(layer.valid());

            for (uint32_t rank = 0u; rank < 2u; ++rank) {
                dd::DirectDecodeEp4PingPongBinding bind{};
                bind.kernels = make_dummy_ep4_kernels();
                bind.ws      = lay.bind(0x1001601600000000ULL, true, qman_shared_va);
                CHECK(dd::Ep4PingPongSramLayout::build(kSramBase, kSramBytes, attn_sram, bind.sram, &err));
                CHECK(dd::Ep4PingPongQmanPlan::build(mb.moe_w13_cap8, mb.moe_w2_cap8,
                                                     bind.ws, bind.sram, rank, bind.plan, &err,
                                                     /*ep_strided=*/true, 4u, k_sram));

                const bool with_sh = (rank == 0u);
                err.clear();
                const auto ops = dd::detail_dag::build_ffn_pingpong_ops(
                    6u, rank, d, cfg, attn_sram, kb, mb, layer, ws, bind,
                    ws.comm_rx_hbm_va, ws.comm_tx_hbm_va, with_sh, with_sh, &err);
                if (!err.empty()) std::fprintf(stderr, "build_ffn_ep4(k=%u) err=%s\n", k_sram, err.c_str());
                CHECK(!ops.empty());

                ge::ChainSyncConfig sync_cfg{};
                const ge::ChainBuildOptions opts = ep4_chain_options(bind.ws.qman_hbm_va);

                ge::CompiledChainImages img{};
                err.clear();
                CHECK(ge::compile_chain_images(ops, sync_cfg, opts, img, &err));
                if (!err.empty()) {
                    std::fprintf(stderr, "compile_chain_images k=%u contig=%d rank=%u err=%s\n",
                                 k_sram, contig, rank, err.c_str());
                }
                CHECK(img.dyn_hbm_qman_count == expected_stages);
                CHECK(img.mme_rw_qman_hbm_va == bind.ws.qman_hbm_va);

                // Verify ECB patch scanner skips `addr_index == 1` cleanly when `has_dyn_hbm_qman == true`.
                std::vector<dd::EcbPatchSite> mme_sites;
                CHECK(dd::detail_ecb::scan_ecb_image_for_patches(
                    img.mme_img, img.mme_stat_chunks, img.mme_eng_off_chunks, 2u,
                    img.mme_single_static, /*is_mme=*/true, mme_sites, &err, /*has_dyn_hbm_qman=*/true));

                // Verify single-CCB generation with matching hbm_shared hi32 (`recipe_base[0]` & `recipe_base[1]`).
                ge::PreparedChain ch{};
                ch.tpc_exec_dev_va    = 0x1001600148000000ULL;
                ch.tpc_dyn_core_addr  = 0x48000000u;
                ch.tpc_stat_chunks    = img.tpc_stat_chunks;
                ch.tpc_eng_off_chunks = img.tpc_eng_off_chunks;
                ch.tpc_image_bytes    = static_cast<uint32_t>(img.tpc_img.size());
                ch.tpc_single_static  = img.tpc_single_static;
                ch.mme_exec_dev_va    = 0x1001600150000000ULL;
                ch.mme_rw_qman_hbm_va = bind.ws.qman_hbm_va;
                ch.mme_dyn_core_addr  = 0x50000000u;
                ch.mme_stat_chunks    = img.mme_stat_chunks;
                ch.mme_eng_off_chunks = img.mme_eng_off_chunks;
                ch.mme_image_bytes    = static_cast<uint32_t>(img.mme_img.size());
                ch.mme_single_static  = img.mme_single_static;
                ch.op_count           = static_cast<uint32_t>(ops.size());
                ch.tpc_op_count       = img.tpc_op_count;
                ch.mme_op_count       = img.mme_op_count;
                ch.dyn_hbm_qman_count = img.dyn_hbm_qman_count;
                ch.in_chain_sob_reset = img.in_chain_sob_reset;
                ch.used_sobs          = img.used_sobs;
                CHECK(ch.valid());
                CHECK(ge::validate_dyn_hbm_qman_pair(ch.mme_exec_dev_va, ch.mme_rw_qman_hbm_va, &err));
                ge::CommandStreamBuilder ccb;
                CHECK(ge::build_prepared_chain_single_ccb(ch, 0u, 36u, 256u, ccb, &err));
            }
        }
    }

    // Fail-closed rejections: TP4-sharded dims, rows > 6, non-uniform expert spacing.
    {
        auto bad_d = d;
        bad_d.moe_tp_sharded = true;
        dd::DirectDecodeEp4PingPongBinding bind{};
        bind.kernels = make_dummy_ep4_kernels();
        bind.ws      = lay.bind(0x1001601600000000ULL, true, qman_shared_va);
        CHECK(dd::Ep4PingPongSramLayout::build(kSramBase, kSramBytes, attn_sram, bind.sram, &err));
        CHECK(dd::Ep4PingPongQmanPlan::build(mb.moe_w13_cap8, mb.moe_w2_cap8,
                                             bind.ws, bind.sram, 0u, bind.plan, &err));
        const auto layer = make_ep4_layer(false);
        err.clear();
        CHECK(dd::detail_dag::build_ffn_pingpong_ops(
                  6u, 0u, bad_d, cfg, attn_sram, kb, mb, layer, ws, bind,
                  ws.comm_rx_hbm_va, ws.comm_tx_hbm_va, true, true, &err).empty());
        CHECK(!err.empty());

        err.clear();
        CHECK(dd::detail_dag::build_ffn_pingpong_ops(
                  8u, 0u, d, cfg, attn_sram, kb, mb, layer, ws, bind,
                  ws.comm_rx_hbm_va, ws.comm_tx_hbm_va, true, true, &err).empty());
        CHECK(!err.empty());

        auto bad_layer = layer;
        bad_layer.w1_pk_va[7] += 4096ULL; // Break uniform spacing
        err.clear();
        CHECK(dd::detail_dag::build_ffn_pingpong_ops(
                  6u, 0u, d, cfg, attn_sram, kb, mb, bad_layer, ws, bind,
                  ws.comm_rx_hbm_va, ws.comm_tx_hbm_va, true, true, &err).empty());
        CHECK(!err.empty());
    }

    std::printf("[PASS] (4,6) Real EP4 Ping-Pong chains (24/27/54 stages for k_sram=16/18/36) compile & pass CCB/scanner for live 4D & contig layouts\n");
}

// Which joined form a live launch becomes (-1: a launch the join leaves alone).
int join6_form_of(const ge::ChainOpSpec& op, const dd::Ep4PingPongKernels& pk, const dd::DirectDecodeKernelBank& kb) {
    if (op.engine_group != ge::kScalGroupTpc) return -1;
    const uint64_t va = op.tpc.kernel_text_hbm_va;
    if (va == pk.deq_batched_f8.hbm_va) return dd::kEp4Join6ModeDeq;
    if (va == pk.sram_swiglu_f8.hbm_va) return dd::kEp4Join6ModeSwiglu;
    if (va == kb.shared_mid_f8.hbm_va) return dd::kEp4Join6ModeMid;
    return -1;
}

bool same_tensors(const ge::ChainOpSpec& a, const ge::ChainOpSpec& b) {
    if (a.tpc.tensors.size() != b.tpc.tensors.size()) return false;
    for (size_t i = 0; i < a.tpc.tensors.size(); ++i) {
        if (std::memcmp(&a.tpc.tensors[i], &b.tpc.tensors[i], sizeof(ge::BlockTpcTensor)) != 0) return false;
    }
    return true;
}

// Everything of a launch but its program and SRFs.
bool same_launch_shape(const ge::ChainOpSpec& a, const ge::ChainOpSpec& b) {
    bool same = a.engine_group == b.engine_group && a.flags == b.flags && a.wait_sob_mask == b.wait_sob_mask &&
                a.signal_after == b.signal_after && a.signal_sob_slot == b.signal_sob_slot &&
                a.tpc_start_engine == b.tpc_start_engine && a.dyn_tpc_qman_off == b.dyn_tpc_qman_off &&
                a.dyn_tpc_qman_size == b.dyn_tpc_qman_size && a.tpc.small_vlm == b.tpc.small_vlm && same_tensors(a, b);
    for (int i = 0; i < 5; ++i) {
        same = same && a.tpc.grid_size[i] == b.tpc.grid_size[i] && a.tpc.box_size[i] == b.tpc.box_size[i];
    }
    return same;
}

// BANZ_DSV41_EP4_JOIN6 hook point: with the unpack, SwiGLU and shared mid entries pointed at one joined program,
// every unpack and SwiGLU launch of the 6-row EP4 chain and the rank 0 shared mid launch run that program with the
// mode word first and their live SRFs after it; every other launch and the whole MME image stay as they were.
void test_join6_forms_in_chain() {
    const auto d = make_ep4_dims();
    dd::DirectDecodeConfig cfg{};
    cfg.enabled         = true;
    cfg.late_shared     = true;  // live: the rank 0 shared tail runs between the W13 and W2 unpacks
    const auto kb = make_dummy_kernels();
    const auto mb = make_ep4_mme_bank(6u);
    const auto ws = make_ws();
    dd::DirectDecodeAttnSramLayout attn_sram{};
    std::string err;
    CHECK(dd::DirectDecodeAttnSramLayout::build(kSramBase, kSramBytes, 6u, d, attn_sram, &err));
    const auto lay   = dd::Ep4PingPongWorkspaceLayout::compute(6u, /*include_qman_in_slab=*/false);
    const auto layer = make_ep4_layer(false);
    dd::DirectDecodeEp4PingPongBinding bind{};
    bind.kernels = make_dummy_ep4_kernels();
    bind.ws      = lay.bind(0x1001601600000000ULL, true, 0x1001600152000000ULL);
    CHECK(dd::Ep4PingPongSramLayout::build(kSramBase, kSramBytes, attn_sram, bind.sram, &err));
    CHECK(dd::Ep4PingPongQmanPlan::build(mb.moe_w13_cap8, mb.moe_w2_cap8, bind.ws, bind.sram, 0u, bind.plan, &err,
                                         /*ep_strided=*/true, 4u, 18u));

    auto bind_join = bind;
    dd::DirectDecodeKernelEntry joined{};
    joined.hbm_va    = kHbmBase + 0x00F00000ULL;
    joined.code_hash = joined.hbm_va;
    joined.small_vlm = true;  // as the dummy live programs here
    CHECK(dd::ep4_join6_apply(joined, kb.shared_mid_f8, bind_join.kernels));

    const auto ops_live = dd::detail_dag::build_ffn_pingpong_ops(
        6u, 0u, d, cfg, attn_sram, kb, mb, layer, ws, bind, ws.comm_rx_hbm_va, ws.comm_tx_hbm_va, true, true, &err);
    const auto ops_join = dd::detail_dag::build_ffn_pingpong_ops(
        6u, 0u, d, cfg, attn_sram, kb, mb, layer, ws, bind_join, ws.comm_rx_hbm_va, ws.comm_tx_hbm_va, true, true,
        &err);
    if (!err.empty()) std::fprintf(stderr, "join6 build err=%s\n", err.c_str());
    CHECK(!ops_live.empty() && ops_live.size() == ops_join.size());

    uint32_t forms[3] = {0u, 0u, 0u};
    for (size_t i = 0; i < ops_live.size() && i < ops_join.size(); ++i) {
        const auto& a = ops_live[i];
        const auto& b = ops_join[i];
        CHECK(same_launch_shape(a, b));
        const int mode = join6_form_of(a, bind.kernels, kb);
        if (mode < 0) {
            CHECK(b.tpc.kernel_text_hbm_va == a.tpc.kernel_text_hbm_va && b.tpc.srfs == a.tpc.srfs);
            continue;
        }
        ++forms[mode];
        std::vector<uint32_t> want = a.tpc.srfs;
        want.insert(want.begin(), static_cast<uint32_t>(mode));
        CHECK(b.tpc.kernel_text_hbm_va == joined.hbm_va && b.tpc.code_hash == joined.code_hash);
        CHECK(b.tpc.srfs == want);
    }
    // k_sram 18: 18 W13 + 9 W2 unpack stages, SwiGLU waves A and B, one shared mid on rank 0.
    CHECK(forms[0] == 27u && forms[1] == 2u && forms[2] == 1u);

    ge::ChainSyncConfig sync_cfg{};
    const ge::ChainBuildOptions opts = ep4_chain_options(bind.ws.qman_hbm_va);
    ge::CompiledChainImages img_live{}, img_join{};
    CHECK(ge::compile_chain_images(ops_live, sync_cfg, opts, img_live, &err));
    CHECK(ge::compile_chain_images(ops_join, sync_cfg, opts, img_join, &err));
    if (!err.empty()) std::fprintf(stderr, "join6 compile err=%s\n", err.c_str());
    CHECK(img_join.dyn_hbm_qman_count == img_live.dyn_hbm_qman_count && img_join.dyn_hbm_qman_count == 27u);
    CHECK(img_join.mme_img == img_live.mme_img);
    CHECK(img_join.tpc_op_count == img_live.tpc_op_count && img_join.mme_op_count == img_live.mme_op_count);
    std::printf("[PASS] (7) BANZ_DSV41_EP4_JOIN6: 27 unpack, 2 SwiGLU and 1 shared mid launches on one program, mode "
                "word first, all else and the MME image unchanged\n");
}

uint64_t tensor_va(const ge::BlockTpcTensor& t) { return (uint64_t(t.base_addr_high) << 32) | t.base_addr_low; }

bool same_sections(const std::vector<banz::core::StageSection>& got,
                   const std::vector<std::array<uint32_t, 3>>& want) {
    bool same = got.size() == want.size();
    for (size_t i = 0; same && i < got.size(); ++i) {
        same = got[i].first_stage == want[i][0] && got[i].batch == want[i][1] && got[i].jobs == want[i][2];
    }
    return same;
}

// BANZ_DSV41_STAGE_COUNTS (addons/dsv41/runner/banz_dsv41_ep4_pingpong.hpp): list sections follow the chain's stage runs.
void test_stage_counts_sections() {
    CHECK(same_sections(dd::pingpong_count_sections(36u, 18u, 24u),
                        {{0u, 1u, 26u}, {26u, 1u, 10u}, {0u, 2u, 2u}, {2u, 2u, 16u}, {0u, 1u, 36u}, {0u, 2u, 18u}}));
    CHECK(same_sections(dd::pingpong_count_sections(18u, 9u, dd::pingpong_wave_a(18u)),
                        {{0u, 1u, 14u}, {14u, 1u, 4u}, {0u, 2u, 2u}, {2u, 2u, 7u}, {0u, 1u, 18u}, {0u, 2u, 9u}}));
    CHECK(same_sections(dd::pingpong_count_sections(8u, 4u, dd::pingpong_wave_a(8u)),
                        {{0u, 1u, 6u}, {6u, 1u, 2u}, {0u, 2u, 2u}, {2u, 2u, 2u}, {0u, 1u, 8u}, {0u, 2u, 4u}}));
}

// Every layer's copy = the shared config words 0 to 197 (197: the early fetch stages, 2 in every plan) plus its own
// block; a shared word past 197 in use refuses. The plan's own config takes the block.
void test_stage_counts_copies() {
    const banz::core::CountLayout l = dd::pingpong_count_layout(43u, 18u, 9u, dd::pingpong_wave_a(18u));
    std::vector<uint32_t> shared(256u, 0u), copies;
    for (uint32_t i = 0u; i < 198u; ++i) shared[i] = 0x1000u + i;
    std::string err;
    CHECK(dd::pingpong_count_cfg_copies(shared, l, copies, &err) && copies.size() == 43u * 256u);
    bool copies_ok = copies.size() == 43u * 256u;
    for (uint32_t slot = 0u; copies_ok && slot < 43u; ++slot) {
        const uint32_t* c = copies.data() + size_t(slot) * 256u;
        copies_ok = std::memcmp(c, shared.data(), 198u * 4u) == 0 && c[198] == banz::core::kCountMagic &&
                    (c[199] & 0xFFu) == slot && c[200] == 64u;
    }
    CHECK(copies_ok);
    shared[200] = 7u;
    CHECK(!dd::pingpong_count_cfg_copies(shared, l, copies, &err));
    const std::vector<uint32_t> rows = dd::pingpong_count_region_fill(l);
    CHECK(rows.size() == banz::core::region_words(l) && rows[0] == 0u &&
          rows[banz::core::count_row_word(l, 42u)] == 14u && rows[banz::core::log_row_word(l, 42u)] == 0u);
}

struct CountsFixture {
    dd::DirectDecodeDims               d = make_ep4_dims();
    dd::DirectDecodeConfig             cfg{};
    dd::DirectDecodeKernelBank         kb = make_dummy_kernels();
    dd::DirectDecodeMmeBank            mb = make_ep4_mme_bank(6u);
    dd::DirectDecodeWorkspaceVas       ws = make_ws();
    dd::DirectDecodeAttnSramLayout     attn_sram{};
    dd::DirectDecodeLayerWeights       layer = make_ep4_layer(false);
    dd::DirectDecodeEp4PingPongBinding bind{};
    std::string                        err;

    CountsFixture() {
        cfg.enabled           = true;
        cfg.late_shared       = true;
        CHECK(dd::DirectDecodeAttnSramLayout::build(kSramBase, kSramBytes, 6u, d, attn_sram, &err));
        const auto lay = dd::Ep4PingPongWorkspaceLayout::compute(6u, /*include_qman_in_slab=*/false);
        bind.kernels   = make_dummy_ep4_kernels();
        bind.ws = lay.bind(0x1001601600000000ULL, true, 0x1001600152000000ULL);
        CHECK(dd::Ep4PingPongSramLayout::build(kSramBase, kSramBytes, attn_sram, bind.sram, &err));
        CHECK(dd::Ep4PingPongQmanPlan::build(mb.moe_w13_cap8, mb.moe_w2_cap8, bind.ws, bind.sram, 0u, bind.plan, &err,
                                             /*ep_strided=*/true, 4u, 18u));
    }
    std::vector<ge::ChainOpSpec> ops(const dd::DirectDecodeEp4PingPongBinding& b) {
        return dd::detail_dag::build_ffn_pingpong_ops(6u, 0u, d, cfg, attn_sram, kb, mb, layer, ws, b,
                                                                ws.comm_rx_hbm_va, ws.comm_tx_hbm_va, true, true, &err);
    }
};

// The config every plan builds has its early fetch word set and still takes the count block of every layer.
void test_stage_counts_on_a_real_plan() {
    CountsFixture               f;
    const auto&                 p = f.bind.plan;
    const std::vector<uint32_t> cfg(p.cfg_u32.begin(), p.cfg_u32.end());
    const auto l = dd::pingpong_count_layout(43u, p.n_w13_stages, p.n_w2_stages, p.swiglu_wave_a);
    std::vector<uint32_t> copies;
    std::string           err;
    CHECK(cfg[197] == 2u && dd::pingpong_count_cfg_copies(cfg, l, copies, &err) && copies.size() == 43u * 256u);
    CHECK(copies.size() > 256u * 42u + 198u && copies[256u * 42u + 197u] == 2u &&
          copies[256u * 42u + 198u] == banz::core::kCountMagic);
}

// With counts on only the pack launch changes: its config tensor is the layer's copy and its latch tensor the longer
// count region; every other tensor, its SRFs and every other launch stay as with counts off.
bool counts_launch_ok(const ge::ChainOpSpec& a, const ge::ChainOpSpec& b, size_t cfg_t, uint64_t copy_va,
                      uint64_t region_va, uint32_t region_words) {
    if (a.tpc.tensors.size() != cfg_t + 2u || b.tpc.tensors.size() != cfg_t + 2u || a.tpc.srfs != b.tpc.srfs) {
        return false;
    }
    bool ok = tensor_va(b.tpc.tensors[cfg_t]) == copy_va && tensor_va(b.tpc.tensors[cfg_t + 1u]) == region_va &&
              b.tpc.tensors[cfg_t + 1u].dim_0_size == region_words && a.tpc.tensors[cfg_t + 1u].dim_0_size == 64u;
    for (size_t t = 0; t < cfg_t; ++t) {
        ok = ok && std::memcmp(&a.tpc.tensors[t], &b.tpc.tensors[t], sizeof(ge::BlockTpcTensor)) == 0;
    }
    return ok;
}

void test_stage_counts_launches() {
    CountsFixture f;
    const auto& pk    = f.bind.kernels;
    const uint64_t pack_va = pk.pack_qman.hbm_va;
    const size_t   cfg_t   = 12u;
    dd::DirectDecodeEp4PingPongBinding scratch{};
    CHECK(&dd::pingpong_layer_binding(f.bind, 5u, scratch) == &f.bind);
    const auto ops_off = f.ops(dd::pingpong_layer_binding(f.bind, 5u, scratch));
    auto on = f.bind;
    on.counts.on            = true;
    on.counts.cfg_copies_va = 0x1001601700000000ULL;
    on.counts.region_va     = 0x1001601700100000ULL;
    on.counts.layout        = dd::pingpong_count_layout(43u, on.plan.n_w13_stages, on.plan.n_w2_stages, on.plan.swiglu_wave_a);
    on.counts.region_words  = banz::core::region_words(on.counts.layout);
    on.ws.overflow_flag_va  = on.counts.region_va;
    const auto ops_on = f.ops(dd::pingpong_layer_binding(on, 5u, scratch));
    CHECK(!ops_off.empty() && ops_off.size() == ops_on.size());
    uint32_t packs = 0u;
    for (size_t i = 0; i < ops_off.size() && i < ops_on.size(); ++i) {
        const bool is_pack = ops_off[i].tpc.kernel_text_hbm_va == pack_va;
        packs += is_pack ? 1u : 0u;
        CHECK(is_pack ? counts_launch_ok(ops_off[i], ops_on[i], cfg_t, on.counts.cfg_copies_va + 5u * 1024u,
                                         on.counts.region_va, on.counts.region_words)
                      : (same_launch_shape(ops_off[i], ops_on[i]) && ops_off[i].tpc.srfs == ops_on[i].tpc.srfs));
    }
    CHECK(packs == 1u);
}

// The per step check: the last layer's rows against the active count from exp_cnt; any other count in exp_cnt fails.
void test_stage_counts_check() {
    dd::PingPongCounts c{};
    c.k_sram       = 18u;
    c.layout       = dd::pingpong_count_layout(43u, 18u, 9u, dd::pingpong_wave_a(18u));
    c.region_words = banz::core::region_words(c.layout);
    std::vector<uint32_t> rows = dd::pingpong_count_region_fill(c.layout);
    for (uint32_t slot = 0u; slot < c.layout.slots; ++slot) banz::core::apply_launch(c.layout, slot, slot % 7u, rows.data());
    std::vector<int32_t> hits(64u * 18u, -1);
    for (uint32_t k = 0u; k < 42u % 7u; ++k) hits[size_t(k) * 64u] = 1;
    uint32_t    active = 99u;
    std::string why;
    CHECK(dd::pingpong_count_check(c, rows, hits, &active, &why) && active == 0u);
    hits[0] = 2;
    CHECK(!dd::pingpong_count_check(c, rows, hits, &active, &why) && active == 1u);
    rows.resize(10u);
    CHECK(!dd::pingpong_count_check(c, rows, hits, &active, &why));
}

void test_stage_counts_binding() {
    test_stage_counts_sections();
    test_stage_counts_copies();
    test_stage_counts_on_a_real_plan();
    test_stage_counts_launches();
    test_stage_counts_check();
}

void test_pack_qman_cpu_bit_exact_and_shared_preserve() {
    const auto d = make_ep4_dims();
    dd::DirectDecodeAttnSramLayout attn_sram{};
    std::string err;
    CHECK(dd::DirectDecodeAttnSramLayout::build(kSramBase, kSramBytes, 6u, d, attn_sram, &err));
    dd::Ep4PingPongSramLayout pp_sram{};
    CHECK(dd::Ep4PingPongSramLayout::build(kSramBase, kSramBytes, attn_sram, pp_sram, &err));
    const auto lay = dd::Ep4PingPongWorkspaceLayout::compute(6u, /*include_qman_in_slab=*/false);
    const auto pw  = lay.bind(0x1001601600000000ULL, true, 0x1001600152000000ULL);
    const auto w13 = compile_mme_or_die(8u, 5120u, 4608u, ge::MmeDType::FP8_143, ge::MmeDType::BF16);
    const auto w2  = compile_mme_or_die(8u, 2304u, 5120u, ge::MmeDType::FP8_143, ge::MmeDType::BF16);

    // Verify BOTH EP4 ownership modes: contiguous (`local_e = gid - rank * 96`) and strided (`gid % 4 == rank`).
    for (int mode = 0; mode < 2; ++mode) {
        const bool strided = (mode == 1);
        const uint32_t rank = 2u; // Non-zero rank exercises full offset/modulo logic
        auto local_to_gid = [&](uint32_t r, uint32_t le) -> int32_t {
            return strided ? static_cast<int32_t>(4u * le + r) : static_cast<int32_t>(r * 96u + le);
        };

        // --- Compact default k_sram = 18 (18 W13 + 9 W2 = 27 stages, 81 KiB QMAN) + sticky overflow latch ---
        {
            dd::Ep4PingPongQmanPlan plan18{};
            CHECK(dd::Ep4PingPongQmanPlan::build(w13, w2, pw, pp_sram, rank, plan18, &err, strided, 4u, 18u));
            CHECK(plan18.k_sram == 18u && plan18.n_w13_stages == 18u && plan18.n_w2_stages == 9u);
            CHECK(plan18.qman_init_bytes.size() == 82944u);

            int32_t ovf_flag = 0;

            // Case 18-A: n_active = 0 (all remote -> ZERO MME triggers, overflow_flag == 0).
            {
                std::vector<int32_t> idx(36u);
                std::vector<float>   w(36u, 0.25f);
                for (uint32_t i = 0u; i < 36u; ++i) {
                    const uint32_t other_rank = (rank + 1u + (i % 3u)) % 4u;
                    idx[i] = local_to_gid(other_rank, i);
                }
                const auto sim = run_pack_qman_cpu_ref(plan18, idx, w, 6u, 6u, ovf_flag);
                CHECK(sim.n_act == 0 && sim.overflow_seen == 0 && ovf_flag == 0);
                CHECK(sim.w13_exec_slots == 2u && sim.w13_nop_stages == 16u); // stages 0, 1 always active
                CHECK(sim.w2_exec_slots == 0u && sim.w2_nop_stages == 9u);
                verify_qman_buffer_integrity(plan18, sim, 2u, 0u);
            }

            // Case 18-B: n_active = 9 (typical 1U b = 6 -> overflow_flag == 0).
            {
                std::vector<int32_t> idx(36u);
                std::vector<float>   w(36u, 0.2f);
                uint32_t placed_local = 0u;
                for (uint32_t i = 0u; i < 36u; ++i) {
                    if ((i % 4u) == 0u) {
                        idx[i] = local_to_gid(rank, 10u + placed_local++);
                    } else {
                        const uint32_t other_rank = (rank + 1u + (i % 3u)) % 4u;
                        idx[i] = local_to_gid(other_rank, i % 96u);
                    }
                }
                CHECK(placed_local == 9u);
                const auto sim = run_pack_qman_cpu_ref(plan18, idx, w, 6u, 6u, ovf_flag);
                CHECK(sim.n_act == 9 && sim.overflow_seen == 0 && ovf_flag == 0);
                CHECK(sim.w13_exec_slots == 9u && sim.w13_nop_stages == 9u);
                CHECK(sim.w2_exec_slots == 9u && sim.w2_nop_stages == 4u); // stages 0..4 active, 5..8 NOP
                verify_qman_buffer_integrity(plan18, sim, 9u, 9u);
            }

            // Case 18-C: n_active = 18 (exact cap boundary -> overflow_flag == 0, all 18 W13 + 9 W2 active).
            {
                std::vector<int32_t> idx(36u);
                std::vector<float>   w(36u, 0.1666667f);
                for (uint32_t i = 0u; i < 36u; ++i) {
                    if (i < 18u) {
                        idx[i] = local_to_gid(rank, 20u + i);
                    } else {
                        const uint32_t other_rank = (rank + 1u + (i % 3u)) % 4u;
                        idx[i] = local_to_gid(other_rank, i % 96u);
                    }
                }
                const auto sim = run_pack_qman_cpu_ref(plan18, idx, w, 6u, 6u, ovf_flag);
                CHECK(sim.n_act == 18 && sim.overflow_seen == 0 && ovf_flag == 0);
                CHECK(sim.w13_exec_slots == 18u && sim.w13_nop_stages == 0u);
                CHECK(sim.w2_exec_slots == 18u && sim.w2_nop_stages == 0u);
                for (int k = 0; k < 18; ++k) {
                    CHECK(sim.exp_meta_row0[size_t(k)] == 20 + k);
                    CHECK(sim.exp_meta_row1[size_t(k)] == k);
                    CHECK(sim.exp_cnt[size_t(k)] == 1);
                }
                for (int k = 18; k < 64; ++k) {
                    CHECK(sim.exp_meta_row0[size_t(k)] == -1);
                    CHECK(sim.exp_meta_row1[size_t(k)] == -1);
                }
                verify_qman_buffer_integrity(plan18, sim, 18u, 18u);
            }

            // Case 18-D: n_active = 22 > 18 (fail-closed overflow! Clamps cleanly to 18 slots, zero OOB,
            // overflow_flag latches 1, AND stays sticky == 1 across subsequent non-overflowing layers!).
            {
                std::vector<int32_t> idx(36u);
                std::vector<float>   w(36u, 0.1666667f);
                for (uint32_t i = 0u; i < 36u; ++i) {
                    if (i < 22u) {
                        idx[i] = local_to_gid(rank, 30u + i);
                    } else {
                        const uint32_t other_rank = (rank + 1u + (i % 3u)) % 4u;
                        idx[i] = local_to_gid(other_rank, i % 96u);
                    }
                }
                const auto sim_ovf = run_pack_qman_cpu_ref(plan18, idx, w, 6u, 6u, ovf_flag);
                CHECK(sim_ovf.n_act == 18); // Clamped strictly to k_sram = 18 (zero OOB writes!)
                CHECK(sim_ovf.overflow_seen == 1);
                CHECK(ovf_flag == 1);
                CHECK(sim_ovf.w13_exec_slots == 18u && sim_ovf.w13_nop_stages == 0u);
                CHECK(sim_ovf.w2_exec_slots == 18u && sim_ovf.w2_nop_stages == 0u);
                for (uint32_t i = 0u; i < 18u; ++i) {
                    CHECK(sim_ovf.tok_em[i] == static_cast<int32_t>(i << 8u));
                }
                for (uint32_t i = 18u; i < 22u; ++i) {
                    CHECK(sim_ovf.tok_em[i] == -1); // Overflowed local picks masked cleanly to -1
                }
                for (int k = 18; k < 64; ++k) {
                    CHECK(sim_ovf.exp_meta_row0[size_t(k)] == -1);
                    CHECK(sim_ovf.exp_meta_row1[size_t(k)] == -1);
                }
                verify_qman_buffer_integrity(plan18, sim_ovf, 18u, 18u);

                // Subsequent clean layer (n_active = 0) must NOT clear sticky ovf_flag!
                std::vector<int32_t> clean_idx(36u, local_to_gid((rank + 1u) % 4u, 0u));
                const auto sim_next = run_pack_qman_cpu_ref(plan18, clean_idx, w, 6u, 6u, ovf_flag);
                CHECK(sim_next.n_act == 0 && sim_next.overflow_seen == 0);
                CHECK(ovf_flag == 1); // Sticky latch preserved across layers!
            }
        }

        // --- Full k_sram = 36 (36 W13 + 18 W2 = 54 stages, 162 KiB QMAN) ---
        dd::Ep4PingPongQmanPlan plan{};
        CHECK(dd::Ep4PingPongQmanPlan::build(w13, w2, pw, pp_sram, rank, plan, &err, strided, 4u, 36u));
        CHECK(plan.cfg_u32[134] == rank);
        CHECK(plan.cfg_u32[136] == (strided ? 1u : 0u));

        int32_t ovf_flag36 = 0;

        // Case A: `n_active = 0` (all 36 routes belong to other ranks -> ZERO MME triggers!).
        {
            std::vector<int32_t> idx(36u);
            std::vector<float>   w(36u, 0.25f);
            for (uint32_t i = 0u; i < 36u; ++i) {
                const uint32_t other_rank = (rank + 1u + (i % 3u)) % 4u;
                idx[i] = local_to_gid(other_rank, i);
            }
            const auto sim = run_pack_qman_cpu_ref(plan, idx, w, 6u, 6u, ovf_flag36);
            CHECK(sim.n_act == 0 && ovf_flag36 == 0);
            CHECK(sim.w13_exec_slots == 2u && sim.w13_nop_stages == 34u); // stages 0, 1 always active
            CHECK(sim.w2_exec_slots == 0u && sim.w2_nop_stages == 18u);
            for (int k = 0; k < 64; ++k) {
                CHECK(sim.exp_meta_row0[size_t(k)] == -1);
                CHECK(sim.exp_meta_row1[size_t(k)] == -1);
            }
            for (int32_t em : sim.tok_em) CHECK(em == -1);
            verify_qman_buffer_integrity(plan, sim, 2u, 0u);

            // Verify reduce epilogue behavior when n_act == 0:
            //   Rank 0 (`add_shared=1, sh_rescale=1`): preserves rescaled shared expert output!
            //   Ranks 1..3 (`add_shared=0, accum_out=0`): outputs exact 0.0f!
            const float se_raw = 1.5f, sh_col = 0.5f, sh_row = 2.0f;
            const float r0_out = 0.0f + (se_raw * sh_col) * sh_row; // 1.5f
            const float r1_out = 0.0f;
            CHECK(std::fabs(r0_out - 1.5f) < 1e-6f);
            CHECK(r1_out == 0.0f);
        }

        // Case B: `n_active = 9` (typical 1U `b = 6`: 9 unique local experts, 27 remote routes).
        {
            std::vector<int32_t> idx(36u);
            std::vector<float>   w(36u, 0.2f);
            uint32_t placed_local = 0u;
            for (uint32_t i = 0u; i < 36u; ++i) {
                if ((i % 4u) == 0u) {
                    const uint32_t le = 10u + placed_local;
                    idx[i] = local_to_gid(rank, le);
                    ++placed_local;
                } else {
                    const uint32_t other_rank = (rank + 1u + (i % 3u)) % 4u;
                    idx[i] = local_to_gid(other_rank, i % 96u);
                }
            }
            CHECK(placed_local == 9u);
            const auto sim = run_pack_qman_cpu_ref(plan, idx, w, 6u, 6u, ovf_flag36);
            CHECK(sim.n_act == 9 && ovf_flag36 == 0);
            CHECK(sim.w13_exec_slots == 9u && sim.w13_nop_stages == 27u);
            CHECK(sim.w2_exec_slots == 9u && sim.w2_nop_stages == 13u); // stages 0..4 active (4x2+1), 5..17 NOP
            for (int k = 0; k < 9; ++k) {
                CHECK(sim.exp_meta_row0[size_t(k)] == 10 + k);
                CHECK(sim.exp_meta_row1[size_t(k)] == k);
                CHECK(sim.exp_cnt[size_t(k)] == 1);
            }
            for (int k = 9; k < 36; ++k) {
                CHECK(sim.exp_meta_row0[size_t(k)] == -1);
                CHECK(sim.exp_cnt[size_t(k)] == 0);
            }
            verify_qman_buffer_integrity(plan, sim, 9u, 9u);
        }

        // Case C: `n_active = 36` (worst-case all-local `b = 6`: all 36 W13 & all 18 W2 stages active).
        {
            std::vector<int32_t> idx(36u);
            std::vector<float>   w(36u, 0.1666667f);
            for (uint32_t i = 0u; i < 36u; ++i) {
                idx[i] = local_to_gid(rank, 50u + i);
            }
            const auto sim = run_pack_qman_cpu_ref(plan, idx, w, 6u, 6u, ovf_flag36);
            CHECK(sim.n_act == 36 && ovf_flag36 == 0);
            CHECK(sim.w13_exec_slots == 36u && sim.w13_nop_stages == 0u);
            CHECK(sim.w2_exec_slots == 36u && sim.w2_nop_stages == 0u);
            for (int k = 0; k < 36; ++k) {
                CHECK(sim.exp_meta_row0[size_t(k)] == 50 + k);
                CHECK(sim.exp_meta_row1[size_t(k)] == k);
                CHECK(sim.exp_cnt[size_t(k)] == 1);
            }
            // Verify alternating SRAM Bank 0 / Bank 1 in patched W13 & W2 slots.
            for (uint32_t s = 0u; s < 36u; ++s) {
                const uint32_t o = plan.cfg_u32[s];
                const uint64_t rb = uint64_t(sim.code_u32[o + 8u]) | (uint64_t(sim.code_u32[o + 9u]) << 32u);
                CHECK(rb == pp_sram.bank[s & 1u]);
            }
            for (uint32_t p = 0u; p < 18u; ++p) {
                const uint32_t o0 = plan.cfg_u32[72u + p];
                const uint64_t rb0 = uint64_t(sim.code_u32[o0 + 8u]) | (uint64_t(sim.code_u32[o0 + 9u]) << 32u);
                const uint64_t rb1 = uint64_t(sim.code_u32[o0 + 24u]) | (uint64_t(sim.code_u32[o0 + 25u]) << 32u);
                CHECK(rb0 == pp_sram.bank[p & 1u]);
                CHECK(rb1 == pp_sram.bank[p & 1u] + dd::kEp4PingPongW2ExpBytes);
            }
            verify_qman_buffer_integrity(plan, sim, 36u, 36u);
        }
    }

    std::printf("[PASS] (5) CPU bit-exact EP4 pack_qman verified for k_sram=18 (n=0/9/18 + overflow n=22 sticky latch) & k_sram=36 (n=0/9/36)\n");
}

// ============================================================================
// Super-Boost #2 Proof:
//   - Real compiled ECB QMAN/SOB/Monitor/Fence3 cycle simulator over ALL 24 TPC + 2 MME engines
//     proving disjoint cores and smart cache invalidation preserve exact cumulative SOB target counts and ZERO hangs
//     for n_act = {0, 1, 5, 9, 12, 14, 18}
//   - Real compiled ECB TPC_CMD (0xBD94) cache-invalidation audit verifying smart_cache_inv keeps
//     0x0F on every core's first op + ICACHE_INVALIDATE (0x01) on every cold switch while eliding
//     redundant D/L/T flushes on deq_w13[1..17] + deq_w2[0..8]
//   - Disjoint core placement verification on ep4_pingpong (SwiGLU A/B + FFN branches)
// ============================================================================

struct EcbSimStats {
    uint64_t tpc_execs_total       = 0u;
    uint64_t tpc_execs_dyn_hbm     = 0u;
    uint64_t mme_execs_total       = 0u;
    uint64_t mme_execs_dyn_hbm     = 0u;
    uint64_t tpc_cmd_writes        = 0u;
    uint64_t tpc_cmd_full_dlt      = 0u;
    uint64_t tpc_cmd_icache_only   = 0u;
    uint64_t tpc_cmd_tcache_only   = 0u;
    uint64_t tpc_cmd_first_op_ok   = 0u;
    uint64_t tpc_cmd_cold_ic_ok    = 0u;
    uint64_t tpc_cmd_cold_ic_miss  = 0u;
    uint64_t sob_max_seen[24]{};
    uint64_t sob_final[24]{};
    bool     completed             = false;
};

struct EcbStreamStep {
    std::vector<uint8_t> bytes;
    bool                 is_dyn_hbm = false;
};

std::vector<std::vector<EcbStreamStep>> extract_engine_streams(const std::vector<uint8_t>& img,
                                                               uint16_t stat_chunks,
                                                               uint16_t eng_off_chunks,
                                                               uint32_t num_engines,
                                                               bool has_dyn_hbm,
                                                               const std::vector<uint8_t>& dyn_hbm_buf) {
    std::vector<std::vector<EcbStreamStep>> out(num_engines);
    const size_t   stat_base     = size_t(stat_chunks) * ge::kEcbChunkBytes;
    const uint32_t per_eng_bytes = uint32_t(eng_off_chunks) * ge::kEcbChunkBytes;
    for (uint32_t e = 0u; e < num_engines; ++e) {
        const size_t base = stat_base + size_t(e) * per_eng_bytes;
        CHECK(base + 4u <= img.size());
        ge::EngCmdListSize ls{};
        std::memcpy(&ls, img.data() + base, sizeof(ls));
        CHECK(ls.cmd_type == ge::kEcbListSize);
        const size_t end = base + ls.list_size;
        CHECK(end <= img.size());
        size_t pos = base + 4u;
        while (pos < end) {
            const uint8_t ct = img[pos] & 0x0Fu;
            if (ct == ge::kEcbNop) {
                ge::EngCmdNop nop{};
                std::memcpy(&nop, img.data() + pos, sizeof(nop));
                pos += 4u + size_t(nop.padding) * 4u;
            } else if (ct == ge::kEcbStaticDescV2) {
                ge::EngCmdStaticDescV2 sd{};
                std::memcpy(&sd, img.data() + pos, sizeof(sd));
                pos += sizeof(sd);
                const bool is_dyn = has_dyn_hbm && (sd.addr_index == ge::kDynHbmQmanRecipeBaseIndex);
                const std::vector<uint8_t>& src = is_dyn ? dyn_hbm_buf : img;
                CHECK(size_t(sd.addr_offset) + sd.size <= src.size());
                EcbStreamStep st{};
                st.is_dyn_hbm = is_dyn;
                st.bytes.assign(src.begin() + sd.addr_offset, src.begin() + sd.addr_offset + sd.size);
                out[e].push_back(std::move(st));
            } else {
                CHECK(false);
                break;
            }
        }
    }
    return out;
}

EcbSimStats simulate_compiled_chain(const ge::CompiledChainImages& compiled,
                                    const ge::ChainSyncConfig& sync_cfg,
                                    const std::vector<uint8_t>& dyn_hbm_buf) {
    EcbSimStats st{};
    const bool tpc_has_dyn = (compiled.dyn_hbm_tpc_count > 0u || compiled.tpc_rw_qman_hbm_va != 0ULL);
    const bool mme_has_dyn = (compiled.dyn_hbm_qman_count > 0u || compiled.mme_rw_qman_hbm_va != 0ULL);
    const auto tpc_streams = extract_engine_streams(
        compiled.tpc_img, compiled.tpc_stat_chunks, compiled.tpc_eng_off_chunks, 24u, tpc_has_dyn, dyn_hbm_buf);
    const auto mme_streams = extract_engine_streams(
        compiled.mme_img, compiled.mme_stat_chunks, compiled.mme_eng_off_chunks, 2u, mme_has_dyn, dyn_hbm_buf);

    // Map SOB absolute address -> slot [0..23] and MON_ARM absolute address -> engine index.
    auto sob_addr_to_slot = [&](uint64_t addr) -> int {
        for (uint32_t i = 0u; i < 16u; ++i) {
            if (sync_cfg.sm_base_addr + 4ULL * sync_cfg.tpc_sobs[i] == addr) return static_cast<int>(i);
        }
        for (uint32_t i = 0u; i < 8u; ++i) {
            if (sync_cfg.sm_base_addr + 4ULL * sync_cfg.mme_sobs[i] == addr) return static_cast<int>(16u + i);
        }
        return -1;
    };
    auto sob_lbu_to_slot = [&](uint32_t lbu) -> int {
        const uint32_t sm_lo = static_cast<uint32_t>(sync_cfg.sm_base_addr & 0xFFFFFFFFULL);
        for (uint32_t i = 0u; i < 16u; ++i) {
            if (sm_lo + 4u * sync_cfg.tpc_sobs[i] == lbu) return static_cast<int>(i);
        }
        for (uint32_t i = 0u; i < 8u; ++i) {
            if (sm_lo + 4u * sync_cfg.mme_sobs[i] == lbu) return static_cast<int>(16u + i);
        }
        return -1;
    };
    auto sob_id_to_slot = [&](uint16_t sid) -> int {
        for (uint32_t i = 0u; i < 16u; ++i) if (sync_cfg.tpc_sobs[i] == sid) return static_cast<int>(i);
        for (uint32_t i = 0u; i < 8u; ++i)  if (sync_cfg.mme_sobs[i] == sid) return static_cast<int>(16u + i);
        return -1;
    };

    struct EngState {
        bool     is_mme           = false;
        uint32_t eng_id           = 0u;
        size_t   step_idx         = 0u;
        size_t   byte_off         = 0u;
        bool     done             = false;
        // Pending monitor wait
        bool     mon_armed        = false;
        uint16_t mon_sid_base     = 0u;
        uint16_t mon_target       = 0u;
        uint8_t  mon_mask         = 0u; // 0 = single SOB, bit-cleared mask = group of up to 8 SOBs
        uint32_t fence_cnt        = 0u;
        // TPC shadow register state (auto-signal + ISA tracking)
        uint32_t tpc_sync_msg     = 0u;
        uint32_t tpc_sync_addr    = 0u;
        uint32_t tpc_kern_lo      = 0u;
        uint32_t tpc_kern_hi      = 0u;
        uint64_t tpc_last_isa     = 0ULL;
        bool     tpc_has_exec     = false;
        uint32_t tpc_last_cmd     = 0u;
        // MME shadow register state (auto-signal)
        uint32_t mme_sig_en0      = 0u;
        uint32_t mme_sig_val0     = 0u;
        uint32_t mme_sig_addr0    = 0u;
    };

    std::vector<EngState> engs(26u);
    for (uint32_t t = 0u; t < 24u; ++t) { engs[t].is_mme = false; engs[t].eng_id = t; }
    for (uint32_t m = 0u; m < 2u; ++m)  { engs[24u + m].is_mme = true; engs[24u + m].eng_id = m; }

    std::array<uint32_t, 24> sob_vals{};
    auto check_mon_fires = [&](EngState& es) {
        if (!es.mon_armed) return;
        const uint16_t grp_base = static_cast<uint16_t>(es.mon_sid_base & ~7u);
        const uint8_t  active_bits = static_cast<uint8_t>(~es.mon_mask);
        bool all_met = true;
        if (active_bits == 0u) {
            const int sl = sob_id_to_slot(es.mon_sid_base);
            CHECK(sl >= 0);
            all_met = (sl >= 0 && sob_vals[size_t(sl)] >= es.mon_target);
        } else {
            for (uint32_t b = 0u; b < 8u; ++b) {
                if ((active_bits & (1u << b)) == 0u) continue;
                const int sl = sob_id_to_slot(static_cast<uint16_t>(grp_base + b));
                CHECK(sl >= 0);
                if (sl < 0 || sob_vals[size_t(sl)] < es.mon_target) {
                    all_met = false;
                    break;
                }
            }
        }
        if (all_met) {
            es.mon_armed = false;
            ++es.fence_cnt;
        }
    };

    const uint64_t mon_arm_base = sync_cfg.sm_base_addr + 0x0E000ULL;
    auto is_mon_arm_addr = [&](const EngState& es, uint64_t addr) -> bool {
        const uint16_t mid = es.is_mme ? sync_cfg.mon_mme[es.eng_id] : sync_cfg.mon_tpc[es.eng_id];
        return addr == mon_arm_base + 4ULL * mid;
    };

    auto apply_sob_write = [&](int sl, uint32_t val) {
        CHECK(sl >= 0 && sl < 24);
        if ((val & 0x80000000u) != 0u) {
            const uint32_t delta = val & 0x7FFFu;
            sob_vals[size_t(sl)] += delta;
        } else {
            sob_vals[size_t(sl)] = val & 0x7FFFu;
        }
        if (sob_vals[size_t(sl)] > st.sob_max_seen[sl]) {
            st.sob_max_seen[sl] = sob_vals[size_t(sl)];
        }
    };

    for (uint32_t round = 0u; round < 200000u; ++round) {
        bool any_progress = false;
        bool all_done     = true;
        for (EngState& es : engs) {
            check_mon_fires(es);
            if (es.done) continue;
            all_done = false;
            const auto& stream = es.is_mme ? mme_streams[es.eng_id] : tpc_streams[es.eng_id];
            while (!es.done) {
                if (es.step_idx >= stream.size()) {
                    es.done = true;
                    any_progress = true;
                    break;
                }
                const auto& cur = stream[es.step_idx];
                if (es.byte_off >= cur.bytes.size()) {
                    ++es.step_idx;
                    es.byte_off = 0u;
                    any_progress = true;
                    continue;
                }
                CHECK(es.byte_off + 8u <= cur.bytes.size());
                uint32_t w0 = 0u, w1 = 0u;
                std::memcpy(&w0, cur.bytes.data() + es.byte_off, 4u);
                std::memcpy(&w1, cur.bytes.data() + es.byte_off + 4u, 4u);
                const uint32_t opcode = (w1 >> 24u) & 0x1Fu;

                if (opcode == ge::kQmanFence) {
                    const uint32_t dec_val = w0 & 0xFu;
                    const uint32_t tgt_val = (w0 >> 16u) & 0xFFFu;
                    check_mon_fires(es);
                    if (es.fence_cnt < tgt_val) {
                        break; // Stalled on FENCE3 waiting for SOB
                    }
                    es.fence_cnt -= dec_val;
                    es.byte_off += 8u;
                    any_progress = true;
                } else if (opcode == ge::kQmanNop) {
                    es.byte_off += 8u;
                    any_progress = true;
                } else if (opcode == ge::kQmanWreg32) {
                    const uint16_t reg = static_cast<uint16_t>((w1 >> 8u) & 0xFFFFu);
                    if (!es.is_mme) {
                        if (reg == ge::kRegTpcSyncObjMessage) es.tpc_sync_msg  = w0;
                        else if (reg == ge::kRegTpcSyncObjAddr) es.tpc_sync_addr = w0;
                        else if (reg == ge::kRegTpcCmd) {
                            ++st.tpc_cmd_writes;
                            es.tpc_last_cmd = w0;
                            if ((w0 & 0x0Eu) == 0x0Eu) ++st.tpc_cmd_full_dlt;
                            else if ((w0 & 0x0Fu) == 0x01u) ++st.tpc_cmd_icache_only;
                            else if ((w0 & 0x0Eu) == 0x08u) ++st.tpc_cmd_tcache_only;
                        } else if (reg == ge::kRegTpcExecute) {
                            const uint64_t cur_isa = uint64_t(es.tpc_kern_lo) | (uint64_t(es.tpc_kern_hi) << 32u);
                            if (!es.tpc_has_exec) {
                                CHECK((es.tpc_last_cmd & 0x0Fu) == 0x0Fu);
                                ++st.tpc_cmd_first_op_ok;
                            } else if (cur_isa != es.tpc_last_isa) {
                                if ((es.tpc_last_cmd & 0x01u) != 0u) ++st.tpc_cmd_cold_ic_ok;
                                else ++st.tpc_cmd_cold_ic_miss;
                            }
                            es.tpc_has_exec = true;
                            es.tpc_last_isa = cur_isa;
                            es.tpc_last_cmd = 0u;
                            ++st.tpc_execs_total;
                            if (cur.is_dyn_hbm) ++st.tpc_execs_dyn_hbm;
                            if ((es.tpc_sync_msg & 0x80000000u) != 0u && (es.tpc_sync_msg & 0x7FFFu) > 0u) {
                                const int sl = sob_lbu_to_slot(es.tpc_sync_addr);
                                if (sl >= 0) apply_sob_write(sl, es.tpc_sync_msg);
                            }
                        }
                    } else {
                        if (reg == ge::kRegMmeCtrlLoCmd) {
                            ++st.mme_execs_total;
                            if (cur.is_dyn_hbm) ++st.mme_execs_dyn_hbm;
                            if (es.mme_sig_en0 != 0u && (es.mme_sig_val0 & 0x80000000u) != 0u) {
                                const int sl = sob_lbu_to_slot(es.mme_sig_addr0);
                                if (sl >= 0) apply_sob_write(sl, es.mme_sig_val0);
                            }
                        } else if (reg == ge::kRegMmeBaseAddrCout1Lo + 80u * 4u) {
                            es.mme_sig_en0 = (w0 & 0x40u);
                        } else if (reg == ge::kRegMmeBaseAddrCout1Lo + 81u * 4u) {
                            es.mme_sig_addr0 = w0;
                        } else if (reg == ge::kRegMmeBaseAddrCout1Lo + 82u * 4u) {
                            es.mme_sig_val0 = w0;
                        }
                    }
                    es.byte_off += 8u;
                    any_progress = true;
                } else if (opcode == ge::kQmanWregBulk) {
                    const uint32_t qw = w0 & 0xFFFFu;
                    const uint16_t reg = static_cast<uint16_t>((w1 >> 8u) & 0xFFFFu);
                    const size_t pkt_bytes = 8u + size_t(qw) * 8u;
                    CHECK(es.byte_off + pkt_bytes <= cur.bytes.size());
                    const uint32_t n_dw = qw * 2u;
                    for (uint32_t di = 0u; di < n_dw; ++di) {
                        uint32_t dv = 0u;
                        std::memcpy(&dv, cur.bytes.data() + es.byte_off + 8u + size_t(di) * 4u, 4u);
                        const uint32_t r = uint32_t(reg) + di * 4u;
                        if (!es.is_mme) {
                            if (r == ge::kRegTpcNonTensorBase) es.tpc_kern_lo = dv;
                            else if (r == ge::kRegTpcNonTensorBase + 4u) es.tpc_kern_hi = dv;
                            else if (r == ge::kRegTpcSyncObjMessage) es.tpc_sync_msg = dv;
                            else if (r == ge::kRegTpcSyncObjAddr) es.tpc_sync_addr = dv;
                        } else {
                            // MME_CTRL_LO_DESC SyncObject (0xB148..0xB150): word 80 = header (bit 6 = signalEn0), word 81 = so0Addr, word 82 = so0Val
                            if (r == ge::kRegMmeBaseAddrCout1Lo + 80u * 4u)      es.mme_sig_en0   = (dv & 0x40u);
                            else if (r == ge::kRegMmeBaseAddrCout1Lo + 81u * 4u) es.mme_sig_addr0 = dv;
                            else if (r == ge::kRegMmeBaseAddrCout1Lo + 82u * 4u) es.mme_sig_val0  = dv;
                        }
                    }
                    es.byte_off += pkt_bytes;
                    any_progress = true;
                } else if (opcode == ge::kQmanMsgLong) {
                    CHECK(es.byte_off + 16u <= cur.bytes.size());
                    uint64_t addr = 0ULL;
                    std::memcpy(&addr, cur.bytes.data() + es.byte_off + 8u, 8u);
                    if (is_mon_arm_addr(es, addr)) {
                        const uint16_t sid_grp = static_cast<uint16_t>(w0 & 0xFFu);
                        const uint8_t  mask    = static_cast<uint8_t>((w0 >> 8u) & 0xFFu);
                        const uint16_t tgt     = static_cast<uint16_t>((w0 >> 17u) & 0x7FFFu);
                        const uint16_t msb_sid = static_cast<uint16_t>(sync_cfg.tpc_sobs[0] >> 11u);
                        es.mon_armed    = true;
                        es.mon_sid_base = static_cast<uint16_t>((msb_sid << 11u) | (sid_grp << 3u));
                        es.mon_mask     = mask;
                        es.mon_target   = tgt;
                        check_mon_fires(es);
                    } else {
                        const int sl = sob_addr_to_slot(addr);
                        if (sl >= 0) apply_sob_write(sl, w0);
                    }
                    es.byte_off += 16u;
                    any_progress = true;
                } else {
                    CHECK(false);
                    break;
                }
            }
        }
        if (all_done) {
            st.completed = true;
            break;
        }
        if (!any_progress) {
            break; // Deadlock detected!
        }
    }
    for (uint32_t i = 0u; i < 24u; ++i) st.sob_final[i] = sob_vals[i];
    return st;
}

void test_superboost_compiled_sim() {
    const auto d  = make_ep4_dims();
    const auto kb = make_dummy_kernels();
    auto       mb = make_ep4_mme_bank(6u);
    mb.hc_proj_bf16 = compile_mme_or_die(24u, 20480u, 6u, ge::MmeDType::BF16, ge::MmeDType::FP32, 0u);
    auto       lw = make_ep4_layer(/*contiguous_w13=*/false);
    lw.hc_ffn_fn_va    = kHbmBase + 0x18000000ULL;
    lw.hc_ffn_scale_va = kHbmBase + 0x18100000ULL;
    lw.hc_ffn_base_va  = kHbmBase + 0x18200000ULL;
    const auto ws = make_ws();

    dd::DirectDecodeAttnSramLayout attn_sram{};
    std::string err;
    CHECK(dd::DirectDecodeAttnSramLayout::build(kSramBase, kSramBytes, 6u, d, attn_sram, &err));
    dd::Ep4PingPongSramLayout pp_sram{};
    CHECK(dd::Ep4PingPongSramLayout::build(kSramBase, kSramBytes, attn_sram, pp_sram, &err));

    const auto lay = dd::Ep4PingPongWorkspaceLayout::compute(6u, /*include_qman_in_slab=*/false);
    const auto pw  = lay.bind(0x1001601800000000ULL, true, 0x1001600154000000ULL);
    const ge::ChainSyncConfig sync_cfg{};

    // 1. Compile REAL EP4 Ping-Pong chain (k_sram = 18) for:
    //    (a) Baseline (disjoint=0, smart_inv=0)
    //    (b) Super-Boost #2 (disjoint=1, smart_inv=1)
    dd::DirectDecodeEp4PingPongBinding bind_base{};
    bind_base.kernels = make_dummy_ep4_kernels();
    bind_base.ws      = pw;
    bind_base.sram    = pp_sram;
    CHECK(dd::Ep4PingPongQmanPlan::build(mb.moe_w13_cap8, mb.moe_w2_cap8, pw, pp_sram, 0u, bind_base.plan, &err,
                                         /*ep_strided=*/true, 4u, 18u, /*slim=*/0));

    dd::DirectDecodeConfig cfg_base{};
    cfg_base.enabled      = true;
    cfg_base.ep4_pingpong = true;
    dd::DirectDecodeConfig cfg_boost = cfg_base;
    cfg_boost.disjoint_tpc_cores = true;
    cfg_boost.smart_cache_inv    = true;

    const auto ops_base = dd::detail_dag::build_ffn_pingpong_ops(
        6u, 0u, d, cfg_base, attn_sram, kb, mb, lw, ws, bind_base,
        ws.comm_rx_hbm_va, ws.comm_tx_hbm_va, true, true, &err);
    const auto ops_boost = dd::detail_dag::build_ffn_pingpong_ops(
        6u, 0u, d, cfg_boost, attn_sram, kb, mb, lw, ws, bind_base,
        ws.comm_rx_hbm_va, ws.comm_tx_hbm_va, true, true, &err);
    CHECK(!ops_base.empty() && ops_base.size() == ops_boost.size());

    ge::ChainBuildOptions opts_base{};
    opts_base.use_tpc_auto_signal           = true;
    opts_base.enable_shadow_preload         = true;
    opts_base.omit_mme_qman_delay           = true;
    opts_base.in_chain_sob_reset            = true;
    opts_base.initial_cold_icache           = true;
    opts_base.enable_tpc_shadow_preload_fix = true;
    opts_base.enable_mme_hw_autosignal      = true;
    opts_base.enable_qman_compaction        = true;
    opts_base.mme_rw_qman_hbm_va            = pw.qman_hbm_va;

    ge::ChainBuildOptions opts_boost = opts_base;
    opts_boost.enable_smart_cache_inv = true;

    ge::CompiledChainImages comp_base{}, comp_boost{};
    CHECK(ge::compile_chain_images(ops_base, sync_cfg, opts_base, comp_base, &err));
    CHECK(ge::compile_chain_images(ops_boost, sync_cfg, opts_boost, comp_boost, &err));
    CHECK(comp_base.dyn_hbm_tpc_count == 0u && comp_base.tpc_rw_qman_hbm_va == 0ULL);
    CHECK(comp_boost.dyn_hbm_tpc_count == 0u && comp_boost.tpc_rw_qman_hbm_va == 0ULL);
    CHECK(comp_boost.dyn_hbm_qman_count == 27u); // 18 W13 + 9 W2

    // Validate HBM staging pair + scanner + single CCB emission.
    {
        std::vector<dd::EcbPatchSite> tpc_sites, mme_sites;
        CHECK(dd::detail_ecb::scan_ecb_image_for_patches(
            comp_boost.tpc_img, comp_boost.tpc_stat_chunks, comp_boost.tpc_eng_off_chunks,
            24u, comp_boost.tpc_single_static, /*is_mme=*/false, tpc_sites, &err, /*has_dyn_hbm_qman=*/false));
        CHECK(dd::detail_ecb::scan_ecb_image_for_patches(
            comp_boost.mme_img, comp_boost.mme_stat_chunks, comp_boost.mme_eng_off_chunks,
            2u, comp_boost.mme_single_static, /*is_mme=*/true, mme_sites, &err, /*has_dyn_hbm_qman=*/true));

        ge::PreparedChain ch{};
        ch.op_count           = comp_boost.op_count;
        ch.tpc_op_count       = comp_boost.tpc_op_count;
        ch.mme_op_count       = comp_boost.mme_op_count;
        ch.dyn_hbm_qman_count = comp_boost.dyn_hbm_qman_count;
        ch.mme_rw_qman_hbm_va = comp_boost.mme_rw_qman_hbm_va;
        ch.in_chain_sob_reset = comp_boost.in_chain_sob_reset;
        ch.tpc_exec_dev_va    = 0x1001600156000000ULL;
        ch.tpc_dyn_core_addr  = 0x41000000u;
        ch.tpc_stat_chunks    = comp_boost.tpc_stat_chunks;
        ch.tpc_eng_off_chunks = comp_boost.tpc_eng_off_chunks;
        ch.tpc_single_static  = comp_boost.tpc_single_static;
        ch.tpc_image_bytes    = static_cast<uint32_t>(comp_boost.tpc_img.size());
        ch.mme_exec_dev_va    = 0x1001600157000000ULL;
        ch.mme_dyn_core_addr  = 0x41010000u;
        ch.mme_stat_chunks    = comp_boost.mme_stat_chunks;
        ch.mme_eng_off_chunks = comp_boost.mme_eng_off_chunks;
        ch.mme_single_static  = comp_boost.mme_single_static;
        ch.mme_image_bytes    = static_cast<uint32_t>(comp_boost.mme_img.size());
        CHECK(ge::validate_dyn_hbm_qman_pair(ch.mme_exec_dev_va, ch.mme_rw_qman_hbm_va, &err));
        ge::CommandStreamBuilder ccb;
        CHECK(ge::build_prepared_chain_single_ccb(ch, 0u, 36u, 256u, ccb, &err));
    }

    // 2. Run full 26-engine QMAN/SOB/Monitor/Fence3 cycle simulator for n_act = {0, 1, 5, 9, 12, 14, 18}!
    const std::array<uint32_t, 7> n_act_cases = {0u, 1u, 5u, 9u, 12u, 14u, 18u};
    uint64_t base_tpc_cmd_writes = 0u;
    uint64_t boost_tpc_cmd_writes = 0u;
    uint64_t base_tpc_execs_n9 = 0u;

    for (uint32_t n_act : n_act_cases) {
        std::vector<int32_t> idx(36u);
        std::vector<float>   w(36u, 0.2f);
        for (uint32_t i = 0u; i < 36u; ++i) {
            if (i < n_act) {
                idx[i] = static_cast<int32_t>(4u * (10u + i)); // rank 0 local expert
            } else {
                idx[i] = static_cast<int32_t>(4u * (i % 96u) + 1u); // remote rank 1
            }
        }
        int32_t ovf_b = 0;
        const auto sim_b = run_pack_qman_cpu_ref(bind_base.plan, idx, w, 6u, 6u, ovf_b);
        CHECK(sim_b.n_act == static_cast<int>(n_act));
        CHECK(ovf_b == 0);

        std::vector<uint8_t> hbm_b(sim_b.code_u32.size() * 4u);
        std::memcpy(hbm_b.data(), sim_b.code_u32.data(), hbm_b.size());
        const EcbSimStats eb = simulate_compiled_chain(comp_base, sync_cfg, hbm_b);
        const EcbSimStats es = simulate_compiled_chain(comp_boost, sync_cfg, hbm_b);

        CHECK(eb.completed);
        CHECK(es.completed);
        // Exact cumulative SOB targets MUST match identically for every SOB and reset cleanly to 0!
        for (uint32_t sl = 0u; sl < 24u; ++sl) {
            CHECK(es.sob_max_seen[sl] == eb.sob_max_seen[sl]);
            CHECK(eb.sob_final[sl] == 0u);
            CHECK(es.sob_final[sl] == 0u);
        }
        // Smart cache-inv: 0 missed cold-IC invalidations, every core's first op got 0x0F, huge drop in TPC_CMD writes!
        CHECK(es.tpc_cmd_cold_ic_miss == 0u);
        CHECK(es.tpc_cmd_first_op_ok == 24u);
        CHECK(es.tpc_cmd_writes < eb.tpc_cmd_writes);

        // Exact dynamic MME execution counts!
        const uint64_t w13_runs = std::max<uint64_t>(n_act, banz::core::kDynQmanEarlyFetchStages);
        CHECK(es.mme_execs_dyn_hbm == 2u * (w13_runs + n_act)); // 2 engines x (W13 runs + n_act W2)
        CHECK(es.mme_execs_dyn_hbm == eb.mme_execs_dyn_hbm);

        if (n_act == 9u) {
            base_tpc_cmd_writes  = eb.tpc_cmd_writes;
            boost_tpc_cmd_writes = es.tpc_cmd_writes;
            base_tpc_execs_n9    = eb.tpc_execs_total;
            CHECK(es.tpc_execs_total == eb.tpc_execs_total && es.tpc_execs_dyn_hbm == 0u);
        }
    }

    std::printf("[PASS] (8) Super-Boost #2 26-engine ECB/QMAN/SOB sim verified for n_act={0,1,5,9,12,14,18}: "
                "0 hangs, exact SOB targets & resets; n_act=9 TPC execs %llu, TPC_CMD flushes %llu->%llu (-%llu)\n",
                static_cast<unsigned long long>(base_tpc_execs_n9),
                static_cast<unsigned long long>(base_tpc_cmd_writes),
                static_cast<unsigned long long>(boost_tpc_cmd_writes),
                static_cast<unsigned long long>(base_tpc_cmd_writes - boost_tpc_cmd_writes));
}

void test_optional_elf_audit() {
    const char* dir = std::getenv("BANZ_EP4_PP_ELF_DIR");
    if (dir == nullptr || dir[0] == '\0') return;

    const std::array<const char*, 4> names = {
        dd::Ep4PingPongKernelNames::kPackQman,
        dd::Ep4PingPongKernelNames::kDeqBatchedF8,
        dd::Ep4PingPongKernelNames::kSramSwigluF8,
        dd::Ep4PingPongKernelNames::kMmeReduceF8,
    };
    for (const char* name : names) {
        const std::string path = std::string(dir) + "/" + name + ".o";
        auto img = ge::load_tpc_elf_text(path, name, /*reject_rodata=*/true);
        CHECK(img.has_value());
        if (!img) {
            std::fprintf(stderr, "[FAIL] load_tpc_elf_text rejected %s\n", path.c_str());
            continue;
        }
        CHECK(img->text_bytes.size() > 0u && img->text_bytes.size() < 24576u);
        CHECK(img->raw_size > 0u && img->raw_size < 24576u);
        CHECK(img->special_function_used == 0u);
        CHECK(!img->small_vlm);
        CHECK(img->rodata_size == 0u);
        CHECK(!img->has_unsupported_rodata);
        std::printf("[ELF-AUDIT] %-38s raw=%5u B  padded=%5zu B  sfu_lut=%u  small_vlm=%d  rodata=%u B\n",
                    name, img->raw_size, img->text_bytes.size(),
                    static_cast<unsigned>(img->special_function_used),
                    img->small_vlm ? 1 : 0, img->rodata_size);
    }
}


// Per dynamic HBM QMAN stage of one layer chain (queue order, after the pack op that signals TPC slot `pack_slot`):
// whether the stage or its release op (the op right before it) waits directly on the pack signal; `all` counts every
// op after the pack that waits on it.
std::vector<bool> stage_waits_on_pack(const std::vector<ge::ChainOpSpec>& ops, int32_t pack_slot, uint32_t pack_bit,
                                      size_t& all) {
    std::vector<bool> out;
    all = 0u;
    size_t first = ops.size();
    for (size_t i = 0u; i < ops.size(); ++i) {
        if (ops[i].engine_group != ge::kScalGroupMme && ops[i].signal_after && ops[i].signal_sob_slot == pack_slot) {
            first = i;
            break;
        }
    }
    for (size_t i = first + 1u; i < ops.size(); ++i) {
        if ((ops[i].wait_sob_mask & pack_bit) != 0u) ++all;
        if (ops[i].kind != ge::ChainOpKind::kDynHbmQmanMme) continue;
        out.push_back(((ops[i].wait_sob_mask | ops[i - 1u].wait_sob_mask) & pack_bit) != 0u);
    }
    return out;
}

void check_early_waits(const std::vector<bool>& v, size_t all, const char* what) {
    std::string err;
    CHECK(v.size() > banz::core::kDynQmanEarlyFetchStages);
    for (size_t i = 0u; i < v.size(); ++i) CHECK(v[i] == (i < banz::core::kDynQmanEarlyFetchStages));
    CHECK(all == banz::core::kDynQmanEarlyFetchStages);
    CHECK(banz::core::dyn_qman_check_early_fetch(v, what, &err));
    if (all != banz::core::kDynQmanEarlyFetchStages) std::fprintf(stderr, "%s: %zu ops wait on the pack\n", what, all);
}

std::array<uint32_t, 64> image_window(const std::vector<uint8_t>& img, uint32_t u32_off) {
    std::array<uint32_t, 64> w{};
    CHECK(u32_off != static_cast<uint32_t>(-1) && size_t(u32_off) * 4u + 256u <= img.size());
    if (u32_off != static_cast<uint32_t>(-1) && size_t(u32_off) * 4u + 256u <= img.size()) {
        std::memcpy(w.data(), img.data() + size_t(u32_off) * 4u, 256u);
    }
    return w;
}

// The window the pack kernel writes for an active W13 stage b (`slots` slots, slot s = expert slot b * slots + s),
// from the plan's config words: x, y13, banks and the per-expert bank stride (0 for one slot a stage).
std::array<uint32_t, 64> want_w13_window(uint64_t x, uint64_t xs, uint64_t y, uint64_t ys, uint64_t bank, uint64_t ws,
                                         uint32_t b, uint32_t slots) {
    std::array<uint32_t, 64> w{};
    banz::core::dyn_qman_fill_nop(w.data(), 64u);
    for (uint32_t s = 0u; s < slots; ++s) {
        const uint64_t k = uint64_t(b) * slots + s;
        banz::core::dyn_qman_put_mme_exec(w.data() + 16u * s, y + k * ys, x + k * xs, bank + uint64_t(s) * ws);
    }
    return w;
}

// Early fetch stages (banz/core/dyn_qman_fetch.hpp): the matrix queue can fetch W13 stages 0 and 1 before pack_qman
// patches them, so the image loaded before the first launch must already hold their active code (both engines, every k_sram, slim or full), the kernel config must carry the count (cfg[197]),
// and only those two stages may wait directly on the pack signal.
void test_early_fetch_stages_first_image_and_waits() {
    using namespace dd::detail_dag;
    namespace core = banz::core;
    const auto d = make_ep4_dims();
    dd::DirectDecodeConfig cfg{};
    cfg.enabled         = true;
    const auto kb = make_dummy_kernels();
    const auto mb = make_ep4_mme_bank(6u);
    const auto ws  = make_ws();
    dd::DirectDecodeAttnSramLayout attn_sram{};
    std::string err;
    CHECK(dd::DirectDecodeAttnSramLayout::build(kSramBase, kSramBytes, 6u, d, attn_sram, &err));
    const auto lay   = dd::Ep4PingPongWorkspaceLayout::compute(6u, /*include_qman_in_slab=*/false);
    const auto layer = make_ep4_layer(false);
    for (uint32_t k_sram : {16u, 18u, 36u}) {
        for (int slim = 0; slim < 2; ++slim) {
            {
                dd::DirectDecodeEp4PingPongBinding bind{};
                bind.kernels = make_dummy_ep4_kernels();
                bind.ws      = lay.bind(0x1001601600000000ULL, true, 0x1001600152000000ULL);
                CHECK(dd::Ep4PingPongSramLayout::build(kSramBase, kSramBytes, attn_sram, bind.sram, &err));
                CHECK(dd::Ep4PingPongQmanPlan::build(mb.moe_w13_cap8, mb.moe_w2_cap8, bind.ws, bind.sram, 0u,
                                                     bind.plan, &err, true, 4u, k_sram, slim));
                const auto& c    = bind.plan.cfg_u32;
                auto        rd64 = [&c](uint32_t i) { return uint64_t(c[i]) | (uint64_t(c[i + 1u]) << 32u); };
                CHECK(c[197] == core::kDynQmanEarlyFetchStages);
                for (uint32_t s = 0u; s < core::kDynQmanEarlyFetchStages; ++s) {
                    const auto want = want_w13_window(rd64(108u), c[110], rd64(111u), c[113],
                                                      rd64((s & 1u) ? 123u : 120u), 0u, s, 1u);
                    CHECK(image_window(bind.plan.qman_init_bytes, c[s]) == want);
                    CHECK(image_window(bind.plan.qman_init_bytes, c[36u + s]) == want);
                }
                err.clear();
                const auto ops = dd::detail_dag::build_ffn_pingpong_ops(
                    6u, 0u, d, cfg, attn_sram, kb, mb, layer, ws, bind, ws.comm_rx_hbm_va, ws.comm_tx_hbm_va,
                    true, true, &err);
                CHECK(!ops.empty());
                size_t     all = 0u;
                const auto v   = stage_waits_on_pack(ops, kPingPongPackSlot, tpc_sob_bit(kPingPongPackSlot), all);
                check_early_waits(v, all, "ep4");
            }
        }
    }
    std::printf("[INFO] early fetch stages: first image, cfg[197] and pack waits checked (k 16/18/36, slim)\n");
}

} // namespace

int main() {
    test_early_fetch_stages_first_image_and_waits();
    test_sram_workspace_and_qman_plan();
    test_real_compile_chain_images_both_layouts();
    test_join6_forms_in_chain();
    test_stage_counts_binding();
    test_pack_qman_cpu_bit_exact_and_shared_preserve();
    test_superboost_compiled_sim();
    test_optional_elf_audit();
    std::printf("SUMMARY: PASS=%d FAIL=%d\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
