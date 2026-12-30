// SPDX-License-Identifier: Apache-2.0
#pragma once
// What a direct decode step runs with: kernels, matrix templates, a layer's weights and the step's HBM buffers.

#include "banz/core/attention/kv_group_keys.hpp"
#include "banz/core/direct/dims.hpp"
#include "banz/hw_direct_scal.hpp"
#include <array>
#include <cstddef>
#include <cstdint>

namespace banz::core::direct {

struct DirectDecodeKernelEntry {
    uint64_t hbm_va    = 0ULL;
    uint64_t code_hash = 0ULL;
    bool     small_vlm = false;
    int32_t  join_mode = -1;  // >= 0: a form of a joined program, launched with this mode word as SRF 0
                              // (core/experts/join6_plan.hpp); -1: a kernel of its own
    bool     valid() const noexcept { return hbm_va != 0ULL; }
};

// Tail pruning of a row's expert picks inside the router's launch: the trailing picks go (id -1, weight 0) once the ones
// before them hold `cumprob` of the row's weight, never below `min_topk` picks. The fused router takes both as two more
// values behind the plain router's five; every reader of the picks skips a negative id.
struct RouterTailPrune {
    float    cumprob  = 0.0f;  // 0: off, the plain router
    uint32_t min_topk = 4u;
    bool     on() const noexcept { return cumprob > 0.0f; }
};

struct DirectDecodeKernelBank {
    // 6 fused <32 KiB decode ELFs
    DirectDecodeKernelEntry hc_fused_fp8;      // hc_fused_fp8 (10T, 5 SRF)
    DirectDecodeKernelEntry attn_glue_bf16;    // attn_glue_bf16 (13T, 4 SRF)
    DirectDecodeKernelEntry dq_pcie_send_bf16; // dq_pcie_send_bf16 (8T, 5 SRF; M0=PCIe send, M1=Softmax)
    DirectDecodeKernelEntry mla_pv_oq_bf16;    // mla_pv_oq_bf16 (9T, 2 SRF)
    DirectDecodeKernelEntry route_rmw_i32;     // route_rmw_i32 (8T, 6 SRF)
    DirectDecodeKernelEntry rmw_2op_f8;        // rmw_2op_f8 (15T, 7 SRF; M0/M1/M2)
    // 4 resident core ELFs
    DirectDecodeKernelEntry bf16_to_f8_row;    // bf16_to_f8_row (4T, 3 SRF; M1 grouped rescale, M3 quant)
    DirectDecodeKernelEntry hc_sinkhorn_f32;   // mhc_sinkhorn_f32 (7T, 5 SRF)
    DirectDecodeKernelEntry shared_mid_f8;     // shared_mid_f8 (5T, 4 SRF)
    DirectDecodeKernelEntry router_f32;        // router_f32 (6T, 5 SRF)
    // 4 optional auxiliary ELFs (KV-source compression, Engram & live paged-attention O-quant)
    DirectDecodeKernelEntry csa_pool_f32;      // csa_pool_f32 (7T, 1 SRF)
    DirectDecodeKernelEntry kv_write_bf16;     // kv_write_bf16 (5T, 2 SRF)
    DirectDecodeKernelEntry engram_gate_bf16;  // engram_gate_bf16 (5T, 4 SRF)
    DirectDecodeKernelEntry kv_prep_fused_bf16;// kv_prep_fused_bf16 (7T, 4 SRF; Mode 1/3 O-inv-rope+quant)
    // Optional: the StepExecutor's collapse + RMSNorm + per-32 act_quant kernel (5T or 13T, 2 SRF)
    DirectDecodeKernelEntry hc_norm_q32;            // hc_norm_q32_bf16
    // Optional: batched MME paged-attention ELFs (batched matrix attention)
    DirectDecodeKernelEntry kv_gather_bf16;         // kv_gather_kernel (5T, 2 SRF in mode 0)
    DirectDecodeKernelEntry mme_dsa_softmax_bf16;   // banz_mme_dsa_softmax_bf16 (4T, 9 SRF)
    DirectDecodeKernelEntry mme_prefill_flash_sink; // banz_mme_prefill_flash_sink_bf16 (8T, 13 SRF)
    DirectDecodeKernelEntry dd_kv_keylist;          // dd_kv_keylist (7T, 8 SRF; on-device key list)
    // Optional fused adjacent-serial TPC kernels (fused_tpc_ops)
    DirectDecodeKernelEntry hc_stage_q32;           // hc_stage_q32_bf16 (10T or 11T, 3 SRF)
    DirectDecodeKernelEntry dq_sinkhorn_bf16;       // dq_sinkhorn_bf16 (11T, 7 SRF)
    // The loaded `rmw_2op_f8` ELF takes an intermediate that ends in a 64 wide tail (Mode 1 SwiGLU and the `w2`
    // unpack at 576 = 2 x 256 + 64). The session vouches for it; an ELF built before the tail must leave it false.
    bool                    rmw_inter_tail64 = false;
    uint32_t                kv_gather_vectors = 1u;   // index points a row of kv_gather_bf16 (core/attention/key_gather.hpp)
    DirectDecodeKernelEntry dd_kv_keylist_turn;     // the vector key list kernel, only while the two take turns
    RouterTailPrune         router_prune{};         // on: `router_f32` is the fused router (6T, 7 SRF) and prunes by this

    bool core_complete() const noexcept {
        return hc_fused_fp8.valid() && attn_glue_bf16.valid() && dq_pcie_send_bf16.valid() &&
               mla_pv_oq_bf16.valid() && route_rmw_i32.valid() && rmw_2op_f8.valid() &&
               bf16_to_f8_row.valid() && hc_sinkhorn_f32.valid() && shared_mid_f8.valid() &&
               router_f32.valid();
    }
    bool mme_attn_complete() const noexcept {
        return kv_gather_bf16.valid() && mme_dsa_softmax_bf16.valid() && mme_prefill_flash_sink.valid();
    }
};

// What every model's bank of matrix templates asks: is a template there.
struct MmeBankChecks {
    static bool tmpl_ready(const ::ge::MmeDescriptorTemplate& t) noexcept {
        return t.key.m > 0u && t.key.k > 0u && t.key.n > 0u &&
               (!t.descs.empty() || t.dwords[0] != 0u || t.dwords[10] != 0u);
    }
};

struct DirectDecodeMmeBank : MmeBankChecks {
    // Dense FP8_143 -> BF16 projections
    ::ge::MmeDescriptorTemplate qkv_a{};
    ::ge::MmeDescriptorTemplate q_b{};
    ::ge::MmeDescriptorTemplate o_a{};       // 2-group FP8_143 BGEMM (`attn_o_a_proj`, batch=2)
    ::ge::MmeDescriptorTemplate o_b{};
    ::ge::MmeDescriptorTemplate shared_up{};
    ::ge::MmeDescriptorTemplate shared_down{};

    // BF16 Attention & Auxiliary projections (strictly BF16)
    ::ge::MmeDescriptorTemplate o_a_bf16{};  // Optional BF16 2-group BGEMM for a model that keeps it so
    ::ge::MmeDescriptorTemplate hc_proj_bf16{};
    ::ge::MmeDescriptorTemplate router_bf16{};
    ::ge::MmeDescriptorTemplate mla_qk_w256_bf16{};
    ::ge::MmeDescriptorTemplate mla_pv_w256_bf16{};
    ::ge::MmeDescriptorTemplate mla_qk_w512_bf16{};
    ::ge::MmeDescriptorTemplate mla_pv_w512_bf16{};

    // Routed MoE FP8_143 -> BF16 (weight operand B in SRAM)
    ::ge::MmeDescriptorTemplate moe_w13_cap8{};
    ::ge::MmeDescriptorTemplate moe_w2_cap8{};
    ::ge::MmeDescriptorTemplate moe_w13_cap32{};
    ::ge::MmeDescriptorTemplate moe_w2_cap32{};

    // Optional batched MME paged-attention BGEMM templates (batched matrix attention, rows >= 24)
    uint32_t                    dd_mme_attn_keys = 0u;
    ::ge::MmeDescriptorTemplate dd_mme_attn_qk{}; // [g][16][512] x [g][keys][512] BF16 -> FP32
    ::ge::MmeDescriptorTemplate dd_mme_attn_pv{}; // [g][16][keys] x [g][keys][512] BF16 -> FP32

    bool attn_ready() const noexcept {
        return tmpl_ready(qkv_a) && tmpl_ready(q_b) && (tmpl_ready(o_a) || tmpl_ready(o_a_bf16)) &&
               tmpl_ready(o_b) && tmpl_ready(mla_qk_w256_bf16) && tmpl_ready(mla_pv_w256_bf16);
    }
    bool moe_cap8_ready() const noexcept {
        return tmpl_ready(router_bf16) && tmpl_ready(shared_up) && tmpl_ready(shared_down) &&
               tmpl_ready(moe_w13_cap8) && tmpl_ready(moe_w2_cap8);
    }
    bool moe_cap32_ready() const noexcept {
        return tmpl_ready(moe_w13_cap32) && tmpl_ready(moe_w2_cap32);
    }
    bool dd_mme_attn_ready() const noexcept {
        return dd_mme_attn_keys > 0u && tmpl_ready(dd_mme_attn_qk) && tmpl_ready(dd_mme_attn_pv);
    }
};

struct DirectDecodeLayerWeights {
    // Attention norms & dense FP8 weights (aliased directly from `DenseFp8Cache` + `WeightAddrs`)
    uint64_t attn_norm_va      = 0ULL;
    uint64_t q_norm_va         = 0ULL;
    uint64_t kv_norm_va        = 0ULL;
    uint64_t attn_sink_va      = 0ULL;
    uint64_t qkv_a_w_va        = 0ULL;
    uint64_t qkv_a_s_va        = 0ULL;
    uint64_t q_b_w_va          = 0ULL;
    uint64_t q_b_s_va          = 0ULL;
    uint64_t o_a_w_va          = 0ULL;
    uint64_t o_a_s_va          = 0ULL;
    bool     o_a_is_fp8        = true; // false => o_a_w_va is BF16 attn_o_a_proj (o_a_s_va unread)
    uint64_t o_b_w_va          = 0ULL;
    uint64_t o_b_s_va          = 0ULL;

    // mHC projection weights (BF16 `fn` from `HcMixesMmeCache`, FP32 `scale`/`base` from `WeightAddrs`)
    uint64_t hc_attn_fn_va     = 0ULL;
    uint64_t hc_attn_scale_va  = 0ULL;
    uint64_t hc_attn_base_va   = 0ULL;
    uint64_t hc_ffn_fn_va      = 0ULL;
    uint64_t hc_ffn_scale_va   = 0ULL;
    uint64_t hc_ffn_base_va    = 0ULL;

    // FFN norms, Router & Shared Expert FP8 weights
    uint64_t ffn_norm_va       = 0ULL;
    uint64_t gate_weight_va    = 0ULL;
    uint64_t gate_bias_va      = 0ULL;
    uint64_t gate_bias_vl_va   = 0ULL; // Optional VL bias (defaults to gate_bias_va when 0)
    uint64_t shared_up_w_va    = 0ULL;
    uint64_t shared_up_s_va    = 0ULL;
    uint64_t shared_down_w_va  = 0ULL;
    uint64_t shared_down_s_va  = 0ULL;

    // Local Routed FP4 SWZ-0x100 MoE weights & PoT per-channel `c_code` / `c_scale`. EP4: 96 whole experts, local
    // l is expert `world * l + expert_start_idx`, I = 2304. TP4-sharded: all 384, local l is expert l, I = 576.
    uint32_t expert_start_idx  = 0u;
    uint32_t local_n_experts   = 96u;
    bool     fp4_contiguous_w13 = true; // false => separate per-expert .bnzw VAs patched via Host-ECB
    uint32_t fp4_w13_stride    = 0u; // Byte stride between consecutive local experts in fp4_pk13_va (0 -> dense)
    uint32_t fp4_s13_stride    = 0u; // Byte stride between consecutive local experts in fp4_st13_va (0 -> dense)
    uint32_t fp4_w2_stride     = 0u; // Byte stride between consecutive local experts in fp4_pk2_va  (0 -> dense)
    uint32_t fp4_s2_stride     = 0u; // Byte stride between consecutive local experts in fp4_st2_va  (0 -> dense)
    uint64_t fp4_pk13_va       = 0ULL; // U8  [2560, 4608, E] SWZ-0x100 packed w1||w3 (contiguous mode)
    uint64_t fp4_st13_va       = 0ULL; // U8  [160,  4608, E] UE8M0 block scales (contiguous mode)
    uint64_t fp4_cc13_va       = 0ULL; // U8  [4608, E]       PoT per-channel c_code (always contiguous)
    uint64_t fp4_cs13_va       = 0ULL; // F32 [4608, E]       PoT per-channel c_scale (always contiguous)
    uint64_t fp4_pk2_va        = 0ULL; // U8  [1152, 5120, E] SWZ-0x100 packed w2 (contiguous mode)
    uint64_t fp4_st2_va        = 0ULL; // U8  [72,   5120, E] UE8M0 block scales (contiguous mode)
    uint64_t fp4_cc2_va        = 0ULL; // U8  [5120, E]       PoT per-channel c_code (always contiguous)
    uint64_t fp4_cs2_va        = 0ULL; // F32 [5120, E]       PoT per-channel c_scale (always contiguous)
    // Per-local-expert VA tables supporting arbitrary non-contiguous `.bnzw` weight layouts (0 extra HBM!).
    // Sized for up to 384 experts/rank (supports both EP4 96/rank and TP4-sharded 384/rank).
    std::array<uint64_t, 384> w1_pk_va{};
    std::array<uint64_t, 384> w1_st_va{};
    std::array<uint64_t, 384> w3_pk_va{};
    std::array<uint64_t, 384> w3_st_va{};
    std::array<uint64_t, 384> w2_pk_va{};
    std::array<uint64_t, 384> w2_st_va{};

    // KV pool default bases & ring geometry (aliased directly from `r.views.kv[li]`)
    uint32_t kv_ring             = 128u;
    uint32_t kv_slots            = 1u;
    uint32_t kv_slot_elem_stride = 0u; // dim_3_stride in BF16 elements ((pool_rows / slots) * kv_row; 0 -> ring * 512)
    uint64_t win_kv_base_va      = 0ULL;
    uint64_t comp_kv_base_va     = 0ULL;
    uint64_t comp_kv_state_va    = 0ULL;
    uint64_t comp_sc_state_va    = 0ULL;

    bool valid() const noexcept {
        const bool base_ok = attn_norm_va != 0ULL && q_norm_va != 0ULL && kv_norm_va != 0ULL &&
                             attn_sink_va != 0ULL && qkv_a_w_va != 0ULL && qkv_a_s_va != 0ULL &&
                             q_b_w_va != 0ULL && q_b_s_va != 0ULL && o_a_w_va != 0ULL &&
                             (!o_a_is_fp8 || o_a_s_va != 0ULL) &&
                             o_b_w_va != 0ULL && o_b_s_va != 0ULL && ffn_norm_va != 0ULL &&
                             gate_weight_va != 0ULL && gate_bias_va != 0ULL &&
                             shared_up_w_va != 0ULL && shared_up_s_va != 0ULL &&
                             shared_down_w_va != 0ULL && shared_down_s_va != 0ULL &&
                             fp4_cc13_va != 0ULL && fp4_cs13_va != 0ULL &&
                             fp4_cc2_va != 0ULL && fp4_cs2_va != 0ULL &&
                             win_kv_base_va != 0ULL;
        if (!base_ok) return false;
        if (fp4_contiguous_w13) {
            return fp4_pk13_va != 0ULL && fp4_st13_va != 0ULL && fp4_pk2_va != 0ULL && fp4_st2_va != 0ULL;
        }
        if (local_n_experts == 0u || local_n_experts > w1_pk_va.size()) return false;
        for (uint32_t l = 0u; l < local_n_experts; ++l) {
            if (w1_pk_va[l] == 0ULL || w1_st_va[l] == 0ULL || w3_pk_va[l] == 0ULL ||
                w3_st_va[l] == 0ULL || w2_pk_va[l] == 0ULL || w2_st_va[l] == 0ULL) {
                return false;
            }
        }
        return true;
    }
};

struct DirectDecodeWorkspaceVas {
    // Persistent per-step HBM activation & control buffers
    uint64_t x_res_va            = 0ULL; // [H, 4, R] BF16 mHC residual stream
    uint64_t hc_raw_mixes_va     = 0ULL; // [R, 24] FP32 (token-fastest mixes_t for mhc_sinkhorn_f32)
    uint64_t hc_ms_va            = 0ULL; // [R] FP32 (4-stream mean square for mhc_sinkhorn_f32)
    uint64_t pre_mix_va          = 0ULL; // [R, 4] FP32 (token-fastest pre_t)
    uint64_t attn_hc_pre_va      = 0ULL; // [R, 4] FP32
    uint64_t attn_hc_post_va     = 0ULL; // [R, 4] FP32
    uint64_t attn_hc_comb_va     = 0ULL; // [R, 16] FP32
    uint64_t ffn_hc_post_va      = 0ULL; // [R, 4] FP32
    uint64_t ffn_hc_comb_va      = 0ULL; // [R, 16] FP32
    uint64_t rope_pos_va         = 0ULL; // [R] I32
    uint64_t kv_pos_va           = 0ULL; // [R] I32 (aliases rope_pos_va when 0)
    uint64_t row_slots_va        = 0ULL; // [R] I32 (chat slot per row)
    uint64_t is_image_va         = 0ULL; // [R] I32 (optional VL flag; aliases rope_pos_va when 0)
    uint64_t rope_base_tab_va    = 0ULL; // [128, max_seq] FP32 (64cos, 64sin from views.rope)
    uint64_t rope_yarn_tab_va    = 0ULL; // [128, max_seq] FP32 (sparse YaRN from views.rope; aliases base when 0)
    uint64_t win_mask_va         = 0ULL; // [256, R] BF16 (0.0 valid, -inf masked)
    uint64_t comp_mask_r1_va     = 0ULL; // [512, R] BF16
    uint64_t comp_mask_r2_va     = 0ULL; // [512, R] BF16
    uint64_t ffn_x_fp8_va        = 0ULL; // [H, R] FP8_143
    uint64_t ffn_x_scale_va      = 0ULL; // [R] FP32
    uint64_t se_out_hbm_va       = 0ULL; // [H, R] BF16 raw shared_down output (survives RMW SRAM multiplex)
    uint64_t se_hs_hbm_va        = 0ULL; // [R] FP32 shared_down input row_scale
    uint64_t topk_idx_va         = 0ULL; // [6, R] I32
    uint64_t topk_w_va           = 0ULL; // [6, R] FP32
    uint64_t rmw_meta_cap8_va    = 0ULL; // [9, 96] I32 ([0,s]=local_eid, [1..8,s]=tok_idx)
    uint64_t rmw_w_cap8_va       = 0ULL; // [8, 96] FP32
    uint64_t rmw_meta_cap32_va   = 0ULL; // [33, 96] I32 ([0,s]=local_eid, [1..32,s]=tok_idx)
    uint64_t rmw_w_cap32_va      = 0ULL; // [32, 96] FP32
    uint64_t dev_route_meta_va   = 0ULL; // [2] I32 on-device {n_used, total_rows}, or {n_cap8, n_cap32} on 2-tier buckets
    // Route set `g`'s tables and published counts (set 0 is the only one on an EP4 pack; see `kDirectDecodeMaxRouteSets`).
    constexpr uint64_t set_meta_cap8_va(uint32_t g) const noexcept {
        return rmw_meta_cap8_va + g * dd_route_meta_table_bytes(kDirectDecodeCapSmall, kDirectDecodeMaxM8Slots);
    }
    constexpr uint64_t set_w_cap8_va(uint32_t g) const noexcept {
        return rmw_w_cap8_va + g * dd_route_w_table_bytes(kDirectDecodeCapSmall, kDirectDecodeMaxM8Slots);
    }
    constexpr uint64_t set_meta_cap32_va(uint32_t g) const noexcept {
        return rmw_meta_cap32_va + g * dd_route_meta_table_bytes(kDirectDecodeCapLarge, kDirectDecodeMaxM32Slots);
    }
    constexpr uint64_t set_w_cap32_va(uint32_t g) const noexcept {
        return rmw_w_cap32_va + g * dd_route_w_table_bytes(kDirectDecodeCapLarge, kDirectDecodeMaxM32Slots);
    }
    constexpr uint64_t set_route_counts_va(uint32_t g) const noexcept {
        return dev_route_meta_va + g * kDirectDecodeRouteSetCountBytes;
    }
    uint64_t comm_acc_f32_va     = 0ULL; // [H, R] FP32 routed MoE partial accumulator (zeroed by Mode 2)
    // HBM communication buffers for rows >= 24 (900G RoceKsobCollective)
    uint64_t comm_tx_hbm_va      = 0ULL; // [H, R] BF16
    uint64_t comm_rx_hbm_va      = 0ULL; // [H, R] BF16
    // Optional HBM buffers for live L0/L1/L14 identity hc_ms and split index-source layers
    uint64_t zero_post_va        = 0ULL; // [R, 4] zeroed FP32 (enables L0/L1/L14 identity hc_ms in Mode 2)
    // Optional HBM key-list & bitmask buffers for batched MME paged attention (batched matrix attention)
    uint64_t dd_mme_attn_pb_va    = 0ULL; // I32 [keys, max_rows]
    uint64_t dd_mme_attn_sl_va    = 0ULL; // I32 [keys, max_rows]
    uint64_t dd_mme_attn_mask_va  = 0ULL; // U32 [keys / 32, max_rows]
    uint32_t dd_mme_attn_max_keys = 0u;   // Capacity in keys_per_row allocated in the 3 buffers above
    // Optional PCIe-mapped host views of `rmw_meta_cap8_va` / `rmw_meta_cap32_va` for zero-D2H eid lookup!
    const volatile int32_t* host_rmw_meta_cap8_ptr   = nullptr;
    const volatile int32_t* host_rmw_meta_cap32_ptr  = nullptr;

    bool valid() const noexcept {
        return x_res_va != 0ULL && hc_raw_mixes_va != 0ULL && hc_ms_va != 0ULL &&
               pre_mix_va != 0ULL && attn_hc_pre_va != 0ULL && attn_hc_post_va != 0ULL &&
               attn_hc_comb_va != 0ULL && ffn_hc_post_va != 0ULL && ffn_hc_comb_va != 0ULL &&
               rope_pos_va != 0ULL && row_slots_va != 0ULL && rope_base_tab_va != 0ULL &&
               win_mask_va != 0ULL && ffn_x_fp8_va != 0ULL && ffn_x_scale_va != 0ULL &&
               se_out_hbm_va != 0ULL && se_hs_hbm_va != 0ULL &&
               topk_idx_va != 0ULL && topk_w_va != 0ULL &&
               rmw_meta_cap8_va != 0ULL && rmw_w_cap8_va != 0ULL &&
               dev_route_meta_va != 0ULL && comm_acc_f32_va != 0ULL;
    }
};

// Optional live per-layer paged/sparse attention binding extracted from a session `BucketPlan`.
// Embeds `mla_dsa_attn_decode_sink_bf16` (>= 24 WGs!) + `kv_prep_fused_bf16` directly
// inside the unbroken Attention chain for full multi-slot + compressed DSA sparse coherence.
struct DirectDecodePagedAttnLayer {
    ::ge::TpcLaunchParams mla_attn{};
    uint64_t              attn_in_va    = 0ULL; // HBM L{li}.attn_in written directly on split layers
    bool                  split_for_idx = false;
    ::banz::core::KvGroupSpecFacts group{}; // spec facts for key lists once a KV group (set when BANZ_ATTN_GROUP_KEYS=1)
    bool valid() const noexcept { return mla_attn.kernel_text_hbm_va != 0ULL && mla_attn.tensors.size() >= 11u; }
};

} // namespace banz::core::direct
