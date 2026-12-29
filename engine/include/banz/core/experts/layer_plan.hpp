// SPDX-License-Identifier: Apache-2.0
#pragma once
// Prepared plan of one layer of the expert loop and the plan index over layers.

#include "banz/core/experts/rescale_params.hpp"

namespace banz::core::experts {

struct CompactMoeLayerPlan {
    int32_t  layer_idx   = -1;
    uint32_t rows        = 0u;
    uint32_t hidden      = 0u;
    uint32_t inter       = 0u;
    uint32_t top_k       = 0u;
    uint32_t n_local     = 0u;
    uint32_t m_exp       = 0u;
    uint32_t cap         = 0u; // n_local * m_exp
    uint32_t max_ovf     = 0u; // extra rows available in moe_rout past cap

    uint64_t ffn_in_q8_va = 0ULL;
    uint64_t topk_ids_va  = 0ULL;
    uint64_t topk_w_va    = 0ULL;
    uint64_t route_w_va   = 0ULL;
    uint64_t slot_row_va  = 0ULL;
    uint64_t moe_gu_va    = 0ULL;
    uint64_t moe_act_va   = 0ULL;
    uint64_t moe_rout_va  = 0ULL;

    // Scratch slices carved out of the unused tail of dense moe_gu (disjoint from compact moe_rout).
    uint64_t x_bkt_va    = 0ULL;
    uint64_t ovf_x_va    = 0ULL;
    uint64_t ovf_gu_va   = 0ULL;
    uint64_t ovf_act_va  = 0ULL;
    uint64_t bkt_tok_va  = 0ULL;
    uint64_t ovf_tok_va  = 0ULL;
    uint64_t ovf_w_va    = 0ULL;
    uint64_t dummy_sc_va = 0ULL;

    // FP8_143 activation scratch VAs (shared across layers from CompactMoeCache::fp8_act_alloc when use_fp8).
    uint64_t x_f8_va          = 0ULL;
    uint64_t act_f8_va        = 0ULL;
    uint64_t x_row_scale_va   = 0ULL;
    uint64_t act_row_scale_va = 0ULL;
    uint64_t ovf_x_f8_va      = 0ULL;
    uint64_t ovf_act_f8_va    = 0ULL;
    uint64_t ovf_row_scale_va = 0ULL;

    // Cached static ping-pong chain for the layer's main L * m_exp buckets (lazy when Tight-M is active).
    mutable ::ge::PreparedChain chain{};

    // Saved per-tile expand launches and SRAM bank VAs for rare m_l > m_exp overflow chunks.
    std::vector<std::vector<::ge::TpcLaunchParams>> up_expands;   // [2 * n_local]
    std::vector<uint64_t>                           up_bank_vas;  // [2 * n_local]
    std::vector<std::vector<::ge::TpcLaunchParams>> down_expands; // [n_local]
    std::vector<uint64_t>                           down_bank_vas;// [n_local]

    // Pre-remapped quad-SRAM expand templates for Tight-M hot path (zero per-layer VA remap/copy).
    bool                                            has_up_slot0      = false;
    bool                                            has_up_slot1      = false;
    bool                                            has_dn_base_slots = false;
    bool                                            has_dn_quad_slots = false;
    bool                                            has_up_fast_slot0 = false;
    bool                                            has_up_fast_slot1 = false;
    bool                                            has_dn_fast_base  = false;
    bool                                            has_dn_fast_quad  = false;
    uint64_t                                        up_quad_tile_bytes = 0ULL;
    uint64_t                                        dn_quad_tile_bytes = 0ULL;
    std::vector<std::vector<::ge::TpcLaunchParams>> up_expands_slot0;             // [2 * n_local] -> b0/b1
    std::vector<std::vector<::ge::TpcLaunchParams>> up_expands_slot1;             // [2 * n_local] -> b0+tile/b1+tile
    std::array<std::vector<std::vector<::ge::TpcLaunchParams>>, 4> down_expands_slot; // [4][n_local] -> slots[0..3]
    // Flat single-op unpack template tables (contiguous, zero inner-vector pointer chasing on FP8 hot path).
    std::vector<::ge::TpcLaunchParams>              up_fast_slot0;                // [2 * n_local]
    std::vector<::ge::TpcLaunchParams>              up_fast_slot1;                // [2 * n_local]
    bool                                            has_up_dual_slot0 = false;
    bool                                            has_up_dual_slot1 = false;
    std::vector<::ge::TpcLaunchParams>              up_dual_fast_slot0;           // [n_local] -> (b0, b1)
    std::vector<::ge::TpcLaunchParams>              up_dual_fast_slot1;           // [n_local] -> (b0+tile, b1+tile)
    std::array<std::vector<::ge::TpcLaunchParams>, 4> down_fast_slot;             // [4][n_local]
    // 2-Expert Mode-3 Pair Unpack source metadata + pre-filled 9-tensor templates (zero heap alloc per pair).
    struct PairUnpackSrc {
        uint64_t packed_va      = 0ULL;
        uint64_t scale_va       = 0ULL;
        uint64_t code_va        = 0ULL;
        uint64_t dummy_scale_va = 0ULL;
        bool     valid          = false;
    };
    bool                                            has_up_pair_tmpl = false;
    bool                                            has_dn_pair_tmpl = false;
    ::ge::TpcLaunchParams                           up_pair_tmpl{};
    ::ge::TpcLaunchParams                           dn_pair_tmpl{};
    std::vector<PairUnpackSrc>                      up_pair_src;                  // [n_local] contiguous (w1,w3)
    std::vector<PairUnpackSrc>                      dn_pair_src;                  // [n_local] w2 SWZ
    // Single-loop 3-OP SRAM pipelined MoE ping-pong activation buffers (strictly above 45 MiB weight banks).
    bool                                            rmw_sram_ready = false;
    uint32_t                                        rmw_max_m      = 0u;
    std::array<uint64_t, 2>                         rmw_gu_sram_va{};             // [2] BF16 [2*inter, rmw_max_m]
    std::array<uint64_t, 2>                         rmw_act_f8_sram_va{};         // [2] FP8_143 [inter, rmw_max_m]
};

// Every unpack launch a layer plan keeps (cold expands, slot copies, fast and dual templates, pair templates).
template <class Fn>
void for_each_unpack_launch(const CompactMoeLayerPlan& lp, Fn&& fn) {
    auto each = [&fn](const std::vector<::ge::TpcLaunchParams>& v) {
        for (const ::ge::TpcLaunchParams& p : v) fn(p);
    };
    auto each2 = [&each](const std::vector<std::vector<::ge::TpcLaunchParams>>& vv) {
        for (const auto& v : vv) each(v);
    };
    each2(lp.up_expands);
    each2(lp.down_expands);
    each2(lp.up_expands_slot0);
    each2(lp.up_expands_slot1);
    for (const auto& vv : lp.down_expands_slot) each2(vv);
    each(lp.up_fast_slot0);
    each(lp.up_fast_slot1);
    each(lp.up_dual_fast_slot0);
    each(lp.up_dual_fast_slot1);
    for (const auto& v : lp.down_fast_slot) each(v);
    fn(lp.up_pair_tmpl);
    fn(lp.dn_pair_tmpl);
}

using CompactMmeFootprint = ::banz::MmeJobRange;

struct CompactMoePlanIndex {
    bool                                              attempted       = false;
    bool                                              usable          = false;
    bool                                              has_ovf32       = false;
    bool                                              has_ovf64       = false;
    bool                                              has_ovf128      = false;
    bool                                              use_fp8         = false;
    bool                                              dual_up         = false;
    bool                                              dual_down       = false;
    bool                                              quad_up         = false;
    bool                                              quad_down       = false;
    bool                                              tight_m_ready   = false;
    bool                                              lazy_fixed_chain = false;
    bool                                              uses_tail_scratch = false;
    bool                                              rmw_sram_ready  = false;
    bool                                              logged          = false;
    uint8_t                                           tight_m_mask        = 0u;
    uint8_t                                           tight_dual_up       = 0u;
    uint8_t                                           tight_dual_down     = 0u;
    uint8_t                                           tight_hbm_mask      = 0u;
    uint8_t                                           tight_dual_up_hbm   = 0u;
    uint8_t                                           tight_dual_down_hbm = 0u;
    uint32_t                                          rows                = 0u;
    uint32_t                                          m_exp           = 0u;
    uint32_t                                          n_local         = 0u;
    CompactMoeOwner                                   owner{};  // whose picks the plan takes (set by plan_for)
    uint32_t                                          rmw_max_m       = 0u;
    int32_t                                           first_layer_idx = -1;
    int32_t                                           last_layer_idx  = -1;
    uint64_t                                          epoch           = 0ULL;
    uint64_t                                          swiglu_va       = 0ULL;
    uint64_t                                          swiglu_hash     = 0ULL;
    bool                                              swiglu_small_vlm = false;
    ::ge::MmeDescriptorTemplate                       tmpl_up{};
    ::ge::MmeDescriptorTemplate                       tmpl_down{};
    ::ge::MmeDescriptorTemplate                       tmpl_up_e0{};
    ::ge::MmeDescriptorTemplate                       tmpl_up_e1{};
    ::ge::MmeDescriptorTemplate                       tmpl_down_e0{};
    ::ge::MmeDescriptorTemplate                       tmpl_down_e1{};
    ::ge::MmeDescriptorTemplate                       tmpl_up32{};
    ::ge::MmeDescriptorTemplate                       tmpl_down32{};
    ::ge::MmeDescriptorTemplate                       tmpl_up64{};
    ::ge::MmeDescriptorTemplate                       tmpl_down64{};
    ::ge::MmeDescriptorTemplate                       tmpl_up128{};
    ::ge::MmeDescriptorTemplate                       tmpl_down128{};
    std::array<::ge::MmeDescriptorTemplate, kTightMBucketCount> tight_up{};
    std::array<::ge::MmeDescriptorTemplate, kTightMBucketCount> tight_down{};
    std::array<::ge::MmeDescriptorTemplate, kTightMBucketCount> tight_up_e0{};
    std::array<::ge::MmeDescriptorTemplate, kTightMBucketCount> tight_up_e1{};
    std::array<::ge::MmeDescriptorTemplate, kTightMBucketCount> tight_down_e0{};
    std::array<::ge::MmeDescriptorTemplate, kTightMBucketCount> tight_down_e1{};
    std::array<CompactMmeFootprint, kTightMBucketCount>         tight_up_fp{};
    std::array<CompactMmeFootprint, kTightMBucketCount>         tight_down_fp{};
    std::array<CompactMmeFootprint, kTightMBucketCount>         tight_up_e0_fp{};
    std::array<CompactMmeFootprint, kTightMBucketCount>         tight_up_e1_fp{};
    std::array<CompactMmeFootprint, kTightMBucketCount>         tight_down_e0_fp{};
    std::array<CompactMmeFootprint, kTightMBucketCount>         tight_down_e1_fp{};
    // Opt-in HBM-B FP8_143 MME templates for Hot-Expert HBM Cache (compiled only when BANZ_DSV41_HOT_EXPERT_FP8_MIB > 0).
    std::array<::ge::MmeDescriptorTemplate, kTightMBucketCount> tight_up_hbm{};
    std::array<::ge::MmeDescriptorTemplate, kTightMBucketCount> tight_down_hbm{};
    std::array<::ge::MmeDescriptorTemplate, kTightMBucketCount> tight_up_hbm_e0{};
    std::array<::ge::MmeDescriptorTemplate, kTightMBucketCount> tight_up_hbm_e1{};
    std::array<::ge::MmeDescriptorTemplate, kTightMBucketCount> tight_down_hbm_e0{};
    std::array<::ge::MmeDescriptorTemplate, kTightMBucketCount> tight_down_hbm_e1{};
    std::array<CompactMmeFootprint, kTightMBucketCount>         tight_up_hbm_fp{};
    std::array<CompactMmeFootprint, kTightMBucketCount>         tight_down_hbm_fp{};
    std::array<CompactMmeFootprint, kTightMBucketCount>         tight_up_hbm_e0_fp{};
    std::array<CompactMmeFootprint, kTightMBucketCount>         tight_up_hbm_e1_fp{};
    std::array<CompactMmeFootprint, kTightMBucketCount>         tight_down_hbm_e0_fp{};
    std::array<CompactMmeFootprint, kTightMBucketCount>         tight_down_hbm_e1_fp{};
    std::unordered_map<int32_t, CompactMoeLayerPlan>  layers;
    std::array<const CompactMoeLayerPlan*, 128>       layer_lut{};
    std::array<uint8_t, 128>                          layer_mask{};

    const ::ge::MmeDescriptorTemplate* ovf_up_tmpl(uint32_t m) const noexcept {
        if (m == 32u && has_ovf32) return &tmpl_up32;
        if (m == 64u && has_ovf64) return &tmpl_up64;
        if (m == 128u && has_ovf128) return &tmpl_up128;
        return &tmpl_up;
    }
    const ::ge::MmeDescriptorTemplate* ovf_dn_tmpl(uint32_t m) const noexcept {
        if (m == 32u && has_ovf32) return &tmpl_down32;
        if (m == 64u && has_ovf64) return &tmpl_down64;
        if (m == 128u && has_ovf128) return &tmpl_down128;
        return &tmpl_down;
    }
};

} // namespace banz::core::experts
