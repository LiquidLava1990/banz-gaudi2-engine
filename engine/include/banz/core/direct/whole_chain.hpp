// SPDX-License-Identifier: Apache-2.0
// The whole step of the direct decode engine as one chain with its sums inside, over the core sum chain (chain/sum_chain.hpp):
// its signal slots, layer breaks (LayerKinds), sentinels, compiled segments and patches.
#pragma once

#include "banz/core/attention/kv_slot_list.hpp"
#include "banz/core/chain/image_sides.hpp"
#include "banz/core/chain/sum_chain.hpp"
#include "banz/core/chain/sum_chain_stage.hpp"
#include "banz/core/direct/patch.hpp"
#include "banz/core/direct/bank.hpp"
#include "banz/core/direct/step_request.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace banz::core::direct {

namespace sc = ::banz::core::chain;

// The decode chain's SOB plan: TPC slots clear of build_attn_chain_ops (0..7), build_paged_attn_chain_ops (0..9)
// and the FFN stage and ping pong ops (0..10).
inline constexpr int32_t kDdScTpcArWaitSob = 13;
inline constexpr int32_t kDdScTpcDoneSob   = 14;
inline constexpr int32_t kDdScTpcProdSob   = 15;

using SingleChainArSlotPatch     = sc::SumChainSlotPatch;
using SingleChainStepKind        = sc::SumChainStepKind;
using SingleChainStepEntry       = sc::SumChainStepEntry;
using SingleChainHookKind        = sc::SumChainHookKind;
using SingleChainHookEvent       = sc::SumChainHookEvent;

struct DirectDecodeSingleChainArBinding : sc::SumChainCard {
    // The resident BF16 reduce kernel.
    DirectDecodeKernelEntry bf16_reduce_kernel{};
    // Hook profile the chains are built for (all false: one unbroken chain, or as few as max_layers_per_chain allows).
    bool     has_engram           = false;
    bool     has_kv_sources       = false;
    bool     has_index_sources    = false;
    bool     has_target_taps      = false;
    uint32_t max_layers_per_chain = 0xFFFFFFFFu;
};

struct SingleChainCompiledSegment : sc::SumChainSegment {
    PatchedHostEcbChain chain{};  // staged chain (TPC Host-ECB, MME hbm_shared)
    uint32_t            attn_count        = 0u;
    uint32_t            mme_attn_count    = 0u;  // attention sublayers on the batched MME
    uint32_t            ffn_count         = 0u;
    uint32_t            layers_completed  = 0u;
    sc::ImageSides      slot_lists{};               // the two key list kernels' words while they take turns, else empty
};

struct SingleChainBucketPlan {
    uint32_t                                rows                 = 0u;
    bool                                    has_engram           = false;
    bool                                    has_kv_sources       = false;
    bool                                    has_index_sources    = false;
    bool                                    has_target_taps      = false;
    bool                                    paged_attn_mode      = false;
    uint64_t                                mme_attn_layer_mask  = 0ULL;
    sc::SumChainTotals                      totals{};
    sc::SumChainPlan                        sum{};
    std::vector<SingleChainCompiledSegment> segments;
    sc::SumChainCard                        card{};  // the sends, the commit and the abort of a step

    bool valid() const noexcept {
        return rows > 0u && rows <= sum.max_rows && !segments.empty() &&
               totals.sums == sum.sums_per_step && static_cast<bool>(card.prepare_batch_fn);
    }
};

namespace whole_chain {

inline constexpr uint32_t kSlotBytes = 65536u;  // a sum's room in the small ring

// The rows whose sum (BF16) fits one slot; two sums a layer (rows, buffers and kernel are set per bucket).
inline uint32_t max_rows(const Dims& d) noexcept { return kSlotBytes / (2u * std::max(1u, d.hidden_size)); }
inline sc::SumChainPlan sum_plan(const Dims& d) noexcept {
    sc::SumChainPlan p{};
    p.world_size    = d.world_size;
    p.sums_per_step = 2u * d.num_layers;
    p.max_rows      = max_rows(d);
    p.ring_banks    = sc::kSumChainRingBanks;
    p.max_sum_bytes = kSlotBytes;
    p.sobs          = sc::SumChainSobs{kDdScTpcArWaitSob, kDdScTpcDoneSob, kDdScTpcProdSob};
    return p;
}

inline sc::SumChainReduceKernel reduce_kernel_of(const DirectDecodeKernelEntry& k) noexcept {
    return sc::SumChainReduceKernel{k.hbm_va, k.code_hash, k.small_vlm};
}

// Rewrites one layer's sentinels inside a sublayer's ops into the chain's per layer and per sum sentinels (or the
// concrete addresses for immutable MME ops) before the ops join the chain.
inline void rewrite_sublayer_sentinels(std::vector<::ge::ChainOpSpec>& sub_ops,
                                       uint32_t layer_id,
                                       const DirectDecodeLayerWeights& lw,
                                       uint64_t attn_tx_va,
                                       bool bake_mme_kv) noexcept {
    const uint64_t s_win   = make_ecb_sentinel_va(EcbPatchTag::kWinKvAddr);
    const uint64_t s_comp  = make_ecb_sentinel_va(EcbPatchTag::kCompKvAddr);
    const uint64_t s_fin   = make_ecb_sentinel_va(EcbPatchTag::kFinDstAddr);

    sc::for_each_launch_address(sub_ops, [&](uint64_t& va, bool is_mme) noexcept {
        if (va == s_win) {
            va = (is_mme && bake_mme_kv) ? lw.win_kv_base_va : sc::make_sum_layer_a_sentinel(layer_id);
        } else if (va == s_comp) {
            va = (is_mme && bake_mme_kv) ? lw.comp_kv_base_va : sc::make_sum_layer_b_sentinel(layer_id);
        } else if (va == s_fin) {
            va = attn_tx_va;
        }
    });
}

// The chain's layer breaks: layers with a table lookup start a chain, KV and index sources (and split paged layers) break
// after the attention, tapped layers after the attention sum. The same facts drive the step layer by layer.
inline sc::SumChainLayer layer_breaks(const LayerKinds& k, uint32_t li, bool has_engram, bool has_kv_sources, bool has_index_sources,
                                      bool has_target_taps, bool split_attn) noexcept {
    sc::SumChainLayer l{};
    l.starts_segment  = has_engram && k.has(k.starts_chain, li);
    l.split_attn      = split_attn;
    l.hook_after_attn = has_kv_sources && (split_attn || k.is_kv_source(li) || (has_index_sources && k.has(k.index_source, li)));
    l.hook_after_sum  = has_target_taps && k.has(k.tapped, li);
    return l;
}
inline std::vector<sc::SumChainPlannedSegment> plan_segments(const Dims& d, bool has_engram, bool has_kv_sources, bool has_index_sources,
                                                             bool has_target_taps, bool paged_attn_mode,
                                                             const std::vector<bool>& split_for_idx_mask, uint32_t max_layers_per_chain) {
    std::vector<sc::SumChainLayer> layers(d.num_layers);
    for (uint32_t li = 0u; li < d.num_layers; ++li) {
        layers[li] = layer_breaks(d.layers, li, has_engram, has_kv_sources, has_index_sources, has_target_taps,
                                  paged_attn_mode && li < split_for_idx_mask.size() && split_for_idx_mask[li]);
    }
    return sc::plan_sum_chain_segments(layers, max_layers_per_chain);
}

// One step's patches into a staged segment: the core patch with the step's (or the layer's own) KV addresses.
inline bool patch_single_chain_segment(SingleChainCompiledSegment& seg,
                                       const std::vector<DirectDecodeLayerWeights>& layers,
                                       const DirectDecodeStepRequest& req,
                                       const std::vector<SingleChainArSlotPatch>& ar_patches,
                                       std::string* err = nullptr) noexcept {
    const auto layer_va = [&](sc::SumChainPatchKind kind, uint32_t li, uint64_t& out) noexcept {
        if (li >= layers.size()) return false;
        const bool                   a    = (kind == sc::SumChainPatchKind::kLayerA);
        const std::vector<uint64_t>& step = a ? req.layer_win_kv_va : req.layer_comp_kv_va;
        out = (li < step.size() && step[li] != 0ULL) ? step[li]
                                                     : (a ? layers[li].win_kv_base_va : layers[li].comp_kv_base_va);
        return true;
    };
    if (!seg.slot_lists.empty() && seg.chain.tpc_mutable_ptr() != nullptr) {
        seg.slot_lists.put(seg.chain.tpc_mutable_ptr(), ::banz::core::slot_list_vector());
    }
    return sc::patch_sum_chain_segment(seg, seg.chain.tpc_mutable_ptr(), seg.chain.prepared.tpc_image_bytes,
                                       ar_patches, layer_va, err);
}

}  // namespace whole_chain

}  // namespace banz::core::direct
