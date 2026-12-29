// SPDX-License-Identifier: Apache-2.0
#pragma once
// The DeepSeek model code reaches the core expert loop (banz/core/experts) through this header.
#include "banz/core/exchange_fp32_sum.hpp"
#include "banz/core/experts/experts_deps.hpp"
#include "banz/dsv41_driver.hpp"
#include "banz_dsv41_fp8_mme.hpp"

// The parts the core expert loop takes from this model, under the names the loop uses; they go in before its header.
#define BANZ_CORE_EXPERTS_MODEL_PARTS 1

namespace banz::core::experts {
using ::banz::dsv41::ChanScaleReader;
using ::banz::dsv41::MoeChanScaleTable;
using ::banz::dsv41::RankDriver;
using ::banz::dsv41::cm_slut_lu_mid_file;
using ::banz::dsv41::cm_slut_lu_mixed;
using ::banz::dsv41::cm_slut_lu_on;
using ::banz::dsv41::compile_compact_mme_template;
using ::banz::dsv41::dual_mme_on;
using ::banz::dsv41::fp8_moe_mme_on;
using ::banz::dsv41::kCmSlutLuGatherFile;
} // namespace banz::core::experts

#include "banz/core/experts/compact_loop.hpp"
#include "banz/core/experts/hot_budget.hpp"
#include "banz_dsv41_unpack_form.hpp"
#include "banz/core/experts/kernel_names.hpp"
#include "banz/core/experts/route_count.hpp"

namespace banz::dsv41 {
using ::banz::core::experts::CmDnTurn;
using ::banz::core::experts::CmDnTurnIn;
using ::banz::core::experts::CmTurnProf;
using ::banz::core::experts::CmTurnRole;
using ::banz::core::experts::CmUpPreload;
using ::banz::core::experts::CmUpTurn;
using ::banz::core::experts::CmUpTurnIn;
using ::banz::core::experts::CompactMmeFootprint;
using ::banz::core::experts::CompactMoeLayerPlan;
using ::banz::core::experts::CompactMoeOwner;
using ::banz::core::experts::CompactMoePlanIndex;
using ::banz::core::experts::MultiChunkMoeExecArgs;
using ::banz::core::experts::TightMChunk;
using ::banz::core::experts::TightMExpertGroup;
using ::banz::core::experts::TightMPackPlan;
using ::banz::core::experts::TightMRescaleRun;
using ::banz::core::experts::TightMRoutedItem;
using ::banz::core::experts::allocate_tight_m_rescale_tpcs;
using ::banz::core::experts::build_tight_m_plan;
using ::banz::core::experts::build_tight_m_rescale_runs;
using ::banz::core::experts::choose_cm_kickoff_head;
using ::banz::core::experts::choose_cm_kickoff_scaled_k_up;
using ::banz::core::experts::choose_cm_phase_k_up;
using ::banz::core::experts::choose_compact_moe_kickoff_k0;
using ::banz::core::experts::choose_compact_moe_pair_unpack_up;
using ::banz::core::experts::choose_compact_moe_phase_split_k_up;
using ::banz::core::experts::cm_cold_half;
using ::banz::core::experts::cm_free_half;
using ::banz::core::experts::cm_kickoff_3stage_on;
using ::banz::core::experts::cm_kickoff_scale_on;
using ::banz::core::experts::cm_last_up_half;
using ::banz::core::experts::cm_plan_dn_turn;
using ::banz::core::experts::cm_plan_up_turn;
using ::banz::core::experts::cm_turn_overlap_mode;
using ::banz::core::experts::cm_turn_role;
using ::banz::core::experts::collect_tight_m_routed_fast;
using ::banz::core::experts::collect_tight_m_routed_into;
using ::banz::core::experts::collect_tight_m_routed_multi_chunk_into;
using ::banz::core::experts::compact_moe_bucket_m;
using ::banz::core::experts::compact_moe_bucket_m_override;
using ::banz::core::experts::compact_moe_down_key;
using ::banz::core::experts::compact_moe_fused_gather_f8_on;
using ::banz::core::experts::compact_moe_fused_mid_on;
using ::banz::core::experts::compact_moe_fused_unpack_w13_on;
using ::banz::core::experts::compact_moe_hot_per_layer_on;
using ::banz::core::experts::compact_moe_kickoff_experts;
using ::banz::core::experts::compact_moe_lazy_fixed_chain_on;
using ::banz::core::experts::compact_moe_min_rows;
using ::banz::core::experts::compact_moe_mme_on;
using ::banz::core::experts::compact_moe_pair_unpack_down_on;
using ::banz::core::experts::compact_moe_pair_unpack_override;
using ::banz::core::experts::compact_moe_pair_unpack_up_on;
using ::banz::core::experts::compact_moe_phase_split_mode;
using ::banz::core::experts::compact_moe_phase_split_on;
using ::banz::core::experts::compact_moe_rmw3op_on;
using ::banz::core::experts::compact_moe_small_m8_on;
using ::banz::core::experts::compact_moe_temp_ecb_fast_compile_on;
using ::banz::core::experts::compact_moe_tight_m_on;
using ::banz::core::experts::compact_moe_tight_m_override;
using ::banz::core::experts::compact_moe_true_overlap_on;
using ::banz::core::experts::compact_moe_up_key;
using ::banz::core::experts::compact_moe_up_overlap_on;
using ::banz::core::experts::copy_from_wc_scratch;
using ::banz::core::experts::fill_fused_up_swiglu_q32_f8_params_into;
using ::banz::core::experts::fill_tight_m_batched_rescale_params_into;
using ::banz::core::experts::for_each_unpack_launch;
using ::banz::core::experts::kCmBothHalves;
using ::banz::core::experts::kCmKickoffHeadUp;
using ::banz::core::experts::kCmNoHalf;
using ::banz::core::experts::kCmTurnEarlyDown;
using ::banz::core::experts::kCmTurnStagePreload;
using ::banz::core::experts::kCompactMoeKickoffAuto;
using ::banz::core::experts::kTightMAllMask;
using ::banz::core::experts::kTightMBucketCount;
using ::banz::core::experts::kTightMBuckets;
using ::banz::core::experts::kTightMMaxBucket;
using ::banz::core::experts::kTightMNoM4Mask;
using ::banz::core::experts::make_tight_m_batched_rescale_params;
using ::banz::core::experts::parse_cm_kickoff_3stage;
using ::banz::core::experts::parse_cm_kickoff_scale;
using ::banz::core::experts::parse_cm_turn_overlap;
using ::banz::core::experts::parse_compact_moe_up_overlap;
using ::banz::core::experts::scatter_tight_m_tokens;
using ::banz::core::experts::scatter_tight_m_tokens_span;
using ::banz::core::experts::tight_m_batch_rescale_on;
using ::banz::core::experts::tight_m_bucket_for;
using ::banz::core::experts::tight_m_bucket_for_mask;
using ::banz::core::experts::tight_m_bucket_for_small;
using ::banz::core::experts::tight_m_bucket_idx;
using ::banz::core::experts::tight_m_max_bucket_for_mask;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
using ::banz::core::experts::collect_tight_m_routed_avx2;
using ::banz::core::experts::collect_tight_m_routed_avx512;
using ::banz::core::experts::copy_from_wc_scratch_avx2;
using ::banz::core::experts::copy_from_wc_scratch_avx512;
#endif
} // namespace banz::dsv41

namespace banz::dsv41 {
using ::banz::core::experts::CompactMoeCache;
using ::banz::core::experts::ExternalHotFp8LayerView;
using ::banz::core::experts::ExternalHotFp8Provider;
using ::banz::core::experts::HotExpertFp8Cache;
using ::banz::core::experts::HotFp8ExpertSlot;
using ::banz::core::experts::HotFp8LayerState;
using ::banz::core::experts::HotFp8PendingSlot;
using ::banz::core::experts::HotFp8Refill;
using ::banz::core::experts::HotFp8RefillResult;
using ::banz::core::experts::HotFp8RefillStats;
using ::banz::core::experts::ScopedTempChainPdmaWait;
using ::banz::core::experts::compact_moe_hot_coverage_ok;
using ::banz::core::experts::compact_moe_hot_min_pct;
using ::banz::core::experts::hot_expert_fp8_explicitly_disabled;
using ::banz::core::experts::hot_expert_fp8_mib;
using ::banz::core::experts::hot_expert_fp8_warmup_steps;
using ::banz::core::experts::hot_fp8_populated;
using ::banz::core::experts::hot_fp8_refill_layers;
using ::banz::core::experts::hot_fp8_reserve_bytes;
using ::banz::core::experts::hot_fp8_scores;
using ::banz::core::experts::hot_fp8_unmap_slot;
using ::banz::core::experts::kCompactMoeGatherFile;
using ::banz::core::experts::kCompactMoeHotDefaultMinPct;
using ::banz::core::experts::kHotExpertFp8BudgetAuto;
using ::banz::core::experts::select_hot_fp8_replacements;
} // namespace banz::dsv41

namespace banz::dsv41 {
using ::banz::core::experts::CmReuseProf;
using ::banz::core::experts::add_hot_presence;
using ::banz::core::experts::cm_hot_decode_interval;
using ::banz::core::experts::halve_hot_scores;
using ::banz::core::experts::hot_refresh_interval;
using ::banz::core::experts::cm_hot_interleave_on;
using ::banz::core::experts::hot_units_due;
using ::banz::core::experts::parse_cm_hot_decode;
using ::banz::core::experts::parse_cm_hot_interleave;
using ::banz::core::experts::kCmHotDecodeMinSteps;
using ::banz::core::experts::kCmHotDecodeMaxSteps;
using ::banz::core::experts::kHotPresenceUnit;
using ::banz::core::experts::CmReuseCounts;
using ::banz::core::experts::format_cm_reuse;
namespace hot_budget = ::banz::core::experts::hot_budget;
} // namespace banz::dsv41

namespace banz::dsv41 {
// DeepSeek's kernel and op names for the expert loop, registered before main.
inline const bool kExpertKernelNamesRegistered = ::banz::core::experts::register_expert_kernel_names({
    kDsv41Fp8UnpackKernelName,
    "banz_dsv4_mxfp4_unpack_sram_f8_a2",
    "banz_dsv4_swiglu_q32_bf16",
    "dsv4_moe_up/",
    "dsv4_moe_down/",
});

// The route count (banz/core/experts/route_count.hpp, BANZ_DSV41_ROUTE_COUNT_DIR) observes the loop's router picks.
inline ::banz::core::experts::RouteCount* route_count() {
    static const auto rc = ::banz::core::experts::RouteCount::from_env({"BANZ_DSV41_ROUTE_COUNT_DIR", "dsv41"});
    return rc.get();
}

inline void route_count_hook(uint32_t rank, size_t plan_layers, int32_t lid, bool step_start, const int32_t* ids,
                             uint32_t rows, uint32_t top_k) {
    if (!::banz::core::experts::route_count_step(rank, plan_layers)) return;
    if (auto* rc = route_count(); rc != nullptr) rc->record(lid, step_start, ids, rows, top_k);
}

inline const bool kRouteCountObserverRegistered = ::banz::core::experts::register_route_observer(&route_count_hook);
inline const bool kRouteCountReadsRegistered =
    (::banz::core::experts::route_observer_reads() = [] { return route_count() != nullptr; }, true);
} // namespace banz::dsv41
