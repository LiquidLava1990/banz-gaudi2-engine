// The speed levers every engine form keeps as plain fields of its own, with their field in the registry: one list for
// both directions. `L` is the engine's lever struct, `R` banz::SpeedLevers. Header only, no switch.
#pragma once

#include "banz/speed_levers.hpp"

#include <cstddef>
#include <string_view>

namespace banz::core {

// Calls row(name, engine field, registry field) for each lever.
template <typename L, typename R, typename Row>
void each_shared_lever(L& l, R& r, const Row& row) {
    row("warm_tpc_icache", l.warm_icache, r.warm_tpc_icache);
    row("async_cached_ccb", l.cached_ccb, r.async_cached_ccb);
    row("high_priority_stream", l.high_priority_stream, r.high_priority_stream);
    row("two_lane_directwave", l.two_lane_directwave, r.two_lane_directwave);
    row("chained_step_ecb", l.prepared_chain, r.chained_step_ecb);
    row("tpc_two_boxes", l.tpc_two_boxes, r.tpc_two_boxes);
    row("prmoe_expert_dedup", l.prmoe_expert_dedup, r.prmoe_expert_dedup);
    row("prmoe_fp8_act", l.prmoe_fp8_act, r.prmoe_fp8_act);
    row("fused_hc_post_norm", l.fused_hc_post_norm, r.fused_hc_post_norm);
    row("fused_hc_pre_mix", l.fused_hc_pre_mix, r.fused_hc_pre_mix);
    row("gdn_diag_inv16", l.gdn_diag_inv16, r.gdn_diag_inv16);
    row("dense_fp8_143", l.dense_fp8_143, r.dense_fp8_143);
    row("lm_head_fp8_143", l.lm_head_fp8, r.lm_head_fp8_143);
    row("mme_rmw_bf16_add", l.mme_rmw_bf16_add, r.mme_rmw_bf16_add);
    row("mme_dual_out_03ff", l.mme_dual_out_03ff, r.mme_dual_out_03ff);
    row("sub4_weight_unpack", l.sub4_weight_unpack, r.sub4_weight_unpack);
    row("sram_arena_persist", l.sram_scratch, r.sram_arena_persist);
    row("sram_hot_expert_pin", l.sram_hot_expert_pin, r.sram_hot_expert_pin);
    row("dflash2_early_tap_overlap", l.dflash2_early_tap_overlap, r.dflash2_early_tap_overlap);
    row("cascade_prefix_attn", l.cascade_prefix_attn, r.cascade_prefix_attn);
    row("prefix_prefill_skip", l.prefix_prefill_skip, r.prefix_prefill_skip);
    row("skip_load_crc", l.skip_crc, r.skip_load_crc);
    row("preserve_thinking", l.preserve_thinking, r.preserve_thinking);
    row("mme_grouped_moe_prefill", l.mme_grouped_moe_prefill, r.mme_grouped_moe_prefill);
    row("mme_grouped_moe_decode", l.mme_grouped_moe_decode, r.mme_grouped_moe_decode);
    row("mme_longctx_attn", l.mme_longctx_attn, r.mme_longctx_attn);
    row("batched_dsa_indexer_mme", l.batched_dsa_indexer_mme, r.batched_dsa_indexer_mme);
    row("decode_compact_elfs", l.decode_compact_elfs, r.decode_compact_elfs);
    row("inner_layer_fusion", l.inner_layer_fusion, r.inner_layer_fusion);
    row("batched_drafter_oncard", l.batched_drafter_oncard, r.batched_drafter_oncard);
    row("hugepages_dma", l.hugepages_dma, r.hugepages_dma);
    row("mme_prefill_flash_attn", l.mme_prefill_flash_attn, r.mme_prefill_flash_attn);
    row("mme_prefill_flash_fp8", l.mme_prefill_flash_fp8, r.mme_prefill_flash_fp8);
    row("fwht_k_fp8_mme", l.fwht_k_fp8_mme, r.fwht_k_fp8_mme);
    row("diag_k_scale_eq", l.diag_k_scale_eq, r.diag_k_scale_eq);
    row("fp6_weight_unpack", l.fp6_weight_unpack, r.fp6_weight_unpack);
    row("adaptive_spec_depth", l.adaptive_spec_depth, r.adaptive_spec_depth);
    row("native_mtp_draft", l.native_mtp_draft, r.native_mtp_draft);
    row("prompt_lookup_spec", l.prompt_lookup_spec, r.prompt_lookup_spec);
    row("slim_decode_swiglu_elf", l.slim_swiglu, r.slim_decode_swiglu_elf);
    row("slim_decode_splitkv_short", l.slim_splitkv_short, r.slim_decode_splitkv_short);
}

// Whether anything but the default set the lever.
inline bool lever_is_set(const SpeedLevers& r, std::string_view name) noexcept {
    const auto id = SpeedLevers::find_id(name);
    return id.has_value() && r.sources[static_cast<size_t>(*id)] != LeverSource::Default;
}

// Registry to engine, the set levers only.
template <typename L>
void pull_shared_levers(L& l, const SpeedLevers& r) {
    each_shared_lever(l, r, [&r](std::string_view name, auto& mine, const auto& theirs) {
        if (lever_is_set(r, name)) mine = theirs;
    });
}

// Engine to registry, all of them.
template <typename L>
void push_shared_levers(const L& l, SpeedLevers& r) {
    each_shared_lever(l, r, [](std::string_view, const auto& mine, auto& theirs) { theirs = mine; });
}

}  // namespace banz::core
