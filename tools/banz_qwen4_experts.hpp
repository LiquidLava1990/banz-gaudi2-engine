// SPDX-License-Identifier: Apache-2.0
// One layer's experts by launches the host waits for, once for both Qwen4 runners and every step that takes this way
// (a prompt piece, several prompts at once, a step and a check whose experts leave the chain): the grouped matrix
// launches with the engine's kernels, weights and rooms, and the core launches when the grouped ones refuse the shape.
#pragma once

#include "banz_qwen4_launch_checks.hpp"
#include "banz_qwen4_p3_helpers.hpp"

#include <cstdint>
#include <functional>

namespace banz_qwen4_experts {

namespace lc = ::banz::qwen4::shape;
using Scales = banz_moe_mme::BlockScaleMode;

// The engine's switches allow the grouped launches (`linear`: its weights lie as they read them).
template <class E>
bool grouped_ready(const E& e, bool linear) {
    return e.has_moe_mme_ops && linear && e.levers.sub4_weight_unpack == banz::Sub4WeightUnpack::Off &&
           (e.levers.moe_scale_mode != Scales::kPerNBlock128Fp8 || e.c2_rescaled);
}

// The start's weights carry the scales of blocks of 128, and the switch asks for them.
template <class E>
bool block_scales(const E& e) {
    return e.c2_rescaled && e.levers.moe_scale_mode == Scales::kPerNBlock128Fp8;
}

// The grouped launches' settings from the engine's switches; the caller adds what only its step knows.
template <class E>
banz_qwen4_p3::GroupedMoeRunOpts grouped_opts(const E& e) {
    banz_qwen4_p3::GroupedMoeRunOpts o{};
    o.scale_mode             = e.levers.moe_scale_mode;
    o.lossy_oracle_verified  = e.levers.mme_moe_lossy_oracle_verified;
    o.rmw_bf16_add           = e.levers.mme_rmw_bf16_add;
    o.dual_out_03ff          = e.levers.mme_dual_out_03ff;
    o.fast_dequant_mode1     = e.levers.fast_fp8_dequant;
    o.use_ecb_template_patch = e.levers.moe_ecb_template_patch;
    o.sram_deq_va            = e.sram_free_tail_va;
    o.sram_deq_bytes         = e.sram_free_tail_bytes;
    o.swiglu_bf16_va         = e.k_swiglu.va;
    o.swiglu_bf16_hash       = e.k_swiglu.code_hash;
    return o;
}

// What a prompt piece runs beside the grouped launches: a core launch sent without waiting, the shared expert.
struct Beside {
    std::function<bool(const ge::TpcLaunchParams&, uint64_t&, ge::PreparedLaunch&)> send{};
    std::function<bool(uint64_t, ge::PreparedLaunch&)>                              wait{};
    std::function<bool()>                                                           shared{};
    std::function<bool()>                                                           shared_wait{};
};

// Runs layer `l`'s experts over `rows` rows by the grouped launches; false: they refused, nothing ran. `inter`: the
// experts' inner width on this card; `run_tpc(params, tag)`: the engine's waiting core launch.
template <class E, class Cache, class RunTpc>
bool grouped_experts(E& e, const Cache& cache, uint32_t l, uint32_t rows, uint32_t inter, bool blocks,
                     const banz_qwen4_p3::GroupedMoeRunOpts& o, RunTpc&& run_tpc, const Beside& beside = {}) {
    const auto& lw = e.layers[l];
    return e.moe_mme_ctx.try_run_layer(
        e.card, cache, e.k_moe_mme_ops.va, e.k_moe_mme_ops.code_hash, e.k_hc_ops.va, e.k_hc_ops.code_hash, e.s_dummy, rows,
        lc::kHidden, inter, lc::kNumExperts, lc::kTopK, e.s_mixed,
        e.s_topk_ids, e.s_topk_w, lw.w_gate_up_T, blocks ? e.c2_s_gate_up[l] : lw.s_gate_up_T, lw.w_down_T,
        blocks ? e.c2_s_down[l] : lw.s_down_T, e.s_sub_out, o,
        [&e](const void* src, uint64_t dst, size_t n) { return e.h2d(dst, src, n); },
        [&e](void* dst, uint64_t src, size_t n) { return e.d2h(dst, src, n); }, run_tpc, beside.send, beside.wait,
        beside.shared, beside.shared_wait);
}

}  // namespace banz_qwen4_experts
