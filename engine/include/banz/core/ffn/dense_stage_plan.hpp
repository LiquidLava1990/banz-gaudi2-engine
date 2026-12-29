// SPDX-License-Identifier: Apache-2.0
#pragma once
// The dense FFN stage and the attention output gate of one layer on one card, from the spec numbers only (any model).
//
// What the core already has and this reuses: the layer graph plans a dense FFN as one gate and up job with the
// swiglu_bf16 epilogue and one down job into the residual (engine/src/layer_graph.cpp add_dense_ffn), FP8 matrix jobs
// when the spec says fp8_dense, and a per element sigmoid gate fused into the QKV projection (q columns doubled,
// output_gate_type "sigmoid", kernel sigmoid_mul_bf16). What it lacks and this adds: the gate with one value a head
// (output_gate_type "sigmoid_head": nq columns, not nq x head), KV heads copied when there are fewer than cards, the
// FP8 weight block check of a card's FFN columns, and the sums a layer, so a dense windowed model can be planned and
// priced before a runner exists. Today's models never reach "sigmoid_head", so their plans are unchanged.

#include "banz/layer_graph.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <utility>

namespace banz::core::ffn {

enum class OutputGate : uint8_t { kNone = 0u, kPerElement = 1u, kPerHead = 2u, kUnknown = 3u };

namespace detail {
inline bool same_ascii_nocase(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) return false;
    for (size_t i = 0u; i < a.size(); ++i) {
        const char x = (a[i] >= 'A' && a[i] <= 'Z') ? char(a[i] - 'A' + 'a') : a[i];
        if (x != b[i]) return false;
    }
    return true;
}
}  // namespace detail

// The gate form of `a`: none when the gate is off, per element for "sigmoid" (as the layer graph reads it, any case),
// per head for "sigmoid_head"; anything else is kUnknown with the type named in `err`.
inline OutputGate output_gate_form(const ::ge::AttentionSpec& a, std::string& err) {
    err.clear();
    if (!a.attention_output_gate) return OutputGate::kNone;
    if (detail::same_ascii_nocase(a.output_gate_type, "sigmoid")) return OutputGate::kPerElement;
    if (detail::same_ascii_nocase(a.output_gate_type, "sigmoid_head")) return OutputGate::kPerHead;
    err = "output gate type \"" + a.output_gate_type + "\" is not one of: sigmoid, sigmoid_head";
    return OutputGate::kUnknown;
}

// Gate columns a card's QKV projection carries for `q_heads_card` heads of `head_dim`.
constexpr uint32_t gate_cols(OutputGate g, uint32_t q_heads_card, uint32_t head_dim) noexcept {
    if (g == OutputGate::kPerElement) return q_heads_card * head_dim;
    return g == OutputGate::kPerHead ? q_heads_card : 0u;
}

struct MatJob {
    uint32_t k = 0u;  // input width (rows of the weight)
    uint32_t n = 0u;  // output width a card
};

struct DenseStagePlan {
    bool        valid          = false;
    bool        blocks_whole   = false;  // a card's FFN columns and the hidden width are whole weight blocks
    std::string why;                     // the refusal, or what is not whole
    uint32_t    tp             = 0u;
    uint32_t    hidden         = 0u;
    uint32_t    q_heads_card   = 0u;
    uint32_t    kv_heads_card  = 0u;
    uint32_t    kv_copies      = 0u;  // cards holding the same KV head (1 when the KV heads split)
    uint32_t    head_dim       = 0u;
    OutputGate  gate           = OutputGate::kNone;
    uint32_t    gate_cols_card = 0u;
    uint32_t    sums_per_layer = 0u;  // after O and after down, at TP above 1
    MatJob      qkv{};                // Q, K, V and the gate columns in one job
    MatJob      o{};
    MatJob      gate_up{};
    MatJob      down{};

    uint64_t weight_params_card() const noexcept {
        return uint64_t(qkv.k) * qkv.n + uint64_t(o.k) * o.n + uint64_t(gate_up.k) * gate_up.n +
               uint64_t(down.k) * down.n;
    }
    // BF16 bytes one sum carries for `rows` rows (0 on one card).
    uint64_t sum_bytes(uint32_t rows) const noexcept {
        return sums_per_layer > 0u ? uint64_t(rows) * hidden * 2u : 0u;
    }
};

namespace detail {
inline DenseStagePlan refuse(DenseStagePlan p, std::string why) {
    p.valid = false;
    p.why   = std::move(why);
    return p;
}

// Query and KV heads a card: KV heads split when there are at least as many as cards, else each is copied on
// tp / kv cards; either way a card's query heads all read KV heads it holds.
inline bool split_heads(DenseStagePlan& p, const ::ge::AttentionSpec& a, uint32_t tp) {
    const uint32_t nq = a.num_attention_heads, nkv = a.num_key_value_heads;
    if (nq == 0u || nkv == 0u || nq % nkv != 0u || nq % tp != 0u) return false;
    p.q_heads_card = nq / tp;
    if (nkv >= tp) {
        if (nkv % tp != 0u) return false;
        p.kv_heads_card = nkv / tp;
        p.kv_copies     = 1u;
    } else {
        if (tp % nkv != 0u || (nq / nkv) % p.q_heads_card != 0u) return false;
        p.kv_heads_card = 1u;
        p.kv_copies     = tp / nkv;
    }
    return true;
}
}  // namespace detail

// The plan of one dense layer of `spec` on one of `tp` cards; `weight_block` is the FP8 weight block width (0: no
// block check). Refused (valid false, reason in why) for no dense FFN, an activation other than swiglu, an unknown
// gate, or heads that do not split over `tp`. A card whose FFN columns cut a block stays valid with blocks_whole false.
inline DenseStagePlan dense_stage_plan(const ::ge::ModelGraphSpec& spec, uint32_t tp, uint32_t weight_block) {
    DenseStagePlan p{};
    p.tp     = tp;
    p.hidden = spec.hidden_size;
    const uint32_t inter = spec.ffn.dense_intermediate_size;
    if (tp == 0u || p.hidden == 0u) return detail::refuse(p, "dense stage: tp and hidden size must be above 0");
    if (inter == 0u || inter % tp != 0u) {
        return detail::refuse(p, "dense stage: dense intermediate size " + std::to_string(inter) +
                                     " does not split over " + std::to_string(tp) + " cards");
    }
    if (!detail::same_ascii_nocase(spec.ffn.activation, "swiglu")) {
        return detail::refuse(p, "dense stage: activation \"" + spec.ffn.activation + "\" is not swiglu");
    }
    std::string gerr;
    p.gate = output_gate_form(spec.attention, gerr);
    if (p.gate == OutputGate::kUnknown) return detail::refuse(p, "dense stage: " + gerr);
    if (!detail::split_heads(p, spec.attention, tp)) {
        return detail::refuse(p, "dense stage: " + std::to_string(spec.attention.num_attention_heads) + " query and " +
                                     std::to_string(spec.attention.num_key_value_heads) +
                                     " KV heads do not split over " + std::to_string(tp) + " cards");
    }
    const uint32_t hd = spec.attention.head_dim, inter_card = inter / tp;
    p.head_dim        = hd;
    p.gate_cols_card  = gate_cols(p.gate, p.q_heads_card, hd);
    p.qkv             = MatJob{p.hidden, (p.q_heads_card + 2u * p.kv_heads_card) * hd + p.gate_cols_card};
    p.o               = MatJob{p.q_heads_card * hd, p.hidden};
    p.gate_up         = MatJob{p.hidden, 2u * inter_card};
    p.down            = MatJob{inter_card, p.hidden};
    p.sums_per_layer  = tp > 1u ? 2u : 0u;
    p.valid           = true;
    p.blocks_whole    = weight_block == 0u || (inter_card % weight_block == 0u && p.hidden % weight_block == 0u);
    if (!p.blocks_whole) {
        p.why = "dense stage: " + std::to_string(inter_card) + " FFN columns a card or hidden " +
                std::to_string(p.hidden) + " cut a weight block of " + std::to_string(weight_block);
    }
    return p;
}

}  // namespace banz::core::ffn
