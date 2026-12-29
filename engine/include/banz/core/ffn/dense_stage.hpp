// The dense FFN stage of a layer without experts: gate and up projections split by columns over the cards, the gated
// activation on each card's columns, down split by rows, one all-reduce of the hidden width. FP8 weights in blocks of
// `block` x `block` with one fp32 scale a block (banz_pack.py block 128), so a card takes whole blocks of columns;
// where the blocks do not divide by the cards the first cards take one block more (the widest card sets the step).
// Activation kernel mode of kernels/src/swiglu_bf16.c: 0 SwiGLU (silu, swiglu), 1 GeGLU (gelu_pytorch_tanh, geglu).
// Model free: every number comes from the spec (hidden_size, ffn.dense_intermediate_size, ffn.activation).
#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace banz::core {

struct DenseStageInput {
    uint32_t    hidden = 0u;
    uint32_t    ffn    = 0u;
    std::string activation;
    uint32_t    cards  = 0u;
    uint32_t    block  = 128u;
};

struct DenseStageCard {
    uint32_t ffn_begin    = 0u;  // first FFN column of this card
    uint32_t ffn_cols     = 0u;
    uint64_t weight_bytes = 0u;  // gate, up and down values in FP8 plus their block scales
};

struct DenseStagePlan {
    std::vector<DenseStageCard> card;
    bool     even              = true;
    uint32_t act_mode          = 0u;
    uint32_t widest_cols       = 0u;
    uint32_t all_reduce_values = 0u;  // values a row the all-reduce sums (the hidden width)
};

namespace dense_stage_detail {

inline bool act_mode_of(const std::string& act, uint32_t& mode) noexcept {
    if (act == "silu" || act == "swiglu") return (mode = 0u, true);
    if (act == "gelu_pytorch_tanh" || act == "geglu") return (mode = 1u, true);
    return false;
}

inline uint64_t blocks_of(uint64_t n, uint64_t block) noexcept { return (n + block - 1u) / block; }

// FP8 values and fp32 block scales of gate and up (cols x hidden each) and down (hidden x cols).
inline uint64_t card_weight_bytes(uint64_t hidden, uint64_t cols, uint64_t block) noexcept {
    const uint64_t one = hidden * cols + blocks_of(hidden, block) * blocks_of(cols, block) * 4u;
    return 3u * one;
}

inline bool check(const DenseStageInput& in, uint32_t& mode, std::string& err) {
    if (in.cards == 0u) return (err = "dense stage: 0 cards", false);
    if (in.block == 0u) return (err = "dense stage: block of 0", false);
    if (!act_mode_of(in.activation, mode)) return (err = "dense stage: no kernel mode for activation " + in.activation, false);
    if (in.hidden == 0u || in.hidden % in.block != 0u) {
        return (err = "dense stage: hidden " + std::to_string(in.hidden) + " is not whole blocks of " + std::to_string(in.block), false);
    }
    if (in.ffn % in.block != 0u || in.ffn / in.block < in.cards) {
        return (err = "dense stage: ffn " + std::to_string(in.ffn) + " gives " + std::to_string(in.ffn / in.block) +
                      " whole blocks for " + std::to_string(in.cards) + " cards", false);
    }
    return true;
}

}  // namespace dense_stage_detail

// The plan of `in`. False with `err` for 0 cards, an activation without a kernel mode, a hidden width or FFN width
// that is not whole blocks, or fewer FFN blocks than cards.
inline bool make_dense_stage_plan(const DenseStageInput& in, DenseStagePlan& out, std::string& err) {
    uint32_t mode = 0u;
    if (!dense_stage_detail::check(in, mode, err)) return false;
    const uint32_t blocks = in.ffn / in.block;
    const uint32_t base   = blocks / in.cards;
    const uint32_t extra  = blocks % in.cards;
    DenseStagePlan plan{};
    plan.act_mode          = mode;
    plan.even              = extra == 0u;
    plan.all_reduce_values = in.hidden;
    uint32_t col           = 0u;
    for (uint32_t c = 0u; c < in.cards; ++c) {
        DenseStageCard card{};
        card.ffn_begin    = col;
        card.ffn_cols     = (base + (c < extra ? 1u : 0u)) * in.block;
        card.weight_bytes = dense_stage_detail::card_weight_bytes(in.hidden, card.ffn_cols, in.block);
        col += card.ffn_cols;
        plan.widest_cols = card.ffn_cols > plan.widest_cols ? card.ffn_cols : plan.widest_cols;
        plan.card.push_back(card);
    }
    out = std::move(plan);
    return true;
}

}  // namespace banz::core
