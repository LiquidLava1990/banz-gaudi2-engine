// SPDX-License-Identifier: Apache-2.0
#pragma once
// The attention numbers the prompt matrix attention plans with, read once from the model's spec (no model part here).
// One key tile holds key_tile keys of head_dim values and serves `heads` query heads of one card, so a tile's matrix
// rows are query rows x heads. shared_kv: one latent row per key is K and V (an MLA spec run absorbed); otherwise a
// value tile of the same size sits next to each key tile.

#include "banz/layer_graph.hpp"

#include <algorithm>
#include <cstdint>

namespace banz::core {

struct MmeAttnShape {
    uint32_t heads     = 0u;  // query heads one key tile serves on this card
    uint32_t head_dim  = 0u;  // values a key (and value) row holds
    uint32_t key_tile  = 0u;  // keys a tile (a multiple of 32: one mask bit a key)
    bool     shared_kv = false;

    constexpr bool valid() const noexcept {
        return heads > 0u && head_dim > 0u && key_tile > 0u && key_tile % 32u == 0u;
    }
    friend constexpr bool operator==(const MmeAttnShape&, const MmeAttnShape&) = default;
};

// The shape of `a` on one of `tp` cards. Heads a card are counted as the graph compiler counts them (ceil(heads / tp));
// a key tile serves at most the query heads of one key head. An MLA spec (kv_lora_rank above 0) runs absorbed: head
// size kv_lora_rank, one shared latent key head. key_tile is the engine's choice, not a model number. Invalid (all
// zero) when tp or the head counts are zero.
inline MmeAttnShape mme_attn_shape_from_spec(const ::ge::AttentionSpec& a, uint32_t tp, uint32_t key_tile) noexcept {
    MmeAttnShape s{};
    if (tp == 0u || a.num_attention_heads == 0u) return s;
    const bool     latent     = a.kv_lora_rank > 0u;
    const uint32_t key_heads  = latent ? 1u : a.num_key_value_heads;
    if (key_heads == 0u) return s;
    const uint32_t heads_card = (a.num_attention_heads + tp - 1u) / tp;
    s.heads     = std::max(1u, std::min(heads_card, a.num_attention_heads / key_heads));
    s.head_dim  = latent ? a.kv_lora_rank : a.head_dim;
    s.key_tile  = key_tile;
    s.shared_kv = latent;
    return s;
}

}  // namespace banz::core
