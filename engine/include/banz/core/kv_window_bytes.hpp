// KV bytes of a model whose window layers (layer_schedule.sliding_attention_layers, attention.sliding_window_size)
// keep only their last window of keys: full layers keep pages for every token, window layers a ring of the window
// plus the rows a step writes ahead, held as fixed bytes a slot (KvShape::slot_fixed_bytes). A spec without window
// layers gives exactly kv_token_bytes and kv_page_shape. Model free: every number comes from the spec.
#pragma once

#include "banz/core/attention/window_ring.hpp"
#include "banz/core/kv_token_bytes.hpp"

#include <cstdint>
#include <set>
#include <string>

namespace banz::core {

struct KvWindowSplit {
    KvTokenBytes full{};                 // the full layers, as the core formula counts them
    uint32_t     window_layers      = 0u;
    uint32_t     window_tokens      = 0u;  // attention.sliding_window_size, 0 without window layers
    uint64_t     window_layer_token = 0u;  // K and V bytes a token of one window layer, scales included
};

namespace kv_window_detail {

// The window layers of `spec`, checked against its attention layers. False with `err` on a stray or repeated layer.
inline bool window_layers(const ge::ModelGraphSpec& spec, uint32_t& count, std::string& err) {
    const std::set<uint32_t> attn(spec.layer_schedule.attention_layers.begin(), spec.layer_schedule.attention_layers.end());
    std::set<uint32_t>       seen;
    for (uint32_t layer : spec.layer_schedule.sliding_attention_layers) {
        if (attn.count(layer) == 0u) return (err = "kv window: layer " + std::to_string(layer) + " is not an attention layer", false);
        if (!seen.insert(layer).second) return (err = "kv window: layer " + std::to_string(layer) + " listed twice", false);
    }
    count = static_cast<uint32_t>(seen.size());
    return true;
}

}  // namespace kv_window_detail

// Split `spec`'s KV into full layers and window layers. False with `err` for what kv_token_bytes refuses or a window
// layer list that does not fit the attention layers.
inline bool kv_window_split(const ge::ModelGraphSpec& spec, KvWindowSplit& out, std::string& err) {
    KvTokenBytes all{};
    if (!kv_token_bytes(spec, all, err)) return false;
    uint32_t win = 0u;
    if (spec.attention.sliding_window_size > 0u && !kv_window_detail::window_layers(spec, win, err)) return false;
    out                    = KvWindowSplit{};
    out.full               = all;
    out.full.layers        = all.layers - win;
    out.window_layers      = win;
    out.window_tokens      = win > 0u ? spec.attention.sliding_window_size : 0u;
    out.window_layer_token = 2ull * (all.quant + all.scale);
    return true;
}

// Bytes of the rings one slot holds over all window layers: each ring is the window plus `rows_a_step` rows written
// ahead less one, rounded up to whole pages of `page_tokens` (attention::make_window_ring). 0 without window layers.
inline uint64_t kv_window_ring_bytes(const KvWindowSplit& w, uint32_t rows_a_step, uint32_t page_tokens) noexcept {
    if (w.window_layers == 0u) return 0u;
    const attention::WindowRing ring = attention::make_window_ring(w.window_tokens, rows_a_step, page_tokens);
    return ring.valid() ? w.window_layer_token * w.window_layers * ring.ring_rows : 0u;
}

// KV bytes of one chat of `context` tokens on all cards: the full layers' tokens plus the whole rings of its slot.
inline uint64_t kv_window_chat_bytes(const KvWindowSplit& w, uint64_t context, uint32_t rows_a_step,
                                     uint32_t page_tokens) noexcept {
    return w.full.per_token() * context + kv_window_ring_bytes(w, rows_a_step, page_tokens);
}

// The pool's page shape: pages of `page_tokens` hold the full layers; the rings join `slot_fixed` as fixed bytes a slot.
inline KvShape kv_window_page_shape(const KvWindowSplit& w, uint32_t page_tokens, uint32_t rows_a_step,
                                    uint64_t slot_fixed) noexcept {
    KvShape s = kv_page_shape(w.full, page_tokens, slot_fixed);
    s.slot_fixed_bytes += kv_window_ring_bytes(w, rows_a_step, page_tokens);
    return s;
}

}  // namespace banz::core
