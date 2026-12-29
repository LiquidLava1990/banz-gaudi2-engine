// KV bytes a token from a model spec: the packed K and V of every attention layer plus their group scales
// (kv_cache.dtype and kv_cache.scale_dtype). The core KV pool copy sizes its pages with it; a runner's own KV arena is
// checked against it by a test, so the spec and the runner cannot drift apart unseen.
#pragma once

#include "banz/core/kv_card_bytes.hpp"
#include "banz/layer_graph.hpp"

#include <charconv>
#include <cstdint>
#include <string>
#include <string_view>

namespace banz::core {

struct KvTokenBytes {
    uint32_t layers = 0u;  // attention layers holding a K and a V
    uint32_t heads  = 0u;  // KV heads
    uint64_t quant  = 0u;  // packed K (or V) bytes a token in one layer
    uint64_t scale  = 0u;  // K (or V) scale bytes a token in one layer

    uint64_t per_token() const noexcept { return 2ull * layers * (quant + scale); }

    // K, K scales, V and V scales of every layer for `tokens` tokens, each buffer rounded up to `align` bytes.
    uint64_t arena_bytes(uint64_t tokens, uint64_t align) const noexcept {
        const auto up = [align](uint64_t b) { return align > 1u ? (b + align - 1u) / align * align : b; };
        return 2ull * layers * (up(quant * tokens) + up(scale * tokens));
    }
};

// Bytes of one scale: 4 for "fp32", 2 for "bf16", 0 for anything else.
inline uint32_t kv_scale_width(std::string_view scale_dtype) noexcept {
    if (scale_dtype == "fp32") return 4u;
    return scale_dtype == "bf16" ? 2u : 0u;
}

// Bits a value and values a scale: int4_symmetric_group<N> is 4 bits with one scale per N values, fp8* 8 bits and
// bf16 16 bits without scales. False for any other dtype.
inline bool kv_dtype_bits(std::string_view dtype, uint32_t& bits, uint32_t& group) noexcept {
    constexpr std::string_view kInt4 = "int4_symmetric_group";
    group                            = 0u;
    bits                             = dtype == "bf16" ? 16u : dtype.starts_with("fp8") ? 8u : 0u;
    if (bits != 0u || !dtype.starts_with(kInt4)) return bits != 0u;
    const std::string_view n   = dtype.substr(kInt4.size());
    const auto             res = std::from_chars(n.data(), n.data() + n.size(), group);
    bits                       = 4u;
    return res.ec == std::errc() && res.ptr == n.data() + n.size() && group > 0u;
}

// The KV of `spec` a token: its attention layers, KV heads and head width in kv_cache.dtype with scales of
// kv_cache.scale_dtype. False with `err` for a dtype or scale width this does not know, or a head that does not
// split into whole groups.
inline bool kv_token_bytes(const ge::ModelGraphSpec& spec, KvTokenBytes& out, std::string& err) {
    const ge::KvCacheSpec& kv    = spec.kv_cache;
    uint32_t               bits  = 0u;
    uint32_t               group = 0u;
    if (!kv_dtype_bits(kv.dtype, bits, group)) return (err = "kv bytes: no layout for kv_cache.dtype " + kv.dtype, false);
    const uint32_t width  = kv_scale_width(kv.scale_dtype);
    const uint64_t values = uint64_t(spec.attention.num_key_value_heads) * spec.attention.head_dim;
    if (group > 0u && width == 0u) return (err = "kv bytes: no width for kv_cache.scale_dtype " + kv.scale_dtype, false);
    if (values == 0u || spec.layer_schedule.attention_layers.empty() || (group > 0u && values % group != 0u)) {
        return (err = "kv bytes: " + std::to_string(values) + " KV values a layer, " +
                      std::to_string(spec.layer_schedule.attention_layers.size()) + " attention layers, group " +
                      std::to_string(group),
                false);
    }
    out.layers = uint32_t(spec.layer_schedule.attention_layers.size());
    out.heads  = spec.attention.num_key_value_heads;
    out.quant  = values * bits / 8u;
    out.scale  = group > 0u ? values / group * width : 0u;
    return true;
}

// The pool copy's page shape: `page_tokens` tokens of this KV a page and `slot_fixed` bytes a slot outside the pages.
inline KvShape kv_page_shape(const KvTokenBytes& kv, uint32_t page_tokens, uint64_t slot_fixed) noexcept {
    KvShape s{};
    s.page_tokens      = page_tokens;
    s.page_bytes       = kv.per_token() * page_tokens;
    s.kv_heads         = kv.heads;
    s.slot_fixed_bytes = slot_fixed;
    return s;
}

}  // namespace banz::core
