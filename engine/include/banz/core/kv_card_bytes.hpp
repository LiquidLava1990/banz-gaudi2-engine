#pragma once
// Card memory of chat KV for any model and card layout, from the spec's shape (header only, so a serve file uses it
// without the slot pool's library): bytes of one chat on one card, of a shared pool, and the owner's floor of the
// guaranteed pool.
#include "banz/core/kv_page_pool.hpp"
#include "banz/core/parts_registry.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>

namespace banz::core {

// KV of one chat as the spec gives it. Page bytes cover every KV pool and every KV head of one page.
struct KvShape {
    uint32_t page_tokens      = 128u;
    uint64_t page_bytes       = 0u;  // one page, all pools, all KV heads
    uint32_t kv_heads         = 1u;  // heads the bytes split over across cards; 1 = copied on every card
    uint64_t slot_fixed_bytes = 0u;  // a slot's rows outside the pages (window rings, recurrent state), all heads
};

// Card memory of one chat of `tokens` tokens on one card.
struct ChatCardBytes {
    uint64_t pages = 0u;
    uint64_t fixed = 0u;
    uint64_t total = 0u;
};

namespace kv_bytes_detail {

constexpr uint64_t ceil_div(uint64_t a, uint64_t b) noexcept { return b == 0u ? 0u : (a + b - 1u) / b; }

inline uint32_t pages_of(uint64_t tokens, uint32_t page_tokens) noexcept {
    return static_cast<uint32_t>(std::min<uint64_t>(ceil_div(tokens, page_tokens), std::numeric_limits<uint32_t>::max()));
}

}  // namespace kv_bytes_detail

inline uint32_t kv_heads_per_card(const KvShape& shape, const CardLayout& layout) noexcept {
    const uint32_t heads = std::max(shape.kv_heads, 1u);
    const uint32_t ways  = std::max(layout.tensor_ways, 1u);
    return heads <= ways ? 1u : static_cast<uint32_t>(kv_bytes_detail::ceil_div(heads, ways));
}

namespace kv_bytes_detail {

// One card's share of `bytes` that cover every KV head.
inline uint64_t card_share(uint64_t bytes, const KvShape& shape, const CardLayout& layout) noexcept {
    return ceil_div(bytes * kv_heads_per_card(shape, layout), std::max(shape.kv_heads, 1u));
}

}  // namespace kv_bytes_detail

inline uint64_t card_page_bytes(const KvShape& shape, const CardLayout& layout) noexcept {  // 4 KiB aligned
    return kvpool::align_up_bytes(kv_bytes_detail::card_share(shape.page_bytes, shape, layout), kvpool::kHbmPageAlignBytes);
}

inline ChatCardBytes chat_card_bytes(const KvShape& shape, const CardLayout& layout, uint32_t tokens) noexcept {
    ChatCardBytes b{};
    b.pages = uint64_t(kv_bytes_detail::pages_of(tokens, shape.page_tokens)) * card_page_bytes(shape, layout);
    b.fixed = kv_bytes_detail::card_share(shape.slot_fixed_bytes, shape, layout);
    b.total = b.pages + b.fixed;
    return b;
}

// One card's KV for `chats` slots sharing a pool of `pool_tokens` tokens.
inline uint64_t pool_card_bytes(const KvShape& shape, const CardLayout& layout, uint64_t pool_tokens, uint32_t chats) noexcept {
    return uint64_t(kv_bytes_detail::pages_of(pool_tokens, shape.page_tokens)) * card_page_bytes(shape, layout) +
           uint64_t(chats) * kv_bytes_detail::card_share(shape.slot_fixed_bytes, shape, layout);
}

// The owner's floors of the guaranteed pool, in tokens, one row a card layout: data, the least a pool setting may ask
// for. A layout without a row has none. The card bytes of a floor follow each model's spec (owner_floor_card_bytes).
struct GuaranteedFloor {
    LayoutKey layout{};
    uint64_t  tokens = 0u;
};
inline constexpr GuaranteedFloor kOwnerFloors[] = {
    {{LayoutKind::kTensor, 4u}, 1638400u},  // owner 12-23 2:4x: 1.6 M tokens of hot chat memory on four cards
    {{LayoutKind::kExpert, 4u}, 1638400u},  // the same four cards with experts split (a four card serve of any model)
};

// The owner's floor of `layout`, 0 where there is none.
inline uint64_t owner_guaranteed_floor(LayoutKey layout) noexcept {
    for (const GuaranteedFloor& f : kOwnerFloors) {
        if (f.layout == layout) return f.tokens;
    }
    return 0u;
}

// One card's pages of the owner's floor of `layout` for a model of `shape` (rings not counted), 0 where there is none.
inline uint64_t owner_floor_card_bytes(const KvShape& shape, LayoutKey layout) noexcept {
    CardLayout card{};
    if (!make_layout(layout, 0u, card, nullptr)) return 0u;
    return pool_card_bytes(shape, card, owner_guaranteed_floor(layout), 0u);
}

}  // namespace banz::core
