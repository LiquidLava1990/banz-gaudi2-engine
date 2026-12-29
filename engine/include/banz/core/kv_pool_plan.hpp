// SPDX-License-Identifier: Apache-2.0
#pragma once
// BANZ_CORE_KV_POOL=1 (off by default): the size of a serve's shared chat pool from core data. The owner's floor of the
// card layout comes first, the rest of card memory goes to everything else. The switch includes the unified pool
// (BANZ_UNIFIED_KV_POOL=1). The KV shape and the pool size's switch name come from the model.
#include "banz/core/kv_card_bytes.hpp"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>

namespace banz::core::kv_plan {

inline constexpr const char* kEnvSwitch = "BANZ_CORE_KV_POOL";

inline bool on(const char* sw) noexcept { return sw != nullptr && std::strcmp(sw, "1") == 0; }

struct PoolPlan {
    uint64_t tokens           = 0u;  // shared pool tokens
    uint64_t floor            = 0u;  // the owner's floor of the layout
    uint64_t card_bytes       = 0u;  // one card: pool pages plus the window rings of every slot
    uint64_t floor_card_bytes = 0u;  // one card: the pages of the owner's floor for this shape (0: no floor)
};

// The card layout of `world` cards: experts split over two or more cards.
inline banz::core::LayoutKey layout(uint32_t world) noexcept {
    return {world >= 2u ? banz::core::LayoutKind::kExpert : banz::core::LayoutKind::kTensor, world};
}

// The shared pool with the switch on: `unified` is BANZ_UNIFIED_KV_POOL, `tokens` the text of the switch `tokens_name` (unset: the
// owner's floor of the layout, or every slot's whole room where there is none). False with `err` for the unified pool
// switched off beside it, a size that is not a count, or a pool below the floor. Card bytes follow `kv`, the model's
// own KV shape.
inline bool plan_pool(const char* unified, const char* tokens_name, const char* tokens, uint32_t world, uint32_t slots, uint32_t positions,
                      const banz::core::KvShape& kv, PoolPlan& out, std::string& err) {
    if (unified != nullptr && std::strcmp(unified, "0") == 0) {
        return (err = "BANZ_CORE_KV_POOL=1 includes the unified KV pool: remove BANZ_UNIFIED_KV_POOL=0", false);
    }
    const banz::core::LayoutKey key = layout(world);
    out.floor                       = banz::core::owner_guaranteed_floor(key);
    out.tokens                      = out.floor > 0u ? out.floor : uint64_t(slots) * positions;
    if (tokens != nullptr && tokens[0] != '\0') {
        char* end  = nullptr;
        out.tokens = std::strtoull(tokens, &end, 10);
        if (*end != '\0') return (err = std::string(tokens_name) + "=" + tokens + " is not a count", false);
    }
    if (out.tokens < out.floor) {
        return (err = "BANZ_CORE_KV_POOL=1: a pool of " + std::to_string(out.tokens) + " tokens is below the " +
                      std::to_string(out.floor) + " token floor of " + banz::core::layout_name(key),
                false);
    }
    banz::core::CardLayout card{};
    if (!banz::core::make_layout(key, 0u, card, &err)) return false;
    out.card_bytes       = banz::core::pool_card_bytes(kv, card, out.tokens, slots);
    out.floor_card_bytes = banz::core::owner_floor_card_bytes(kv, key);
    return true;
}

}  // namespace banz::core::kv_plan
