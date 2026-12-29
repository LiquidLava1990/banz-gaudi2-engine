// SPDX-License-Identifier: Apache-2.0
#pragma once
// A decode step of ready made chains (any model of hyper connection stages, a latent KV and routed experts): the sizes,
// the switches and the few per layer facts its rows read. The numbers are the model's; none stands here.

#include "banz/core/attention/mme_attn_shape.hpp"
#include "banz/core/chain/counted_layer.hpp"
#include "banz/core/scalar.hpp"
#include <algorithm>
#include <cstdint>

namespace banz::core::direct {

inline constexpr uint32_t kDirectDecodeFewRows            = 8u;
inline constexpr uint32_t kDirectDecodeCapSmall           = 8u;
inline constexpr uint32_t kDirectDecodeCapLarge           = 32u;
inline constexpr uint32_t kDirectDecodeMaxExactKSmall     = 22u; // Single-chain exact-K ceiling for b=6..8
inline constexpr uint32_t kDirectDecodeMaxExactKLarge     = 8u;  // Single-chain exact-K ceiling for cap=32 tier
inline constexpr uint32_t kDirectDecodeRouteAbiTwoTier    = 0x52543254u; // `ROUTE_ABI_TWO_TIER`: third published word
inline constexpr uint32_t kDirectDecodeMaxM8Slots         = 96u;
inline constexpr uint32_t kDirectDecodeMaxM32Slots        = 96u;
inline constexpr uint32_t kDirectDecodeTwoTierMinRows     = 24u; // Row buckets routed through the cap=8 + cap=32 tiers
inline constexpr uint32_t kDirectDecodeRouteFlagTwoTier   = 64u; // `ROUTE_FLAG_TWO_TIER` of `route_rmw_i32`
inline constexpr uint32_t kDirectDecodeDefaultTpcCores    = 24u;
inline constexpr uint64_t kDirectDecodeSramAlignBytes     = 256ULL;
inline constexpr uint64_t kDirectDecodeSramReservedBottom = 256ULL * 1024ULL;       // 256 KiB SCAL bottom guard
inline constexpr uint64_t kDirectDecodeMaxSramBytes       = 47ULL * 1024ULL * 1024ULL; // 47 MiB strict cap

inline constexpr bool direct_decode_few_rows(uint32_t rows) noexcept {
    return rows > 0u && rows <= kDirectDecodeFewRows;
}

inline constexpr uint64_t dd_align_up(uint64_t v, uint64_t align) noexcept {
    return (align == 0ULL) ? v : ((v + align - 1ULL) & ~(align - 1ULL));
}

// Route sets: `route_rmw_i32` takes at most 128 local experts a launch. An EP4 rank plans its 96
// experts as one set. A TP4-sharded rank holds all 384 and plans them as 4 contiguous sets of 96, each with tile
// tables and published counts of its own: set g's tables sit g table sizes past set 0's, its counts g x 16 B on.
inline constexpr uint32_t kDirectDecodeMaxRouteSets       = ::banz::core::chain::kCountedMaxSets;
inline constexpr uint64_t kDirectDecodeRouteSetCountBytes = ::banz::core::chain::kCountedSetBytes;

inline constexpr uint64_t dd_route_meta_table_bytes(uint32_t cap, uint32_t slots) noexcept {
    return dd_align_up(uint64_t(cap + 1u) * slots * 4ULL, 256ULL); // I32 [cap + 1, slots]
}
inline constexpr uint64_t dd_route_w_table_bytes(uint32_t cap, uint32_t slots) noexcept {
    return dd_align_up(uint64_t(cap) * slots * 4ULL, 256ULL); // FP32 [cap, slots]
}

inline constexpr uint32_t dd_ceil_div(uint32_t a, uint32_t b) noexcept {
    return ::banz::core::scalar::ceil_div_or_0(a, b);
}

inline uint32_t dd_f32_bits(float v) noexcept { return ::banz::core::scalar::f32_bits(v); }

inline constexpr uint32_t dd_align_up_64(uint32_t v) noexcept {
    return (v + 63u) & ~63u;
}

inline uint32_t dd_active_tpcs(uint32_t items, uint32_t max_tpcs = kDirectDecodeDefaultTpcCores) noexcept {
    return std::max(1u, std::min(items, max_tpcs));
}

// Per layer facts, a bit a layer.
struct LayerKinds {
    uint64_t compressed = 0ULL;  // reads a compressed KV beside its window
    uint64_t by_two     = 0ULL;  // of those, compressed 2 to 1 (else 1 to 1)
    uint64_t kv_source  = 0ULL;  // writes the compressed KV the layers after it read
    uint64_t head_fused = 0ULL;  // its attention chain begins with the hyper connection step of the layer before
    uint64_t starts_chain = 0ULL;  // the caller's table lookup runs ahead of it
    uint64_t index_source = 0ULL;  // writes an index of the keys the layers after it search
    uint64_t tapped       = 0ULL;  // a drafter reads its input rows

    static constexpr bool has(uint64_t set, uint32_t layer) noexcept { return layer < 64u && ((set >> layer) & 1ULL) != 0ULL; }
    constexpr uint32_t    compress_ratio(uint32_t layer) const noexcept {
        return !has(compressed, layer) ? 0u : has(by_two, layer) ? 2u : 1u;
    }
    constexpr bool is_kv_source(uint32_t layer) const noexcept { return has(kv_source, layer); }
    constexpr bool fuses_head(uint32_t layer) const noexcept { return has(head_fused, layer); }
};

// The switches the rows read; a model's own names set them.
struct ChainSwitches {
    bool inline_hc_small_b  = true;   // Inline hc_proj MME + sinkhorn for rows <= 8
    bool inline_hc_large_b  = true;   // Inline hc_proj MME + sinkhorn for rows >= 24
    bool dual_tile_comp_kv  = false;  // Optional split window + compressed MME tiles
    bool attn_compact       = true;   // collapse + norm + per-32 FP8 quant in one launch
    bool disjoint_tpc_cores = false;  // parallel small-grid TPC ops on core bands of their own (0, 6, 12, 18)
    bool smart_cache_inv    = false;  // selective TPC D/L/T cache invalidation (keeps I-cache + first-op rules intact)
    bool fused_tpc_ops      = false;  // fuse back-to-back serial TPC ops
    bool fused_sinkhorn     = false;  // fuse mhc_sinkhorn into the send and the experts' reduce
};

struct Dims {
    uint32_t num_layers         = 0u;
    uint32_t hidden_size        = 0u;
    uint32_t hc_mult            = 0u;
    uint32_t world_size         = 0u;
    uint32_t num_local_heads    = 0u;
    uint32_t head_dim           = 0u;
    uint32_t q_lora_rank        = 0u;
    uint32_t kv_lora_rank       = 0u;
    uint32_t qa_kv_dim          = 0u;
    uint32_t qb_dim             = 0u;
    uint32_t idx_q_dim          = 0u;
    uint32_t idx_head_dim       = 0u;
    uint32_t o_local_groups     = 0u;
    uint32_t o_group_in         = 0u;
    uint32_t o_lora_rank        = 0u;
    uint32_t wob_in             = 0u;
    uint32_t shared_inter       = 0u;
    uint32_t moe_inter          = 0u;
    uint32_t num_routed_experts = 0u;
    uint32_t local_experts      = 0u;
    // A sharded expert pack: the rank holds every expert, each at 1 / world of
    // the intermediate, instead of its share of whole ones. `moe_inter` stays the whole expert's width.
    bool     moe_tp_sharded     = false;
    uint32_t topk               = 0u;
    uint32_t rope_dim           = 0u;
    uint32_t kv_ring            = 0u;
    uint32_t kv_slots           = 0u;
    uint32_t window_buf_cap     = 0u;
    uint32_t comp_tile_w        = 0u;
    uint32_t max_rope_seq       = 0u;
    float    rms_norm_eps       = 0.0f;
    float    hc_rms_eps         = 0.0f;
    float    hc_pre_eps         = 0.0f;
    float    hc_sinkhorn_eps    = 0.0f;
    float    hc_post_mult       = 0.0f;
    uint32_t hc_sinkhorn_iters  = 0u;
    float    softmax_scale      = 0.0f;
    float    swiglu_limit       = 0.0f;
    float    gate_temp          = 0.0f;
    float    route_scale        = 0.0f;
    // The matrix attention's numbers, from the model's spec and card count (mme_attn_shape_from_spec).
    MmeAttnShape mme_attn{0u, 0u, 0u, false};
    LayerKinds   layers{};

    // Intermediate width this rank holds of a routed expert: the whole width, or 1 / world of it (sharded).
    constexpr uint32_t rank_moe_inter() const noexcept {
        return moe_tp_sharded ? moe_inter / std::max(1u, world_size) : moe_inter;
    }
    // Routed experts this rank holds: its share (`e % world == rank`) or all (sharded, local id == e).
    constexpr uint32_t rank_experts() const noexcept { return moe_tp_sharded ? num_routed_experts : local_experts; }
    // Global id of the rank's local expert `l`: `world * l + rank` or `l` itself (sharded).
    constexpr uint32_t expert_id(uint32_t rank, uint32_t l) const noexcept {
        return moe_tp_sharded ? l : world_size * l + rank;
    }
    // Route sets of `local_experts` the rank plans them in: 1, or as many as it takes (sharded).
    constexpr uint32_t route_sets() const noexcept {
        return moe_tp_sharded ? rank_experts() / std::max(1u, local_experts) : 1u;
    }
    // Ranks whose partial of an expert the FFN AllReduce sums: 1 (the owner) or `world` (sharded slices).
    constexpr uint32_t ranks_per_expert() const noexcept { return moe_tp_sharded ? world_size : 1u; }
    constexpr bool     moe_inter_tail64() const noexcept { return (rank_moe_inter() % 256u) == 64u; }

    constexpr uint64_t rmw_matrix_bytes() const noexcept {
        return static_cast<uint64_t>(rank_moe_inter()) * static_cast<uint64_t>(hidden_size);
    }
};

} // namespace banz::core::direct
