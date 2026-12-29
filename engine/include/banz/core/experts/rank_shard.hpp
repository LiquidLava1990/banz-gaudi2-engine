// SPDX-License-Identifier: Apache-2.0
#pragma once
// The routed experts one rank holds and how wide its slice of each is, from the numbers of a spec or a compiled graph.

#include "banz/layer_graph.hpp"

#include <algorithm>
#include <cstdint>

namespace banz::core::experts {

inline constexpr const char* kTpShardedExperts = "tp_sharded_experts"; // ModelGraphSpec::sharding.ep_mode, TP-sharded
inline constexpr int64_t     kMoeScaleGroup    = 32;                   // values one E8M0 scale covers along K

struct MoeRankShard {
    bool    tp_sharded_moe    = false;
    int64_t world             = 1;
    int64_t rank              = 0;
    int64_t experts           = 0; // routed experts of the model
    int64_t moe_inter         = 0; // the whole expert's intermediate
    int64_t moe_local_experts = 0; // experts this rank holds
    int64_t moe_local_inter   = 0; // intermediate width this rank holds of each

    static constexpr MoeRankShard make(bool tp_sharded, int64_t world, int64_t rank, int64_t experts,
                                       int64_t inter) noexcept {
        const int64_t w = world < 1 ? 1 : world;
        return MoeRankShard{tp_sharded, w, rank, experts, inter, tp_sharded ? experts : experts / w,
                            tp_sharded ? inter / w : inter};
    }

    // Global id of local expert l: l itself when every rank holds every expert, else world * l + rank.
    constexpr int64_t expert_id(int64_t l) const noexcept { return tp_sharded_moe ? l : world * l + rank; }

    // Local index of global expert `gid` on this rank, -1 when the rank does not hold it.
    constexpr int64_t local_of(int64_t gid) const noexcept {
        if (gid < 0 || gid >= experts) return -1;
        if (tp_sharded_moe) return gid;
        return gid % world == rank ? gid / world : -1;
    }

    // Every rank that holds a slice of an expert adds to its output; an EP rank owns it alone.
    constexpr int64_t ranks_per_expert() const noexcept { return tp_sharded_moe ? world : 1; }

    constexpr int64_t w2_bytes_k() const noexcept { return moe_local_inter / 2; }               // 288 at 576
    constexpr int64_t w2_scales_k() const noexcept { return moe_local_inter / kMoeScaleGroup; } // 18 at 576
    constexpr bool    k_tail64() const noexcept { return moe_local_inter % 256 == 64; }
};

// From a spec, before any graph is compiled.
inline MoeRankShard moe_rank_shard(const ::ge::ModelGraphSpec& spec, uint32_t world, uint32_t rank) {
    const bool tp_sharded = spec.sharding.ep_mode == kTpShardedExperts && world > 1u;
    return MoeRankShard::make(tp_sharded, std::max<uint32_t>(1u, world), rank, spec.ffn.moe.n_routed_experts,
                              spec.ffn.moe.moe_intermediate_size);
}

// The routed experts the graph's rank holds: world * l + rank at the whole intermediate under EP (96 x 2304 at TP4),
// every expert at a 1 / world slice of it under kTpShardedExperts (384 x 576 at TP4).
inline MoeRankShard moe_rank_shard(const ::ge::LayerGraph& graph) {
    return moe_rank_shard(graph.spec(), graph.world_size(), graph.options().rank);
}

} // namespace banz::core::experts
