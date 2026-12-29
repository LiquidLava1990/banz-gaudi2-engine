// SPDX-License-Identifier: Apache-2.0
#pragma once
// Which routed experts a rank runs, and the matrix shape keys of the expert loop.

#include "banz/core/experts/experts_deps.hpp"
#include "banz/core/experts/hot_decode.hpp"
#include "banz/core/experts/hot_interleave.hpp"
#include "banz/core/experts/mid_body.hpp"
#include "banz/mme_job_range.hpp"
#include "banz/native_mme_desc.hpp"
#include "banz/step_executor.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <functional>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#endif

namespace banz::core::experts {

// The routed experts one rank's CompactMoE plan runs, and how the router's picks map to them.
//   EP pack:         the whole experts e % world == rank, local l = e / world (96 x 2304 at TP4).
//   TP-sharded pack: every expert at this rank's 1 / world slice of the intermediate, local l = e (384 x 576 at
//                    TP4): one owner world, rank 0. A rank computes w2_r(SwiGLU(w1_r x, w3_r x)) for every pick and
//                    the layer's ffn_allreduce sums the ranks' partials. The work a rank does equals EP4's (4 x the
//                    experts at 1 / 4 the width) and is the same on every rank.
struct CompactMoeOwner {
    uint32_t world      = 1u;  // the picks are split over this many owners: this rank takes e % world == rank
    uint32_t rank       = 0u;
    uint32_t n_local    = 0u;  // experts this rank runs
    uint32_t inter      = 0u;  // intermediate width of each on this rank
    bool     tp_sharded = false;

    static CompactMoeOwner of(const ::ge::LayerGraph& graph, uint32_t rank, uint32_t world) noexcept {
        const MoeRankShard shard = moe_rank_shard(graph);
        if (shard.tp_sharded_moe) {
            return CompactMoeOwner{1u, 0u, static_cast<uint32_t>(shard.moe_local_experts),
                                   static_cast<uint32_t>(shard.moe_local_inter), true};
        }
        const auto&    moe = graph.spec().ffn.moe;
        const uint32_t w   = std::max(1u, world);
        return CompactMoeOwner{w, rank, moe.n_routed_experts / w, moe.moe_intermediate_size, false};
    }

    // Local index of global expert `e` on this rank, -1 when another rank owns it.
    int32_t local_of(int32_t e) const noexcept {
        if (e < 0 || world == 0u || static_cast<uint32_t>(e) % world != rank) return -1;
        const uint32_t l = static_cast<uint32_t>(e) / world;
        return l < n_local ? static_cast<int32_t>(l) : -1;
    }

    // The BF16 expand of the dense tiles unpacks whole 256 wide tiles only, so a slice that ends in a 64 wide tail
    // (576) runs through the FP8 unpack (banz_dsv4_mxfp4_unpack_sram_f8_pc has the tail) or not at all.
    bool needs_fp8() const noexcept { return (inter % 256u) != 0u; }

    // The FP8 MME path takes this geometry: hidden in whole 256 wide tiles, the intermediate those or a 64 wide tail.
    bool fp8_dims_ok(uint32_t hidden) const noexcept { return (hidden % 256u) == 0u && fp8_chan_k_ok(inter); }
};

// One bucket height's compact GEMM shapes, from the dense tile's shape `sample`:
//   up   (w1 or w3) [m, hidden] x [hidden, inter], C rows 2 x inter apart (gate and up side by side in moe_gu)
//   down (w2)       [m, inter]  x [inter, hidden]
inline ::ge::MmeShapeKey compact_moe_up_key(::ge::MmeShapeKey sample, uint32_t m, uint32_t hidden,
                                            uint32_t inter) noexcept {
    sample.m            = m;
    sample.k            = hidden;
    sample.n            = inter;
    sample.batch        = 1u;
    sample.a_row_stride = 0u;
    sample.c_row_stride = 2u * inter;
    return sample;
}

inline ::ge::MmeShapeKey compact_moe_down_key(::ge::MmeShapeKey sample, uint32_t m, uint32_t hidden,
                                              uint32_t inter) noexcept {
    sample.m            = m;
    sample.k            = inter;
    sample.n            = hidden;
    sample.batch        = 1u;
    sample.a_row_stride = 0u;
    sample.c_row_stride = 0u;
    return sample;
}

} // namespace banz::core::experts
