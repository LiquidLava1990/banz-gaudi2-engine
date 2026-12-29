#pragma once
// Head shards of a key index layer, for the head split prompt piece.
//  - gather_head_shards: every card holds every head group of a tensor split over the heads. Its own group stays
//    where the loader put it (aliased, no copy); the peers' groups land in one take of (world - 1) shards, in rank
//    order with its own skipped, filled by one gather call. World 1 holds its own group only.
// Model agnostic: sizes and addresses only. A refusal says why.

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace banz::core::key_search {

using TakeBytesFn = std::function<uint64_t(uint64_t bytes)>;
using GatherSlotsFn =
    std::function<bool(uint32_t rank, uint64_t local_src, const std::vector<uint64_t>& dst, uint64_t bytes, std::string* err)>;

inline bool gather_head_shards(uint32_t world, uint32_t rank, uint64_t local_src, uint64_t shard_bytes,
                               const TakeBytesFn& take, const GatherSlotsFn& gather, std::vector<uint64_t>& out,
                               std::string* err) {
    auto refuse = [&](const std::string& why) {
        if (err != nullptr) *err = "rows split shards: " + why;
        return false;
    };
    out.clear();
    if (world == 0u) return refuse("world 0");
    if (rank >= world) return refuse("rank " + std::to_string(rank) + " outside world " + std::to_string(world));
    out.assign(world, 0ULL);
    if (shard_bytes == 0ULL || local_src == 0ULL) return true;
    out[rank] = local_src;
    if (world == 1u) return true;
    if (!take || !gather) return refuse("no take or gather");
    const uint64_t peer_base = take(uint64_t(world - 1u) * shard_bytes);
    if (peer_base == 0ULL) {
        return refuse("no room for " + std::to_string(uint64_t(world - 1u) * shard_bytes) + " bytes of peer shards");
    }
    std::vector<uint64_t> dst(world, 0ULL);
    uint32_t peer = 0u;
    for (uint32_t g = 0u; g < world; ++g) {
        if (g == rank) continue;
        out[g] = dst[g] = peer_base + uint64_t(peer++) * shard_bytes;
    }
    return gather(rank, local_src, dst, shard_bytes, err);
}

}  // namespace banz::core::key_search
