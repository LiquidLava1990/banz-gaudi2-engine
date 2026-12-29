#pragma once
// Test oracle: the all-reduce choice rule as the four card kSob path ran it before the core exchange took it over
// (resolve_plan_for_payload and compute_rs_ag_shards_and_links at d119389), word for word, with the card count as a
// parameter. The core exchange choice (exchange_call_chunking, exchange_shard_links) must give these answers.

#include "banz/direct_roce_nic.hpp"
#include "banz/roce_inchain_doorbell.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace exchange_oracle {

// The members the rule read, under their old names.
struct Facts {
    uint32_t world              = 4u;
    size_t   rx_slot_bytes      = 0u;
    size_t   bf16_tx_slot_bytes = 0u;
    uint32_t provisioned_links  = 3u;
    uint32_t single_link_bytes  = 65536u;
    uint64_t rs_ag_min_bytes    = 262144u;
    bool     rs_ag_on           = false;  // rs_ag_ready_ && rs_ag_enabled_
};

// resolve_plan_for_payload after its size guards, with the BF16 wire pick given.
inline bool resolve(const Facts& f, bool is_fp32, bool use_bf16_wire, size_t numel, bool& out_use_rs_ag,
                    size_t& out_max_chunk_elems) {
    out_use_rs_ag       = false;
    out_max_chunk_elems = 0u;
    if (numel == 0u) return false;
    const uint32_t wire_elem_bytes = (is_fp32 && !use_bf16_wire) ? sizeof(float) : sizeof(uint16_t);
    const uint64_t wire_bytes64    = static_cast<uint64_t>(numel) * wire_elem_bytes;
    const size_t   base_slot_elems = f.rx_slot_bytes / wire_elem_bytes;
    if (base_slot_elems == 0u) return false;
    const bool want_rs_ag = f.rs_ag_on && wire_bytes64 >= f.rs_ag_min_bytes &&
                            numel >= static_cast<size_t>(f.world) * banz::kG2DetShardAlignElems;
    if (want_rs_ag) {
        const size_t aligned_slot = (base_slot_elems / banz::kG2DetShardAlignElems) * banz::kG2DetShardAlignElems;
        if (aligned_slot >= banz::kG2DetShardAlignElems) {
            out_use_rs_ag       = true;
            out_max_chunk_elems = aligned_slot * static_cast<size_t>(f.world);
            return true;
        }
    }
    out_max_chunk_elems = use_bf16_wire ? std::min<size_t>(base_slot_elems, f.bf16_tx_slot_bytes / sizeof(uint16_t))
                                        : base_slot_elems;
    return out_max_chunk_elems > 0u;
}

// compute_rs_ag_shards_and_links.
inline bool shards_and_links(const Facts& f, size_t chunk_numel, uint32_t elem_bytes,
                             std::array<banz::DeterministicArShard, ::ge::kMaxWorldSize>& out_shards,
                             uint32_t& out_active_links) {
    out_shards       = {};
    out_active_links = 0u;
    if (chunk_numel < static_cast<size_t>(f.world) * banz::kG2DetShardAlignElems) return false;
    const size_t max_shard_elems =
        banz::compute_deterministic_ar_shards(f.world, chunk_numel, out_shards, banz::kG2DetShardAlignElems);
    const uint64_t max_shard_bytes = static_cast<uint64_t>(max_shard_elems) * elem_bytes;
    if (max_shard_elems == 0u || max_shard_bytes > f.rx_slot_bytes || max_shard_bytes > 0xFFFFFFFFULL) return false;
    uint64_t min_shard_bytes = std::numeric_limits<uint64_t>::max();
    for (uint32_t r = 0u; r < f.world; ++r) {
        const uint64_t sb = out_shards[r].byte_count(elem_bytes);
        if (sb == 0ULL || sb > f.rx_slot_bytes || sb > 0xFFFFFFFFULL) return false;
        if (sb < min_shard_bytes) min_shard_bytes = sb;
    }
    out_active_links = banz::inchain_roce::select_adaptive_links_per_peer(static_cast<uint32_t>(min_shard_bytes),
                                                                          f.provisioned_links, f.single_link_bytes);
    return out_active_links >= 1u && out_active_links <= f.provisioned_links;
}

}  // namespace exchange_oracle
