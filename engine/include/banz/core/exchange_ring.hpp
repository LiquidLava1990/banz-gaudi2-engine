#pragma once
// Core exchange between cards: the transport choices of one all-reduce call, for any card count. Which receive ring a
// call takes (a small ring of many small banks for one small one hop chunk, else the large ring), the HBM a ring needs,
// and whether a one hop chunk is first staged into the ring's send slot (TX stage), so the network reads a slot no
// later step writes. Pure functions of their arguments, so every card of a group makes the same choice.
// Room left for the plan-hold rule ("a buffer that is still being sent is never reused"): the fact that an op returns
// before its sends are done joins ExchangeTxFacts when that rule moves here; nothing below assumes the sends are done
// when a call returns.

#include <cstdint>

namespace banz::core {

// The HBM of one ring: a receive slot for each peer in each bank, and one send slot a bank.
struct ExchangeRingBudget {
    uint64_t rx_bytes    = 0u;
    uint64_t tx_bytes    = 0u;
    uint64_t total_bytes = 0u;
};

// The budget of a ring of `banks` banks of `slot_bytes` over `ways` cards; one card has no peer, so no receive slot.
constexpr ExchangeRingBudget exchange_ring_budget(uint32_t ways, uint32_t banks, uint64_t slot_bytes) noexcept {
    const uint64_t peers = ways > 1u ? uint64_t(ways - 1u) : 0u;
    const uint64_t rx    = uint64_t(banks) * peers * slot_bytes;
    const uint64_t tx    = uint64_t(banks) * slot_bytes;
    return ExchangeRingBudget{rx, tx, rx + tx};
}

// The small ring takes a call only when it is on, the call goes one hop (no scatter-gather) and its wire bytes are
// 1 to `small_max_bytes`; everything else stays on the large ring.
constexpr bool exchange_small_ring(uint64_t wire_bytes, bool scatter_gather, bool small_ring_on,
                                   uint64_t small_max_bytes) noexcept {
    return small_ring_on && !scatter_gather && wire_bytes > 0u && wire_bytes <= small_max_bytes;
}

// What decides a TX stage for one chunk.
struct ExchangeTxFacts {
    bool     bf16_wire      = false;  // an FP32 sum sent as BF16 (its cast writes the send buffer itself)
    bool     defer_reduce   = false;  // the sum runs later in the chain
    bool     scatter_gather = false;
    bool     tx_sync        = false;  // original source requires TX sync unless a private copy replaces it
    bool     stage_on       = false;  // switched on
    bool     stage_ready    = false;  // the send slots exist
    uint64_t tx_slot_bytes  = 0u;     // the send slot of the chunk's ring
    uint64_t wire_bytes     = 0u;     // the chunk's bytes on the wire
    uint64_t stage_max_bytes = UINT64_MAX;  // policy limit before slot alignment, also applies to the small ring
};

// A staged one-hop chunk waits for RX only. Slot padding never increases the configured payload limit.
constexpr bool exchange_tx_stage(const ExchangeTxFacts& f) noexcept {
    return !f.bf16_wire && !f.defer_reduce && !f.scatter_gather && f.tx_sync && f.stage_on && f.stage_ready &&
           f.wire_bytes > 0u && f.wire_bytes <= f.tx_slot_bytes && f.wire_bytes <= f.stage_max_bytes;
}

}  // namespace banz::core
