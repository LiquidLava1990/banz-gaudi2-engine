// Cost of one exchange between cards in us, by wire bytes and cards in the sum, for the shape planner. Every number
// in ExchangeCostTable is marked M (measured), D (derived from measured parts) or E (estimate) with its source in
// core/COLLECTIVES_RESULT.md; a card run replaces the table, the formula stays.
#pragma once

#include "banz/core/exchange_plan.hpp"

#include <cstdint>

namespace banz::core {

// kHostChains: today's form, the exchange runs as its own command buffers between compute chains (one chain change
// to enter, one between hops, one back). kInChain: the exchange sits inside the compute chain, no chain change.
enum class ExchangeForm : uint8_t { kHostChains = 0u, kInChain = 1u };

struct ExchangeCostTable {
    double link_gb_per_s     = 11.18;  // M: 33.55 GB/s a peer over 3 links (web GW_HW_ROCE_21X100G)
    double doorbell_us       = 0.30;   // E: one link's doorbell (two scheduler writes); from the 11.5 us send side
    double chain_change_us   = 3.0;    // E: from dshost section 6 (about 3 us a chain change, M at 1 chat)
    double flight_us         = 6.5;    // D: write to the peer's HBM, its SOB count and the fence wake, one hop;
                                       // fitted so TP4 480 KiB today gives the measured 42 us (dshost section 7)
    double reduce_fixed_us   = 5.2;    // M: reduce kernel 4.6 us plus 1.1 us launch gap at 60 KiB (ds1u section 4)
    double reduce_gb_per_s   = 1000.0; // E: bytes the reduce kernel reads, above the fixed part
    double consumer_wake_us  = 1.6;    // M: fence wake 0.2 plus launch 1.4 of the first kernel that reads the sum
};

struct ExchangeCost {
    ExchangeAlgo algo         = ExchangeAlgo::kNone;
    uint32_t     links        = 0u;
    double       wire_us      = 0.0;
    double       doorbells_us = 0.0;
    double       chains_us    = 0.0;
    double       flight_us    = 0.0;
    double       reduce_us    = 0.0;
    double       wake_us      = 0.0;
    double total_us() const noexcept { return wire_us + doorbells_us + chains_us + flight_us + reduce_us + wake_us; }
};

// Cost of `algo` for `wire_bytes` summed over `ways` cards; kNone costs the algorithm make_exchange_plan picks for
// the same `wire`. One card costs 0. `wire` also gives the link count rule.
ExchangeCost exchange_cost(uint64_t wire_bytes, uint32_t ways, ExchangeForm form, ExchangeAlgo algo,
                           const ExchangeWire& wire = {}, const ExchangeCostTable& table = {}) noexcept;

// exchange_cost(...).total_us() with the algorithm the plan picks.
double exchange_cost_us(uint64_t wire_bytes, uint32_t ways, ExchangeForm form = ExchangeForm::kHostChains) noexcept;

}  // namespace banz::core
