// Exchange cost by bytes and cards: see banz/core/exchange_cost.hpp. A hop costs its doorbells (one a link a peer),
// the flight to the peer's SOB, and the bytes of one peer's part over its links (the peers are written at once on
// their own links). Scatter-gather is two hops of a 1/ways part and a reduce over the bytes once; one hop sends the
// whole part and the reduce reads every card's copy.
#include "banz/core/exchange_cost.hpp"

#include "banz/roce_inchain_doorbell.hpp"

#include <algorithm>
#include <limits>

namespace banz::core {
namespace {

ExchangeCost cost_of(uint64_t bytes, uint32_t ways, ExchangeForm form, ExchangeAlgo algo, const ExchangeWire& wire,
                     const ExchangeCostTable& t) noexcept {
    ExchangeCost   c{};
    const bool     sg    = algo == ExchangeAlgo::kScatterGather;
    const uint32_t hops  = sg ? 2u : 1u;
    const uint64_t part  = sg ? (bytes + ways - 1u) / ways : bytes;
    const uint64_t read  = sg ? bytes : bytes * ways;
    const uint32_t part32 = static_cast<uint32_t>(std::min<uint64_t>(part, std::numeric_limits<uint32_t>::max()));
    c.algo         = algo;
    c.links        = banz::inchain_roce::select_adaptive_links_per_peer(part32, wire.links_per_peer,
                                                                        wire.single_link_below_bytes);
    c.wire_us      = hops * static_cast<double>(part) / (c.links * t.link_gb_per_s * 1e3);
    c.doorbells_us = hops * (ways - 1u) * c.links * t.doorbell_us;
    c.chains_us    = form == ExchangeForm::kHostChains ? (hops + 1u) * t.chain_change_us : 0.0;
    c.flight_us    = hops * t.flight_us;
    c.reduce_us    = t.reduce_fixed_us + static_cast<double>(read) / (t.reduce_gb_per_s * 1e3);
    c.wake_us      = t.consumer_wake_us;
    return c;
}

}  // namespace

ExchangeCost exchange_cost(uint64_t wire_bytes, uint32_t ways, ExchangeForm form, ExchangeAlgo algo,
                           const ExchangeWire& wire, const ExchangeCostTable& table) noexcept {
    if (ways <= 1u || wire_bytes == 0u) return ExchangeCost{};
    if (algo != ExchangeAlgo::kNone) return cost_of(wire_bytes, ways, form, algo, wire, table);
    // The algorithm the plan runs, not the cheaper by formula: one hop at 480 KiB on four cards ran 24 percent slower
    // on the cards (web GW_MYTH_DSV41_RSAG_512K_B48), a cost this formula does not hold.
    const bool sg = ways >= 3u && wire_bytes >= wire.scatter_gather_min_bytes;
    return cost_of(wire_bytes, ways, form, sg ? ExchangeAlgo::kScatterGather : ExchangeAlgo::kOneHop, wire, table);
}

double exchange_cost_us(uint64_t wire_bytes, uint32_t ways, ExchangeForm form) noexcept {
    ExchangeWire wire{};
    if (const uint64_t env_sg = exchange_sg_min_bytes_from_env(); env_sg > 0u) {
        wire.scatter_gather_min_bytes = env_sg;
    }
    return exchange_cost(wire_bytes, ways, form, ExchangeAlgo::kNone, wire).total_us();
}

}  // namespace banz::core
