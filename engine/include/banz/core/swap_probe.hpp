// Swap probe: one split round of transfers (sets of gathers, seams, broadcasts and sums a layer) over a group of 2,
// 4 or 8 cards, either in the phased form the row split prompt path runs today or as swap sets, every card's outputs
// compared with the host model, every round timed. The same code drives the cards (tools/banz_core_swap_probe.cpp)
// and the CPU synthetic mesh (engine/tests/test_core_exchange_swap.cpp). The phased form, as today: a gather swaps
// destination addresses and passes a copy gate, then sends one direction per pair a phase with a gate after each; a
// broadcast swaps addresses, sends to one destination after another, then a gate; a sum is cut by the RX slot, each
// cut its phases, its rank order sum and a gate; a seam rides an all gather of the same block.
#pragma once

#include "banz/core/exchange_probe.hpp"
#include "banz/core/exchange_swap.hpp"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace banz::core {

struct SwapRound {
    uint32_t                           layers = 0u;
    std::vector<std::vector<SwapItem>> layer, src_layer, last_layer;  // sets of a layer
    std::vector<uint32_t>              src_layers;                     // layers that take src_layer
};

// The sets of layer `l`: last_layer for the last one when given, src_layer for the listed layers when given.
const std::vector<std::vector<SwapItem>>& swap_round_sets(const SwapRound& round, uint32_t l);

// The phased form of one item: a seam rides the all gather of the same block.
SwapItem phased_item(const SwapItem& it);

struct PhasedStep {
    SwapPlan plan;              // one phase; with no pieces, the sum after a cut
    uint64_t off        = 0u;   // the cut: added to the item's src, dst and out bases
    bool     sum_after  = false;
    bool     gate_after = true;
};
struct PhasedItem {
    uint32_t                lead_gates = 0u;  // address swap and copy gate before the phases
    std::vector<PhasedStep> steps;
};
// The phased steps of `it` (after phased_item); chunk_bytes cuts a sum (0: whole).
bool plan_phased_item(const SwapItem& it, uint32_t world, uint32_t links, uint32_t chunk_bytes, PhasedItem& out,
                      std::string* err);

// Memory on a rank's card (the callee moves to that rank's thread itself); 0 with the cause on failure.
using SwapAllocFn = std::function<uint64_t(uint32_t rank, uint64_t bytes, std::string* err)>;

struct SwapCase {
    RoceOrShmCollective* coll    = nullptr;
    ExchangeMemory*      mem     = nullptr;
    RankWorkers*         workers = nullptr;
    SwapAllocFn          alloc;
    SwapReduceFn         reduce;              // rank order sum on the rank's card, synchronous, on its own thread
    double               timeout_ms  = 2000.0;
    uint32_t             iters       = 1u;
    uint32_t             chunk_bytes = 0u;    // the phased sum cut (the RX slot); 0: whole
    SwapCut              cut{};               // the swap form's cut
};

struct SwapRoundOutcome {
    bool        called = false, equal = false, timed_out = false;
    CallTimes   times;           // per round, us, first start to last end
    uint64_t    bytes_out = 0u;  // rank 0, one round
    int32_t     bad_set = -1, bad_item = -1, bad_rank = -1;
    int64_t     bad_byte = -1;
    std::string err;
};

// Runs the round `iters` times in one form, every rank on its own worker, then compares every rank's dst and out
// bytes of every set with the host model (plan copies, then the engine's canonical rank order sum).
SwapRoundOutcome run_swap_round(const SwapCase& c, const SwapRound& round, bool phased);

}  // namespace banz::core
