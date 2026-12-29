// Core exchange chain emitter: turns one rank's ExchangePlan into chain ops that run inside the compute chain on the
// card, with no host step and no chain change. Each phase is one ChainOpKind::kRoceInChainAr op on TPC 0 (the NIC
// doorbells of that phase, then MON_ARM plus FENCE on the phase's receive SOB, then the SOB reset), and the reduce is
// one banz_roce_reduce_bf16 op that waits for it. Scatter-gather: doorbells, wait, reduce of the own shard, then the
// gather doorbells and wait behind the reduce. The launch layer compiles these ops as it does today.
// Doorbells ring in the binding's endpoint order. Off by default: callers emit only when core_exchange_on().
#pragma once

#include "banz/core/exchange_plan.hpp"
#include "banz/hw_direct_scal.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace banz::core {

// One NIC endpoint of this card: the link `link` to group rank `peer`.
struct ExchangeEndpoint {
    uint32_t peer          = 0u;
    uint32_t link          = 0u;
    uint64_t db_fifo_lbw64 = 0u;  // NIC UMR doorbell address
    uint32_t dw1           = 0u;  // (hw_nic << 24) | qp_num
};

struct ExchangeReduceKernel {
    uint64_t text_va   = 0u;
    uint64_t code_hash = 0u;
    bool     small_vlm = false;
    uint32_t num_tpc   = banz::kG2DefaultTpcCores;
};

// What the card set up for this exchange. `slot_va[r]` is where group rank r's part lands on this card (own entry
// unused); `input_va` and `output_va` are this card's part and sum. SOB slots are the chain's explicit TPC slots.
struct ExchangeChain;

// Where the exchange before this one ran (see ExchangeChainBinding::prev).
enum class ExchangePrev : uint8_t { kNone = 0u, kSameChain = 1u, kEarlierChain = 2u };

// The chain that ran before this one, as built and as it ended. Fill it with earlier_chain_record from that chain's
// PreparedChain and its wait, never by hand.
struct ExchangeEarlierChain {
    bool                  tail_resets = false;  // built with in_chain_sob_reset
    uint32_t              engine_ops  = 0u;     // TPC plus MME ops; a chain without them has no tail wait
    std::vector<uint16_t> used_sobs;            // the SOBs its tail waits for
    bool                  completed   = false;  // its wait returned true and the card is not poisoned
};

// The record of an earlier chain: `wait_ok` is the result of its wait_chain or launch_chain_sync, `card_poisoned`
// the card's poisoned() after it. A chain that failed or timed out never ran its tail, so it is not completed.
ExchangeEarlierChain earlier_chain_record(const ::ge::PreparedChain& chain, bool wait_ok, bool card_poisoned);

struct ExchangeChainBinding {
    uint32_t                      sm_dcore           = 1u;
    std::vector<uint16_t>         rx_sob_by_signal;   // receive SOB of each plan signal (exchange_signal)
    bool                          tx_sync            = false;  // also count the own sends' ACKs (twice the target)
    std::vector<ExchangeEndpoint> endpoints;          // ring order
    ExchangeReduceKernel          reduce{};
    ExchangeReduceKernel          reduce_fp32{};      // banz_fp32_sumw_ordered, for FP32 on the wire
    uint64_t                      input_va           = 0u;
    uint64_t                      output_va          = 0u;
    std::vector<uint64_t>         slot_va;
    uint32_t                      producer_wait_mask = 0u;   // slots the first doorbells wait for
    // The plan's closing kFence, as kSob's pre_sig fence holds its next doorbells behind the reduce:
    // kSameChain: the first doorbells also wait on the exact slot that prev_chain's last op signals, which must be
    //   its reduce or an op that waits on its reduce (refused otherwise).
    // kEarlierChain: the previous exchange ran in an earlier chain, recorded in `earlier`. Its tail is the hold: it
    //   waits for every touched SOB before the next chain can start (hw_direct_scal.cpp:7957), but only when the
    //   chain was built with the reset inside, has a TPC or MME op, touched this binding's done SOB, and completed.
    //   Refused otherwise, so a failed or timed out chain is never taken as a hold.
    // kNone: the first exchange of the stream.
    ExchangePrev                  prev                 = ExchangePrev::kSameChain;
    const ExchangeChain*          prev_chain           = nullptr;
    const ExchangeEarlierChain*   earlier              = nullptr;
    uint16_t                      done_sob             = 0u;  // the SOB behind done_sob_slot in the chain config
    uint8_t                       ar_sob_slot        = 13u;  // phase 0 landed
    uint8_t                       reduce_sob_slot    = 12u;  // reduce done (scatter-gather only)
    uint8_t                       done_sob_slot      = 14u;  // sum ready for the reader
    uint32_t                      ar_index           = 0u;   // logical index of the first phase in the chain
};

// The ops point into `ar_specs`: keep the ExchangeChain alive and unchanged until the chain is compiled.
struct ExchangeChain {
    std::vector<::ge::RoceInChainArOpSpec> ar_specs;
    std::vector<::ge::ChainOpSpec>         ops;

    ExchangeChain()                                = default;
    ExchangeChain(const ExchangeChain&)            = delete;
    ExchangeChain& operator=(const ExchangeChain&) = delete;
    ExchangeChain(ExchangeChain&&)                 = default;
    ExchangeChain& operator=(ExchangeChain&&)      = default;
};

// Links a peer that keep one phase within the in-chain op's doorbell limit (RoceInChainArOpSpec::kMaxDoorbells).
uint32_t chain_links_per_peer(uint32_t ways) noexcept;

// True only when BANZ_CORE_EXCHANGE_FP32 is exactly "1": FP32 on the wire through the FP32 sum kernel.
bool core_exchange_fp32_on() noexcept;

// Emits `plan` as chain ops, BF16 (elem_bytes 2, banz_roce_reduce_bf16) or FP32 (elem_bytes 4, the rank order FP32
// sum banz_fp32_sumw_ordered, only with BANZ_CORE_EXCHANGE_FP32=1). An empty plan (one card) emits nothing. False
// with `err` for a missing endpoint, too many doorbells, a missing slot or buffer, another element width, or FP32
// with its switch off or without binding.reduce_fp32.
bool emit_exchange_chain(const ExchangePlan& plan, uint32_t elem_bytes, const ExchangeChainBinding& binding,
                         ExchangeChain& out, std::string* err);

}  // namespace banz::core
