// The collectives of a rows split step on the core swap set (banz/core/exchange_swap.hpp): every call is one swap set
// (one gate, every piece posted on every peer and link as doorbell bursts, one completion wait), in place of the
// phased form's six pair by pair phases with a host barrier after each. The W rank threads of one process share one
// object and make the same calls in the same order, each from its own thread. A call's card addresses go into a two
// deep table before the set's gate, so the gate every set passes anyway hands them over: no extra host wait. Gathers,
// rank order sum scatters and broadcasts give the same bytes as the phased form (same rank order sum). Model free:
// byte counts and addresses only. A caller holding both forms takes this one when BANZ_CORE_SWAP=1 (core_swap_on()).
#pragma once

#include "banz/core/exchange_swap.hpp"

#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace banz::core {

inline constexpr uint32_t kSplitMaxItems = 8u;  // items of one set

// A copy on the rank's own card (the own block of a gather, a root's own broadcast); dst differs from src.
using SplitCopyFn = std::function<bool(uint32_t rank, uint64_t dst, uint64_t src, uint64_t bytes, std::string* err)>;

// One gather: rank r's `bytes` at `src` land at `dst + r * bytes` on every rank (its own block too, by copy).
struct SplitGather {
    uint64_t src = 0u, dst = 0u, bytes = 0u;
};

// What one rank ran: sets posted, bytes it sent, own block copies.
struct SplitCounts {
    uint64_t sets = 0u, bytes_out = 0u, copies = 0u;
};

class SplitExchange {
public:
    // `world` ranks (2, 4 or 8); a set waits at most `timeout_ms` for its gate and its completions.
    SplitExchange(uint32_t world, double timeout_ms);

    // Binds the QPs of every rank pair and link on `coll`; once, before any call. false naming what is missing.
    bool bind(RoceOrShmCollective& coll, std::string* err);
    bool bound() const noexcept { return bound_; }
    uint32_t world() const noexcept { return world_; }

    // Up to kSplitMaxItems gathers in one set.
    bool gather(uint32_t rank, const std::vector<SplitGather>& parts, const SplitCopyFn& copy, std::string* err);
    // Rank order sum scatter: `src` holds W parts of `bytes`, part p for rank p; `rx` (W x bytes) takes the peers'
    // parts at their rank's place; `out` gets the rank order sum of the W parts from `reduce`.
    bool sum_scatter(uint32_t rank, uint64_t src, uint64_t rx, uint64_t out, uint64_t bytes,
                     const SwapReduceFn& reduce, std::string* err);
    // `root`'s `bytes` at `src` land at `dst` on every rank (the root's own by copy when dst differs from src).
    bool bcast(uint32_t rank, uint32_t root, uint64_t src, uint64_t dst, uint64_t bytes, const SplitCopyFn& copy,
               std::string* err);

    // Every rank inside or entering a call fails at once.
    void abort();
    // After a failure or an abort: a fresh gate, and every rank on one set count past all counts used, so a late
    // completion of a failed set carries a tag no later set expects. Nothing when nothing failed. Only while no rank
    // is inside a call (the caller's own rendezvous of every rank).
    void reset();
    SplitCounts counts(uint32_t rank) const;

private:
    struct Call {
        std::vector<SwapItem>                    items;
        std::array<uint64_t, kSplitMaxItems>     src{}, dst{}, out{};
    };
    bool            run(uint32_t rank, const Call& call, const SwapReduceFn& reduce, std::string* err);
    const SwapPlan* plan_for(uint32_t rank, const std::vector<SwapItem>& items, std::string* err);
    bool            refuse(const std::string& why, std::string* err);

    uint32_t                                         world_ = 0u, links_ = 0u;
    double                                           timeout_ms_ = 0.0;
    bool                                             bound_      = false;
    RoceOrShmCollective*                             coll_       = nullptr;
    SwapRunner                                       runner_;
    std::mutex                                       mu_;  // abort against reset
    std::atomic<bool>                                dirty_{false};  // a set failed or an abort came since a reset
    std::unique_ptr<SwapGate>                        gate_;
    std::array<SwapAddrs, 2>                         table_;  // by set count parity; a rank writes its own column
    std::array<uint64_t, kSwapMaxWorld>              sets_{};  // sets a rank started; the low byte tags its CQEs
    std::array<SplitCounts, kSwapMaxWorld>           counts_{};
    std::array<std::map<std::vector<uint64_t>, SwapPlan>, kSwapMaxWorld> plans_;  // a rank's own cache
};

}  // namespace banz::core
