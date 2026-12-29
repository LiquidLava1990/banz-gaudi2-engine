// Core step chain: launch and drain of a step chain engine's chains on one card, the same for every model. It counts
// the chains launched since the last drain, keeps a fault that closes the queue, and drains through the card side
// (ChainBackend) it is handed on each call, so it holds no pointer into its engine. Buckets: one map form, a prepared
// chain state a bucket key. Header only, no switch: both engines make the same card calls in the same order as before.
#pragma once

#include "banz/core/chain/chain_backend.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>

namespace banz::core::chain {

class ChainQueue {
public:
    uint32_t pending() const noexcept { return pending_; }
    bool     faulted() const noexcept { return faulted_; }

    // A step may go to the card: no fault, fewer than `max_in_flight` queued, and none queued unless `keep_queued`.
    bool may_submit(uint32_t max_in_flight, bool keep_queued) const noexcept {
        return !faulted_ && pending_ < max_in_flight && (keep_queued || pending_ == 0u);
    }

    // A chain the engine did not launch itself (a host hook's own work on the same ordered queue) is in flight too.
    void mark_pending() noexcept {
        if (pending_ == 0u) pending_ = 1u;
    }

    // Such work with a known completion target (the card's chain wait knows only chains): the next drain also waits for
    // the highest target marked.
    void mark_pending_target(uint64_t target) noexcept {
        mark_pending();
        if (target > hook_target_) hook_target_ = target;
    }
    uint64_t hook_target() const noexcept { return hook_target_; }

    bool launch_async(const ChainBackend& card, const ::ge::PreparedChain& ch, std::string* err) {
        if (!card.launch_async_fn(ch, err)) return false;
        ++pending_;
        return true;
    }

    // A ready command buffer (fixed bytes) on the same ordered queue, no host wait; marked with its target.
    bool launch_ordered_ccb(const ChainBackend& card, const std::vector<uint8_t>& pkt, std::string* err) {
        if (!card.submit_ccb_fn) {
            if (err != nullptr) *err = "chain queue: the card takes no ordered command buffer (submit_ccb_fn unset)";
            return false;
        }
        uint64_t target = 0ULL;
        if (!card.submit_ccb_fn(pkt, &target, err)) return false;
        mark_pending_target(target);
        return true;
    }

    bool launch_sync(const ChainBackend& card, const ::ge::PreparedChain& ch, double timeout_ms,
                     std::string* err) const {
        return card.launch_sync_fn(ch, timeout_ms, err);
    }

    // Blocks until every chain launched since the last drain completed; no card call when none is in flight. A failed
    // wait keeps the chains counted, so a later drain or abandon waits for them again.
    bool drain(const ChainBackend& card, double timeout_ms, std::string* err) {
        return pending_ == 0u || wait_all(card, timeout_ms, err);
    }

    // drain for a caller that has seen chains in flight already: always one card wait.
    bool wait_all(const ChainBackend& card, double timeout_ms, std::string* err) {
        if (!card.wait_chain_fn(timeout_ms, err) || !wait_hook(card, timeout_ms, err)) return false;
        pending_ = 0u;
        return true;
    }

    // A failed step still waits for what it launched (the step keeps its own error), so the next step never patches an
    // image a chain of this one still reads. When that wait fails too, the chains stay counted and the queue faults:
    // no step may go (may_submit) until the owner resets it. False then.
    bool abandon(const ChainBackend& card, double timeout_ms) noexcept {
        if (pending_ == 0u) return true;
        std::string drain_err;
        if (!card.wait_chain_fn(timeout_ms, &drain_err) || !wait_hook(card, timeout_ms, &drain_err)) {
            faulted_ = true;
            return false;
        }
        pending_ = 0u;
        return true;
    }

    void fault() noexcept { faulted_ = true; }

    void reset() noexcept {
        pending_     = 0u;
        hook_target_ = 0ULL;
        faulted_     = false;
    }

private:
    // The marked target, once the chains are waited for (one completion group: the later target covers both).
    bool wait_hook(const ChainBackend& card, double timeout_ms, std::string* err) {
        if (hook_target_ == 0ULL) return true;
        if (!card.wait_target_fn) {
            if (err != nullptr) {
                *err = "chain queue: ordered work up to target " + std::to_string(hook_target_) +
                       " is in flight but the card has no wait_target_fn (bind it with bind_direct_scal_card)";
            }
            return false;
        }
        if (!card.wait_target_fn(hook_target_, timeout_ms, err)) return false;
        hook_target_ = 0ULL;
        return true;
    }

    uint32_t pending_     = 0u;
    uint64_t hook_target_ = 0ULL;
    bool     faulted_     = false;
};

// Prepared chain states by bucket key (rows, or a model's chain key).
template <typename Key, typename State>
using BucketMap = std::unordered_map<Key, std::unique_ptr<State>>;

// The bucket of `key` when it is prepared and `usable(state)` holds, else nullptr.
template <typename Key, typename State, typename Usable>
State* find_bucket(const BucketMap<Key, State>& buckets, const Key& key, Usable&& usable) noexcept {
    const auto it = buckets.find(key);
    return (it != buckets.end() && it->second && usable(*it->second)) ? it->second.get() : nullptr;
}

}  // namespace banz::core::chain
