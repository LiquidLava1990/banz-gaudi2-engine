// Core step chain: one step walked over its staged chains, the same text for every model. The walk launches chains on one
// ordered queue, runs the host's work between them and waits for the card only where it must:
//   StepWalk        launch, wait, host hook, the wait before a card to card sum, giving a failed step up;
//   walk_layers     a step layer by layer: attention (whole, or in two halves around a hook), sum, feed forward, sum;
//   walk_segments   a step whose sums run inside its chains (sum_chain_stage.hpp): hooks, sends, launch, commit;
//   walk_step       the hook before, one of the two, the hook after, one last wait; a failure gives the step up.
// Where a layer breaks for a hook is a SumChainLayer (sum_chain.hpp) in both forms, so a model says it once.
// The model gives its chains, the patch of a layer, its feed forward and its hooks. Header only, no switch.
#pragma once

#include "banz/core/chain/chain_backend.hpp"
#include "banz/core/chain/chain_queue.hpp"
#include "banz/core/chain/sum_chain.hpp"
#include "banz/core/chain/sum_chain_stage.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <string>
#include <vector>

namespace banz::core::chain {

struct StepWalkRules {
    double timeout_ms    = 5000.0;
    bool   sums_ordered  = false;  // a sum starts behind every chain in flight by itself: no wait before it
    bool   hooks_ordered = false;  // a hook only adds work to the same ordered queue: no wait before it
    bool   timed         = false;
};

struct StepWalkCounts {
    uint32_t waits  = 0u;  // host waits that found work in flight
    uint32_t warm   = 0u;  // chains entered warm
    uint32_t sums   = 0u;  // sums between chains
    uint32_t layers = 0u;
    double   hooks_us = 0.0, attention_us = 0.0, feed_us = 0.0, sums_us = 0.0;  // with `timed`
};

class StepWalk {
public:
    using Clock = std::chrono::steady_clock;

    StepWalk(const ChainBackend& card, ChainQueue& queue, const StepWalkRules& rules) noexcept
        : rules(rules), card_(card), queue_(queue) {}

    const StepWalkRules rules;
    StepWalkCounts      counts{};

    // `Chain`: a core PatchedHostChain with `uniform_isa` and `warm_entry`.
    template <typename Chain>
    bool launch(const Chain& ch, std::string* err) {
        if (!queue_.launch_async(card_, ch.prepared, err)) return false;
        last_kernel_ = ch.uniform_isa;
        if (ch.warm_entry) ++counts.warm;
        return true;
    }

    // A ready command buffer (fixed bytes) behind the chains, no wait.
    bool launch_ordered(const std::vector<uint8_t>& packets, std::string* err) {
        if (!queue_.launch_ordered_ccb(card_, packets, err)) return false;
        forget_kernel();
        return true;
    }

    // Until every chain launched in this step completed; no card call when none is in flight.
    bool wait(std::string* err) {
        if (queue_.pending() == 0u) return true;
        if (!queue_.wait_all(card_, rules.timeout_ms, err)) return false;
        queued_images_.clear();
        ++counts.waits;
        return true;
    }
    bool wait_for_sum(std::string* err) { return rules.sums_ordered || wait(err); }
    bool wait_for_hook(std::string* err) { return rules.hooks_ordered || wait(err); }

    // One host hook, nothing without one: `fn(args..., err)`. An ordered hook's own work is in flight behind it.
    template <typename Fn, typename... Args>
    bool hook(const Fn& fn, std::string* err, Args... args) {
        if (!fn) return true;
        if (!wait_for_hook(err)) return false;
        const auto t0 = now();
        const bool ok = fn(args..., err);
        if (rules.hooks_ordered) queue_.mark_pending();
        if (!ok) return false;
        counts.hooks_us += since(t0);
        forget_kernel();
        return true;
    }

    // The kernel every TPC engine ran last; 0: unknown, as after work this walk did not launch.
    uint64_t last_kernel() const noexcept { return last_kernel_; }
    void     forget_kernel() noexcept { last_kernel_ = 0ULL; }

    // Images launched since the last wait, for a caller that patches one of them again.
    void note_queued(const void* image) { queued_images_.push_back(image); }
    bool is_queued(const void* image) const noexcept {
        return std::find(queued_images_.begin(), queued_images_.end(), image) != queued_images_.end();
    }

    // A failed step waits for what it launched (the step's own error stays), so the next one never patches an image a
    // chain of this one still reads.
    void give_up() noexcept { queue_.abandon(card_, rules.timeout_ms); }

    Clock::time_point now() const noexcept { return rules.timed ? Clock::now() : Clock::time_point{}; }
    double            since(Clock::time_point t0) const noexcept {
        return rules.timed ? std::chrono::duration<double, std::micro>(Clock::now() - t0).count() : 0.0;
    }

private:
    const ChainBackend&      card_;
    ChainQueue&              queue_;
    uint64_t                 last_kernel_ = 0ULL;
    std::vector<const void*> queued_images_;
};

namespace detail_step_walk {

// The attention's chain or chains with the hook behind or between them.
template <typename Parts>
bool attention(StepWalk& w, Parts& p, uint32_t li, const SumChainLayer& l, std::string* err) {
    auto t0 = w.now();
    if (!p.patch_attention(li, l.split_attn, err) || !w.launch(p.attention(li), err)) return false;
    if (l.hook_after_attn) {
        if (!w.wait_for_hook(err)) return false;
        w.counts.attention_us += w.since(t0);
        if (!p.hook(w, SumChainHookEvent{SumChainHookKind::kAfterAttn, li}, err)) return false;
        t0 = w.now();
    }
    if (l.split_attn && !w.launch(p.attention_rest(li), err)) return false;
    p.attention_ran(li);
    if (!w.wait_for_sum(err)) return false;
    w.counts.attention_us += w.since(t0);
    return true;
}

template <typename Parts>
bool feed_forward(StepWalk& w, Parts& p, uint32_t li, std::string* err) {
    const auto t0 = w.now();
    if (!p.feed_forward(w, li, err) || !w.wait_for_sum(err)) return false;
    w.counts.feed_us += w.since(t0);
    return true;
}

template <typename Parts>
bool sum(StepWalk& w, Parts& p, std::string* err) {
    const auto t0 = w.now();
    if (!p.sum(err)) return false;
    ++w.counts.sums;
    w.forget_kernel();  // the sum's own kernel ran
    w.counts.sums_us += w.since(t0);
    return true;
}

template <typename Parts>
bool layer(StepWalk& w, Parts& p, uint32_t li, std::string* err) {
    const SumChainLayer l = p.layer(li);
    if (l.starts_segment && !p.hook(w, SumChainHookEvent{SumChainHookKind::kLayerStart, li}, err)) return false;
    if (!attention(w, p, li, l, err) || !sum(w, p, err)) return false;
    if (l.hook_after_sum && !p.hook(w, SumChainHookEvent{SumChainHookKind::kAfterSum, li}, err)) return false;
    if (!feed_forward(w, p, li, err) || !sum(w, p, err)) return false;
    ++w.counts.layers;
    return true;
}

}  // namespace detail_step_walk

// A step of `n` layers, each with chains of its own and its sums between them. Parts:
//   SumChainLayer layer(li)                             where the layer breaks for a hook, or in two halves
//   bool hook(StepWalk&, SumChainHookEvent, err)        that hook, through StepWalk::hook
//   bool patch_attention(li, split, err)                this step's addresses into the layer's attention
//   const Chain& attention(li), attention_rest(li)      the chain, and the second half of a split one
//   void attention_ran(li)
//   bool feed_forward(StepWalk&, li, err)               launches the layer's feed forward
//   bool sum(err)                                       the sum over the cards
template <typename Parts>
bool walk_layers(StepWalk& w, Parts& p, uint32_t n, std::string* err) {
    for (uint32_t li = 0u; li < n; ++li) {
        if (!detail_step_walk::layer(w, p, li, err)) return false;
    }
    return true;
}

// `n` segments whose sums run inside their chains: each one's hooks, its sends staged, its patches, launch and commit. A
// refusal tells the peers (abort_sum_chain). `patches`: the caller's scratch. Parts, beside `hook`:
//   uint32_t sum_elems(const Segment&)                  BF16 values of each of its sums
//   void before_segment(i)                              before the hooks of segment i
//   void after_hooks()                                  before the segment's sends are staged
//   bool patch_segment(Segment&, patches, err)
//   void segment_ran(const Segment&, sums)
//   std::string refusal(why)                            for the peers when a refusal left no text
template <typename Segment, typename Parts>
bool walk_segments(StepWalk& w, Parts& p, Segment* segments, size_t n, const SumChainCard& card,
                   std::vector<SumChainSlotPatch>& patches, std::string* err) {
    for (size_t i = 0u; i < n; ++i) {
        Segment& seg = segments[i];
        p.before_segment(static_cast<uint32_t>(i));
        for (const SumChainHookEvent& hk : seg.pre_hooks) {
            if (!p.hook(w, hk, err)) return abort_sum_chain(card, err, p.refusal("hook failed"));
        }
        p.after_hooks();
        const auto  patch  = [&](const std::vector<SumChainSlotPatch>& ar, std::string* e) { return p.patch_segment(seg, ar, e); };
        const auto  launch = [&](std::string* e) { return w.launch(seg.chain, e); };
        const char* why    = launch_sum_segment(seg, card, p.sum_elems(seg), patches, patch, launch, err);
        if (why != nullptr) return abort_sum_chain(card, err, p.refusal(why));
        p.segment_ran(seg, static_cast<uint32_t>(patches.size()));
    }
    return true;
}

// One whole step: `before`, `body(err)` (one of the two walks), `after`, then the last wait. False: given up.
template <typename Before, typename Body, typename After>
bool walk_step(StepWalk& w, const Before& before, Body&& body, const After& after, std::string* err) {
    if (w.hook(before, err) && body(err) && w.hook(after, err) && w.wait(err)) return true;
    w.give_up();
    return false;
}

}  // namespace banz::core::chain
