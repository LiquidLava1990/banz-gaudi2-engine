// SPDX-License-Identifier: Apache-2.0
// DeepSeek V4.1 decode under fewer doorbells (BANZ_CORE_MULTISTEP_CHAIN=1..8, off by default):
//   FlatChain   the chains of a 40 layer step listed in layer order, then submitted as one batch behind one doorbell
//               (DirectScalCard::launch_chains_batch_async: every chain keeps its own barrier pair);
//   Window      2 to 4 steps of up to 6 chats under that one doorbell, each chat through a core Replay
//               (banz/core/chain/multistep_chain_core.hpp): plan, build, arm, verify, commit, or roll back;
//   FlatLane    what a rank holds, with the one call the session makes ahead of its ordinary launch;
//   LiveLane    FlatLane, and at BANZ_CORE_MULTISTEP_CHAIN=1 the live direct decode step (b <= 6) on a HeldCard: the same
//               chains in the same order under as few doorbells as the NIC's room for sums allows.
// The chains come from a FlatSource: direct decode's segments (SumSegments, b <= 6), or compact MoE's two slots a layer
// (compact_source, b >= 12), whose expert chain may be a kept one patched in place.
//
// Three answers. declined: the card and the peers saw nothing, or everything was put back: the caller takes its ordinary
// path. ran: done. failed: work may be in flight or a peer may wait, so the step stops and nothing is retried.
//
// What one doorbell cannot do is refused before anything is staged:
//   - a chain the host builds from what the card computed before it (compact MoE's experts, listed from the layer's
//     route) needs the chains before it to have run: FlatSource::reads_back;
//   - K steps need the card to feed each token to the next step: WindowPort::token_feed;
//   - sums inside the chains take one receive bank each, and a bank is free again only behind a submitted chain, so all
//     sums under one doorbell must fit the ring (DoorbellLimits::sum_banks).
// Header only. The card is any type with DirectScalCard's batch, target and wait calls.
#pragma once

#include "banz/core/chain/chain_engine.hpp"
#include "banz/core/chain/multistep_chain_core.hpp"
#include "banz/core/chain/sum_chain_stage.hpp"
#include "banz/core/switch_text.hpp"
#include "banz/hw_direct_scal.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace banz::dsv41::multistep {

namespace cc = ::banz::core::chain;
namespace ms = ::banz::core::chain::multistep;

inline constexpr uint32_t kLayers        = 40u;
inline constexpr uint32_t kMaxDirectRows = 6u;  // the largest direct decode bucket
inline constexpr unsigned kMaxUnroll     = 4u;  // the most steps one doorbell carries

enum class Flat : uint8_t { declined, ran, failed };

namespace detail {

inline bool refuse(std::string* err, std::string why) {
    if (err != nullptr && err->empty()) *err = std::move(why);
    return false;
}

inline uint64_t mix(uint64_t h, uint64_t v) noexcept { return (h ^ v) * 1099511628211ULL; }
inline constexpr uint64_t kDigestSeed = 14695981039346656037ULL;

}  // namespace detail

// ---- What a doorbell costs and carries ----

struct Doorbells {
    uint64_t rung   = 0u;  // submits on the compute queue
    uint64_t chains = 0u;  // chains in them: the doorbells of the same work launched chain by chain
    uint64_t waits  = 0u;  // host waits for the card
    uint64_t steps  = 0u;

    uint64_t saved() const noexcept { return chains - rung; }
};

// Card fit of 1 to 16 chained steps (desk1_arc/arc_multistep_card_gate2.txt). The fixed part holds the host's wait too,
// so for launches the host does not wait on it is an upper bound.
struct SubmitCost {
    double doorbell_us = 8.609792;
    double chain_us    = 1.092292;

    double ms(uint64_t doorbells, uint64_t chains) const noexcept {
        return (doorbell_us * static_cast<double>(doorbells) + chain_us * static_cast<double>(chains)) / 1000.0;
    }
    double saved_ms(const Doorbells& d) const noexcept { return ms(d.chains, d.chains) - ms(d.rung, d.chains); }
};

struct DoorbellLimits {
    uint32_t ring_bytes   = 65536u;  // the compute queue's command ring
    uint32_t submit_align = 256u;
    uint32_t headroom     = 512u;    // the batch starts another submit once less than this is left
    uint32_t chain_bytes  = 128u;    // command bytes of one chain, its padding included
    uint32_t sum_banks    = cc::kSumChainRingBanks;

    // The most chains the card's batch packs into one submit.
    uint32_t max_chains() const noexcept {
        const uint32_t kept = 2u * submit_align + headroom;
        return (ring_bytes <= kept || chain_bytes == 0u) ? 1u : (ring_bytes - kept) / chain_bytes + 1u;
    }
};

// ---- Where the chains come from ----

struct Place {
    uint32_t step  = 0u;
    uint32_t layer = 0u;
    uint32_t part  = 0u;  // of FlatShape::parts, in order
};

struct Segment {
    const ::ge::PreparedChain* chain    = nullptr;  // lives until the step ends
    uint32_t                   layer    = 0u;       // the first layer it runs, or the layer a hook stands before
    uint32_t                   finishes = 0u;       // layers it finishes; 0: a hook or a part of a layer
    uint32_t                   sums     = 0u;       // sums inside it
    bool                       patched  = false;    // the host wrote this step's values into its image
};

struct Listed {
    std::vector<Segment> segments;
    bool                 staged = false;  // sends were staged for it: a peer may wait for them, no clean way back
};

struct FlatSource {
    // True when the chains of a place are built from what the card computed before them. Unset: never.
    std::function<bool(const Place&)> reads_back;
    // Lists the chains of a place in order; false (or a layer left unfinished) gives the step up.
    std::function<bool(const Place&, Listed&, std::string*)> fill;
    // Behind every doorbell that rang (the banks of the sums are recorded here).
    std::function<void()> rang;
    // Tells the peers that this rank stops.
    std::function<void(const std::string&)> abort;
};

struct FlatShape {
    uint32_t layers = kLayers;
    uint32_t steps  = 1u;
    uint32_t parts  = 1u;    // FlatSource::fill calls a layer
    uint32_t sums   = 0u;    // sums inside one step's chains
    bool     split  = false; // ring and wait ahead of a place that reads back, instead of declining
};

// ---- One doorbell for a step ----

template <class Card>
class FlatChain {
public:
    using StepBuilt = std::function<bool(uint32_t step)>;

    FlatChain(Card& card, const FlatSource& source, const FlatShape& shape, const DoorbellLimits& limits, Doorbells& counts)
        : card_(card), source_(source), shape_(shape), limits_(limits), counts_(counts) {}
    FlatChain(const FlatChain&)            = delete;
    FlatChain& operator=(const FlatChain&) = delete;

    // Why this shape cannot go, empty when it can. Touches neither card nor peers.
    std::string refusal() const {
        if (!source_.fill) return "no chain source";
        if (shape_.layers == 0u || shape_.parts == 0u || shape_.steps == 0u || shape_.steps > ms::max_steps) {
            return "a shape of no layer, no part, no step or too many steps";
        }
        if (!card_.has_async_chain()) return "the card has no ordered chains";
        if (uint64_t{shape_.sums} * shape_.steps > limits_.sum_banks) {
            return std::to_string(uint64_t{shape_.sums} * shape_.steps) + " sums under one doorbell, the ring has " +
                   std::to_string(limits_.sum_banks) + " banks";
        }
        return shape_.split ? std::string{} : readback_refusal();
    }

    // Lists every step's chains. `built` runs behind each complete step.
    bool build(const StepBuilt& built, std::string* err) {
        for (uint32_t step = 0u; step < shape_.steps; ++step) {
            if (!build_step(step, err)) return false;
            if (built && !built(step)) return detail::refuse(err, "step " + std::to_string(step) + " was not taken");
        }
        return true;
    }

    // One submit for every chain listed since the last one.
    bool ring(std::string* err) {
        if (pending_.empty()) return true;
        const uint64_t want = card_.compute_cg_target() + pending_.size();
        rung_               = true;  // a submit that fails may still have reached the card
        if (!card_.launch_chains_batch_async(pending_.data(), pending_.size(), err)) {
            return detail::refuse(err, "the flattened submit failed");
        }
        target_ = card_.last_async_chain_target();
        if (target_ != want) return detail::refuse(err, "the flattened submit ended on another completion target");
        ++counts_.rung;
        counts_.chains += pending_.size();
        clear_pending();
        if (source_.rang) source_.rang();
        return true;
    }

    bool wait(std::string* err) {
        ++counts_.waits;
        return card_.wait_chain(err) || detail::refuse(err, "the wait for the flattened chains failed");
    }

    // A step that will not go on: declined while nothing left this rank, else the peers hear of it and what was rung is
    // waited for, so no later step patches an image the card still reads.
    Flat give_up(const std::string& why) {
        clear_pending();
        if (!rung_ && !staged_) return Flat::declined;
        if (source_.abort) source_.abort(why.empty() ? "the flattened step failed" : why);
        std::string ignored;
        if (rung_) (void)card_.wait_chain(&ignored);
        return Flat::failed;
    }

    size_t   pending() const noexcept { return pending_.size(); }
    uint64_t target() const noexcept { return target_; }

private:
    std::string readback_refusal() const {
        if (!source_.reads_back) return {};
        for (uint32_t layer = 0u; layer < shape_.layers; ++layer) {
            for (uint32_t part = 0u; part < shape_.parts; ++part) {
                if (source_.reads_back(Place{0u, layer, part})) {
                    return "layer " + std::to_string(layer) + " is built from what the card computed before it";
                }
            }
        }
        return {};
    }

    bool build_step(uint32_t step, std::string* err) {
        finished_ = 0u;
        while (finished_ < shape_.layers) {
            const uint32_t layer = finished_;
            for (uint32_t part = 0u; part < shape_.parts; ++part) {
                if (!build_place(Place{step, layer, part}, err)) return false;
            }
            if (finished_ == layer) return detail::refuse(err, "layer " + std::to_string(layer) + " was left unfinished");
        }
        return true;
    }

    bool build_place(const Place& at, std::string* err) {
        if (source_.reads_back && source_.reads_back(at) && (!ring(err) || !wait(err))) return false;
        Listed     listed;
        const bool ok = source_.fill(at, listed, err);
        staged_       = staged_ || listed.staged;
        if (!ok) return detail::refuse(err, "no chain for layer " + std::to_string(at.layer));
        for (const Segment& s : listed.segments) {
            if (!take(s, err)) return false;
        }
        return true;
    }

    bool take(const Segment& s, std::string* err) {
        const std::string at = " at layer " + std::to_string(finished_);
        if (s.chain == nullptr || !s.chain->valid()) return detail::refuse(err, "an empty chain" + at);
        if (!s.chain->in_chain_sob_reset) return detail::refuse(err, "a chain the card takes only alone" + at);
        if (s.layer != finished_ || s.finishes > shape_.layers - finished_) return detail::refuse(err, "a chain out of order" + at);
        if (pending_.size() >= limits_.max_chains()) return detail::refuse(err, "more chains than one submit packs" + at);
        if (s.sums > limits_.sum_banks - sums_) return detail::refuse(err, "more sums than the ring has banks" + at);
        if (s.patched && !note_patched(s.chain->tpc_exec_dev_va)) {
            return detail::refuse(err, "an image patched twice under one doorbell" + at);
        }
        pending_.push_back(s.chain);
        sums_ += s.sums;
        finished_ += s.finishes;
        return true;
    }

    bool note_patched(uint64_t image) {
        if (std::find(patched_.begin(), patched_.end(), image) != patched_.end()) return false;
        patched_.push_back(image);
        return true;
    }

    void clear_pending() noexcept {
        pending_.clear();
        patched_.clear();
        sums_ = 0u;
    }

    Card&                                   card_;
    const FlatSource&                       source_;
    const FlatShape                         shape_;
    const DoorbellLimits                    limits_;
    Doorbells&                              counts_;
    std::vector<const ::ge::PreparedChain*> pending_;
    std::vector<uint64_t>                   patched_;   // images among `pending_` that hold this step's values
    uint64_t                                target_   = 0u;
    uint32_t                                finished_ = 0u;  // layers of the step being built
    uint32_t                                sums_     = 0u;  // among `pending_`
    bool                                    rung_     = false;
    bool                                    staged_   = false;
};

// One step: listed, rung once (once more behind every read back when the shape splits) and waited for.
template <class Card>
Flat flat_step(Card& card, const FlatSource& source, const FlatShape& shape, const DoorbellLimits& limits, Doorbells& counts,
               std::string& why) {
    FlatChain<Card> chain(card, source, shape, limits, counts);
    why = chain.refusal();
    if (!why.empty()) return Flat::declined;
    if (!chain.build({}, &why) || !chain.ring(&why) || !chain.wait(&why)) return chain.give_up(why);
    counts.steps += shape.steps;
    return Flat::ran;
}

// ---- Direct decode, b <= 6: the whole step's segments, their sums inside ----

// `SegmentT`: a cc::SumChainSegment with a `chain.prepared` and `layers_completed` (SingleChainCompiledSegment). Every
// segment is staged as the core's own walk stages it (launch_sum_segment); only the launch and the banks' targets move
// behind the one doorbell. Lives as long as its source().
template <class SegmentT>
class SumSegments {
public:
    using Hook  = std::function<bool(const cc::SumChainHookEvent&, Listed&, std::string*)>;
    using Patch = std::function<bool(SegmentT&, const std::vector<cc::SumChainSlotPatch>&, std::string*)>;

    // `hook` lists what a hook puts on the queue as segments that finish no layer; nothing may be launched from it. It is
    // called with kNone ahead of the first layer (layer 0: inputs, embedding) and behind the last (the layer count: head).
    SumSegments(std::span<SegmentT> segments, const cc::SumChainCard& card, uint32_t sum_elems, Hook hook, Patch patch)
        : segments_(segments), card_(card), staging_(card), sum_elems_(sum_elems), hook_(std::move(hook)),
          patch_(std::move(patch)) {
        staging_.commit_target_fn = nullptr;  // no target before the doorbell
    }
    SumSegments(const SumSegments&)            = delete;
    SumSegments& operator=(const SumSegments&) = delete;

    FlatSource source() {
        next_ = 0u;
        banks_.clear();
        FlatSource s;
        s.fill  = [this](const Place& at, Listed& out, std::string* err) { return fill(at, out, err); };
        s.rang  = [this] { commit(); };
        s.abort = card_.abort_collective_fn;
        return s;
    }

    FlatShape shape() const {
        FlatShape s;
        for (const SegmentT& seg : segments_) s.sums += static_cast<uint32_t>(seg.ar_src_vas.size());
        return s;
    }

private:
    // The segments from here to the next that finishes a layer (a layer may break for a hook in its middle).
    bool fill(const Place& at, Listed& out, std::string* err) {
        if (at.step != 0u || next_ >= segments_.size()) return detail::refuse(err, "no segment left");
        if (next_ == 0u && !edge(0u, out, err)) return false;
        for (uint32_t finished = 0u; finished == 0u; ++next_) {
            if (next_ >= segments_.size()) return detail::refuse(err, "no segment left");
            SegmentT& seg = segments_[next_];
            for (const cc::SumChainHookEvent& hk : seg.pre_hooks) {
                if (!hook_ || !hook_(hk, out, err)) return detail::refuse(err, "a hook of the step failed");
            }
            if (!stage(seg, out, err)) return false;
            finished = seg.layers_completed;
        }
        return next_ < segments_.size() || edge(kLayers, out, err);
    }

    // The step's own work ahead of its first layer and behind its last.
    bool edge(uint32_t layer, Listed& out, std::string* err) {
        if (!hook_ || hook_({cc::SumChainHookKind::kNone, layer}, out, err)) return true;
        return detail::refuse(err, "the step's inputs or head failed");
    }

    bool stage(SegmentT& seg, Listed& out, std::string* err) {
        const uint32_t sums = static_cast<uint32_t>(seg.ar_src_vas.size());
        if (seg.steps.empty() || !patch_) return detail::refuse(err, "a segment of no layer or without its patch");
        out.staged            = out.staged || sums > 0u;
        const auto  patch     = [&](const std::vector<cc::SumChainSlotPatch>& p, std::string* e) { return patch_(seg, p, e); };
        const auto  no_launch = [](std::string*) { return true; };
        const char* why       = cc::launch_sum_segment(seg, staging_, sum_elems_, patches_, patch, no_launch, err);
        if (why != nullptr) return detail::refuse(err, why);
        banks_.insert(banks_.end(), patches_.begin(), patches_.end());
        out.segments.push_back({&seg.chain.prepared, seg.steps.front().layer_id, seg.layers_completed, sums, true});
        return true;
    }

    // Every bank is held to the batch's last target: later than its own chain's, never earlier.
    void commit() {
        if (!banks_.empty() && card_.commit_target_fn) card_.commit_target_fn(banks_);
        banks_.clear();
    }

    std::span<SegmentT>                segments_;
    const cc::SumChainCard&            card_;
    cc::SumChainCard                   staging_;
    uint32_t                           sum_elems_;
    Hook                               hook_;
    Patch                              patch_;
    size_t                             next_ = 0u;
    std::vector<cc::SumChainSlotPatch> patches_, banks_;
};

// ---- Compact MoE, b >= 12: two slots a layer ----

// `attention` gives the layer's chain up to its route, `experts` the experts' chain: freshly compiled, or a kept image
// patched in place. nullptr gives the step up. `head`, when bound, goes behind the last layer.
struct CompactSlots {
    using Slot = std::function<const ::ge::PreparedChain*(const Place&, std::string*)>;
    Slot attention;
    Slot experts;
    Slot head;
    bool route_on_card = false;  // the experts' chain reads the route on the card; false: the host lists it from a read back
};

inline FlatShape compact_shape(bool split) noexcept {
    FlatShape s;
    s.parts = 2u;
    s.split = split;
    return s;
}

inline FlatSource compact_source(CompactSlots slots) {
    FlatSource s;
    s.reads_back = [on_card = slots.route_on_card](const Place& at) { return at.part == 1u && !on_card; };
    s.fill       = [slots = std::move(slots)](const Place& at, Listed& out, std::string* err) {
        const CompactSlots::Slot& slot = at.part == 0u ? slots.attention : slots.experts;
        if (!slot) return detail::refuse(err, "a compact MoE slot is not bound");
        out.segments.push_back({slot(at, err), at.layer, at.part, 0u, true});
        const bool last = at.part == 1u && at.layer + 1u == kLayers;
        if (last && slots.head) out.segments.push_back({slots.head(at, err), kLayers, 0u, 0u, true});
        return true;
    };
    return s;
}

// ---- K steps of up to 6 chats under one doorbell ----

struct ChatTokens {
    std::array<uint32_t, kMaxUnroll> tokens{};
    unsigned                         count         = 0u;  // the terminal token included
    uint32_t                         next_position = 0u;
    ms::End                          end           = ms::End::full;
};

struct WindowPort {
    FlatSource     source;   // every step's chains (Place::step)
    FlatShape      shape;    // of one step
    DoorbellLimits limits{};
    // Every step reads the ids, positions, key lists and table rows the step before it left on the card.
    bool     token_feed = false;
    uint32_t world      = 1u;
    // True when every rank brought this digest. All ranks call it alike; needed from 2 ranks on.
    std::function<bool(uint64_t digest)> agree;
    // Writes the first step's inputs and the stamps the last chain copies out. No chat state.
    std::function<bool(std::span<const ms::Ticket>, unsigned count, std::string*)> stage;
    // Behind the wait: `tokens` chat by chat (`count` each) and the stamp the card copied for each chat.
    std::function<bool(std::span<uint32_t> tokens, std::span<ms::Ticket> stamps, std::string*)> read;
    // Drops what chat `row` wrote from `position` on.
    std::function<bool(uint32_t row, uint32_t position, std::string*)> cut;
    // Puts every chat back at its request's position; idle_and_restored only when the card is known to be idle.
    std::function<ms::Restore(std::span<const ms::Request>)> restore;

    bool complete() const noexcept {
        return token_feed && stage && read && cut && restore && world > 0u && (world == 1u || agree);
    }
};

// One owner under the stream lock. Every rank runs the same calls: a vote on the plan, one on the built chains ahead of
// the doorbell, one on the tokens behind it, and after a refusal one on the restore. So no rank rings alone.
template <class Card>
class Window {
public:
    using Requests = std::span<const ms::Request>;

    // `first_epoch`: nonzero, and above every epoch an earlier window of this card used.
    Window(Card& card, uint64_t first_epoch) : card_(card), next_epoch_(first_epoch) {
        for (auto& chat : chats_) chat.emplace(next_epoch_++);
    }

    const Doorbells& counts() const noexcept { return counts_; }

    // False once a window failed for good: no step may run on these chats until the rank is made again.
    bool single_allowed() const noexcept {
        return !closed_ && std::all_of(chats_.begin(), chats_.end(), [](const auto& c) { return c->single_allowed(); });
    }

    // Windows again after a rollback. False while one is open or failed.
    bool reopen() {
        if (!single_allowed()) return false;
        for (auto& chat : chats_) chat.emplace(next_epoch_++);
        return true;
    }

    // declined: the chats stand where the requests say, the caller runs its single step. ran: `out` holds each chat's
    // tokens. failed: nothing was published, nothing may be retried.
    Flat run(ms::Setting setting, Requests chats, const WindowPort& port, std::span<ChatTokens> out, std::string& why) {
        why.clear();
        const Flat end = attempt(setting, chats, port, out, why);
        closed_        = closed_ || end == Flat::failed;
        return end;
    }

private:
    Flat attempt(ms::Setting setting, Requests chats, const WindowPort& port, std::span<ChatTokens> out, std::string& why) {
        if (!setting.valid || setting.steps < 2u) return Flat::declined;
        const unsigned count = out.size() < chats.size() ? 0u : plan(setting, chats, port, why);
        const bool     met   = agreed(port, plan_digest(count, chats));
        if (!single_allowed()) return (why = "a failed window holds these chats", Flat::failed);
        if (count < 2u || !met) return say(why, "the ranks plan different windows"), Flat::declined;

        FlatShape shape = port.shape;
        shape.steps     = count;
        FlatChain<Card> chain(card_, port.source, shape, port.limits, counts_);
        const bool      ready     = begin(count, chats) && build(chain, chats.size(), count, port, why);
        const bool      all_ready = agreed(port, ready ? 1u : 0u);
        if (!ready || !all_ready) return cancel(chain, chats.size(), why);

        const bool launched = launch(chain, chats.size(), port, why);
        const bool good     = launched && read(chats, count, port, why);
        const bool same     = agreed(port, good ? token_digest(chats.size(), count) : 0u);
        if (!verify(chain.target(), chats, count, good && same)) {
            say(why, "the ranks or the card brought other tokens");
            return roll_back(chats, port);
        }
        return publish(chats, count, port, out, why);
    }

    static void say(std::string& why, const char* text) { (void)detail::refuse(&why, text); }

    static bool agreed(const WindowPort& port, uint64_t digest) { return port.world <= 1u || (port.agree && port.agree(digest)); }

    // The steps every chat, the chains and the sums' ring allow; below 2: none.
    unsigned plan(ms::Setting setting, Requests chats, const WindowPort& port, std::string& why) const {
        if (!port.complete()) return say(why, "the port feeds no token on the card or lacks a call"), 0u;
        if (chats.empty() || chats.size() > kMaxDirectRows) return say(why, "no chat or too many"), 0u;
        unsigned count = std::min(setting.steps, kMaxUnroll);
        if (port.shape.sums > 0u) count = std::min(count, port.limits.sum_banks / port.shape.sums);
        for (size_t i = 0u; i < chats.size(); ++i) {
            const ms::Plan p = ms::plan(ms::Setting{count, true}, chats[i]);
            if (p.route != ms::Route::chain || chats_[i]->phase() != ms::Phase::idle) {
                return say(why, "a chat, or the sums' ring, takes single steps only"), 0u;
            }
            count = std::min(count, p.count);
        }
        FlatShape shape = port.shape;
        shape.steps     = count;
        shape.split     = false;  // a wait inside the window would be a second launch attempt
        Doorbells none;
        const std::string refused = FlatChain<Card>(card_, port.source, shape, port.limits, none).refusal();
        return refused.empty() ? count : (say(why, refused.c_str()), 0u);
    }

    static uint64_t plan_digest(unsigned count, Requests chats) noexcept {
        uint64_t h = detail::mix(detail::kDigestSeed, count);
        for (const ms::Request& r : chats) h = detail::mix(h, r.position);
        return h;
    }

    uint64_t token_digest(size_t chats, unsigned count) const noexcept {
        uint64_t h = detail::mix(detail::kDigestSeed, chats);
        for (size_t i = 0u; i < chats; ++i) {
            for (unsigned k = 0u; k < kept_[i].count; ++k) h = detail::mix(h, tokens_[i * count + k]);
            h = detail::mix(h, uint64_t{kept_[i].count} << 32u);
        }
        return h;
    }

    bool begin(unsigned count, Requests chats) {
        bool ok = true;
        for (size_t i = 0u; i < chats.size(); ++i) {
            const auto t = chats_[i]->begin(ms::Setting{count, true}, chats[i]);
            tickets_[i]  = t.value_or(ms::Ticket{});
            ok           = ok && t.has_value();
        }
        return ok;
    }

    bool build(FlatChain<Card>& chain, size_t chats, unsigned count, const WindowPort& port, std::string& why) {
        if (!port.stage(std::span(tickets_).first(chats), count, &why)) return false;
        const auto built = [&](uint32_t step) {
            bool ok = true;
            for (size_t i = 0u; i < chats; ++i) ok = chats_[i]->append(tickets_[i], step) && ok;
            return ok;
        };
        return chain.build(built, &why);
    }

    // Ahead of the doorbell: the chats never moved.
    Flat cancel(FlatChain<Card>& chain, size_t chats, std::string& why) {
        say(why, "a rank could not build its window");
        bool idle = true;
        for (size_t i = 0u; i < chats; ++i) idle = chats_[i]->cancel(tickets_[i]) && idle;
        const Flat end = chain.give_up(why);
        return idle ? end : Flat::failed;
    }

    bool launch(FlatChain<Card>& chain, size_t chats, const WindowPort& port, std::string& why) {
        const uint64_t before = card_.compute_cg_target();
        bool           armed  = true;
        for (size_t i = 0u; i < chats; ++i) armed = chats_[i]->arm(tickets_[i], before, chain.pending()) && armed;
        if (armed && chain.ring(&why) && chain.wait(&why)) return true;
        say(why, "the window could not be armed");
        if (port.source.abort) port.source.abort(why);
        return false;
    }

    // The card's tokens cut behind each chat's first terminal one, with its own stamp and every id in the vocabulary.
    bool read(Requests chats, unsigned count, const WindowPort& port, std::string& why) {
        stamps_ = {};
        tokens_.fill(UINT32_MAX);
        const size_t n = chats.size();
        if (!port.read(std::span(tokens_).first(n * count), std::span(stamps_).first(n), &why)) return false;
        for (size_t i = 0u; i < n; ++i) {
            kept_[i] = keep(chats[i], std::span<const uint32_t>(tokens_).subspan(i * count, count));
            if (stamps_[i] != tickets_[i]) return detail::refuse(&why, "the card's stamp is another window's");
            if (kept_[i].count == 0u) return detail::refuse(&why, "a token outside the vocabulary");
        }
        return true;
    }

    struct Kept {
        unsigned count = 0u;  // 0: an id outside the vocabulary
        ms::End  end   = ms::End::full;
    };
    static Kept keep(const ms::Request& r, std::span<const uint32_t> tokens) noexcept {
        for (unsigned k = 0u; k < tokens.size(); ++k) {
            if (tokens[k] >= r.vocab) return {};
            if (r.eos && tokens[k] == *r.eos) return {k + 1u, ms::End::eos};
            if (std::find(r.stops.begin(), r.stops.end(), tokens[k]) != r.stops.end()) return {k + 1u, ms::End::stop};
        }
        return {static_cast<unsigned>(tokens.size()), ms::End::full};
    }

    bool verify(uint64_t target, Requests chats, unsigned count, bool parity_ok) {
        bool ok = parity_ok;
        for (size_t i = 0u; i < chats.size(); ++i) {
            ms::Result r;
            r.stamp         = stamps_[i];
            r.tokens        = std::span<const uint32_t>(tokens_).subspan(i * count, parity_ok ? kept_[i].count : 0u);
            r.next_position = chats[i].position + static_cast<uint32_t>(r.tokens.size());
            r.end           = kept_[i].end;
            r.parity_ok     = parity_ok;
            ok              = chats_[i]->verify(tickets_[i], target, r) && ok;
        }
        return ok;
    }

    // Behind the doorbell: the tail positions of every chat hold rejected keys. Single steps go on only from a card known
    // to be idle with every chat put back, on every rank; else the chats stay closed.
    Flat roll_back(Requests chats, const WindowPort& port) {
        for (size_t i = 0u; i < chats.size(); ++i) (void)chats_[i]->abort(tickets_[i]);
        const ms::Restore proof    = port.restore(chats);
        const bool        restored = proof == ms::Restore::idle_and_restored;
        if (!agreed(port, restored ? 1u : 0u) || !restored) return Flat::failed;
        bool ok = true;
        for (size_t i = 0u; i < chats.size(); ++i) ok = chats_[i]->recover(tickets_[i], proof) && ok;
        return ok ? Flat::declined : Flat::failed;
    }

    // The tails go first: a commit is not taken back.
    Flat publish(Requests chats, unsigned count, const WindowPort& port, std::span<ChatTokens> out, std::string& why) {
        for (size_t i = 0u; i < chats.size(); ++i) {
            const uint32_t next = chats[i].position + kept_[i].count;
            if (kept_[i].count < count && !port.cut(static_cast<uint32_t>(i), next, &why)) return close(chats.size(), port, why);
        }
        for (size_t i = 0u; i < chats.size(); ++i) {
            const auto done = chats_[i]->commit(tickets_[i]);
            if (!done) return close(chats.size(), port, why);
            out[i] = {{}, done->count, done->next_position, done->end};
            std::copy_n(tokens_.begin() + static_cast<std::ptrdiff_t>(i * count), done->count, out[i].tokens.begin());
        }
        counts_.steps += count;
        return Flat::ran;
    }

    Flat close(size_t chats, const WindowPort& port, std::string& why) {
        say(why, "a verified window could not be published");
        for (size_t i = 0u; i < chats; ++i) (void)chats_[i]->abort(tickets_[i]);
        if (port.source.abort) port.source.abort(why);
        return Flat::failed;
    }

    Card&                                                  card_;
    uint64_t                                               next_epoch_;
    std::array<std::optional<ms::Replay>, kMaxDirectRows>  chats_;
    std::array<ms::Ticket, kMaxDirectRows>                 tickets_{}, stamps_{};
    std::array<uint32_t, size_t{kMaxDirectRows} * kMaxUnroll> tokens_{};
    std::array<Kept, kMaxDirectRows>                       kept_{};
    Doorbells                                              counts_{};
    bool                                                   closed_ = false;  // a window failed
};

// ---- The live direct decode step, b <= 6 (BANZ_CORE_MULTISTEP_CHAIN=1) ----

// A card that holds a step's chains back and rings one doorbell for all it holds. The step itself runs as it always does
// (the core's direct step with its hooks and the engine's walk over its segments); only the submits move together. Every
// chain keeps its place in the order and its barrier pair (launch_chains_batch_async).
// It holds nothing until the first segment whose sums were staged through it went out: the card starts at once, and a step
// the engine runs layer by layer, whose sums launch past this card, is never held. From there on it rings
//   - ahead of sums the NIC has no room for: it takes `sum_credits` sends and gives them back only as the card runs them,
//     so the 80 sums of a step behind one doorbell would wait for themselves;
//   - ahead of whatever waits for the card, reads it or launches past it (the key index's own sums).
// Without an open step every call goes straight to the card.
template <class Card>
class HeldCard {
public:
    HeldCard()                           = default;
    HeldCard(const HeldCard&)            = delete;
    HeldCard& operator=(const HeldCard&) = delete;

    void bind(Card& card, const DoorbellLimits& limits) noexcept { card_ = &card, limits_ = limits; }
    void sum_credits(uint32_t credits) noexcept { credits_ = credits; }

    // ---- One held step ----

    bool open() const noexcept { return open_; }
    void begin() {
        why_.clear();
        open_      = true;
        started_   = false;
        next_sums_ = 0u;
    }
    // The step ended (`ran`) or stopped. False: no step; `err` stays empty only when nothing was held that did not run.
    bool end(bool ran, std::string& err) {
        if (ran) (void)ring(nullptr);
        if (!held_.empty()) (void)drop("the step stopped with chains held back");
        open_ = false;
        if (why_.empty()) return ran;
        if (err.empty()) err = "flattened step: " + why_;
        return false;
    }
    // Why the open step, or the last one, could not end well; empty when it could.
    const std::string& broken() const noexcept { return why_; }

    // One submit for every chain held.
    bool ring(std::string* err) {
        if (!open_) return true;
        if (!why_.empty()) return detail::refuse(err, why_);
        if (held_.empty()) return true;
        const uint64_t last = first_ + held_.size();
        if (card_->compute_cg_target() != first_) return drop("a launch went past the chains held back", err);
        std::string why;
        if (!card_->launch_chains_batch_async(held_.data(), held_.size(), &why)) {
            return drop(why.empty() ? "the held chains' submit failed" : std::move(why), err);
        }
        if (card_->last_async_chain_target() != last) return drop("the held chains ended on another completion target", err);
        count(held_.size());
        clear_held();
        return true;
    }
    // What is held never goes out, and the step cannot end well any more. Always false.
    bool drop(std::string why, std::string* err = nullptr) {
        clear_held();
        if (open_ && why_.empty()) why_ = std::move(why);
        return detail::refuse(err, why_);
    }

    // ---- The sums inside the chains ----

    // Ahead of staging `sums` sends: rings when they do not fit beside those of the chains held.
    bool room_for(uint32_t sums, std::string* err) { return held_sums_ + sums <= credits_ || ring(err); }
    // The next chain carries them.
    void staged(uint32_t sums) noexcept { next_sums_ += sums; }

    // ---- Launches ----

    bool launch_chain_async(const ::ge::PreparedChain& ch, std::string* err = nullptr) {
        const uint32_t sums  = std::exchange(next_sums_, 0u);
        const bool     holds = open_ && started_ && ch.valid() && ch.in_chain_sob_reset;
        if (!holds || held_.size() >= limits_.max_chains()) {
            if (!ring(err)) return false;
        }
        if (!holds) {
            if (!card_->launch_chain_async(ch, err)) return false;
            if (open_) count(1u);
            return true;
        }
        if (!why_.empty()) return detail::refuse(err, why_);
        if (held_.empty()) first_ = card_->compute_cg_target();
        held_.push_back(&ch);
        held_sums_ += sums;
        return true;
    }
    // One of the engine's own chains: the first with sums starts the hold.
    bool launch_segment(const ::ge::PreparedChain& ch, std::string* err) {
        const bool sums = next_sums_ != 0u;
        if (!launch_chain_async(ch, err)) return false;
        started_ = started_ || (open_ && sums);
        return true;
    }
    bool launch_chain_sync(const ::ge::PreparedChain& ch, ::ge::LaunchTimingUs* timing, std::string* err, double timeout_ms) {
        return ring(err) && card_->launch_chain_sync(ch, timing, err, timeout_ms);
    }
    bool launch_temp_chain_sync(const std::vector<::ge::ChainOpSpec>& ops, const ::ge::ChainBuildOptions& opts,
                                std::string* err, double timeout_ms) {
        return ring(err) && card_->launch_temp_chain_sync(ops, opts, err, timeout_ms);
    }
    // Waits for what went out also when the chains held cannot follow it.
    bool wait_chain(std::string* err, double timeout_ms) {
        ++counts_.waits;
        const bool rung = ring(err);
        return card_->wait_chain(rung ? err : nullptr, timeout_ms) && rung;
    }
    // `build` of a hook's chain behind everything held: it may load a kernel, and the card refuses the hook chains made
    // before that. A kept hook chain is not built, so a step rings here only until its hooks are kept.
    template <class Build>
    auto ahead_of(Build& build) {
        return [this, &build](auto& ops, uint8_t& last_group, std::string* err) { return ring(err) && build(ops, last_group, err); };
    }
    // The target of the newest chain, held or not: the submit gives each chain the next one.
    uint64_t last_async_chain_target() const noexcept {
        return held_.empty() ? card_->last_async_chain_target() : first_ + held_.size();
    }

    // ---- The rest of the card, for the core's templates ----

    bool memcpy_d2h(uint64_t host_va, uint64_t va, uint64_t bytes, double* elapsed_us, std::string* err) {
        return ring(err) && card_->memcpy_d2h(host_va, va, bytes, elapsed_us, err);
    }
    bool memcpy_h2d(uint64_t va, uint64_t host_va, uint64_t bytes, double* elapsed_us, std::string* err) {
        return ring(err) && card_->memcpy_h2d(va, host_va, bytes, elapsed_us, err);
    }
    bool prepare_chain(const std::vector<::ge::ChainOpSpec>& ops, ::ge::PreparedChain& out, const ::ge::ChainBuildOptions& opts,
                       std::string* err) {
        return card_->prepare_chain(ops, out, opts, err);
    }
    void free_prepared_chain(::ge::PreparedChain& ch) {
        (void)ring(nullptr);
        card_->free_prepared_chain(ch);
    }
    uint64_t map_host(void* host, uint64_t bytes, std::string* err) { return card_->map_host(host, bytes, err); }
    void     unmap_host(uint64_t va) { card_->unmap_host(va); }
    bool     is_open() const noexcept { return card_->is_open(); }
    bool     has_async_chain() const noexcept { return card_->has_async_chain(); }
    uint64_t kernel_epoch() const noexcept { return card_->kernel_epoch(); }
    void*    scratch_host_ptr() const noexcept { return card_->scratch_host_ptr(); }
    uint64_t scratch_dev_va() const noexcept { return card_->scratch_dev_va(); }
    uint64_t scratch_bytes() const noexcept { return card_->scratch_bytes(); }

    // The card itself: for host to card copies that launch nothing, and, with nothing held any more, for everybody else.
    Card& for_copies() const noexcept { return *card_; }
    operator Card&() {
        (void)ring(nullptr);  // end() says why it failed
        return *card_;
    }

    const Doorbells& counts() const noexcept { return counts_; }
    void             step_done() noexcept { ++counts_.steps; }

private:
    void count(uint64_t chains) noexcept { ++counts_.rung, counts_.chains += chains; }
    void clear_held() noexcept {
        held_.clear();
        held_sums_ = 0u;
    }

    Card*                                   card_ = nullptr;
    DoorbellLimits                          limits_{};
    Doorbells                               counts_{};
    std::vector<const ::ge::PreparedChain*> held_;
    std::string                             why_;
    uint64_t                                first_     = 0u;     // the card's target ahead of the chains held
    uint32_t                                credits_   = 0u;     // sends the NIC takes at once; 0: not known, none is held
    uint32_t                                held_sums_ = 0u;     // sends of the chains held
    uint32_t                                next_sums_ = 0u;     // sends staged for the chain to come
    bool                                    open_ = false, started_ = false;
};

// The card exchange behind a HeldCard: the sums inside the chains tell it their number before they are staged, the ones
// the exchange launches itself go behind the chains held, and an abort drops them.
template <class Sums, class Card>
class HeldSums {
public:
    using KsobInChainHardwareSpec = typename Sums::KsobInChainHardwareSpec;
    using KsobInChainArSlotPatch  = typename Sums::KsobInChainArSlotPatch;

    void bind(Sums& sums, HeldCard<Card>& held) noexcept { sums_ = &sums, held_ = &held; }

    bool export_inchain_hw_spec(KsobInChainHardwareSpec& out) const {
        if (!sums_->export_inchain_hw_spec(out)) return false;
        held_->sum_credits(out.min_fifo_usable_credits);
        return true;
    }
    bool prepare_inchain_ar_batch(const uint64_t* src, const uint64_t* dst, uint32_t n, size_t elems, bool direct_rx,
                                  std::vector<KsobInChainArSlotPatch>& patches, std::string* err) {
        if (!held_->room_for(n, err) || !sums_->prepare_inchain_ar_batch(src, dst, n, elems, direct_rx, patches, err)) return false;
        held_->staged(n);
        return true;
    }
    void record_inchain_ar_batch_target(const std::vector<KsobInChainArSlotPatch>& patches, uint64_t target) noexcept {
        sums_->record_inchain_ar_batch_target(patches, target);
    }
    void signal_external_abort(const std::string& why) {
        (void)held_->drop(why);
        sums_->signal_external_abort(why);
    }
    bool allreduce_bf16(uint64_t src, uint64_t dst, size_t values, double timeout_ms, std::string* err) {
        return held_->ring(err) && sums_->allreduce_bf16(src, dst, values, timeout_ms, err);
    }
    bool precompile_entry(bool fp32, uint64_t src, uint64_t dst, size_t values, std::string* err) {
        return sums_->precompile_entry(fp32, src, dst, values, err);
    }
    bool           ready() const noexcept { return sums_->ready(); }
    bool           bf16_wire_ready() const noexcept { return sums_->bf16_wire_ready(); }
    bool           small_ring128_active() const noexcept { return sums_->small_ring128_active(); }
    bool           supports_payload(size_t bytes) const noexcept { return sums_->supports_payload(bytes); }
    decltype(auto) ring_telemetry() const noexcept { return sums_->ring_telemetry(); }

private:
    Sums*           sums_ = nullptr;
    HeldCard<Card>* held_ = nullptr;
};

// A rank as the core's direct step sees it with its card and its exchange behind the lane: every other field is the
// rank's own. What takes the rank itself gets it (its card's own launches must not run while chains are held; ring()
// finds such a launch and stops the step).
template <class Rank, class Card, class Sums>
struct HeldRank {
    static constexpr auto kFeed = Rank::kFeed;
    using RankCard              = decltype(Rank::card);
    using RankFeed              = decltype(Rank::feed);

    struct CardSide {
        using PutSlice = typename RankCard::PutSlice;
        RankCard&       own;
        HeldCard<Card>& held;

        HeldCard<Card>& dev() const noexcept { return held; }
        bool put_batch(const std::vector<PutSlice>& slices, std::string& err) const { return own.put_batch(slices, err); }
        bool put(uint64_t va, const void* from, uint64_t bytes, std::string& err) const { return own.put(va, from, bytes, err); }
        bool get(uint64_t va, void* to, uint64_t bytes, std::string& err) const {
            return held.ring(&err) && own.get(va, to, bytes, err);
        }
    };
    struct FeedSide {  // host to card copies on a queue of their own
        RankFeed&                 own;
        decltype(RankFeed::hook)& hook;

        bool try_submit(HeldCard<Card>& dev, size_t part, uint64_t arena, std::string* err) const {
            return own.try_submit(dev.for_copies(), part, arena, err);
        }
        void drain(HeldCard<Card>& dev) const noexcept { own.drain(dev.for_copies()); }
    };

    HeldRank(Rank& r, HeldCard<Card>& held, HeldSums<Sums, Card>& sums)
        : own(r), card{r.card, held}, feed{r.feed, r.feed.hook}, roce_ksob(sums), cfg(r.cfg), rank(r.rank), reduce(r.reduce),
          roce(r.roce), direct_decode(r.direct_decode), direct_decode_live(r.direct_decode_live), short_mla(r.short_mla),
          dense_fp8(r.dense_fp8), active_idx(r.active_idx), steer_card(r.steer_card), tap_sink(r.tap_sink),
          behind_sink(r.behind_sink), tap_wb(r.tap_wb), step_in_dev_va(r.step_in_dev_va), guests(r.guests) {}
    operator Rank&() const noexcept { return own; }

    Rank&                              own;
    CardSide                           card;
    FeedSide                           feed;
    HeldSums<Sums, Card>&              roce_ksob;
    decltype(Rank::cfg)&               cfg;
    decltype(Rank::rank)&              rank;
    decltype(Rank::reduce)&            reduce;
    decltype(Rank::roce)&              roce;
    decltype(Rank::direct_decode)&      direct_decode;
    decltype(Rank::direct_decode_live)& direct_decode_live;
    decltype(Rank::short_mla)&         short_mla;
    decltype(Rank::dense_fp8)&         dense_fp8;
    decltype(Rank::active_idx)&        active_idx;
    decltype(Rank::steer_card)&        steer_card;
    decltype(Rank::tap_sink)&          tap_sink;
    decltype(Rank::behind_sink)&       behind_sink;
    decltype(Rank::tap_wb)&            tap_wb;
    decltype(Rank::step_in_dev_va)&    step_in_dev_va;
    decltype(Rank::guests)&            guests;
};

namespace detail {

// The launches an engine was started with. The core hands them to nobody, and the engine copies them at its start, so
// this is where a lane can stand in front of them.
template <class Chains>
struct EngineLaunches : cc::ChainEngine<Chains> {
    static auto& of(cc::ChainEngine<Chains>& engine) noexcept { return engine.*(&EngineLaunches::backend_); }
};
template <class Chains>
auto& launches_of(cc::ChainEngine<Chains>& engine) noexcept { return EngineLaunches<Chains>::of(engine); }

// `call` behind everything held.
template <class Card, class... Args>
std::function<bool(Args...)> ring_first(HeldCard<Card>& held, std::function<bool(Args...)> call) {
    if (!call) return call;
    return [&held, call = std::move(call)](Args... args) { return held.ring(nullptr) && call(std::forward<Args>(args)...); };
}

}  // namespace detail

// ---- What a rank holds ----

// The owner of a bucket's chains binds `bind`; unbound or with the switch off every launch is declined untouched.
template <class Card>
struct FlatLane {
    ms::Setting    setting = ms::from_env();
    DoorbellLimits limits{};
    Doorbells      counts{};
    // The chains of a launch of `rows` padded rows; false: none kept for it.
    std::function<bool(uint32_t rows, FlatSource&, FlatShape&)> bind;

    bool on() const noexcept { return setting.valid && setting.steps >= 2u && static_cast<bool>(bind); }

    // One launch of the session. `err` is written only when the step stops.
    Flat launch(Card& card, uint32_t rows, std::string& err) {
        FlatSource source;
        FlatShape  shape;
        if (!on() || !bind(rows, source, shape)) return Flat::declined;
        std::string why;
        const Flat  end = flat_step(card, source, shape, limits, counts, why);
        if (end == Flat::failed) err = "flattened step of " + std::to_string(rows) + " rows: " + why;
        return end;
    }
};

// FlatLane, and the live direct decode step on a HeldCard. Off (every value but "1") it binds nothing, and the session's
// calls are the ones of a build without it. A step that fails stops as an ordinary one does, and the lane stays off.
template <class Card, class Sums>
class LiveLane : public FlatLane<Card> {
public:
    bool wanted = ::banz::core::sw::is_one("BANZ_CORE_MULTISTEP_CHAIN");

    // Behind the engine's start and ahead of its first bucket, whose sums must be staged through `sums()`. The engine must
    // not launch any more once the lane is gone.
    template <class Engine>
    void bind_live(Card& card, Sums& sums, Engine& engine) {
        if (!wanted || live_ || !card.has_async_chain()) return;
        held_.bind(card, this->limits);
        sums_.bind(sums, held_);
        auto& launches           = detail::launches_of(engine);
        launches.launch_async_fn = [&held = held_, call = std::move(launches.launch_async_fn)](const ::ge::PreparedChain& ch,
                                                                                               std::string* err) {
            return held.open() ? held.launch_segment(ch, err) : call(ch, err);
        };
        launches.launch_sync_fn     = detail::ring_first(held_, std::move(launches.launch_sync_fn));
        launches.wait_chain_fn      = [&held = held_, call = std::move(launches.wait_chain_fn)](double timeout_ms, std::string* err) {
            const bool rung = held.ring(err);  // what went out is waited for all the same
            return call(timeout_ms, rung ? err : nullptr) && rung;
        };
        launches.submit_ccb_fn      = detail::ring_first(held_, std::move(launches.submit_ccb_fn));
        launches.wait_target_fn     = detail::ring_first(held_, std::move(launches.wait_target_fn));
        launches.read_route_meta_fn = detail::ring_first(held_, std::move(launches.read_route_meta_fn));
        live_                       = true;
    }
    bool live() const noexcept { return live_; }
    bool holding() const noexcept { return held_.open(); }

    HeldCard<Card>&       card() noexcept { return held_; }
    HeldSums<Sums, Card>& sums() noexcept { return sums_; }
    template <class Rank>
    HeldRank<Rank, Card, Sums> view(Rank& r) noexcept { return {r, held_, sums_}; }

    // Whether a launch of `rows` padded rows is held. From 12 rows on it is not: the host builds each layer's expert chain
    // from the counts it reads back from the card, so the chains before it must have run.
    bool takes(uint32_t rows) {
        if (!live_ || off_) return false;
        if (rows <= kMaxDirectRows) return true;
        if (!std::exchange(said_rows_, true)) {
            std::fprintf(stderr, "[INFO] BANZ_CORE_MULTISTEP_CHAIN=1: a launch of %u rows keeps its doorbells: each layer's "
                                 "expert chain is built from counts the host reads back\n", rows);
        }
        return false;
    }

    // One step, `run` the core's own over the rank it is given.
    template <class Rank, class Step>
    bool step(Rank& r, uint32_t rows, std::string& err, Step&& run) {
        const Doorbells before = held_.counts();
        auto            seen   = view(r);
        held_.begin();
        const bool ran = run(seen);
        const bool ok  = held_.end(ran, err);
        if (!held_.broken().empty()) sums_.signal_external_abort(held_.broken());  // the peers wait for sends that never go out
        off_           = off_ || (!ok && !err.empty());
        if (!ok) return false;
        held_.step_done();
        const Doorbells& now = held_.counts();
        if (now.steps == kSaidStep) {
            std::fprintf(stderr, "[INFO] BANZ_CORE_MULTISTEP_CHAIN=1: a step of %u rows rang %llu doorbells for %llu chains\n", rows,
                         static_cast<unsigned long long>(now.rung - before.rung),
                         static_cast<unsigned long long>(now.chains - before.chains));
        }
        return true;
    }

private:
    static constexpr uint64_t kSaidStep = 8u;  // the step whose doorbells are said: its hook chains are kept ones by then

    HeldCard<Card>       held_;
    HeldSums<Sums, Card> sums_;
    bool                 live_ = false, off_ = false, said_rows_ = false;
};

}  // namespace banz::dsv41::multistep
