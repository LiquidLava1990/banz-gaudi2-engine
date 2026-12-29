// SPDX-License-Identifier: Apache-2.0
#pragma once
// The books of the commit behind the check (commit_behind.hpp) as the crew that runs the checks keeps them: this check's
// plan, the checks no accept has settled yet, the counters and their line. All calls come from the crew's own thread; the
// ranks only read `step()` while a check runs. No model: `Tap` is the crew's tap row, `Ring` a chat's drafter ring.
#include "banz/core/session/commit_behind.hpp"

#include <cstdint>
#include <cstdio>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace banz::core::session::behind {

template <class Tap, class Ring>
class Books {
public:
    using RingOf = std::function<Ring*(uint32_t slot)>;  // a chat's drafter ring, nullptr without one
    Books(const Behind& b, RingOf ring_of) : b_(b), ring_of_(std::move(ring_of)) {}
    ~Books() { say("summary"); }
    Books(const Books&)            = delete;
    Books& operator=(const Books&) = delete;

    // Before a check's order: the chats whose rows the ranks commit behind it (none unless `drafts` and the switch).
    template <class Row>
    void plan(const std::vector<Row>& rows, bool drafts) {
        step_ = StepPlan{};
        if (!drafts || !on()) return;
        step_ = plan_step(b_, rows, [this](uint32_t slot, int32_t pos) {
            const Ring* ring = ring_of_(slot);
            return ring != nullptr && ring->holds(pos);
        });
        ct_.checks += step_.any() ? 1u : 0u;
        ct_.chats += step_.chats.size();
        ct_.fallbacks += step_.plan.fallbacks.size();
    }

    // After it: the planned chats' ring rows are loose until the accept (also when the order failed: the card may
    // have written some of them, so none is read before an accept says which).
    void after(bool ok) {
        if (!step_.any()) return;
        for (const bh::Chat& c : step_.chats) {
            Ring* ring = ring_of_(c.slot);
            if (ring == nullptr) continue;
            after_check(*ring, c);
            pending_.wrote(c.slot, c.first, c.rows);
            ct_.loose += c.rows;
        }
        if (ok && !said_) {
            said_ = true;
            std::fprintf(stderr, "[INFO] %s=1: the commit of %zu rows of %zu chats ran behind the check on every rank\n",
                         bh::kLever, step_.plan.rows.size(), step_.chats.size());
        }
        if (ct_.checks % kEvery == 0u) say("counters");
        step_ = StepPlan{};
    }

    // The tap rows a server still reads: all of them, or those of the chats that are not planned.
    const std::vector<Tap>& unplanned(const std::vector<Tap>& fed) {
        if (!step_.any()) return fed;
        left_.clear();
        for (const Tap& t : fed) {
            if (!step_.planned(t.slot)) left_.push_back(t);
        }
        return left_;
    }

    // The accept of a planned check: the kept rows become committed in the books, the rest stay unread.
    void accept(uint32_t slot, int32_t p, uint32_t kept) {
        bh::Settled st;
        Ring*       ring = ring_of_(slot);
        if (ring == nullptr || p < 0 || !pending_.open(slot)) return;
        std::string err;
        if (!pending_.take(slot, uint64_t(p), kept, st, &err)) {
            ++ct_.lost;
            return;
        }
        settled(*ring, st, uint64_t(p));
        ++ct_.settled;
    }

    void            drop(uint32_t slot) { pending_.drop(slot); }
    const StepPlan& step() const noexcept { return step_; }
    Counters&       counters() noexcept { return ct_; }

private:
    static constexpr uint64_t kEvery = 256u;  // planned checks between two counter lines

    // The counters as one line: "counters" while running, "summary" at the end; none without a planned check.
    void say(const char* what) const {
        if (ct_.checks == 0u) return;
        const auto n = [](uint64_t v) { return static_cast<unsigned long long>(v); };
        std::fprintf(stderr,
                     "[DRAFT_BEHIND] %s checks=%llu chats=%llu rows=%llu launches=%llu card_ms=%.3f fallbacks=%llu "
                     "settled=%llu loose=%llu lost=%llu\n",
                     what, n(ct_.checks), n(ct_.chats), n(ct_.rows), n(ct_.launches), ct_.card_ms, n(ct_.fallbacks),
                     n(ct_.settled), n(ct_.loose), n(ct_.lost));
    }

    Behind           b_;
    RingOf           ring_of_;
    StepPlan         step_;     // this check's plan
    bh::Pending      pending_;  // checks not settled
    Counters         ct_;
    std::vector<Tap> left_;     // the tap rows not planned
    bool             said_ = false;
};

}  // namespace banz::core::session::behind
