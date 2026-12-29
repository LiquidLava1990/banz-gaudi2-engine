// BANZ_CORE_RW_ORDER in the serve loop (core/READ_WRITE_ORDER_SPEC.md 5): before plan_step the loop asks
// the core read and write order (banz/core/read_write_order.hpp) for the step kind, after the step it tells the order
// what ran and how long it took. The loop holds a Hook pointer; nullptr = off, every step exactly as before.
#pragma once

#include "banz/core/read_write_order.hpp"
#include "banz/core/serve/batch_sched.hpp"

#include <chrono>
#include <functional>
#include <memory>
#include <string>
#include <utility>

namespace banz::core::serve::rw_hook {

namespace crw = banz::core::rw;
using Kind    = crw::StepKind;

// W, Q and whether a waiting prompt has at most one piece of `piece` rows left (a short prompt, a prefix hit with few
// rows left, the last piece of a long prompt), from the loop's slot table: it reads after one writing step.
inline crw::Inputs inputs_of(const sched::BatchScheduler& s, uint32_t piece) noexcept {
    crw::Inputs in{};
    for (uint32_t i = 0u; i < s.max_slots(); ++i) {
        const sched::SlotInfo& c = s.slot(i);
        if (c.state == sched::SlotState::kFree || c.cancelled) continue;
        if (c.state == sched::SlotState::kDecode) {
            in.writers += c.eos_pending ? 0u : 1u;
            continue;
        }
        if (c.prefilled >= c.prompt_len) continue;
        ++in.waiting;
        in.short_waiting = in.short_waiting || c.prompt_len - c.prefilled <= piece;
    }
    return in;
}

// The kind of a plan that ran: pieces only, writers only, or both (kMixed also for an empty plan, never run).
inline Kind kind_of(const sched::StepPlan& p) noexcept {
    if (p.prefills.empty()) return p.decodes.empty() ? Kind::kMixed : Kind::kWrite;
    return p.decodes.empty() ? Kind::kRead : Kind::kMixed;
}

inline double steady_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

class Hook {
public:
    using Clock = std::function<double()>;  // milliseconds; tests give a fake card's clock

    explicit Hook(crw::Rule rule, Clock now = steady_ms) : order_(rule), now_(std::move(now)) {}

    // The kind of the step about to be planned; starts its clock.
    Kind before(const sched::BatchScheduler& s, uint32_t piece) {
        t0_ = now_();
        return order_.next(inputs_of(s, piece));
    }

    // The step of plan `p` ran: its kind, its writers and its wall time go to the order.
    void after(const sched::StepPlan& p) {
        const Kind kind = kind_of(p);
        const bool full = p.scheduled_prefill_tokens >= p.effective_prefill_budget;
        order_.timed(kind, static_cast<uint32_t>(p.decodes.size()), now_() - t0_, full);
        order_.ran(kind);
    }

    const crw::Order& order() const noexcept { return order_; }
    std::string       steps_line() const { return crw::steps_line(order_); }

private:
    crw::Order order_;
    Clock      now_;
    double     t0_ = 0.0;
};

// The switch for this start: nullptr when off (err empty). A misspelt value, or the order beside BANZ_CORE_SCHED
// (shadow or on: the core scheduler plans those steps), returns nullptr with the reason in `err`.
inline std::unique_ptr<Hook> make_hook(bool core_sched_on, std::string& err) {
    crw::Rule rule{};
    if (!crw::rule_from_env(rule, err)) return nullptr;
    if (!rule.on) return nullptr;
    if (core_sched_on) {
        err = "BANZ_CORE_RW_ORDER=on runs on the loop's own scheduler only: set BANZ_CORE_SCHED=off";
        return nullptr;
    }
    return std::make_unique<Hook>(rule);
}

}  // namespace banz::core::serve::rw_hook
