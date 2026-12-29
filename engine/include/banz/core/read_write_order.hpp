// Read and write order (BANZ_CORE_RW_ORDER), the serve loop's one rule for prompt pieces beside writing chats, with
// two settings. "apart" (on): while chats write and prompts wait for their first word, steps never mix: a prompt piece
// reads alone, then k writing steps run with no piece, k from the writers' share of the time and the measured step
// costs (core/READ_WRITE_ORDER_SPEC.md 5). "mixed" (off, the default): pieces and writers share a step when the card
// runs them as one call (BatchStepper::fit_mixed, which may cut the pieces); a step it does not take whole reads its
// pieces alone and the writers write the next step. Pure host logic between launches, the same for every card count
// and layout; a card that takes every step whole (the default) plans every step as before.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace banz::core::rw {

// What a step carries: kMixed plans as before (pieces and writers together); kRead a piece alone; kWrite writers alone.
enum class StepKind : uint8_t { kMixed = 0u, kRead = 1u, kWrite = 2u };

inline constexpr uint32_t kMaxK       = 8u;   // most writing steps between two pieces (k_max bound)
inline constexpr uint32_t kMaxWriters = 64u;  // writer counts that keep their own measured step cost

struct Rule {
    bool     on      = false;
    double   f_lo    = 0.2;    // least writer share of the time while prompts wait (first words first)
    double   f_hi    = 0.5;    // most writer share (writers first)
    uint32_t k_max   = kMaxK;  // most writing steps between two pieces: every waiting prompt reads within k_max + 1
    uint32_t k_fixed = 0u;     // BANZ_CORE_RW_ORDER_K: k forced to 1..k_max for a card comparison; 0 = the rule
};

struct Inputs {
    uint32_t writers       = 0u;     // W: chats able to write this step
    uint32_t waiting       = 0u;     // Q: chats with prompt left (still waiting for their first word)
    bool     short_waiting = false;  // a waiting prompt with at most one piece left: it reads after one writing step
};

// k of the rule: round(p x f / (1 - f) / s) within 1..k_max with f = clamp(W / (W + Q), f_lo, f_hi), p the last
// piece alone and s a writing step of W writers, both in ms. 0 when nobody writes or nobody waits (no order needed).
// A waiting prompt that fits whole in one piece, or costs not yet measured, give 1: first words first.
inline uint32_t writes_between(const Rule& r, const Inputs& in, double piece_ms, double write_ms) noexcept {
    if (in.writers == 0u || in.waiting == 0u) return 0u;
    const uint32_t k_max = std::clamp(r.k_max, 1u, kMaxK);
    if (in.short_waiting) return 1u;
    if (r.k_fixed > 0u) return std::min(r.k_fixed, k_max);
    if (!(piece_ms > 0.0) || !(write_ms > 0.0)) return 1u;
    const double share = double(in.writers) / double(in.writers + in.waiting);
    const double f     = std::clamp(share, r.f_lo, std::min(r.f_hi, 0.95));
    const double k     = std::round(piece_ms * f / (1.0 - f) / write_ms);
    return uint32_t(std::clamp(k, 1.0, double(k_max)));
}

// The order's state across steps: writing steps since the last piece, the last full piece's cost, and a writing
// step's cost by writer count (both smoothed over the steps that ran).
class Order {
public:
    explicit Order(Rule rule = {}) noexcept : rule_(rule) {}

    const Rule& rule() const noexcept { return rule_; }

    // The kind of the next step: kMixed when off, nobody writes or nobody waits (as before); else a piece alone once
    // k writing steps ran since the last piece, a writing step before that.
    StepKind next(const Inputs& in) const noexcept {
        if (!rule_.on || in.writers == 0u || in.waiting == 0u) return StepKind::kMixed;
        return writes_ < k_for(in) ? StepKind::kWrite : StepKind::kRead;
    }

    uint32_t k_for(const Inputs& in) const noexcept {
        return writes_between(rule_, in, piece_ms_, write_ms(in.writers));
    }

    // A step ran; its kind from what its plan carried (pieces only, writers only, or both).
    void ran(StepKind kind) noexcept {
        ++steps_[size_t(kind)];
        writes_ = kind == StepKind::kWrite ? std::min(writes_ + 1u, kMaxK) : 0u;
    }

    // Its wall time: a full piece alone sets p (a short last piece only until a full one ran), a writing step the
    // cost of its writer count. Unmeasured (ms <= 0) changes nothing.
    void timed(StepKind kind, uint32_t writers, double ms, bool full_piece) noexcept {
        if (!(ms > 0.0)) return;
        if (kind == StepKind::kRead && (full_piece || !full_seen_)) {
            piece_ms_  = smooth(full_seen_ ? piece_ms_ : 0.0, ms);
            full_seen_ = full_seen_ || full_piece;
        }
        if (kind == StepKind::kWrite && writers > 0u) {
            double& s = write_ms_[std::min(writers, kMaxWriters) - 1u];
            s         = smooth(s, ms);
        }
    }

    // The measured writing step of `writers` writers, or of the nearest count measured; 0 when none is.
    double write_ms(uint32_t writers) const noexcept {
        if (writers == 0u) return 0.0;
        const int at = int(std::min(writers, kMaxWriters)) - 1;
        for (int d = 0; d < int(kMaxWriters); ++d) {
            if (at - d >= 0 && write_ms_[size_t(at - d)] > 0.0) return write_ms_[size_t(at - d)];
            if (at + d < int(kMaxWriters) && write_ms_[size_t(at + d)] > 0.0) return write_ms_[size_t(at + d)];
        }
        return 0.0;
    }

    double   piece_ms() const noexcept { return piece_ms_; }
    uint64_t steps(StepKind kind) const noexcept { return steps_[size_t(kind)]; }

private:
    static double smooth(double old_ms, double ms) noexcept { return old_ms > 0.0 ? 0.75 * old_ms + 0.25 * ms : ms; }

    Rule                              rule_;
    uint32_t                          writes_    = kMaxK;  // nothing read yet: a waiting prompt reads first
    bool                              full_seen_ = false;
    double                            piece_ms_  = 0.0;
    std::array<double, kMaxWriters>   write_ms_{};
    std::array<uint64_t, 3>           steps_{};
};

// BANZ_CORE_RW_ORDER unset, "", "0", "off" or "mixed" = off (mixed); "1", "on" or "apart" = on (apart).
// BANZ_CORE_RW_ORDER_K unset or "" = k from the rule; 1..k_max forces k (only with the order on). Any other value
// returns false with the reason in `err`: a start with a misspelt switch stops instead of running without it.
inline bool rule_from_env(Rule& r, std::string& err) {
    r                    = Rule{};
    const char*       v  = std::getenv("BANZ_CORE_RW_ORDER");
    const std::string on = v == nullptr ? "" : v;
    if (on == "1" || on == "on" || on == "apart") {
        r.on = true;
    } else if (!(on.empty() || on == "0" || on == "off" || on == "mixed")) {
        err = "BANZ_CORE_RW_ORDER=" + on + " is not a choice: give mixed (or off, 0, unset) or apart (or on, 1)";
        return false;
    }
    const char* kv = std::getenv("BANZ_CORE_RW_ORDER_K");
    if (kv == nullptr || kv[0] == '\0') return true;
    char*               end = nullptr;
    const unsigned long k   = std::strtoul(kv, &end, 10);
    if (end == kv || *end != '\0' || kv[0] == '-' || k < 1u || k > r.k_max) {
        err = std::string("BANZ_CORE_RW_ORDER_K=") + kv + " is not a choice: give 1 to " + std::to_string(r.k_max);
        return false;
    }
    if (!r.on) {
        err = std::string("BANZ_CORE_RW_ORDER_K=") + kv + " needs BANZ_CORE_RW_ORDER=on";
        return false;
    }
    r.k_fixed = uint32_t(k);
    return true;
}

// The start line of a process with the order on (card sessions check it).
inline std::string start_line(const Rule& r) {
    char buf[160];
    if (r.k_fixed > 0u) {
        std::snprintf(buf, sizeof buf, "[INFO] core rw_order: on (k fixed %u)", r.k_fixed);
    } else {
        std::snprintf(buf, sizeof buf, "[INFO] core rw_order: on (k from the rule, writer share %.2f to %.2f, k 1 to %u)",
                      r.f_lo, r.f_hi, r.k_max);
    }
    return buf;
}

// Steps by kind since the start, and the order's measured costs (one line a request end).
inline std::string steps_line(const Order& o) {
    char buf[200];
    std::snprintf(buf, sizeof buf, "[RW_ORDER] steps read %llu write %llu mixed %llu; piece %.1f ms",
                  static_cast<unsigned long long>(o.steps(StepKind::kRead)),
                  static_cast<unsigned long long>(o.steps(StepKind::kWrite)),
                  static_cast<unsigned long long>(o.steps(StepKind::kMixed)), o.piece_ms());
    return buf;
}

}  // namespace banz::core::rw
