// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <optional>
#include <span>

namespace banz::core::chain::multistep {

inline constexpr unsigned max_steps = 8;
inline constexpr unsigned max_stop_ids = 32;

struct Setting {
    unsigned steps = 1;
    bool valid = true;
};

[[nodiscard]] constexpr Setting parse(const char* value) noexcept {
    if (!value || !*value) return {};
    if (value[1] || *value < '0' || *value > '8') return {1, false};
    return {*value == '0' ? 1u : static_cast<unsigned>(*value - '0'), true};
}

[[nodiscard]] inline Setting from_env() noexcept {
    return parse(std::getenv("BANZ_CORE_MULTISTEP_CHAIN"));
}

struct Request {
    std::uint32_t position{};  // Next input KV position, within one fixed chat slot.
    std::uint32_t limit{};     // Exclusive context limit.
    std::uint32_t remaining{}; // Generation budget including any terminal token.
    std::uint32_t reserved{};  // Safe consecutive writes across every rank.
    std::uint32_t vocab{};
    std::optional<std::uint32_t> eos{};
    std::span<const std::uint32_t> stops{};
    bool terminal{};
    bool eligible{};           // All adapter prerequisites and rank votes passed.
};

enum class Route { done, invalid, single, chain };

struct Plan {
    Route route;
    unsigned count;
};

[[nodiscard]] constexpr Plan plan(Setting setting, const Request& r) noexcept {
    if (r.terminal || !r.remaining || r.position == r.limit) return {Route::done, 0};
    if (r.position > r.limit || r.limit > std::numeric_limits<std::int32_t>::max() ||
        !r.vocab || (r.eos && *r.eos >= r.vocab)) return {Route::invalid, 0};
    for (auto id : r.stops)
        if (id >= r.vocab) return {Route::invalid, 0};

    // The ordinary path owns its own reservation and capacity checks.
    if (!setting.valid || setting.steps < 2 || setting.steps > max_steps ||
        !r.eligible || r.stops.size() > max_stop_ids) return {Route::single, 1};
    const auto n = std::min<std::uint32_t>(
        {setting.steps, r.limit - r.position, r.remaining, r.reserved});
    return n < 2 ? Plan{Route::single, 1} : Plan{Route::chain, n};
}

struct Ticket {
    std::uint64_t epoch{}; // Unique nonzero lifetime assigned by the owner.
    std::uint64_t sequence{};
    constexpr bool operator==(const Ticket&) const = default;
};

enum class End { full, eos, stop };
struct Result {
    // Normalized host view after the final fence. No implicit wire layout.
    Ticket stamp{};
    std::span<const std::uint32_t> tokens{}; // Only the claimed committed prefix.
    std::uint32_t next_position{};
    End end = End::full;
    bool parity_ok{}; // Includes rank consensus, slot validity and tail guards.
};

struct Commit {
    unsigned count;
    std::uint32_t next_position;
    End end;
};

enum class Phase { idle, building, armed, ready, fault, single_only, serial };
enum class Restore { unknown, idle_and_restored };

// One owner under the stream lock. Build once per attempt, including cached
// replay. The cursor indexes logical ECB segments, never the SCAL producer PI.
class Replay {
public:
    explicit Replay(std::uint64_t epoch) noexcept : ticket_{epoch, 0} {}
    Replay(const Replay&) = delete;
    Replay& operator=(const Replay&) = delete;

    [[nodiscard]] Phase phase() const noexcept { return phase_; }
    [[nodiscard]] unsigned cursor() const noexcept { return cursor_; }
    [[nodiscard]] bool single_allowed() const noexcept {
        return phase_ == Phase::idle || phase_ == Phase::single_only;
    }

    [[nodiscard]] std::optional<Ticket> begin(Setting setting, const Request& r) noexcept {
        if (phase_ != Phase::idle || !ticket_.epoch ||
            ticket_.sequence == std::numeric_limits<std::uint64_t>::max()) return {};
        const auto p = plan(setting, r);
        if (p.route != Route::chain) return {};
        ++ticket_.sequence;
        count_ = p.count;
        base_ = r.position;
        vocab_ = r.vocab;
        eos_ = r.eos;
        stop_count_ = static_cast<unsigned>(r.stops.size());
        std::copy(r.stops.begin(), r.stops.end(), stops_.begin());
        cursor_ = 0;
        phase_ = Phase::building;
        return ticket_;
    }

    // Call once per fully bound segment, monotonically from zero.
    [[nodiscard]] bool append(Ticket t, unsigned index) noexcept {
        if (t != ticket_ || phase_ != Phase::building || index != cursor_ ||
            cursor_ >= count_) return false;
        ++cursor_;
        return true;
    }

    // Safe only before arm, when no doorbell could have been issued.
    [[nodiscard]] bool cancel(Ticket t) noexcept {
        if (t != ticket_ || phase_ != Phase::building) return false;
        reset(Phase::idle);
        return true;
    }

    // Grants exactly one launch attempt. One flattened chain adds one CG unit; chains
    // batched under one doorbell keep a barrier each and add one unit each (`units`).
    [[nodiscard]] bool arm(Ticket t, std::uint64_t previous_target, std::uint64_t units = 1) noexcept {
        if (t != ticket_ || phase_ != Phase::building || cursor_ != count_ || !units ||
            previous_target > std::numeric_limits<std::uint64_t>::max() - units) return false;
        target_ = previous_target + units;
        phase_ = Phase::armed;
        return true;
    }

    // Synchronous StepChains::run owns each submission and wait. This path
    // never arms a flattened chain or fabricates a completion group target.
    [[nodiscard]] bool start_serial(Ticket t) noexcept {
        if (t != ticket_ || phase_ != Phase::building || cursor_) return false;
        phase_ = Phase::serial;
        return true;
    }

    // One fenced token at a time. A terminal token closes the window before
    // the caller can issue another step. Only a complete prefix is publishable.
    [[nodiscard]] bool accept_serial(Ticket t, std::uint32_t position, std::uint32_t token,
                                     bool parity_ok) noexcept {
        if (t != ticket_ || phase_ != Phase::serial) return false;
        if (!parity_ok || cursor_ >= count_ || position != base_ + cursor_ || token >= vocab_) {
            phase_ = Phase::fault;
            return false;
        }
        ++cursor_;
        const End end = classify(token);
        if (cursor_ == count_ || end != End::full) {
            pending_ = {cursor_, base_ + cursor_, end};
            phase_ = Phase::ready;
        }
        return true;
    }

    // Any uncertain submission, failed wait, timeout or peer failure quarantines
    // the entire transaction. A late completion cannot clear this state.
    [[nodiscard]] bool abort(Ticket t) noexcept {
        if (t != ticket_ || (phase_ != Phase::armed && phase_ != Phase::ready && phase_ != Phase::serial)) return false;
        phase_ = Phase::fault;
        return true;
    }

    // Invoke after successful wait_chain for the captured submission target.
    // A stale callback (t) is ignored. A stale device stamp is a current fault.
    [[nodiscard]] bool verify(Ticket t, std::uint64_t submitted_target,
                              const Result& result) noexcept {
        if (t != ticket_ || phase_ != Phase::armed) return false;
        phase_ = Phase::fault;
        const auto n = result.tokens.size();
        if (submitted_target != target_ || result.stamp != t || !result.parity_ok ||
            !n || n > count_ || result.next_position != base_ + n) return false;
        End end = End::full;
        for (auto id : result.tokens) {
            if (end != End::full || id >= vocab_) return false;
            end = classify(id);
        }
        if (end != result.end || (end == End::full && n != count_)) return false;
        pending_ = {static_cast<unsigned>(n), result.next_position, end};
        phase_ = Phase::ready;
        return true;
    }

    // Owner holds the validated result buffers until publication. Commit only
    // after all ranks verified and all remaining publication work is infallible.
    [[nodiscard]] std::optional<Commit> commit(Ticket t) noexcept {
        if (t != ticket_ || phase_ != Phase::ready) return {};
        const auto out = pending_;
        reset(Phase::idle);
        return out;
    }

    [[nodiscard]] bool recover(Ticket t, Restore proof) noexcept {
        if (t != ticket_ || phase_ != Phase::fault ||
            proof != Restore::idle_and_restored) return false;
        reset(Phase::single_only);
        return true;
    }

private:
    [[nodiscard]] End classify(std::uint32_t id) const noexcept {
        if (eos_ && id == *eos_) return End::eos;
        const auto last = stops_.begin() + stop_count_;
        return std::find(stops_.begin(), last, id) == last ? End::full : End::stop;
    }

    void reset(Phase next) noexcept {
        cursor_ = count_ = 0;
        target_ = 0;
        pending_ = {};
        phase_ = next;
    }

    Ticket ticket_;
    Phase phase_ = Phase::idle;
    unsigned cursor_{}, count_{}, stop_count_{};
    std::uint64_t target_{};
    std::uint32_t base_{}, vocab_{};
    std::optional<std::uint32_t> eos_{};
    std::array<std::uint32_t, max_stop_ids> stops_{};
    Commit pending_{};
};

} // namespace banz::core::chain::multistep
