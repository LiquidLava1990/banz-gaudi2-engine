// Core step head clock: BANZ_PROF_HEAD=1 splits the time from a step's inputs to its executor's plan step by named
// marks and prints one line a step and rank:
//   [PROF_HEAD] rank=<r> b=<rows> <mark>=<us> ... tot=<us> us
// Each mark holds the time since the mark (or start) before it. Off by default; off reads no clock and keeps no state.
// Each rank thread runs its own step head, so the clock is the calling thread's (step_head_clock()).
#pragma once

#include "banz/core/switch_text.hpp"
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace banz::core {

class StepHeadClock {
public:
    using Clock                     = std::chrono::steady_clock;
    static constexpr size_t kMaxMarks = 24u;

    void start(Clock::time_point now) noexcept {
        n_       = 0u;
        last_    = now;
        running_ = true;
    }

    // `name` must outlive the step (a literal); dropped before start and past kMaxMarks.
    void mark(const char* name, Clock::time_point now) noexcept {
        if (!running_ || n_ >= kMaxMarks) return;
        names_[n_] = name;
        us_[n_]    = std::chrono::duration<double, std::micro>(now - last_).count();
        last_      = now;
        ++n_;
    }

    // The step's line, and the clock stops; empty when it was not started.
    std::string finish(uint32_t rank, uint32_t rows) {
        if (!running_) return {};
        running_      = false;
        std::string s = "[PROF_HEAD] rank=" + std::to_string(rank) + " b=" + std::to_string(rows);
        char        buf[96];
        double      tot = 0.0;
        for (size_t i = 0u; i < n_; ++i) {
            std::snprintf(buf, sizeof(buf), " %s=%.1f", names_[i], us_[i]);
            s += buf;
            tot += us_[i];
        }
        std::snprintf(buf, sizeof(buf), " tot=%.1f us\n", tot);
        return s + buf;
    }

    size_t marks() const noexcept { return n_; }
    bool   running() const noexcept { return running_; }

private:
    std::array<const char*, kMaxMarks> names_{};
    std::array<double, kMaxMarks>      us_{};
    size_t                             n_ = 0u;
    Clock::time_point                  last_{};
    bool                               running_ = false;
};

// BANZ_PROF_HEAD: only "1" turns the clock on.
inline bool step_head_clock_on_from_env() noexcept { return ::banz::core::sw::is_one("BANZ_PROF_HEAD"); }

// Read once per process.
inline bool step_head_clock_on() noexcept {
    static const bool on = step_head_clock_on_from_env();
    return on;
}

inline StepHeadClock& step_head_clock() noexcept {
    thread_local StepHeadClock clock;
    return clock;
}

// The hook points' calls: nothing while BANZ_PROF_HEAD is off.
inline void head_start() noexcept {
    if (step_head_clock_on()) step_head_clock().start(StepHeadClock::Clock::now());
}

inline void head_mark(const char* name) noexcept {
    if (step_head_clock_on()) step_head_clock().mark(name, StepHeadClock::Clock::now());
}

// Prints the step's line when it goes out of scope (after the step's work, never inside the head).
class StepHeadLine {
public:
    StepHeadLine(uint32_t rank, uint32_t rows) noexcept : rank_(rank), rows_(rows) {}
    ~StepHeadLine() {
        if (!step_head_clock_on()) return;
        const std::string line = step_head_clock().finish(rank_, rows_);
        if (!line.empty()) std::fputs(line.c_str(), stderr);
    }
    StepHeadLine(const StepHeadLine&)            = delete;
    StepHeadLine& operator=(const StepHeadLine&) = delete;

private:
    uint32_t rank_;
    uint32_t rows_;
};

}  // namespace banz::core
