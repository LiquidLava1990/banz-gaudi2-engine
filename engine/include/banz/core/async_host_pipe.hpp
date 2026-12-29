// SPDX-License-Identifier: Apache-2.0
// BANZ_CORE_ASYNC_HOST_PIPE=1 (off unless exactly 1): host work of a step moved beside the card's work.
//   NextPrep   two buffers: while the card runs step n a thread fills the back one for the step that most likely
//              follows; step n + 1 takes it only when its key is exactly the one it was made for, else it builds its own
//              as ever. A wrong guess costs a thread's time, never a wrong byte.
//   LogBehind  log lines written by a thread of their own, in their order; drained before the process ends.
//   trace      BANZ_CORE_STEP_HOST_TRACE=1: a rank's host time a launch in prep, h2d, run_wait and d2h (own switch).
// The step thread stays the only one that talks to the card and the only one that orders steps. No model.
#pragma once

#include "banz/core/jobs_behind.hpp"
#include "banz/core/switch_text.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>

namespace banz::core::pipe {

inline constexpr const char* kSwitch = "BANZ_CORE_ASYNC_HOST_PIPE";

inline bool on() {
    static const bool v = sw::is_one(kSwitch);
    return v;
}

// One prepared next step. Called by one thread (the step's); `build` runs on another and may touch only what it is
// given and what stays unchanged until the next take() or cancel(), which wait for it.
template <class Key, class Tables>
class NextPrep {
public:
    // Fills the back buffer for `key` behind the caller. A prep not taken yet is dropped first.
    void start(Key key, std::function<bool(const Key&, Tables&)> build) {
        cancel();
        key_   = std::move(key);
        ready_ = false;
        jobs_.post([this, build = std::move(build)] { ready_ = build(*key_, back_); });
    }

    // The tables made for exactly `key`, now in front (valid until the next take that hits); nullptr when there are none:
    // another key, a build that said no or threw. Either way nothing is prepared afterwards.
    Tables* take(const Key& key) {
        if (!settle() || !(*key_ == key)) return key_.reset(), ++misses_, nullptr;
        key_.reset();
        std::swap(front_, back_);
        return ++hits_, &front_;
    }

    void cancel() noexcept {
        (void)settle();
        key_.reset();
    }

    uint64_t hits() const noexcept { return hits_; }
    uint64_t misses() const noexcept { return misses_; }

private:
    bool settle() noexcept {
        if (!key_) return false;
        try {
            jobs_.join();
        } catch (...) {  // the caller builds its own tables: a prep may fail, the step may not for it
            return false;
        }
        return ready_;
    }

    Tables             front_{}, back_{};
    std::optional<Key> key_;
    bool               ready_ = false;  // written by the job, read after join
    uint64_t           hits_ = 0u, misses_ = 0u;
    JobsBehind         jobs_;  // last: its thread ends before what it writes
};

// Lines to a sink from a thread of its own, in the order they came. `most` lines wait at most: past that the caller
// waits for them, so a slow terminal holds memory down and drops nothing.
class LogBehind {
public:
    using Sink = std::function<void(const std::string&)>;
    explicit LogBehind(Sink sink, size_t most = 4096u) : sink_(std::move(sink)), most_(most) {}

    void add(std::function<std::string()> line) {
        if (waiting_.load(std::memory_order_acquire) >= most_) drain();
        waiting_.fetch_add(1u, std::memory_order_acq_rel);
        jobs_.post([this, line = std::move(line)] {
            struct Done {
                std::atomic<size_t>& n;
                ~Done() { n.fetch_sub(1u, std::memory_order_acq_rel); }
            } done{waiting_};
            sink_(line());
        });
    }

    // Every line added before is written. A line that threw is lost, the ones after it are not.
    void drain() noexcept {
        try {
            jobs_.join();
        } catch (...) {
        }
    }
    size_t waiting() const noexcept { return waiting_.load(std::memory_order_acquire); }

private:
    Sink                sink_;
    const size_t        most_;
    std::atomic<size_t> waiting_{0u};
    JobsBehind          jobs_;
};

namespace detail {
inline std::atomic<LogBehind*> g_log{nullptr};
}

// The process's log thread, made at the first line; never freed, so a line of a late thread finds it.
inline LogBehind& log() {
    static LogBehind* const one = [] {
        auto* made = new LogBehind([](const std::string& s) { std::fwrite(s.data(), 1u, s.size(), stderr); });
        detail::g_log.store(made, std::memory_order_release);
        std::atexit([] { detail::g_log.load(std::memory_order_acquire)->drain(); });
        return made;
    }();
    return *one;
}

// Before std::_Exit and before an error line: the lines so far are out. Nothing when no line ever went behind.
inline void drain_log() noexcept {
    if (LogBehind* l = detail::g_log.load(std::memory_order_acquire); l != nullptr) l->drain();
}

namespace detail {
template <class T>
inline T plain(const T& v) noexcept { return v; }
inline const char* plain(const std::string& s) noexcept { return s.c_str(); }
}  // namespace detail

// A stderr line: with the switch it is formatted and written behind the caller, else here and now. `format` must be a
// literal; a text argument is a std::string, or a const char* that lives as long as the process.
template <class... Args>
inline void log_line(const char* format, Args... args) {
    if (!on()) {
        std::fprintf(stderr, format, detail::plain(args)...);
        return;
    }
    log().add([format, args...] {
        const int   n = std::snprintf(nullptr, 0u, format, detail::plain(args)...);
        std::string s(n > 0 ? size_t(n) : 0u, '\0');
        if (n > 0) std::snprintf(s.data(), s.size() + 1u, format, detail::plain(args)...);
        return s;
    });
}

// BANZ_CORE_STEP_HOST_TRACE=1 (off unless exactly 1): the host's time around each launch a rank runs, in four parts:
//   prep      tables and step inputs built on the host (a prepared slab taken, its wait included)
//   h2d       copies to the card: table and slab DMA, step inputs, card side row fills
//   run_wait  the launch from its start to its end on the host, less the parts timed inside it
//   d2h       reads from the card the caller times (hidden taps, the expert overflow latch)
// Each part counts its own time only (a part inside another is taken out of the outer one). A line every kEvery
// launches a rank, and one at the end. Off: no span reads a clock, nothing is kept.
namespace trace {

inline constexpr const char* kSwitch = "BANZ_CORE_STEP_HOST_TRACE";
inline constexpr uint64_t    kEvery  = 256u;

inline bool on() {
    static const bool v = sw::is_one(kSwitch);
    return v;
}

enum Part : uint8_t { kPrep = 0u, kH2d, kRunWait, kD2h, kParts };

// Sums over some launches.
struct Sums {
    uint64_t us[kParts]{};
    uint64_t launches = 0u, rows = 0u, padded = 0u;

    void add(const Sums& o) noexcept {
        for (size_t p = 0u; p < kParts; ++p) us[p] += o.us[p];
        launches += o.launches, rows += o.rows, padded += o.padded;
    }
};

// What a prepared next step did (NextPrep hits and misses), for the line.
struct PrepCounts {
    uint64_t hits = 0u, misses = 0u;
};

// One rank's parts. Used by the rank's step thread only (one launch at a time on a rank).
class StepHost {
public:
    void add(Part p, uint64_t us) noexcept { window_.us[p] += us; }

    // A launch of `rows` real rows padded to `padded` ended; every kEvery launches a line tagged `tag` (a literal).
    void launch_done(const char* tag, uint32_t rank, uint32_t rows, uint32_t padded, PrepCounts prep) {
        ++window_.launches, window_.rows += rows, window_.padded += padded;
        if (window_.launches < kEvery) return;
        say(tag, rank, window_, prep, false);
        total_.add(window_);
        window_ = Sums{};
    }

    // The line over every launch since the start; nothing when the rank ran none.
    void say_end(const char* tag, uint32_t rank, PrepCounts prep) const {
        Sums all = total_;
        all.add(window_);
        if (all.launches > 0u) say(tag, rank, all, prep, true);
    }

private:
    friend class Span;
    static void say(const char* tag, uint32_t rank, const Sums& s, PrepCounts prep, bool end) {
        const double n    = double(s.launches);
        const double host = double(s.us[kPrep] + s.us[kH2d] + s.us[kD2h]);
        log_line("[%s] rank=%u launches=%llu rows=%.1f padded=%.1f prep_us=%.1f h2d_us=%.1f run_wait_us=%.1f d2h_us=%.1f "
                 "host_us=%.1f prep_hits=%llu prep_misses=%llu end=%d\n",
                 tag, rank, static_cast<unsigned long long>(s.launches), double(s.rows) / n, double(s.padded) / n,
                 double(s.us[kPrep]) / n, double(s.us[kH2d]) / n, double(s.us[kRunWait]) / n, double(s.us[kD2h]) / n,
                 host / n, static_cast<unsigned long long>(prep.hits), static_cast<unsigned long long>(prep.misses),
                 end ? 1 : 0);
    }

    Sums     window_{}, total_{};
    uint64_t inner_ = 0u;  // the time of the spans ended inside the one open now
};

inline uint64_t now_us() noexcept {
    return uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(
                        std::chrono::steady_clock::now().time_since_epoch())
                        .count());
}

// One part's time from here to the end of the scope, less the spans inside it. nullptr: nothing, no clock read.
class Span {
public:
    Span(StepHost* host, Part part) noexcept : host_(host), part_(part) {
        if (host_ == nullptr) return;
        outer_ = std::exchange(host_->inner_, 0u);
        t0_    = now_us();
    }
    ~Span() {
        if (host_ == nullptr) return;
        const uint64_t took = now_us() - t0_;
        host_->add(part_, took > host_->inner_ ? took - host_->inner_ : 0u);
        host_->inner_ = outer_ + took;
    }
    Span(const Span&)            = delete;
    Span& operator=(const Span&) = delete;

private:
    StepHost* host_;
    Part      part_;
    uint64_t  outer_ = 0u, t0_ = 0u;
};

}  // namespace trace

}  // namespace banz::core::pipe
