// Core: the spin-then-park fan-out barrier of a crew of card threads (a leader posts a work generation, every worker
// takes it once and reports). Header only; the spin budget is a parameter (a model reads its own switch for it).
#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace banz::core {

// ---- Spin-then-park fan-out barrier (the crew's 4-rank decode / verify / MTP hand-off) ----

inline constexpr uint32_t kFanoutSpinDefaultUs = 200u;
inline constexpr uint32_t kFanoutSpinMaxUs     = 5000u;
inline constexpr uint32_t kFanoutPauseBurst    = 32u;  // relax hints between two clock reads
inline constexpr uint32_t kFanoutSpinForever   = 0xFFFFFFFFu;  // never sleeps (no switch text gives it: above the cap)

// The spin budget text `v` in microseconds: unset, empty or malformed gives the default, above the cap gives the cap.
inline uint32_t fanout_spin_us_parse(const char* v) noexcept {
    if (v == nullptr || v[0] < '0' || v[0] > '9') return kFanoutSpinDefaultUs;
    char*               endp   = nullptr;
    const unsigned long parsed = std::strtoul(v, &endp, 10);
    if (endp == v || *endp != '\0') return kFanoutSpinDefaultUs;
    return parsed > kFanoutSpinMaxUs ? kFanoutSpinMaxUs : static_cast<uint32_t>(parsed);
}

inline void fanout_cpu_relax() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#else
    std::this_thread::yield();
#endif
}

// Polls `ready` until it holds or `spin_us` elapse: bursts of relax hints, a yield after each burst once half the
// budget is gone. True when `ready` held before the budget ran out.
template <typename Ready>
inline bool fanout_spin_until(uint32_t spin_us, Ready&& ready) {
    if (ready()) return true;
    if (spin_us == 0u) return false;
    if (spin_us == kFanoutSpinForever) {
        while (!ready()) fanout_cpu_relax();
        return true;
    }
    using clk           = std::chrono::steady_clock;
    const auto t0       = clk::now();
    const auto budget   = std::chrono::microseconds(spin_us);
    const auto deadline = t0 + budget;
    const auto half     = t0 + budget / 2;
    for (;;) {
        for (uint32_t k = 0u; k < kFanoutPauseBurst; ++k) {
            if (ready()) return true;
            fanout_cpu_relax();
        }
        const auto now = clk::now();
        if (now >= deadline) return ready();
        if (now >= half) std::this_thread::yield();
    }
}

// One crew's fan-out barrier: a leader posts a work generation, every one of `world` workers takes it once and reports it.
// No lock lies on an order's way: the generation and its work are one side's lines, every worker reports on a line only it
// writes. A mutex is taken only by a side that sleeps past its spin and by the one that wakes it. One leader at a time; it
// posts when all have reported the generation before.
template <typename Work>
class FanoutBarrier {
public:
    static constexpr uint64_t kOpening = 1u;  // the workers' own start as the first generation (begin)

    FanoutBarrier(uint32_t world, uint32_t spin_us) : spin_us_(spin_us), seats_(world) {}

    uint32_t spin_us() const noexcept { return spin_us_; }
    uint64_t serial() const noexcept { return out_.serial.load(); }

    // Leader, before the workers' threads: each reports kOpening once before it asks for work after it.
    void begin() noexcept { out_.serial.store(kOpening); }

    // Leader: publishes `w` as the next generation.
    void post(const Work& w) {
        out_.work = w;
        out_.serial.store(out_.serial.load(std::memory_order_relaxed) + 1u);
        wake(workers_);
    }

    // Leader: no generation follows; a worker still takes the one that is out.
    void close() {
        out_.closed.store(true);
        wake(workers_);
    }

    // Leader: returns once every worker reported the last generation.
    void wait_all_done() {
        const uint64_t want = out_.serial.load();
        size_t         at   = 0u;
        wait(leader_, [&] {
            while (at < seats_.size() && seats_[at].done.load() >= want) ++at;
            return at == seats_.size();
        });
    }

    // Worker: the work of the generation after `seen`, which stands until this worker reported it; nullptr once closed.
    const Work* next(uint64_t& seen) {
        wait(workers_, [&] { return out_.serial.load() != seen || out_.closed.load(); });
        const uint64_t now = out_.serial.load();
        if (now == seen) return nullptr;
        seen = now;
        return &out_.work;
    }

    // Worker: it is through with generation `seen`.
    void report(uint32_t worker, uint64_t seen) {
        seats_[worker].done.store(seen);
        wake(leader_);
    }

private:
    struct alignas(64) Seat {
        std::atomic<uint64_t> done{0u};
    };
    struct alignas(64) Out {
        std::atomic<uint64_t> serial{0u};
        std::atomic<bool>     closed{false};
        Work                  work{};
    };
    struct alignas(64) Side {
        std::atomic<uint32_t>   asleep{0u};
        std::mutex              mu;
        std::condition_variable cv;
    };

    // A sleeper counts itself before it looks once more, the other side looks for sleepers behind its store: both in the one
    // order of all seq_cst operations, so one of them sees the other.
    template <typename Ready>
    void wait(Side& side, Ready&& ready) {
        if (fanout_spin_until(spin_us_, ready)) return;
        std::unique_lock<std::mutex> lock(side.mu);
        side.asleep.fetch_add(1u);
        side.cv.wait(lock, ready);
        side.asleep.fetch_sub(1u);
    }
    static void wake(Side& side) {
        if (side.asleep.load() == 0u) return;
        { const std::lock_guard<std::mutex> lock(side.mu); }
        side.cv.notify_all();
    }

    const uint32_t    spin_us_;
    Out               out_;
    std::vector<Seat> seats_;
    Side              workers_, leader_;
};

}  // namespace banz::core
