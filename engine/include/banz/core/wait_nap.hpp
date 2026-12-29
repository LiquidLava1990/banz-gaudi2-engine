// Card waits that sleep instead of spin (core, any model, any layout; BANZ_WAIT_NAP=1, off by default). A host thread
// that waits for a card launch spins on the completion counter for the whole launch, so beside other programs it holds
// a core it does not need and a foreign thread on its SMT sibling slows it. With the switch on, a wait sleeps (an
// absolute monotonic timer, this thread's timer slack set to 1 ns) until a planned wake, then spins as before. The
// plan never passes the launch's predicted end: the shortest of the last kRuns run times of launches of the same shape
// (CCB bytes and launches queued ahead), measured from submit to the first spin that saw it done, minus the guard
// (BANZ_WAIT_NAP_GUARD_US, default 200). A shape needs kLearn spun runs before its first nap; a wait whose planned nap
// is under BANZ_WAIT_NAP_MIN_US (default 300) does not sleep; one nap is at most kNapCapUs. A nap that wakes after the
// launch ended (a late wake) forgets the shape's runs, so it learns again before its next nap. Runs that ended before
// the wait began never count (their end time is unknown). Header only, own thread only, no lock: a stream's book is
// used by the thread that owns the stream, like the rest of its context.
#pragma once

#include <time.h>

#include <sys/prctl.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace banz::core::wait_nap {

inline constexpr uint32_t kGuardUsDefault = 200u;
inline constexpr uint32_t kMinUsDefault   = 300u;
inline constexpr uint32_t kSettingMaxUs   = 100000u;
inline constexpr int64_t  kNapCapUs       = 50000;
inline constexpr size_t   kShapes         = 64u;   // shapes kept per stream (a hash table, newest wins a slot)
inline constexpr size_t   kRuns           = 8u;    // run times kept per shape
inline constexpr uint32_t kLearn          = 4u;    // spun runs before a shape's first nap
inline constexpr size_t   kOpen           = 32u;   // submits remembered per stream
inline constexpr uint32_t kQueuedMax      = 3u;    // launches ahead of a submit, counted up to this

struct Settings {
    bool     on       = false;
    uint32_t guard_us = kGuardUsDefault;
    uint32_t min_us   = kMinUsDefault;
};

// A whole number in [0, kSettingMaxUs], else `fallback`.
inline uint32_t us_from(const char* v, uint32_t fallback) {
    if (v == nullptr || *v == '\0') return fallback;
    char*               end = nullptr;
    const unsigned long n   = std::strtoul(v, &end, 10);
    if (end == nullptr || *end != '\0' || n > kSettingMaxUs) return fallback;
    return static_cast<uint32_t>(n);
}

inline Settings settings_from(const char* on, const char* guard, const char* min) {
    Settings s;
    s.on       = on != nullptr && on[0] == '1' && on[1] == '\0';
    s.guard_us = us_from(guard, kGuardUsDefault);
    s.min_us   = us_from(min, kMinUsDefault);
    return s;
}

// Read once per process; when on, one [INFO] line says so with the values the process runs with.
inline const Settings& settings() {
    static const Settings s = [] {
        const Settings r = settings_from(std::getenv("BANZ_WAIT_NAP"), std::getenv("BANZ_WAIT_NAP_GUARD_US"),
                                         std::getenv("BANZ_WAIT_NAP_MIN_US"));
        if (r.on) {
            std::fprintf(stderr, "[INFO] wait nap on: card waits sleep until %u us before the shortest of the last %zu "
                                 "runs of their shape (naps under %u us skipped, %u runs to learn)\n",
                         r.guard_us, kRuns, r.min_us, kLearn);
        }
        return r;
    }();
    return s;
}

inline bool on() { return settings().on; }

// Card session arms in one start (BANZ_HOST_CURE_ARM_FILE, rank_place.hpp's watcher writes it): false holds the naps
// while the switch stays on. True when no arm file is named.
inline std::atomic<bool> g_arm_live{true};

// Process wide counters (every stream): the [STATS] line and the tests read them.
struct Counters {
    std::atomic<uint64_t> naps{0u};
    std::atomic<uint64_t> slept_us{0u};
    std::atomic<uint64_t> late{0u};
    std::atomic<uint64_t> learned{0u};
};

inline Counters& counters() {
    static Counters c;
    return c;
}

inline uint64_t shape_of(uint64_t ccb_bytes, uint32_t queued_ahead) {
    return (ccb_bytes << 2u) | std::min(queued_ahead, kQueuedMax);
}

// One stream's submits and run times.
class Book {
public:
    // A launch to `target` of `shape` was submitted at `now_ns` (monotonic).
    void note_submit(uint64_t target, uint64_t shape, int64_t now_ns) {
        Open& o = open_[target % kOpen];
        o       = Open{target, shape, now_ns};
    }

    // The monotonic time to wake at for a wait on `target` that begins at `now_ns`; 0 = no nap.
    int64_t wake_at(uint64_t target, int64_t now_ns, const Settings& s) const {
        const Open* o = find_open(target);
        if (o == nullptr) return 0;
        const Shape* sh = find_shape(o->shape);
        if (sh == nullptr || sh->count < kLearn) return 0;
        const int64_t floor_ns = *std::min_element(sh->runs.begin(), sh->runs.begin() + std::min<size_t>(sh->count, kRuns));
        const int64_t wake     = o->submit_ns + floor_ns - int64_t(s.guard_us) * 1000;
        const int64_t nap      = std::min<int64_t>(wake - now_ns, kNapCapUs * 1000);
        if (nap < int64_t(s.min_us) * 1000) return 0;
        return now_ns + nap;
    }

    // A spin saw `target` done at `now_ns`, the wait having seen it pending first: its run time counts.
    void note_spun_done(uint64_t target, int64_t now_ns) {
        const Open* o = find_open(target);
        if (o == nullptr || now_ns <= o->submit_ns) return;
        Shape& sh                 = shape_slot(o->shape);
        sh.runs[sh.count % kRuns] = now_ns - o->submit_ns;
        if (++sh.count == kLearn) counters().learned.fetch_add(1u, std::memory_order_relaxed);
    }

    // A nap woke after `target` was done: its shape learns again.
    void note_late(uint64_t target) {
        counters().late.fetch_add(1u, std::memory_order_relaxed);
        const Open* o = find_open(target);
        if (o == nullptr) return;
        Shape& sh = shape_slot(o->shape);
        sh.count  = 0u;
    }

    uint32_t runs_of(uint64_t shape) const {
        const Shape* sh = find_shape(shape);
        return sh == nullptr ? 0u : sh->count;
    }

private:
    struct Open {
        uint64_t target    = 0u;
        uint64_t shape     = 0u;
        int64_t  submit_ns = 0;
    };
    struct Shape {
        uint64_t                    key   = ~uint64_t(0);
        uint32_t                    count = 0u;
        std::array<int64_t, kRuns> runs{};
    };

    const Open* find_open(uint64_t target) const {
        const Open& o = open_[target % kOpen];
        return (target != 0u && o.target == target) ? &o : nullptr;
    }
    const Shape* find_shape(uint64_t key) const {
        const Shape& sh = shapes_[key % kShapes];
        return sh.key == key ? &sh : nullptr;
    }
    Shape& shape_slot(uint64_t key) {
        Shape& sh = shapes_[key % kShapes];
        if (sh.key != key) sh = Shape{key, 0u, {}};
        return sh;
    }

    std::array<Open, kOpen>    open_{};
    std::array<Shape, kShapes> shapes_{};
};

inline int64_t now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

// Sleeps this thread until `wake_ns` (monotonic, steady_clock's clock on Linux). The first nap of a thread sets its
// own timer slack to 1 ns (the default 50 us would wake it late). Counts the nap and prints the first one.
inline void nap_until(int64_t wake_ns, uint32_t module_id) {
    thread_local bool slack_set = false;
    if (!slack_set) {
        (void)prctl(PR_SET_TIMERSLACK, 1UL, 0UL, 0UL, 0UL);
        slack_set = true;
    }
    const int64_t start = now_ns();
    timespec      ts{};
    ts.tv_sec  = static_cast<time_t>(wake_ns / 1000000000);
    ts.tv_nsec = static_cast<long>(wake_ns % 1000000000);
    while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, nullptr) != 0) {
        if (now_ns() >= wake_ns) break;  // EINTR: sleep the rest; any other error ends the nap
    }
    Counters&      c = counters();
    const uint64_t n = c.naps.fetch_add(1u, std::memory_order_relaxed) + 1u;
    c.slept_us.fetch_add(static_cast<uint64_t>(std::max<int64_t>(0, now_ns() - start) / 1000), std::memory_order_relaxed);
    if (n == 1u || (n & 0xFFFFu) == 0u) {
        std::fprintf(stderr, "[STATS] wait nap (module %u): naps=%llu slept_ms=%llu late=%llu shapes_learned=%llu\n",
                     module_id, static_cast<unsigned long long>(n),
                     static_cast<unsigned long long>(c.slept_us.load(std::memory_order_relaxed) / 1000u),
                     static_cast<unsigned long long>(c.late.load(std::memory_order_relaxed)),
                     static_cast<unsigned long long>(c.learned.load(std::memory_order_relaxed)));
    }
}

}  // namespace banz::core::wait_nap
