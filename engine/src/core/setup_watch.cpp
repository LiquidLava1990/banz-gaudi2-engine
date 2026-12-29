// banz/core/setup_watch: setups a runner does once for a size it serves, counted before and after it says ready.
#include "banz/core/setup_watch.hpp"

#include <atomic>
#include <cstdio>
#include <mutex>

namespace banz::core {
namespace {

struct State {
    std::atomic<bool> ready{false};
    std::mutex        mu;
    SetupCounts       counts;
};

State& state() {
    static State s;
    return s;
}

} // namespace

void setup_ready() noexcept { state().ready.store(true, std::memory_order_release); }

bool setup_is_ready() noexcept { return state().ready.load(std::memory_order_acquire); }

bool note_setup(std::string_view kind, uint64_t size, double ms, bool say) {
    State&     s    = state();
    const bool late = s.ready.load(std::memory_order_acquire);
    {
        std::lock_guard<std::mutex> lock(s.mu);
        (late ? s.counts.after : s.counts.before) += 1u;
        (late ? s.counts.after_ms : s.counts.before_ms) += ms;
    }
    if (late && say) {
        std::fprintf(stderr, "[WARN] setup after ready: %.*s for %llu took %.1f ms while a request waited\n",
                     static_cast<int>(kind.size()), kind.data(), static_cast<unsigned long long>(size), ms);
    }
    return late;
}

SetupCounts setup_counts() {
    State&                      s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    return s.counts;
}

std::string setup_line() {
    const SetupCounts n = setup_counts();
    char              buf[160];
    std::snprintf(buf, sizeof(buf), "setups before ready %llu (%.1f ms), after ready %llu (%.1f ms)",
                  static_cast<unsigned long long>(n.before), n.before_ms, static_cast<unsigned long long>(n.after),
                  n.after_ms);
    return buf;
}

void reset_setup_watch() {
    State&                      s = state();
    std::lock_guard<std::mutex> lock(s.mu);
    s.counts = SetupCounts{};
    s.ready.store(false, std::memory_order_release);
}

} // namespace banz::core
