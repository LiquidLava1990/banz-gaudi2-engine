#pragma once
// The longest time a boot waited for one card step, kept apart for one chat, several chats, and any chat beside a prompt
// that is still being read. It is the evidence for how short the step time limit may be. Off by default: without a
// stats object the backend's own functions stay in place. Used by the one thread that launches steps.

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>

namespace banz {

class StepWaitStats {
public:
    // The steps that follow serve `chats` chats; `beside_prompt`: a prompt is still being read.
    void serve(uint32_t chats, bool beside_prompt) noexcept {
        chats_ = chats;
        kind_  = beside_prompt ? 2u : (chats > 1u ? 1u : 0u);
    }
    // One wait of `ms`; a failed wait (time limit, lost card) is only counted. True when it is a new record that is long
    // enough to log at once, so a boot that dies later still shows it.
    bool note(double ms, bool ok) noexcept {
        Kind& k = kinds_[kind_];
        if (!ok) {
            ++k.failed;
            return false;
        }
        ++k.waits;
        k.over_1s += ms > 1000.0;
        k.over_2s += ms > 2000.0;
        if (ms <= k.max_ms) return false;
        k.max_ms = ms;
        k.chats  = chats_;
        return ms >= kLogAtOnceMs;
    }
    double longest_ms() const noexcept {
        double out = 0.0;
        for (const Kind& k : kinds_) out = std::max(out, k.max_ms);
        return out;
    }
    std::string format() const {
        static constexpr std::array<const char*, 3> kNames = {"one_chat", "several_chats", "beside_prompt"};
        std::string out;
        for (size_t i = 0; i < kinds_.size(); ++i) {
            const Kind& k = kinds_[i];
            char part[192];
            std::snprintf(part, sizeof(part), "%s%s={n=%llu max_ms=%.1f chats=%u over_1s=%llu over_2s=%llu failed=%llu}",
                          i ? " " : "", kNames[i], ull(k.waits), k.max_ms, k.chats, ull(k.over_1s), ull(k.over_2s),
                          ull(k.failed));
            out += part;
        }
        return out;
    }
    void log(const char* why) const { std::fprintf(stderr, "[STEP-WAITS] %s %s\n", why, format().c_str()); }

private:
    static constexpr double kLogAtOnceMs = 500.0;
    struct Kind {
        uint64_t waits = 0u, over_1s = 0u, over_2s = 0u, failed = 0u;
        double   max_ms = 0.0;
        uint32_t chats  = 0u;
    };
    static unsigned long long ull(uint64_t v) noexcept { return static_cast<unsigned long long>(v); }

    std::array<Kind, 3> kinds_{};
    uint32_t            chats_ = 1u;
    uint32_t            kind_  = 0u;
};

// `fn`, timed into `stats`, which must outlive it. The arguments and the result pass through unchanged.
template <typename Fn>
auto timed_step_wait(Fn fn, StepWaitStats* stats) {
    return [fn = std::move(fn), stats](auto&&... args) -> bool {
        const auto   start = std::chrono::steady_clock::now();
        const bool   ok    = fn(std::forward<decltype(args)>(args)...);
        const double ms    = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        if (stats->note(ms, ok)) stats->log("record");
        return ok;
    };
}

// Times the two calls of a decode backend that wait for a step. Null `stats`: nothing changes.
template <typename Backend>
void time_step_waits(Backend& backend, StepWaitStats* stats) {
    if (stats == nullptr) return;
    if (backend.wait_chain_fn) backend.wait_chain_fn = timed_step_wait(backend.wait_chain_fn, stats);
    if (backend.launch_sync_fn) backend.launch_sync_fn = timed_step_wait(backend.launch_sync_fn, stats);
}

}  // namespace banz
