#pragma once
// Decode-aware FP8 hot-expert set for CompactMoE (`BANZ_DSV41_CM_HOT_DECODE=<steps>`, default off) and the
// `[PROF_CM_REUSE]` step counters.
//
// Today the resident FP8 experts (HotExpertFp8Cache, `BANZ_DSV41_HOT_EXPERT_FP8_MIB`) are chosen by routed token
// counts after the first step and refreshed every 4096 steps, so a prompt-reading step decides them for decode.
// With the flag the cache re-chooses every <steps> steps by presence: one unit per step in which a local expert
// is active (a hit saves one unpack however many rows it serves), halved at each refresh so recent steps weigh
// most. Same slots, same memory, same unpack-to-HBM refill and the same 1.25x hysteresis; only the score and the
// interval change. The reuse counters (rank 0, BANZ_DSV41_PROF_STEP only) give the share of a step's active local
// experts that were active in the previous step (the most any keep-last-step cache could serve) and the share
// already resident in the hot set.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <unordered_map>
#include <vector>

namespace banz::core::experts {

inline constexpr uint32_t kCmHotDecodeMinSteps = 4u;
inline constexpr uint32_t kCmHotDecodeMaxSteps = 4096u;
inline constexpr uint64_t kHotPresenceUnit     = 256u;  // fixed point, so halving keeps resolution

// Refresh interval in steps from the flag text: unset, empty, 0 or malformed = 0 (off); else clamped to [4, 4096].
inline uint32_t parse_cm_hot_decode(const char* v) noexcept {
    if (v == nullptr || v[0] < '0' || v[0] > '9') return 0u;
    char* endp = nullptr;
    const unsigned long n = std::strtoul(v, &endp, 10);
    if (endp == v || *endp != '\0' || n == 0ul) return 0u;
    if (n < kCmHotDecodeMinSteps) return kCmHotDecodeMinSteps;
    return n > kCmHotDecodeMaxSteps ? kCmHotDecodeMaxSteps : static_cast<uint32_t>(n);
}

inline const char* cm_hot_decode_text() noexcept { return std::getenv("BANZ_DSV41_CM_HOT_DECODE"); }

inline uint32_t cm_hot_decode_interval() noexcept {
    static const uint32_t steps = []() noexcept {
        const uint32_t s = parse_cm_hot_decode(cm_hot_decode_text());
        if (s != 0u) {
            std::fprintf(stderr,
                         "[INFO] cm_hot_decode: on (FP8 hot set from step presence, refresh every %u steps, "
                         "scores halved at each refresh)\n",
                         s);
        }
        return s;
    }();
    return steps;
}

// One presence unit for every local expert with at least one routed row this step.
inline void add_hot_presence(uint64_t* score, const uint32_t* counts, uint32_t n) noexcept {
    if (score == nullptr || counts == nullptr) return;
    for (uint32_t e = 0u; e < n; ++e) {
        if (counts[e] != 0u) score[e] += kHotPresenceUnit;
    }
}

inline void halve_hot_scores(uint64_t* score, uint32_t n) noexcept {
    if (score == nullptr) return;
    for (uint32_t e = 0u; e < n; ++e) score[e] >>= 1u;
}

inline constexpr uint64_t hot_refresh_interval(uint32_t flag_steps, uint64_t default_steps) noexcept {
    return flag_steps != 0u ? static_cast<uint64_t>(flag_steps) : default_steps;
}

// Retention, on with the card's own routing (BANZ_CORE_MOE_ONCARD_ROUTE=1 and its kernel loaded): presence scores as
// above at kHotRetainSteps when the interval flag is unset, and an expert active in two steps running scores half a
// unit more, so what the next step reuses is admitted first and leaves last. An interval flag in the settings, 0
// included, wins.
inline constexpr uint32_t kHotRetainSteps = 16u;
inline constexpr uint64_t kHotRetainUnit  = kHotPresenceUnit / 2u;

inline uint32_t hot_retain_interval(const char* flag_text, uint32_t flag_steps, bool retain) noexcept {
    return retain && (flag_text == nullptr || flag_text[0] == '\0') ? kHotRetainSteps : flag_steps;
}

// add_hot_presence with the retention half unit; `last` holds which experts were active the step before.
inline void add_hot_retained(uint64_t* score, uint8_t* last, const uint32_t* counts, uint32_t n) noexcept {
    if (score == nullptr || last == nullptr || counts == nullptr) return;
    for (uint32_t e = 0u; e < n; ++e) {
        const bool on = counts[e] != 0u;
        if (on) score[e] += kHotPresenceUnit + (last[e] != 0u ? kHotRetainUnit : 0u);
        last[e] = on ? 1u : 0u;
    }
}

struct CmReuseCounts {
    uint64_t active = 0u;  // active local experts summed over the step's layers
    uint64_t prev   = 0u;  // of those, active in the same layer in the previous step
    uint64_t hot    = 0u;  // of those, resident in the FP8 hot set (whether or not the layer used it)
};

// "active=.. prev=..% hot=..%"; returns the snprintf result.
inline int format_cm_reuse(char* buf, size_t n, const CmReuseCounts& c) noexcept {
    if (buf == nullptr || n == 0u) return -1;
    const double inv = c.active != 0u ? 100.0 / static_cast<double>(c.active) : 0.0;
    return std::snprintf(buf, n, "active=%llu prev=%.1f%% hot=%.1f%%", static_cast<unsigned long long>(c.active),
                         static_cast<double>(c.prev) * inv, static_cast<double>(c.hot) * inv);
}

class CmReuseProf {
public:
    // `is_hot(e)` says whether local expert e is resident in the hot set of this layer.
    template <class IsHot>
    void note_layer(int32_t lid, const uint32_t* counts, uint32_t n_local, IsHot&& is_hot) {
        if (lid < 0 || counts == nullptr || n_local == 0u) return;
        std::vector<uint8_t>& last = last_[lid];
        if (last.size() != n_local) last.assign(n_local, 0u);
        for (uint32_t e = 0u; e < n_local; ++e) {
            const uint8_t on = counts[e] != 0u ? 1u : 0u;
            if (on != 0u) {
                ++step_.active;
                step_.prev += last[e];
                step_.hot += is_hot(e) ? 1u : 0u;
            }
            last[e] = on;
        }
    }

    CmReuseCounts take_step() noexcept {
        const CmReuseCounts c = step_;
        step_ = CmReuseCounts{};
        return c;
    }

    void print_step(uint32_t rows) {
        const CmReuseCounts c = take_step();
        char line[160];
        if (c.active == 0u || format_cm_reuse(line, sizeof(line), c) <= 0) return;
        std::fprintf(stderr, "[PROF_CM_REUSE] rows=%u %s\n", rows, line);
    }

private:
    std::unordered_map<int32_t, std::vector<uint8_t>> last_;
    CmReuseCounts                                     step_{};
};

}  // namespace banz::core::experts
