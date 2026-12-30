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

#include <algorithm>
#include <cstddef>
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

// ---- Skewed slots (BANZ_CORE_HOT_SKEW_ALLOC=1) ----
// The card's hot slots are one pool. A refresh gives them to the (layer, expert) pairs with the best scores of the whole
// card, at most kHotSkewMaxPerLayer a layer, so a layer holds slots by how concentrated its routing is and a layer
// without hits holds none. Scores of different layers compare: a presence unit is one unpack saved in any of them.
inline constexpr uint32_t kHotSkewMaxPerLayer = 6u;

// One layer as the choice reads it. No scores: the layer takes no part, and what it holds stays.
struct HotSkewLayer {
    const uint64_t* score   = nullptr;  // [n_local]
    const uint32_t* prior   = nullptr;  // [n_local] place in the list of busy experts, larger is busier; null: no list
    const int16_t*  slot_of = nullptr;  // [n_local] 0 or more: resident
};

struct HotSkewPair {
    uint32_t layer  = 0u;
    uint32_t expert = 0u;
    uint64_t score  = 0u;
    uint32_t prior  = 0u;
};

// One slot given to `to`: a free one, or the one `from` leaves.
struct HotSkewMove {
    HotSkewPair to{};
    bool        evicts = false;
    HotSkewPair from{};
};

// Busier first; the layer and the expert only make the order total.
inline bool hot_skew_before(const HotSkewPair& a, const HotSkewPair& b) noexcept {
    if (a.score != b.score) return a.score > b.score;
    if (a.prior != b.prior) return a.prior > b.prior;
    return a.layer != b.layer ? a.layer < b.layer : a.expert < b.expert;
}

// Pairs worth a slot: routed at least once, or named by the list.
inline std::vector<HotSkewPair> hot_skew_ranked(const std::vector<HotSkewLayer>& layers, uint32_t n_local) {
    std::vector<HotSkewPair> out;
    for (uint32_t l = 0u; l < layers.size(); ++l) {
        const HotSkewLayer& in = layers[l];
        if (in.score == nullptr) continue;
        for (uint32_t e = 0u; e < n_local; ++e) {
            const uint32_t prior = in.prior != nullptr ? in.prior[e] : 0u;
            if (in.score[e] != 0u || prior != 0u) out.push_back(HotSkewPair{l, e, in.score[e], prior});
        }
    }
    std::sort(out.begin(), out.end(), hot_skew_before);
    return out;
}

// The moves of one refresh, hottest incoming pair first, for `total` slots of which `free_slots` no layer holds. A
// resident expert leaves only for one at 1.25 times its score or more, as with even slots.
inline std::vector<HotSkewMove> hot_skew_moves(const std::vector<HotSkewLayer>& layers, uint32_t n_local, uint32_t total,
                                               uint32_t free_slots, uint32_t cap = kHotSkewMaxPerLayer) {
    std::vector<HotSkewMove> moves;
    if (n_local == 0u || total == 0u || cap == 0u) return moves;

    std::vector<uint8_t>     wanted(layers.size() * n_local, 0u);
    std::vector<uint32_t>    taken(layers.size(), 0u);
    std::vector<HotSkewPair> incoming;
    uint32_t                 n_wanted = 0u;
    for (const HotSkewPair& p : hot_skew_ranked(layers, n_local)) {
        if (n_wanted == total) break;
        if (taken[p.layer] == cap) continue;
        ++taken[p.layer];
        ++n_wanted;
        wanted[size_t(p.layer) * n_local + p.expert] = 1u;
        const int16_t* slot_of = layers[p.layer].slot_of;
        if (slot_of == nullptr || slot_of[p.expert] < 0) incoming.push_back(p);
    }
    if (incoming.empty()) return moves;

    std::vector<HotSkewPair> leaving;  // resident and not wanted, coldest first
    std::vector<uint32_t>    held(layers.size(), 0u);
    for (uint32_t l = 0u; l < layers.size(); ++l) {
        const HotSkewLayer& in = layers[l];
        if (in.score == nullptr || in.slot_of == nullptr) continue;
        for (uint32_t e = 0u; e < n_local; ++e) {
            if (in.slot_of[e] < 0) continue;
            ++held[l];
            if (wanted[size_t(l) * n_local + e] == 0u) {
                leaving.push_back(HotSkewPair{l, e, in.score[e], in.prior != nullptr ? in.prior[e] : 0u});
            }
        }
    }
    std::sort(leaving.begin(), leaving.end(),
              [](const HotSkewPair& a, const HotSkewPair& b) noexcept { return hot_skew_before(b, a); });

    for (const HotSkewPair& in : incoming) {
        const bool full = held[in.layer] >= cap;  // then only a slot of its own layer keeps the layer at the cap
        if (!full && free_slots > 0u) {
            --free_slots;
            ++held[in.layer];
            moves.push_back(HotSkewMove{in, false, {}});
            continue;
        }
        const auto out = std::find_if(leaving.begin(), leaving.end(),
                                      [&](const HotSkewPair& p) noexcept { return !full || p.layer == in.layer; });
        if (out == leaving.end() || in.score == 0u || in.score * 4u < out->score * 5u) continue;
        --held[out->layer];
        ++held[in.layer];
        moves.push_back(HotSkewMove{in, true, *out});
        leaving.erase(out);
    }
    return moves;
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
