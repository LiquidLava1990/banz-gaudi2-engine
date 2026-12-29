// SPDX-License-Identifier: Apache-2.0
// The serve loop's draft depth rules, the same for every model: how deep a writer drafts at a chat count (DraftPolicy,
// choose_draft_depth), and how a step's verify rows are shared out among its writers (the confidence gate and the
// bucket cap). The numbers are defaults; a model's start sets its own (its switches fill DraftPolicy). Host logic only.
#pragma once

#include "banz/core/drafts/spec_verify.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

namespace banz::core::drafts {

inline constexpr uint32_t kDefaultBlock             = 5u;
inline constexpr uint32_t kMediumBlock              = 3u;
inline constexpr uint32_t kDefaultHighBatchBlock    = kMediumBlock;
inline constexpr uint32_t kDefaultHighBatchMinSlots = 17u;
inline constexpr uint32_t kAutoFullSlots            = 8u;
inline constexpr uint32_t kAutoMedSlots             = 24u;
inline constexpr float    kDefaultConfMinP          = 0.12f;
inline constexpr float    kDefaultConfHighP         = 0.35f;
inline constexpr uint32_t kDefaultTreeMaxRows       = 6u;
inline constexpr uint32_t kMaxTreeNodes             = 16u;
inline constexpr uint32_t kMaxTreeDrafts            = kMaxTreeNodes - 1u;
inline constexpr uint32_t kDraftTapRows             = 128u;  // prompt rows before the end that keep drafter taps

enum class DraftMode : uint8_t {
    Off = 0u,
    Fixed,
    Auto,
};

// What the loop and its accept read of a model's draft settings (a model's drafter config extends it).
struct DraftPolicy {
    DraftMode mode                 = DraftMode::Off;
    uint32_t  fixed_nextn          = 0u;
    uint32_t  block_size           = kDefaultBlock;
    bool      tree_enabled         = false;
    uint32_t  tree_max_rows        = kDefaultTreeMaxRows;
    bool      conf_gate            = false;
    float     conf_min_p           = kDefaultConfMinP;
    float     conf_high_p          = kDefaultConfHighP;
    uint32_t  high_batch_block     = kDefaultHighBatchBlock;
    uint32_t  high_batch_min_slots = kDefaultHighBatchMinSlots;
    uint32_t  full_slots           = kAutoFullSlots;
};

// Selects per-slot draft depth:
//   Off or active_slots == 0 -> 0
//   Fixed                    -> min(fixed_nextn, block_size)
//   Auto                     -> 0 for > 24 slots,
//                               min(block_size, high_batch_block) when active_slots >= high_batch_min_slots,
//                               min(5, block_size) up to full_slots (8) slots,
//                               min(3, block_size) above, to 24 slots.
constexpr uint32_t choose_draft_depth(const DraftPolicy& cfg, uint32_t active_slots) noexcept {
    if (cfg.mode == DraftMode::Off || active_slots == 0u || cfg.block_size == 0u) return 0u;
    if (cfg.mode == DraftMode::Fixed) return std::min(cfg.fixed_nextn, cfg.block_size);
    if (active_slots > kAutoMedSlots) return 0u;
    if (active_slots >= cfg.high_batch_min_slots && cfg.high_batch_block > 0u) {
        return std::min(cfg.block_size, cfg.high_batch_block);
    }
    if (active_slots <= cfg.full_slots) return std::min(kDefaultBlock, cfg.block_size);
    return std::min(kMediumBlock, cfg.block_size);
}

// ---- Confidence-gated adaptive multi-slot draft budget (the policy's conf_gate) ----

struct SlotConfBudgetInput {
    uint32_t               base_depth = 0u; // baseline depth (e.g. 3 for B=9..24, 5 for B<=8)
    uint32_t               max_depth  = 0u; // hard cap = min(block_size, max_verify_depth, room, walked_len)
    std::span<const float> cum_probs{};     // cum_probs[s] = prod_{j=0..s} p_j
};

// The chances a gate may read of drafts drawn from `q_rows` (each best first): at step s the drafts before it times the
// best chance of its row. Never the drawn word's own: a gate that drops a guess because an unlikely word was drawn
// leaves the check only the likely ones, and the chat's words no longer follow the target's chances.
inline std::vector<float> gate_chances(std::span<const int32_t> drafts, std::span<const spec::SparseDist> q_rows) {
    std::vector<float> out;
    double             before = 1.0;
    for (size_t s = 0u; s < drafts.size() && s < q_rows.size() && !q_rows[s].probs.empty(); ++s) {
        out.push_back(static_cast<float>(before * q_rows[s].probs.front()));
        before *= q_rows[s].prob_of(drafts[s]);
    }
    return out;
}

// Early-stops low-confidence slots at the first step s >= 1 with cum_probs[s] < conf_min_p (min k=1 when
// base_depth >= 1 && max_depth >= 1), then redistributes freed verify rows inside `target_bucket` (e.g. b=48/64/96)
// to high-confidence slots (cum_probs[k] >= conf_high_p, up to max_depth <= 5), keeping sum_i (1 + out[i]) <= target_bucket.
inline std::vector<uint32_t> redistribute_conf_gated_depths(std::span<const SlotConfBudgetInput> slots,
                                                            uint32_t target_bucket,
                                                            float conf_min_p = kDefaultConfMinP,
                                                            float conf_high_p = kDefaultConfHighP) {
    const size_t          n = slots.size();
    std::vector<uint32_t> out(n, 0u);
    if (n == 0u) return out;

    const uint32_t max_total_drafts = target_bucket > static_cast<uint32_t>(n)
                                          ? (target_bucket - static_cast<uint32_t>(n))
                                          : 0u;
    uint32_t       used_drafts      = 0u;

    for (size_t i = 0u; i < n; ++i) {
        const uint32_t cap  = std::min(slots[i].base_depth, slots[i].max_depth);
        const uint32_t lim  = std::min<uint32_t>(cap, static_cast<uint32_t>(slots[i].cum_probs.size()));
        if (cap == 0u) {
            out[i] = 0u;
            continue;
        }
        uint32_t k = 1u; // min k = 1 when drafting is enabled for the slot
        for (uint32_t s = 1u; s < lim; ++s) {
            const float cp = slots[i].cum_probs[s];
            if (!std::isfinite(cp) || cp < conf_min_p) break;
            k = s + 1u;
        }
        // If caller supplied no cum_probs (e.g. suffix draft), preserve base cap.
        if (slots[i].cum_probs.empty()) k = cap;
        out[i] = k;
        used_drafts += k;
    }

    // Clamp down if initial sum somehow exceeded target_bucket (trim lowest-confidence tails first).
    while (used_drafts > max_total_drafts) {
        size_t best_drop = n;
        float  worst_p   = std::numeric_limits<float>::infinity();
        for (size_t i = 0u; i < n; ++i) {
            if (out[i] == 0u) continue;
            const uint32_t idx = out[i] - 1u;
            const float    cp  = idx < slots[i].cum_probs.size() ? slots[i].cum_probs[idx] : 1.0f;
            if (best_drop == n || cp < worst_p) {
                best_drop = i;
                worst_p   = cp;
            }
        }
        if (best_drop >= n) break;
        --out[best_drop];
        --used_drafts;
    }

    // Redistribute unused bucket headroom to high-confidence slots (cum_probs[k] >= conf_high_p, up to max_depth).
    while (used_drafts < max_total_drafts) {
        size_t best_slot = n;
        float  best_p    = -1.0f;
        for (size_t i = 0u; i < n; ++i) {
            const uint32_t next_k = out[i];
            if (slots[i].base_depth == 0u || next_k >= slots[i].max_depth) continue;
            if (next_k >= slots[i].cum_probs.size()) continue;
            const float cp = slots[i].cum_probs[next_k];
            if (!std::isfinite(cp) || cp < conf_high_p) continue;
            if (best_slot == n || cp > best_p) {
                best_slot = i;
                best_p    = cp;
            }
        }
        if (best_slot >= n) break;
        ++out[best_slot];
        ++used_drafts;
    }

    return out;
}

// Plans per-slot draft row caps strictly bounded by actual verify-bucket headroom
// (`sum_i out[i] <= target_bucket - active_slots`), eliminating wasted draft rows (e.g. B=24 runs <= 72 draft rows
// instead of 120; B=16 in b=64 runs <= 48 instead of 80). When `conf_gate` is enabled on multi-slot batches, shifts
// draft budget from low-confidence slots (`prior_score < 0.30`) to high-confidence slots (`prior_score >= 0.55`,
// up to `max_depths[i] <= 5`) while staying strictly inside the same `target_bucket - active_slots` cap.
inline std::vector<uint32_t> plan_bucket_capped_draft_depths(std::span<const uint32_t> base_depths,
                                                             std::span<const uint32_t> max_depths,
                                                             std::span<const double> prior_scores,
                                                             uint32_t target_bucket,
                                                             bool conf_gate = false) {
    const size_t          n = base_depths.size();
    std::vector<uint32_t> out(n, 0u);
    if (n == 0u) return out;
    const uint32_t headroom =
        target_bucket > static_cast<uint32_t>(n) ? (target_bucket - static_cast<uint32_t>(n)) : 0u;
    uint32_t used = 0u;
    for (size_t i = 0u; i < n; ++i) {
        const uint32_t cap = i < max_depths.size() ? max_depths[i] : base_depths[i];
        uint32_t       d   = std::min(base_depths[i], cap);
        if (conf_gate && n >= 4u && d > 1u && i < prior_scores.size() && prior_scores[i] < 0.30) {
            d = (prior_scores[i] < 0.15) ? 1u : std::min<uint32_t>(d, 2u);
        }
        out[i] = d;
        used += d;
    }
    while (used > headroom) {
        size_t drop = n;
        double low  = std::numeric_limits<double>::infinity();
        for (size_t i = 0u; i < n; ++i) {
            if (out[i] == 0u) continue;
            const double sc = i < prior_scores.size() ? prior_scores[i] : 0.5;
            if (drop == n || sc < low) {
                drop = i;
                low  = sc;
            }
        }
        if (drop >= n) break;
        --out[drop];
        --used;
    }
    if (conf_gate && n >= 4u) {
        while (used < headroom) {
            size_t pick = n;
            double best = -1.0;
            for (size_t i = 0u; i < n; ++i) {
                const uint32_t cap = i < max_depths.size() ? max_depths[i] : base_depths[i];
                if (base_depths[i] == 0u || out[i] >= cap) continue;
                const double sc = i < prior_scores.size() ? prior_scores[i] : 0.5;
                if (sc < 0.55) continue;
                const double marginal = std::pow(std::clamp(sc, 0.0, 1.0), static_cast<double>(out[i] + 1u));
                if (pick == n || marginal > best) {
                    pick = i;
                    best = marginal;
                }
            }
            if (pick >= n) break;
            ++out[pick];
            ++used;
        }
    }
    return out;
}

}  // namespace banz::core::drafts
