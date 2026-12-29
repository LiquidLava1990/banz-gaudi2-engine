// SPDX-License-Identifier: Apache-2.0
// Adaptive speculative draft-tree planning, exact ancestor attention mask construction,
// accepted-prefix path extraction, and zero-allocation deterministic greedy / seeded
// rejection-sampling tree verification for on-card execution without host bounce.
//
// Switch: BANZ_CORE_SPEC_TREE_ONCARD=1 or on, off by default.
// When off, select_tree_budget returns plain single-row decode (width=1, depth=0, nodes=1)
// and verify_tree_or_fallback evaluates only root row 0.
//
// Pure C++20 header, model free, zero heap allocation, zero card dependency.
#pragma once

#include "banz/core/attention/row_meta.hpp"
#include "banz/core/decoder/oncard_sample.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <span>

namespace banz::core::decoder::spec_tree {

inline constexpr const char* kSpecTreeOncardEnv = "BANZ_CORE_SPEC_TREE_ONCARD";
inline constexpr uint32_t    kMaxSampleScratch  = 256u;  // covers oncard::kCandidates (64) with 4x headroom
inline constexpr uint32_t    kDefaultVerifyStream = 2u;  // matches banz::spec::DrawStream::kVerify
inline constexpr double      kTwoPow53Inv       = 1.0 / 9007199254740992.0;

inline bool spec_tree_oncard_from_env() noexcept {
    return oncard::parse_switch(std::getenv(kSpecTreeOncardEnv));
}

// -----------------------------------------------------------------------------
// Adaptive draft-tree budget selector
// -----------------------------------------------------------------------------

enum class TreeProfile { DenseTree, LinearSpine, UnconstrainedSpine };

struct TreeBudgetConfig {
    uint32_t max_nodes        = kTreeNodes;  // hard cap on root + drafts, clamped to [1, kTreeNodes]
    uint32_t max_depth        = 6u;          // hard cap on draft edges from root
    uint32_t max_width        = 4u;          // hard cap on sibling branching factor
    uint32_t max_batch_rows   = 96u;         // total verify-row ceiling across active chats (0 = unbounded)
    uint32_t saturated_chats  = 16u;         // last calibrated chat bucket (earlier saturation is optional)
    float    min_accept_rate  = 0.25f;       // below this, collapse branching and bound speculation
    float    high_accept_rate = 0.65f;       // upper end of the low-acceptance ramp
    float    ema_alpha        = 0.20f;       // default EMA smoothing weight
    TreeProfile profile       = TreeProfile::DenseTree;
};

struct TreeBudget {
    bool     enabled      = false;
    uint32_t width        = 1u;
    uint32_t depth        = 0u;
    uint32_t nodes        = 1u;  // root + drafts, in [1, kTreeNodes]
    uint32_t per_chat_cap = 1u;  // fair-share cap from max_batch_rows / active_chats
};

struct AcceptTracker {
    float    rate    = 0.50f;
    uint64_t samples = 0u;

    void reset(float initial = 0.50f) noexcept {
        rate    = std::isfinite(initial) ? std::clamp(initial, 0.0f, 1.0f) : 0.50f;
        samples = 0u;
    }

    void update_rate(float observed, float alpha = 0.20f) noexcept {
        if (!std::isfinite(observed) || !std::isfinite(alpha)) return;
        const float obs = std::clamp(observed, 0.0f, 1.0f);
        const float w   = std::clamp(alpha, 0.0f, 1.0f);
        rate            = (samples == 0u) ? obs : ((1.0f - w) * rate + w * obs);
        ++samples;
    }

    void update(uint32_t accepted_drafts, uint32_t proposed_depth, float alpha = 0.20f) noexcept {
        if (proposed_depth == 0u) return;
        const uint32_t clamped = std::min(accepted_drafts, proposed_depth);
        update_rate(static_cast<float>(clamped) / static_cast<float>(proposed_depth), alpha);
    }
};

namespace detail {
struct Shape { uint32_t width, depth, nodes; };

// wall4_spec_tree_blueprint.json, optimal_unconstrained. Columns are
// alpha = .55, .65, .75, .85. Rows are chats = 1, 2, 4, 8, 16.
inline constexpr Shape mg[5][4] = {
    {{4,5,16}, {4,6,16}, {3,6,16}, {3,6,16}},
    {{4,5,16}, {4,6,16}, {3,6,16}, {2,6,8}},
    {{4,5,16}, {4,6,16}, {3,6,11}, {1,6,7}},
    {{4,4,10}, {3,5,10}, {2,6,8},  {1,6,7}},
    {{2,3,5},  {1,4,5},  {1,4,5},  {1,5,6}},
};
inline constexpr Shape ds[5][4] = {
    {{1,2,3}, {1,3,4},  {1,5,6}, {1,6,7}},
    {{1,2,3}, {1,3,4},  {1,4,5}, {1,6,7}},
    {{1,2,3}, {1,2,3},  {1,4,5}, {1,6,7}},
    {{1,1,2}, {1,2,3},  {1,4,5}, {1,6,7}},
    {{1,2,3}, {4,6,16}, {1,6,7}, {1,6,7}},
};

inline Shape calibrated_shape(uint32_t chats, float a, const TreeBudgetConfig& cfg) noexcept {
    const unsigned r = chats >= cfg.saturated_chats ? 4 : chats <= 1 ? 0 :
                       chats <= 2 ? 1 : chats <= 4 ? 2 : chats <= 8 ? 3 : 4;
    const unsigned c = a >= 0.80f ? 3 : a >= 0.70f ? 2 : a >= 0.60f ? 1 : 0;
    if (cfg.profile == TreeProfile::DenseTree) return mg[r][c];
    // The one wide DS outlier needs 256 rows. Use its policy_cap64_d5
    // alternative when the caller requests a strictly linear tree.
    if (cfg.profile == TreeProfile::LinearSpine && r == 4 && c == 1) return {1,3,4};
    return ds[r][c];
}
}  // namespace detail

// Round concurrency up and acceptance to the nearest calibrated column.
// Apply caller limits after lookup. Every chat needs at least its anchor.
inline TreeBudget select_tree_budget(uint32_t active_chats, float accept_rate, bool switch_on,
                                     const TreeBudgetConfig& cfg = {}) noexcept {
    TreeBudget out{};
    if (!switch_on || active_chats == 0u) return out;

    const float a = std::isfinite(accept_rate) ? std::clamp(accept_rate, 0.0f, 1.0f) : 0.0f;
    const float lo = std::isfinite(cfg.min_accept_rate) ? std::clamp(cfg.min_accept_rate, 0.0f, 0.99f) : 0.25f;
    const float hi = std::isfinite(cfg.high_accept_rate)
                         ? std::clamp(cfg.high_accept_rate, lo + 0.01f, 1.0f)
                         : std::max(0.65f, lo + 0.01f);

    const uint32_t hard_nodes = std::clamp(cfg.max_nodes, 1u, kTreeNodes);
    const uint32_t hard_depth = cfg.max_depth;
    const uint32_t hard_width = std::max(1u, cfg.max_width);
    const uint32_t fair_cap =
        (cfg.max_batch_rows > 0u) ? std::clamp(cfg.max_batch_rows / active_chats, 1u, hard_nodes) : hard_nodes;

    auto [w, d, n] = detail::calibrated_shape(active_chats, a, cfg);
    if (a <= 0.0f || a < lo) {
        w = 1u;
        d = a <= 0.0f || active_chats >= 8u ? 0u : (active_chats == 1u && a >= 0.10f ? 2u : 1u);
        n = d + 1u;
    } else if (a < std::min(hi, 0.55f) && lo < 0.55f) {
        const float t = (a - lo) / (std::min(hi, 0.55f) - lo);
        d = 1u + static_cast<uint32_t>(std::lround(t * (d - 1u)));
        n = d + 1u + static_cast<uint32_t>(std::lround(t * (n - d - 1u)));
        if (t < 0.5f) w = 1u;
    }

    out.enabled      = true;
    out.per_chat_cap = fair_cap;
    n                = std::min({n, hard_nodes, fair_cap});
    d                = std::min(d, hard_depth);
    w                = std::clamp(w, 1u, hard_width);

    if (n <= 1u || d == 0u) {
        out.width = 1u;
        out.depth = 0u;
        out.nodes = 1u;
        return out;
    }

    d = std::min(d, n - 1u);
    w = std::min(w, n - 1u);
    // After clipping, even a branching tree cannot exceed its geometric capacity.
    uint32_t capacity = 1u;
    for (uint32_t i = 0; i < d && capacity < n; ++i) capacity = 1u + w * capacity;
    n = std::min(n, capacity);
    w = std::min(w, n - d);  // reserve a full spine before adding siblings

    out.width = w;
    out.depth = d;
    out.nodes = n;
    return out;
}

// -----------------------------------------------------------------------------
// Tree ancestor mask builder and accepted-prefix path extractor
// -----------------------------------------------------------------------------

struct TreeSpecNode {
    int32_t token  = -1;  // token fed at this verify row (node 0 = anchor)
    int32_t parent = -1;  // parent index in [0, i-1]; -1 for root node 0
};

struct TreeLayout {
    uint32_t                         count = 0u;
    std::array<int32_t,  kTreeNodes> tokens{};
    std::array<int32_t,  kTreeNodes> parents{};
    std::array<uint32_t, kTreeNodes> depths{};
    std::array<uint16_t, kTreeNodes> ancestor_masks{};
    std::array<uint32_t, kTreeNodes> meta_words{};

    bool valid() const noexcept { return count > 0u && count <= kTreeNodes; }
};

inline bool build_tree_layout(std::span<const TreeSpecNode> nodes, TreeLayout& out,
                              const char** err = nullptr) noexcept {
    out = {};
    if (err != nullptr) *err = nullptr;
    const auto fail = [&](const char* msg) noexcept {
        out = {};
        if (err != nullptr) *err = msg;
        return false;
    };

    if (nodes.empty()) return fail("tree must contain at least a root node");
    if (nodes.size() > kTreeNodes) return fail("tree exceeds 16-node ancestor mask capacity");
    if (nodes[0].parent != -1) return fail("root node 0 must have parent == -1");
    if (nodes[0].token < 0) return fail("root node token must be non-negative");

    out.count             = static_cast<uint32_t>(nodes.size());
    out.tokens[0]         = nodes[0].token;
    out.parents[0]        = -1;
    out.depths[0]         = 0u;
    out.ancestor_masks[0] = 1u;
    out.meta_words[0]     = pack_tree_word(0u, 1u);

    for (uint32_t i = 1u; i < out.count; ++i) {
        const int32_t p   = nodes[i].parent;
        const int32_t tok = nodes[i].token;
        if (p < 0 || static_cast<uint32_t>(p) >= i) return fail("node parent must precede node index");
        if (tok < 0) return fail("draft node token must be non-negative");
        for (uint32_t prev = 1u; prev < i; ++prev) {
            if (out.parents[prev] == p && out.tokens[prev] == tok) {
                return fail("duplicate sibling token under the same parent");
            }
        }
        const uint32_t pu       = static_cast<uint32_t>(p);
        const uint16_t mask     = static_cast<uint16_t>(out.ancestor_masks[pu] | static_cast<uint16_t>(1u << i));
        out.tokens[i]           = tok;
        out.parents[i]          = p;
        out.depths[i]           = out.depths[pu] + 1u;
        out.ancestor_masks[i]   = mask;
        out.meta_words[i]       = pack_tree_word(i, mask);
    }
    return true;
}

// Writes the dense [count x count] binary ancestor mask (1 = visible, 0 = masked) into out_mask.
inline void write_tree_attn_mask(const TreeLayout& tree, uint8_t* out_mask, uint32_t row_stride) noexcept {
    if (!tree.valid() || out_mask == nullptr || row_stride < tree.count) return;
    for (uint32_t r = 0u; r < tree.count; ++r) {
        const uint16_t m = tree.ancestor_masks[r];
        uint8_t*       row = out_mask + static_cast<size_t>(r) * row_stride;
        for (uint32_t c = 0u; c < tree.count; ++c) {
            row[c] = static_cast<uint8_t>((m >> c) & 1u);
        }
    }
}

// Verifies consistency between packed row_meta words and ancestor bitmasks across every pair (r, c).
inline bool tree_masks_match_row_meta(const TreeLayout& tree, int32_t tree_base_pos = 0) noexcept {
    if (!tree.valid()) return false;
    for (uint32_t r = 0u; r < tree.count; ++r) {
        const uint32_t word = tree.meta_words[r];
        if (tree_node(word) != r || tree_ancestors(word) != tree.ancestor_masks[r]) return false;
        const int32_t q_pos = tree_base_pos + static_cast<int32_t>(r);
        for (uint32_t c = 0u; c < tree.count; ++c) {
            const int32_t k_pos = tree_base_pos + static_cast<int32_t>(c);
            const bool    want  = ((tree.ancestor_masks[r] >> c) & 1u) != 0u;
            if (tree_sees(word, q_pos, k_pos) != want) return false;
        }
        if (tree_base_pos > 0 && !tree_sees(word, q_pos, tree_base_pos - 1)) return false;
    }
    return true;
}

inline int32_t find_matching_child(const TreeLayout& tree, uint32_t parent, int32_t token) noexcept {
    if (!tree.valid() || parent >= tree.count || token < 0) return -1;
    for (uint32_t c = parent + 1u; c < tree.count; ++c) {
        if (tree.parents[c] == static_cast<int32_t>(parent) && tree.tokens[c] == token) {
            return static_cast<int32_t>(c);
        }
    }
    return -1;
}

struct PathResult {
    uint32_t                         num_accepted   = 0u;  // accepted draft tokens (excludes root and bonus)
    uint32_t                         path_len       = 0u;  // nodes on accepted path (1 + num_accepted)
    int32_t                          bonus_token    = -1;  // emitted token after accepted prefix (-1 on fault)
    uint32_t                         rollback_nodes = 0u;  // tree.count - path_len
    bool                             fallback       = false;
    std::array<uint32_t, kTreeNodes> node_path{};          // node indices [0..path_len-1], node_path[0] == 0
    std::array<int32_t,  kTreeNodes> accepted_tokens{};    // draft tokens [0..num_accepted-1]
    std::array<uint32_t, kTreeNodes> kv_copy_src{};        // source verify-row index
    std::array<uint32_t, kTreeNodes> kv_copy_dst{};        // compact destination index
};

inline bool extract_accepted_path(const TreeLayout& tree, uint32_t terminal_node, int32_t bonus_token,
                                  PathResult& out, bool fallback = false) noexcept {
    out = {};
    if (!tree.valid() || terminal_node >= tree.count) return false;

    std::array<uint32_t, kTreeNodes> rev{};
    uint32_t                         len = 0u;
    int32_t                          cur = static_cast<int32_t>(terminal_node);
    while (cur >= 0) {
        if (len >= kTreeNodes || static_cast<uint32_t>(cur) >= tree.count) return false;
        rev[len++] = static_cast<uint32_t>(cur);
        cur        = tree.parents[static_cast<uint32_t>(cur)];
    }
    if (len == 0u || rev[len - 1u] != 0u) return false;

    out.path_len       = len;
    out.num_accepted   = len - 1u;
    out.bonus_token    = bonus_token;
    out.rollback_nodes = tree.count - len;
    out.fallback       = fallback;
    for (uint32_t i = 0u; i < len; ++i) {
        const uint32_t node = rev[len - 1u - i];
        out.node_path[i]    = node;
        out.kv_copy_src[i]  = node;
        out.kv_copy_dst[i]  = i;
        if (i > 0u) out.accepted_tokens[i - 1u] = tree.tokens[node];
    }
    return true;
}

// -----------------------------------------------------------------------------
// Counter-based Philox-4x32-10 PRNG (bit-exact with banz::spec::lane_uniforms)
// -----------------------------------------------------------------------------

namespace detail {

inline uint32_t mulhilo32(uint32_t a, uint32_t b, uint32_t& hi) noexcept {
    const uint64_t prod = static_cast<uint64_t>(a) * static_cast<uint64_t>(b);
    hi                  = static_cast<uint32_t>(prod >> 32u);
    return static_cast<uint32_t>(prod);
}

inline double unit_from_words(uint32_t hi_word, uint32_t lo_word) noexcept {
    const uint64_t bits = (static_cast<uint64_t>(hi_word) << 32u) | static_cast<uint64_t>(lo_word);
    return static_cast<double>(bits >> 11u) * kTwoPow53Inv;
}

inline uint32_t sibling_stream(uint32_t base_stream, uint32_t sibling_idx) noexcept {
    // sibling_idx == 0 matches banz::spec::lane_uniforms stream bit-for-bit.
    return (sibling_idx == 0u) ? base_stream : (base_stream + (sibling_idx << 8u));
}

}  // namespace detail

struct UniformPair {
    double a = 0.0;
    double b = 0.0;
};

inline std::array<uint32_t, 4> philox4x32_10(std::array<uint32_t, 4> ctr, std::array<uint32_t, 2> key) noexcept {
    for (int round = 0; round < 10; ++round) {
        uint32_t       hi0 = 0u;
        uint32_t       hi1 = 0u;
        const uint32_t lo0 = detail::mulhilo32(0xD2511F53u, ctr[0], hi0);
        const uint32_t lo1 = detail::mulhilo32(0xCD9E8D57u, ctr[2], hi1);
        ctr = {hi1 ^ ctr[1] ^ key[0], lo1, hi0 ^ ctr[3] ^ key[1], lo0};
        key[0] += 0x9E3779B9u;
        key[1] += 0xBB67AE85u;
    }
    return ctr;
}

inline UniformPair sample_uniforms(uint64_t seed, uint32_t lane, uint64_t position,
                                   uint32_t stream = kDefaultVerifyStream) noexcept {
    const std::array<uint32_t, 4> r = philox4x32_10(
        {static_cast<uint32_t>(position), static_cast<uint32_t>(position >> 32u), stream, lane},
        {static_cast<uint32_t>(seed), static_cast<uint32_t>(seed >> 32u)});
    return {detail::unit_from_words(r[0], r[1]), detail::unit_from_words(r[2], r[3])};
}

// -----------------------------------------------------------------------------
// Deterministic greedy & seeded rejection-sampling tree verifier (no heap alloc)
// -----------------------------------------------------------------------------

struct VerifyConfig {
    float    temperature           = 0.0f;  // non-finite or <= 1e-6f -> deterministic greedy
    int32_t  top_k                 = 0;     // <= 0: full row; > 0: keep top_k highest finite
    float    top_p                 = 1.0f;  // in (0, 1): nucleus cut
    bool     allow_fallback_token0 = true;  // emit fallback_token when row has zero finite entries
    int32_t  fallback_token        = 0;     // aligns with core_argmax_finish_i32 empty-row fallback
    uint64_t seed                  = 0u;
    uint32_t lane                  = 0u;
    uint64_t base_pos              = 0u;
    uint32_t stream                = kDefaultVerifyStream;
};

inline bool is_greedy(const VerifyConfig& cfg) noexcept {
    return !std::isfinite(cfg.temperature) || cfg.temperature <= 1e-6f;
}

struct CandidateRow {
    const int32_t* ids    = nullptr;  // nullptr => implicit ids [0, count)
    const float*   values = nullptr;  // FP32 logits
    uint32_t       count  = 0u;

    int32_t id_at(uint32_t i) const noexcept { return ids != nullptr ? ids[i] : static_cast<int32_t>(i); }
};

struct ProbRow {
    const int32_t* ids   = nullptr;
    const double*  probs = nullptr;
    uint32_t       count = 0u;

    bool   empty() const noexcept { return count == 0u || ids == nullptr || probs == nullptr; }
    double prob_of(int32_t tok) const noexcept {
        if (empty() || tok < 0) return 0.0;
        for (uint32_t i = 0u; i < count; ++i) {
            if (ids[i] == tok) return probs[i];
        }
        return 0.0;
    }
};

namespace detail {

struct ScoredEntry {
    float   z  = 0.0f;
    int32_t id = -1;
};

inline bool better_scored(const ScoredEntry& a, const ScoredEntry& b) noexcept {
    return (a.z != b.z) ? (a.z > b.z) : (a.id < b.id);
}

inline int32_t fallback_id(const VerifyConfig& cfg) noexcept {
    return cfg.allow_fallback_token0 ? cfg.fallback_token : -1;
}

// Greedy argmax over finite entries with id >= 0; lowest id on ties; -1 if none.
inline int32_t greedy_pick_row(const CandidateRow& row, bool& any_finite) noexcept {
    any_finite       = false;
    int32_t best_id  = -1;
    float   best_val = 0.0f;
    if (row.values == nullptr || row.count == 0u) return -1;
    for (uint32_t i = 0u; i < row.count; ++i) {
        const int32_t id = row.id_at(i);
        const float   v  = row.values[i];
        if (id < 0 || !std::isfinite(v)) continue;
        if (!any_finite || v > best_val || (v == best_val && id < best_id)) {
            any_finite = true;
            best_id    = id;
            best_val   = v;
        }
    }
    return best_id;
}

// Builds a shaped distribution in fixed stack storage (for top_k in [1, kMaxSampleScratch]
// or count <= kMaxSampleScratch with nucleus top_p). Returns false if no finite entry exists.
struct FixedDist {
    uint32_t                               count = 0u;
    std::array<int32_t, kMaxSampleScratch> ids{};
    std::array<double,  kMaxSampleScratch> probs{};

    double prob_of(int32_t tok) const noexcept {
        for (uint32_t i = 0u; i < count; ++i) {
            if (ids[i] == tok) return probs[i];
        }
        return 0.0;
    }

    int32_t draw(double u) const noexcept {
        double total = 0.0;
        for (uint32_t i = 0u; i < count; ++i) total += (probs[i] > 0.0) ? probs[i] : 0.0;
        if (!(total > 0.0)) return -1;
        const double target = u * total;
        double       run    = 0.0;
        int32_t      last   = -1;
        for (uint32_t i = 0u; i < count; ++i) {
            if (!(probs[i] > 0.0)) continue;
            run += probs[i];
            last = ids[i];
            if (target < run) return ids[i];
        }
        return last;
    }
};

inline bool build_fixed_dist(const CandidateRow& row, const VerifyConfig& cfg, FixedDist& out,
                             bool& scratch_overflow) noexcept {
    out              = {};
    scratch_overflow = false;
    if (row.values == nullptr || row.count == 0u) return false;

    const bool     use_topk = (cfg.top_k > 0);
    const uint32_t limit    = use_topk ? static_cast<uint32_t>(cfg.top_k) : row.count;
    if (use_topk && limit > kMaxSampleScratch) {
        scratch_overflow = true;
        return false;
    }
    if (!use_topk && row.count > kMaxSampleScratch) {
        scratch_overflow = true;
        return false;
    }

    const float inv_temp = 1.0f / cfg.temperature;
    std::array<ScoredEntry, kMaxSampleScratch> top{};
    uint32_t                                   filled = 0u;

    for (uint32_t i = 0u; i < row.count; ++i) {
        const int32_t id = row.id_at(i);
        const float   v  = row.values[i];
        if (id < 0 || !std::isfinite(v)) continue;
        const ScoredEntry cand{v * inv_temp, id};
        if (filled < limit) {
            uint32_t pos = filled++;
            while (pos > 0u && better_scored(cand, top[pos - 1u])) {
                top[pos] = top[pos - 1u];
                --pos;
            }
            top[pos] = cand;
        } else if (better_scored(cand, top[limit - 1u])) {
            uint32_t pos = limit - 1u;
            while (pos > 0u && better_scored(cand, top[pos - 1u])) {
                top[pos] = top[pos - 1u];
                --pos;
            }
            top[pos] = cand;
        }
    }

    if (filled == 0u) return false;

    std::array<double, kMaxSampleScratch> w{};
    double                                sum_all = 0.0;
    const double                          max_z   = static_cast<double>(top[0].z);
    for (uint32_t i = 0u; i < filled; ++i) {
        w[i] = std::exp(static_cast<double>(top[i].z) - max_z);
        sum_all += w[i];
    }
    if (!(sum_all > 0.0) || !std::isfinite(sum_all)) return false;

    uint32_t keep = filled;
    if (cfg.top_p > 0.0f && cfg.top_p < 1.0f) {
        double       cum    = 0.0;
        const double cutoff = static_cast<double>(cfg.top_p) * sum_all;
        for (uint32_t i = 0u; i < filled; ++i) {
            cum += w[i];
            if (cum >= cutoff) {
                keep = i + 1u;
                break;
            }
        }
    }

    double sum_keep = 0.0;
    for (uint32_t i = 0u; i < keep; ++i) sum_keep += w[i];
    if (!(sum_keep > 0.0)) return false;

    out.count = keep;
    for (uint32_t i = 0u; i < keep; ++i) {
        out.ids[i]   = top[i].id;
        out.probs[i] = w[i] / sum_keep;
    }
    return true;
}

// Streaming two-pass FP64 softmax stats for full-row (top_k <= 0, top_p >= 1) sampling with zero heap.
struct StreamSoftmax {
    float  inv_temp = 1.0f;
    double max_z    = 0.0;
    double sum_exp  = 0.0;
    bool   valid    = false;

    bool init(const CandidateRow& row, float temperature) noexcept {
        valid    = false;
        sum_exp  = 0.0;
        inv_temp = 1.0f / temperature;
        if (row.values == nullptr || row.count == 0u) return false;
        bool found = false;
        for (uint32_t i = 0u; i < row.count; ++i) {
            if (row.id_at(i) < 0 || !std::isfinite(row.values[i])) continue;
            const double z = static_cast<double>(row.values[i] * inv_temp);
            if (!found || z > max_z) {
                found = true;
                max_z = z;
            }
        }
        if (!found) return false;
        for (uint32_t i = 0u; i < row.count; ++i) {
            if (row.id_at(i) < 0 || !std::isfinite(row.values[i])) continue;
            const double z = static_cast<double>(row.values[i] * inv_temp);
            sum_exp += std::exp(z - max_z);
        }
        valid = (sum_exp > 0.0) && std::isfinite(sum_exp);
        return valid;
    }

    double prob_of(const CandidateRow& row, int32_t tok) const noexcept {
        if (!valid || tok < 0 || row.values == nullptr) return 0.0;
        if (row.ids == nullptr) {
            const uint32_t idx = static_cast<uint32_t>(tok);
            if (idx >= row.count || !std::isfinite(row.values[idx])) return 0.0;
            const double z = static_cast<double>(row.values[idx] * inv_temp);
            return std::exp(z - max_z) / sum_exp;
        }
        for (uint32_t i = 0u; i < row.count; ++i) {
            if (row.ids[i] == tok) {
                if (!std::isfinite(row.values[i])) return 0.0;
                const double z = static_cast<double>(row.values[i] * inv_temp);
                return std::exp(z - max_z) / sum_exp;
            }
        }
        return 0.0;
    }

    // Draws from residual max(0, p(tok) - subtract(tok)); falls back to full p if residual mass is 0.
    int32_t draw_residual(const CandidateRow& row, std::span<const int32_t> dropped_det,
                          std::span<const ProbRow> dropped_q, double u) const noexcept {
        if (!valid) return -1;
        const auto residual_at = [&](int32_t id, double p) noexcept {
            for (int32_t d : dropped_det) {
                if (id == d) return 0.0;
            }
            double qsum = 0.0;
            for (const ProbRow& q : dropped_q) qsum += q.prob_of(id);
            const double r = p - qsum;
            return (r > 0.0) ? r : 0.0;
        };

        auto scan_draw = [&](bool use_residual) noexcept -> int32_t {
            double total = 0.0;
            for (uint32_t i = 0u; i < row.count; ++i) {
                const int32_t id = row.id_at(i);
                if (id < 0 || !std::isfinite(row.values[i])) continue;
                const double p = std::exp(static_cast<double>(row.values[i] * inv_temp) - max_z) / sum_exp;
                const double w = use_residual ? residual_at(id, p) : p;
                if (w > 0.0) total += w;
            }
            if (!(total > 0.0)) return -1;
            const double target = u * total;
            double       run    = 0.0;
            int32_t      last   = -1;
            for (uint32_t i = 0u; i < row.count; ++i) {
                const int32_t id = row.id_at(i);
                if (id < 0 || !std::isfinite(row.values[i])) continue;
                const double p = std::exp(static_cast<double>(row.values[i] * inv_temp) - max_z) / sum_exp;
                const double w = use_residual ? residual_at(id, p) : p;
                if (!(w > 0.0)) continue;
                run += w;
                last = id;
                if (target < run) return id;
            }
            return last;
        };

        const int32_t tok = scan_draw(!dropped_det.empty() || !dropped_q.empty());
        return tok >= 0 ? tok : scan_draw(false);
    }
};

}  // namespace detail

// Verifies a draft tree against per-node target logit rows using either deterministic greedy
// (temperature non-finite or <= 1e-6f) or counter-based seeded rejection sampling.
//
// `target_rows`: length >= tree.count, aligned with tree node indices [0..tree.count-1].
// `draft_q_rows`: optional, empty (deterministic one-hot drafts) or length >= tree.count,
//   where draft_q_rows[c] holds the drafter distribution from which node c's token was drawn.
//
// On any all-NaN / all-Inf / invalid target row encountered along the active path, emits
// cfg.fallback_token (or -1 if allow_fallback_token0 == false) and sets out.fallback = true.
inline bool verify_tree_oncard(const TreeLayout& tree, std::span<const CandidateRow> target_rows,
                               std::span<const ProbRow> draft_q_rows, const VerifyConfig& cfg,
                               PathResult& out, const char** err = nullptr) noexcept {
    out = {};
    if (err != nullptr) *err = nullptr;
    if (!tree.valid()) {
        if (err != nullptr) *err = "invalid tree layout";
        out.fallback    = true;
        out.bonus_token = detail::fallback_id(cfg);
        return false;
    }
    if (target_rows.size() < tree.count) {
        if (err != nullptr) *err = "target_rows shorter than tree.count";
        extract_accepted_path(tree, 0u, detail::fallback_id(cfg), out, true);
        return false;
    }
    if (!draft_q_rows.empty() && draft_q_rows.size() < tree.count) {
        if (err != nullptr) *err = "draft_q_rows shorter than tree.count";
        extract_accepted_path(tree, 0u, detail::fallback_id(cfg), out, true);
        return false;
    }

    const bool greedy = is_greedy(cfg);
    uint32_t   cur    = 0u;
    uint32_t   depth  = 0u;

    while (depth < kTreeNodes) {
        const CandidateRow& row = target_rows[cur];

        // Collect immediate children of `cur` in ascending node index order.
        std::array<uint32_t, kTreeNodes> children{};
        uint32_t                         num_children = 0u;
        for (uint32_t c = cur + 1u; c < tree.count; ++c) {
            if (tree.parents[c] == static_cast<int32_t>(cur)) {
                children[num_children++] = c;
            }
        }

        if (greedy) {
            bool          any_finite = false;
            const int32_t tok        = detail::greedy_pick_row(row, any_finite);
            if (!any_finite || tok < 0) {
                extract_accepted_path(tree, cur, detail::fallback_id(cfg), out, true);
                return true;
            }
            const int32_t child = find_matching_child(tree, cur, tok);
            if (child < 0) {
                extract_accepted_path(tree, cur, tok, out, false);
                return true;
            }
            cur = static_cast<uint32_t>(child);
            ++depth;
            continue;
        }

        // Seeded rejection sampling.
        // Prefer fixed sorted stack distribution whenever it fits so CDF order matches
        // banz::spec::verify_chain bit-for-bit; stream full large rows with zero heap.
        const bool use_fixed =
            (cfg.top_k > 0) || (cfg.top_p > 0.0f && cfg.top_p < 1.0f) || (row.count <= kMaxSampleScratch);
        if (use_fixed) {
            detail::FixedDist p{};
            bool              overflow = false;
            if (!detail::build_fixed_dist(row, cfg, p, overflow)) {
                if (overflow && err != nullptr) *err = "row exceeds fixed sampling scratch buffer";
                extract_accepted_path(tree, cur, detail::fallback_id(cfg), out, true);
                return !overflow;
            }

            if (num_children == 0u) {
                const UniformPair u   = sample_uniforms(cfg.seed, cfg.lane, cfg.base_pos + depth, cfg.stream);
                const int32_t     tok = p.draw(u.b);
                extract_accepted_path(tree, cur, tok >= 0 ? tok : detail::fallback_id(cfg), out, tok < 0);
                return true;
            }

            std::array<double, kMaxSampleScratch> res = p.probs;
            double                                rem_mass = 1.0;
            bool                                  accepted = false;

            for (uint32_t si = 0u; si < num_children; ++si) {
                const uint32_t    c   = children[si];
                const int32_t     tok = tree.tokens[c];
                const UniformPair u   = sample_uniforms(cfg.seed, cfg.lane, cfg.base_pos + depth,
                                                        detail::sibling_stream(cfg.stream, si));
                const bool has_q = !draft_q_rows.empty() && !draft_q_rows[c].empty();

                if (!has_q) {
                    double p_tok = 0.0;
                    for (uint32_t i = 0u; i < p.count; ++i) {
                        if (p.ids[i] == tok) {
                            p_tok = res[i];
                            break;
                        }
                    }
                    if (rem_mass > 0.0 && u.a * rem_mass < p_tok) {
                        cur      = c;
                        accepted = true;
                        break;
                    }
                    for (uint32_t i = 0u; i < p.count; ++i) {
                        if (p.ids[i] == tok) {
                            rem_mass -= res[i];
                            res[i] = 0.0;
                            break;
                        }
                    }
                    if (rem_mass < 0.0) rem_mass = 0.0;
                } else {
                    const ProbRow& q  = draft_q_rows[c];
                    const double   qd = q.prob_of(tok);
                    if (!(qd > 0.0)) {
                        if (num_children == 1u) {
                            const int32_t draw = p.draw(u.b);
                            extract_accepted_path(tree, cur, draw >= 0 ? draw : detail::fallback_id(cfg), out,
                                                  draw < 0);
                            return true;
                        }
                        continue;
                    }
                    double p_tok = 0.0;
                    for (uint32_t i = 0u; i < p.count; ++i) {
                        if (p.ids[i] == tok) {
                            p_tok = res[i];
                            break;
                        }
                    }
                    if (u.a * qd < p_tok) {
                        cur      = c;
                        accepted = true;
                        break;
                    }
                    rem_mass = 0.0;
                    for (uint32_t i = 0u; i < p.count; ++i) {
                        const double next_w = std::max(0.0, res[i] - q.prob_of(p.ids[i]));
                        res[i]              = next_w;
                        rem_mass += next_w;
                    }
                }
            }

            if (accepted) {
                ++depth;
                continue;
            }

            const UniformPair u_bonus = sample_uniforms(cfg.seed, cfg.lane, cfg.base_pos + depth, cfg.stream);
            detail::FixedDist res_dist = p;
            res_dist.probs             = res;
            int32_t bonus              = (rem_mass > 0.0) ? res_dist.draw(u_bonus.b) : -1;
            if (bonus < 0) bonus = p.draw(u_bonus.b);
            extract_accepted_path(tree, cur, bonus >= 0 ? bonus : detail::fallback_id(cfg), out, bonus < 0);
            return true;
        }

        // Streaming zero-allocation full-row softmax path (top_k <= 0, top_p >= 1).
        detail::StreamSoftmax sm{};
        if (!sm.init(row, cfg.temperature)) {
            extract_accepted_path(tree, cur, detail::fallback_id(cfg), out, true);
            return true;
        }

        if (num_children == 0u) {
            const UniformPair u   = sample_uniforms(cfg.seed, cfg.lane, cfg.base_pos + depth, cfg.stream);
            const int32_t     tok = sm.draw_residual(row, {}, {}, u.b);
            extract_accepted_path(tree, cur, tok >= 0 ? tok : detail::fallback_id(cfg), out, tok < 0);
            return true;
        }

        std::array<int32_t, kTreeNodes> dropped_det{};
        uint32_t                        n_det = 0u;
        std::array<ProbRow, kTreeNodes> dropped_q{};
        uint32_t                        n_q = 0u;
        double                          rem_det_mass = 1.0;
        bool                            accepted     = false;

        for (uint32_t si = 0u; si < num_children; ++si) {
            const uint32_t    c     = children[si];
            const int32_t     tok   = tree.tokens[c];
            const UniformPair u     = sample_uniforms(cfg.seed, cfg.lane, cfg.base_pos + depth,
                                                      detail::sibling_stream(cfg.stream, si));
            const bool        has_q = !draft_q_rows.empty() && !draft_q_rows[c].empty();
            const double      p_raw = sm.prob_of(row, tok);

            if (!has_q) {
                bool already_dropped = false;
                for (uint32_t i = 0u; i < n_det; ++i) {
                    if (dropped_det[i] == tok) already_dropped = true;
                }
                const double p_res = already_dropped ? 0.0 : p_raw;
                if (rem_det_mass > 0.0 && u.a * rem_det_mass < p_res) {
                    cur      = c;
                    accepted = true;
                    break;
                }
                if (!already_dropped) {
                    dropped_det[n_det++] = tok;
                    rem_det_mass -= p_raw;
                    if (rem_det_mass < 0.0) rem_det_mass = 0.0;
                }
            } else {
                const ProbRow& q  = draft_q_rows[c];
                const double   qd = q.prob_of(tok);
                if (!(qd > 0.0)) {
                    if (num_children == 1u) {
                        const int32_t draw = sm.draw_residual(row, {}, {}, u.b);
                        extract_accepted_path(tree, cur, draw >= 0 ? draw : detail::fallback_id(cfg), out, draw < 0);
                        return true;
                    }
                    continue;
                }
                double qsum = 0.0;
                for (uint32_t i = 0u; i < n_q; ++i) qsum += dropped_q[i].prob_of(tok);
                const double p_res = std::max(0.0, p_raw - qsum);
                if (u.a * qd < p_res) {
                    cur      = c;
                    accepted = true;
                    break;
                }
                dropped_q[n_q++] = q;
            }
        }

        if (accepted) {
            ++depth;
            continue;
        }

        const UniformPair u_bonus = sample_uniforms(cfg.seed, cfg.lane, cfg.base_pos + depth, cfg.stream);
        const int32_t     bonus   = sm.draw_residual(row, std::span<const int32_t>(dropped_det.data(), n_det),
                                                     std::span<const ProbRow>(dropped_q.data(), n_q), u_bonus.b);
        extract_accepted_path(tree, cur, bonus >= 0 ? bonus : detail::fallback_id(cfg), out, bonus < 0);
        return true;
    }

    extract_accepted_path(tree, cur, detail::fallback_id(cfg), out, true);
    return false;
}

// Switch-gated wrapper: when switch_on == false, evaluates ONLY root row 0 and ignores all drafts,
// guaranteeing exact non-speculative identity.
inline bool verify_tree_or_fallback(bool switch_on, const TreeLayout& tree,
                                    std::span<const CandidateRow> target_rows,
                                    std::span<const ProbRow> draft_q_rows, const VerifyConfig& cfg,
                                    PathResult& out, const char** err = nullptr) noexcept {
    if (switch_on) {
        return verify_tree_oncard(tree, target_rows, draft_q_rows, cfg, out, err);
    }
    out = {};
    if (err != nullptr) *err = nullptr;
    if (target_rows.empty()) {
        if (err != nullptr) *err = "target_rows is empty";
        out.fallback    = true;
        out.bonus_token = detail::fallback_id(cfg);
        return false;
    }
    TreeLayout root_only{};
    root_only.count             = 1u;
    root_only.tokens[0]         = tree.valid() ? tree.tokens[0] : 0;
    root_only.parents[0]        = -1;
    root_only.depths[0]         = 0u;
    root_only.ancestor_masks[0] = 1u;
    root_only.meta_words[0]     = pack_tree_word(0u, 1u);
    const bool ok = verify_tree_oncard(root_only, target_rows.first(1u), {}, cfg, out, err);
    if (tree.valid()) out.rollback_nodes = tree.count - 1u;
    return ok;
}

}  // namespace banz::core::decoder::spec_tree
