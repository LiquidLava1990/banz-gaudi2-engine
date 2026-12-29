// SPDX-License-Identifier: Apache-2.0
// The host walk of a block drafter: each draft step's candidate logits plus the pair term of a low rank table (the
// step before's word), greedy or drawn, with the confidence gate; and the draft tree the same scores grow. No model:
// block, gate and split numbers come in the policy (WalkPolicy), the tables from the caller (banz::spec::PairTables).
#pragma once

#include "banz/core/drafts/draft_policy.hpp"
#include "banz/core/drafts/draft_tree.hpp"
#include "banz/core/drafts/spec_verify.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <utility>
#include <vector>
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#endif

namespace banz::core::drafts {

namespace spec = ::banz::spec;

inline constexpr float kDefaultTreeSplitP     = 0.65f;
inline constexpr float kDefaultTreeMinP2      = 0.15f;
inline constexpr float kDefaultTreeMinP2Large = 0.08f;

// The draft policy with the walk's own numbers: a confidence head's threshold (0: none) and when the tree splits.
struct WalkPolicy : DraftPolicy {
    float confidence_threshold = 0.0f;
    float tree_split_p         = kDefaultTreeSplitP;
    float tree_min_p2          = kDefaultTreeMinP2;
};

namespace detail {

inline float dot_f32_scalar(const float* a, const float* b, uint32_t n) noexcept {
    float s0 = 0.0f;
    float s1 = 0.0f;
    float s2 = 0.0f;
    float s3 = 0.0f;
    uint32_t i = 0u;
    for (; i + 4u <= n; i += 4u) {
        s0 += a[i + 0u] * b[i + 0u];
        s1 += a[i + 1u] * b[i + 1u];
        s2 += a[i + 2u] * b[i + 2u];
        s3 += a[i + 3u] * b[i + 3u];
    }
    float sum = (s0 + s1) + (s2 + s3);
    for (; i < n; ++i) sum += a[i] * b[i];
    return sum;
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx512f,fma")))
inline float dot_f32_avx512(const float* a, const float* b, uint32_t n) noexcept {
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    __m512 acc2 = _mm512_setzero_ps();
    __m512 acc3 = _mm512_setzero_ps();
    uint32_t i  = 0u;
    for (; i + 64u <= n; i += 64u) {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 0u), _mm512_loadu_ps(b + i + 0u), acc0);
        acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16u), _mm512_loadu_ps(b + i + 16u), acc1);
        acc2 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 32u), _mm512_loadu_ps(b + i + 32u), acc2);
        acc3 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 48u), _mm512_loadu_ps(b + i + 48u), acc3);
    }
    acc0 = _mm512_add_ps(_mm512_add_ps(acc0, acc1), _mm512_add_ps(acc2, acc3));
    for (; i + 16u <= n; i += 16u) {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), acc0);
    }
    float sum = _mm512_reduce_add_ps(acc0);
    for (; i < n; ++i) sum += a[i] * b[i];
    return sum;
}

__attribute__((target("avx2,fma")))
inline float dot_f32_avx2(const float* a, const float* b, uint32_t n) noexcept {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();
    uint32_t i  = 0u;
    for (; i + 32u <= n; i += 32u) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 0u), _mm256_loadu_ps(b + i + 0u), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8u), _mm256_loadu_ps(b + i + 8u), acc1);
        acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16u), _mm256_loadu_ps(b + i + 16u), acc2);
        acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24u), _mm256_loadu_ps(b + i + 24u), acc3);
    }
    acc0 = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
    for (; i + 8u <= n; i += 8u) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    }
    const __m128 lo  = _mm256_castps256_ps128(acc0);
    const __m128 hi  = _mm256_extractf128_ps(acc0, 1);
    __m128       v4  = _mm_add_ps(lo, hi);
    __m128       sh  = _mm_movehdup_ps(v4);
    v4               = _mm_add_ps(v4, sh);
    sh               = _mm_movehl_ps(sh, v4);
    float        sum = _mm_cvtss_f32(_mm_add_ss(v4, sh));
    for (; i < n; ++i) sum += a[i] * b[i];
    return sum;
}
#endif

using DotF32Fn = float (*)(const float*, const float*, uint32_t) noexcept;

inline DotF32Fn select_dot_f32() noexcept {
    static const DotF32Fn fn = []() noexcept -> DotF32Fn {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        __builtin_cpu_init();
        if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("fma")) return &dot_f32_avx512;
        if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) return &dot_f32_avx2;
#endif
        return &dot_f32_scalar;
    }();
    return fn;
}

inline void prefetch_markov_row(const spec::PairTables& t, int32_t cand) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    if (!t.has(cand)) return;
    const char*  p     = reinterpret_cast<const char*>(t.succ + static_cast<size_t>(cand) * t.rank);
    const size_t bytes = static_cast<size_t>(t.rank) * sizeof(float);
    for (size_t off = 0u; off < bytes; off += 64u) __builtin_prefetch(p + off, 0, 1);
#else
    (void)t;
    (void)cand;
#endif
}

// Exact softmax top-1 and top-2 over a candidate row (ignoring non-finite entries and invalid ids).
struct Top2Softmax {
    int32_t id1   = -1;
    int32_t id2   = -1;
    float   z1    = -std::numeric_limits<float>::infinity();
    float   z2    = -std::numeric_limits<float>::infinity();
    float   p1    = 0.0f;
    float   p2    = 0.0f;
    bool    valid = false;
};

inline Top2Softmax compute_top2_softmax(const int32_t* ids, const float* scores, uint32_t k_in,
                                        const spec::PairTables& tables) noexcept {
    Top2Softmax out{};
    for (uint32_t k = 0u; k < k_in; ++k) {
        const int32_t cid = ids[k];
        if (!tables.has(cid)) continue;
        const float z = scores[k];
        if (!std::isfinite(z)) continue;
        if (!out.valid || z > out.z1 || (z == out.z1 && cid < out.id1)) {
            if (out.valid && cid != out.id1) {
                out.id2 = out.id1;
                out.z2  = out.z1;
            }
            out.id1   = cid;
            out.z1    = z;
            out.valid = true;
        } else if (cid != out.id1 && (out.id2 < 0 || z > out.z2 || (z == out.z2 && cid < out.id2))) {
            out.id2 = cid;
            out.z2  = z;
        }
    }
    if (!out.valid) return out;
    double denom = 0.0;
    for (uint32_t k = 0u; k < k_in; ++k) {
        const int32_t cid = ids[k];
        if (!tables.has(cid)) continue;
        const float z = scores[k];
        if (!std::isfinite(z)) continue;
        denom += std::exp(static_cast<double>(z) - static_cast<double>(out.z1));
    }
    if (!(denom > 0.0) || !std::isfinite(denom)) {
        out.p1 = 1.0f;
        out.p2 = 0.0f;
        return out;
    }
    out.p1 = static_cast<float>(1.0 / denom);
    if (out.id2 >= 0) {
        out.p2 = static_cast<float>(std::exp(static_cast<double>(out.z2) - static_cast<double>(out.z1)) / denom);
    }
    return out;
}

// Exact softmax top-K (up to K=4) distinct valid candidates in descending (score, -id) order.
template <uint32_t K>
struct TopKSoftmax {
    std::array<int32_t, K> ids{};
    std::array<float, K>   zs{};
    std::array<float, K>   probs{};
    uint32_t               count = 0u;
};

template <uint32_t K = 4u>
inline TopKSoftmax<K> compute_topk_softmax(const int32_t* ids, const float* scores, uint32_t k_in,
                                           const spec::PairTables& tables) noexcept {
    TopKSoftmax<K> out{};
    out.ids.fill(-1);
    out.zs.fill(-std::numeric_limits<float>::infinity());
    out.probs.fill(0.0f);
    for (uint32_t k = 0u; k < k_in; ++k) {
        const int32_t cid = ids[k];
        if (!tables.has(cid)) continue;
        const float z = scores[k];
        if (!std::isfinite(z)) continue;
        bool dup = false;
        for (uint32_t i = 0u; i < out.count; ++i) {
            if (out.ids[i] == cid) {
                dup = true;
                break;
            }
        }
        if (dup) continue;
        uint32_t pos = out.count;
        while (pos > 0u &&
               (z > out.zs[pos - 1u] || (z == out.zs[pos - 1u] && cid < out.ids[pos - 1u]))) {
            if (pos < K) {
                out.ids[pos] = out.ids[pos - 1u];
                out.zs[pos]  = out.zs[pos - 1u];
            }
            --pos;
        }
        if (pos < K) {
            out.ids[pos] = cid;
            out.zs[pos]  = z;
            if (out.count < K) ++out.count;
        }
    }
    if (out.count == 0u) return out;
    const double z_max = static_cast<double>(out.zs[0]);
    double       denom = 0.0;
    for (uint32_t k = 0u; k < k_in; ++k) {
        const int32_t cid = ids[k];
        if (!tables.has(cid)) continue;
        const float z = scores[k];
        if (!std::isfinite(z)) continue;
        denom += std::exp(static_cast<double>(z) - z_max);
    }
    if (!(denom > 0.0) || !std::isfinite(denom)) {
        out.probs[0] = 1.0f;
        return out;
    }
    for (uint32_t i = 0u; i < out.count; ++i) {
        out.probs[i] = static_cast<float>(std::exp(static_cast<double>(out.zs[i]) - z_max) / denom);
    }
    return out;
}

inline void score_markov_row(const spec::PairTables& tables, const int32_t* ids, const float* unary, uint32_t k_in,
                             int32_t prev, DotF32Fn dot_fn, float* score_out) noexcept {
    constexpr uint32_t kPrefetch = 8u;
    const uint32_t     rank      = tables.rank;
    const bool         has_prev  = tables.has(prev);
    const float*       pr        = has_prev ? (tables.pred + static_cast<size_t>(prev) * rank) : nullptr;
    if (has_prev) {
        const uint32_t pre_lim = std::min(k_in, kPrefetch);
        for (uint32_t p = 0u; p < pre_lim; ++p) prefetch_markov_row(tables, ids[p]);
    }
    for (uint32_t k = 0u; k < k_in; ++k) {
        if (has_prev && k + kPrefetch < k_in) prefetch_markov_row(tables, ids[k + kPrefetch]);
        const int32_t cid = ids[k];
        if (!tables.has(cid)) {
            score_out[k] = -std::numeric_limits<float>::infinity();
        } else {
            const float pair = has_prev ? dot_fn(pr, tables.succ + static_cast<size_t>(cid) * rank, rank) : 0.0f;
            score_out[k]     = unary[k] + pair;
        }
    }
}

}  // namespace detail

// Delegates per-lane verify-bucket budgeting to banz::spec::plan_lane_budget using choose_draft_depth as each lane cap.
inline spec::LanePlan plan_draft_lane_budget(const WalkPolicy& cfg, const spec::StepTimeLine& line,
                                           std::span<const double> accepts, std::span<const uint32_t> buckets) {
    if (accepts.empty()) return {};
    const uint32_t              cap = choose_draft_depth(cfg, static_cast<uint32_t>(accepts.size()));
    const std::vector<uint32_t> caps(accepts.size(), cap);
    return spec::plan_lane_budget(line, accepts, caps, buckets);
}

struct MarkovWalkResult {
    std::vector<int32_t>          tokens;
    std::vector<spec::SparseDist> q_rows;
    std::vector<float>            step_p1;
    std::vector<float>            step_p2;
    std::vector<int32_t>          step_top2_ids;
    std::vector<float>            cum_probs;
    bool                          stopped_on_confidence = false;
    bool                          stopped_on_eos        = false;
};

// Sequential low-rank Markov walk over per-step candidate rows [depth][k_in], supporting both greedy and
// sampled (`shape.temperature > 0`) draws with runtime-dispatched AVX-512F/AVX2 FMA dot products, deep
// prefetching over `tables.succ`, and exact per-step softmax `(p1, p2)` + cumulative probability tracking.
inline MarkovWalkResult sample_markov_walk_candidates(const WalkPolicy& cfg, const spec::PairTables& tables,
                                                      const int32_t* cand_ids, const float* unary_logits,
                                                      uint32_t k_in, uint32_t depth, int32_t anchor_token,
                                                      const spec::SampleShape& shape, spec::DrawKey key = {},
                                                      uint64_t base_pos = 0u,
                                                      std::span<const float> confidence_probs = {},
                                                      int32_t eos_token = -1) {
    MarkovWalkResult out{};
    const uint32_t   steps = std::min(depth, cfg.block_size);
    if (steps == 0u || !tables.ready() || k_in == 0u || cand_ids == nullptr || unary_logits == nullptr) return out;

    const bool            check_conf = std::isfinite(cfg.confidence_threshold) && cfg.confidence_threshold > 0.0f;
    const bool            greedy     = shape.greedy();
    const uint32_t        rank       = tables.rank;
    const detail::DotF32Fn dot_fn    = (rank >= 16u) ? detail::select_dot_f32() : &detail::dot_f32_scalar;

    thread_local std::vector<float> score;
    if (score.size() < k_in) score.resize(k_in);

    out.tokens.reserve(steps);
    out.q_rows.reserve(steps);
    out.step_p1.reserve(steps);
    out.step_p2.reserve(steps);
    out.step_top2_ids.reserve(steps);
    out.cum_probs.reserve(steps);
    int32_t prev  = anchor_token;
    double  p_cum = 1.0;

    for (uint32_t s = 0u; s < steps; ++s) {
        if (check_conf && s < confidence_probs.size()) {
            const float prob = confidence_probs[s];
            if (!std::isfinite(prob) || prob < cfg.confidence_threshold) {
                out.stopped_on_confidence = true;
                break;
            }
        }

        const int32_t* ids   = cand_ids + static_cast<size_t>(s) * k_in;
        const float*   unary = unary_logits + static_cast<size_t>(s) * k_in;
        detail::score_markov_row(tables, ids, unary, k_in, prev, dot_fn, score.data());
        const detail::Top2Softmax t2 = detail::compute_top2_softmax(ids, score.data(), k_in, tables);
        if (!t2.valid || t2.id1 < 0) break;

        int32_t          picked = -1;
        spec::SparseDist q;
        double           step_prob = static_cast<double>(t2.p1);
        double           gate_prob = step_prob;  // known before the draw (gate_chances)
        if (greedy) {
            picked = t2.id1;
            q.ids.push_back(picked);
            q.probs.push_back(1.0);
        } else {
            spec::shape_dist(std::span<const int32_t>(ids, k_in), std::span<const float>(score.data(), k_in), shape, q);
            picked = spec::draw_from(q, spec::lane_uniforms(key, base_pos + s, spec::DrawStream::kDraft).a);
            if (picked < 0) break;
            const double qp = q.prob_of(picked);
            if (qp > 0.0 && std::isfinite(qp)) step_prob = qp;
            gate_prob = q.probs.front();
        }

        const double next_cum = p_cum * step_prob;
        if (cfg.conf_gate && s >= 1u && p_cum * gate_prob < static_cast<double>(cfg.conf_min_p)) {
            out.stopped_on_confidence = true;
            break;
        }
        p_cum = next_cum;

        out.tokens.push_back(picked);
        out.q_rows.push_back(std::move(q));
        out.step_p1.push_back(t2.p1);
        out.step_p2.push_back(t2.p2);
        out.step_top2_ids.push_back(t2.id2);
        out.cum_probs.push_back(static_cast<float>(p_cum));

        prev = picked;
        if (eos_token >= 0 && picked == eos_token) {
            out.stopped_on_eos = true;
            break;
        }
    }
    return out;
}

// Sequential greedy low-rank Markov walk over per-step candidate rows [depth][k_in], reusing banz::spec::draw_walk
// with a unit projection vector so the pair term equals dot(tables.pred[prev], tables.succ[cand]).
// Early-stops before emitting step `s` when cfg.confidence_threshold > 0 and confidence_probs[s] is below threshold
// (or non-finite). Early-stops immediately after emitting step `s` when eos_token >= 0 and draft_tok == eos_token.
inline MarkovWalkResult greedy_markov_walk_candidates(const WalkPolicy& cfg, const spec::PairTables& tables,
                                                      const int32_t* cand_ids, const float* unary_logits,
                                                      uint32_t k_in, uint32_t depth, int32_t anchor_token,
                                                      std::span<const float> confidence_probs = {},
                                                      int32_t eos_token = -1, spec::DrawKey key = {},
                                                      uint64_t base_pos = 0u) {
    const spec::SampleShape greedy_shape{};
    return sample_markov_walk_candidates(cfg, tables, cand_ids, unary_logits, k_in, depth, anchor_token, greedy_shape,
                                         key, base_pos, confidence_probs, eos_token);
}

// Sequential greedy low-rank Markov walk over dense unary logits [depth][tables.vocab], reusing banz::spec::draw_walk
// with a unit projection vector. Same early-stop semantics as greedy_markov_walk_candidates.
inline MarkovWalkResult greedy_markov_walk(const WalkPolicy& cfg, const spec::PairTables& tables,
                                           std::span<const float> unary_logits, uint32_t depth, int32_t anchor_token,
                                           std::span<const float> confidence_probs = {}, int32_t eos_token = -1,
                                           spec::DrawKey key = {}, uint64_t base_pos = 0u) {
    MarkovWalkResult out{};
    const uint32_t   steps = std::min(depth, cfg.block_size);
    if (steps == 0u || !tables.ready()) return out;
    const size_t vocab = tables.vocab;
    if (unary_logits.size() < static_cast<size_t>(steps) * vocab) return out;

    std::vector<int32_t> cand_ids(static_cast<size_t>(steps) * vocab);
    for (uint32_t s = 0u; s < steps; ++s) {
        int32_t* dst = cand_ids.data() + static_cast<size_t>(s) * vocab;
        for (size_t v = 0u; v < vocab; ++v) dst[v] = static_cast<int32_t>(v);
    }
    return greedy_markov_walk_candidates(cfg, tables, cand_ids.data(), unary_logits.data(), tables.vocab, steps,
                                         anchor_token, confidence_probs, eos_token, key, base_pos);
}

// Builds either:
//   - a multi-branch best-first probability-priority DAG tree (up to 16 nodes when `cfg.tree_enabled` and
//     `max_draft_nodes > 7u`, e.g. `tree_max_rows = 12..16`),
//   - a legacy single-split 6/8-node speculative tree (`Depth0` or `Depth1` when `max_draft_nodes <= 7u`), or
//   - a high-confidence linear chain (`Linear`, stays in b=6).
inline DraftTree build_draft_tree_candidates(const WalkPolicy& cfg, const spec::PairTables& tables,
                                             const int32_t* cand_ids, const float* unary_logits,
                                             uint32_t k_in, uint32_t steps, int32_t anchor_token,
                                             uint32_t max_draft_nodes, uint32_t max_depth,
                                             const spec::SampleShape& shape = {}, spec::DrawKey key = {},
                                             uint64_t base_pos = 0u, int32_t eos_token = -1) {
    DraftTree tree{};
    tree.nodes.push_back(TreeNode{anchor_token, -1, 0u, 0x01u});
    tree.q_rows.emplace_back();
    const uint32_t eff_steps = std::min({steps, cfg.block_size, max_depth});
    if (eff_steps == 0u || max_draft_nodes == 0u || !tables.ready() || k_in == 0u ||
        cand_ids == nullptr || unary_logits == nullptr) {
        compute_tree_masks(tree);
        return tree;
    }

    const uint32_t         rank   = tables.rank;
    const detail::DotF32Fn dot_fn = (rank >= 16u) ? detail::select_dot_f32() : &detail::dot_f32_scalar;
    const bool             greedy = shape.greedy();
    thread_local std::vector<float> score;
    if (score.size() < k_in) score.resize(k_in);

    auto append_branch = [&](int32_t first_tok, int32_t first_parent, uint32_t start_step, uint32_t max_len) {
        if (max_len == 0u || first_tok < 0) return;
        const int32_t first_idx = static_cast<int32_t>(tree.nodes.size());
        tree.nodes.push_back(TreeNode{first_tok, first_parent, start_step + 1u, 0u});
        spec::SparseDist q0;
        if (greedy) {
            q0.ids.push_back(first_tok);
            q0.probs.push_back(1.0);
        }
        tree.q_rows.push_back(std::move(q0));
        if (eos_token >= 0 && first_tok == eos_token) return;
        int32_t prev_tok = first_tok;
        int32_t prev_idx = first_idx;
        for (uint32_t k = 1u; k < max_len; ++k) {
            const uint32_t s = start_step + k;
            if (s >= eff_steps) break;
            if (tree.nodes.size() >= kMaxTreeNodes || tree.num_drafts() >= max_draft_nodes) break;
            const int32_t* ids   = cand_ids + static_cast<size_t>(s) * k_in;
            const float*   unary = unary_logits + static_cast<size_t>(s) * k_in;
            detail::score_markov_row(tables, ids, unary, k_in, prev_tok, dot_fn, score.data());
            const detail::Top2Softmax t2 = detail::compute_top2_softmax(ids, score.data(), k_in, tables);
            if (!t2.valid || t2.id1 < 0) break;
            int32_t          picked = t2.id1;
            spec::SparseDist q;
            if (greedy) {
                q.ids.push_back(picked);
                q.probs.push_back(1.0);
            } else {
                spec::shape_dist(std::span<const int32_t>(ids, k_in),
                                 std::span<const float>(score.data(), k_in), shape, q);
                picked = spec::draw_from(q, spec::lane_uniforms(key, base_pos + s, spec::DrawStream::kDraft).a);
                if (picked < 0) break;
            }
            const int32_t cur_idx = static_cast<int32_t>(tree.nodes.size());
            tree.nodes.push_back(TreeNode{picked, prev_idx, s + 1u, 0u});
            tree.q_rows.push_back(std::move(q));
            prev_tok = picked;
            prev_idx = cur_idx;
            if (eos_token >= 0 && picked == eos_token) break;
        }
    };

    // Step 0 from root anchor.
    detail::score_markov_row(tables, cand_ids, unary_logits, k_in, anchor_token, dot_fn, score.data());
    const detail::Top2Softmax r0 = detail::compute_top2_softmax(cand_ids, score.data(), k_in, tables);
    if (!r0.valid || r0.id1 < 0) {
        compute_tree_masks(tree);
        return tree;
    }
    tree.root_p1 = r0.p1;
    tree.root_p2 = r0.p2;

    const uint32_t cap_drafts = std::min(max_draft_nodes, kMaxTreeDrafts);

    // Best-first probability-priority multi-split tree expansion for R=9..16 (`tree_max_rows` in 9..16).
    // Preserves strict topological ordering (`parent < node_idx`) and exact 16-bit ancestor bitmasks.
    if (cfg.tree_enabled && cap_drafts > 7u) {
        struct CandNode {
            int32_t          parent_idx = 0;
            uint32_t         step       = 0u; // 0-based draft step; child depth = step + 1
            int32_t          token      = -1;
            double           cum_prob   = 0.0;
            bool             is_primary = false;
            spec::SparseDist q_row{};
        };
        auto heap_less = [](const CandNode& a, const CandNode& b) noexcept {
            if (a.is_primary != b.is_primary) return !a.is_primary; // keep primary greedy chain guaranteed
            if (a.cum_prob != b.cum_prob) return a.cum_prob < b.cum_prob;
            if (a.step != b.step) return a.step > b.step;
            return a.token > b.token;
        };

        const double min_branch_p = static_cast<double>(std::min(cfg.tree_min_p2, kDefaultTreeMinP2Large));
        std::vector<CandNode> heap;
        heap.reserve(32u);

        auto push_children = [&](int32_t parent_idx, int32_t parent_tok, uint32_t step,
                                 double parent_cum, bool parent_primary) {
            if (step >= eff_steps) return;
            if (parent_idx > 0 && eos_token >= 0 && parent_tok == eos_token) return;
            const int32_t* ids   = cand_ids + static_cast<size_t>(step) * k_in;
            const float*   unary = unary_logits + static_cast<size_t>(step) * k_in;
            detail::score_markov_row(tables, ids, unary, k_in, parent_tok, dot_fn, score.data());
            const auto tk = detail::compute_topk_softmax<4u>(ids, score.data(), k_in, tables);
            if (tk.count == 0u || tk.ids[0] < 0) return;
            if (parent_idx == 1 && step == 1u) {
                tree.d1_p1 = tk.probs[0];
                tree.d1_p2 = (tk.count >= 2u) ? tk.probs[1] : 0.0f;
            }
            for (uint32_t ci = 0u; ci < tk.count; ++ci) {
                const int32_t tok = tk.ids[ci];
                if (tok < 0) continue;
                const double cp   = parent_cum * static_cast<double>(tk.probs[ci]);
                const bool   prim = parent_primary && (ci == 0u);
                if (!prim) {
                    if (ci == 0u) {
                        // Greedy continuation of an already-opened branch.
                        if (cp < min_branch_p * 0.25) continue;
                    } else {
                        // New sibling split: require sufficient branch mass and cumulative probability.
                        if (static_cast<double>(tk.probs[ci]) < min_branch_p || cp < min_branch_p) continue;
                        if (tk.probs[0] >= cfg.tree_split_p && cp < static_cast<double>(cfg.tree_min_p2)) continue;
                    }
                }
                CandNode cand{};
                cand.parent_idx = parent_idx;
                cand.step       = step;
                cand.token      = tok;
                cand.cum_prob   = cp;
                cand.is_primary = prim;
                // The guesser's best words, none of them drawn: a point mass for a sampled chat too, or the check
                // would keep them as if they had been drawn from the row's chances.
                cand.q_row.ids.push_back(tok);
                cand.q_row.probs.push_back(1.0);
                heap.push_back(std::move(cand));
                std::push_heap(heap.begin(), heap.end(), heap_less);
            }
        };

        push_children(/*parent_idx=*/0, anchor_token, /*step=*/0u, /*parent_cum=*/1.0, /*parent_primary=*/true);

        const uint32_t max_nodes = std::min<uint32_t>(kMaxTreeNodes, 1u + cap_drafts);
        bool           has_branch = false;
        std::array<uint8_t, kMaxTreeNodes> child_count{};
        while (!heap.empty() && tree.nodes.size() < max_nodes) {
            std::pop_heap(heap.begin(), heap.end(), heap_less);
            CandNode best = std::move(heap.back());
            heap.pop_back();
            // Prevent duplicate sibling tokens under the same parent.
            bool dup_sib = false;
            for (size_t i = 1u; i < tree.nodes.size(); ++i) {
                if (tree.nodes[i].parent == best.parent_idx && tree.nodes[i].token == best.token) {
                    dup_sib = true;
                    break;
                }
            }
            if (dup_sib) continue;

            const int32_t cur_idx = static_cast<int32_t>(tree.nodes.size());
            if (best.parent_idx >= 0 && static_cast<size_t>(best.parent_idx) < kMaxTreeNodes) {
                if (++child_count[static_cast<size_t>(best.parent_idx)] > 1u) has_branch = true;
            }
            tree.nodes.push_back(TreeNode{best.token, best.parent_idx, best.step + 1u, 0u});
            tree.q_rows.push_back(std::move(best.q_row));

            if (tree.nodes.size() < max_nodes) {
                push_children(cur_idx, best.token, best.step + 1u, best.cum_prob, best.is_primary);
            }
        }

        tree.kind = has_branch ? TreeSplitKind::Priority : TreeSplitKind::Linear;
        compute_tree_masks(tree);
        return tree;
    }

    const bool split_d0 =
        cfg.tree_enabled && cap_drafts >= 2u && r0.p1 < cfg.tree_split_p && r0.p2 >= cfg.tree_min_p2 &&
        r0.id2 >= 0 && r0.id2 != r0.id1;

    if (split_d0) {
        tree.kind = TreeSplitKind::Depth0;
        // S=6 in-bucket (cap_drafts=5): 3 Branch-A + 2 Branch-B = 6 rows (stays in b=6!).
        // S=8 opt-in    (cap_drafts=7): 4 Branch-A + 3 Branch-B = 8 rows (b=8).
        const uint32_t a_cap        = std::min<uint32_t>(4u, (cap_drafts + 1u) / 2u);
        const uint32_t branch_a_max = std::min<uint32_t>({a_cap, eff_steps, cap_drafts - 1u});
        append_branch(r0.id1, 0, 0u, branch_a_max);
        const uint32_t rem          = cap_drafts > tree.num_drafts() ? (cap_drafts - tree.num_drafts()) : 0u;
        const uint32_t branch_b_max = std::min<uint32_t>({3u, eff_steps, rem});
        append_branch(r0.id2, 0, 0u, branch_b_max);
        compute_tree_masks(tree);
        return tree;
    }

    // Depth-0 confident: check depth-1 split when room allows.
    if (cfg.tree_enabled && cap_drafts >= 3u && eff_steps >= 2u && !(eos_token >= 0 && r0.id1 == eos_token)) {
        const int32_t* ids1   = cand_ids + static_cast<size_t>(k_in);
        const float*   unary1 = unary_logits + static_cast<size_t>(k_in);
        detail::score_markov_row(tables, ids1, unary1, k_in, r0.id1, dot_fn, score.data());
        const detail::Top2Softmax r1 = detail::compute_top2_softmax(ids1, score.data(), k_in, tables);
        tree.d1_p1 = r1.p1;
        tree.d1_p2 = r1.p2;
        if (r1.valid && r1.id1 >= 0 && r1.p1 < cfg.tree_split_p && r1.p2 >= cfg.tree_min_p2 &&
            r1.id2 >= 0 && r1.id2 != r1.id1) {
            tree.kind = TreeSplitKind::Depth1;
            // Shared depth-1 node 1.
            tree.nodes.push_back(TreeNode{r0.id1, 0, 1u, 0u});
            spec::SparseDist q1;
            if (greedy) {
                q1.ids.push_back(r0.id1);
                q1.probs.push_back(1.0);
            }
            tree.q_rows.push_back(std::move(q1));
            // S=6 in-bucket (cap_drafts=5): 1 shared + 2 Branch-A + 2 Branch-B = 6 rows (stays in b=6!).
            // S=8 opt-in    (cap_drafts=7): 1 shared + 3 Branch-A + 3 Branch-B = 8 rows (b=8).
            const uint32_t avail_after_1 = cap_drafts - 1u;
            const uint32_t a_cap         = std::min<uint32_t>(3u, (avail_after_1 + 1u) / 2u);
            const uint32_t branch_a_max  = std::min<uint32_t>({a_cap, eff_steps - 1u, avail_after_1 - 1u});
            append_branch(r1.id1, 1, 1u, branch_a_max);
            const uint32_t rem          = cap_drafts > tree.num_drafts() ? (cap_drafts - tree.num_drafts()) : 0u;
            const uint32_t branch_b_max = std::min<uint32_t>({3u, eff_steps - 1u, rem});
            append_branch(r1.id2, 1, 1u, branch_b_max);
            compute_tree_masks(tree);
            return tree;
        }
    }

    // High confidence at both depth 0 and depth 1: emit linear chain (stays in b=6).
    tree.kind = TreeSplitKind::Linear;
    WalkPolicy lin_cfg = cfg;
    lin_cfg.conf_gate = false;
    const uint32_t lin_steps = std::min({eff_steps, max_draft_nodes, cfg.block_size});
    const MarkovWalkResult walk =
        sample_markov_walk_candidates(lin_cfg, tables, cand_ids, unary_logits, k_in, lin_steps, anchor_token, shape,
                                      key, base_pos, {}, eos_token);
    for (size_t i = 0u; i < walk.tokens.size(); ++i) {
        tree.nodes.push_back(TreeNode{walk.tokens[i], static_cast<int32_t>(i), static_cast<uint32_t>(i + 1u), 0u});
        tree.q_rows.push_back(i < walk.q_rows.size() ? walk.q_rows[i] : spec::SparseDist{});
    }
    compute_tree_masks(tree);
    return tree;
}

}  // namespace banz::core::drafts
