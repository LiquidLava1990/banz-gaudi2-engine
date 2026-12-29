#pragma once
// The full row host sampler (lever row_sampler, host side): one row of BF16 logits with the request settings, the
// penalties of the tokens a chat wrote, a vocabulary mask, an FP8 logit scale and the step seed gives the token, its
// probability and log probability; the sampled verify block keeps a draft while the row before drew it. The card
// rows of row_sampler.hpp are equal to this sampler on the rows they take. Settings the card kernel 10 words carry
// are sanitized here as there.
#include "banz/core/sampling/logit_softcap.hpp"
#include "banz/core/sampling/row_sampler.hpp"

#include <immintrin.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace banz::rows {

struct VocabBitmaskPayload {
    std::string           mode;
    uint32_t              active_cols = 0u;
    uint32_t              mask_words  = 0u;
    bool                  mask_tail   = true;
    std::vector<uint32_t> words;

    bool valid(uint32_t vocab_size) const noexcept {
        if (words.empty() || active_cols == 0u || active_cols > vocab_size) return false;
        const uint32_t need = (active_cols + 31u) / 32u;
        return words.size() >= need;
    }

    bool is_allowed(uint32_t tok) const noexcept {
        if (tok >= active_cols) return !mask_tail;
        const uint32_t wi = tok >> 5;
        if (wi >= words.size()) return !mask_tail;
        return ((words[wi] >> (tok & 31u)) & 1u) != 0u;
    }

    bool is_all_allowed(uint32_t vocab_size) const noexcept {
        if (mode == "all_allowed") return true;
        if (active_cols < vocab_size && mask_tail) return false;
        const uint32_t check_cols = std::min(active_cols, vocab_size);
        const uint32_t full_words = check_cols >> 5;
        if (words.size() < ((check_cols + 31u) >> 5)) return false;
        for (uint32_t w = 0u; w < full_words; ++w) {
            if (words[w] != 0xFFFFFFFFu) return false;
        }
        const uint32_t rem = check_cols & 31u;
        if (rem != 0u) {
            const uint32_t mask = (1u << rem) - 1u;
            if ((words[full_words] & mask) != mask) return false;
        }
        return true;
    }
};

struct SamplingParams {
    float    temperature  = 0.0f;  // <= 0 -> deterministic greedy
    int32_t  top_k        = 0;     // <= 0 or >= V -> disabled
    float    top_p        = 1.0f;  // (0, 1) enables nucleus; else disabled
    float    min_p        = 0.0f;  // > 0 enables min-p (clamped <= 1.0f); else disabled
    float    rep_penalty  = 1.0f;  // 1.0f -> disabled; CTRL penalty
    float    pres_penalty = 0.0f;  // 0.0f -> disabled
    float    freq_penalty = 0.0f;  // 0.0f -> disabled
    uint64_t seed         = 0ULL;  // 64-bit Philox step seed
    bool     has_seed     = false; // true when caller supplied explicit seed
    bool     seed_explicit = false; // the client chose the seed: draws use the host algorithm on every route
    float    final_softcap = 0.0f;  // > 0: cap x tanh(x / cap) on each scaled logit before penalties (logit_softcap.hpp)

    void sanitize() noexcept {
        if (!std::isfinite(temperature) || temperature < 0.0f) temperature = 0.0f;
        if (top_k < 0) top_k = 0;
        if (!std::isfinite(top_p) || top_p <= 0.0f || top_p > 1.0f) top_p = 1.0f;
        if (!std::isfinite(min_p) || min_p < 0.0f) min_p = 0.0f;
        if (min_p > 1.0f) min_p = 1.0f;
        if (!std::isfinite(rep_penalty) || rep_penalty <= 0.0f) rep_penalty = 1.0f;
        if (!std::isfinite(pres_penalty)) pres_penalty = 0.0f;
        if (!std::isfinite(freq_penalty)) freq_penalty = 0.0f;
    }

    bool do_sample() const noexcept {
        return std::isfinite(temperature) && temperature > 0.0f;
    }

    float inv_temp() const noexcept {
        return do_sample() ? (1.0f / temperature) : 0.0f;
    }

    bool has_penalties() const noexcept {
        return (std::fabs(rep_penalty - 1.0f) > 1e-6f) ||
               (std::fabs(pres_penalty) > 1e-6f) ||
               (std::fabs(freq_penalty) > 1e-6f);
    }
};

struct HostSampleResult {
    int32_t tok       = -1;
    double  prob      = 1.0;
    double  logprob   = 0.0;
    bool    score_nan = false;
};

inline uint64_t splitmix64_hash(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

inline constexpr uint64_t kSamplerStepNonceMult = 0x9E3779B97F4A7C15ULL;

// Generates fresh per-request entropy seed when caller omits "seed" and temperature > 0 ([B-P2-1]).
inline uint64_t generate_unseeded_nonce() noexcept {
    static std::atomic<uint64_t> counter{1ULL};
    const uint64_t seq = counter.fetch_add(1ULL, std::memory_order_relaxed);
    const uint64_t clk = static_cast<uint64_t>(
        std::chrono::steady_clock::now().time_since_epoch().count());
    uint64_t rd_mix = 0ULL;
    try {
        std::random_device rd;
        rd_mix = (static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd());
    } catch (...) {
        rd_mix = 0xA0761D6478BD642FULL;
    }
    const uint64_t out = splitmix64_hash(clk ^ (seq * kSamplerStepNonceMult) ^ rd_mix);
    return (out != 0ULL) ? out : 1ULL;
}

// [A-P0-1] Safe copy of BF16 logits out of a shared DMA staging buffer BEFORE any subsequent
// `d2h(...)` call can overwrite bytes 0..3 (tokens 0 & 1).
inline void safe_copy_bf16_logits(const void* staging_ptr,
                                  uint32_t vocab_size,
                                  std::vector<uint16_t>& dst) {
    dst.resize(vocab_size);
    if (staging_ptr && vocab_size > 0u) {
        std::memcpy(dst.data(), staging_ptr, static_cast<size_t>(vocab_size) * sizeof(uint16_t));
    }
}

// Exact FP32 host sampler matching the 10-SRF TPC sampler contract (used on TP>1 gathered logits
// or when per-request vocab_bitmask / penalties / sampling run on host, and in CPU --selftest).
inline HostSampleResult host_sample_bf16_logits(const uint16_t* logits_bf16,
                                                uint32_t vocab_size,
                                                SamplingParams sp,
                                                const std::vector<int32_t>* token_counts = nullptr,
                                                const VocabBitmaskPayload* bitmask = nullptr,
                                                uint64_t step_nonce = 0ULL,
                                                float logit_scale = 1.0f) {
    HostSampleResult res{};
    if (!logits_bf16 || vocab_size == 0u) {
        res.score_nan = true;
        return res;
    }
    sp.sanitize();
    const bool use_pen = sp.has_penalties() && token_counts && token_counts->size() >= vocab_size;
    const bool use_bm  = bitmask && bitmask->valid(vocab_size);
    const bool use_cap = ::banz::core::softcap_on(sp.final_softcap);
    const float inv_cap = ::banz::core::softcap_inverse(sp.final_softcap);
    const float inv_t  = sp.inv_temp();
    const float neg_inf = -std::numeric_limits<float>::infinity();
    // [Fable Q2] Persistent thread-local scratch avoids ~1 MB+ heap malloc/free per token!
    struct HostSamplerScratch {
        std::vector<float>    z;
        std::vector<float>    w;
        std::vector<double>   bsum;
        std::vector<uint32_t> kept;
        std::vector<float>    vals;
        std::vector<uint32_t> next;
    };
    thread_local HostSamplerScratch tls{};
    auto& z = tls.z;
    if (z.size() < vocab_size) z.resize(vocab_size);
    float* __restrict zp = z.data();

    float z_max = neg_inf;
    int32_t best_id = -1;
    uint32_t finite_cnt = 0u;
    uint32_t pos_inf_cnt = 0u;
    int32_t first_pos_inf = -1;
    const int32_t* tc_ptr = use_pen ? token_counts->data() : nullptr;

    auto scan_scalar_lane = [&](uint32_t v) noexcept {
        if (use_bm && !bitmask->is_allowed(v)) {
            zp[v] = neg_inf;
            return;
        }
        float val = bf16_to_f32(logits_bf16[v]) * logit_scale;
        if (std::isnan(val)) {
            zp[v] = neg_inf;
            return; // sanitize mixed NaN to -Inf
        }
        if (use_cap && std::isfinite(val)) val = ::banz::core::softcap_fp32(val, sp.final_softcap, inv_cap);
        if (use_pen && std::isfinite(val)) {
            const int32_t c = tc_ptr[v];
            if (c > 0) {
                if (sp.rep_penalty != 1.0f) {
                    val = (val > 0.0f) ? (val / sp.rep_penalty) : (val * sp.rep_penalty);
                }
                val -= sp.pres_penalty;
                val -= sp.freq_penalty * static_cast<float>(c);
            }
        }
        if (inv_t > 0.0f && std::isfinite(val)) val *= inv_t;
        zp[v] = val;
        if (std::isinf(val) && val > 0.0f) {
            ++pos_inf_cnt;
            if (first_pos_inf < 0) first_pos_inf = static_cast<int32_t>(v);
        } else if (std::isfinite(val)) {
            ++finite_cnt;
            if (best_id < 0 || val > z_max || (val == z_max && static_cast<int32_t>(v) < best_id)) {
                z_max = val;
                best_id = static_cast<int32_t>(v);
            }
        }
    };

#if defined(__AVX512F__)
    if (!use_pen && !use_bm && !use_cap && std::isfinite(logit_scale) && vocab_size >= 16u) {
        const __m512 v_lsc = _mm512_set1_ps(logit_scale);
        const __m512 v_invt = _mm512_set1_ps(inv_t);
        const bool do_invt = (inv_t > 0.0f);
        const __m512i v_exp = _mm512_set1_epi32(0x7F800000);
        __m512 v_max = _mm512_set1_ps(neg_inf);
        bool any_vec_finite = false;
        uint32_t v = 0u;
        for (; v + 16u <= vocab_size; v += 16u) {
            const __m256i h = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(logits_bf16 + v));
            const __m512i raw_i = _mm512_slli_epi32(_mm512_cvtepu16_epi32(h), 16);
            const __mmask16 bad_in = _mm512_cmpeq_epi32_mask(_mm512_and_si512(raw_i, v_exp), v_exp);
            __m512 f = _mm512_mul_ps(_mm512_castsi512_ps(raw_i), v_lsc);
            if (do_invt) f = _mm512_mul_ps(f, v_invt);
            const __mmask16 bad_out = _mm512_cmpeq_epi32_mask(_mm512_and_si512(_mm512_castps_si512(f), v_exp), v_exp);
            if ((bad_in | bad_out) == 0u) {
                _mm512_storeu_ps(zp + v, f);
                v_max = _mm512_max_ps(v_max, f);
                finite_cnt += 16u;
                any_vec_finite = true;
            } else {
                for (uint32_t j = 0u; j < 16u; ++j) scan_scalar_lane(v + j);
            }
        }
        for (; v < vocab_size; ++v) scan_scalar_lane(v);
        if (any_vec_finite) {
            const float vm = _mm512_reduce_max_ps(v_max);
            if (best_id < 0 || vm >= z_max) {
                z_max = vm;
                const __m512 vzm = _mm512_set1_ps(z_max);
                uint32_t k = 0u;
                best_id = -1;
                for (; k + 16u <= vocab_size; k += 16u) {
                    const __mmask16 eq = _mm512_cmp_ps_mask(_mm512_loadu_ps(zp + k), vzm, _CMP_EQ_OQ);
                    if (eq != 0u) {
                        best_id = static_cast<int32_t>(k + static_cast<uint32_t>(__builtin_ctz(eq)));
                        break;
                    }
                }
                if (best_id < 0) {
                    for (; k < vocab_size; ++k) {
                        if (zp[k] == z_max) { best_id = static_cast<int32_t>(k); break; }
                    }
                }
            }
        }
    } else
#endif
    {
        for (uint32_t v = 0u; v < vocab_size; ++v) scan_scalar_lane(v);
    }

    if (pos_inf_cnt > 0u) {
        res.tok = first_pos_inf;
        res.prob = 1.0 / static_cast<double>(pos_inf_cnt);
        res.logprob = std::log(std::max(1e-30, res.prob));
        return res;
    }
    if (finite_cnt == 0u || best_id < 0) {
        res.tok = -1;
        res.prob = 0.0;
        res.logprob = -1e30;
        res.score_nan = true;
        return res;
    }

    // expf(-30.0f) = 9.36e-14; skipping far-tail logits avoids 248K slow exp() calls with < 2.4e-8 sum error.
    constexpr float kExpTailCutoff = -30.0f;
    // Upper bound on -log(-log(u)) for u clamped to [1e-15, 1.0 - 1e-15]: -log(-log(1-1e-15)) = 34.538776.
    constexpr double kGumbelUpperBound = 34.54;

    if (inv_t <= 0.0f) {
        // Greedy lowest-index tie-break (ignores top_k / top_p / min_p per ABI contract)
        double sum_exp = 0.0;
        const float exp_thr = z_max + kExpTailCutoff;
        for (uint32_t v = 0u; v < vocab_size; ++v) {
            const float zv = zp[v];
            if (zv >= exp_thr) sum_exp += static_cast<double>(std::exp(zv - z_max));
        }
        res.tok = best_id;
        res.prob = (sum_exp > 0.0) ? (1.0 / sum_exp) : 1.0;
        res.logprob = std::log(std::max(1e-30, res.prob));
        return res;
    }

    const uint64_t base_key = sp.seed ^ (step_nonce * kSamplerStepNonceMult);
    auto gumbel_noise = [&](uint32_t v) noexcept -> double {
        const uint64_t h = splitmix64_hash(base_key ^ (static_cast<uint64_t>(v) + 1ULL));
        const double u = (static_cast<double>((h >> 11) | 1ULL)) * (1.0 / 9007199254740992.0);
        return -std::log(-std::log(std::clamp(u, 1e-15, 1.0 - 1e-15)));
    };

    // [Fable Q2 Turbo] Branchless IEEE-754 exp(dx) for dx <= 0.0f (< 3e-7 rel err near 0, ~2e-6 near -30).
    // Uses 2^(dx * log2e) = 2^k * exp(r), k = trunc(y - 0.5f) (valid for all y <= 0, zero floorf call!),
    // |r| <= 0.5 * ln(2) = 0.346574, degree-6 Taylor Horner -> GCC -O2 -march=native auto-vectorizes!
    auto fast_exp_neg_f32 = [](float dx) noexcept -> float {
        if (!(dx >= -30.0f)) return 0.0f;
        const float dxc = (dx > 0.0f) ? 0.0f : dx;
        constexpr float kLog2E = 1.4426950408889634f;
        constexpr float kLn2   = 0.6931471805599453f;
        const float y = dxc * kLog2E;
        const int32_t k = static_cast<int32_t>(y - 0.5f);
        const float r = (y - static_cast<float>(k)) * kLn2;
        const float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f +
                        r * (0.041666668f + r * (0.008333334f + r * 0.0013888889f)))));
        const uint32_t bits = static_cast<uint32_t>(k + 127) << 23u;
        float pow2 = 0.0f;
        std::memcpy(&pow2, &bits, sizeof(pow2));
        return p * pow2;
    };

    // [Fable Q2 Turbo] Fast path A: no top_k and no top_p (common temp=1.0, top_p=1.0 default
    // plus pure min_p). Replaces 248K expensive double `-log(-log(u))` Gumbel calls (and glibc
    // scalar `expf` PLT calls) with ONE deterministic seeded SplitMix64 uniform `u` in (0, 1) +
    // auto-vectorized branchless `fast_exp_neg_f32(zv - z_max)` + exact `u * sum_w` CDF walk.
    // Both serial K=0 and `evaluate_sampled_verify_block` call this function -> 100% bit-exact verify!
    const bool need_min_p = (sp.min_p > 0.0f);
    const bool need_top_k = (sp.top_k > 0 && static_cast<uint32_t>(sp.top_k) < finite_cnt);
    const bool need_top_p = (sp.top_p > 0.0f && sp.top_p < 1.0f && finite_cnt > 1u);
    if (!need_top_k && !need_top_p) {
        const uint64_t h_u = splitmix64_hash(base_key ^ 0xBF58476D1CE4E5B9ULL);
        const double u = (static_cast<double>(h_u >> 11) + 0.5) * (1.0 / 9007199254740992.0);
        const float mp_thr = need_min_p ? (z_max + std::log(std::min(sp.min_p, 1.0f))) : neg_inf;
        const float cut_z  = need_min_p ? std::max(mp_thr, z_max + kExpTailCutoff)
                                        : (z_max + kExpTailCutoff);
        auto& wv = tls.w;
        if (wv.size() < vocab_size) wv.resize(vocab_size);
        float* __restrict wp = wv.data();
        constexpr uint32_t kCdfBlk = 256u;
        const uint32_t n_blks = (vocab_size + kCdfBlk - 1u) / kCdfBlk;
        auto& bsum = tls.bsum;
        if (bsum.size() < n_blks) bsum.resize(n_blks);
        double* __restrict bp = bsum.data();
        double sum_w = 0.0;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
        const __m512 v_zm   = _mm512_set1_ps(z_max);
        const __m512 v_cutz = _mm512_set1_ps(cut_z);
        const __m512 v_m30  = _mm512_set1_ps(-30.0f);
        const __m512 v_zero = _mm512_setzero_ps();
        const __m512 v_l2e  = _mm512_set1_ps(1.4426950408889634f);
        const __m512 v_ln2  = _mm512_set1_ps(0.6931471805599453f);
        const __m512 v_half = _mm512_set1_ps(0.5f);
        const __m512 v_one  = _mm512_set1_ps(1.0f);
        const __m512 v_c3   = _mm512_set1_ps(0.16666667f);
        const __m512 v_c4   = _mm512_set1_ps(0.041666668f);
        const __m512 v_c5   = _mm512_set1_ps(0.008333334f);
        const __m512 v_c6   = _mm512_set1_ps(0.0013888889f);
        const __m512i v_127 = _mm512_set1_epi32(127);
        for (uint32_t bi = 0u; bi < n_blks; ++bi) {
            const uint32_t v0 = bi * kCdfBlk;
            const uint32_t v1 = std::min(vocab_size, v0 + kCdfBlk);
            __m512d s0 = _mm512_setzero_pd();
            __m512d s1 = _mm512_setzero_pd();
            uint32_t v = v0;
            for (; v + 16u <= v1; v += 16u) {
                const __m512 zv = _mm512_loadu_ps(zp + v);
                const __mmask16 mk = _mm512_cmp_ps_mask(zv, v_cutz, _CMP_GE_OQ);
                if (mk == 0u) {
                    _mm512_storeu_ps(wp + v, v_zero);
                    continue;
                }
                const __m512 dx  = _mm512_sub_ps(zv, v_zm);
                const __m512 dxc = _mm512_min_ps(v_zero, _mm512_max_ps(dx, v_m30));
                const __m512 y   = _mm512_mul_ps(dxc, v_l2e);
                const __m512i kv = _mm512_cvttps_epi32(_mm512_sub_ps(y, v_half));
                const __m512 rr  = _mm512_mul_ps(_mm512_sub_ps(y, _mm512_cvtepi32_ps(kv)), v_ln2);
                __m512 p = _mm512_fmadd_ps(rr, v_c6, v_c5);
                p = _mm512_fmadd_ps(rr, p, v_c4);
                p = _mm512_fmadd_ps(rr, p, v_c3);
                p = _mm512_fmadd_ps(rr, p, v_half);
                p = _mm512_fmadd_ps(rr, p, v_one);
                p = _mm512_fmadd_ps(rr, p, v_one);
                const __m512 pw  = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_add_epi32(kv, v_127), 23));
                const __m512 ww  = _mm512_maskz_mul_ps(mk, p, pw);
                _mm512_storeu_ps(wp + v, ww);
                s0 = _mm512_add_pd(s0, _mm512_cvtps_pd(_mm512_castps512_ps256(ww)));
                s1 = _mm512_add_pd(s1, _mm512_cvtps_pd(_mm512_extractf32x8_ps(ww, 1)));
            }
            double bs = _mm512_reduce_add_pd(_mm512_add_pd(s0, s1));
            for (; v < v1; ++v) {
                const float zv = zp[v];
                const float wi = (zv >= cut_z) ? fast_exp_neg_f32(zv - z_max) : 0.0f;
                wp[v] = wi;
                bs += static_cast<double>(wi);
            }
            bp[bi] = bs;
            sum_w += bs;
        }
#else
        for (uint32_t bi = 0u; bi < n_blks; ++bi) {
            const uint32_t v0 = bi * kCdfBlk;
            const uint32_t v1 = std::min(vocab_size, v0 + kCdfBlk);
            double bs = 0.0;
            for (uint32_t v = v0; v < v1; ++v) {
                const float zv = zp[v];
                const float wi = (zv >= cut_z) ? fast_exp_neg_f32(zv - z_max) : 0.0f;
                wp[v] = wi;
                bs += static_cast<double>(wi);
            }
            bp[bi] = bs;
            sum_w += bs;
        }
#endif
        if (!(sum_w > 0.0)) {
            res.tok = best_id;
            res.prob = 1.0;
            res.logprob = 0.0;
            return res;
        }
        const double target = u * sum_w;
        double acc = 0.0;
        uint32_t hit_blk = n_blks - 1u;
        uint32_t last_nz_blk = 0u;
        for (uint32_t bi = 0u; bi < n_blks; ++bi) {
            const double bs = bp[bi];
            if (bs > 0.0) {
                last_nz_blk = bi;
                if (acc + bs >= target) {
                    hit_blk = bi;
                    break;
                }
                acc += bs;
            }
            if (bi + 1u == n_blks) hit_blk = last_nz_blk;
        }
        const uint32_t v0 = hit_blk * kCdfBlk;
        const uint32_t v1 = std::min(vocab_size, v0 + kCdfBlk);
        uint32_t pick = static_cast<uint32_t>(best_id);
        for (uint32_t v = v0; v < v1; ++v) {
            const float wi = wp[v];
            if (wi > 0.0f) {
                pick = v;
                acc += static_cast<double>(wi);
                if (acc >= target) break;
            }
        }
        const double p = static_cast<double>(wp[pick]) / sum_w;
        res.tok = static_cast<int32_t>(pick);
        res.prob = std::clamp(p, 0.0, 1.0);
        res.logprob = std::log(std::max(1e-30, res.prob));
        res.score_nan = !std::isfinite(p);
        return res;
    }

    // 1) min_p cutoff (reuses thread_local `kept`)
    const float min_p_thr = need_min_p ? (z_max + std::log(std::min(sp.min_p, 1.0f))) : neg_inf;
    auto& kept = tls.kept;
    kept.clear();
    if (kept.capacity() < std::min<uint32_t>(vocab_size, 4096u)) {
        kept.reserve(std::min<uint32_t>(vocab_size, 4096u));
    }
    for (uint32_t v = 0u; v < vocab_size; ++v) {
        const float zv = zp[v];
        if (zv > neg_inf && zv >= min_p_thr) kept.push_back(v);
    }
    if (kept.empty()) kept.push_back(static_cast<uint32_t>(best_id));

    // 2) top_k cutoff (symmetric on exact ties at tau_k, reuses thread_local `vals`/`next`)
    if (sp.top_k > 0 && static_cast<size_t>(sp.top_k) < kept.size()) {
        auto& vals = tls.vals;
        vals.clear();
        vals.reserve(kept.size());
        for (uint32_t v : kept) vals.push_back(zp[v]);
        const size_t kth = static_cast<size_t>(sp.top_k - 1);
        std::nth_element(vals.begin(), vals.begin() + static_cast<std::ptrdiff_t>(kth),
                         vals.end(), std::greater<float>());
        const float tau_k = vals[kth];
        auto& next = tls.next;
        next.clear();
        next.reserve(kept.size());
        for (uint32_t v : kept) {
            if (zp[v] >= tau_k) next.push_back(v);
        }
        if (!next.empty()) kept.swap(next);
    }

    // 3) top_p nucleus cutoff via progressive `std::nth_element` partial selection (avoids full O(V log V) sort!)
    if (sp.top_p > 0.0f && sp.top_p < 1.0f && kept.size() > 1u) {
        const float exp_thr = z_max + kExpTailCutoff;
        double total = 0.0;
        for (uint32_t v : kept) {
            const float zv = zp[v];
            if (zv >= exp_thr) total += static_cast<double>(std::exp(zv - z_max));
        }
        const double target = static_cast<double>(sp.top_p) * total;
        auto cmp_desc = [&](uint32_t a, uint32_t b) noexcept {
            if (zp[a] != zp[b]) return zp[a] > zp[b];
            return a < b;
        };
        size_t sorted_end = 0u;
        size_t probe = std::min<size_t>(kept.size(), 1024u);
        double cum = 0.0;
        size_t cut = 0u;
        bool found = false;
        while (sorted_end < kept.size()) {
            const size_t hi = std::min<size_t>(kept.size(), probe);
            if (hi < kept.size()) {
                std::nth_element(kept.begin() + static_cast<std::ptrdiff_t>(sorted_end),
                                 kept.begin() + static_cast<std::ptrdiff_t>(hi),
                                 kept.end(), cmp_desc);
            }
            std::sort(kept.begin() + static_cast<std::ptrdiff_t>(sorted_end),
                      kept.begin() + static_cast<std::ptrdiff_t>(hi), cmp_desc);
            for (size_t i = sorted_end; i < hi; ++i) {
                const float zv = zp[kept[i]];
                if (zv >= exp_thr) cum += static_cast<double>(std::exp(zv - z_max));
                cut = i + 1u;
                if (cum >= target) {
                    found = true;
                    break;
                }
            }
            sorted_end = hi;
            if (found) break;
            probe = (hi <= kept.size() / 4u) ? (hi * 4u) : kept.size();
        }
        // Keep exact ties at the nucleus boundary (even if any equal logit sits past `sorted_end`).
        const float tau_p = zp[kept[cut - 1u]];
        while (cut < sorted_end && zp[kept[cut]] >= tau_p) ++cut;
        if (cut == sorted_end && sorted_end < kept.size()) {
            for (size_t j = sorted_end; j < kept.size(); ++j) {
                if (zp[kept[j]] >= tau_p) {
                    kept[cut++] = kept[j];
                }
            }
        }
        kept.resize(cut);
    }

    // 4) Softmax normalization (float expf) over kept tokens + exact pruned Gumbel-Max draw
    // Unified step-nonce multiplier matching `make_sampler_10srf_params` ([B-P2-1]).
    const float exp_thr = z_max + kExpTailCutoff;
    double sum_exp = 0.0;
    uint32_t seed_tok = kept[0];
    if (zp[static_cast<uint32_t>(best_id)] >= zp[seed_tok]) {
        for (uint32_t v : kept) {
            if (v == static_cast<uint32_t>(best_id)) { seed_tok = v; break; }
        }
    }
    int32_t chosen = static_cast<int32_t>(seed_tok);
    double best_gumbel = static_cast<double>(zp[seed_tok]) + gumbel_noise(seed_tok);
    for (uint32_t v : kept) {
        const float zv = zp[v];
        if (zv >= exp_thr) sum_exp += static_cast<double>(std::exp(zv - z_max));
        if (v == seed_tok) continue;
        if (static_cast<double>(zv) + kGumbelUpperBound < best_gumbel) continue;
        const double g = static_cast<double>(zv) + gumbel_noise(v);
        if (g > best_gumbel || (g == best_gumbel && static_cast<int32_t>(v) < chosen)) {
            best_gumbel = g;
            chosen = static_cast<int32_t>(v);
        }
    }
    const float dz_c = zp[static_cast<uint32_t>(chosen)] - z_max;
    const double p = (sum_exp > 0.0) ? (static_cast<double>(std::exp(dz_c)) / sum_exp) : 1.0;
    res.tok = chosen;
    res.prob = std::clamp(p, 0.0, 1.0);
    res.logprob = std::log(std::max(1e-30, res.prob));
    return res;
}

// [Fable Q1 / #2] Exact sampling-compatible speculative verify acceptance.
// Samples each verify row r = 0..vblk-1 deterministically with (sp.seed, step_nonce_base + r)
// and updates `token_counts` row-by-row on accepted drafts (rolling back temporary increments
// before returning, because the caller's emit loop increments counts for every emitted token).
// Accepts draft `blk[r + 1]` iff `sampled == blk[r + 1]`, stopping on first mismatch / EOS / NaN.
// Every emitted token has the EXACT target marginal distribution and matches serial K=0 seeded
// sampling token-for-token!
inline constexpr uint32_t kMaxVerifyBlock = 16u;

struct SampledVerifyResult {
    uint32_t                                        accept_cnt = 1u; // in [1..vblk]; accepted drafts = accept_cnt - 1
    std::array<HostSampleResult, kMaxVerifyBlock>   row_sr{};        // valid for [0..accept_cnt-1]; bonus = row_sr[accept_cnt-1]
};

inline SampledVerifyResult evaluate_sampled_verify_block(
    const int32_t* blk,
    uint32_t vblk,
    const uint16_t* logits_bf16,
    uint32_t vocab_size,
    const SamplingParams& sp,
    std::vector<int32_t>* token_counts,
    uint64_t step_nonce_base,
    const float* row_logit_scales = nullptr,
    const std::function<bool(int32_t)>& is_eos_fn = {}) {
    SampledVerifyResult out{};
    const uint32_t n = std::max(1u, std::min(kMaxVerifyBlock, vblk));
    const bool track_pen = sp.has_penalties() && token_counts && token_counts->size() >= vocab_size;
    std::array<uint32_t, kMaxVerifyBlock> touched{};
    uint32_t n_touched = 0u;
    uint32_t acc = 1u;
    for (uint32_t r = 0u; r < n; ++r) {
        const float sc = row_logit_scales ? row_logit_scales[r] : 1.0f;
        const HostSampleResult sr = host_sample_bf16_logits(
            logits_bf16 + size_t(r) * size_t(vocab_size), vocab_size, sp,
            track_pen ? token_counts : nullptr, nullptr, step_nonce_base + uint64_t(r), sc);
        out.row_sr[r] = sr;
        const bool is_eos = is_eos_fn ? is_eos_fn(sr.tok) : false;
        if (r + 1u < n && !sr.score_nan && sr.tok >= 0 && !is_eos && sr.tok == blk[r + 1u]) {
            if (track_pen && static_cast<uint32_t>(sr.tok) < vocab_size) {
                ++(*token_counts)[static_cast<uint32_t>(sr.tok)];
                touched[n_touched++] = static_cast<uint32_t>(sr.tok);
            }
            ++acc;
        } else {
            break;
        }
    }
    for (uint32_t i = 0u; i < n_touched; ++i) {
        --(*token_counts)[touched[i]];
    }
    out.accept_cnt = acc;
    return out;
}

}  // namespace banz::rows
