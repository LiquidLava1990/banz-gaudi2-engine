// SPDX-License-Identifier: Apache-2.0
#pragma once
// Tight bucket plan: routed picks collected per expert, packed at tight heights, rows scattered.

#if defined(__x86_64__)
#include <immintrin.h>
#endif

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "banz/core/experts/slot_rows.hpp"

namespace banz::core::experts {

inline constexpr uint32_t kTightMBucketCount = 7u;
inline constexpr uint32_t kTightMBuckets[kTightMBucketCount] = {4u, 8u, 16u, 32u, 64u, 128u, 256u};
inline constexpr uint32_t kTightMMaxBucket   = 256u;
inline constexpr uint8_t  kTightMAllMask     = static_cast<uint8_t>((1u << kTightMBucketCount) - 1u);
inline constexpr uint8_t  kTightMNoM4Mask    = static_cast<uint8_t>(kTightMAllMask & ~uint8_t(1u));

inline constexpr int tight_m_bucket_idx(uint32_t m_rows) noexcept {
    if (m_rows >= 4u && m_rows <= 256u && (m_rows & (m_rows - 1u)) == 0u) {
#if defined(__GNUC__) || defined(__clang__)
        return static_cast<int>(__builtin_ctz(m_rows)) - 2;
#else
        switch (m_rows) {
        case 4u:   return 0;
        case 8u:   return 1;
        case 16u:  return 2;
        case 32u:  return 3;
        case 64u:  return 4;
        case 128u: return 5;
        case 256u: return 6;
        default:   return -1;
        }
#endif
    }
    return -1;
}

inline constexpr uint32_t tight_m_bucket_for(uint32_t cnt) noexcept {
    if (cnt <= 8u)   return 8u;
    if (cnt <= 16u)  return 16u;
    if (cnt <= 32u)  return 32u;
    if (cnt <= 64u)  return 64u;
    if (cnt <= 128u) return 128u;
    return 256u;
}

inline constexpr uint32_t tight_m_bucket_for_small(uint32_t cnt, bool allow_m4) noexcept {
    if (allow_m4 && cnt <= 4u) return 4u;
    return tight_m_bucket_for(cnt);
}

inline constexpr uint32_t tight_m_max_bucket_for_mask(uint8_t avail_mask) noexcept {
    for (int b = static_cast<int>(kTightMBucketCount) - 1; b >= 0; --b) {
        if ((avail_mask & static_cast<uint8_t>(1u << b)) != 0u) return kTightMBuckets[b];
    }
    return 0u;
}

inline constexpr uint32_t tight_m_bucket_for_mask(uint32_t cnt, uint8_t avail_mask) noexcept {
    uint32_t last = 0u;
    for (uint32_t b = 0u; b < kTightMBucketCount; ++b) {
        if ((avail_mask & static_cast<uint8_t>(1u << b)) == 0u) continue;
        last = kTightMBuckets[b];
        if (cnt <= last) return last;
    }
    return last;
}

struct TightMRoutedItem {
    uint32_t tk         = 0u;
    int32_t  tok        = -1;
    float    w          = 0.0f;
    uint32_t local_slot = 0u;
};

// The tight bucket plan is the core slot plan (slot_plan.hpp) under the tight rule below.
using TightMChunk       = SlotChunk;
using TightMExpertGroup = SlotRun;
using TightMPackPlan    = SlotPlan;

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx512f")))
inline uint32_t collect_tight_m_routed_avx512(const int32_t* topk_ids,
                                              const float* topk_w,
                                              uint32_t eff_rows,
                                              uint32_t top_k,
                                              uint32_t rank,
                                              uint32_t w_mask,
                                              uint32_t w_shift,
                                              uint32_t n_local,
                                              uint32_t* tm_cnt_p,
                                              TightMRoutedItem* dst) noexcept {
    const uint32_t total      = eff_rows * top_k;
    const uint64_t max_eid64  = static_cast<uint64_t>(n_local) << w_shift;
    const bool     use_u32rng = (max_eid64 <= 0xFFFFFFFFULL);
    const __m512i  v_max_eid  = _mm512_set1_epi32(static_cast<int32_t>(use_u32rng ? static_cast<uint32_t>(max_eid64) : 0u));
    const __m512i  v_neg1     = _mm512_set1_epi32(-1);
    const __m512i  v_wmask    = _mm512_set1_epi32(static_cast<int32_t>(w_mask));
    const __m512i  v_rank     = _mm512_set1_epi32(static_cast<int32_t>(rank));
    const __m512i  v_nloc     = _mm512_set1_epi32(static_cast<int32_t>(n_local));
    const __m128i  v_shift    = _mm_cvtsi32_si128(static_cast<int32_t>(w_shift));
    const bool     tk_is_6    = (top_k == 6u && total <= 0x7FFFFFFDu);
    const bool     tk_pow2    = (top_k > 0u) && ((top_k & (top_k - 1u)) == 0u);
    const uint32_t tk_shift   = tk_pow2 ? static_cast<uint32_t>(__builtin_ctz(top_k)) : 0u;
    uint32_t       n_out      = 0u;
    uint32_t       tk         = 0u;
    uint32_t       cur_tok    = 0u;
    uint32_t       next_tok   = top_k;

    auto emit_one = [&](uint32_t idx, uint32_t l) noexcept {
        uint32_t tok = 0u;
        if (tk_is_6) {
            // Exact branchless division by 6 for all idx <= 2,147,483,645 (`ceil(2^32 / 6) = 0x2AAAAAAB`).
            tok = static_cast<uint32_t>((static_cast<uint64_t>(idx) * 0x2AAAAAABULL) >> 32u);
        } else if (tk_pow2) {
            tok = idx >> tk_shift;
        } else {
            while (idx >= next_tok) {
                ++cur_tok;
                next_tok += top_k;
            }
            tok = cur_tok;
        }
        ++tm_cnt_p[l];
        dst[n_out++] = TightMRoutedItem{idx, static_cast<int32_t>(tok), topk_w[idx], l};
    };

    if (tk_is_6 && use_u32rng) {
        for (; tk + 16u <= total; tk += 16u) {
            const __m512i   v_eid  = _mm512_loadu_si512(reinterpret_cast<const void*>(topk_ids + tk));
            const __mmask16 m_rng  = _mm512_cmplt_epu32_mask(v_eid, v_max_eid);
            const __mmask16 m_rank = _mm512_cmpeq_epi32_mask(_mm512_and_si512(v_eid, v_wmask), v_rank);
            uint32_t        mask   = static_cast<uint32_t>(m_rng & m_rank);
            if (mask == 0u) continue;
            do {
                const uint32_t lane = static_cast<uint32_t>(__builtin_ctz(mask));
                mask &= (mask - 1u);
                const uint32_t idx = tk + lane;
                const uint32_t l   = static_cast<uint32_t>(topk_ids[idx]) >> w_shift;
                const uint32_t tok = static_cast<uint32_t>((static_cast<uint64_t>(idx) * 0x2AAAAAABULL) >> 32u);
                ++tm_cnt_p[l];
                dst[n_out++] = TightMRoutedItem{idx, static_cast<int32_t>(tok), topk_w[idx], l};
            } while (mask != 0u);
        }
    } else {
        for (; tk + 16u <= total; tk += 16u) {
            const __m512i   v_eid    = _mm512_loadu_si512(reinterpret_cast<const void*>(topk_ids + tk));
            const __mmask16 m_nonneg = _mm512_cmpgt_epi32_mask(v_eid, v_neg1);
            const __mmask16 m_rank   = _mm512_cmpeq_epi32_mask(_mm512_and_si512(v_eid, v_wmask), v_rank);
            const __m512i   v_loc    = _mm512_srl_epi32(v_eid, v_shift);
            const __mmask16 m_loc    = _mm512_cmpgt_epi32_mask(v_nloc, v_loc);
            uint32_t        mask     = static_cast<uint32_t>(m_nonneg & m_rank & m_loc);
            if (mask == 0u) continue;
            do {
                const uint32_t lane = static_cast<uint32_t>(__builtin_ctz(mask));
                mask &= (mask - 1u);
                const uint32_t idx = tk + lane;
                const uint32_t l   = static_cast<uint32_t>(topk_ids[idx]) >> w_shift;
                emit_one(idx, l);
            } while (mask != 0u);
        }
    }
    for (; tk < total; ++tk) {
        const int32_t eid = topk_ids[tk];
        if (eid < 0) continue;
        const uint32_t ueid = static_cast<uint32_t>(eid);
        if ((ueid & w_mask) != rank) continue;
        const uint32_t l = ueid >> w_shift;
        if (l >= n_local) continue;
        emit_one(tk, l);
    }
    return n_out;
}

__attribute__((target("avx2")))
inline uint32_t collect_tight_m_routed_avx2(const int32_t* topk_ids,
                                            const float* topk_w,
                                            uint32_t eff_rows,
                                            uint32_t top_k,
                                            uint32_t rank,
                                            uint32_t w_mask,
                                            uint32_t w_shift,
                                            uint32_t n_local,
                                            uint32_t* tm_cnt_p,
                                            TightMRoutedItem* dst) noexcept {
    const uint32_t total    = eff_rows * top_k;
    const __m256i  v_wmask  = _mm256_set1_epi32(static_cast<int32_t>(w_mask));
    const __m256i  v_rank   = _mm256_set1_epi32(static_cast<int32_t>(rank));
    const __m256i  v_nloc   = _mm256_set1_epi32(static_cast<int32_t>(n_local));
    const __m128i  v_shift  = _mm_cvtsi32_si128(static_cast<int32_t>(w_shift));
    const bool     tk_is_6  = (top_k == 6u && total <= 0x7FFFFFFDu);
    const bool     tk_pow2  = (top_k > 0u) && ((top_k & (top_k - 1u)) == 0u);
    const uint32_t tk_shift = tk_pow2 ? static_cast<uint32_t>(__builtin_ctz(top_k)) : 0u;
    uint32_t       n_out    = 0u;
    uint32_t       tk       = 0u;
    uint32_t       cur_tok  = 0u;
    uint32_t       next_tok = top_k;

    auto emit_one = [&](uint32_t idx, uint32_t l) noexcept {
        uint32_t tok = 0u;
        if (tk_is_6) {
            tok = static_cast<uint32_t>((static_cast<uint64_t>(idx) * 0x2AAAAAABULL) >> 32u);
        } else if (tk_pow2) {
            tok = idx >> tk_shift;
        } else {
            while (idx >= next_tok) {
                ++cur_tok;
                next_tok += top_k;
            }
            tok = cur_tok;
        }
        ++tm_cnt_p[l];
        dst[n_out++] = TightMRoutedItem{idx, static_cast<int32_t>(tok), topk_w[idx], l};
    };

    const __m256i v_neg1 = _mm256_set1_epi32(-1);
    if (tk_is_6) {
        for (; tk + 8u <= total; tk += 8u) {
            const __m256i v_eid    = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(topk_ids + tk));
            const __m256i v_nonneg = _mm256_cmpgt_epi32(v_eid, v_neg1);
            const __m256i v_rem    = _mm256_and_si256(v_eid, v_wmask);
            const __m256i v_rankok = _mm256_cmpeq_epi32(v_rem, v_rank);
            const __m256i v_loc    = _mm256_srl_epi32(v_eid, v_shift);
            const __m256i v_locok  = _mm256_cmpgt_epi32(v_nloc, v_loc);
            const __m256i v_hit    = _mm256_and_si256(_mm256_and_si256(v_nonneg, v_rankok), v_locok);
            uint32_t mask = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(v_hit)));
            if (mask == 0u) continue;
            do {
                const uint32_t lane = static_cast<uint32_t>(__builtin_ctz(mask));
                mask &= (mask - 1u);
                const uint32_t idx = tk + lane;
                const uint32_t l   = static_cast<uint32_t>(topk_ids[idx]) >> w_shift;
                const uint32_t tok = static_cast<uint32_t>((static_cast<uint64_t>(idx) * 0x2AAAAAABULL) >> 32u);
                ++tm_cnt_p[l];
                dst[n_out++] = TightMRoutedItem{idx, static_cast<int32_t>(tok), topk_w[idx], l};
            } while (mask != 0u);
        }
    } else {
        for (; tk + 8u <= total; tk += 8u) {
            const __m256i v_eid    = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(topk_ids + tk));
            const __m256i v_nonneg = _mm256_cmpgt_epi32(v_eid, v_neg1);
            const __m256i v_rem    = _mm256_and_si256(v_eid, v_wmask);
            const __m256i v_rankok = _mm256_cmpeq_epi32(v_rem, v_rank);
            const __m256i v_loc    = _mm256_srl_epi32(v_eid, v_shift);
            const __m256i v_locok  = _mm256_cmpgt_epi32(v_nloc, v_loc);
            const __m256i v_hit    = _mm256_and_si256(_mm256_and_si256(v_nonneg, v_rankok), v_locok);
            uint32_t mask = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(v_hit)));
            if (mask == 0u) continue;
            do {
                const uint32_t lane = static_cast<uint32_t>(__builtin_ctz(mask));
                mask &= (mask - 1u);
                const uint32_t idx = tk + lane;
                const uint32_t l = static_cast<uint32_t>(topk_ids[idx]) >> w_shift;
                emit_one(idx, l);
            } while (mask != 0u);
        }
    }
    for (; tk < total; ++tk) {
        const int32_t eid = topk_ids[tk];
        if (eid < 0) continue;
        const uint32_t ueid = static_cast<uint32_t>(eid);
        if ((ueid & w_mask) != rank) continue;
        const uint32_t l = ueid >> w_shift;
        if (l >= n_local) continue;
        emit_one(tk, l);
    }
    return n_out;
}
#endif

// Collect all local-rank routed `(tk, tok, w, local_slot)` entries into a caller-provided pre-sized
// buffer `dst[0 .. eff_rows * top_k)` without per-layer `std::vector::resize` default-initialization.
inline uint32_t collect_tight_m_routed_into(const int32_t* topk_ids,
                                            const float* topk_w,
                                            uint32_t eff_rows,
                                            uint32_t top_k,
                                            uint32_t rank,
                                            uint32_t world,
                                            uint32_t n_local,
                                            uint32_t* tm_cnt_p,
                                            TightMRoutedItem* dst) noexcept {
    const size_t n_eff_tk = static_cast<size_t>(eff_rows) * static_cast<size_t>(top_k);
    if (n_eff_tk == 0u || top_k == 0u || world == 0u || n_local == 0u || dst == nullptr) {
        return 0u;
    }
    const bool pow2_world = (world & (world - 1u)) == 0u;
    uint32_t n_out = 0u;
    if (pow2_world) {
        const uint32_t w_mask  = world - 1u;
        const uint32_t w_shift = static_cast<uint32_t>(__builtin_ctz(world));
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        static const int route_isa = []() noexcept -> int {
            if (__builtin_cpu_supports("avx512f")) return 2;
            if (__builtin_cpu_supports("avx2")) return 1;
            return 0;
        }();
        if (route_isa >= 2 && n_eff_tk >= 16u && n_eff_tk <= 0xFFFFFFFFu && n_local <= 0x7FFFFFFFu) {
            return collect_tight_m_routed_avx512(topk_ids, topk_w, eff_rows, top_k, rank,
                                                 w_mask, w_shift, n_local, tm_cnt_p, dst);
        }
        if (route_isa >= 1 && n_eff_tk >= 16u && n_eff_tk <= 0xFFFFFFFFu && n_local <= 0x7FFFFFFFu) {
            return collect_tight_m_routed_avx2(topk_ids, topk_w, eff_rows, top_k, rank,
                                               w_mask, w_shift, n_local, tm_cnt_p, dst);
        }
#endif
        for (uint32_t tok = 0u; tok < eff_rows; ++tok) {
            const uint32_t base_tk = tok * top_k;
            for (uint32_t k = 0u; k < top_k; ++k) {
                const uint32_t tk = base_tk + k;
                const int32_t eid = topk_ids[tk];
                if (eid < 0) continue;
                const uint32_t ueid = static_cast<uint32_t>(eid);
                if ((ueid & w_mask) != rank) continue;
                const uint32_t l = ueid >> w_shift;
                if (l >= n_local) continue;
                ++tm_cnt_p[l];
                dst[n_out++] = TightMRoutedItem{tk, static_cast<int32_t>(tok), topk_w[tk], l};
            }
        }
    } else {
        for (uint32_t tok = 0u; tok < eff_rows; ++tok) {
            const uint32_t base_tk = tok * top_k;
            for (uint32_t k = 0u; k < top_k; ++k) {
                const uint32_t tk = base_tk + k;
                const int32_t eid = topk_ids[tk];
                if (eid < 0) continue;
                const uint32_t ueid = static_cast<uint32_t>(eid);
                if ((ueid % world) != rank) continue;
                const uint32_t l = ueid / world;
                if (l >= n_local) continue;
                ++tm_cnt_p[l];
                dst[n_out++] = TightMRoutedItem{tk, static_cast<int32_t>(tok), topk_w[tk], l};
            }
        }
    }
    return n_out;
}

inline void collect_tight_m_routed_fast(const int32_t* topk_ids,
                                        const float* topk_w,
                                        uint32_t eff_rows,
                                        uint32_t top_k,
                                        uint32_t rank,
                                        uint32_t world,
                                        uint32_t n_local,
                                        uint32_t* tm_cnt_p,
                                        std::vector<TightMRoutedItem>& out_routed) {
    const size_t n_eff_tk = static_cast<size_t>(eff_rows) * static_cast<size_t>(top_k);
    if (n_eff_tk == 0u || top_k == 0u || world == 0u || n_local == 0u) {
        out_routed.clear();
        return;
    }
    if (out_routed.size() < n_eff_tk) out_routed.resize(n_eff_tk);
    const uint32_t n_out = collect_tight_m_routed_into(
        topk_ids, topk_w, eff_rows, top_k, rank, world, n_local, tm_cnt_p, out_routed.data());
    out_routed.resize(n_out);
}

// Multi-chunk routed token collector (unpacks each local expert ONCE
// across C chunks of `chunk_rows`, skipping padded tail rows cleanly so their slot_row stays -1).
inline uint32_t collect_tight_m_routed_multi_chunk_into(const int32_t* topk_ids,
                                                        const float* topk_w,
                                                        uint32_t num_chunks,
                                                        uint32_t chunk_rows,
                                                        const uint32_t* chunk_active_rows,
                                                        uint32_t top_k,
                                                        uint32_t rank,
                                                        uint32_t world,
                                                        uint32_t n_local,
                                                        uint32_t* __restrict__ tm_cnt_p,
                                                        TightMRoutedItem* __restrict__ dst) noexcept {
    if (topk_ids == nullptr || topk_w == nullptr || chunk_active_rows == nullptr ||
        num_chunks == 0u || chunk_rows == 0u || top_k == 0u || world == 0u || n_local == 0u) {
        return 0u;
    }
    const bool pow2_world = (world & (world - 1u)) == 0u;
    const uint32_t w_mask = world - 1u;
    const uint32_t w_shift = pow2_world ? static_cast<uint32_t>(__builtin_ctz(world)) : 0u;
    uint32_t n_out = 0u;
    for (uint32_t c = 0u; c < num_chunks; ++c) {
        const uint32_t act = std::min(chunk_active_rows[c], chunk_rows);
        const uint32_t row_base = c * chunk_rows;
        if (pow2_world) {
            for (uint32_t t = 0u; t < act; ++t) {
                const uint32_t g_tok   = row_base + t;
                const uint32_t base_tk = g_tok * top_k;
                for (uint32_t k = 0u; k < top_k; ++k) {
                    const uint32_t tk = base_tk + k;
                    const int32_t eid = topk_ids[tk];
                    if (eid < 0) continue;
                    const uint32_t ueid = static_cast<uint32_t>(eid);
                    if ((ueid & w_mask) != rank) continue;
                    const uint32_t l = ueid >> w_shift;
                    if (l >= n_local) continue;
                    ++tm_cnt_p[l];
                    dst[n_out++] = TightMRoutedItem{tk, static_cast<int32_t>(g_tok), topk_w[tk], l};
                }
            }
        } else {
            for (uint32_t t = 0u; t < act; ++t) {
                const uint32_t g_tok   = row_base + t;
                const uint32_t base_tk = g_tok * top_k;
                for (uint32_t k = 0u; k < top_k; ++k) {
                    const uint32_t tk = base_tk + k;
                    const int32_t eid = topk_ids[tk];
                    if (eid < 0) continue;
                    const uint32_t ueid = static_cast<uint32_t>(eid);
                    if ((ueid % world) != rank) continue;
                    const uint32_t l = ueid / world;
                    if (l >= n_local) continue;
                    ++tm_cnt_p[l];
                    dst[n_out++] = TightMRoutedItem{tk, static_cast<int32_t>(g_tok), topk_w[tk], l};
                }
            }
        }
    }
    return n_out;
}

// Optional buffer overlay for one pass over the rows of several chunks (the expert bank's step).
// Runs ONE Tight-M Dual-MME Quad-SRAM pass over `num_chunks * chunk_rows` tokens so all local experts
// unpack ONCE per layer instead of once per chunk.
struct MultiChunkMoeExecArgs {
    uint32_t        total_rows         = 0u;
    uint32_t        cap                = 0u;
    uint32_t        num_chunks         = 0u;
    uint32_t        chunk_rows         = 0u;
    const uint32_t* chunk_active_rows  = nullptr; // [num_chunks]
    const int32_t*  host_topk_ids      = nullptr; // [total_rows * top_k]
    const float*    host_topk_w        = nullptr; // [total_rows * top_k]
    uint64_t        ffn_in_q8_va       = 0ULL;    // BF16 [total_rows, hidden]
    uint64_t        x_bkt_va           = 0ULL;    // BF16 [cap, hidden]
    uint64_t        x_f8_va            = 0ULL;    // FP8  [cap, hidden]
    uint64_t        act_f8_va          = 0ULL;    // FP8  [cap, inter] (may alias x_f8_va)
    uint64_t        x_row_scale_va     = 0ULL;    // FP32 [cap]
    uint64_t        act_row_scale_va   = 0ULL;    // FP32 [cap]
    uint64_t        moe_gu_va          = 0ULL;    // BF16 [cap, 2*inter]
    uint64_t        moe_act_va         = 0ULL;    // BF16 [cap, inter]
    uint64_t        moe_rout_va        = 0ULL;    // BF16 [cap, hidden]
    uint64_t        bkt_tok_va         = 0ULL;    // I32  [cap]
    uint64_t        ovf_tok_va         = 0ULL;    // bkt_tok_va + align_up_256(cap * 4)
    uint64_t        ovf_w_va           = 0ULL;    // ovf_tok_va + align_up_256(cap * 4)
    uint64_t        route_w_va         = 0ULL;
    uint64_t        slot_row_va        = 0ULL;    // I32  [total_rows, top_k]
    uint64_t        dummy_sc_va        = 0ULL;    // FP32 [1]
    uint32_t*       out_packed_rows    = nullptr;
    uint32_t*       out_active_experts = nullptr;
    bool            force_sync_chain   = false;
};

// The tight rule: heights {4, 8, ..., 256} the mask allows, largest chunk the tallest of them, whole experts tallest
// first; with replica slots (0 < n_local < n_slots) primary experts come before replicas so the primary ones stay one
// batched rescale run; split experts in the tallest bin ordered by padded rows.
inline bool tight_m_slot_menu(uint8_t avail_mask, SlotMenu& out) noexcept {
    uint32_t heights[kTightMBucketCount] = {};
    uint32_t n = 0u;
    for (uint32_t b = 0u; b < kTightMBucketCount; ++b) {
        if ((avail_mask & static_cast<uint8_t>(1u << b)) != 0u) heights[n++] = kTightMBuckets[b];
    }
    return make_slot_menu(heights, n, out);
}

inline SlotRule tight_m_slot_rule(uint8_t avail_mask, uint32_t cap, uint32_t n_slots, uint32_t n_local) noexcept {
    static const auto menus = [] {
        std::vector<SlotMenu> all(size_t(1u) << kTightMBucketCount);
        for (uint32_t m = 0u; m < all.size(); ++m) tight_m_slot_menu(static_cast<uint8_t>(m), all[m]);
        return all;
    }();
    SlotRule r;
    r.menu         = menus[avail_mask & kTightMAllMask];
    r.max_chunk    = tight_m_max_bucket_for_mask(avail_mask);
    r.order        = SlotOrder::kExpertTallFirst;
    r.primary      = (n_local > 0u && n_local < n_slots) ? n_local : 0u;
    r.tall_by_rows = true;
    r.cap          = cap;
    return r;
}

// Tight bucket plan for all active local and replica slots (`counts[0..n_slots-1]`): zero count experts skipped,
// counts over the largest bucket split into full chunks plus a tight tail, bounded by `cap`.
inline bool build_tight_m_plan(uint32_t n_slots,
                               uint32_t cap,
                               uint8_t avail_mask,
                               const uint32_t* counts,
                               TightMPackPlan& out,
                               uint32_t n_local = 0u) {
    thread_local SlotPlanScratch sc;
    return plan_slots(tight_m_slot_rule(avail_mask, cap, n_slots, n_local), counts, n_slots, out, sc);
}

// The collected routed items as a route source of the core placement (slot_rows.hpp).
struct TightMItemSource {
    const TightMRoutedItem* items = nullptr;
    size_t                  count = 0u;

    size_t size() const noexcept { return count; }
    void read(size_t i, size_t& route, int32_t& e, int32_t& t, float& w) const noexcept {
        route = items[i].tk;
        e     = static_cast<int32_t>(items[i].local_slot);
        t     = items[i].tok;
        w     = items[i].w;
    }
};

// Scatter routed tokens from `[r_ptr, r_ptr + r_cnt)` into tightly packed `bkt_tok[0..total_packed_rows-1]`,
// `bkt_w[0..total_packed_rows-1]`, `slot_row[0..n_tk-1]`, and optional `bkt_exp[0..total_packed_rows-1]` (replica
// slots, at or past n_local when it is set, marked -1): the core place_slot_rows (slot_rows.hpp); `write_cursor` is
// its per expert cursor storage.
inline void scatter_tight_m_tokens_span(const TightMPackPlan& plan,
                                        uint32_t n_slots,
                                        const TightMRoutedItem* r_ptr,
                                        size_t r_cnt,
                                        std::vector<uint32_t>& write_cursor,
                                        int32_t* bkt_tok,
                                        float* bkt_w,
                                        int32_t* slot_row,
                                        size_t n_tk,
                                        bool clear_slot_row = true,
                                        int32_t* bkt_exp = nullptr,
                                        uint32_t n_local = 0u) {
    if (clear_slot_row && n_tk > 0u) {
        std::memset(slot_row, 0xFF, n_tk * sizeof(int32_t));
    }
    SlotRows o;
    o.slot_tok   = bkt_tok;
    o.slot_w     = bkt_w;
    o.slot_exp   = bkt_exp;
    o.exp_limit  = n_local == 0u ? std::numeric_limits<uint32_t>::max() : n_local;
    o.route_slot = slot_row;
    SlotRowsScratch sc;
    sc.at.swap(write_cursor);
    TightMItemSource src{r_ptr, r_cnt};
    place_slot_rows(plan, n_slots, src, o, sc);
    sc.at.swap(write_cursor);
}

inline void scatter_tight_m_tokens(const TightMPackPlan& plan,
                                   uint32_t n_slots,
                                   const std::vector<TightMRoutedItem>& routed,
                                   std::vector<uint32_t>& write_cursor,
                                   int32_t* bkt_tok,
                                   float* bkt_w,
                                   int32_t* slot_row,
                                   size_t n_tk,
                                   bool clear_slot_row = true,
                                   int32_t* bkt_exp = nullptr,
                                   uint32_t n_local = 0u) {
    scatter_tight_m_tokens_span(plan, n_slots, routed.data(), routed.size(), write_cursor,
                                bkt_tok, bkt_w, slot_row, n_tk, clear_slot_row, bkt_exp, n_local);
}

} // namespace banz::core::experts
