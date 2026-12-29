// SPDX-License-Identifier: Apache-2.0
#pragma once
// Core host sum of the cards' parts of one step: the arithmetic of the card's own sum kernels
// (kernels/src/banz_roce_reduce_bf16.c for BF16, banz_fp32_sumw_ordered.c for FP32) on the host, for 1 to 8 cards.
// Each part widens to FP32 and the parts add left to right in card order. Every input and every partial sum that is
// subnormal reads as a zero of its sign, and a NaN out of an add is the one NaN 0x7FFFFFFF, as the TPC FP32 add does
// (simulator check kernels/tests/host_sum). The BF16 sum rounds ONCE at the end, to nearest even, a NaN to 0x7FC0.
// The FP32 sum is the same without the round.
// Any part may be the output buffer (in place). One card gives its own part back. Model agnostic: the caller passes
// its card count and part pointers.

#include "banz/core/scalar.hpp"
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define BANZ_HOST_SUM_X86 1
#endif

namespace banz::core {

inline constexpr uint32_t kHostSumMaxCards = 8u;

namespace host_sum_detail {

using ::banz::core::scalar::f32_bits;
using ::banz::core::scalar::bits_f32;

// A subnormal becomes a zero of its sign; every other value stays.
inline float flush(float f) noexcept {
    const uint32_t u = f32_bits(f);
    return (u & 0x7F800000u) == 0u ? bits_f32(u & 0x80000000u) : f;
}

// An add's result as the TPC writes it: subnormal to a zero of its sign, any NaN to 0x7FFFFFFF.
inline float settle(float f) noexcept {
    const uint32_t u = f32_bits(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return bits_f32(0x7FFFFFFFu);
    return flush(f);
}

inline float widen_bf16(uint16_t h) noexcept { return bits_f32(static_cast<uint32_t>(h) << 16u); }

// FP32 to BF16, nearest even; any NaN to 0x7FC0.
inline uint16_t round_bf16(float f) noexcept {
    uint32_t u = f32_bits(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u;
    u += 0x7FFFu + ((u >> 16u) & 1u);
    return static_cast<uint16_t>(u >> 16u);
}

inline void sum_bf16_scalar(const uint16_t* const* parts, uint32_t cards, size_t begin, size_t end,
                            uint16_t* out) noexcept {
    for (size_t i = begin; i < end; ++i) {
        float acc = flush(widen_bf16(parts[0][i]));
        for (uint32_t r = 1u; r < cards; ++r) acc = settle(acc + flush(widen_bf16(parts[r][i])));
        out[i] = round_bf16(acc);
    }
}

inline void sum_fp32_scalar(const float* const* parts, uint32_t cards, size_t begin, size_t end,
                            float* out) noexcept {
    for (size_t i = begin; i < end; ++i) {
        float acc = flush(parts[0][i]);
        for (uint32_t r = 1u; r < cards; ++r) acc = settle(acc + flush(parts[r][i]));
        out[i] = acc;
    }
}

#if defined(BANZ_HOST_SUM_X86)
__attribute__((target("avx512f"))) inline __m512 flush16(__m512 v) noexcept {
    const __m512i   u      = _mm512_castps_si512(v);
    const __mmask16 normal = _mm512_test_epi32_mask(u, _mm512_set1_epi32(0x7F800000));
    const __m512i   signz  = _mm512_and_si512(u, _mm512_set1_epi32(static_cast<int>(0x80000000u)));
    return _mm512_castsi512_ps(_mm512_mask_mov_epi32(signz, normal, u));
}

// settle() on 16 lanes.
__attribute__((target("avx512f"))) inline __m512 settle16(__m512 v) noexcept {
    const __m512i   absu = _mm512_and_si512(_mm512_castps_si512(v), _mm512_set1_epi32(0x7FFFFFFF));
    const __mmask16 nan  = _mm512_cmpgt_epu32_mask(absu, _mm512_set1_epi32(0x7F800000));
    return _mm512_castsi512_ps(_mm512_mask_mov_epi32(_mm512_castps_si512(flush16(v)), nan, _mm512_set1_epi32(0x7FFFFFFF)));
}

__attribute__((target("avx512f"))) inline __m512 widen16(const uint16_t* p) noexcept {
    const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(raw), 16));
}

__attribute__((target("avx512f"))) inline __m256i round16(__m512 v) noexcept {
    const __m512i   u    = _mm512_castps_si512(v);
    const __m512i   lsb  = _mm512_and_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(1));
    const __m512i   rnd  = _mm512_srli_epi32(_mm512_add_epi32(u, _mm512_add_epi32(_mm512_set1_epi32(0x7FFF), lsb)), 16);
    const __m512i   absu = _mm512_and_si512(u, _mm512_set1_epi32(0x7FFFFFFF));
    const __mmask16 nan  = _mm512_cmpgt_epu32_mask(absu, _mm512_set1_epi32(0x7F800000));
    return _mm512_cvtepi32_epi16(_mm512_mask_mov_epi32(rnd, nan, _mm512_set1_epi32(0x7FC0)));
}

// Returns the first index it did not sum (a multiple of 16 from 0).
__attribute__((noinline, target("avx512f"))) inline size_t sum_bf16_avx512(const uint16_t* const* parts,
                                                                           uint32_t cards, size_t count,
                                                                           uint16_t* out) noexcept {
    size_t i = 0u;
    for (; i + 16u <= count; i += 16u) {
        __m512 acc = flush16(widen16(parts[0] + i));
        for (uint32_t r = 1u; r < cards; ++r) acc = settle16(_mm512_add_ps(acc, flush16(widen16(parts[r] + i))));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i), round16(acc));
    }
    return i;
}

__attribute__((noinline, target("avx512f"))) inline size_t sum_fp32_avx512(const float* const* parts, uint32_t cards,
                                                                           size_t count, float* out) noexcept {
    size_t i = 0u;
    for (; i + 16u <= count; i += 16u) {
        __m512 acc = flush16(_mm512_loadu_ps(parts[0] + i));
        for (uint32_t r = 1u; r < cards; ++r) acc = settle16(_mm512_add_ps(acc, flush16(_mm512_loadu_ps(parts[r] + i))));
        _mm512_storeu_ps(out + i, acc);
    }
    return i;
}

inline bool has_avx512() noexcept {
    static const bool yes = __builtin_cpu_supports("avx512f");
    return yes;
}
#endif

// A count of 0 needs no pointers; any other count needs every part and the output.
template <typename T>
inline bool parts_ok(const T* const* parts, uint32_t cards, size_t count, const T* out) noexcept {
    if (cards == 0u || cards > kHostSumMaxCards) return false;
    if (count == 0u) return true;
    if (parts == nullptr || out == nullptr) return false;
    for (uint32_t r = 0u; r < cards; ++r) {
        if (parts[r] == nullptr) return false;
    }
    return true;
}

}  // namespace host_sum_detail

// out[i] = BF16 of the card order FP32 sum of parts[0..cards-1][i], i in [0, count). False (nothing written) when
// cards is 0 or above kHostSumMaxCards, or count is not 0 and a pointer is null.
inline bool host_sum_bf16(const uint16_t* const* parts, uint32_t cards, size_t count, uint16_t* out) noexcept {
    namespace d = host_sum_detail;
    if (!d::parts_ok(parts, cards, count, out)) return false;
    if (count == 0u) return true;
    if (cards == 1u) {
        if (out != parts[0]) std::memmove(out, parts[0], count * sizeof(uint16_t));
        return true;
    }
    size_t done = 0u;
#if defined(BANZ_HOST_SUM_X86)
    if (d::has_avx512()) done = d::sum_bf16_avx512(parts, cards, count, out);
#endif
    d::sum_bf16_scalar(parts, cards, done, count, out);
    return true;
}

// out[i] = card order FP32 sum of parts[0..cards-1][i]; same refusals as host_sum_bf16.
inline bool host_sum_fp32(const float* const* parts, uint32_t cards, size_t count, float* out) noexcept {
    namespace d = host_sum_detail;
    if (!d::parts_ok(parts, cards, count, out)) return false;
    if (count == 0u) return true;
    if (cards == 1u) {
        if (out != parts[0]) std::memmove(out, parts[0], count * sizeof(float));
        return true;
    }
    size_t done = 0u;
#if defined(BANZ_HOST_SUM_X86)
    if (d::has_avx512()) done = d::sum_fp32_avx512(parts, cards, count, out);
#endif
    d::sum_fp32_scalar(parts, cards, done, count, out);
    return true;
}

}  // namespace banz::core
