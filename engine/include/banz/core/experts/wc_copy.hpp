// SPDX-License-Identifier: Apache-2.0
#pragma once
// Copies out of write combined scratch with wide loads.

#include "banz/core/experts/compact_switches.hpp"

namespace banz::core::experts {

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx512f")))
inline void copy_from_wc_scratch_avx512(uint8_t* dst, const uint8_t* src, size_t bytes) noexcept {
    size_t i = 0u;
    // Align source pointer to 64 bytes for full cache-line VMOVNTDQA streaming burst loads from WC memory.
    const uintptr_t mis = reinterpret_cast<uintptr_t>(src) & 63u;
    if (mis != 0u) {
        const size_t lead = std::min<size_t>(64u - mis, bytes);
        std::memcpy(dst, src, lead);
        i += lead;
    }
    for (; i + 256u <= bytes; i += 256u) {
        const __m512i v0 = _mm512_stream_load_si512(const_cast<void*>(static_cast<const void*>(src + i)));
        const __m512i v1 = _mm512_stream_load_si512(const_cast<void*>(static_cast<const void*>(src + i + 64u)));
        const __m512i v2 = _mm512_stream_load_si512(const_cast<void*>(static_cast<const void*>(src + i + 128u)));
        const __m512i v3 = _mm512_stream_load_si512(const_cast<void*>(static_cast<const void*>(src + i + 192u)));
        _mm512_storeu_si512(static_cast<void*>(dst + i), v0);
        _mm512_storeu_si512(static_cast<void*>(dst + i + 64u), v1);
        _mm512_storeu_si512(static_cast<void*>(dst + i + 128u), v2);
        _mm512_storeu_si512(static_cast<void*>(dst + i + 192u), v3);
    }
    for (; i + 64u <= bytes; i += 64u) {
        const __m512i v = _mm512_stream_load_si512(const_cast<void*>(static_cast<const void*>(src + i)));
        _mm512_storeu_si512(static_cast<void*>(dst + i), v);
    }
    if (i < bytes) {
        std::memcpy(dst + i, src + i, bytes - i);
    }
}

__attribute__((target("avx2")))
inline void copy_from_wc_scratch_avx2(uint8_t* dst, const uint8_t* src, size_t bytes) noexcept {
    size_t i = 0u;
    // Align source pointer to 32 bytes for VMOVNTDQA streaming burst loads from WC host_shared memory.
    const uintptr_t mis = reinterpret_cast<uintptr_t>(src) & 31u;
    if (mis != 0u) {
        const size_t lead = std::min<size_t>(32u - mis, bytes);
        std::memcpy(dst, src, lead);
        i += lead;
    }
    for (; i + 128u <= bytes; i += 128u) {
        const __m256i v0 = _mm256_stream_load_si256(reinterpret_cast<const __m256i*>(src + i));
        const __m256i v1 = _mm256_stream_load_si256(reinterpret_cast<const __m256i*>(src + i + 32u));
        const __m256i v2 = _mm256_stream_load_si256(reinterpret_cast<const __m256i*>(src + i + 64u));
        const __m256i v3 = _mm256_stream_load_si256(reinterpret_cast<const __m256i*>(src + i + 96u));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), v0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 32u), v1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 64u), v2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 96u), v3);
    }
    for (; i + 32u <= bytes; i += 32u) {
        const __m256i v = _mm256_stream_load_si256(reinterpret_cast<const __m256i*>(src + i));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), v);
    }
    if (i < bytes) {
        std::memcpy(dst + i, src + i, bytes - i);
    }
}
#endif

// Streaming copy from SCAL host_shared (often write-combining / uncached DMA memory) into L1/L2-cached RAM.
inline void copy_from_wc_scratch(void* dst, const void* src, size_t bytes) noexcept {
    if (bytes == 0u) return;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    static const int wc_isa = []() noexcept -> int {
        if (__builtin_cpu_supports("avx512f")) return 2;
        if (__builtin_cpu_supports("avx2")) return 1;
        return 0;
    }();
    if (wc_isa >= 2 && bytes >= 128u) {
        copy_from_wc_scratch_avx512(static_cast<uint8_t*>(dst), static_cast<const uint8_t*>(src), bytes);
        return;
    }
    if (wc_isa >= 1 && bytes >= 64u) {
        copy_from_wc_scratch_avx2(static_cast<uint8_t*>(dst), static_cast<const uint8_t*>(src), bytes);
        return;
    }
#endif
    std::memcpy(dst, src, bytes);
}

} // namespace banz::core::experts
