// SPDX-License-Identifier: Apache-2.0
#pragma once
// Compiled chain images as bytes: packet lengths, the static spans of each engine's image, little endian words and the
// streaming copy of a finished image. The attention's donor images are patched with it.

#include "banz/core/scalar.hpp"
#include "banz/hw_direct_scal.hpp"
#include "banz/native_mme_desc.hpp"
#include "banz/scal_packets.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include <immintrin.h>

namespace banz::core::chain::packet_spans {

inline uint32_t read_u32_le(const uint8_t* p) noexcept {
    uint32_t v = 0u;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline void write_u32_le(uint8_t* p, uint32_t v) noexcept {
    std::memcpy(p, &v, sizeof(v));
}

using ::banz::core::scalar::align_up_256;

inline uint64_t fnv1a_mix(uint64_t h, uint64_t x) noexcept {
    h ^= x;
    h *= 1099511628211ULL;
    return h;
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx512f")))
inline void copy_ecb_avx512(uint8_t* dst, const uint8_t* src, size_t bytes, bool non_temporal) noexcept {
    size_t i = 0u;
    if (non_temporal) {
        const uintptr_t mis = reinterpret_cast<uintptr_t>(dst) & 63u;
        if (mis != 0u) {
            const size_t lead = std::min<size_t>(64u - mis, bytes);
            std::memcpy(dst, src, lead);
            i += lead;
        }
        for (; i + 256u <= bytes; i += 256u) {
            const __m512i v0 = _mm512_loadu_si512(reinterpret_cast<const void*>(src + i));
            const __m512i v1 = _mm512_loadu_si512(reinterpret_cast<const void*>(src + i + 64u));
            const __m512i v2 = _mm512_loadu_si512(reinterpret_cast<const void*>(src + i + 128u));
            const __m512i v3 = _mm512_loadu_si512(reinterpret_cast<const void*>(src + i + 192u));
            _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + i), v0);
            _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + i + 64u), v1);
            _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + i + 128u), v2);
            _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + i + 192u), v3);
        }
        for (; i + 64u <= bytes; i += 64u) {
            const __m512i v = _mm512_loadu_si512(reinterpret_cast<const void*>(src + i));
            _mm512_stream_si512(reinterpret_cast<__m512i*>(dst + i), v);
        }
        if (i < bytes) {
            std::memcpy(dst + i, src + i, bytes - i);
        }
        _mm_sfence();
    } else {
        for (; i + 256u <= bytes; i += 256u) {
            const __m512i v0 = _mm512_loadu_si512(reinterpret_cast<const void*>(src + i));
            const __m512i v1 = _mm512_loadu_si512(reinterpret_cast<const void*>(src + i + 64u));
            const __m512i v2 = _mm512_loadu_si512(reinterpret_cast<const void*>(src + i + 128u));
            const __m512i v3 = _mm512_loadu_si512(reinterpret_cast<const void*>(src + i + 192u));
            _mm512_storeu_si512(reinterpret_cast<void*>(dst + i), v0);
            _mm512_storeu_si512(reinterpret_cast<void*>(dst + i + 64u), v1);
            _mm512_storeu_si512(reinterpret_cast<void*>(dst + i + 128u), v2);
            _mm512_storeu_si512(reinterpret_cast<void*>(dst + i + 192u), v3);
        }
        for (; i + 64u <= bytes; i += 64u) {
            const __m512i v = _mm512_loadu_si512(reinterpret_cast<const void*>(src + i));
            _mm512_storeu_si512(reinterpret_cast<void*>(dst + i), v);
        }
        if (i < bytes) {
            std::memcpy(dst + i, src + i, bytes - i);
        }
    }
}

__attribute__((target("avx2")))
inline void copy_ecb_avx2(uint8_t* dst, const uint8_t* src, size_t bytes, bool non_temporal) noexcept {
    size_t i = 0u;
    if (non_temporal) {
        const uintptr_t mis = reinterpret_cast<uintptr_t>(dst) & 31u;
        if (mis != 0u) {
            const size_t lead = std::min<size_t>(32u - mis, bytes);
            std::memcpy(dst, src, lead);
            i += lead;
        }
        for (; i + 128u <= bytes; i += 128u) {
            const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
            const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32u));
            const __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 64u));
            const __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 96u));
            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i), v0);
            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i + 32u), v1);
            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i + 64u), v2);
            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i + 96u), v3);
        }
        for (; i + 32u <= bytes; i += 32u) {
            const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i), v);
        }
        if (i < bytes) {
            std::memcpy(dst + i, src + i, bytes - i);
        }
        _mm_sfence();
    } else {
        for (; i + 128u <= bytes; i += 128u) {
            const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
            const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32u));
            const __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 64u));
            const __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 96u));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), v0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 32u), v1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 64u), v2);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i + 96u), v3);
        }
        for (; i + 32u <= bytes; i += 32u) {
            const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), v);
        }
        if (i < bytes) {
            std::memcpy(dst + i, src + i, bytes - i);
        }
    }
}
#endif

// Runtime-dispatched AVX-512 / AVX2 ECB blob copy with optional non-temporal streaming stores.
inline void copy_ecb_template_fast(uint8_t* dst, const uint8_t* src, size_t bytes, bool non_temporal) noexcept {
    if (bytes == 0u || dst == nullptr || src == nullptr) return;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    static const int isa = []() noexcept -> int {
        if (__builtin_cpu_supports("avx512f")) return 2;
        if (__builtin_cpu_supports("avx2")) return 1;
        return 0;
    }();
    if (isa >= 2 && bytes >= 128u) {
        copy_ecb_avx512(dst, src, bytes, non_temporal);
        return;
    }
    if (isa >= 1 && bytes >= 64u) {
        copy_ecb_avx2(dst, src, bytes, non_temporal);
        return;
    }
#endif
    std::memcpy(dst, src, bytes);
    if (non_temporal) {
        __atomic_thread_fence(__ATOMIC_RELEASE);
    }
}

// ============================================================================
// Structural Gaudi 2 Static ECB + QMAN Packet Decoder
// ============================================================================

inline constexpr uint16_t kRegTpcTensor0Base   = ::ge::kRegTpcTensor0Base;   // 0xB5DC
inline constexpr uint16_t kRegTpcNonTensorBase = ::ge::kRegTpcNonTensorBase; // 0xBAE4
inline constexpr uint16_t kRegTpcExecute       = ::ge::kRegTpcExecute;       // 0xBC10
inline constexpr uint16_t kRegMmeCtrlLoCmd     = ::ge::kRegMmeCtrlLoCmd;     // 0xB004
inline constexpr uint16_t kRegMmeDescBase      = ::ge::kRegMmeBaseAddrCout1Lo; // 0xB008

inline bool decode_qman_pkt_len(const uint8_t* p, size_t rem, uint32_t& out_op, uint32_t& out_bytes) noexcept {
    if (rem < 8u) return false;
    const uint32_t w0 = read_u32_le(p + 0u);
    const uint32_t w1 = read_u32_le(p + 4u);
    const uint32_t op = (w1 >> 24) & 0x1Fu;
    out_op = op;
    switch (op) {
        case ::ge::kQmanWreg32:
        case ::ge::kQmanMsgShort:
        case ::ge::kQmanFence:
        case ::ge::kQmanNop:
            out_bytes = 8u;
            return true;
        case ::ge::kQmanMsgLong:
            out_bytes = 16u;
            return rem >= 16u;
        case ::ge::kQmanWregBulk: {
            const uint32_t size64 = w0 & 0xFFFFu;
            const uint64_t total  = 8ULL + static_cast<uint64_t>(size64) * 8ULL;
            if (total > rem || total > 0xFFFFFFFFULL) return false;
            out_bytes = static_cast<uint32_t>(total);
            return true;
        }
        default:
            return false;
    }
}

struct ScannedStaticSpan {
    uint32_t payload_off = 0u;
    uint32_t payload_len = 0u;
};

// Walks Static ECB chunks for engine `eng_id` inside a compiled ECB image (`img`).
inline bool extract_engine_static_spans(const std::vector<uint8_t>& img,
                                        uint16_t stat_chunks,
                                        uint16_t eng_off_chunks,
                                        uint32_t eng_id,
                                        std::vector<ScannedStaticSpan>& out_spans,
                                        std::string* err = nullptr) {
    out_spans.clear();
    if (stat_chunks == 0u || eng_off_chunks == 0u) {
        if (err) *err = "extract_engine_static_spans: invalid chunk counts";
        return false;
    }
    const size_t base = static_cast<size_t>(stat_chunks) * ::ge::kEcbChunkBytes +
                        static_cast<size_t>(eng_id) * static_cast<size_t>(eng_off_chunks) * ::ge::kEcbChunkBytes;
    const size_t max_bytes = static_cast<size_t>(eng_off_chunks) * ::ge::kEcbChunkBytes;
    if (base + max_bytes > img.size()) {
        if (err) *err = "extract_engine_static_spans: engine static ECB exceeds image size";
        return false;
    }
    const uint32_t hdr = read_u32_le(img.data() + base);
    if ((hdr & 0xFu) != ::ge::kEcbListSize) {
        if (err) *err = "extract_engine_static_spans: missing LIST_SIZE header";
        return false;
    }
    const uint32_t list_bytes = hdr >> 8;
    if (list_bytes < 4u || list_bytes > max_bytes || (list_bytes & 3u) != 0u) {
        if (err) *err = "extract_engine_static_spans: invalid LIST_SIZE byte count";
        return false;
    }
    size_t pos = 4u;
    while (pos < list_bytes) {
        const uint32_t w0 = read_u32_le(img.data() + base + pos);
        const uint32_t ct = w0 & 0xFu;
        if (ct == ::ge::kEcbNop) {
            const uint32_t pad_dw = w0 >> 9;
            const size_t adv = 4u + static_cast<size_t>(pad_dw) * 4u;
            if (pos + adv > list_bytes) {
                if (err) *err = "extract_engine_static_spans: NOP padding overruns LIST_SIZE";
                return false;
            }
            pos += adv;
        } else if (ct == ::ge::kEcbStaticDescV2) {
            if (pos + 8u > list_bytes) {
                if (err) *err = "extract_engine_static_spans: truncated STATIC_DESC_V2";
                return false;
            }
            const uint32_t sz  = (w0 >> 16) & 0x1FFFu;
            const uint32_t off = read_u32_le(img.data() + base + pos + 4u);
            if (static_cast<size_t>(off) + static_cast<size_t>(sz) > img.size()) {
                if (err) *err = "extract_engine_static_spans: STATIC_DESC_V2 payload OOB";
                return false;
            }
            out_spans.push_back(ScannedStaticSpan{off, sz});
            pos += 8u;
        } else if (ct == ::ge::kEcbCmdBanzMoeExec) {
            if (pos + 8u > list_bytes) return false;
            pos += 8u;
        } else {
            if (err) *err = "extract_engine_static_spans: unexpected Static ECB cmd_type=" + std::to_string(ct);
            return false;
        }
    }
    return true;
}

} // namespace banz::core::chain::packet_spans
