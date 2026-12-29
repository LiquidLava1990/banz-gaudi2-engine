// The small number, text hash and clock helpers every step part needs. Each part had its own copy; the bodies are the
// same ones, held here once.
#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace banz::core::scalar {

inline uint32_t f32_bits(float f) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

inline float bits_f32(uint32_t u) noexcept {
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline float bf16_to_f32(uint16_t b) noexcept { return bits_f32(static_cast<uint32_t>(b) << 16u); }

// Rounds to nearest, ties to even; every NaN becomes the quiet NaN 0x7FC0.
inline uint16_t f32_to_bf16_rne(float f) noexcept {
    const uint32_t u = f32_bits(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u;
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u);
}

// The same rounding, but a NaN keeps its sign and payload and only turns quiet.
inline uint16_t f32_to_bf16_keep_nan(float f) noexcept {
    const uint32_t u = f32_bits(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16u) | 0x0040u);
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u);
}

// The next multiple of `a`, a power of two.
inline constexpr uint64_t align_up(uint64_t v, uint64_t a = 256ULL) noexcept { return (v + a - 1ULL) & ~(a - 1ULL); }

inline constexpr uint64_t align_up_256(uint64_t v) noexcept { return align_up(v); }

// Zero for a zero divisor.
inline constexpr uint32_t ceil_div_or_0(uint32_t a, uint32_t b) noexcept {
    return b == 0u ? 0u : (a + b - 1u) / b;
}

inline constexpr int64_t floor_mod_i64(int64_t a, int64_t m) noexcept {
    const int64_t r = a % m;
    return r < 0 ? r + m : r;
}

inline double now_ms() noexcept {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

inline void cpu_relax() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#endif
}

// FNV-1a over `n` bytes, going on from `h`.
inline uint64_t fnv1a_mix(uint64_t h, const void* p, size_t n) noexcept {
    const auto* b = static_cast<const uint8_t*>(p);
    for (size_t i = 0u; i < n; ++i) h = (h ^ uint64_t(b[i])) * 1099511628211ULL;
    return h;
}

template <typename T>
uint64_t fnv1a_pod(uint64_t h, const T& v) noexcept {
    return fnv1a_mix(h, &v, sizeof(T));
}

}  // namespace banz::core::scalar
