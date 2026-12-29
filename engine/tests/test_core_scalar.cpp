// The one set of number, hash and clock helpers (core/scalar.hpp) against the hand copies it replaces, word for word
// from ed2572d: every BF16 value, and FP32 values spread over the whole range with all ties and edges near them.
#include "banz/core/scalar.hpp"

#include <cstdio>

namespace old_plain {
inline uint32_t f2u(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

inline uint16_t f32_to_bf16_rne(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u;
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

inline float bf16_to_f32(uint16_t b) noexcept {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint64_t fnv1a_mix(uint64_t h, const void* p, size_t n) noexcept {
    const auto* b = static_cast<const uint8_t*>(p);
    for (size_t i = 0; i < n; ++i) {
        h ^= uint64_t(b[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

inline int64_t floor_mod_i64(int64_t a, int64_t m) noexcept {
    int64_t r = a % m;
    return (r < 0) ? (r + m) : r;
}
}  // namespace old_plain
namespace old_keep {
inline uint16_t f32_to_bf16_rhne(float x) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &x, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16u) | 0x0040u);
    const uint32_t lsb = (u >> 16u) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16u);
}

inline uint16_t f32_to_bf16_indexer(float x) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &x, sizeof(u));
    const uint32_t ab = u & 0x7FFFFFFFu;
    if (ab > 0x7F800000u) return static_cast<uint16_t>((u | 0x00400000u) >> 16u);
    if (ab == 0x7F800000u) return static_cast<uint16_t>(u >> 16u);
    const uint32_t r = u + 0x7FFFu + ((u >> 16u) & 1u);
    return static_cast<uint16_t>(r >> 16u);
}

inline uint16_t hc_mixes_f32_to_bf16_rhne(float v) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &v, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
        return static_cast<uint16_t>((u >> 16u) | 0x0040u);
    }
    const uint32_t lsb  = (u >> 16u) & 1u;
    const uint32_t bias = 0x00007FFFu + lsb;
    return static_cast<uint16_t>((u + bias) >> 16u);
}

inline uint16_t f32_to_bf16_rne(float x) noexcept {
    uint32_t bits = 0u;
    std::memcpy(&bits, &x, sizeof(bits));
    if ((bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0u) {
        return static_cast<uint16_t>((bits >> 16u) | 0x0040u);
    }
    const uint32_t lsb = (bits >> 16u) & 1u;
    bits += 0x7FFFu + lsb;
    return static_cast<uint16_t>(bits >> 16u);
}

inline uint16_t bf16_round(float f) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0u) return uint16_t((u >> 16u) | 0x0040u);
    return uint16_t((u + 0x7fffu + ((u >> 16u) & 1u)) >> 16u);
}
}  // namespace old_keep

namespace {

namespace sc = banz::core::scalar;
int g_checks = 0, g_failures = 0;
void check(bool ok, const char* what, uint32_t at) {
    ++g_checks;
    if (!ok && ++g_failures < 20) std::fprintf(stderr, "[FAIL] %s at %08x\n", what, at);
}

void one_float(uint32_t u) {
    const float f = sc::bits_f32(u);
    if (sc::f32_bits(f) != u) check(false, "bits there and back", u);
    if (sc::f32_bits(f) != old_plain::f2u(f)) check(false, "bits", u);
    if (sc::f32_to_bf16_rne(f) != old_plain::f32_to_bf16_rne(f)) check(false, "bf16, one NaN", u);
    const uint16_t keep = sc::f32_to_bf16_keep_nan(f);
    const bool     same = keep == old_keep::f32_to_bf16_rhne(f) && keep == old_keep::f32_to_bf16_indexer(f) &&
                      keep == old_keep::hc_mixes_f32_to_bf16_rhne(f) && keep == old_keep::f32_to_bf16_rne(f) &&
                      keep == old_keep::bf16_round(f);
    if (!same) check(false, "bf16, NaN kept", u);
}

}  // namespace

int main() {
    for (uint64_t u = 0u; u <= 0xFFFFFFFFULL; u += 1021u) one_float(static_cast<uint32_t>(u));
    for (uint32_t b = 0u; b < 65536u; ++b) {
        const float f = sc::bf16_to_f32(static_cast<uint16_t>(b));
        check(sc::f32_bits(f) == old_plain::f2u(old_plain::bf16_to_f32(static_cast<uint16_t>(b))), "bf16 value", b);
        for (const uint32_t low : {0u, 1u, 0x7FFFu, 0x8000u, 0x8001u, 0xFFFFu}) one_float((b << 16u) | low);
    }
    for (uint32_t v = 0u; v < 3000u; ++v) {
        for (const uint64_t a : {1ULL, 2ULL, 64ULL, 256ULL, 4096ULL}) {
            check(sc::align_up(v, a) == (v + a - 1ULL) / a * a, "align", v);
        }
        check(sc::align_up_256(v) == sc::align_up(v, 256ULL), "align 256", v);
        const uint32_t d = v % 37u;
        check(sc::ceil_div_or_0(v, d) == ((d == 0u) ? 0u : ((v + d - 1u) / d)), "ceil", v);
        const int64_t a = int64_t(v) - 1500, m = 1 + v % 11u;
        check(sc::floor_mod_i64(a, m) == old_plain::floor_mod_i64(a, m), "floor mod", v);
        check(sc::fnv1a_pod(7u + v, a) == old_plain::fnv1a_mix(7u + v, &a, sizeof(a)), "hash", v);
    }
    const double t0 = sc::now_ms();
    sc::cpu_relax();
    check(sc::now_ms() >= t0, "clock", 0u);
    std::printf("core_scalar: %d checks, %d failed\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
