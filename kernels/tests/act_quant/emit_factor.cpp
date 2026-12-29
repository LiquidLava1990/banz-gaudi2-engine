// Host check of bgrid_emit_factor (kernels/common/banz_block_grid.h): for every row max on the E4M3 block grid (8
// mantissas, every power of two) and every grid value up to it, the BF16 multiply gives the FP8_143 code of live's
// FP32 path (multiply by isc, clamp, round to odd BF16, round half to even). Control: always the nearest BF16.
// usage: emit_factor [control]   exit 0 when every pair agrees (control: when at least one differs)
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

uint32_t bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

float from(uint32_t u) {
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// tpc_rcp_nonneg_f32 as tpc-clang builds it: the product and 1 - product round apart, the update is fused.
float rcp(float x) {
    const bool big = bits(x) > 0x7DFFFFFFu;
    const float d = big ? x * 0.0625f : x;
    float y = from(0x7EF127EAu - bits(d));
    for (int i = 0; i < 3; ++i) {
        const float p = d * y, e = 1.0f - p;
        y = std::fma(y, e, y);
    }
    return big ? y * 0.0625f : y;
}

float to_bf16(float v) {
    const uint32_t u = bits(v);
    return from((u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u);
}

float code(float v) {
    const float q = std::fmax(std::ldexp(1.0f, v > 0.0f ? std::ilogb(v) - 3 : -9), 0x1p-9f);
    return std::fmin(std::nearbyint(v / q) * q, 240.0f);
}

float live(float v, float isc) {
    uint32_t u = bits(std::fmin(v * isc, 240.0f));
    if ((u & 0xFFFFu) != 0u) u |= 0x10000u;
    return code(from(u & 0xFFFF0000u));
}

struct Factor {
    float hi, lo;
};

Factor factor(uint32_t m, float isc, bool control) {
    const uint32_t near = (bits(isc) + 0x8000u) & 0xFFFF0000u;
    if (control) return {from(near), 0.0f};
    if (m == 14u) return {from(near), from(bits(isc - from(near)) & 0xFFFF0000u)};
    return {from(m % 2u == 0u ? near - 0x10000u : near), 0.0f};
}

}  // namespace

int main(int argc, char** argv) {
    const bool control = argc > 1 && std::strcmp(argv[1], "control") == 0;
    long pairs = 0, wrong = 0;
    for (uint32_t m = 8u; m < 16u; ++m) {
        for (int e = -34; e <= 124; ++e) {
            const float top = std::ldexp(float(m), e), isc = rcp(top * (1.0f / 240.0f));
            const Factor f = factor(m, isc, control);
            for (uint32_t k = 8u; k < 16u; ++k) {
                for (int down = 0; down < 40; ++down) {
                    const float v = std::ldexp(float(k), e - down);
                    if (v > top || v < 0x1p-126f) continue;
                    const float got = code(to_bf16(std::fma(v, f.hi, to_bf16(v * f.lo))));
                    ++pairs;
                    if (got == live(v, isc)) continue;
                    if (wrong++ >= 5) continue;
                    std::printf("row max %u * 2^%d value %u * 2^%d: %g, live %g\n", m, e, k, e - down, double(got),
                                double(live(v, isc)));
                }
            }
        }
    }
    std::printf("SUMMARY emit_factor%s pairs=%ld wrong=%ld\n", control ? " control" : "", pairs, wrong);
    return (wrong == 0) != control ? 0 : 1;
}
