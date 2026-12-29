// The simulator's FCLASS on FP32, which our numerics library leaves out: a scalar 1.0f / x in a kernel compiles to it.
// The result is a mask by value class as the vendor's intrinsics header lists it (tpc-intrinsics.h, FCLASS, 16/32 bit types):
//   bit 0 -Inf, 1 -normal, 2 -denormal, 3 -0, 4 +0, 5 +denormal, 6 +normal, 7 +Inf, 8 signalling NaN, 9 quiet NaN
// Built with -rdynamic, the test's own symbol comes before the library's stub.
#pragma once

#include <cstdint>
#include <cstring>

__attribute__((visibility("default"), used)) uint32_t classify_fp32(float v) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    const uint32_t e = (u >> 23) & 255u, m = u & 0x7FFFFFu, minus = u >> 31;
    if (e == 255u && m != 0u) return 1u << (m & 0x400000u ? 9 : 8);
    const uint32_t size = e == 255u ? 0u : (e != 0u ? 1u : (m != 0u ? 2u : 3u));  // Inf, normal, denormal, zero
    return 1u << (minus ? size : 7u - size);
}
