// What the row kernels must compute, written from the model's formulas in plain host code, not from any kernel's text:
//   rescale      y = bf16((x * column scale) * row scale), FP32 products in this order
//   block quant  act_quant(x, 32, "ue8m0"): s = 2^ceil(log2(max(|block|, 1e-4) / 448)), y = e4m3fn(x / s) * s
//   row codes    scale = max(|row|, 1e-30) / 240, code = FP8_143 nearest even of x / scale, never above 240
//   RMSNorm      y = w * x / sqrt(mean(x^2) + eps)
//   rotary       pairs (2p, 2p + 1): (a cos - b sin, a sin + b cos)
// A formula with sums or roots is computed in FP64; FP32 hardware may be off by a few FP32 steps, so a value that lies that
// close to a rounding border may round either way (Spread: both neighbours), every other value must match to the bit.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "../sim_ab.hpp"

namespace plain {

using Row = std::vector<uint16_t>;

inline float from_bf16(uint16_t b) {
    const uint32_t u = uint32_t(b) << 16;
    float          f;
    std::memcpy(&f, &u, 4);
    return f;
}

// An FP64 value to BF16, rounded once, half to even (normal range; below it FP32's own rounding is enough).
inline uint16_t bf16_of(double v) {
    if (v == 0.0 || std::fabs(v) < 1e-37) return simab::to_bf16(float(v));
    const int    e = std::ilogb(v);
    const double r = std::nearbyint(std::ldexp(v, 7 - e));
    return simab::to_bf16(float(std::ldexp(r, e - 7)));
}

// The value the formula gives, and the two it may round to when FP32 steps move it over a border.
struct Spread {
    uint16_t mid = 0, lo = 0, hi = 0;
    bool     open() const { return lo != hi; }
    bool     takes(uint16_t got) const {
        const float g = from_bf16(got);
        return g >= from_bf16(lo) && g <= from_bf16(hi);
    }
};

inline Spread spread(double v, double slack) { return {bf16_of(v), bf16_of(v - slack), bf16_of(v + slack)}; }
inline Spread exact(uint16_t v) { return {v, v, v}; }

constexpr double kStep = 1.0 / 16777216.0;  // half an FP32 step, relative
constexpr double kNormSlack = 2e-6;         // sum of squares, root and two products in FP32, relative

inline uint16_t rescale(uint16_t x, float col, float row) {
    volatile float t = from_bf16(x) * col;  // two rounded FP32 products
    volatile float y = t * row;
    return simab::to_bf16(y);
}

// One block of 32 values, exact.
inline void block_quant(const uint16_t* x, uint16_t* y) {
    float amax = 1e-4f;
    for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(from_bf16(x[i])));
    const volatile float ratio = amax * (1.0f / 448.0f);
    int                  e;
    const float          m = std::frexp(ratio, &e);  // ratio = m * 2^e, m in [0.5, 1)
    const double         s = std::ldexp(1.0, m == 0.5f ? e - 1 : e);
    for (int i = 0; i < 32; ++i) {
        const double v = from_bf16(x[i]) / s, a = std::min(std::fabs(v), 448.0);
        const int    q = a == 0.0 ? -9 : std::max(std::ilogb(a) - 3, -9);
        y[i]           = simab::to_bf16(float(std::copysign(std::ldexp(std::nearbyint(std::ldexp(a, -q)), q) * s, v)));
    }
}

inline Row quant_row(const Row& x) {
    Row y(x.size());
    for (size_t i = 0; i < x.size(); i += 32u) block_quant(&x[i], &y[i]);
    return y;
}

// FP8_143: 3 mantissa bits, bias 7, subnormals of 2^-9, largest value used 240.
inline double f8_value(uint8_t c) {
    const int    e = (c >> 3) & 15, m = c & 7;
    const double v = e == 0 ? std::ldexp(double(m), -9) : std::ldexp(double(8 + m), e - 10);
    return (c & 0x80u) ? -v : v;
}
inline double f8_round(double v) {
    const double a = std::min(std::fabs(v), 240.0);
    const int    q = a == 0.0 ? -9 : std::max(std::ilogb(a) - 3, -9);
    return std::copysign(std::min(std::ldexp(std::nearbyint(std::ldexp(a, -q)), q), 240.0), v);
}
inline bool code_ok(uint8_t code, double x, float scale) {
    const double v = x / scale, d = std::fabs(v) * 6.0 * kStep, got = f8_value(code);
    return ((code >> 3) & 15) != 15 && got >= f8_round(v - d) && got <= f8_round(v + d);
}

inline double finite(uint16_t b) { return (b & 0x7F80u) == 0x7F80u ? 0.0 : double(from_bf16(b)); }
inline double row_amax(const Row& x) {
    double m = 1e-30;
    for (uint16_t v : x) m = std::max(m, std::fabs(finite(v)));
    return m;
}
inline bool near(double got, double want, double rel) { return std::fabs(got - want) <= rel * std::fabs(want); }

// RMSNorm of a row whose values may themselves be one of two; w: the weight.
inline std::vector<Spread> rms_norm(const std::vector<Spread>& x, const Row& w, double eps) {
    double sum = 0.0;
    for (const Spread& v : x) sum += double(from_bf16(v.mid)) * from_bf16(v.mid);
    const double        k = 1.0 / std::sqrt(sum / double(x.size()) + eps);
    std::vector<Spread> y(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        const double g = k * from_bf16(w[i]), a = g * from_bf16(x[i].lo), b = g * from_bf16(x[i].hi);
        const double lo = std::min(a, b), hi = std::max(a, b);
        y[i] = {bf16_of(g * from_bf16(x[i].mid)), bf16_of(lo - std::fabs(lo) * kNormSlack), bf16_of(hi + std::fabs(hi) * kNormSlack)};
    }
    return y;
}

inline std::vector<Spread> exact_row(const Row& x) {
    std::vector<Spread> y(x.size());
    for (size_t i = 0; i < x.size(); ++i) y[i] = exact(x[i]);
    return y;
}

// The last `dim` values of the row turned by the angles of `table` (64 cosines, 64 sines a position, right aligned:
// pair p of the last 128 values uses angle p). sign: 1 forward, -1 back.
inline void turn_tail(std::vector<Spread>& x, const float* table, uint32_t dim, double sign) {
    const size_t base = x.size() - 128u;
    for (size_t p = (128u - dim) / 2u; p < 64u; ++p) {
        Spread &     a = x[base + 2u * p], &b = x[base + 2u * p + 1u];
        const double c = table[p], s = sign * table[64u + p], va = from_bf16(a.mid), vb = from_bf16(b.mid);
        const double room = (a.open() ? std::fabs(from_bf16(a.hi) - from_bf16(a.lo)) : 0.0) +
                            (b.open() ? std::fabs(from_bf16(b.hi) - from_bf16(b.lo)) : 0.0);
        const double da = 3.0 * kStep * (std::fabs(va * c) + std::fabs(vb * s)) + room;
        const double db = 3.0 * kStep * (std::fabs(va * s) + std::fabs(vb * c)) + room;
        a = spread(va * c - vb * s, da);
        b = spread(va * s + vb * c, db);
    }
}

// Every row the block quant may give for a block with open values: the middle one first, then the others (at most 5 open).
template <typename Fn>
bool any_block(const Spread* x, Fn&& fits) {
    std::vector<int> open;
    uint16_t         in[32], out[32];
    for (int i = 0; i < 32; ++i) {
        in[i] = x[i].mid;
        if (x[i].open() && open.size() < 5u) open.push_back(i);
    }
    block_quant(in, out);
    if (fits(out)) return true;
    for (uint32_t pick = 0; pick < (1u << open.size()) && !open.empty(); ++pick) {
        for (size_t k = 0; k < open.size(); ++k) in[open[k]] = (pick >> k) & 1u ? x[open[k]].hi : x[open[k]].lo;
        block_quant(in, out);
        if (fits(out)) return true;
    }
    return false;
}

}  // namespace plain
