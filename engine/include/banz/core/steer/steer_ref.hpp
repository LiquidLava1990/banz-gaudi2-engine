// Common core: the CPU form of the steer kernel (tpc_kernels/banz_steer_project_bf16.c), lane for lane, so a host
// test, the simulator check (kernels/tests/steer_project) and the card split proof all hold one oracle. Header only,
// no switch.
//
// What the kernel does to each row r of a [rows, H] BF16 block (row = chat * hc_streams + stream):
//   g = gate[r / hc]; nothing happens when g or strength is 0 or not finite.
//   pass 1: dot = <h, v> (and <h, p>, <h, h>, <v, v> when asked) in 128 FP32 lanes (two halves of 64), one multiply
//           add per lane per 128 columns, then the two halves added and a butterfly over the 64 lanes in the order
//           16, 32, 8, 4, 2, 1 (dual groups, then groups, then the shuffles), so every lane holds the same sum.
//   gate:   no probe: 1; ramp: clamp((score - thr_off) * inv_span, 0, 1); latch: score >= (prev ? thr_off : thr_on),
//           with prev read once per chat before stream 0 writes the new latch.
//   delta = add ? s : -s * dot with s = (g * strength) * gate; keep the norm: scale = |h| / |h + delta v| through a
//           three step Newton rsqrt from the 0x5F3759DF guess.
//   pass 2: h = bf16_rhne(fma(v, delta, h) * scale) in place.
// Inputs outside the finite range count as 0 in pass 1 (the kernel's sanitize); pass 2 reads raw values.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace banz::core::steer {

inline constexpr uint32_t kFlagAdd          = 1u;
inline constexpr uint32_t kFlagPreserveNorm = 2u;
inline constexpr uint32_t kFlagProbe        = 4u;
inline constexpr uint32_t kFlagRamp         = 8u;
inline constexpr uint32_t kKernelFlags      = 15u;  // the bits the kernel reads

inline float bf16_f32(uint16_t b) noexcept {
    const uint32_t u = uint32_t(b) << 16;
    float          f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint16_t f32_bf16_rhne(float f) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) return uint16_t(((u >> 16) & 0x8000u) | 0x7FC0u);
    return uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

inline uint32_t f32_bits(float f) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &f, 4);
    return u;
}

inline float bits_f32(uint32_t u) noexcept {
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline bool finite_f32(float f) noexcept {
    return (f32_bits(f) & 0x7F800000u) != 0x7F800000u;
}

inline float sanitize(float f) noexcept {
    return finite_f32(f) ? f : 0.0f;
}

// The kernel's rsqrt: guard x > 0 else 1, the integer guess, three Newton steps y = y * (1.5 - (0.5x * y) * y).
inline float rsqrt_nr3(float x) noexcept {
    const float safe = x > 0.0f ? x : 1.0f;
    float       y    = bits_f32(0x5F3759DFu - (f32_bits(safe) >> 1));
    const float hx   = 0.5f * safe;
    for (int i = 0; i < 3; ++i) y = y * std::fma(-hx * y, y, 1.5f);
    return y;
}

// The butterfly of the kernel's lane sum: x += x[lane ^ k] for k in 16, 32, 8, 4, 2, 1; lane 0 is the sum.
inline float lane_sum(std::array<float, 64> x) noexcept {
    static constexpr int kOrder[6] = {16, 32, 8, 4, 2, 1};
    for (int k : kOrder) {
        std::array<float, 64> y{};
        for (int l = 0; l < 64; ++l) y[size_t(l)] = x[size_t(l)] + x[size_t(l ^ k)];
        x = y;
    }
    return x[0];
}

struct Sums {
    float dot_v = 0.0f, dot_p = 0.0f, norm_h = 0.0f, norm_v = 0.0f;
};

// Pass 1 over one row: 128 lanes, column c of chunk base b sits in lane c - b; the tail lanes hold 0.
inline Sums row_sums(const uint16_t* h, const uint16_t* v, const uint16_t* p, int H, bool norms, bool probe) noexcept {
    std::array<float, 128> dv{}, dp{}, nh{}, nv{};
    for (int c = 0; c < H; c += 128) {
        const int valid = std::min(128, H - c);
        for (int l = 0; l < valid; ++l) {
            const float hf = sanitize(bf16_f32(h[c + l]));
            const float vf = sanitize(bf16_f32(v[c + l]));
            dv[size_t(l)]  = std::fma(hf, vf, dv[size_t(l)]);
            if (norms) {
                nh[size_t(l)] = std::fma(hf, hf, nh[size_t(l)]);
                nv[size_t(l)] = std::fma(vf, vf, nv[size_t(l)]);
            }
            if (probe) dp[size_t(l)] = std::fma(hf, sanitize(bf16_f32(p[c + l])), dp[size_t(l)]);
        }
    }
    const auto fold = [](const std::array<float, 128>& a) {
        std::array<float, 64> x{};
        for (size_t l = 0; l < 64; ++l) x[l] = a[l] + a[l + 64];
        return lane_sum(x);
    };
    Sums s;
    s.dot_v = fold(dv);
    if (probe) s.dot_p = fold(dp);
    if (norms) {
        s.norm_h = fold(nh);
        s.norm_v = fold(nv);
    }
    return s;
}

// One launch's scalars, as the kernel takes them in SRF 0 to 8.
struct Scalars {
    int32_t  H          = 0;
    int32_t  rows       = 0;
    int32_t  hc_streams = 1;
    uint32_t flags      = 0u;
    float    strength   = 0.0f;
    float    probe_bias = 0.0f;
    float    thr_on     = 0.0f;
    float    thr_off    = 0.0f;
    float    inv_span   = 0.0f;
};

inline float norm_scale(const Sums& s, float delta) noexcept {
    const float new_norm = std::max(std::fma(delta, std::fma(delta, s.norm_v, 2.0f * s.dot_v), s.norm_h), 1e-12f);
    const float sqrt_h   = s.norm_h * rsqrt_nr3(s.norm_h);
    return s.norm_h > 1e-12f ? sqrt_h * rsqrt_nr3(new_norm) : 1.0f;
}

// The gate of one row: 1 without a probe; the ramp; or the latch (prev read once per chat, stream 0 writes it).
inline float row_gate(const Scalars& k, float dot_p, int chat, int stream, int& cached_chat, int& cached_prev,
                      std::vector<int32_t>& latch) noexcept {
    if ((k.flags & kFlagProbe) == 0u) return 1.0f;
    const float score = dot_p + k.probe_bias;
    if ((k.flags & kFlagRamp) != 0u) return std::min(std::max((score - k.thr_off) * k.inv_span, 0.0f), 1.0f);
    const bool have = size_t(chat) < latch.size();
    if (chat != cached_chat) {
        cached_prev = have ? latch[size_t(chat)] : 0;
        cached_chat = chat;
    }
    const bool on = score >= (cached_prev != 0 ? k.thr_off : k.thr_on);
    if (stream == 0 && have) latch[size_t(chat)] = on ? 1 : 0;
    return on ? 1.0f : 0.0f;
}

// One TPC's box of the kernel: rows [row_begin, row_end) of a [rows, H] block in place, with its own latch cache
// (as each TPC holds its own). `gate` and `latch` hold one value a chat; `v` and `p` H values each (`p` may be empty
// without a probe).
inline void apply_range(const Scalars& k, std::vector<uint16_t>& hidden, const std::vector<uint16_t>& v,
                        const std::vector<uint16_t>& p, const std::vector<float>& gate, std::vector<int32_t>& latch,
                        int row_begin, int row_end) {
    if (k.H <= 0 || k.rows <= 0 || k.hc_streams <= 0 || gate.empty()) return;
    const bool add   = (k.flags & kFlagAdd) != 0u;
    const bool norms = (k.flags & kFlagPreserveNorm) != 0u;
    const bool probe = (k.flags & kFlagProbe) != 0u;
    int        cached_chat = -1, cached_prev = 0;
    for (int row = std::max(row_begin, 0); row < std::min(row_end, k.rows); ++row) {
        const int chat = row / k.hc_streams, stream = row % k.hc_streams;
        if (size_t(chat) >= gate.size()) continue;
        const float g = gate[size_t(chat)];
        if (!finite_f32(g) || g == 0.0f || !finite_f32(k.strength) || k.strength == 0.0f) continue;
        uint16_t*   h = hidden.data() + size_t(row) * size_t(k.H);
        const Sums  s = row_sums(h, v.data(), probe ? p.data() : nullptr, k.H, norms, probe);
        const float m = row_gate(k, s.dot_p, chat, stream, cached_chat, cached_prev, latch);
        const float eff   = sanitize((g * k.strength) * m);
        const float delta = add ? eff : (-eff * s.dot_v);
        const float scale = (norms && eff != 0.0f) ? norm_scale(s, delta) : 1.0f;
        // pass 2 runs for every row whose chat is on, also when the latch is off (eff 0): it then stores each value
        // back through the FP32 round trip, which leaves finite values and infinities as they were and makes a NaN
        // the canonical one
        for (int c = 0; c < k.H; ++c) {
            const float hv = bf16_f32(h[c]);
            h[c] = f32_bf16_rhne(eff == 0.0f ? hv : std::fma(bf16_f32(v[size_t(c)]), delta, hv) * scale);
        }
    }
}

// The whole block as one box.
inline void apply(const Scalars& k, std::vector<uint16_t>& hidden, const std::vector<uint16_t>& v,
                  const std::vector<uint16_t>& p, const std::vector<float>& gate, std::vector<int32_t>& latch) {
    apply_range(k, hidden, v, p, gate, latch, 0, k.rows);
}

}  // namespace banz::core::steer
