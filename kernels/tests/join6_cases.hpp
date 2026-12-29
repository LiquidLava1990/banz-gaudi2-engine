// The launches of the joined 6 row expert program (unpack, SwiGLU, shared mid) its simulator checks run: join6_ccv
// (same bytes) and ep4_lu (the K-permuted build).
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <limits>
#include <random>

#include "sim_ab.hpp"

namespace join6 {

using tsim::Dt;

constexpr float kInf = std::numeric_limits<float>::infinity();
constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();

struct Case {
    std::string                                        name;
    uint32_t                                           mode  = 0u;
    bool                                               write = true;
    uint32_t                                           box0  = 1u;  // engine box size along dim 0
    std::function<void(simab::Bench&, std::mt19937&)> build;
};

inline uint32_t f32_bits(float f) {
    uint32_t u = 0u;
    std::memcpy(&u, &f, 4u);
    return u;
}

// ---- mode 0: the unpack ----

enum class Fill : uint8_t { kCodes, kRandom };

struct DeqShape {
    uint32_t                         k, n, parts, part_cols, experts, out_b;
    int32_t                          slot_base, batch;
    std::vector<std::pair<int, int>> meta;  // slot -> expert
    Fill                             fill     = Fill::kRandom;
    bool                             shared_w = false;  // packed weights of the experts overlap, 256 B apart
};

inline uint8_t pick_cc(std::mt19937& g) {
    const uint32_t r = g() % 100u;
    if (r < 70u) return uint8_t(120u + g() % 21u);
    if (r < 80u) return 254u;
    if (r < 85u) return 255u;
    if (r < 90u) return uint8_t(g() % 13u);
    return uint8_t(g() & 0xffu);
}

inline uint8_t pick_raw(std::mt19937& g, uint8_t cc) {
    const uint32_t r = g() % 100u;
    if (r < 60u) return uint8_t(std::max(0, int(cc) - int(g() % 21u)));
    if (r < 70u) return 255u;
    if (r < 80u) return uint8_t(std::min(255, int(cc) + 1 + int(g() % 5u)));
    return uint8_t(g() & 0xffu);
}

inline tsim::Tensor strided4(uint32_t d0, uint32_t d1, uint32_t d2, uint32_t d3, uint32_t gap) {
    tsim::Tensor t;
    t.dt     = Dt::U8;
    t.rank   = 4;
    t.size   = {d0, d1, d2, d3, 1};
    t.stride = {1, d0, d0 * d1, d0 * d1 * d2 + gap, 0};
    return t;
}

inline size_t scale_at(const tsim::Tensor& sc, const DeqShape& c, uint32_t e, uint32_t col, uint32_t blk) {
    const uint32_t part = (c.parts > 1u && col >= c.part_cols) ? 1u : 0u;
    const uint32_t cn   = col - part * c.part_cols;
    return size_t(blk) + size_t(cn) * sc.stride[1] + size_t(part) * sc.stride[2] + size_t(e) * sc.stride[3];
}

// Codes fill: column col of expert e has code (col + 97 e) mod 256; its blocks walk the raw bytes from a start the
// column's group of 256 moves on, so every code meets every raw byte; the packed bytes hold every nibble in both
// places. Random fill: codes and raw bytes weighted to the edges.
inline void fill_deq(simab::Bench& b, std::mt19937& g, const DeqShape& c, const tsim::Tensor& pk, const tsim::Tensor& sc,
              int r_cc) {
    uint8_t* rp = b.mem.regions[size_t(pk.region)].data();
    uint8_t* rs = b.mem.regions[size_t(sc.region)].data();
    uint8_t* rc = b.mem.regions[size_t(r_cc)].data();
    for (size_t i = 0u; i < b.mem.regions[size_t(pk.region)].bytes; ++i) {
        const uint32_t j = uint32_t(i + (i >> 12u)) & 15u;
        rp[i]            = c.fill == Fill::kCodes ? uint8_t(j | ((15u - j) << 4u)) : uint8_t(g() & 0xffu);
    }
    const uint32_t blocks = c.k / 32u;
    for (uint32_t e = 0u; e < c.experts; ++e) {
        for (uint32_t col = 0u; col < c.n; ++col) {
            const size_t  at = size_t(e) * c.n + col;
            const uint8_t cc = c.fill == Fill::kCodes ? uint8_t((col + 97u * e) & 0xffu) : pick_cc(g);
            rc[at]           = cc;
            const uint32_t start = (col / 256u) * blocks + 31u * e;
            for (uint32_t blk = 0u; blk < blocks; ++blk) {
                rs[scale_at(sc, c, e, col, blk)] =
                    c.fill == Fill::kCodes ? uint8_t((start + blk) & 0xffu) : pick_raw(g, cc);
            }
        }
    }
}

inline void build_deq(simab::Bench& b, std::mt19937& g, const DeqShape& c) {
    tsim::Tensor pk = strided4(c.k / 2u, c.part_cols, c.parts, c.experts, 4096u);
    if (c.shared_w) pk.stride[3] = 256u;  // experts overlap, 256 B apart (a 0 stride reads as dense)
    tsim::Tensor sc = strided4(c.k / 32u, c.part_cols, c.parts, c.experts, 512u);
    const size_t pk_bytes = c.shared_w ? size_t(pk.stride[2]) * pk.size[2] + size_t(256u) * pk.size[3] + 4096u : size_t(pk.stride[3]) * pk.size[3];
    pk.region        = b.mem.add(pk_bytes, false, 0);
    sc.region        = b.mem.add(size_t(sc.stride[3]) * sc.size[3], false, 0);
    const int r_cc   = b.mem.add(size_t(c.n) * c.experts + 64u, false, 0);  // u8 scalar loads fetch 4 bytes
    const int r_meta = b.mem.add(64u * 2u * 4u, false, 0);
    const int r_out  = simab::add_out(b, size_t(c.k) * c.n * c.out_b);
    fill_deq(b, g, c, pk, sc, r_cc);
    std::vector<int32_t> meta(128u, -1);
    for (const auto& p : c.meta) meta[size_t(p.first)] = p.second;
    std::memcpy(b.mem.regions[size_t(r_meta)].data(), meta.data(), 128u * 4u);
    b.launch.tensors = {pk, sc, simab::ten(r_cc, Dt::U8, {c.n, c.experts}), simab::ten(r_meta, Dt::I32, {64u, 2u}),
                        simab::ten(r_out, Dt::F8_143, {c.k, c.n, c.out_b})};
    b.launch.srfs = {uint32_t(c.slot_base), uint32_t(c.batch)};
    b.launch.grid = {24, 1, 1, 1, 1};
}

// ---- values with edges (modes 1 and 2) ----

inline uint16_t bf16_val(std::mt19937& g, float span) {
    static constexpr uint16_t kEdges[] = {0x0000u, 0x8000u, 0x7F80u, 0xFF80u, 0x7FC1u, 0x7F7Fu, 0x0001u};
    const uint32_t            r        = g() % 1000u;
    if (r < 14u) return kEdges[r / 2u];
    if (r < 20u) return uint16_t(0x8000u | (g() & 0x007Fu));
    std::uniform_real_distribution<float> u(-span, span);
    return simab::to_bf16(u(g));
}

inline float scale_val(std::mt19937& g) {
    static constexpr float kEdges[] = {0.0f, -0.0f, kInf, kNaN, 1.0e-40f, 3.0e38f};
    const uint32_t         r        = g() % 1000u;
    if (r < 12u) return kEdges[r / 2u];
    if (r < 700u) return std::ldexp(1.0f, int(g() % 17u) - 8);
    std::uniform_real_distribution<float> u(0.01f, 4.0f);
    return u(g);
}

template <typename T, typename F>
int add_gen(simab::Bench& b, size_t n, F gen) {
    std::vector<T> v(n);
    for (auto& x : v) x = gen();
    return simab::add_vec(b, v, false);
}

// ---- mode 1: SwiGLU ----

struct SwShape {
    uint32_t inter, mcap, k, experts, k_off, k_chunk;
    float    limit;
    uint32_t flags;
    bool     as3d;
};

inline std::vector<int32_t> sw_meta(std::mt19937& g, uint32_t experts, uint32_t k) {
    std::vector<int32_t> meta(128u, -1);
    for (uint32_t s = 0u; s < 64u; ++s) {
        const uint32_t r = g() % 10u;
        meta[s]          = r < 8u ? int32_t(g() % experts) : -1;  // row 0: local expert
        meta[64u + s]    = r < 9u ? int32_t(g() % k) : -1;        // row 1: compact slot
    }
    return meta;
}

inline void build_sw(simab::Bench& b, std::mt19937& g, const SwShape& c) {
    const uint32_t I = c.inter, M = c.mcap, K = c.k;
    const int ry  = add_gen<uint16_t>(b, size_t(2u * I) * M * K, [&] { return bf16_val(g, 6.0f); });
    const int rcs = add_gen<float>(b, size_t(2u * I) * c.experts, [&] { return scale_val(g); });
    std::vector<int32_t> cnt(size_t(64u) * K, 0);
    for (uint32_t e = 0u; e < K; ++e) {
        const uint32_t r = g() % 10u;
        cnt[size_t(64u) * e] = r < 6u ? int32_t(1u + g() % M) : (r < 8u ? int32_t(M + 1u + g() % 4u) : (r < 9u ? 0 : -3));
    }
    std::uniform_real_distribution<float> uw(0.0f, 1.0f);
    const int rcnt  = simab::add_vec(b, cnt, false);
    const int rtw   = add_gen<float>(b, size_t(64u) * K, [&] { return (g() % 50u == 0u) ? kNaN : uw(g); });
    const int rsx   = add_gen<float>(b, size_t(64u) * K, [&] { return scale_val(g); });
    const int rmeta = simab::add_vec(b, sw_meta(g, c.experts, K), false);
    const int ract  = simab::add_out(b, size_t(I) * M * K);
    const int ras   = simab::add_out(b, size_t(64u) * (c.as3d ? M : 1u) * K * 4u);
    b.launch.tensors = {simab::ten(ry, Dt::BF16, {2u * I, M, K}), simab::ten(rcs, Dt::F32, {2u * I, c.experts}),
                        simab::ten(rcnt, Dt::I32, {64u, K}), simab::ten(rtw, Dt::F32, {64u, K}),
                        simab::ten(rsx, Dt::F32, {64u, K}), simab::ten(rmeta, Dt::I32, {64u, 2u}),
                        simab::ten(ract, Dt::F8_143, {I, M, K}),
                        c.as3d ? simab::ten(ras, Dt::F32, {64u, M, K}) : simab::ten(ras, Dt::F32, {64u, K})};
    b.launch.srfs = {f32_bits(c.limit), c.k_off, c.k_chunk, c.flags};
    b.launch.grid = {c.k_chunk, 1, 1, 1, 1};
}

// ---- mode 2: shared expert mid ----

struct MidShape {
    uint32_t inter, rows;
    float    limit;
    uint32_t flags;
    int32_t  rows_srf, inter_srf;
};

inline void build_mid(simab::Bench& b, std::mt19937& g, const MidShape& c) {
    const uint32_t I = c.inter, T = c.rows;
    const int rgu  = add_gen<uint16_t>(b, size_t(2u * I) * T, [&] { return bf16_val(g, 40.0f); });
    const int rrs  = add_gen<float>(b, T, [&] { return scale_val(g); });
    const int rcs  = add_gen<float>(b, size_t(2u * I), [&] { return scale_val(g); });
    const int rout = simab::add_out(b, size_t(I) * T);
    const int rsc  = simab::add_out(b, size_t(T) * 4u);
    b.launch.tensors = {simab::ten(rgu, Dt::BF16, {2u * I, T}), simab::ten(rrs, Dt::F32, {T}),
                        simab::ten(rcs, Dt::F32, {2u * I}), simab::ten(rout, Dt::F8_143, {I, T}),
                        simab::ten(rsc, Dt::F32, {T})};
    b.launch.srfs = {f32_bits(c.limit), uint32_t(c.rows_srf), uint32_t(c.inter_srf), c.flags};
    b.launch.grid = {T, 1, 1, 1, 1};
}

// ---- cases ----

inline void add_deq_cases(std::vector<Case>& v) {
    auto deq = [&v](const char* nm, DeqShape s, bool writes = true) {
        v.push_back({std::string("deq_") + nm, 0u, writes, 1u, [s](simab::Bench& b, std::mt19937& g) {
                         build_deq(b, g, s);
                     }});
    };
    deq("codes_w13", {5120, 4608, 2, 2304, 3, 1, 5, 1, {{5, 2}}, Fill::kCodes});
    deq("codes_w2_pair", {2304, 5120, 1, 5120, 3, 2, 10, 2, {{10, 1}, {11, 2}}, Fill::kCodes});
    deq("w13_e2", {5120, 4608, 2, 2304, 3, 1, 5, 1, {{5, 2}}});
    deq("w13_empty_slot", {5120, 4608, 2, 2304, 3, 1, 7, 1, {{8, 1}}}, false);
    deq("w2_pair", {2304, 5120, 1, 5120, 3, 2, 10, 2, {{10, 1}, {11, 2}}});
    deq("w2_hole_first", {2304, 5120, 1, 5120, 3, 2, 20, 2, {{21, 0}}});
    deq("w2_tail_slot", {2304, 5120, 1, 5120, 3, 2, 63, 2, {{63, 1}}});
    deq("k576_n1022", {576, 1022, 1, 1022, 1, 1, 0, 1, {{0, 0}}});
    deq("k64_batch2", {64, 1024, 1, 1024, 2, 2, 3, 2, {{3, 1}, {4, 0}}});
    // Live shape of a busy step: 96 local experts, 8 filled slots a launch, slots 0 to 35 over the stage list,
    // a new expert at every slot, the last expert (95, the end of the code table) included.
    const std::vector<std::pair<int, int>> busy = {{0, 7}, {1, 95}, {2, 3}, {3, 64}, {4, 12}, {5, 94}, {6, 0},
        {7, 51}, {8, 33}, {9, 95}, {10, 2}, {11, 88}, {12, 47}, {13, 9}, {14, 71}, {15, 20}, {16, 93}, {17, 1},
        {18, 60}, {19, 39}, {20, 82}, {21, 15}, {22, 95}, {23, 26}, {24, 77}, {25, 4}, {26, 58}, {27, 90},
        {28, 31}, {29, 66}, {30, 11}, {31, 95}, {32, 42}, {33, 86}, {34, 5}, {35, 73}};
    for (int base = 0; base < 36; base += 8) {
        const std::string w13 = "w13_96e_s" + std::to_string(base), w2 = "w2_96e_s" + std::to_string(base);
        deq(w13.c_str(), {5120, 4608, 2, 2304, 96, 8, base, 8, busy, Fill::kRandom, true});
        deq(w2.c_str(), {2304, 5120, 1, 5120, 96, 8, base, 8, busy, Fill::kRandom, true});
    }
}

inline void add_other_cases(std::vector<Case>& v) {
    auto sw = [&v](const char* nm, SwShape s) {
        v.push_back({std::string("sw_") + nm, 1u, true, 1u, [s](simab::Bench& b, std::mt19937& g) {
                         build_sw(b, g, s);
                     }});
    };
    auto mid = [&v](const char* nm, MidShape s) {
        v.push_back({std::string("mid_") + nm, 2u, true, (s.rows + 23u) / 24u, [s](simab::Bench& b, std::mt19937& g) {
                         build_mid(b, g, s);
                     }});
    };
    sw("ks18_wave_a", {2304, 8, 18, 96, 0, 12, 10.0f, 1u, false});
    sw("ks18_wave_b", {2304, 8, 18, 96, 12, 6, 10.0f, 1u, false});
    sw("ks36_wave_b_as3d", {2304, 8, 36, 96, 24, 12, 10.0f, 1u, true});
    sw("skip_tw", {2304, 8, 18, 96, 12, 6, 10.0f, 3u, false});
    mid("r6", {2304, 6, 10.0f, 0u, 6, 2304});
    mid("r6_q32_off", {2304, 6, 10.0f, 1u, 6, 2304});
    mid("r2_i6272_two_pass", {6272, 2, 10.0f, 0u, 2, 6272});
}

inline std::vector<Case> all_cases() {
    std::vector<Case> v;
    add_deq_cases(v);
    add_other_cases(v);
    return v;
}

// ---- runs ----

struct Arm {
    simab::Bench b;
    uint64_t     cycles_max = 0u;
};

inline void run_arm(const tsim::Api& api, const std::vector<uint8_t>& text, const Case& c, uint32_t seed, Arm& out) {
    std::mt19937 g(seed);
    c.build(out.b, g);
    out.b.launch.srfs.insert(out.b.launch.srfs.begin(), c.mode);  // both texts are join6 programs
    const uint32_t g0 = out.b.launch.grid[0];
    for (uint32_t x = 0u; x < g0; x += c.box0) {
        const uint64_t n = simab::run_box(api, out.b, text, x, std::min(c.box0, g0 - x));
        out.cycles_max   = std::max(out.cycles_max, n);
    }
}

}  // namespace join6
