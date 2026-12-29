// The EP4 pack launch of a 6 row step for the kernel simulator checks (ep4_lu, pack_counts): real shapes, random rows and
// picks, a config with every place set. Uses sim_ab.hpp.
#pragma once

#include <cstdint>
#include <random>
#include <vector>

#include "sim_ab.hpp"

namespace packcase {

using tsim::Dt;

struct PackShape {
    uint32_t rows, k_sram, same;  // same: percent of picks drawn from eight experts (many rows an expert)
    uint32_t rank;
};

inline std::vector<int32_t> pack_config(const PackShape& c) {
    std::vector<int32_t> cfg(256u, -1);
    const uint32_t n_w2 = c.k_sram / 2u;
    for (uint32_t s = 0u; s < c.k_sram; ++s) {
        cfg[s]       = int32_t(64u * 2u * s);
        cfg[36u + s] = int32_t(64u * (2u * s + 1u));
    }
    for (uint32_t p = 0u; p < n_w2; ++p) {
        cfg[72u + p] = int32_t(64u * (2u * c.k_sram + 2u * p));
        cfg[90u + p] = int32_t(64u * (2u * c.k_sram + 2u * p + 1u));
    }
    for (uint32_t i = 108u; i <= 130u; ++i) cfg[i] = int32_t(0x01000000u + i * 4096u);  // base addresses and strides
    cfg[125] = int32_t(c.k_sram);
    cfg[131] = int32_t(n_w2);
    cfg[132] = int32_t(c.k_sram);
    cfg[133] = 96;
    cfg[134] = int32_t(c.rank);
    cfg[135] = 4;
    cfg[136] = 1;
    cfg[137] = 0;
    cfg[197] = 0;
    return cfg;
}

inline void build_pack(simab::Bench& b, std::mt19937& g, const PackShape& c) {
    constexpr uint32_t H = 5120u, J = 6u;
    const uint32_t     R = c.rows, K = c.k_sram;
    std::vector<uint8_t> x(size_t(H) * R);
    for (size_t i = 0u; i < x.size(); ++i) {
        const uint8_t v = uint8_t(i < 512u ? i : g());      // every byte value in both halves of a tile
        x[i]            = (v & 0x7Fu) == 0x7Fu ? 0x7Eu : v;  // the row quant clips, it never writes FP8 NaN
    }
    std::vector<int32_t> idx(size_t(J) * R);
    for (auto& v : idx) v = g() % 100u < c.same ? int32_t((g() % 8u) * 4u + c.rank) : int32_t(g() % 384u);
    std::uniform_real_distribution<float> u(0.01f, 1.0f);
    std::vector<float> w(size_t(J) * R), sx(size_t(64u) * R);
    for (auto& v : w) v = u(g);
    for (auto& v : sx) v = u(g);
    b.launch.tensors = {simab::ten(simab::add_vec(b, x, false), Dt::U8, {H, R}),
                        simab::ten(simab::add_vec(b, idx, false), Dt::I32, {J, R}),
                        simab::ten(simab::add_vec(b, w, false), Dt::F32, {J, R}),
                        simab::ten(simab::add_vec(b, sx, false), Dt::F32, {64u, R}),
                        simab::ten(simab::add_vec(b, std::vector<int32_t>(R, 1), false), Dt::I32, {R}),
                        simab::ten(simab::add_out(b, size_t(H) * 8u * K), Dt::F8_143, {H, 8u, K}),
                        simab::ten(simab::add_out(b, size_t(256u) * K), Dt::I32, {64u, K}),
                        simab::ten(simab::add_out(b, size_t(256u) * K), Dt::F32, {64u, K}),
                        simab::ten(simab::add_out(b, size_t(256u) * K), Dt::F32, {64u, K}),
                        simab::ten(simab::add_out(b, size_t(256u) * J * R), Dt::I32, {64u, J, R}),
                        simab::ten(simab::add_out(b, 512u), Dt::I32, {64u, 2u}),
                        simab::ten(simab::add_out(b, size_t(256u) * 3u * K), Dt::I32, {64u * 3u * K}),
                        simab::ten(simab::add_vec(b, pack_config(c), false), Dt::I32, {256u}),
                        simab::ten(simab::add_out(b, 256u), Dt::I32, {64u})};
    b.launch.srfs = {0u, 0u};
    b.launch.grid = {24, 1, 1, 1, 1};
}

}  // namespace packcase
