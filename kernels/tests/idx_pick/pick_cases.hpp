// The score rows of the indexer pick checks in the vendor TPC simulator, shared by idx_pick/test_pick.cpp and
// key_list_squeeze/test_key_list_squeeze.cpp, plus the live select then emit run (one box a row).
// Case <layer>_<tokens>_<rows>_<data>: layer r2 (ratio 2, mode 0), r1 (ratio 1, mode 0), cs (ratio 1, mode 1, the
// candidate blocks), cl (ratio 1, mode 0 over the candidate blocks); data norm, ties (few distinct values), edge
// (NaN, +-0, -inf, subnormals, +-inf), cut (equal values across the K-th), pad (row 1 position -1). Slots past
// each row's 128 slot tile and padding rows hold 1.5e36, the old bytes idx_score leaves there.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#include "../sim_ab.hpp"

namespace pickcases {

constexpr uint32_t kTopk = 512u, kMc = 2048u, kWindow = 128u;

struct Case {
    std::string layer, data;
    uint32_t    tokens = 0u, rows = 0u, mode = 0u, ratio = 1u, use_cand = 0u, S = 0u, L = 0u, entry0 = 0u, parts = 1u;
    std::vector<int32_t>  pos, cand;
    std::vector<uint16_t> scores;
};

inline uint32_t up(uint32_t v, uint32_t m) { return (v + m - 1u) / m * m; }

inline uint32_t reach(const Case& c, int32_t pos) {
    const uint32_t C = pos < 0 ? 0u : uint32_t(pos + 1) / c.ratio, nb = (C + 7u) / 8u;
    return c.mode == 1u || c.use_cand == 0u ? C : 8u * std::min(nb, kMc);
}

inline uint16_t value(const std::string& data, std::mt19937& g, uint32_t s, uint32_t n) {
    std::normal_distribution<float> nd(0.0f, 3.0f);
    const float x = nd(g);
    if (data == "ties") return simab::to_bf16(std::round(x));
    if (data == "cut") return simab::to_bf16(s % 7u == 0u ? 4.0f : std::fmin(x, 3.5f));
    if (data == "edge") {
        static const uint16_t kOdd[] = {0x7FC0, 0x8000, 0x0000, 0xFF80, 0x7F80, 0x0001, 0x8001, 0x0040};
        if (s % 5u == 0u) return kOdd[(s / 5u + n) % 8u];
    }
    return simab::to_bf16(x);
}

inline void fill_rows(Case& c, uint32_t seed) {
    std::mt19937 g(seed * 7919u + c.tokens + c.rows);
    // Old bytes (session cc4 found 1.5e36) past each row's 128 slot tile and in padding rows, as idx_score leaves them.
    c.scores.assign(size_t(c.S) * c.rows, simab::to_bf16(1.5e36f));
    c.cand.assign(size_t(kMc) * c.rows, -1);
    for (uint32_t r = 0u; r < c.rows; ++r) {
        const int32_t  pos = c.data == "pad" && r == 1u ? -1 : int32_t(c.tokens) - int32_t(c.rows) + int32_t(r);
        const uint32_t n = std::min(reach(c, pos), c.S), C = pos < 0 ? 0u : uint32_t(pos + 1) / c.ratio;
        c.pos.push_back(pos);
        for (uint32_t s = 0u; s < n; ++s) c.scores[size_t(r) * c.S + s] = value(c.data, g, s, r);
        for (uint32_t s = n; pos >= 0 && s < std::min(up(n, 128u), c.S); ++s) c.scores[size_t(r) * c.S + s] = simab::to_bf16(-INFINITY);
        const uint32_t nb = (C + 7u) / 8u, take = std::min(nb, kMc);
        std::vector<int32_t> blocks(nb);
        for (uint32_t b = 0u; b < nb; ++b) blocks[b] = int32_t(b);
        std::shuffle(blocks.begin(), blocks.end() - (nb > 0u ? 1 : 0), g);
        std::sort(blocks.begin(), blocks.begin() + take - (take > 0u ? 1 : 0));
        if (take > 0u) blocks[take - 1u] = int32_t(nb - 1u);
        for (uint32_t j = 0u; j < take; ++j) c.cand[size_t(r) * kMc + j] = blocks[j];
    }
}

inline bool parse(const std::string& name, uint32_t seed, Case& c) {
    char layer[8] = {}, data[8] = {};
    if (std::sscanf(name.c_str(), "%7[a-z0-9]_%u_%u_%7s", layer, &c.tokens, &c.rows, data) != 4) return false;
    c.layer = layer;
    c.data = data;
    c.ratio = c.layer == "r2" ? 2u : 1u;
    c.mode = c.layer == "cs" ? 1u : 0u;
    c.use_cand = c.layer == "cl" ? 1u : 0u;
    c.L = c.mode == 1u ? kMc : kWindow + kTopk;
    c.entry0 = c.mode == 1u ? 0u : kWindow;
    c.parts = c.rows <= 6u ? 4u : c.rows <= 12u ? 2u : 1u;
    uint32_t nmax = 128u;
    for (uint32_t r = 0u; r < c.rows; ++r) nmax = std::max(nmax, reach(c, int32_t(c.tokens) - int32_t(c.rows) + int32_t(r)));
    c.S = nmax <= 2048u ? up(nmax, 128u) : up(nmax, 512u);
    fill_rows(c, seed);
    return true;
}

inline std::vector<uint32_t> srfs_select(const Case& c) { return {c.mode, c.ratio, c.use_cand, kTopk, kMc}; }
inline std::vector<uint32_t> srfs_emit(const Case& c) { return {c.mode, c.ratio, c.use_cand, c.entry0, kWindow}; }

// Live: select then emit, one box a row. Returns bundles of the slowest row's select plus emit (or, with
// `emit_only`, of its emit alone) and the list region; UINT64_MAX when an access left its region.
inline uint64_t run_live(const tsim::Api& api, const Case& c, const std::vector<uint8_t>& sel,
                         const std::vector<uint8_t>& emit, std::vector<uint8_t>& list, bool emit_only = false) {
    using tsim::Dt;
    simab::Bench b;
    const uint32_t W = 64u * ((c.S + 1023u) / 1024u), Ws = 64u * ((c.S + 16383u) / 16384u), R = c.rows;
    const int rs = simab::add_vec(b, c.scores, false), rp = simab::add_vec(b, c.pos, false);
    const int rc = simab::add_vec(b, c.cand, false);
    const int rb = b.mem.add(size_t(W) * R * 4u, true, 0), rm = b.mem.add(size_t(Ws) * R * 4u, true, 0);
    const int rt = b.mem.add(64u * R * 4u, true, 0), rl = b.mem.add(size_t(c.L) * R * 4u, true, 0x5A);
    const tsim::Tensor sc = simab::ten(rs, Dt::BF16, {c.S, R}), po = simab::ten(rp, Dt::I32, {R});
    const tsim::Tensor bi = simab::ten(rb, Dt::I32, {W, R}), su = simab::ten(rm, Dt::I32, {Ws, R});
    const tsim::Tensor me = simab::ten(rt, Dt::I32, {64u, R}), ca = simab::ten(rc, Dt::I32, {kMc, R});
    const tsim::Tensor li = simab::ten(rl, Dt::I32, {c.L, R});
    uint64_t worst = 0u;
    for (uint32_t r = 0u; r < R; ++r) {
        b.launch = {{sc, po, bi, su, me}, srfs_select(c), {1u, R, 1u, 1u, 1u}};
        b.mem.text = &sel;
        const uint64_t ns = tsim::run_box(api, b.mem, sel, b.launch, {0, int(r), 0, 0, 0}, {1, 1, 1, 1, 1}, nullptr);
        b.launch = {{po, me, bi, su, ca, li}, srfs_emit(c), {1u, R, 1u, 1u, 1u}};
        b.mem.text = &emit;
        const uint64_t ne = tsim::run_box(api, b.mem, emit, b.launch, {0, int(r), 0, 0, 0}, {1, 1, 1, 1, 1}, nullptr);
        worst = std::max(worst, emit_only ? ne : ns + ne);
    }
    b.mem.text = nullptr;
    const auto& reg = b.mem.regions[size_t(rl)];
    list.assign(reg.data(), reg.data() + reg.bytes);
    return simab::clean(b) ? worst : UINT64_MAX;
}

}  // namespace pickcases
