// Routings for the list route simulator check: recorded router picks, synthetic picks (uniform, skewed, all to one
// expert, empty), every card layout, M variant tables of the superset chain and random ones, step rows below the
// bucket, and planted faults (bad ids, weights that are not finite, counts above the largest M, malformed variant
// tables, bad parameters, sizes and step rows).
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <set>
#include <string>
#include <vector>

#include "list_route_ref.hpp"

namespace lrcase {

using Rng = std::mt19937;

struct Routing {
    lrref::Launch l;
    std::string layout;  // TP (every expert local: TP1, TP2, TP4, TP8), EP<w>s strided, EP<w>b blocked
};

// Recorded router picks: dumps of `rows` rows each, `top_k` ids and weights a row (make_real_picks.py).
struct RealPicks {
    uint32_t top_k = 0, n_experts = 0;
    std::vector<uint32_t> dump_rows;
    std::vector<int32_t> ids;
    std::vector<float> w;
};

inline bool load_real(const std::string& path, RealPicks& rp) {
    std::ifstream f(path, std::ios::binary);
    uint32_t head[4] = {};
    if (!f.read(reinterpret_cast<char*>(head), sizeof(head)) || head[0] != 0x3150524Cu) return false;  // "LRP1"
    rp.top_k = head[1], rp.n_experts = head[2];
    rp.dump_rows.resize(head[3]);
    f.read(reinterpret_cast<char*>(rp.dump_rows.data()), std::streamsize(head[3] * 4));
    size_t rows = 0;
    for (uint32_t n : rp.dump_rows) rows += n;
    rp.ids.resize(rows * rp.top_k);
    rp.w.resize(rows * rp.top_k);
    f.read(reinterpret_cast<char*>(rp.ids.data()), std::streamsize(rp.ids.size() * 4));
    f.read(reinterpret_cast<char*>(rp.w.data()), std::streamsize(rp.w.size() * 4));
    return bool(f) && rows > 0;
}

inline uint32_t bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
inline uint32_t pick(Rng& g, uint32_t n) { return n == 0 ? 0 : uint32_t(g() % n); }

// Expert count and picks a row of the synthetic models (no model is named; the shapes span 1 to 16 picks).
struct Model { int32_t n_experts, top_k; };
inline constexpr Model kModels[] = {{384, 6}, {256, 8}, {128, 8}, {64, 4}, {512, 10}, {32, 2}, {16, 1}, {160, 16}};

// Placement of one card: TP keeps every expert, EP splits them strided or blocked over 2, 4 or 8 cards.
inline void place(Rng& g, Routing& rt, bool ep_only) {
    lrref::Launch& l = rt.l;
    const int32_t worlds[] = {2, 4, 8};
    const uint32_t kind = ep_only ? 1u + pick(g, 2) : pick(g, 3);
    if (kind == 0 && l.n_experts <= int32_t(lrref::kMaxLocal)) {
        l.n_local = l.n_experts, l.base = 0, l.stride = 1, rt.layout = "TP";
        return;
    }
    int32_t world = worlds[pick(g, 3)];
    while (l.n_experts % world != 0) world /= 2;
    const int32_t rank = int32_t(pick(g, uint32_t(world)));
    l.n_local = l.n_experts / world;
    const bool strided = kind != 2;
    l.base = strided ? rank : rank * l.n_local;
    l.stride = strided ? world : 1;
    rt.layout = "EP" + std::to_string(world) + (strided ? "s" : "b");
}

// Variant table rows {M, job base, job stride, row base, row stride} for the M values `ms` (ascending): variant major
// (every expert of variant 0, then of variant 1) or expert major (the variants of expert 0, then of expert 1), with
// `gap` unused jobs and rows between neighbours.
inline void place_variants(lrref::Launch& l, const std::vector<int32_t>& ms, bool variant_major, int32_t gap) {
    const int32_t nv = int32_t(ms.size());
    int32_t m_sum = 0;
    for (int32_t m : ms) m_sum += m;
    l.variants.clear();
    int32_t rows_before = 0;
    for (int32_t v = 0; v < nv; ++v) {
        const int32_t m = ms[size_t(v)];
        if (variant_major)
            l.variants.insert(l.variants.end(), {m, v * (l.n_local + gap), 1, rows_before * l.n_local, m + gap});
        else
            l.variants.insert(l.variants.end(), {m, v, nv + gap, rows_before, m_sum + gap});
        rows_before += m + gap;
    }
    l.d.var0 = 5, l.d.var1 = uint32_t(nv);
}

// Jobs the variant table addresses: one past its largest job index.
inline uint32_t jobs_needed(const lrref::Launch& l) {
    int64_t top = 0;
    for (uint32_t v = 0; v < l.d.var1; ++v) {
        const int32_t* f = &l.variants[size_t(v) * l.d.var0];
        top = std::max<int64_t>(top, f[1] + int64_t(l.n_local - 1) * f[2] + 1);
    }
    return uint32_t(top);
}

// The superset chain of the firmware list: every local expert has a small job (M 8) and one that holds every row.
inline void superset_variants(Rng& g, lrref::Launch& l, int32_t m_big) {
    std::vector<int32_t> ms;
    if (m_big > 8) ms.push_back(8);
    ms.push_back(m_big);
    place_variants(l, ms, (g() & 1u) != 0, 0);
}

// One to four variants of random ascending M ending at m_big, either placement, gaps of 0 to 2.
inline void random_variants(Rng& g, lrref::Launch& l, int32_t m_big) {
    const int32_t steps[] = {1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192};
    std::set<int32_t> pick_ms;
    for (uint32_t n = pick(g, 4); n > 0; --n) {
        const int32_t m = steps[pick(g, 15)];
        if (m < m_big) pick_ms.insert(m);
    }
    std::vector<int32_t> ms(pick_ms.begin(), pick_ms.end());
    ms.push_back(m_big);
    place_variants(l, ms, (g() & 1u) != 0, int32_t(pick(g, 3)));
}

// Tensor sizes: the needed ones, sometimes with slack the kernel must leave alone.
inline void size_tensors(Rng& g, lrref::Launch& l, int32_t m_max) {
    auto slack = [&g]() { return (g() % 3u == 0u) ? 1u + pick(g, 3) : 0u; };
    lrref::Dims& d = l.d;
    d.ids0 = uint32_t(l.top_k) + slack(), d.ids1 = uint32_t(l.rows) + slack();
    d.w0 = uint32_t(l.top_k) + slack(), d.w1 = uint32_t(l.rows) + slack();
    d.sr0 = uint32_t(l.top_k) + slack(), d.sr1 = uint32_t(l.rows) + slack();
    d.tok0 = d.tw0 = uint32_t(m_max) + slack();
    d.tok1 = d.tw1 = jobs_needed(l) + slack();
    d.list0 = 16 + (d.tok1 + 1) / 2 + slack();
    d.live0 = 1 + slack();
    l.ids.assign(size_t(d.ids0) * d.ids1, -7);
    l.w.assign(size_t(d.w0) * d.w1, bits(std::numeric_limits<float>::quiet_NaN()));  // never read
}

inline void set_pick(lrref::Launch& l, uint32_t r, uint32_t k, int32_t id, uint32_t wbits) {
    l.ids[size_t(r) * l.d.ids0 + k] = id;
    l.w[size_t(r) * l.d.w0 + k] = wbits;
}

// A weight as a router gives it, now and then zero, negative or tiny (valid: copied as they are).
inline uint32_t weight(Rng& g) {
    const uint32_t u = pick(g, 200);
    if (u == 0) return 0u;
    if (u == 1) return bits(-0.25f);
    if (u == 2) return 0x00000003u;  // a denormal
    return bits(std::uniform_real_distribution<float>(0.01f, 0.5f)(g));
}

// Rows at or past the step's rows hold ids no card may read (an error if read) and weights that are not finite.
inline void poison_tail(lrref::Launch& l) {
    for (uint32_t r = uint32_t(std::max(l.step_rows, 0)); r < l.d.ids1; ++r)
        for (uint32_t k = 0; k < l.d.ids0; ++k) l.ids[size_t(r) * l.d.ids0 + k] = l.n_experts + 7;
    for (uint32_t r = uint32_t(std::max(l.step_rows, 0)); r < l.d.w1; ++r)
        for (uint32_t k = 0; k < l.d.w0; ++k) l.w[size_t(r) * l.d.w0 + k] = 0x7FC00000u;
}

}  // namespace lrcase
