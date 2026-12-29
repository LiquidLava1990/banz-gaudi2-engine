// SPDX-License-Identifier: Apache-2.0
// Check mode of decode scoring on the matrix engine (banz/core/key_search/idx_score_mme_check.hpp, BANZ_DECODE_IDX_MME_CHECK): the
// switch takes exactly "1"; the spread of FP4 vectors is the planted one; every launch the check calls ok (spread at
// most 10, on the grid) has every dot order free (idx_dot_order_free) on random, aligned and worst case data, and the
// worst case (three block pairs at the top, all values 6, one 0.5 in the bottom pair) is order free at 10 and not at
// 11, so 10 is the tight limit; subnormal and infinite inputs and exponents past the grid are off the grid; the
// counts of a session add up.
#include "banz/core/key_search/idx_score_mme_check.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

int g_checks   = 0;
int g_failures = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::printf("FAIL %s\n", what.c_str());
    }
}

constexpr uint32_t kDim = 128u;

uint16_t to_bf(float x) {
    uint32_t u = 0u;
    std::memcpy(&u, &x, 4u);
    u += 0x7FFFu + ((u >> 16u) & 1u);
    return uint16_t(u >> 16u);
}

struct Planted {
    int  spread = 0, base = 0;
    bool aligned = false;  // largest block first, smallest second
    bool worst = false;    // aligned, blocks at top, bottom, top, top, every value +6 but one 0.5 in the bottom block
    bool six = true;       // one 6 in every block, so the block's exponent is the planted one
};

// FP4 (E2M1) vector with block exponents spanning exactly p.spread from p.base.
std::vector<uint16_t> fp4_vector(std::mt19937& g, const Planted& p) {
    static const float kV[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const int          top   = p.base + p.spread;
    int                e[4]  = {top, p.base, p.base + int(g() % uint32_t(p.spread + 1)), p.base + int(g() % uint32_t(p.spread + 1))};
    if (p.worst) e[2] = e[3] = top;
    if (!p.aligned && !p.worst) std::shuffle(e, e + 4, g);
    std::vector<uint16_t> v(kDim);
    for (uint32_t d = 0u; d < kDim; ++d) {
        float m = (p.six && d % 32u == 0u) ? 6.0f : kV[g() % 8u];
        if (p.worst) m = d == 33u ? 0.5f : 6.0f;
        const float x = m * std::ldexp(1.0f, e[d / 32u]);
        v[d]          = to_bf(!p.worst && (g() & 1u) != 0u ? -x : x);
    }
    return v;
}

void test_switch() {
    check(banz::idx_score_mme_check_on("1") && !banz::idx_score_mme_check_on(nullptr) &&
              !banz::idx_score_mme_check_on("0") && !banz::idx_score_mme_check_on("") &&
              !banz::idx_score_mme_check_on("1 ") && !banz::idx_score_mme_check_on("true"),
          "switch: exactly \"1\" turns the check on");
}

void test_spread() {
    std::mt19937 g(17u);
    uint32_t     wrong = 0u, n = 0u;
    for (int s = 0; s <= 14; ++s) {
        for (uint32_t i = 0u; i < 200u; ++i, ++n) {
            banz::IdxMmeSpread sp;
            banz::idx_mme_spread_add(sp, fp4_vector(g, {s, -3 + int(i % 7u), false, false, true}).data(), i % 2u == 0u);
            wrong += (i % 2u == 0u ? sp.q : sp.k) == s ? 0u : 1u;
        }
    }
    std::printf("spread of planted vectors: %u of %u wrong\n", wrong, n);
    check(wrong == 0u, "the spread of a vector with a 6 in every block is the planted spread");
}

// One launch of `heads` q vectors and `keys` keys at spreads (sq, sk): ok by the check, and the dots marked.
struct LaunchOut {
    bool     ok = false;
    uint32_t marked = 0u;
};

LaunchOut launch(std::mt19937& g, int sq, int sk, Planted kind, uint32_t heads, uint32_t keys) {
    std::vector<std::vector<uint16_t>> q, k;
    banz::IdxMmeSpread                 sp;
    for (uint32_t h = 0u; h < heads; ++h) {
        q.push_back(fp4_vector(g, {sq, -4, kind.aligned, kind.worst, kind.six}));
        banz::idx_mme_spread_add(sp, q.back().data(), true);
    }
    for (uint32_t j = 0u; j < keys; ++j) {
        k.push_back(fp4_vector(g, {sk, -2, kind.aligned, kind.worst, kind.six}));
        banz::idx_mme_spread_add(sp, k.back().data(), false);
    }
    LaunchOut out;
    out.ok = sp.ok();
    for (const auto& a : q) {
        for (const auto& b : k) out.marked += banz::idx_dot_order_free(a.data(), b.data()) ? 0u : 1u;
    }
    return out;
}

void test_sound() {
    std::mt19937 g(29u);
    uint32_t     ok_launches = 0u, unsound = 0u, worst_ok = 0u, worst_at = 0u, worst_past = 0u;
    for (const Planted kind : {Planted{0, 0, false, false, true}, Planted{0, 0, false, false, false},
                               Planted{0, 0, true, false, true}, Planted{0, 0, false, true, true}}) {
        for (int sq = 0; sq <= 12; ++sq) {
            for (int sk = 0; sq + sk <= 12; ++sk) {
                const LaunchOut o = launch(g, sq, sk, kind, 8u, 64u);
                ok_launches += o.ok ? 1u : 0u;
                unsound += o.ok && o.marked > 0u ? 1u : 0u;
            }
        }
    }
    for (int sq = 0; sq <= 11; ++sq) {
        const LaunchOut at = launch(g, sq, 10 - std::min(sq, 10), {0, 0, false, true, true}, 1u, 1u);
        const LaunchOut past = launch(g, sq, 11 - sq, {0, 0, false, true, true}, 1u, 1u);
        worst_ok += sq <= 10 && at.ok ? 1u : 0u;
        worst_at += sq <= 10 && at.marked == 0u ? 1u : 0u;
        worst_past += !past.ok && past.marked == 1u ? 1u : 0u;
    }
    std::printf("launches at spread 0 to 12 called ok %u, with a marked dot %u; worst case at spread 10: ok %u and order "
                "free %u of 11; at 11: over and marked %u of 12\n",
                ok_launches, unsound, worst_ok, worst_at, worst_past);
    check(ok_launches >= 3u * 66u && unsound == 0u, "no launch the check calls ok has a marked dot");
    check(worst_ok == 11u && worst_at == 11u && worst_past == 12u,
          "the worst case is order free at spread 10 and marked at 11: 10 is the tight limit");
}

void test_grid() {
    std::mt19937             g(41u);
    std::vector<uint16_t>    v = fp4_vector(g, {2, 0, false, false, true});
    const std::vector<uint16_t> base = v;
    banz::IdxMmeSpread       a, b, c, d;
    v[5] = 0x0001u;  // subnormal
    banz::idx_mme_spread_add(a, v.data(), true);
    v    = base;
    v[9] = 0x7F80u;  // +inf
    banz::idx_mme_spread_add(b, v.data(), false);
    const std::vector<uint16_t> low = fp4_vector(g, {0, -64, false, false, true}), high = fp4_vector(g, {0, 50, false, false, true});
    banz::idx_mme_spread_add(c, low.data(), true);
    banz::idx_mme_spread_add(c, low.data(), false);
    banz::idx_mme_spread_add(d, high.data(), true);
    banz::idx_mme_spread_add(d, high.data(), false);
    banz::IdxMmeSpread e;
    banz::idx_mme_spread_add(e, base.data(), true);
    banz::idx_mme_spread_add(e, base.data(), false);
    check(!a.ok() && !b.ok() && !c.ok() && !d.ok() && e.ok(),
          "subnormal, infinite, too low and too high inputs are off the grid; normal ones are not");
}

void test_counts() {
    banz::IdxMmeCheckCounts n;
    for (const int s : {5, 10, 11, 14}) {
        banz::IdxMmeSpread sp;
        sp.q = 4, sp.k = s - 4, sp.q_lo = 0, sp.q_hi = 4, sp.k_lo = 0, sp.k_hi = s - 4;
        n.add(sp);
    }
    banz::IdxMmeSpread bad;
    bad.bad = true;
    n.add(bad);
    std::printf("%s\n", n.line().c_str());
    check(n.launches == 5u && n.over == 2u && n.off_grid == 1u && n.max_sum == 14 &&
              n.line() == "[IDX_MME_CHECK] launches=5 over_10=2 off_grid=1 max_spread=14",
          "session counts: launches, over 10, off the grid, largest spread");
}

}  // namespace

int main() {
    test_switch();
    test_spread();
    test_sound();
    test_grid();
    test_counts();
    std::printf("test_idx_score_mme_check: %d checks, %d failed\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
