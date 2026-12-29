// SPDX-License-Identifier: Apache-2.0
// Check mode of decode scoring on the matrix engine, for card sessions only: BANZ_DECODE_IDX_MME_CHECK set to exactly
// "1" counts the launches whose q and key block exponents pass the limit up to which the matrix engine's scores are
// byte equal to the TPC kernel's; unset or any other value counts nothing (default). The path itself has no guard on
// the card (coordinator 12-23): byte equal up to a launch spread of 10, above it the last bit of an FP32 dot may
// differ, and a BF16 score with it only when that bit crosses a rounding edge.
// Spread of a 128 value FP4 vector (one E8M0 exponent a 32 value block): largest minus smallest
// ceil(log2(block max / 6)) over its nonzero blocks. A launch's spread s: the largest over its q heads plus the largest
// over the keys its rows read. Why 10: every value of a block with exponent e is a multiple of 2^(e - 1) and at most
// 6 x 2^e, so a dot's products are multiples of 2^g with g = q_lo + k_lo - 2 (its vectors' lowest exponents), and the
// products of a block pair are at most 36 x 2^(eq + ek). One block of each vector sits at its lowest exponent, so at
// most three block pairs reach the top 2^(q_hi + k_hi) and the fourth is at most half of it: the 128 products sum to
// at most 32 x 36 x 3.5 x 2^(s + 2) units of 2^g for s >= 1 (at s = 0 at most 18,432), 16,515,072 < 2^24 at
// s = 10 (the bound with every block at the top,
// 128 x 144 x 2^s, holds only to s = 9). Then every partial sum of every order is exact in FP32
// (banz/core/key_search/idx_score_mme.hpp, idx_dot_order_free); at s = 11 the worst case is not. The grid must stay inside
// 2^-126 .. 2^104: the launch's lowest q plus key exponent minus 2 at or above -126, its highest plus 6 at or below 104
// (a product below 2^(eq + ek + 6)); subnormal, infinite or NaN inputs count as off the grid.
#pragma once

#include "banz/core/key_search/idx_score_mme.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>

namespace banz {

inline constexpr const char* kIdxScoreMmeCheckEnv = "BANZ_DECODE_IDX_MME_CHECK";
inline constexpr int         kIdxMmeSpreadLimit   = 10;

// True only for the switch value "1".
inline bool idx_score_mme_check_on(const char* v) noexcept { return v != nullptr && std::strcmp(v, "1") == 0; }

inline bool idx_score_mme_check_on() noexcept {
    static const bool on = idx_score_mme_check_on(std::getenv(kIdxScoreMmeCheckEnv));
    return on;
}

// Block exponents of one launch: q and keys apart, and whether an input was subnormal, infinite or NaN.
struct IdxMmeSpread {
    int  q = 0, k = 0;                    // largest vector spread of the q heads, of the keys
    int  q_lo = INT_MAX, q_hi = INT_MIN;  // lowest and highest block exponent of the q heads
    int  k_lo = INT_MAX, k_hi = INT_MIN;
    bool bad = false;

    int  sum() const noexcept { return q + k; }
    bool on_grid() const noexcept {
        const bool none = q_lo == INT_MAX || k_lo == INT_MAX;  // a side with no nonzero block: every dot is 0
        return !bad && (none || (q_lo + k_lo - 2 >= kIdxMmeMinGrid && q_hi + k_hi + 6 <= kIdxMmeMaxGrid));
    }
    // Byte equal by the rule: on the grid and a launch spread at most 10.
    bool ok() const noexcept { return on_grid() && sum() <= kIdxMmeSpreadLimit; }
};

// E8M0 exponent of one 32 value block, INT_MIN when it is all zero; bad set by a subnormal, infinite or NaN value.
inline int idx_bf16_block_exp(const uint16_t* v, bool& bad) noexcept {
    float amax = 0.0f;
    for (uint32_t d = 0u; d < 32u; ++d) {
        const uint32_t ex = (v[d] >> 7u) & 0xFFu, fr = v[d] & 0x7Fu;
        bad = bad || ex == 0xFFu || (ex == 0u && fr != 0u);
        const uint32_t u = uint32_t(v[d] & 0x7FFFu) << 16u;
        float          f = 0.0f;
        std::memcpy(&f, &u, 4u);
        amax = std::isfinite(f) ? std::max(amax, f) : amax;
    }
    return amax > 0.0f ? static_cast<int>(std::ceil(std::log2(amax / 6.0f))) : INT_MIN;
}

// Adds one 128 value vector (a q head when is_q, else a key) to the launch's spreads.
inline void idx_mme_spread_add(IdxMmeSpread& s, const uint16_t* v, bool is_q) noexcept {
    int lo = INT_MAX, hi = INT_MIN;
    for (uint32_t b = 0u; b < kIdxMmeDim / 32u; ++b) {
        const int e = idx_bf16_block_exp(v + 32u * b, s.bad);
        if (e == INT_MIN) continue;
        lo = std::min(lo, e);
        hi = std::max(hi, e);
    }
    if (hi < lo) return;
    int& spread = is_q ? s.q : s.k;
    int& g_lo   = is_q ? s.q_lo : s.k_lo;
    int& g_hi   = is_q ? s.q_hi : s.k_hi;
    spread      = std::max(spread, hi - lo);
    g_lo        = std::min(g_lo, lo);
    g_hi        = std::max(g_hi, hi);
}

// Launch counts of a card session.
struct IdxMmeCheckCounts {
    uint64_t launches = 0u, over = 0u, off_grid = 0u;
    int      max_sum = 0;

    void add(const IdxMmeSpread& s) noexcept {
        ++launches;
        off_grid += s.on_grid() ? 0u : 1u;
        over += s.on_grid() && s.sum() > kIdxMmeSpreadLimit ? 1u : 0u;
        max_sum = std::max(max_sum, s.sum());
    }
    std::string line() const {
        return "[IDX_MME_CHECK] launches=" + std::to_string(launches) + " over_" + std::to_string(kIdxMmeSpreadLimit) +
               "=" + std::to_string(over) + " off_grid=" + std::to_string(off_grid) +
               " max_spread=" + std::to_string(max_sum);
    }
};

}  // namespace banz
