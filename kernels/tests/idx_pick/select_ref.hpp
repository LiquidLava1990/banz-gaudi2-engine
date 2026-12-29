// The select kernel's outputs from plain host code (kernels/src/banz_dsv41_idx_select_bf16.c, its header's rules): bits,
// summary and meta of every row, so a check of an emit kernel does not simulate the select (eight radix passes over the
// scores: nearly all the time of such a check). Held against the kernel itself by key_list_squeeze/sim_check.sh select.
#pragma once

#include <algorithm>
#include <cstdint>
#include <functional>
#include <vector>

#include "pick_cases.hpp"

namespace pickcases {

struct Selection {
    uint32_t             W = 0u, Ws = 0u;
    std::vector<int32_t> bits, summ, meta;  // [W, R], [Ws, R], [64, R]
};

constexpr int32_t kNanKey = 1 << 20, kNinfKey = -0x7F80, kPinfKey = 0x7F80;
constexpr int32_t kStale  = 0x5A5A5A5A;  // what a launch before may have left where the select writes nothing

// Order key of a BF16 value: NaN above all, both zeros 0.
inline int32_t order_key(uint16_t v) {
    const int32_t mag = v & 0x7FFF;
    if (mag > 0x7F80) return kNanKey;
    return (v & 0x8000) != 0 ? -mag : mag;
}

// The items of row r as keys, whole chunks of 128 slots; mode 1 has one item a block, at its first slot.
inline std::vector<int32_t> item_keys(const Case& c, uint32_t r, uint32_t n) {
    std::vector<int32_t> key(up(n, 128u), kNinfKey);
    for (uint32_t s = 0u; s < n; ++s) key[s] = order_key(c.scores[size_t(r) * c.S + s]);
    if (c.mode == 0u) return key;
    for (uint32_t j = 0u; 8u * j < key.size(); ++j) {
        const auto block = key.begin() + 8 * j;
        const int32_t top = 8u * j < n && 8u * (j + 1u) >= n ? kPinfKey : *std::max_element(block, block + 8);
        std::fill(block, block + 8, kNinfKey);
        *block = top;
    }
    return key;
}

inline void set_slot(Selection& sel, uint32_t r, uint32_t s, uint32_t shift) {
    const uint32_t b = s / 1024u, word = 8u * (s % 128u / 16u) + s % 1024u / 128u;
    sel.bits[size_t(r) * sel.W + 64u * b + word] |= int32_t(1u << (shift + s % 16u));
    sel.summ[size_t(r) * sel.Ws + 64u * (b / 16u) + 16u * (word / 16u) + b % 16u] |= int32_t(1u << (word % 16u));
}

inline void select_row(const Case& c, uint32_t r, uint32_t topk, Selection& sel) {
    const uint32_t C = uint32_t(c.pos[r] + 1) / c.ratio, want = c.mode == 1u ? (C + 7u) / 8u : C;
    uint32_t       n = reach(c, c.pos[r]), K = std::min(want, topk);
    if (n > c.S) n = K = 0u;
    int32_t* meta = &sel.meta[size_t(r) * 64u];
    std::fill(meta, meta + 64, 0);
    meta[1] = int32_t(K), meta[2] = int32_t(n);
    if (K == 0u) return;
    std::fill_n(sel.bits.begin() + ptrdiff_t(size_t(r) * sel.W), 64u * ((n + 1023u) / 1024u), 0);
    std::fill_n(sel.summ.begin() + ptrdiff_t(size_t(r) * sel.Ws), 64u * ((n + 16383u) / 16384u), 0);
    const std::vector<int32_t> key = item_keys(c, r, n);
    std::vector<int32_t>       sorted;
    for (uint32_t s = 0u; s < key.size(); s += c.mode == 1u ? 8u : 1u) sorted.push_back(key[s]);
    std::nth_element(sorted.begin(), sorted.begin() + (K - 1u), sorted.end(), std::greater<>());
    const int32_t T = sorted[K - 1u];
    int32_t       above = 0;
    for (uint32_t s = 0u; s < key.size(); ++s) {
        above += key[s] > T ? 1 : 0;
        if (c.mode == 1u && (s % 8u != 0u || key[s] == kNanKey || key[s] == kNinfKey)) continue;  // never kept
        if (key[s] >= T) set_slot(sel, r, s, key[s] > T ? 0u : 16u);
    }
    meta[0] = int32_t(K) - above;
    std::fill(meta + 3, meta + 64, above);
}

// Everything the select writes for the case; stale words elsewhere and in padding rows. The bitmap has two batches more
// than the scores need, as a chat shorter than the context leaves them.
inline Selection host_select(const Case& c, uint32_t topk) {
    Selection sel;
    sel.W  = 64u * ((c.S + 1023u) / 1024u + 2u);
    sel.Ws = 64u * ((c.S + 16383u) / 16384u + 1u);
    sel.bits.assign(size_t(sel.W) * c.rows, kStale);
    sel.summ.assign(size_t(sel.Ws) * c.rows, kStale);
    sel.meta.assign(size_t(64u) * c.rows, kStale);
    for (uint32_t r = 0u; r < c.rows; ++r) {
        if (c.pos[r] >= 0) select_row(c, r, topk, sel);
    }
    return sel;
}

}  // namespace pickcases
