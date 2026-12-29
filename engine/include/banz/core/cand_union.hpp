// SPDX-License-Identifier: Apache-2.0
#pragma once
// Candidate list union, any model with per row candidate lists (sparse attention index layers first): one ascending list
// for the rows of a chat, so their keys are gathered and scored once, and the compact that puts each row's own scores
// back into the layout its pick reads today. Host reference of the card kernels and the size read of a card run.
//
// Lists: I32 [mc, R], row r's list at r * mc, ascending block ids, -1 after the last (the emit kernel's output).
// Scores: BF16, slot s of a list holds the score of key list[s / 8] * 8 + s % 8 (8 keys a block).
// Exact: a score depends on (row, key) alone, so a row's own slots copied out of the union scores, -inf from its last
// own slot to the end of that 128 slot tile and nothing past it, are byte for byte what the per row score writes; the
// pick reads only those. Never pick from the union layout itself: a row would take blocks of its neighbours.

#include <algorithm>
#include <cstdint>
#include <vector>

#include "banz/core/idx_wide_plan.hpp"

namespace banz::core {

inline constexpr uint32_t kCandBlockKeys = 8u;
inline constexpr uint32_t kCandTileSlots = 128u;
inline constexpr uint16_t kBf16NegInf    = 0xFF80u;

// Entries of one list before its first -1 (mc when full).
inline uint32_t cand_list_len(const int32_t* list, uint32_t mc) noexcept {
    uint32_t n = 0u;
    while (n < mc && list[n] >= 0) ++n;
    return n;
}

// One ascending list without repeats of the lists of `rows`.
inline std::vector<int32_t> cand_union(const int32_t* cand, uint32_t mc, const std::vector<uint32_t>& rows) {
    std::vector<int32_t> u;
    for (uint32_t r : rows) {
        const int32_t* l = cand + size_t(r) * mc;
        u.insert(u.end(), l, l + cand_list_len(l, mc));
    }
    std::sort(u.begin(), u.end());
    u.erase(std::unique(u.begin(), u.end()), u.end());
    return u;
}

struct CandUnionStat {
    int32_t  slot         = -1;
    uint32_t rows         = 0u;
    uint32_t union_blocks = 0u;
    uint32_t max_own      = 0u;  // longest own list of the group
};

// One stat a chat run of the launch (idx_wide_groups: padding rows join none).
inline std::vector<CandUnionStat> cand_union_stats(const int32_t* cand, uint32_t mc,
                                                   const std::vector<IdxWideRow>& rows) {
    std::vector<CandUnionStat> out;
    for (const IdxWideGroup& g : idx_wide_groups(rows, 1u)) {
        std::vector<uint32_t> members(g.rows);
        CandUnionStat         st{g.slot, g.rows, 0u, 0u};
        for (uint32_t i = 0u; i < g.rows; ++i) {
            members[i] = g.row0 + i;
            st.max_own = std::max(st.max_own, cand_list_len(cand + size_t(members[i]) * mc, mc));
        }
        st.union_blocks = uint32_t(cand_union(cand, mc, members).size());
        out.push_back(st);
    }
    return out;
}

inline double cand_union_over_cap(const CandUnionStat& st, uint32_t mc) noexcept {
    return mc == 0u ? 0.0 : double(st.union_blocks) / double(mc);
}

// Row r's own scores out of its union scores (`us`, the union's slots of this row) into `out` (S_out slots of the row
// in today's layout). False, nothing promised in `out`, when an own block is not in the union or the own tile end
// passes S_out.
inline bool cand_compact_row(const uint16_t* us, const int32_t* u, uint32_t un, const int32_t* own, uint32_t mc,
                             uint16_t* out, uint32_t s_out) {
    const uint32_t n   = cand_list_len(own, mc);
    const uint32_t end = (n * kCandBlockKeys + kCandTileSlots - 1u) / kCandTileSlots * kCandTileSlots;
    if (end > s_out) return false;
    const int32_t* at = u;
    for (uint32_t i = 0u; i < n; ++i) {
        at = std::lower_bound(at, u + un, own[i]);
        if (at == u + un || *at != own[i]) return false;
        const uint16_t* src = us + size_t(at - u) * kCandBlockKeys;
        std::copy(src, src + kCandBlockKeys, out + size_t(i) * kCandBlockKeys);
    }
    std::fill(out + size_t(n) * kCandBlockKeys, out + end, kBf16NegInf);
    return true;
}

}  // namespace banz::core
