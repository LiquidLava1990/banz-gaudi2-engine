// SPDX-License-Identifier: Apache-2.0
#pragma once
// Stage 1 shape of the many row expert loop. Stage 1 is the first chain after the route read: the gather over every
// packed row plus the up jobs of the plan's first groups (the head), and its compile is the largest part of the
// cards' idle while the host answers the route. The head's job list follows from: the head size, the gather span,
// the resident (no unpack) head experts' chunk heights in plan order, emitted first, then the other head experts'
// chunk heights in plan order, plus a few caller bits (for example whether stage 1 ends with the next chain's first
// unpack). Row offsets and weight addresses only enter job addresses, which a prepared image patches. So two layers
// with the same key build the same stage 1 but for those addresses: stage1_shape_key names it (a prepared image
// cache is keyed by it). Numbers only, no model.

#include <cstddef>
#include <cstdint>

#include "banz/core/experts/slot_plan.hpp"

namespace banz::core::experts {

struct Stage1ShapeIn {
    const SlotPlan* plan        = nullptr;
    uint32_t        head        = 0u;       // stage 1 holds groups [0, head)
    const uint8_t*  resident    = nullptr;  // per expert the plan counted by: nonzero = weights resident, no unpack
    uint32_t        n_experts   = 0u;       // length of `resident` (0 with nullptr: none resident)
    uint32_t        gather_rows = 0u;       // rows the gather spans
    uint32_t        gather_step = 1u;       // span class: rows rounded up to a multiple of this (0 or 1: exact)
    uint32_t        extra       = 0u;       // caller shape bits the plan does not show
};

// Span class of the gather: rows rounded up to a multiple of `step` (0 or 1: exact).
inline constexpr uint32_t stage1_gather_class(uint32_t rows, uint32_t step) noexcept {
    return step <= 1u ? rows : ((rows + step - 1u) / step) * step;
}

namespace stage1_detail {

inline constexpr uint64_t kFnvBasis = 0xCBF29CE484222325ULL;
inline constexpr uint64_t kFnvPrime = 0x100000001B3ULL;
inline constexpr uint64_t kColdMark = 0xC01DULL;

inline uint64_t mix(uint64_t h, uint64_t v) noexcept {
    for (uint32_t i = 0u; i < 8u; ++i) {
        h ^= (v >> (8u * i)) & 0xFFu;
        h *= kFnvPrime;
    }
    return h;
}

// The head lies back to back from row 0, each group's chunks back to back inside it, and every head expert has a
// resident flag when flags are given.
inline bool head_valid(const Stage1ShapeIn& in) noexcept {
    const SlotPlan& p = *in.plan;
    uint32_t row = 0u;
    for (uint32_t i = 0u; i < in.head; ++i) {
        const SlotRun& g = p.groups[i];
        if (g.row_off != row || g.chunk_beg >= g.chunk_end || g.chunk_end > p.chunks.size()) return false;
        if (in.resident != nullptr && g.local_e >= in.n_experts) return false;
        for (uint32_t c = g.chunk_beg; c < g.chunk_end; ++c) {
            const SlotChunk& ch = p.chunks[c];
            if (ch.row_off != row || ch.local_e != g.local_e || ch.m_rows == 0u) return false;
            row += ch.m_rows;
        }
        if (row != g.row_off + g.total_rows) return false;
    }
    return true;
}

// Mixes the chunk heights of the head groups whose resident flag equals `want`, in plan order.
inline uint64_t mix_class(const Stage1ShapeIn& in, bool want, uint64_t h) noexcept {
    const SlotPlan& p = *in.plan;
    for (uint32_t i = 0u; i < in.head; ++i) {
        const SlotRun& g = p.groups[i];
        const bool res = in.resident != nullptr && in.resident[g.local_e] != 0u;
        if (res != want) continue;
        h = mix(h, g.chunk_end - g.chunk_beg);
        for (uint32_t c = g.chunk_beg; c < g.chunk_end; ++c) h = mix(h, p.chunks[c].m_rows);
    }
    return h;
}

}  // namespace stage1_detail

// 0 when the input cannot form a stage 1 the key stands for (no plan, head 0 or past the groups, a head that is not
// back to back from row 0, a head expert without a resident flag); else the key, never 0.
inline uint64_t stage1_shape_key(const Stage1ShapeIn& in) noexcept {
    using namespace stage1_detail;
    if (in.plan == nullptr || in.head == 0u || in.head > in.plan->groups.size()) return 0u;
    if (!head_valid(in)) return 0u;
    uint64_t h = mix(mix(mix(kFnvBasis, in.head), in.extra), stage1_gather_class(in.gather_rows, in.gather_step));
    h = mix_class(in, true, h);
    h = mix_class(in, false, mix(h, kColdMark));
    return h == 0u ? 1u : h;
}

namespace stage1_detail {

// Every group names an expert inside the flags and a chunk range inside the chunks, and the ranges count every chunk
// (a chunk only plan, groups empty, is not one this order can lay out).
inline bool groups_valid(const SlotPlan& p, uint32_t n_experts) noexcept {
    size_t chunks = 0u;
    for (const SlotRun& g : p.groups) {
        if (g.local_e >= n_experts || g.chunk_beg >= g.chunk_end || g.chunk_end > p.chunks.size()) return false;
        chunks += g.chunk_end - g.chunk_beg;
    }
    return chunks == p.chunks.size();
}

// Appends the groups of class `cls` whose resident flag equals `want`, in plan order, their chunks laid out from
// `row`; returns the row after them.
inline uint32_t append_groups(const SlotPlan& p, const uint8_t* resident, uint32_t primary, uint32_t cls, bool want,
                              uint32_t row, SlotPlanScratch& sc) {
    for (const SlotRun& g : p.groups) {
        const uint32_t g_cls = (primary > 0u && g.local_e >= primary) ? 1u : 0u;
        if (g_cls != cls || (resident[g.local_e] != 0u) != want) continue;
        SlotRun ng   = g;
        ng.row_off   = row;
        ng.chunk_beg = static_cast<uint32_t>(sc.sorted_chunks.size());
        for (uint32_t c = g.chunk_beg; c < g.chunk_end; ++c) {
            SlotChunk ch = p.chunks[c];
            ch.row_off   = row;
            row += ch.m_rows;
            sc.sorted_chunks.push_back(ch);
        }
        ng.chunk_end = static_cast<uint32_t>(sc.sorted_chunks.size());
        sc.sorted.push_back(ng);
    }
    return row;
}

}  // namespace stage1_detail

// Puts the resident groups behind the cold ones inside each class (experts below `primary` first, as the tight rule
// orders them; 0: one class), keeps plan order among the cold and among the resident, and lays rows and chunks out
// again from row 0. A stage 1 head of k groups then holds cold experts only (when k cold groups exist), so its shape
// no longer depends on where the resident pair falls. Exact for callers whose jobs read and write only their own
// rows (the expert sum reads its rows through the slot rows, in pick order). False, plan untouched, without flags,
// with an expert outside them or a chunk range outside the chunks; true, plan untouched, when no group is resident.
inline bool order_resident_last(SlotPlan& plan, const uint8_t* resident, uint32_t n_experts, uint32_t primary,
                                SlotPlanScratch& sc) {
    using namespace stage1_detail;
    if (resident == nullptr || !groups_valid(plan, n_experts)) return false;
    bool any = false;
    for (const SlotRun& g : plan.groups) any = any || resident[g.local_e] != 0u;
    if (!any) return true;
    sc.sorted.clear();
    sc.sorted_chunks.clear();
    uint32_t row = 0u;
    const uint32_t classes = primary > 0u ? 2u : 1u;
    for (uint32_t cls = 0u; cls < classes; ++cls) {
        row = append_groups(plan, resident, primary, cls, false, row, sc);
        row = append_groups(plan, resident, primary, cls, true, row, sc);
    }
    plan.groups.swap(sc.sorted);
    plan.chunks.swap(sc.sorted_chunks);
    return true;
}

}  // namespace banz::core::experts
