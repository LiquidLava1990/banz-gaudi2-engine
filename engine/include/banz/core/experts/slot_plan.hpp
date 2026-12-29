// SPDX-License-Identifier: Apache-2.0
#pragma once
// One expert slot planner for every model: routed rows counted per expert are split into chunks of at most
// max_chunk rows, each chunk padded to a height of the menu, chunks ordered by the rule, rows laid out in that order.
// Only numbers differ between callers (menu, largest chunk, order, primary class, tall bucket by rows, row cap).

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace banz::core::experts {

inline constexpr uint32_t kSlotMenuMost = 12u;

// Heights a chunk may take, in pick order: a chunk of n rows takes the first height >= n, else the last one.
// rank[i] orders heights tallest first (equal heights share a rank); bins = distinct heights.
struct SlotMenu {
    std::array<uint32_t, kSlotMenuMost> height{};
    std::array<uint8_t, kSlotMenuMost>  rank{};
    uint32_t count = 0u;
    uint32_t bins  = 0u;

    constexpr uint32_t pick_index(uint32_t rows) const noexcept {
        for (uint32_t i = 0u; i < count; ++i) {
            if (rows <= height[i]) return i;
        }
        return count - 1u;
    }
    constexpr uint32_t pick(uint32_t rows) const noexcept { return count == 0u ? 0u : height[pick_index(rows)]; }
    // Rank of a height the menu holds (tallest 0).
    constexpr uint32_t rank_of(uint32_t h) const noexcept {
        for (uint32_t i = 0u; i < count; ++i) {
            if (height[i] == h) return rank[i];
        }
        return 0u;
    }
};

// Builds a menu from heights in pick order; false when empty, too long or a height is 0.
inline bool make_slot_menu(const uint32_t* heights, uint32_t n, SlotMenu& out) noexcept {
    out = SlotMenu{};
    if (heights == nullptr || n == 0u || n > kSlotMenuMost) return false;
    for (uint32_t i = 0u; i < n; ++i) {
        if (heights[i] == 0u) return false;
        out.height[i] = heights[i];
    }
    out.count = n;
    for (uint32_t i = 0u; i < n; ++i) {
        uint32_t taller = 0u;
        for (uint32_t j = 0u; j < n; ++j) {
            bool counted_before = false;
            for (uint32_t k = 0u; k < j && !counted_before; ++k) counted_before = (heights[k] == heights[j]);
            if (!counted_before && heights[j] > heights[i]) ++taller;
        }
        out.rank[i] = static_cast<uint8_t>(taller);
        if (taller + 1u > out.bins) out.bins = taller + 1u;
    }
    return true;
}

enum class SlotOrder : uint8_t {
    kExpert,           // experts in id order, chunks of one expert together
    kChunkTallFirst,   // every chunk on its own, tallest height first, then expert id, then chunk number
    kExpertTallFirst,  // whole experts by the height of their first chunk, tallest first, then expert id
};

struct SlotRule {
    SlotMenu  menu{};
    uint32_t  max_chunk    = 0u;     // rows one chunk holds at most
    SlotOrder order        = SlotOrder::kExpert;
    uint32_t  primary      = 0u;     // experts below this id come before the others (0: one class)
    bool      tall_by_rows = false;  // kExpertTallFirst: in the tallest bin, experts with more padded rows first
    bool      keep_runs    = true;   // false: only the chunk list (groups stay empty; not for kExpertTallFirst)
    uint64_t  cap          = std::numeric_limits<uint64_t>::max();  // padded rows at most
};

struct SlotChunk {
    uint32_t local_e  = 0u;  // expert index the caller counted by
    uint32_t row_off  = 0u;  // first row of the chunk
    uint32_t m_rows   = 0u;  // padded height
    uint32_t real_cnt = 0u;  // routed rows in it
};

struct SlotRun {  // one unit of the order: a whole expert, or one chunk under kChunkTallFirst
    uint32_t local_e    = 0u;
    uint32_t chunk_beg  = 0u;
    uint32_t chunk_end  = 0u;
    uint32_t row_off    = 0u;
    uint32_t total_rows = 0u;
    uint32_t first_m    = 0u;
    uint32_t real_cnt   = 0u;
};

struct SlotPlan {
    bool                   fits              = false;
    uint32_t               total_packed_rows = 0u;
    uint32_t               active_experts    = 0u;  // runs; experts with rows when keep_runs is false
    uint32_t               skipped_experts   = 0u;  // experts with no rows
    bool                   runs_flat         = false;  // runs kept and each expert's rows one range (no inner pad)
    std::vector<SlotRun>   groups;
    std::vector<SlotChunk> chunks;
};

struct SlotPlanScratch {
    std::vector<SlotRun>   sorted;
    std::vector<SlotChunk> sorted_chunks;
};

namespace slot_plan_detail {

// Numbers of one call: the tallest chunk's height and rank, bins, classes.
struct RuleView {
    const SlotRule& r;
    uint32_t top_m;
    uint32_t top_rank;
    uint32_t bins;
    bool     two_classes;

    explicit RuleView(const SlotRule& rule) noexcept
        : r(rule),
          top_m(rule.menu.pick(rule.max_chunk)),
          top_rank(rule.menu.rank[rule.menu.pick_index(rule.max_chunk)]),
          bins(rule.menu.bins),
          two_classes(rule.primary > 0u) {}

    uint32_t cls(uint32_t e) const noexcept { return (two_classes && e >= r.primary) ? 1u : 0u; }
};

// One unit per chunk; the unit's bin rides in chunk_beg until lay_out. Returns the padded rows of the expert.
inline uint64_t push_chunks(const RuleView& v, uint32_t e, uint32_t cnt, std::vector<SlotRun>& units) {
    uint64_t rows = 0u;
    for (uint32_t left = cnt; left > 0u;) {
        const uint32_t take = left < v.r.max_chunk ? left : v.r.max_chunk;
        const uint32_t idx  = v.r.menu.pick_index(take);
        const uint32_t m    = v.r.menu.height[idx];
        units.push_back(SlotRun{e, v.r.menu.rank[idx], 0u, 0u, m, m, take});
        rows += m;
        left -= take;
    }
    return rows;
}

// Units in id order (one per expert, or one per chunk); stops past the cap. Returns false on the cap.
inline bool collect_units(const RuleView& v, const uint32_t* counts, uint32_t n, SlotPlan& out, bool multi_cls[2]) {
    const SlotRule& r = v.r;
    uint64_t rows = 0u;
    for (uint32_t e = 0u; e < n; ++e) {
        const uint32_t cnt = counts[e];
        if (cnt == 0u) {
            ++out.skipped_experts;
            continue;
        }
        if (r.order == SlotOrder::kChunkTallFirst) {
            rows += push_chunks(v, e, cnt, out.groups);
            if (rows > r.cap) break;
            continue;
        }
        const bool     multi  = cnt > r.max_chunk;
        const uint32_t idx    = multi ? 0u : r.menu.pick_index(cnt);
        const uint32_t first  = multi ? v.top_m : r.menu.height[idx];
        const uint32_t rem    = multi ? cnt % r.max_chunk : 0u;
        const uint64_t padded = multi ? uint64_t(cnt / r.max_chunk) * v.top_m + (rem > 0u ? r.menu.pick(rem) : 0u)
                                      : first;
        rows += padded;
        if (rows > r.cap) break;
        const uint32_t cls = v.cls(e);
        multi_cls[cls] |= multi;
        const uint32_t bin = cls * v.bins + (multi ? v.top_rank : r.menu.rank[idx]);
        out.groups.push_back(SlotRun{e, bin, 0u, 0u, static_cast<uint32_t>(padded), first, cnt});
    }
    if (rows <= r.cap) return true;
    out.total_packed_rows = static_cast<uint32_t>(rows > 0xFFFFFFFFULL ? 0xFFFFFFFFULL : rows);
    return false;
}

// Stable counting sort by bin (class, height rank); then the tallest bin of a class with a split expert by rows.
inline void order_units(const RuleView& v, SlotPlan& out, SlotPlanScratch& sc, const bool multi_cls[2]) {
    const size_t n = out.groups.size();
    if (v.r.order == SlotOrder::kExpert || n < 2u) return;
    const uint32_t classes = v.two_classes ? 2u : 1u;
    uint32_t off[2 * kSlotMenuMost + 1u] = {};
    for (const SlotRun& u : out.groups) ++off[u.chunk_beg + 1u];
    for (uint32_t b = 1u; b <= classes * v.bins; ++b) off[b] += off[b - 1u];
    const uint32_t cls_beg[2] = {off[0], off[v.bins]};
    const uint32_t top_cnt[2] = {off[1] - off[0], classes == 2u ? off[v.bins + 1u] - off[v.bins] : 0u};
    sc.sorted.resize(n);
    for (const SlotRun& u : out.groups) sc.sorted[off[u.chunk_beg]++] = u;
    out.groups.swap(sc.sorted);
    if (!v.r.tall_by_rows) return;
    for (uint32_t cls = 0u; cls < classes; ++cls) {
        if (!multi_cls[cls] || top_cnt[cls] < 2u) continue;
        SlotRun* top = out.groups.data() + cls_beg[cls];
        for (uint32_t i = 1u; i < top_cnt[cls]; ++i) {
            const SlotRun key = top[i];
            uint32_t j = i;
            for (; j > 0u && top[j - 1u].total_rows < key.total_rows; --j) top[j] = top[j - 1u];
            top[j] = key;
        }
    }
}

inline void lay_out(const RuleView& v, SlotPlan& out) {
    const SlotRule& r = v.r;
    uint32_t cursor = 0u;
    out.runs_flat = true;
    for (SlotRun& u : out.groups) {
        u.row_off   = cursor;
        u.chunk_beg = static_cast<uint32_t>(out.chunks.size());
        if (u.real_cnt <= r.max_chunk) {
            out.chunks.push_back(SlotChunk{u.local_e, cursor, u.first_m, u.real_cnt});
            cursor += u.first_m;
        } else {
            out.runs_flat = out.runs_flat && v.top_m == r.max_chunk;  // full chunks padded: rows not one range
            for (uint32_t left = u.real_cnt; left > 0u;) {
                const uint32_t take = left < r.max_chunk ? left : r.max_chunk;
                const uint32_t m    = take == r.max_chunk ? v.top_m : r.menu.pick(take);
                out.chunks.push_back(SlotChunk{u.local_e, cursor, m, take});
                cursor += m;
                left -= take;
            }
        }
        u.chunk_end  = static_cast<uint32_t>(out.chunks.size());
        u.total_rows = cursor - u.row_off;
    }
    out.total_packed_rows = cursor;
    out.active_experts    = static_cast<uint32_t>(out.groups.size());
    out.fits              = (cursor <= r.cap);
}

// Chunk list only (keep_runs false; orders kExpert and kChunkTallFirst): a chunk's bin rides in row_off until laid out.
// The menu, the limits and the counters are local copies: a chunk store may alias the rule's and the plan's uint32_t
// fields, so GCC would reload them every chunk.
inline bool plan_chunks_only(const RuleView& v, const uint32_t* counts, uint32_t n, SlotPlan& out,
                             SlotPlanScratch& sc) {
    const SlotMenu menu      = v.r.menu;
    const uint32_t max_chunk = v.r.max_chunk;
    const uint64_t cap       = v.r.cap;
    uint64_t rows    = 0u;
    uint32_t skipped = 0u;
    uint32_t off[kSlotMenuMost + 1u] = {};
    for (uint32_t e = 0u; e < n; ++e) {
        const uint32_t cnt = counts[e];
        if (cnt == 0u) {
            ++skipped;
            continue;
        }
        for (uint32_t left = cnt; left > 0u;) {
            const uint32_t take = left < max_chunk ? left : max_chunk;
            const uint32_t idx  = menu.pick_index(take);
            out.chunks.push_back(SlotChunk{e, menu.rank[idx], menu.height[idx], take});
            ++off[menu.rank[idx] + 1u];
            rows += menu.height[idx];
            left -= take;
        }
        if (rows > cap) {
            out.skipped_experts   = skipped;
            out.total_packed_rows = static_cast<uint32_t>(rows > 0xFFFFFFFFULL ? 0xFFFFFFFFULL : rows);
            return false;
        }
    }
    out.skipped_experts   = skipped;
    const SlotRule& r     = v.r;
    const size_t n_chunks = out.chunks.size();
    if (r.order == SlotOrder::kChunkTallFirst && n_chunks > 1u) {
        for (uint32_t b = 1u; b <= v.bins; ++b) off[b] += off[b - 1u];
        sc.sorted_chunks.resize(n_chunks);
        for (const SlotChunk& c : out.chunks) sc.sorted_chunks[off[c.row_off]++] = c;
        out.chunks.swap(sc.sorted_chunks);
    }
    uint32_t cursor = 0u;
    for (SlotChunk& c : out.chunks) {
        c.row_off = cursor;
        cursor += c.m_rows;
    }
    out.total_packed_rows = cursor;
    out.active_experts    = n - out.skipped_experts;
    out.runs_flat         = out.chunks.empty();
    out.fits              = (cursor <= r.cap);
    return out.fits;
}

}  // namespace slot_plan_detail

// Plans the slots of n experts from their routed row counts. Returns out.fits: false when the rule is unusable or the
// padded rows pass the cap (then total_packed_rows holds the rows counted up to the expert that passed it).
inline bool plan_slots(const SlotRule& rule, const uint32_t* counts, uint32_t n, SlotPlan& out, SlotPlanScratch& sc) {
    out.fits              = false;
    out.total_packed_rows = 0u;
    out.active_experts    = 0u;
    out.skipped_experts   = 0u;
    out.runs_flat         = false;
    out.groups.clear();
    out.chunks.clear();
    if (rule.menu.count == 0u || rule.max_chunk == 0u) return false;
    if (n > 0u && counts == nullptr) return false;
    const slot_plan_detail::RuleView view(rule);
    if (!rule.keep_runs && rule.order != SlotOrder::kExpertTallFirst) {
        return slot_plan_detail::plan_chunks_only(view, counts, n, out, sc);
    }
    bool multi_cls[2] = {false, false};
    if (!slot_plan_detail::collect_units(view, counts, n, out, multi_cls)) return false;
    slot_plan_detail::order_units(view, out, sc, multi_cls);
    slot_plan_detail::lay_out(view, out);
    return out.fits;
}

}  // namespace banz::core::experts
