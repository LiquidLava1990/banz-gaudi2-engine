// SPDX-License-Identifier: Apache-2.0
#pragma once
// One placement of routed rows into the slots of a core slot plan (slot_plan.hpp) for every model: each route's row
// goes to the next free row of its expert's chunks in route order; pads hold token -1, weight 0, expert -1.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "banz/core/experts/slot_plan.hpp"

namespace banz::core::experts {

struct SlotRows {
    int32_t* slot_tok   = nullptr;  // [rows] token of the row, -1 on pads
    float*   slot_w     = nullptr;  // [rows] weight of the row, 0 on pads
    int32_t* slot_exp   = nullptr;  // optional [rows] expert of the row; -1 on pads and for experts at or past exp_limit
    uint32_t exp_limit  = std::numeric_limits<uint32_t>::max();
    int32_t* route_slot = nullptr;  // [routes] row of a placed route, -1 for a route of no expert in [0, n)
    float*   route_w    = nullptr;  // optional [routes] weight of a placed route, 0 for an unplaced one
};

// A route source is read in order: size() routes, read(i, route, expert, token, weight) for i = 0, 1, 2, ...
// Routes as arrays [rows, top_k], top_k fastest (the token of route r is r / top_k, counted without a divide).
struct RouteArraySource {
    const int32_t* expert = nullptr;
    const float*   weight = nullptr;
    size_t         count  = 0u;
    uint32_t       top_k  = 1u;
    uint32_t       tok    = 0u;
    uint32_t       k      = 0u;

    size_t size() const noexcept { return count; }
    void read(size_t i, size_t& route, int32_t& e, int32_t& t, float& w) noexcept {
        route = i;
        e     = expert[i];
        t     = static_cast<int32_t>(tok);
        w     = weight[i];
        if (++k == top_k) {
            k = 0u;
            ++tok;
        }
    }
};

struct SlotRowsScratch {
    std::vector<uint32_t> at;     // next row of an expert (expert runs kept whole)
    std::vector<uint64_t> pos;    // linked chunks: an expert's next row (low half) and rows left in its chunk (high)
    std::vector<uint32_t> chunk;  // its current chunk
    std::vector<int32_t>  tail;   // its last chunk while linking
    std::vector<int32_t>  next;   // next chunk of the same expert
};

namespace slot_rows_detail {

inline void pad_rows(uint32_t from, uint32_t end, const SlotRows& o, bool exp_too) noexcept {
    if (from >= end) return;
    std::fill_n(o.slot_tok + from, end - from, -1);
    std::fill_n(o.slot_w + from, end - from, 0.0f);
    if (exp_too) std::fill_n(o.slot_exp + from, end - from, -1);
}

// Writes one route. The outputs come in as restrict parameters: GCC drops restrict on struct members, and a row store
// through int32_t* may otherwise alias the uint32_t cursors, so every cursor would be reloaded after each route.
template <bool kRouteW>
inline void put_row(int32_t* __restrict__ tok_p, float* __restrict__ w_p, int32_t* __restrict__ slot_p,
                    float* __restrict__ rw_p, uint32_t row, size_t route, int32_t tok, float w) noexcept {
    tok_p[row]    = tok;
    w_p[row]      = w;
    slot_p[route] = static_cast<int32_t>(row);
    if constexpr (kRouteW) rw_p[route] = w;
}
template <bool kRouteW>
inline void put_unplaced(int32_t* __restrict__ slot_p, float* __restrict__ rw_p, size_t route) noexcept {
    slot_p[route] = -1;
    if constexpr (kRouteW) rw_p[route] = 0.0f;
}

// Expert runs kept whole: one cursor an expert; the expert column marks a run's routed rows, pads after them. The
// source is read from a local copy so its counters stay in registers.
template <bool kRouteW, class Src>
void place_flat(const SlotPlan& plan, uint32_t n, const Src& src_in, const SlotRows& o, SlotRowsScratch& sc) {
    if (sc.at.size() < n) sc.at.resize(n);
    uint32_t* __restrict__ const at = sc.at.data();
    for (const SlotRun& g : plan.groups) at[g.local_e] = g.row_off;
    Src src = src_in;
    int32_t* __restrict__ const tok_p  = o.slot_tok;
    float* __restrict__ const   w_p    = o.slot_w;
    int32_t* __restrict__ const slot_p = o.route_slot;
    float* __restrict__ const   rw_p   = o.route_w;
    for (size_t i = 0u, routes = src.size(); i < routes; ++i) {
        size_t route;
        int32_t e, tok;
        float w;
        src.read(i, route, e, tok, w);
        if (e < 0 || static_cast<uint32_t>(e) >= n) {
            put_unplaced<kRouteW>(slot_p, rw_p, route);
            continue;
        }
        put_row<kRouteW>(tok_p, w_p, slot_p, rw_p, at[e]++, route, tok, w);
    }
    for (const SlotRun& g : plan.groups) {
        const uint32_t end = g.row_off + g.total_rows;
        pad_rows(at[g.local_e] < end ? at[g.local_e] : end, end, o, false);
        if (o.slot_exp == nullptr) continue;
        const uint32_t real = g.row_off + (g.real_cnt < g.total_rows ? g.real_cnt : g.total_rows);
        const int32_t  ev   = g.local_e < o.exp_limit ? static_cast<int32_t>(g.local_e) : -1;
        std::fill_n(o.slot_exp + g.row_off, real - g.row_off, ev);
        std::fill_n(o.slot_exp + real, end - real, -1);
    }
}

// The link pass on restrict parameters: a pad store would otherwise alias the chunk fields and the tail and next
// entries (int32_t against uint32_t), so GCC would reload them every chunk.
template <bool kExp>
void link_walk(const SlotChunk* __restrict__ cks, size_t n_chunks, int32_t* __restrict__ tail,
               int32_t* __restrict__ next, uint64_t* __restrict__ pos, uint32_t* __restrict__ chunk,
               int32_t* __restrict__ tok_p, float* __restrict__ w_p, int32_t* __restrict__ exp_p) {
    for (size_t ci = 0u; ci < n_chunks; ++ci) {
        const SlotChunk c = cks[ci];
        const uint32_t  e = c.local_e;
        if (tail[e] < 0) {
            pos[e]   = c.row_off | (uint64_t(c.real_cnt) << 32);
            chunk[e] = static_cast<uint32_t>(ci);
        } else {
            next[static_cast<size_t>(tail[e])] = static_cast<int32_t>(ci);
        }
        tail[e] = static_cast<int32_t>(ci);
        for (uint32_t r = c.row_off + c.real_cnt, end = c.row_off + c.m_rows; r < end; ++r) {
            tok_p[r] = -1;
            w_p[r]   = 0.0f;
            if constexpr (kExp) exp_p[r] = -1;
        }
    }
}

// Chunks of one expert anywhere in the order: chunks linked per expert, pads filled up front.
inline void link_chunks(const SlotPlan& plan, uint32_t n, const SlotRows& o, SlotRowsScratch& sc) {
    const size_t n_chunks = plan.chunks.size();
    sc.tail.assign(n, -1);
    sc.next.assign(n_chunks, -1);
    if (sc.pos.size() < n) sc.pos.resize(n);
    if (sc.chunk.size() < n) sc.chunk.resize(n);
    if (o.slot_exp != nullptr) {
        return link_walk<true>(plan.chunks.data(), n_chunks, sc.tail.data(), sc.next.data(), sc.pos.data(),
                               sc.chunk.data(), o.slot_tok, o.slot_w, o.slot_exp);
    }
    link_walk<false>(plan.chunks.data(), n_chunks, sc.tail.data(), sc.next.data(), sc.pos.data(), sc.chunk.data(),
                     o.slot_tok, o.slot_w, nullptr);
}

// What the route loop writes into the expert column: nothing, the expert (exp_limit at or past n), or the expert
// below exp_limit and -1 past it.
enum class ExpCol : uint8_t { kNone, kPlain, kLimit };

// The route loop of linked chunks; every array a restrict parameter, the source a local copy (its counters in
// registers), one word a route for the expert's next row and rows left.
template <ExpCol kExp, bool kRouteW, class Src>
void walk_chained(Src src, uint32_t n, uint64_t* __restrict__ pos, uint32_t* __restrict__ chunk,
                  const int32_t* __restrict__ next, const SlotChunk* __restrict__ cks, int32_t* __restrict__ exp_p,
                  uint32_t lim, int32_t* __restrict__ tok_p, float* __restrict__ w_p, int32_t* __restrict__ slot_p,
                  float* __restrict__ rw_p) {
    constexpr uint64_t kOneLeft = uint64_t(1) << 32;
    for (size_t i = 0u, routes = src.size(); i < routes; ++i) {
        size_t route;
        int32_t e, tok;
        float w;
        src.read(i, route, e, tok, w);
        if (e < 0 || static_cast<uint32_t>(e) >= n) {
            put_unplaced<kRouteW>(slot_p, rw_p, route);
            continue;
        }
        uint64_t p = pos[e];
        if (p < kOneLeft) {  // no rows left: the expert's next chunk
            const uint32_t c = static_cast<uint32_t>(next[chunk[e]]);
            chunk[e] = c;
            p = cks[c].row_off | (uint64_t(cks[c].real_cnt) << 32);
        }
        pos[e] = p + 1u - kOneLeft;
        const uint32_t row = static_cast<uint32_t>(p);
        put_row<kRouteW>(tok_p, w_p, slot_p, rw_p, row, route, tok, w);
        if constexpr (kExp == ExpCol::kPlain) exp_p[row] = e;
        if constexpr (kExp == ExpCol::kLimit) exp_p[row] = static_cast<uint32_t>(e) < lim ? e : -1;
    }
}

template <ExpCol kExp, bool kRouteW, class Src>
void place_chained(const SlotPlan& plan, uint32_t n, const Src& src, const SlotRows& o, SlotRowsScratch& sc) {
    link_chunks(plan, n, o, sc);
    walk_chained<kExp, kRouteW>(src, n, sc.pos.data(), sc.chunk.data(), sc.next.data(), plan.chunks.data(),
                                o.slot_exp, o.exp_limit, o.slot_tok, o.slot_w, o.route_slot, o.route_w);
}

template <bool kRouteW, class Src>
void place_chained_any(const SlotPlan& plan, uint32_t n, const Src& src, const SlotRows& o, SlotRowsScratch& sc) {
    if (o.slot_exp == nullptr) return place_chained<ExpCol::kNone, kRouteW>(plan, n, src, o, sc);
    if (o.exp_limit >= n) return place_chained<ExpCol::kPlain, kRouteW>(plan, n, src, o, sc);
    place_chained<ExpCol::kLimit, kRouteW>(plan, n, src, o, sc);
}

template <class Src>
void place_any(const SlotPlan& plan, uint32_t n, Src& src, const SlotRows& o, SlotRowsScratch& sc) {
    const bool rw = o.route_w != nullptr;
    if (plan.runs_flat) {  // set by plan_slots: each expert's rows one range
        return rw ? place_flat<true>(plan, n, src, o, sc) : place_flat<false>(plan, n, src, o, sc);
    }
    return rw ? place_chained_any<true>(plan, n, src, o, sc) : place_chained_any<false>(plan, n, src, o, sc);
}

}  // namespace slot_rows_detail

// Places the routes of a plan from a route source; a route of an expert outside [0, n) is left unplaced. Every
// planned row is written (a route row or a pad).
template <class Src>
void place_slot_rows(const SlotPlan& plan, uint32_t n, Src& src, const SlotRows& o, SlotRowsScratch& sc) {
    if (o.route_slot == nullptr) return;
    if (plan.total_packed_rows > 0u && (o.slot_tok == nullptr || o.slot_w == nullptr)) return;
    slot_rows_detail::place_any(plan, n, src, o, sc);
}

}  // namespace banz::core::experts
