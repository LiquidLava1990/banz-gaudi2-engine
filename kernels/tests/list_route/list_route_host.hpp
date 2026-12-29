// The host's plan as the list route kernel must reproduce it: the live compact loop's tight M plan
// (engine/include/banz/core/experts/tight_m_plan.hpp: collect_tight_m_routed_into, build_tight_m_plan,
// scatter_tight_m_tokens_span, the same functions run_layer calls at compact_loop.hpp:3192 to 3263) on recorded
// routes, carried into the superset chain's places: job j = local expert e * V + variant v, rows of expert e from
// e * m_max, the variant menu = every M the host can pick for 1 to bucket rows picks. The kernel's simulator bytes
// must equal these, and so must the CPU reference's.
//
// Live rules copied by value (SMALL_M8 off, no EPLB, one chunk a step): M_exp of a bucket (compact_switches.hpp
// compact_moe_bucket_m), cap = n_local * M_exp, or n_local * min(M_exp, rows) when M_exp >= rows (compact_loop.hpp
// :1608), the M 4 bucket only when M_exp >= rows (:1858, :3210), the bucket of a step = the first padded row bucket
// holding its rows (step_executor.hpp kPaddedRowBuckets).
#pragma once

#include <array>

#include "banz/core/experts/tight_m_plan.hpp"
#include "list_route_cases.hpp"

namespace lrhost {

namespace ex = banz::core::experts;

inline constexpr std::array<uint32_t, 14> kBuckets{1u, 4u, 5u, 6u, 8u, 16u, 24u, 32u, 48u, 64u, 72u, 96u, 128u, 256u};

inline uint32_t bucket_of(uint32_t rows) {
    for (uint32_t b : kBuckets)
        if (rows <= b) return b;
    return 0u;
}

inline uint32_t bucket_m(uint32_t r) {
    if (r == 0u || r >= 512u) return 128u;
    if (r >= 256u) return 64u;
    if (r > 128u) return 32u;
    if (r >= 64u) return 16u;
    return 8u;
}

// The host's plan inputs for one bucket and the superset menu that holds every M it can pick there.
struct Shape {
    uint32_t bucket = 0u, m_exp = 0u, cap = 0u;
    uint8_t mask = 0u;
    std::vector<uint32_t> heights;
};

inline Shape shape_of(uint32_t bucket, uint32_t n_local) {
    Shape s;
    s.bucket = bucket;
    s.m_exp = bucket_m(bucket);
    const bool small = s.m_exp >= bucket;
    s.cap = small ? std::min(n_local * s.m_exp, n_local * bucket) : n_local * s.m_exp;
    s.mask = small ? ex::kTightMAllMask : ex::kTightMNoM4Mask;
    std::set<uint32_t> hs;
    for (uint32_t c = 1u; c <= bucket; ++c) hs.insert(ex::tight_m_bucket_for_mask(c, s.mask));
    s.heights.assign(hs.begin(), hs.end());
    return s;
}

// Superset variant table (expert major) and tensor sizes of a launch for `shape`.
inline void superset_launch(lrref::Launch& l, const Shape& s) {
    const int32_t nv = int32_t(s.heights.size()), m_max = int32_t(s.heights.back());
    l.variants.clear();
    for (int32_t v = 0; v < nv; ++v) l.variants.insert(l.variants.end(), {int32_t(s.heights[size_t(v)]), v, nv, 0, m_max});
    lrref::Dims& d = l.d;
    d.var0 = 5, d.var1 = uint32_t(nv);
    d.ids0 = d.w0 = d.sr0 = uint32_t(l.top_k), d.ids1 = d.w1 = d.sr1 = uint32_t(l.rows);
    d.tok0 = d.tw0 = uint32_t(m_max), d.tok1 = d.tw1 = uint32_t(l.n_local * nv);
    d.list0 = 16 + (d.tok1 + 1) / 2, d.live0 = 1;
}

// What the host plan gives for one card, carried into the superset places (bytes of the four output regions).
struct HostOut {
    bool fits = false;      // the host's tight M plan fits its cap (else the live step takes its overflow path)
    bool in_menu = true;    // every M the host picked is a superset height
    uint32_t active = 0u;
    uint32_t packed_rows = 0u;
};

// Superset row of host packed row `hs`: the group holding it, e * m_max + its position.
inline int32_t superset_row(const ex::TightMPackPlan& plan, int32_t hs, uint32_t m_max) {
    for (const ex::TightMExpertGroup& eg : plan.groups)
        if (uint32_t(hs) >= eg.row_off && uint32_t(hs) < eg.row_off + eg.total_rows)
            return int32_t(eg.local_e * m_max + (uint32_t(hs) - eg.row_off));
    return -2;
}

// Runs the host plan of card (rank, world) on the launch's live rows and writes what the kernel must write into `x`
// (images pre-filled with the 0x5A fill). `plant` != 0 moves one byte the way a wrong plan would (the check's
// control). Returns the plan facts.
inline HostOut host_expected(const lrref::Launch& l, const Shape& s, uint32_t rank, uint32_t world, lrref::Expected& x,
                             uint32_t plant) {
    HostOut o;
    const uint32_t live = uint32_t(l.step_rows), k = uint32_t(l.top_k), nl = uint32_t(l.n_local);
    const uint32_t nv = uint32_t(s.heights.size()), m_max = s.heights.back();
    std::vector<uint32_t> counts(nl, 0u);
    std::vector<ex::TightMRoutedItem> items(size_t(std::max(1u, live * k)));
    std::vector<float> wf(l.w.size());
    std::memcpy(wf.data(), l.w.data(), wf.size() * 4);
    const uint32_t n = live == 0u ? 0u
                                  : ex::collect_tight_m_routed_into(l.ids.data(), wf.data(), live, k, rank, world, nl,
                                                                    counts.data(), items.data());
    ex::TightMPackPlan plan;
    o.fits = ex::build_tight_m_plan(nl, s.cap, s.mask, counts.data(), plan, nl);
    o.active = plan.active_experts;
    o.packed_rows = plan.total_packed_rows;
    if (!o.fits) return o;
    std::vector<int32_t> bkt_tok(plan.total_packed_rows + 1u), slot(size_t(l.rows) * k, -1);
    std::vector<float> bkt_w(plan.total_packed_rows + 1u);
    std::vector<uint32_t> cursor;
    ex::scatter_tight_m_tokens_span(plan, nl, items.data(), n, cursor, bkt_tok.data(), bkt_w.data(), slot.data(),
                                    size_t(live) * k, true, nullptr, nl);
    std::vector<uint16_t> jobs;
    for (const ex::TightMExpertGroup& eg : plan.groups) {
        const auto it = std::find(s.heights.begin(), s.heights.end(), eg.first_m);
        if (it == s.heights.end() || eg.chunk_end - eg.chunk_beg != 1u) { o.in_menu = false; continue; }
        const uint32_t v = uint32_t(it - s.heights.begin()), j = eg.local_e * nv + v;
        jobs.push_back(uint16_t(j));
        for (uint32_t p = 0u; p < eg.first_m; ++p) {
            lrref::put32(x.tok, (size_t(j) * l.d.tok0 + p) * 4, uint32_t(bkt_tok[eg.row_off + p]));
            lrref::put32(x.w, (size_t(j) * l.d.tw0 + p) * 4, lrcase::bits(bkt_w[eg.row_off + p]));
        }
    }
    bool planted = plant != 2u;
    for (size_t t = 0; t < slot.size(); ++t) {
        int32_t row = slot[t] < 0 ? -1 : superset_row(plan, slot[t], m_max);
        if (!planted && row >= 0) row += 1, planted = true;  // control: one pick's row one place off
        lrref::put32(x.slot_row, t * 4, uint32_t(row));
    }
    std::sort(jobs.begin(), jobs.end());
    if (plant == 1u && !jobs.empty()) jobs.back() = uint16_t(jobs.back() + 1u);  // control: a job one place off
    if (jobs.size() % 2 != 0) jobs.push_back(0xFFFFu);
    std::memcpy(x.list.data() + lrref::kOrderByte, jobs.data(), jobs.size() * 2);
    x.count_word = uint32_t(plan.active_experts);
    lrref::put32(x.list, 0, x.count_word);
    return o;
}

// A step of `chats` chats, chat c with rows[c] rows: each chat a window of consecutive rows of one recorded dump
// (one chat's draft rows), chats from dumps drawn at random; weights as recorded.
inline void chat_rows(lrcase::Rng& g, lrref::Launch& l, const lrcase::RealPicks& rp, const std::vector<uint32_t>& rows) {
    uint32_t r = 0;
    for (uint32_t n : rows) {
        size_t d = lrcase::pick(g, uint32_t(rp.dump_rows.size())), first = 0;
        for (size_t i = 0; i < d; ++i) first += rp.dump_rows[i];
        const size_t len = rp.dump_rows[d], at = lrcase::pick(g, uint32_t(len));
        for (uint32_t i = 0; i < n; ++i, ++r) {
            const size_t src = first + (at + i) % len;
            for (uint32_t k = 0; k < rp.top_k; ++k)
                lrcase::set_pick(l, r, k, rp.ids[src * rp.top_k + k], lrcase::bits(rp.w[src * rp.top_k + k]));
        }
    }
}

// Chats and rows a chat of one host family step. DeepSeek (rows a chat 6, 4 from 17 chats as live; now and then a
// mix of 1 to 6), Qwen4 (8 rows a chat): the law's chat counts 1, 2, 4, 8, 12, 16 and 24, and any count to 24
// (Qwen4 to 32, its eight card form).
inline std::vector<uint32_t> step_chats(lrcase::Rng& g, bool q4) {
    static const uint32_t law[] = {1u, 2u, 4u, 8u, 12u, 16u, 24u};
    const uint32_t u = lrcase::pick(g, 10);
    const uint32_t chats = u < 7u ? law[u] : 1u + lrcase::pick(g, q4 ? 32u : 24u);
    std::vector<uint32_t> rows(chats, q4 ? 8u : (chats >= 17u ? 4u : 6u));
    if (!q4 && lrcase::pick(g, 4) == 0u)
        for (uint32_t& n : rows) n = 1u + lrcase::pick(g, 6);
    if (!q4 && lrcase::pick(g, 6) == 0u)  // 24 chats at 6 rows (144 rows, bucket 256), outside live today
        rows.assign(24u, 6u);
    return rows;
}

// One host family routing: the step's chats from recorded picks, its bucket, one card of the layout.
inline lrcase::Routing host_routing(lrcase::Rng& g, const lrcase::RealPicks& rp, bool q4, Shape& shape,
                                    uint32_t& rank, uint32_t& world) {
    lrcase::Routing rt;
    lrref::Launch& l = rt.l;
    const std::vector<uint32_t> rows = step_chats(g, q4);
    uint32_t live = 0u;
    for (uint32_t n : rows) live += n;
    world = q4 ? 1u : 4u;
    rank = lrcase::pick(g, world);
    l.n_experts = int32_t(rp.n_experts), l.top_k = int32_t(rp.top_k);
    l.rows = int32_t(bucket_of(live)), l.step_rows = int32_t(live);
    l.n_local = l.n_experts / int32_t(world), l.base = int32_t(rank), l.stride = int32_t(world);
    rt.layout = (q4 ? "TP1_rows" : "EP4s_rows") + std::to_string(l.rows);
    shape = shape_of(uint32_t(l.rows), uint32_t(l.n_local));
    superset_launch(l, shape);
    l.ids.assign(size_t(l.d.ids0) * l.d.ids1, 0);
    l.w.assign(size_t(l.d.w0) * l.d.w1, 0u);
    chat_rows(g, l, rp, rows);
    lrcase::poison_tail(l);
    return rt;
}

}  // namespace lrhost
