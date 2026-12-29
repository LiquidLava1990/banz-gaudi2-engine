// Families of routings for the list route simulator check (list_route_cases.hpp holds the pieces).
#pragma once

#include "list_route_cases.hpp"

namespace lrcase {

inline const char* const kFamilies[] = {"real_window", "real_mix", "real_live",       "uniform", "skewed",
                                        "one_expert",  "empty",    "short_step",      "holes",   "random_variants",
                                        "faults",      "host_ds",  "host_q4"};

// Now and then a pick left empty (a negative id: -1, -7 or the smallest int), which no card runs.
inline void punch_holes(Rng& g, lrref::Launch& l) {
    const int32_t holes[] = {-1, -7, std::numeric_limits<int32_t>::min()};
    for (uint32_t r = 0; r < uint32_t(l.rows); ++r)
        for (uint32_t k = 0; k < uint32_t(l.top_k); ++k)
            if (pick(g, 8) == 0) l.ids[size_t(r) * l.d.ids0 + k] = holes[pick(g, 3)];
}

// Distinct experts a row from `draw`, which returns a global expert id.
template <typename Draw>
void fill_rows(Rng& g, lrref::Launch& l, Draw draw) {
    for (uint32_t r = 0; r < uint32_t(l.rows); ++r) {
        std::set<int32_t> used;
        for (uint32_t k = 0; k < uint32_t(l.top_k); ++k) {
            int32_t e = draw(r, k);
            while (used.count(e) != 0) e = draw(r, k);
            used.insert(e);
            set_pick(l, r, k, e, weight(g));
        }
    }
}

// Popularity falling as 1 / rank^s over a shuffled expert order.
inline void skewed_picks(Rng& g, lrref::Launch& l) {
    const double s = std::array<double, 4>{0.8, 1.2, 2.0, 3.0}[pick(g, 4)];
    std::vector<int32_t> order(size_t(l.n_experts));
    for (int32_t e = 0; e < l.n_experts; ++e) order[size_t(e)] = e;
    std::shuffle(order.begin(), order.end(), g);
    std::vector<double> pop(order.size());
    for (size_t i = 0; i < pop.size(); ++i) pop[size_t(order[i])] = 1.0 / std::pow(double(i + 1), s);
    std::discrete_distribution<int32_t> d(pop.begin(), pop.end());
    fill_rows(g, l, [&](uint32_t, uint32_t) { return d(g); });
}

// Every row sends one pick to the same expert; with one pick a row everything goes there.
inline void one_expert_picks(Rng& g, lrref::Launch& l) {
    const int32_t hot = int32_t(pick(g, uint32_t(l.n_experts)));
    std::vector<uint32_t> at(size_t(l.rows));
    for (uint32_t& k : at) k = pick(g, uint32_t(l.top_k));
    fill_rows(g, l, [&](uint32_t r, uint32_t k) {
        if (k == at[r]) return hot;
        int32_t e = hot;
        while (e == hot) e = int32_t(pick(g, uint32_t(l.n_experts)));
        return e;
    });
}

// Picks only of experts another card holds: this card's list is empty.
inline void empty_picks(Rng& g, lrref::Launch& l) {
    const std::vector<int32_t> map = lrref::local_of(l);
    std::vector<int32_t> other;
    for (int32_t e = 0; e < l.n_experts; ++e)
        if (map[size_t(e)] < 0) other.push_back(e);
    fill_rows(g, l, [&](uint32_t, uint32_t) { return other[pick(g, uint32_t(other.size()))]; });
}

// Rows of the recorded picks: a window of consecutive rows of one dump, or rows drawn from every dump.
inline void real_picks(Rng& g, lrref::Launch& l, const RealPicks& rp, bool window) {
    const size_t total = rp.ids.size() / rp.top_k;
    std::vector<size_t> src(size_t(l.rows));
    if (window) {
        size_t d = pick(g, uint32_t(rp.dump_rows.size())), first = 0;
        for (size_t i = 0; i < d; ++i) first += rp.dump_rows[i];
        const size_t n = rp.dump_rows[d], at = first + (n > src.size() ? pick(g, uint32_t(n - src.size() + 1)) : 0);
        for (size_t i = 0; i < src.size(); ++i) src[i] = first + (at - first + i) % n;
    } else {
        for (size_t& s : src) s = pick(g, uint32_t(total));
    }
    for (uint32_t r = 0; r < uint32_t(l.rows); ++r)
        for (uint32_t k = 0; k < rp.top_k; ++k)
            set_pick(l, r, k, rp.ids[src[r] * rp.top_k + k], bits(rp.w[src[r] * rp.top_k + k]));
}

// Rows of a bucket for top k picks a row: 1 to 256 and at most 2,048 picks.
inline int32_t rows_for(Rng& g, int32_t top_k) {
    return 1 + int32_t(pick(g, uint32_t(std::min<int32_t>(256, 2048 / top_k))));
}

// Shape, layout and variant table of a routing; rows 48 (the live 8 chat width) one time in four; the step's rows
// one below the bucket or less one time in four (`short_step`: always).
inline Routing frame(Rng& g, const Model& m, bool ep_only, bool random_table, bool short_step = false) {
    Routing rt;
    lrref::Launch& l = rt.l;
    l.n_experts = m.n_experts, l.top_k = m.top_k;
    l.rows = (g() % 4u == 0u) ? 48 : rows_for(g, m.top_k);
    place(g, rt, ep_only);
    const int32_t m_big = (g() & 1u) != 0 ? std::min<int32_t>(256, std::max<int32_t>(64, l.rows)) : l.rows;
    if (random_table) random_variants(g, l, m_big);
    else superset_variants(g, l, m_big);
    size_tensors(g, l, m_big);
    l.step_rows = (short_step || g() % 4u == 0u) ? int32_t(pick(g, uint32_t(l.rows) + 1u)) : l.rows;
    return rt;
}

// The live 8 chat step of the list chain: 48 rows, EP4 strided (one card of four, picked at random), the superset
// variant table (M 8 and 48), tensors of exactly the needed sizes. The cycle figure of the report comes from this.
inline Routing live_frame(Rng& g, const Model& m) {
    Routing rt;
    lrref::Launch& l = rt.l;
    l.n_experts = m.n_experts, l.top_k = m.top_k, l.rows = 48, l.step_rows = 48;
    l.stride = 4, l.base = int32_t(pick(g, 4)), l.n_local = m.n_experts / 4, rt.layout = "EP4s";
    superset_variants(g, l, 48);
    lrref::Dims& d = l.d;
    d.ids0 = d.w0 = d.sr0 = uint32_t(l.top_k), d.ids1 = d.w1 = d.sr1 = 48;
    d.tok0 = d.tw0 = 48, d.tok1 = d.tw1 = jobs_needed(l), d.list0 = 16 + (d.tok1 + 1) / 2, d.live0 = 1;
    l.ids.assign(size_t(d.ids0) * d.ids1, -7);
    l.w.assign(size_t(d.w0) * d.w1, 0u);
    return rt;
}

}  // namespace lrcase
