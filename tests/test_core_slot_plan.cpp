// CPU unit test: one expert slot planner for every model (banz/core/experts/slot_plan.hpp, plan_slots).
//
// Its callers must give, field for field, what the two planners it replaced gave (frozen at 40e275e in
// core_slot_plan_frozen.hpp):
//   1. the tight bucket plan of the many row expert loop (build_tight_m_plan): masks, caps past and under, replica
//      slots after the primary ones, split experts in the tallest bin, local expert counts of 1, 2, 4 and 8 cards;
//   2. the grouped expert plan of the one card and TP runners (plan_qwen4_moe_buckets_fast): heights 1 and 2 on and
//      off, largest chunk 32, 48, 64, 128, 256, ordered and not, bad expert ids, rows 1 to 4096; it is also checked
//      against the reference banz_moe_mme::plan_moe_buckets.
// A control sees a changed number in the rule. Host time a call, old against new, is printed as [info] lines (M).

#include "banz_qwen4_p3_helpers.hpp"
#include "banz/core/experts/slot_plan.hpp"
#include "banz/core/experts/slot_rows.hpp"
#include "banz/core/experts/tight_m_plan.hpp"
#include "core_slot_plan_frozen.hpp"

#include <chrono>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

namespace {

namespace ex = banz::core::experts;

int g_checks = 0;
int g_fails  = 0;

void check(bool cond, const std::string& msg) {
    ++g_checks;
    if (!cond) {
        ++g_fails;
        if (g_fails <= 25) std::printf("FAIL: %s\n", msg.c_str());
    }
}

bool same_plan(const ex::TightMPackPlan& a, const ex::TightMPackPlan& b) {
    if (a.fits != b.fits || a.total_packed_rows != b.total_packed_rows || a.skipped_experts != b.skipped_experts ||
        a.active_experts != b.active_experts) {
        return false;
    }
    if (!a.fits) return true;  // a refused plan: only the counts above are read by callers
    if (a.groups.size() != b.groups.size() || a.chunks.size() != b.chunks.size()) return false;
    for (size_t i = 0; i < a.groups.size(); ++i) {
        const auto &x = a.groups[i], &y = b.groups[i];
        if (x.local_e != y.local_e || x.chunk_beg != y.chunk_beg || x.chunk_end != y.chunk_end ||
            x.row_off != y.row_off || x.total_rows != y.total_rows || x.first_m != y.first_m ||
            x.real_cnt != y.real_cnt) {
            return false;
        }
    }
    for (size_t i = 0; i < a.chunks.size(); ++i) {
        const auto &x = a.chunks[i], &y = b.chunks[i];
        if (x.local_e != y.local_e || x.row_off != y.row_off || x.m_rows != y.m_rows || x.real_cnt != y.real_cnt) {
            return false;
        }
    }
    return true;
}

bool same_buckets(const banz_moe_mme::MoeBucketPlan& a, const banz_moe_mme::MoeBucketPlan& b) {
    if (a.num_tokens != b.num_tokens || a.top_k != b.top_k || a.m_tot != b.m_tot ||
        a.buckets.size() != b.buckets.size()) {
        return false;
    }
    for (size_t i = 0; i < a.buckets.size(); ++i) {
        const auto &x = a.buckets[i], &y = b.buckets[i];
        if (x.expert_id != y.expert_id || x.slot_start != y.slot_start || x.count != y.count || x.m_pad != y.m_pad) {
            return false;
        }
    }
    return a.slot_tok == b.slot_tok && a.slot_exp == b.slot_exp && a.slot_rw == b.slot_rw &&
           a.tok_slot == b.tok_slot && a.tok_w == b.tok_w;
}

std::vector<uint32_t> make_counts(std::mt19937& rng, uint32_t n, uint32_t routes, int shape) {
    std::vector<uint32_t> c(n, 0u);
    if (shape == 0 || n == 0u) return c;
    std::uniform_int_distribution<uint32_t> pick(0u, n - 1u);
    for (uint32_t r = 0; r < routes; ++r) {
        uint32_t e = pick(rng);
        if (shape == 2 && (r % 3u) == 0u) e = e % 4u;  // a few hot experts: split chunks
        ++c[e];
    }
    return c;
}

// 1. The many row loop's tight bucket plan, local expert counts of 1, 2, 4 and 8 cards (384 experts).
void test_tight_plan() {
    std::mt19937 rng(41u);
    const uint8_t masks[] = {ex::kTightMAllMask, ex::kTightMNoM4Mask, 0x3Eu, 0x1Fu, 0x0Fu, 0x02u, 0x40u, 0x55u, 0u};
    int compared = 0, refused = 0, split_top = 0;
    for (uint32_t world : {1u, 2u, 4u, 8u}) {
        const uint32_t n_local = 384u / world;
        for (uint32_t extra : {0u, 8u, 16u}) {
            const uint32_t n_slots = n_local + extra;
            for (uint8_t mask : masks) {
                for (uint32_t routes : {0u, 1u, 6u, 48u, 288u, 1536u, 6144u}) {
                    for (int shape : {0, 1, 2}) {
                        const auto counts = make_counts(rng, n_slots, routes, shape);
                        for (uint32_t cap : {16384u, 1536u, 256u, 64u}) {
                            for (uint32_t nl : {0u, n_local}) {
                                ex::TightMPackPlan a, b;
                                const bool ra = frozen::build_tight_m_plan(n_slots, cap, mask, counts.data(), a, nl);
                                const bool rb = ex::build_tight_m_plan(n_slots, cap, mask, counts.data(), b, nl);
                                ++compared;
                                refused += ra ? 0 : 1;
                                for (const auto& g : a.groups) split_top += (g.chunk_end - g.chunk_beg > 1u) ? 1 : 0;
                                if (ra != rb || !same_plan(a, b)) {
                                    check(false, "tight plan differs: world " + std::to_string(world) + " slots " +
                                                     std::to_string(n_slots) + " mask " + std::to_string(mask) +
                                                     " routes " + std::to_string(routes) + " cap " +
                                                     std::to_string(cap) + " n_local " + std::to_string(nl));
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    check(compared > 4000 && refused > 100 && split_top > 100, "tight plan cases cover refusals and split experts");
    std::printf("[info] tight plan: %d cases, %d refused by the cap, %d split experts\n", compared, refused, split_top);
    ex::TightMPackPlan p;
    check(!ex::build_tight_m_plan(4u, 64u, ex::kTightMAllMask, nullptr, p, 0u), "tight plan refuses missing counts");
}

// 1b. Rows of the tight plan (scatter_tight_m_tokens_span, now the core place_slot_rows): routed items in route order
// over primary and replica slots, the expert column on and off, replicas marked -1, the row map cleared or not.
void test_tight_rows() {
    std::mt19937 rng(5u);
    std::uniform_real_distribution<float> wd(0.0f, 1.0f);
    int compared = 0;
    for (uint32_t world : {1u, 2u, 4u, 8u}) {
        const uint32_t n_local = 384u / world;
        for (uint32_t extra : {0u, 16u}) {
            const uint32_t n_slots = n_local + extra;
            for (uint32_t rows : {1u, 8u, 48u, 96u, 512u}) {
                const size_t n_tk = size_t(rows) * 6u;
                std::uniform_int_distribution<uint32_t> pick(0u, n_slots - 1u);
                std::vector<ex::TightMRoutedItem> items;
                std::vector<uint32_t> counts(n_slots, 0u);
                for (size_t tk = 0; tk < n_tk; ++tk) {
                    if (pick(rng) % 3u == 0u) continue;  // a route of another card
                    const uint32_t l = (tk % 5u == 0u) ? pick(rng) % 3u : pick(rng);
                    items.push_back(ex::TightMRoutedItem{uint32_t(tk), int32_t(tk / 6u), wd(rng), l});
                    ++counts[l];
                }
                for (uint8_t mask : {ex::kTightMAllMask, ex::kTightMNoM4Mask, uint8_t(0x1Fu)}) {
                    ex::TightMPackPlan plan;
                    if (!ex::build_tight_m_plan(n_slots, 1u << 20, mask, counts.data(), plan, n_local)) continue;
                    for (int variant = 0; variant < 4; ++variant) {
                        const bool exp_on = (variant & 1) != 0, clear = (variant & 2) != 0;
                        const uint32_t nl = exp_on && extra > 0u ? n_local : 0u;
                        const size_t total = plan.total_packed_rows;
                        std::vector<int32_t> tok_a(total, 7), tok_b(total, 7), row_a(n_tk, 9), row_b(n_tk, 9);
                        std::vector<int32_t> exp_a(total, 5), exp_b(total, 5);
                        std::vector<float>   w_a(total, 3.0f), w_b(total, 3.0f);
                        std::vector<uint32_t> cur_a, cur_b;
                        frozen::scatter_tight_m_tokens_span(plan, n_slots, items.data(), items.size(), cur_a,
                                                            tok_a.data(), w_a.data(), row_a.data(), n_tk, clear,
                                                            exp_on ? exp_a.data() : nullptr, nl);
                        ex::scatter_tight_m_tokens_span(plan, n_slots, items.data(), items.size(), cur_b,
                                                        tok_b.data(), w_b.data(), row_b.data(), n_tk, clear,
                                                        exp_on ? exp_b.data() : nullptr, nl);
                        ++compared;
                        check(tok_a == tok_b && w_a == w_b && row_a == row_b && exp_a == exp_b,
                              "tight rows differ: world " + std::to_string(world) + " slots " +
                                  std::to_string(n_slots) + " rows " + std::to_string(rows) + " variant " +
                                  std::to_string(variant));
                    }
                }
            }
        }
    }
    check(compared > 300, "tight rows cases");
    std::printf("[info] tight rows: %d cases\n", compared);
}

void fill_routes(std::mt19937& rng, uint32_t T, uint32_t k, uint32_t E, int shape, std::vector<int32_t>& ids,
                 std::vector<float>& w) {
    ids.resize(size_t(T) * k);
    w.resize(ids.size());
    std::uniform_int_distribution<uint32_t> pick(0u, E - 1u);
    std::uniform_real_distribution<float>   wd(0.0f, 1.0f);
    for (size_t r = 0; r < ids.size(); ++r) {
        uint32_t e = pick(rng);
        if (shape == 2 && (r % 2u) == 0u) e = e % 3u;
        ids[r] = int32_t(e);
        if (shape == 3 && (r % 17u) == 0u) ids[r] = (r % 2u) ? -1 : int32_t(E + 5u);
        w[r] = wd(rng);
    }
}

// The slim path of the grouped expert loop reads a chunk's number inside its expert (k-th chunk of that expert in
// the order) and whether any expert split (more chunks than active experts); both must match the frozen groups.
void check_parts(const std::vector<frozen::FastMoeBucketScratch::RawGrp>& old_order,
                 const banz_qwen4_p3::FastMoeBucketScratch& sc, const std::string& where) {
    const auto& chunks = sc.slots.chunks;
    bool ok = old_order.size() == chunks.size();
    std::vector<uint32_t> part_of(256u, 0u);
    bool old_split = false;
    for (size_t i = 0; ok && i < chunks.size(); ++i) {
        ok = old_order[i].e == chunks[i].local_e && old_order[i].off == part_of[chunks[i].local_e]++;
        old_split |= old_order[i].off > 0u;
    }
    const bool new_split = chunks.size() > size_t(256u - sc.slots.skipped_experts);
    check(ok && old_split == new_split, "chunk numbers or split flag differ: " + where);
}

// 2. The grouped expert plan (256 experts, top 8); TP runners see the same input on every card.
void test_bucket_plan() {
    std::mt19937 rng(7u);
    int compared = 0;
    std::vector<int32_t> ids;
    std::vector<float>   w;
    banz_qwen4_p3::FastMoeBucketScratch sc;
    frozen::FastMoeBucketScratch        fsc;
    for (uint32_t T : {1u, 2u, 3u, 8u, 16u, 33u, 64u, 128u, 512u, 4096u}) {
        for (int shape : {1, 2, 3}) {
            fill_routes(rng, T, 8u, 256u, shape, ids, w);
            for (bool small : {false, true}) {
                for (uint32_t max_m : {32u, 48u, 64u, 128u, 256u, 512u}) {
                    for (bool sort : {true, false}) {
                        banz_moe_mme::MoeBucketPlan a, b, c;
                        fsc.sorted_grps.clear();
                        frozen::plan_qwen4_moe_buckets_fast(T, 8u, 256u, ids.data(), w.data(), small, max_m, sort,
                                                            fsc, a);
                        banz_qwen4_p3::plan_qwen4_moe_buckets_fast(T, 8u, 256u, ids.data(), w.data(), small, max_m,
                                                                   sort, sc, b);
                        ++compared;
                        check_parts(fsc.sorted_grps.empty() ? fsc.grps : fsc.sorted_grps, sc, "rows " +
                                    std::to_string(T) + " max " + std::to_string(max_m));
                        check(same_buckets(a, b), "bucket plan differs: rows " + std::to_string(T) + " shape " +
                                                      std::to_string(shape) + " small " + std::to_string(small) +
                                                      " max " + std::to_string(max_m) + " sort " +
                                                      std::to_string(sort));
                        if (shape != 3) {
                            banz_moe_mme::plan_moe_buckets(T, 8u, 256u, ids.data(), w.data(), small, max_m, sort, c);
                            check(same_buckets(c, b), "bucket plan differs from the reference: rows " +
                                                          std::to_string(T) + " max " + std::to_string(max_m));
                        }
                    }
                }
            }
        }
    }
    std::printf("[info] bucket plan: %d cases\n", compared);
}

// Menu rules and a control: a changed number in the rule must change a plan.
void test_menu_and_control() {
    ex::SlotMenu m;
    const uint32_t bad0[] = {4u, 0u};
    check(!ex::make_slot_menu(bad0, 2u, m), "menu refuses a height of 0");
    check(!ex::make_slot_menu(bad0, 0u, m), "menu refuses no heights");
    const uint32_t long_menu[13] = {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u, 10u, 11u, 12u, 13u};
    check(!ex::make_slot_menu(long_menu, 13u, m), "menu refuses 13 heights");
    const uint32_t q[] = {4u, 8u, 16u, 32u, 64u, 48u};
    check(ex::make_slot_menu(q, 6u, m), "menu of a 48 row largest chunk");
    check(m.pick(40u) == 64u && m.pick(3u) == 4u && m.pick(100u) == 48u, "pick takes the first height that holds");
    check(m.rank_of(64u) == 0u && m.rank_of(48u) == 1u && m.rank_of(4u) == 5u && m.bins == 6u, "ranks tallest first");
    const uint32_t dup[] = {4u, 64u, 64u};
    check(ex::make_slot_menu(dup, 3u, m) && m.bins == 2u && m.rank_of(64u) == 0u, "equal heights share a rank");

    ex::SlotRule r = ex::tight_m_slot_rule(ex::kTightMNoM4Mask, 16384u, 104u, 96u);
    std::mt19937 rng(3u);
    int moved = 0;
    for (int i = 0; i < 50; ++i) {
        const auto counts = make_counts(rng, 104u, 6144u, 2);  // hot experts over 256 rows: split
        ex::SlotPlan a, b;
        ex::SlotPlanScratch sc;
        ex::plan_slots(r, counts.data(), 104u, a, sc);
        ex::SlotRule changed = r;
        changed.tall_by_rows = false;
        ex::plan_slots(changed, counts.data(), 104u, b, sc);
        moved += same_plan(a, b) ? 0 : 1;
    }
    check(moved > 0, "control: tall_by_rows off changes a plan");

    // The chunk list alone (keep_runs false) equals the chunks of the full plan, both orders, caps past and under.
    int chunk_cases = 0;
    for (int i = 0; i < 200; ++i) {
        const auto counts = make_counts(rng, 256u, 64u << (i % 7), 2);
        for (bool sort : {true, false}) {
            for (uint64_t cap : {uint64_t(1) << 40, uint64_t(512)}) {
                ex::SlotRule full;
                check(banz_moe_mme::bucket_slot_rule(i % 2 == 0, 128u, sort, full), "bucket rule");
                full.cap = cap;
                ex::SlotRule only = full;
                full.keep_runs = true;
                ex::SlotPlan a, b;
                ex::SlotPlanScratch sc;
                const bool ra = ex::plan_slots(full, counts.data(), 256u, a, sc);
                const bool rb = ex::plan_slots(only, counts.data(), 256u, b, sc);
                bool same = ra == rb && a.total_packed_rows == b.total_packed_rows && b.groups.empty() &&
                            a.skipped_experts == b.skipped_experts;
                for (size_t c = 0; same && ra && c < a.chunks.size(); ++c) {
                    same = c < b.chunks.size() && a.chunks[c].local_e == b.chunks[c].local_e &&
                           a.chunks[c].row_off == b.chunks[c].row_off && a.chunks[c].m_rows == b.chunks[c].m_rows &&
                           a.chunks[c].real_cnt == b.chunks[c].real_cnt;
                }
                same = same && (!ra || a.chunks.size() == b.chunks.size());
                check(same, "chunk list alone differs from the full plan, case " + std::to_string(i));
                ++chunk_cases;
            }
        }
    }
    std::printf("[info] chunk list alone: %d cases\n", chunk_cases);
}

template <class Fn>
double ns_a_call(Fn&& fn, int reps) {
    for (int i = 0; i < reps / 10; ++i) fn();
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; ++i) fn();
    const auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::nano>(t1 - t0).count() / reps;
}

// Host time a call (M): old and new on the shapes the live paths plan, best of 5.
void time_calls() {
    std::mt19937 rng(11u);
    for (uint32_t routes : {48u, 288u, 576u}) {  // 8, 48, 96 rows of top 6 over 4 cards, 96 + 8 slots
        const auto counts = make_counts(rng, 104u, routes, 1);
        ex::TightMPackPlan a, b;
        double t_old = 1e30, t_new = 1e30;
        for (int k = 0; k < 5; ++k) {
            t_old = std::min(t_old, ns_a_call([&] { frozen::build_tight_m_plan(104u, 16384u, ex::kTightMNoM4Mask,
                                                                                counts.data(), a, 96u); }, 20000));
            t_new = std::min(t_new, ns_a_call([&] { ex::build_tight_m_plan(104u, 16384u, ex::kTightMNoM4Mask,
                                                                            counts.data(), b, 96u); }, 20000));
        }
        std::printf("[info] time tight plan routes %u: old %.0f ns, new %.0f ns a call\n", routes, t_old, t_new);
    }
    for (uint32_t rows : {8u, 48u, 96u}) {  // the tight rows of one card of 4: 96 + 8 slots, top 6
        std::vector<ex::TightMRoutedItem> items;
        std::vector<uint32_t> counts(104u, 0u);
        std::uniform_int_distribution<uint32_t> pick(0u, 103u);
        for (uint32_t tk = 0; tk < rows * 6u; tk += 4u) {  // about a quarter of the routes are this card's
            const uint32_t l = pick(rng);
            items.push_back(ex::TightMRoutedItem{tk, int32_t(tk / 6u), 0.5f, l});
            ++counts[l];
        }
        ex::TightMPackPlan plan;
        ex::build_tight_m_plan(104u, 16384u, ex::kTightMNoM4Mask, counts.data(), plan, 96u);
        std::vector<int32_t> tok(plan.total_packed_rows), row(rows * 6u), exp(plan.total_packed_rows);
        std::vector<float>   wv(plan.total_packed_rows);
        std::vector<uint32_t> cur;
        double t_old = 1e30, t_new = 1e30;
        for (int k = 0; k < 5; ++k) {
            t_old = std::min(t_old, ns_a_call([&] { frozen::scatter_tight_m_tokens_span(plan, 104u, items.data(),
                                                        items.size(), cur, tok.data(), wv.data(), row.data(),
                                                        row.size(), false, exp.data(), 96u); }, 20000));
            t_new = std::min(t_new, ns_a_call([&] { ex::scatter_tight_m_tokens_span(plan, 104u, items.data(),
                                                        items.size(), cur, tok.data(), wv.data(), row.data(),
                                                        row.size(), false, exp.data(), 96u); }, 20000));
        }
        std::printf("[info] time tight rows %u: old %.0f ns, new %.0f ns a call\n", rows, t_old, t_new);
    }
    std::vector<int32_t> ids;
    std::vector<float>   w;
    for (uint32_t T : {8u, 16u, 64u, 128u, 4096u}) {
        fill_routes(rng, T, 8u, 256u, 1, ids, w);
        banz_moe_mme::MoeBucketPlan a, b;
        banz_qwen4_p3::FastMoeBucketScratch sc;
        frozen::FastMoeBucketScratch        fsc;
        const int reps = T >= 4096u ? 300 : 20000;
        double t_old = 1e30, t_new = 1e30;
        for (int k = 0; k < 5; ++k) {
            t_old = std::min(t_old, ns_a_call([&] { frozen::plan_qwen4_moe_buckets_fast(T, 8u, 256u, ids.data(),
                                                        w.data(), false, 128u, true, fsc, a); }, reps));
            t_new = std::min(t_new, ns_a_call([&] { banz_qwen4_p3::plan_qwen4_moe_buckets_fast(T, 8u, 256u,
                                                        ids.data(), w.data(), false, 128u, true, sc, b); }, reps));
        }
        std::printf("[info] time bucket plan rows %u: old %.0f ns, new %.0f ns a call\n", T, t_old, t_new);
    }
}

}  // namespace

int main() {
    test_tight_plan();
    test_tight_rows();
    test_bucket_plan();
    test_menu_and_control();
    time_calls();
    std::printf("core_slot_plan: %d checks, %d failures\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
