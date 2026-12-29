// CPU test of the common core's wide drafter walk (banz/core/drafts/wide_walk.hpp): top_select is a max heap equal to
// a full sort (ties, NaN, infinities, k past the row), select_merged keeps the sorted merge's set with its head in
// order, PairMax bounds every pair term from above, and lazy_pick over 4 ranks' heaps gives the best and second best
// that scoring the whole global top k gives.
#include "banz/core/drafts/wide_walk.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace wd = banz::core::drafts;
static int failures = 0;
static void check(bool ok, const std::string& what) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    failures += !ok;
}

static bool better(const wd::TopCand& a, const wd::TopCand& b) {
    return a.val > b.val || (a.val == b.val && a.id < b.id);
}

static std::vector<wd::TopCand> sorted_top(const std::vector<float>& row, uint32_t k, bool reject_inf) {
    std::vector<wd::TopCand> all;
    for (uint32_t i = 0u; i < row.size(); ++i) {
        const float x = row[i];
        if (reject_inf ? std::isfinite(x) : !std::isnan(x)) all.push_back({x, int32_t(i)});
    }
    std::sort(all.begin(), all.end(), better);
    all.resize(std::min<size_t>(k, all.size()));
    return all;
}

static std::vector<float> row_of(std::mt19937& g, uint32_t n, bool ties) {
    std::normal_distribution<float> d(0.0f, 3.0f);
    std::vector<float>              row(n);
    for (float& x : row) x = ties ? std::round(d(g)) : d(g);
    return row;
}

static void top_select_cases() {
    std::mt19937             g(7u);
    std::vector<wd::TopCand> scratch;
    int                      bad = 0;
    for (const uint32_t n : {1u, 15u, 17u, 1000u, 32320u}) {
        for (const uint32_t k : {1u, 64u, 129u, 256u, 1024u, 4096u, 40000u}) {
            for (const bool ties : {false, true}) {
                std::vector<float> row = row_of(g, n, ties);
                if (n > 20u) {
                    row[3] = std::numeric_limits<float>::quiet_NaN();
                    row[5] = std::numeric_limits<float>::infinity();
                    row[9] = -std::numeric_limits<float>::infinity();
                }
                for (const bool rej : {true, false}) {
                    std::vector<wd::TopCand> out(std::max(k, 1u));
                    const uint32_t           got = wd::top_select(row.data(), n, k, rej, out.data(), scratch);
                    out.resize(got);
                    bad += !std::is_heap(out.begin(), out.end(), wd::worse);
                    std::sort(out.begin(), out.end(), better);
                    const auto want = sorted_top(row, k, rej);
                    bool same = out.size() == want.size();
                    for (size_t i = 0u; same && i < out.size(); ++i) same = out[i].id == want[i].id && out[i].val == want[i].val;
                    bad += !same;
                }
            }
        }
    }
    check(bad == 0, "top_select is a max heap equal to a full sort over 140 rows (ties, NaN, +-inf, k past n): " +
                        std::to_string(bad) + " off");
}

static void select_merged_cases() {
    std::mt19937             g(11u);
    std::vector<float>       row = row_of(g, 5000u, true);
    std::vector<wd::TopCand> merged;
    for (uint32_t i = 0u; i < row.size(); ++i) merged.push_back({row[i], int32_t(i)});
    const auto     want = sorted_top(row, 1024u, true);
    const uint32_t kept = wd::select_merged(merged, 1024u, 64u);
    bool           head = kept == 1024u;
    for (size_t i = 0u; head && i < 64u; ++i) head = merged[i].id == want[i].id;
    std::sort(merged.begin(), merged.end(), better);
    bool set = merged.size() == want.size();
    for (size_t i = 0u; set && i < want.size(); ++i) set = merged[i].id == want[i].id;
    check(head && set, "select_merged keeps the sorted merge's 1,024 and its best 64 in order");
}

struct Tables {
    std::vector<float>     pred, succ;
    banz::spec::PairTables t{};
};

static Tables tables(uint32_t vocab, uint32_t rank) {
    std::mt19937                    g(3u);
    std::normal_distribution<float> d(0.0f, 0.4f);
    Tables                          x;
    x.pred.resize(size_t(vocab) * rank);
    x.succ.resize(size_t(vocab) * rank);
    for (float& v : x.pred) v = d(g);
    for (float& v : x.succ) v = d(g);
    x.t = banz::spec::PairTables{x.pred.data(), x.succ.data(), rank, vocab};
    return x;
}

static float dot(const float* a, const float* b, uint32_t n) noexcept {
    float s = 0.0f;
    for (uint32_t i = 0u; i < n; ++i) s += a[i] * b[i];
    return s;
}

static void pair_max_cases(const Tables& x, const wd::PairMax& pm) {
    int below = 0;
    float slack = 0.0f;
    for (uint32_t p = 0u; p < x.t.vocab; p += 37u) {
        float best = -1e30f;
        for (uint32_t c = 0u; c < x.t.vocab; ++c) best = std::max(best, dot(x.t.pred + size_t(p) * x.t.rank, x.t.succ + size_t(c) * x.t.rank, x.t.rank));
        below += pm.bound(int32_t(p)) < best;
        slack = std::max(slack, pm.bound(int32_t(p)) - best);
    }
    check(pm.ready() && below == 0, "PairMax at or above every token's largest pair term (" + std::to_string(below) + " below)");
    check(slack < 1e-3f, "PairMax margin under 1e-3 (" + std::to_string(slack) + ")");
    check(pm.bound(-1) == 0.0f && pm.bound(int32_t(x.t.vocab)) == 0.0f, "PairMax is 0 outside the tables");
}

// Brute force: every one of the row's global top `k` scored; the best and second best (ties to the lower id).
static wd::Pick brute(const Tables& x, const std::vector<float>& u, uint32_t k, int32_t prev) {
    wd::Pick     out{};
    const float* pr = x.t.has(prev) ? x.t.pred + size_t(prev) * x.t.rank : nullptr;
    for (const wd::TopCand& c : sorted_top(u, k, true)) {
        const float z = c.val + (pr != nullptr ? dot(pr, x.t.succ + size_t(c.id) * x.t.rank, x.t.rank) : 0.0f);
        if (out.id1 < 0 || z > out.z1 || (z == out.z1 && c.id < out.id1)) {
            if (out.id1 >= 0) out.id2 = out.id1, out.z2 = out.z1;
            out.id1 = c.id, out.z1 = z;
        } else if (out.id2 < 0 || z > out.z2 || (z == out.z2 && c.id < out.id2)) {
            out.id2 = c.id, out.z2 = z;
        }
    }
    return out;
}

// The row as 4 ranks' heaps of their top k (global ids), as the wide top select and the walk's copy leave them.
static void rank_heaps(const std::vector<float>& u, uint32_t k, std::vector<wd::TopCand>& work,
                       std::vector<wd::Segment>& segs) {
    const uint32_t           shard = uint32_t(u.size()) / 4u;
    std::vector<wd::TopCand> scratch, out(k);
    work.clear();
    segs.clear();
    for (uint32_t r = 0u; r < 4u; ++r) {
        const uint32_t got = wd::top_select(u.data() + size_t(r) * shard, shard, k, true, out.data(), scratch);
        segs.push_back({uint32_t(work.size()), got});
        for (uint32_t j = 0u; j < got; ++j) work.push_back({out[j].val, out[j].id + int32_t(r * shard)});
    }
}

static void lazy_cases(const Tables& x, const wd::PairMax& pm) {
    std::mt19937             g(5u);
    int                      off = 0;
    size_t                   visited = 0u, scored = 0u, rows = 0u;
    std::vector<wd::TopCand> work;
    std::vector<wd::Segment> segs;
    for (int trial = 0; trial < 200; ++trial) {
        const uint32_t           k    = trial % 2 == 0 ? 1024u : 256u;
        const std::vector<float> u    = row_of(g, x.t.vocab, trial % 3 == 0);
        const int32_t            prev = trial % 11 == 0 ? -1 : int32_t(g() % x.t.vocab);
        const wd::Pick           want = brute(x, u, k, prev);
        rank_heaps(u, k, work, segs);
        const wd::Pick a = wd::lazy_pick(x.t, pm, &dot, work, segs, k, 64u, prev);
        rank_heaps(u, k, work, segs);
        const wd::Pick b = wd::lazy_pick(x.t, wd::PairMax{}, &dot, work, segs, k, 64u, prev);
        off += a.id1 != want.id1 || a.id2 != want.id2 || a.z1 != want.z1 || a.z2 != want.z2;
        off += b.id1 != want.id1 || b.id2 != want.id2 || b.visited != k;
        visited += a.visited, scored += a.scored, rows += 1u;
    }
    check(scored <= visited, "lazy_pick scores at most what it visits (" + std::to_string(scored / rows) + " of " +
                                 std::to_string(visited / rows) + " a row)");
    check(off == 0, "lazy_pick: best and second best equal brute force over the top 256 or 1,024 on 200 rows (" +
                        std::to_string(off) + " off)");
    check(visited < rows * 160u, "lazy_pick visits under 160 a row with the bound (" + std::to_string(visited / rows) + ")");
}

int main() {
    top_select_cases();
    select_merged_cases();
    const Tables x = tables(4096u, 64u);
    wd::PairMax  pm;
    check(pm.build(x.t, 4u), "PairMax builds on 4 threads");
    pair_max_cases(x, pm);
    lazy_cases(x, pm);
    wd::PairMax none;
    check(!none.build(banz::spec::PairTables{}, 1u) && !none.ready(), "PairMax refuses empty tables");
    std::printf("%s: %d failures\n", failures == 0 ? "OK" : "FAILED", failures);
    return failures == 0 ? 0 : 1;
}
