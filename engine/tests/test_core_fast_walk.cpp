// CPU test of the common core's fast drafter walk (banz/core/drafts/fast_walk.hpp): fast_select keeps top_select's
// candidates (in id order, no heap) and fast_pick, over FP32 or BF16 pair rows, gives the same Pick (ids, scores, denominator, visited and scored counts, bit for bit) as
// lazy_pick, over ties, signed zeros, NaN, infinities, short rows, 1 to 8 cards and widths 1 to 1,024; the switch
// reads only "1".
#include "banz/core/ab_switch.hpp"
#include "banz/core/drafts/fast_walk.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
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

// kind 0: plain, 1: rounded (many ties, both zeros), 2: one value, 3: odd values mixed in, 4: nothing finite
static std::vector<float> row_of(std::mt19937& g, uint32_t n, int kind) {
    std::normal_distribution<float> d(0.0f, 3.0f);
    const float                     inf = std::numeric_limits<float>::infinity();
    const float                     odd[4] = {std::numeric_limits<float>::quiet_NaN(), inf, -inf, -0.0f};
    std::vector<float>              row(n);
    for (float& x : row) {
        x = d(g);
        if (kind == 1) x = std::round(x);
        if (kind == 2) x = 1.5f;
        if (kind == 3 && g() % 7u == 0u) x = odd[g() % 4u];
        if (kind == 4) x = odd[g() % 3u];
    }
    return row;
}

static void select_cases() {
    std::mt19937             g(7u);
    std::vector<wd::TopCand> scratch;
    int                      bad = 0, cases = 0;
    for (const uint32_t n : {1u, 15u, 17u, 255u, 256u, 257u, 1000u, 16160u, 32320u, 32321u}) {
        for (const uint32_t k : {1u, 64u, 65u, 256u, 1024u, 4096u, 40000u}) {
            for (int kind = 0; kind < 5; ++kind) {
                const std::vector<float> row = row_of(g, n, kind);
                for (const bool rej : {true, false}) {
                    std::vector<wd::TopCand> a(k), b(k);
                    const uint32_t           na = wd::top_select(row.data(), n, k, rej, a.data(), scratch);
                    const uint32_t           nb = wd::fast_select(row.data(), n, k, rej, b.data(), scratch);
                    const auto by_id = [](const wd::TopCand& p, const wd::TopCand& q) { return p.id < q.id; };
                    bad += !std::is_sorted(b.begin(), b.begin() + nb, by_id);
                    std::sort(a.begin(), a.begin() + na, by_id);
                    bad += na != nb || std::memcmp(a.data(), b.data(), size_t(na) * sizeof(wd::TopCand)) != 0;
                    ++cases;
                }
            }
        }
    }
    check(bad == 0, "fast_select keeps top_select's candidates in id order on " + std::to_string(cases) + " rows (" + std::to_string(bad) + " off)");
    wd::TopCand one{};
    check(wd::fast_select(nullptr, 5u, 1u, true, &one, scratch) == 0u && wd::fast_select(&one.val, 1u, 0u, true, &one, scratch) == 0u,
          "fast_select of no row or no place gives nothing");
}

static float dot(const float* a, const float* b, uint32_t n) noexcept {
    float s = 0.0f;
    for (uint32_t i = 0u; i < n; ++i) s += a[i] * b[i];
    return s;
}

// The runner's kind of dot: 4 vectors of 16 lanes added up apart (the BF16 rows' order), and one that is not.
static float dot4(const float* a, const float* b, uint32_t n) noexcept { return wd::half_order_dot(a, b, n); }

static uint32_t bits(float v) {
    uint32_t b = 0u;
    std::memcpy(&b, &v, 4u);
    return b;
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

static void cards(const std::vector<float>& u, uint32_t world, uint32_t k, bool rej, std::vector<wd::TopCand>& work,
                  std::vector<wd::Segment>& segs) {
    const uint32_t           shard = uint32_t(u.size()) / world;
    std::vector<wd::TopCand> scratch, out(k);
    work.clear();
    segs.clear();
    for (uint32_t r = 0u; r < world; ++r) {
        const uint32_t got = wd::top_select(u.data() + size_t(r) * shard, shard, k, rej, out.data(), scratch);
        segs.push_back({uint32_t(work.size()), got});
        for (uint32_t j = 0u; j < got; ++j) work.push_back({out[j].val, out[j].id + int32_t(r * shard)});
    }
}

static bool same_pick(const wd::Pick& a, const wd::Pick& b);

static void half_cases(const Tables& x) {
    Tables cut = x;  // succ as a BF16 pack holds it
    for (float& v : cut.succ) {
        const uint32_t b = bits(v) & 0xFFFF0000u;
        std::memcpy(&v, &b, 4u);
    }
    cut.t.succ = cut.succ.data();
    wd::PairMax pm;
    check(pm.build(cut.t, 4u) && !pm.half_rows(&dot4), "no BF16 rows before they are asked for");
    if (!pm.build_half(cut.t, &dot4)) return check(!wd::fast_walk_usable(), "BF16 rows build on this CPU");
    check(pm.half_rows(&dot4) != nullptr && pm.half_rows(&dot) == nullptr, "BF16 rows serve their own dot product only");
    std::mt19937             g(9u);
    std::vector<wd::TopCand> work;
    std::vector<wd::Segment> segs;
    int                      bad = 0;
    for (int trial = 0; trial < 300; ++trial) {
        const std::vector<float> u    = row_of(g, x.t.vocab, trial % 5);
        const int32_t            prev = trial % 11 == 0 ? -1 : int32_t(g() % x.t.vocab);
        cards(u, 4u, 256u, true, work, segs);
        const wd::Pick a = wd::lazy_pick(cut.t, pm, &dot4, work, segs, 256u, 64u, prev);
        cards(u, 4u, 256u, true, work, segs);
        const wd::Pick b = wd::fast_pick(cut.t, pm, &dot4, work, segs, 256u, 64u, prev);
        bad += !same_pick(a, b);
    }
    check(bad == 0, "fast_pick over BF16 rows gives lazy_pick's Pick bit for bit on 300 rows (" + std::to_string(bad) + " off)");
    wd::PairMax full, other;
    check(!full.build_half(x.t, &dot4) && full.half_rows(&dot4) == nullptr, "tables with FP32 values are refused");
    check(!other.build_half(cut.t, &dot), "another order of sums is refused");
}

static bool same_pick(const wd::Pick& a, const wd::Pick& b) {
    return a.id1 == b.id1 && a.id2 == b.id2 && std::memcmp(&a.z1, &b.z1, 4u) == 0 && std::memcmp(&a.z2, &b.z2, 4u) == 0 &&
           std::memcmp(&a.denom, &b.denom, 8u) == 0 && a.visited == b.visited && a.scored == b.scored;
}

static void pick_cases(const Tables& x, const wd::PairMax& pm) {
    std::mt19937             g(5u);
    int                      bad = 0, cases = 0, cut = 0;
    std::vector<wd::TopCand> work;
    std::vector<wd::Segment> segs;
    for (int trial = 0; trial < 600; ++trial) {
        const uint32_t           world = 1u << (trial % 4);
        const uint32_t           k     = std::vector<uint32_t>{1u, 65u, 256u, 1024u}[size_t(trial / 4 % 4)];
        const std::vector<float> u     = row_of(g, x.t.vocab, trial % 5);
        const int32_t            prev  = trial % 11 == 0 ? -1 : int32_t(g() % x.t.vocab);
        const bool               rej   = trial % 3 != 0;
        for (const wd::PairMax& bound : {pm, wd::PairMax{}}) {
            cards(u, world, k, rej, work, segs);
            const wd::Pick a = wd::lazy_pick(x.t, bound, &dot, work, segs, k, 64u, prev);
            cards(u, world, k, rej, work, segs);
            const wd::Pick b = wd::fast_pick(x.t, bound, &dot, work, segs, k, 64u, prev);
            bad += !same_pick(a, b);
            cut += a.visited < k;
            ++cases;
        }
    }
    check(cut > 50, "the pair bound ends some walks early (" + std::to_string(cut) + ")");
    check(bad == 0, "fast_pick gives lazy_pick's Pick bit for bit on " + std::to_string(cases) + " rows (" + std::to_string(bad) + " off)");
    // The control: a row whose best word is dropped must not pass as the same.
    cards(row_of(g, x.t.vocab, 0), 4u, 256u, true, work, segs);
    auto           less = work;
    auto           lseg = segs;
    const wd::Pick a    = wd::lazy_pick(x.t, pm, &dot, work, segs, 256u, 64u, 9);
    for (wd::TopCand& c : less) c.val = c.id == a.id1 ? -50.0f : c.val;
    check(!same_pick(a, wd::fast_pick(x.t, pm, &dot, less, lseg, 256u, 64u, 9)), "a changed row gives another Pick");
}

// The two forms taking turns in one start: both prepared, the side decides, closed is the environment again.
void turn_cases() {
    namespace ab = banz::core::ab;
    check(!wd::fast_walk_on() && !wd::fast_walk_any_on(), "off without a word");
    ab::Entry*  e = ab::find(wd::kFastWalkEnv);
    std::string why;
    check(e != nullptr && !e->open("0", "yes", why) && e->open("0", "1", why), "the walk may take turns, 0 and 1 only");
    if (e == nullptr) return;
    check(wd::fast_walk_any_on() && !wd::fast_walk_on(), "both forms prepared, side a plain");
    e->turn(1u);
    check(wd::fast_walk_on(), "side b fast");
    e->close();
    check(!wd::fast_walk_on() && !wd::fast_walk_any_on(), "closed: off again");
}

int main() {
    select_cases();
    const Tables x = tables(4096u, 64u);
    wd::PairMax  pm;
    check(pm.build(x.t, 4u), "PairMax builds");
    pick_cases(x, pm);
    half_cases(x);
    check(!wd::parse_fast_walk(nullptr) && !wd::parse_fast_walk("") && !wd::parse_fast_walk("0") &&
              !wd::parse_fast_walk("yes") && !wd::parse_fast_walk("11") && wd::parse_fast_walk("1"),
          "the switch is on at 1 only");
    turn_cases();
    std::printf("%s: %d failures\n", failures == 0 ? "OK" : "FAILED", failures);
    return failures == 0 ? 0 : 1;
}
