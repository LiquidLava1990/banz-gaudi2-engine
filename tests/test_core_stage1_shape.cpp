// CPU unit test: the stage 1 shape of the many row expert loop (banz/core/experts/stage1_shape.hpp).
//
// Stage 1 is the first chain after the route read: the gather over every packed row plus the up jobs of the plan's
// first groups. A prepared stage 1 image can be reused only when the key repeats, so the key must hold what changes
// the job list and nothing else:
//   1. the same head heights, chunk lists and resident flags with the same head size, gather span and caller bits
//      give the same key, whatever the experts are and whatever the groups after the head hold;
//   2. resident head experts are emitted first, so a resident expert's place among equal heights does not change
//      the key; a changed head height, chunk list, resident flag, head size, gather class or caller bit does;
//   3. a head that does not start at row 0 or is not back to back is refused (0), as are bad inputs;
//   4. the live tight plan (build_tight_m_plan) gives such heads: whole experts tallest first from row 0;
//   5. order_resident_last puts the resident groups behind the cold ones inside each class and lays the rows out
//      again, so a head holds cold experts only; refusals leave the plan untouched; the live scatter accepts the
//      reordered plan (every routed pick in its own expert's rows);
//   6. the test's ShapeLru counts hits of an N entry cache in least recently used order (measure aid only).
// With BANZ_STAGE1_PICKS=<real_picks.bin> it also prints the hit rate a cache would see on recorded router picks at
// 16 to 96 rows on 4 cards ([info] lines, M on recorded picks, not a card number), warm (after 8,000 layer steps a
// card), a card and all 4 cards at once (a layer ends with its slowest card), with the active experts, packed rows
// and resident share a card to set beside the live run's [PROF_CM] numbers.

#include "banz/core/experts/stage1_shape.hpp"
#include "banz/core/experts/tight_m_plan.hpp"
#include "stage1_picks.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

namespace ex = banz::core::experts;
using namespace stage1_picks;

int g_checks = 0;
int g_fails  = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_fails;
        std::fprintf(stderr, "[FAIL] %s\n", what.c_str());
    }
}

// A plan of whole experts back to back from row 0: one chunk an expert of the given height.
ex::SlotPlan plan_of(const std::vector<uint32_t>& heights, const std::vector<uint32_t>& experts) {
    ex::SlotPlan p;
    uint32_t row = 0u;
    for (size_t i = 0u; i < heights.size(); ++i) {
        const auto at = static_cast<uint32_t>(p.chunks.size());
        p.chunks.push_back(ex::SlotChunk{experts[i], row, heights[i], heights[i] / 2u + 1u});
        p.groups.push_back(ex::SlotRun{experts[i], at, at + 1u, row, heights[i], heights[i], heights[i] / 2u + 1u});
        row += heights[i];
    }
    p.fits              = true;
    p.total_packed_rows = row;
    p.active_experts    = static_cast<uint32_t>(heights.size());
    return p;
}

uint64_t key_of(const ex::SlotPlan& p, uint32_t head, const std::vector<uint8_t>& resident, uint32_t step = 1u,
                uint32_t extra = 0u) {
    ex::Stage1ShapeIn in;
    in.plan        = &p;
    in.head        = head;
    in.resident    = resident.empty() ? nullptr : resident.data();
    in.n_experts   = static_cast<uint32_t>(resident.size());
    in.gather_rows = p.total_packed_rows;
    in.gather_step = step;
    in.extra       = extra;
    return ex::stage1_shape_key(in);
}

std::vector<uint8_t> flags(std::initializer_list<uint32_t> on) {
    std::vector<uint8_t> f(96u, 0u);
    for (uint32_t e : on) f[e] = 1u;
    return f;
}

void test_same_shape_same_key() {
    const auto none = flags({});
    const auto a = plan_of({16, 8, 8, 4, 4, 4}, {3, 9, 40, 1, 2, 77});
    const auto b = plan_of({16, 8, 8, 4, 4, 4}, {50, 11, 7, 90, 13, 5});
    check(key_of(a, 4u, none) != 0u, "a valid head gives a key");
    check(key_of(a, 4u, none) == key_of(b, 4u, none), "other experts, same heights: same key");
    check(key_of(a, 4u, {}) == key_of(a, 4u, none), "no flags is none resident");
    const auto d = plan_of({16, 8, 8, 4, 4, 8}, {3, 9, 40, 1, 2, 77});
    const auto e = plan_of({16, 8, 8, 4, 8, 4}, {3, 9, 40, 1, 2, 77});
    check(key_of(d, 4u, none) == key_of(e, 4u, none), "a group past the head moved, same span: same key");
}

void test_changes_change_key() {
    const auto none = flags({});
    const auto base = plan_of({16, 8, 8, 4, 4, 4}, {3, 9, 40, 1, 2, 77});
    const uint64_t k0 = key_of(base, 4u, none);
    check(key_of(plan_of({16, 16, 8, 4, 4, 4}, {3, 9, 40, 1, 2, 77}), 4u, none) != k0, "a head height");
    check(key_of(base, 2u, none) != k0, "the head size");
    check(key_of(base, 4u, flags({9})) != k0, "a resident head expert");
    check(key_of(base, 4u, flags({77})) == k0, "a resident expert past the head");
    check(key_of(base, 4u, none, 1u, 1u) != k0 && key_of(base, 4u, none, 1u, 2u) != key_of(base, 4u, none, 1u, 1u),
          "caller bits");
    auto split = base;
    split.chunks[0].m_rows = 8u;
    split.chunks.insert(split.chunks.begin() + 1, ex::SlotChunk{3u, 8u, 8u, 3u});
    for (size_t g = 1u; g < split.groups.size(); ++g) {
        split.groups[g].chunk_beg += 1u;
        split.groups[g].chunk_end += 1u;
    }
    split.groups[0].chunk_end = 2u;
    split.groups[0].first_m   = 8u;
    check(key_of(split, 4u, none) != 0u && key_of(split, 4u, none) != k0, "a head expert in two chunks");
}

void test_resident_place() {
    const auto p = plan_of({16, 8, 8, 8, 4, 4}, {3, 9, 40, 50, 1, 2});
    check(key_of(p, 5u, flags({9})) == key_of(p, 5u, flags({50})), "resident among equal heights: same key");
    check(key_of(p, 5u, flags({9})) != key_of(p, 5u, flags({1})), "resident at another height: other key");
    check(key_of(p, 5u, flags({3, 40})) == key_of(p, 5u, flags({3, 9})), "two resident, places among equal heights");
    check(key_of(p, 5u, flags({3, 40})) != key_of(p, 5u, flags({9, 40})), "two resident, other heights");
}

void test_gather_class() {
    check(ex::stage1_gather_class(97u, 16u) == 112u && ex::stage1_gather_class(112u, 16u) == 112u, "class 112");
    check(ex::stage1_gather_class(113u, 16u) == 128u, "class 128");
    check(ex::stage1_gather_class(97u, 1u) == 97u && ex::stage1_gather_class(97u, 0u) == 97u, "exact span");
    const auto none = flags({});
    const auto a = plan_of({16, 8, 8, 4, 4, 4}, {3, 9, 40, 1, 2, 77});
    const auto b = plan_of({16, 8, 8, 4, 4, 8}, {3, 9, 40, 1, 2, 77});
    check(key_of(a, 4u, none, 1u) != key_of(b, 4u, none, 1u), "exact spans 44 and 48 differ");
    check(key_of(a, 4u, none, 32u) == key_of(b, 4u, none, 32u), "spans 44 and 48 share class 64");
}

void test_refusals() {
    const auto none = flags({});
    const auto p = plan_of({16, 8, 8, 4}, {3, 9, 40, 1});
    check(key_of(p, 0u, none) == 0u, "head 0");
    check(key_of(p, 5u, none) == 0u, "head past the groups");
    check(ex::stage1_shape_key(ex::Stage1ShapeIn{}) == 0u, "no plan");
    auto gap = p;
    gap.groups[1].row_off += 4u;
    gap.chunks[1].row_off += 4u;
    check(key_of(gap, 3u, none) == 0u, "a head that is not back to back");
    auto off = p;
    for (auto& g : off.groups) g.row_off += 8u;
    for (auto& c : off.chunks) c.row_off += 8u;
    check(key_of(off, 2u, none) == 0u, "a head that does not start at row 0");
    auto bad_chunk = p;
    bad_chunk.groups[0].chunk_end = 9u;
    check(key_of(bad_chunk, 2u, none) == 0u, "a chunk range past the chunks");
    auto other_e = p;
    other_e.chunks[1].local_e = 77u;
    check(key_of(other_e, 2u, none) == 0u, "a chunk of another expert");
    check(key_of(p, 2u, std::vector<uint8_t>(4u, 0u)) == 0u, "resident flags shorter than the experts named");
}

void test_live_plan_heads() {
    std::mt19937 rng(7u);
    uint32_t heads_ok = 0u, plans = 0u;
    for (int t = 0; t < 500; ++t) {
        std::vector<uint32_t> counts(96u, 0u);
        for (int i = 0; i < 72; ++i) counts[rng() % 96u] += 1u + (rng() % 3u == 0u ? rng() % 9u : 0u);
        ex::TightMPackPlan plan;
        if (!ex::build_tight_m_plan(96u, 768u, ex::kTightMAllMask, counts.data(), plan, 96u)) continue;
        ++plans;
        bool tall_first = true;
        for (size_t g = 1u; g < plan.groups.size(); ++g) {
            tall_first &= plan.groups[g - 1u].first_m >= plan.groups[g].first_m;
        }
        const uint32_t head = std::min<uint32_t>(10u, static_cast<uint32_t>(plan.groups.size()));
        heads_ok += (tall_first && key_of(plan, head, flags({})) != 0u) ? 1u : 0u;
    }
    check(plans > 400u, "the tight plan fits 72 picks in 768 rows");
    check(heads_ok == plans, "tight plan heads are tallest first from row 0 (" + std::to_string(heads_ok) + " of " +
                                 std::to_string(plans) + ")");
}

// ---- resident groups last (order_resident_last) ----

std::vector<uint32_t> experts_of(const ex::SlotPlan& p) {
    std::vector<uint32_t> e;
    for (const auto& g : p.groups) e.push_back(g.local_e);
    return e;
}

// Rows back to back from 0, each group's chunks back to back inside it and of its expert, no stray chunk.
bool laid_out(const ex::SlotPlan& p) {
    uint32_t row = 0u;
    size_t chunks = 0u;
    for (const auto& g : p.groups) {
        if (g.row_off != row || g.chunk_beg != chunks || g.chunk_end <= g.chunk_beg || g.chunk_end > p.chunks.size()) {
            return false;
        }
        for (uint32_t c = g.chunk_beg; c < g.chunk_end; ++c) {
            if (p.chunks[c].row_off != row || p.chunks[c].local_e != g.local_e) return false;
            row += p.chunks[c].m_rows;
        }
        chunks = g.chunk_end;
        if (row != g.row_off + g.total_rows) return false;
    }
    return row == p.total_packed_rows && chunks == p.chunks.size();
}

bool same_group(const ex::SlotRun& x, const ex::SlotRun& y) {
    return x.local_e == y.local_e && x.chunk_beg == y.chunk_beg && x.chunk_end == y.chunk_end &&
           x.row_off == y.row_off && x.total_rows == y.total_rows && x.first_m == y.first_m && x.real_cnt == y.real_cnt;
}

bool same_plan(const ex::SlotPlan& a, const ex::SlotPlan& b) {
    if (a.groups.size() != b.groups.size() || a.chunks.size() != b.chunks.size()) return false;
    for (size_t i = 0u; i < a.groups.size(); ++i) {
        if (!same_group(a.groups[i], b.groups[i])) return false;
    }
    for (size_t i = 0u; i < a.chunks.size(); ++i) {
        const auto& x = a.chunks[i];
        const auto& y = b.chunks[i];
        if (x.local_e != y.local_e || x.row_off != y.row_off || x.m_rows != y.m_rows || x.real_cnt != y.real_cnt) {
            return false;
        }
    }
    return a.total_packed_rows == b.total_packed_rows && a.active_experts == b.active_experts;
}

void test_resident_last() {
    ex::SlotPlanScratch sc;
    const auto p = plan_of({16, 8, 8, 8, 4, 4}, {3, 9, 40, 50, 1, 2});
    auto q = p;
    check(ex::order_resident_last(q, flags({}).data(), 96u, 0u, sc) && same_plan(q, p), "nothing resident: unchanged");
    q = p;
    check(ex::order_resident_last(q, flags({9, 1}).data(), 96u, 0u, sc), "a resident pair is accepted");
    check(experts_of(q) == std::vector<uint32_t>{3, 40, 50, 2, 9, 1}, "resident behind the cold, plan order in each");
    check(laid_out(q) && q.total_packed_rows == p.total_packed_rows && q.active_experts == p.active_experts,
          "rows and chunks laid out again from row 0, totals kept");
    const auto r = plan_of({16, 8, 4, 4, 8, 4}, {3, 9, 1, 2, 61, 62});
    q = r;
    check(ex::order_resident_last(q, flags({9, 61}).data(), 96u, 60u, sc) &&
              experts_of(q) == std::vector<uint32_t>{3, 1, 2, 9, 62, 61},
          "resident last inside each class (experts below 60 first)");
    std::vector<uint32_t> counts(96u, 0u);
    counts[5] = 300u;
    counts[7] = 10u;
    counts[9] = 3u;
    ex::TightMPackPlan big;
    check(ex::build_tight_m_plan(96u, 2048u, ex::kTightMAllMask, counts.data(), big, 96u),
          "a plan with a split expert");
    q = big;
    check(ex::order_resident_last(q, flags({5}).data(), 96u, 0u, sc) &&
              experts_of(q) == std::vector<uint32_t>{7, 9, 5} &&
              laid_out(q) && q.groups[2].chunk_end - q.groups[2].chunk_beg == 2u,
          "a split resident expert moves whole");
}

void test_resident_last_refusals() {
    ex::SlotPlanScratch sc;
    const auto p = plan_of({16, 8, 8, 8, 4, 4}, {3, 9, 40, 50, 1, 2});
    auto q = p;
    check(!ex::order_resident_last(q, nullptr, 96u, 0u, sc) && same_plan(q, p), "no flags: refused, plan untouched");
    check(!ex::order_resident_last(q, flags({9}).data(), 40u, 0u, sc) && same_plan(q, p),
          "an expert past the flags: refused, plan untouched");
    auto bad = p;
    bad.groups[1].chunk_end = 9u;
    q = bad;
    check(!ex::order_resident_last(q, flags({9}).data(), 96u, 0u, sc) && same_plan(q, bad),
          "a chunk range past the chunks: refused, plan untouched");
}

bool row_of_expert(const ex::SlotPlan& p, uint32_t e, int32_t row) {
    for (const auto& g : p.groups) {
        if (g.local_e == e) return row >= int32_t(g.row_off) && row < int32_t(g.row_off + g.total_rows);
    }
    return false;
}

// One card's live plan of 48 rows, a resident pair among its experts, the reorder, then the live scatter.
bool reorder_and_scatter(std::mt19937& rng, ex::SlotPlanScratch& sc, bool& planned) {
    std::vector<uint32_t> counts(96u, 0u);
    std::vector<ex::TightMRoutedItem> items;
    for (uint32_t tk = 0u; tk < 288u; ++tk) {
        if (rng() % 4u != 0u) continue;  // about a quarter of the picks land on this card
        const uint32_t e = (rng() % 3u == 0u) ? rng() % 8u : rng() % 96u;
        ++counts[e];
        items.push_back(ex::TightMRoutedItem{tk, static_cast<int32_t>(tk / 6u), 1.0f, e});
    }
    ex::TightMPackPlan plan;
    planned = ex::build_tight_m_plan(96u, 768u, ex::kTightMAllMask, counts.data(), plan, 96u) &&
              plan.groups.size() > 4u;
    if (!planned) return false;
    std::vector<uint8_t> res(96u, 0u);
    res[plan.groups[rng() % plan.groups.size()].local_e] = 1u;
    res[plan.groups[rng() % plan.groups.size()].local_e] = 1u;
    if (!ex::order_resident_last(plan, res.data(), 96u, 0u, sc) || !laid_out(plan)) return false;
    const size_t head = std::min<size_t>(10u, plan.groups.size() - 2u);
    for (size_t i = 0u; i < head; ++i) {
        if (res[plan.groups[i].local_e] != 0u) return false;
    }
    std::vector<uint32_t> cursor;
    std::vector<int32_t> tok(plan.total_packed_rows), slot(288u);
    std::vector<float> w(plan.total_packed_rows);
    ex::scatter_tight_m_tokens_span(plan, 96u, items.data(), items.size(), cursor, tok.data(), w.data(), slot.data(),
                                    288u);
    for (const auto& it : items) {
        const int32_t row = slot[it.tk];
        if (row < 0 || tok[size_t(row)] != it.tok || !row_of_expert(plan, it.local_slot, row)) return false;
    }
    return true;
}

void test_resident_last_live() {
    std::mt19937 rng(11u);
    ex::SlotPlanScratch sc;
    uint32_t ok = 0u, plans = 0u;
    for (int t = 0; t < 300; ++t) {
        bool planned = false;
        const bool good = reorder_and_scatter(rng, sc, planned);
        plans += planned ? 1u : 0u;
        ok += good ? 1u : 0u;
    }
    check(plans > 250u, "live plans of 48 rows");
    check(ok == plans, "reordered live plans: the head is cold and the live scatter puts every pick in its own "
                       "expert's rows (" + std::to_string(ok) + " of " + std::to_string(plans) + ")");
}

// Hits of an N entry cache in least recently used order. 0 is no key: never kept, never counted.
class ShapeLru {
public:
    explicit ShapeLru(size_t capacity) : cap_(capacity == 0u ? 1u : capacity) {}

    // True when `key` is one of the last `capacity` distinct keys noted (a hit).
    bool note(uint64_t key) {
        if (key == 0u) return false;
        ++seen_;
        ++clock_;
        if (seen_keys_.insert(key).second) ++distinct_;
        const auto it = stamp_.find(key);
        if (it != stamp_.end()) {
            it->second = clock_;
            ++hits_;
            return true;
        }
        if (stamp_.size() >= cap_) {
            auto old = stamp_.begin();
            for (auto j = stamp_.begin(); j != stamp_.end(); ++j) old = j->second < old->second ? j : old;
            stamp_.erase(old);
        }
        stamp_.emplace(key, clock_);
        return false;
    }

    uint64_t seen() const noexcept { return seen_; }
    uint64_t hits() const noexcept { return hits_; }
    uint64_t distinct() const noexcept { return distinct_; }

private:
    size_t                                 cap_;
    std::unordered_map<uint64_t, uint64_t> stamp_;  // key -> last use
    std::unordered_set<uint64_t>           seen_keys_;
    uint64_t                               clock_    = 0u;
    uint64_t                               seen_     = 0u;
    uint64_t                               hits_     = 0u;
    uint64_t                               distinct_ = 0u;
};

void test_lru() {
    ShapeLru lru(2u);
    check(!lru.note(5u) && !lru.note(6u), "first sight misses");
    check(lru.note(5u), "a kept key hits");
    check(!lru.note(7u), "a third key misses and evicts the least recently used (6)");
    check(!lru.note(6u), "the evicted key misses");
    check(lru.note(7u), "7 kept");
    check(!lru.note(0u), "0 never hits");
    check(lru.seen() == 6u && lru.hits() == 2u && lru.distinct() == 3u, "counters seen 6, hits 2, distinct 3");
}

// ---- hit rate on recorded picks ([info] only) ----

enum class Hot { kNone, kTop, kLive };  // kLive: live's presence rule per layer (kLayers), else the pool's top 2

struct Variant {
    Hot         hot;
    bool        cold_only;  // resident groups last (order_resident_last): the head is cold, resident ups in stage 2
    uint32_t    step;
    size_t      cache;
    const char* name;
};
constexpr Variant kVariants[] = {{Hot::kNone, false, 32u, 1024u, "none resident, class 32, cache 1024"},
                                 {Hot::kLive, false, 32u, 256u, "live pair, class 32, cache 256"},
                                 {Hot::kLive, false, 64u, 1024u, "live pair, class 64, cache 1024"},
                                 {Hot::kLive, false, 64u, 4096u, "live pair, class 64, cache 4096"},
                                 {Hot::kLive, true, 64u, 1024u, "live pair, resident last, class 64, cache 1024"},
                                 {Hot::kLive, true, 64u, 4096u, "live pair, resident last, class 64, cache 4096"}};
constexpr size_t kVariantCount = sizeof(kVariants) / sizeof(kVariants[0]);

struct Tally {
    double act = 0.0, packed = 0.0, live_hot = 0.0, plans = 0.0, staged = 0.0;
    std::vector<std::vector<ShapeLru>> lru;   // [variant][card]
    std::vector<uint64_t> warm_seen, warm_hits;    // [variant]
    std::vector<uint64_t> joint_hits;              // [variant]: warm layer steps where no card missed
    uint64_t              joint_seen = 0u;
};

uint32_t preload_bit(const ex::TightMPackPlan& plan, uint32_t head, const std::vector<uint8_t>& res) {
    if (plan.groups.size() < size_t(head) + 2u) return 0u;
    for (size_t g = head; g < plan.groups.size(); ++g) {
        if (res[plan.groups[g].local_e] == 0u) return 1u;
    }
    return 0u;
}

// Resident last (order_resident_last) on a copy: the head of the reordered plan holds cold experts only.
uint64_t variant_key(const Variant& v, const ex::TightMPackPlan& plan, uint32_t head, const std::vector<uint8_t>& res) {
    if (!v.cold_only) return key_of(plan, head, res, v.step, preload_bit(plan, head, res));
    thread_local ex::SlotPlanScratch sc;
    ex::SlotPlan q = plan;
    if (!ex::order_resident_last(q, res.data(), static_cast<uint32_t>(res.size()), 0u, sc)) return 0u;
    return key_of(q, head, res, v.step, preload_bit(q, head, res));
}

// One card's layer: the plan, then each variant's key noted in its cache (counted when warm); a miss marks
// missed[variant] (a card without stage 1 compiles nothing and never misses).
void note_card(const std::vector<uint32_t>& counts, const std::vector<uint8_t>& live, uint32_t r, bool warm, Tally& t,
               std::vector<uint8_t>& missed) {
    const auto n_local = static_cast<uint32_t>(counts.size());
    ex::TightMPackPlan plan;
    if (!ex::build_tight_m_plan(n_local, 768u, ex::kTightMAllMask, counts.data(), plan, n_local)) return;  // live cap
    std::vector<uint8_t> top(n_local, 0u), none(n_local, 0u);
    top2(counts, top);
    const uint32_t head = live_head(plan.active_experts);
    if (warm) {
        t.plans += 1.0;
        t.act += plan.active_experts;
        t.packed += plan.total_packed_rows;
        for (const auto& g : plan.groups) t.live_hot += live[g.local_e];
        t.staged += head > 0u ? 1.0 : 0.0;
    }
    if (head == 0u) return;
    for (size_t v = 0u; v < kVariantCount; ++v) {
        const auto& res = kVariants[v].hot == Hot::kNone ? none : (kVariants[v].hot == Hot::kTop ? top : live);
        const bool hit = t.lru[v][r].note(variant_key(kVariants[v], plan, head, res));
        t.warm_seen[v] += warm ? 1u : 0u;
        t.warm_hits[v] += (warm && hit) ? 1u : 0u;
        missed[v] |= hit ? 0u : 1u;
    }
}

void print_tally(const Tally& t, uint32_t rows, const char* sampler) {
    std::printf("[info] rows=%u %s: active experts a card %.1f, packed rows %.1f, live pair share %.1f%%, "
                "layers with stage 1 %.0f of %.0f (warm half)\n",
                rows, sampler, t.act / t.plans, t.packed / t.plans, 100.0 * t.live_hot / t.act, t.staged, t.plans);
    for (size_t v = 0u; v < kVariantCount; ++v) {
        uint64_t distinct = 0u;
        for (const auto& l : t.lru[v]) distinct = std::max(distinct, l.distinct());
        const double card  = t.warm_seen[v] ? 100.0 * double(t.warm_hits[v]) / double(t.warm_seen[v]) : 0.0;
        const double joint = t.joint_seen ? 100.0 * double(t.joint_hits[v]) / double(t.joint_seen) : 0.0;
        std::printf("[info]   %-48s warm hit a card %5.1f%%, all 4 cards %5.1f%%, distinct a card <= %llu\n",
                    kVariants[v].name, card, joint, static_cast<unsigned long long>(distinct));
    }
}

// 16,000 layer steps a card (the second 8,000 counted warm); live pairs per dump and card.
void measure(const Picks& p, uint32_t rows, Sampler s, const std::vector<int>& long_dumps,
             const std::vector<std::vector<uint8_t>>& pool_pair) {
    const uint32_t n_local = p.experts / kWorld, layers = 16000u;
    std::mt19937 rng(rows * 131u + static_cast<uint32_t>(s));
    Tally t;
    for (const auto& v : kVariants) t.lru.emplace_back(kWorld, ShapeLru(v.cache));
    t.warm_seen.assign(kVariantCount, 0u);
    t.warm_hits.assign(kVariantCount, 0u);
    t.joint_hits.assign(kVariantCount, 0u);
    std::vector<std::vector<LivePair>> pairs(p.dump_rows.size(), std::vector<LivePair>(kWorld));
    std::vector<uint8_t> missed(kVariantCount, 0u);
    for (uint32_t l = 0u; l < layers; ++l) {
        const int d = s == Sampler::kLayers ? long_dumps[rng() % long_dumps.size()] : -1;
        const std::vector<int32_t> ids = step_ids(p, s, d, rows, rng);
        const bool warm = l >= layers / 2u;
        std::fill(missed.begin(), missed.end(), uint8_t(0u));
        for (uint32_t r = 0u; r < kWorld; ++r) {
            const std::vector<uint32_t> counts = card_counts(ids, r, n_local);
            LivePair& lp = pairs[size_t(d < 0 ? 0 : d)][r];
            const bool by_layer = s == Sampler::kLayers;
            if (by_layer) lp.note(counts);
            const std::vector<uint8_t>& live = by_layer && !lp.res.empty() ? lp.res : pool_pair[r];
            note_card(counts, live, r, warm, t, missed);
        }
        t.joint_seen += warm ? 1u : 0u;
        for (size_t v = 0u; v < kVariantCount; ++v) t.joint_hits[v] += (warm && missed[v] == 0u) ? 1u : 0u;
    }
    const char* names[] = {"one layer a step, live pair rule", "chats from any dump, pool pair", "rows one by one"};
    print_tally(t, rows, names[static_cast<int>(s)]);
}

void measure_picks() {
    const char* path = std::getenv("BANZ_STAGE1_PICKS");
    if (path == nullptr || path[0] == '\0') return;
    Picks p;
    if (!read_picks(path, p) || p.experts % kWorld != 0u) {
        check(false, std::string("BANZ_STAGE1_PICKS unreadable: ") + path);
        return;
    }
    std::vector<int> long_dumps;
    for (size_t d = 0u; d < p.dump_rows.size(); ++d) {
        if (p.dump_rows[d] >= kLongDump) long_dumps.push_back(static_cast<int>(d));
    }
    std::vector<std::vector<uint8_t>> pool_pair(kWorld, std::vector<uint8_t>(p.experts / kWorld, 0u));
    for (uint32_t r = 0u; r < kWorld; ++r) top2(card_counts(p.ids, r, p.experts / kWorld), pool_pair[r]);
    std::printf("[info] recorded picks: %zu dumps, %zu long (>= %u rows), %u experts, top %u\n", p.dump_rows.size(),
                long_dumps.size(), kLongDump, p.experts, p.top_k);
    for (uint32_t rows : {16u, 24u, 48u, 72u, 96u}) {
        for (Sampler s : {Sampler::kLayers, Sampler::kWindows}) {
            if (s == Sampler::kLayers && long_dumps.empty()) continue;
            measure(p, rows, s, long_dumps, pool_pair);
        }
    }
}

}  // namespace

int main() {
    test_same_shape_same_key();
    test_changes_change_key();
    test_resident_place();
    test_gather_class();
    test_refusals();
    test_live_plan_heads();
    test_resident_last();
    test_resident_last_refusals();
    test_resident_last_live();
    test_lru();
    measure_picks();
    std::printf("test_core_stage1_shape: %d checks, %d failures\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
