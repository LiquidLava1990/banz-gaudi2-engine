// Host test for the shape planner (banz::shapes, autotune_shapes.hpp). Two cost tables from existing logs:
// case A, 4 cards with whole experts spread over them (counts 1 to 16), and case B, 1 card (counts 1 to 8). The
// planner must find case A's known holes at 2 and at 3 to 5 chats by itself and close them with one new shape,
// find case B's holes from the rows a chat, take today's thresholds and measured steps as data a layout, move the
// matrix engine threshold with the context a chat (8 chats of 262,144 tokens on TP4), pick an expert tile
// threshold when the table prices one, and give a valid plan on all six layouts (TP1, TP2, TP4, TP8, EP4, EP8).
// Usage: test_banz_autotune_shapes <data dir with case_a_4card.cost and case_b_1card.cost> <source root>
#include "banz/autotune_shapes.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <set>
#include <string>
#include <vector>

namespace {

using namespace banz::shapes;

int g_failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        ++g_failures;
        std::printf("[FAIL] %s\n", what.c_str());
    }
}

std::string read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

CostTable parse_or_fail(const std::string& text, const std::string& what) {
    CostTable t;
    std::string err;
    check(parse_cost_table(text, t, &err), "parse " + what + ": " + err);
    return t;
}

std::vector<CountTarget> counts(uint32_t lo, uint32_t hi, const std::vector<std::string>& options,
                                const std::string& live_low, uint32_t live_low_max, const std::string& live_high,
                                uint32_t positions = 0u) {
    std::vector<CountTarget> out;
    for (uint32_t n = lo; n <= hi; ++n) {
        out.push_back({n, 1.0, options, n <= live_low_max ? live_low : live_high, positions});
    }
    return out;
}

// Case A today: 5 drafts up to 8 chats (the draft slot limit), no drafts above.
std::vector<CountTarget> case_a_counts(uint32_t hi) { return counts(1u, hi, {"d5", "d3", "d0"}, "d5", 8u, "d0"); }

std::set<uint32_t> hole_chats(const PlanChoice& c) {
    std::set<uint32_t> out;
    for (const Hole& h : c.holes) out.insert(h.chats);
    return out;
}

std::string hole_why(const PlanChoice& c, uint32_t chats) {
    for (const Hole& h : c.holes) {
        if (h.chats == chats) return h.why;
    }
    return {};
}

const PlanChoice* best_with(const PlanResult& r, uint32_t new_shapes) {
    for (const PlanChoice& c : r.best) {
        if (c.new_shapes == new_shapes) return &c;
    }
    return nullptr;
}

bool contains(const std::vector<uint32_t>& v, uint32_t x) { return std::find(v.begin(), v.end(), x) != v.end(); }

// Where attention runs in `bucket` according to the plan's one-a-bucket list; Tpc when the bucket is not kept.
AttnPath attn_of(const ShapePlan& p, uint32_t bucket) {
    for (size_t i = 0u; i < p.buckets.size() && i < p.attn.size(); ++i) {
        if (p.buckets[i] == bucket) return p.attn[i];
    }
    return AttnPath::Tpc;
}

const BucketValue* value_of(const PlanChoice& c, uint32_t bucket) {
    for (const BucketValue& v : c.values) {
        if (v.bucket == bucket) return &v;
    }
    return nullptr;
}

void test_curve() {
    Curve c{{6.0, 24.0, 48.0}, {6.0, 7.0, 9.0}};
    check(std::fabs(c.at(24.0) - 7.0) < 1e-9, "curve hits its points");
    check(std::fabs(c.at(36.0) - 8.0) < 1e-9, "curve is linear between points");
    check(std::fabs(c.at(96.0) - 13.0) < 1e-9, "curve carries the end slope on");
    check(c.at(0.0) >= 0.0, "curve never goes below 0");
    check(Curve{}.at(5.0) == 0.0, "empty curve is 0");
    check(Curve{{4.0}, {2.5}}.at(9.0) == 2.5, "one point curve is flat");
}

void test_layouts() {
    const std::vector<std::pair<Layout, std::string>> six = {
        {{1, 1, 1}, "TP1"}, {{2, 2, 1}, "TP2"}, {{4, 4, 1}, "TP4"},
        {{8, 8, 1}, "TP8"}, {{4, 4, 4}, "EP4"}, {{8, 8, 8}, "EP8"}};
    for (const auto& [l, name] : six) {
        std::string why;
        check(layout_ok(l, &why), name + " is a valid layout: " + why);
        check(layout_name(l) == name, name + " has its name, got " + layout_name(l));
    }
    std::string why;
    check(layout_ok({8, 8, 4}, &why) && layout_name({8, 8, 4}) == "TP8EP4", "experts on 4 groups of 2 cards");
    check(!layout_ok({4, 2, 1}, &why) && !why.empty(), "a dense part copied over card groups is refused");
    check(!layout_ok({4, 4, 3}, &why), "an expert split that does not divide the cards is refused");
    check(!layout_ok({0, 1, 1}, &why), "zero cards is refused");
}

void test_parse_errors() {
    CostTable t;
    std::string err;
    check(!parse_cost_table("layout cards=4 dense=4 expert=4\nbogus x=1\n", t, &err), "unknown item is refused");
    check(err.find("line 2") != std::string::npos, "the error names the line: " + err);
    check(!parse_cost_table("part name=a follows=sideways pts=1:1\n", t, &err), "unknown follows value is refused");
    check(!parse_cost_table("measured bucket=8 rows=9 attn=tpc ms=1\n", t, &err), "rows above the bucket refused");
    check(!parse_cost_table("exchange per_step=80\n", t, &err), "a missing key is refused: " + err);
    check(!parse_cost_table("fixed ms=1 colour=red\n", t, &err), "an unknown key is refused");
    check(!parse_cost_table("part name=a follows=rows scale=copied pts=4:1,2:1\n", t, &err),
          "curve points must rise in x");
}

// The model of this table is 11 ms for every step (fixed 10, attention 1, no experts, one card), so each step
// below is 11 plus a residual worked out by hand from the measured steps.
void test_path_residuals() {
    const CostTable t = parse_or_fail(
        "layout cards=1 dense=1 expert=1\nfixed ms=10\n"
        "attn path=tpc follows=bucket scale=copied pts=1:1,32:1\n"
        "attn path=mme follows=rows scale=copied pts=1:1,32:1 buckets=8,16,32\n"
        "measured bucket=16 rows=8 attn=tpc ms=21\nmeasured bucket=16 rows=8 attn=mme ms=13\n"
        "measured bucket=16 rows=16 attn=mme ms=15\nmeasured bucket=32 rows=20 attn=tpc ms=30\n",
        "path residual table");
    bool m = true;
    const Layout one{1, 1, 1};
    check(std::fabs(step_ms(t, one, 16u, 12u, AttnPath::Mme, &m) - 14.0) < 1e-9 && !m,
          "a matrix engine step takes the residuals of the matrix engine steps of its bucket (2 at 8, 4 at 16 rows)");
    check(std::fabs(step_ms(t, one, 16u, 12u, AttnPath::Tpc, &m) - 21.0) < 1e-9,
          "a TPC step takes the residual of the TPC step of its bucket, not a blend with the other path");
    check(std::fabs(step_ms(t, one, 32u, 24u, AttnPath::Mme, &m) - 30.0) < 1e-9,
          "a path with no step in the bucket takes the bucket's steps of the other path");
    check(std::fabs(step_ms(t, one, 8u, 8u, AttnPath::Mme, &m) - 18.0) < 1e-9,
          "a bucket with no step takes the median residual, one a measured shape (2, 4, 10, 19)");
}

// One card, 11 ms model steps (fixed 10, TPC attention 1), one draft option of 1 row, buckets 8 and 16; 7 lines,
// so measured lines appended to it are lines 8 and up.
const std::string kSmallTable =
    "layout cards=1 dense=1 expert=1\nfixed ms=10\nattn path=tpc follows=bucket scale=copied pts=1:1,32:1\n"
    "draft name=w1 rows=1 tokens=1 host=1:1,16:1\nmemory arena_bytes_per_row=1000 warm_ms=10\n"
    "allowed buckets=8,16\nlive buckets=8,16 warm=8,16 attn_mme_min_rows=0\n";

bool has_all(const std::string& text, const std::vector<std::string>& parts) {
    for (const std::string& p : parts) {
        if (text.find(p) == std::string::npos) return false;
    }
    return true;
}

// The step of 8 rows in bucket 16 on kSmallTable's card, as a table line and as a point built in code.
std::string b16_line(const std::string& ms, const std::string& extra = "") {
    return "measured bucket=16 rows=8" + extra + " attn=tpc ms=" + ms + "\n";
}

MeasuredStep b16_point(double ms, bool measured, const std::string& source) {
    return {StepCostPoint{Layout{1u, 1u, 1u}, 16u, 8u, 0u, AttnPath::Tpc, ms, measured}, source};
}

// Review finding: two measured times of one step (54 and 99 ms) were averaged and still counted as measured.
void test_repeated_steps() {
    CostTable t;
    std::string err;
    check(!parse_cost_table(kSmallTable + b16_line("54") + b16_line("99"), t, &err),
          "two measured times of one step 83 percent apart are refused");
    const std::string sourced = b16_line("54 source=run_a") + b16_line("99 source=run_b");
    const bool refused = !parse_cost_table(kSmallTable + sourced, t, &err);
    check(refused && has_all(err, {"54", "99", "line 8", "line 9", "run_a", "run_b"}),
          "the refusal names both times, both lines and both sources: " + err);
    const CostTable near = parse_or_fail(kSmallTable + b16_line("54") + b16_line("55"), "repeats 2 percent apart");
    bool m = false;
    check(std::fabs(step_ms(near, near.layout, 16u, 8u, AttnPath::Tpc, &m) - 54.5) < 1e-9 && m,
          "repeats within 5 percent answer with their mean as a measured step");
    parse_or_fail(kSmallTable + b16_line("54", " positions=4096") + b16_line("99", " positions=262144"),
                  "one step at two contexts");
    CostTable built = near;
    built.measured.push_back(b16_point(99.0, true, "step builder"));
    const PlanResult r = plan_shapes(built, built.layout, counts(1u, 8u, {"w1"}, "w1", 8u, "w1"), Limits{});
    check(r.best.empty() && has_all(r.refusal, {"54", "99", "step builder"}),
          "a table built in code whose steps disagree is refused by the planner: " + r.refusal);
    CostTable mixed = near;
    mixed.measured.push_back(b16_point(80.0, false, "estimate"));
    check(std::fabs(step_ms(mixed, mixed.layout, 16u, 8u, AttnPath::Tpc, &m) - 54.5) < 1e-9 && m,
          "a measured step answers over the step builder's estimate of the same step");
}

// Review NIT: rows above the largest bucket run as ceil(rows / largest) launches of equal rows. Model step: fixed
// 4, TPC attention 1, 0.5 ms a real row.
void test_launches() {
    const CostTable t = parse_or_fail(
        "layout cards=1 dense=1 expert=1\nfixed ms=4\npart name=rows follows=rows scale=copied pts=1:0.5,16:8\n"
        "attn path=tpc follows=bucket scale=copied pts=1:1,32:1\ndraft name=w8 rows=8 tokens=4 host=1:1,16:1\n"
        "memory arena_bytes_per_row=1000 warm_ms=10\nallowed buckets=8,16\nlive buckets=8,16 warm=8,16 "
        "attn_mme_min_rows=0\n",
        "launch table");
    const PlanResult r = plan_shapes(t, t.layout, counts(1u, 5u, {"w8"}, "w8", 5u, "w8"), Limits{});
    check(r.refusal.empty() && r.live.counts.size() == 5u, "launch table plans: " + r.refusal);
    if (r.live.counts.size() != 5u) return;
    bool m = false;
    const CountResult& three = r.live.counts[2];
    const CountResult& five = r.live.counts[4];
    check(three.rows == 24u && three.bucket == 16u && three.launches == 2u &&
              std::fabs(three.step_ms - 2.0 * step_ms(t, t.layout, 16u, 12u, AttnPath::Tpc, &m)) < 1e-9,
          "24 rows over bucket 16: 2 launches of 12 rows");
    check(five.rows == 40u && five.bucket == 16u && five.launches == 3u && std::fabs(five.step_ms - 36.0) < 1e-9,
          "40 rows over bucket 16: 3 launches of 14 rows, 3 x 12 ms");
    check(std::fabs(five.tok_s_chat - 4.0 * 1000.0 / (36.0 + 1.0)) < 1e-9 && five.loss < 1e-9,
          "the rate counts every launch, and no other split beats 3 launches");
}

size_t measured_counts(const PlanChoice& c) {
    size_t k = 0u;
    for (const CountResult& r : c.counts) k += r.measured ? 1u : 0u;
    return k;
}

// Review NIT: every plan line says how many counts a measured step answers; the rest are estimates. Case A today
// on its own layout: 1 to 8 chats with drafts and 12 chats without (12 rows in bucket 24) are measured steps.
void test_estimate_marks(const CostTable& a) {
    for (const Layout& l : {Layout{4u, 4u, 4u}, Layout{8u, 8u, 1u}}) {
        const PlanResult r = plan_shapes(a, l, case_a_counts(16u), Limits{});
        const size_t k = measured_counts(r.live);
        const std::string mark = " measured=" + std::to_string(k) + "/" + std::to_string(r.live.counts.size()) + " ";
        check(format_choice(r.live).find(mark) != std::string::npos, layout_name(l) + ": the plan line carries" + mark);
        check(k == (l.expert_split == 4u ? 9u : 0u), layout_name(l) + ": measured counts today " + std::to_string(k));
    }
}

void test_model_terms(const CostTable& a) {
    bool m = false;
    const double at_table = step_ms(a, a.layout, 48u, 48u, AttnPath::Mme, &m);
    check(m && std::fabs(at_table - 58.45) < 1e-9, "a measured step answers at the table's layout (mean of 2 runs)");
    bool m24 = false;
    bool m32 = false;
    check(std::fabs(step_ms(a, a.layout, 24u, 12u, AttnPath::Mme, &m24) - 33.8) < 1e-9 && m24 &&
              std::fabs(step_ms(a, a.layout, 32u, 30u, AttnPath::Mme, &m32) - 53.6) < 1e-9 && m32,
          "the matrix engine steps of buckets 24 and 32 are measured");
    bool m8 = true;
    const double at_tp8 = step_ms(a, {8, 8, 1}, 48u, 48u, AttnPath::Mme, &m8);
    check(!m8 && at_tp8 > 0.0, "another layout is an estimate, never the measured figure");
    const double tp1_48 = step_ms(a, {1, 1, 1}, 48u, 48u, AttnPath::Mme, &m8);
    const double tp4_48 = step_ms(a, {4, 4, 1}, 48u, 48u, AttnPath::Mme, &m8);
    check(tp1_48 > tp4_48, "one card does the split work alone, so its step is longer");
    const double ep8_96 = step_ms(a, {8, 8, 8}, 96u, 96u, AttnPath::Mme, &m8);
    const double ep4_96 = step_ms(a, {4, 4, 4}, 96u, 96u, AttnPath::Mme, &m8);
    check(ep8_96 < ep4_96, "eight expert cards hold half the experts each, so fewer distinct experts a card");
    bool mt = true;
    const double tpc24 = step_ms(a, a.layout, 24u, 20u, AttnPath::Tpc, &mt);
    const double tpc32 = step_ms(a, a.layout, 32u, 20u, AttnPath::Tpc, &mt);
    check(tpc32 > tpc24, "padding rows cost: the same rows in a larger bucket are slower");
    const double mme24 = step_ms(a, a.layout, 24u, 18u, AttnPath::Mme, &mt);
    const double tpc24_18 = step_ms(a, a.layout, 24u, 18u, AttnPath::Tpc, &mt);
    check(mme24 < tpc24_18, "18 rows: matrix engine attention beats the TPC box of 24 rows");
}

void test_exchange(const CostTable& a) {
    CostTable no_measured = a;
    no_measured.measured.clear();
    bool m = false;
    CostTable no_exchange = no_measured;
    no_exchange.exchange = ExchangeCost{};
    const double tp1 = step_ms(no_measured, {1, 1, 1}, 48u, 48u, AttnPath::Mme, &m);
    check(std::fabs(tp1 - step_ms(no_exchange, {1, 1, 1}, 48u, 48u, AttnPath::Mme, &m)) < 1e-9,
          "one card has no exchange term");
    const double with4 = step_ms(no_measured, {4, 4, 4}, 48u, 48u, AttnPath::Mme, &m);
    const double without4 = step_ms(no_exchange, {4, 4, 4}, 48u, 48u, AttnPath::Mme, &m);
    check(std::fabs((with4 - without4) - 5.1) < 0.1, "4 cards, 48 rows: the exchange term is the traced 5.1 ms");
    const double with4_96 = step_ms(no_measured, {4, 4, 4}, 96u, 96u, AttnPath::Mme, &m);
    const double without4_96 = step_ms(no_exchange, {4, 4, 4}, 96u, 96u, AttnPath::Mme, &m);
    check(with4_96 - without4_96 > with4 - without4, "more padded rows send more bytes");
}

void test_case_a_today(const PlanResult& r) {
    const std::set<uint32_t> holes = hole_chats(r.live);
    for (uint32_t n : {2u, 3u, 4u, 5u}) {
        check(holes.count(n) == 1u, "case A: today's plan has the known hole at " + std::to_string(n));
    }
    for (uint32_t n : {1u, 6u, 7u, 8u}) {
        check(holes.count(n) == 0u, "case A: no hole at " + std::to_string(n) + " chats today");
    }
    check(holes.count(12u) == 1u, "case A: 12 chats without drafts is a hole");
    check(hole_why(r.live, 2u).find("attention on TPC") != std::string::npos,
          "case A: the hole at 2 names the attention path: " + hole_why(r.live, 2u));
    check(r.live.counts.size() == 16u && r.live.counts[0].measured, "case A: one chat today is a measured step");
    const ShapePlan& p = r.live.plan;
    check(p.attn.size() == p.buckets.size() && attn_of(p, 32u) == AttnPath::Tpc && attn_of(p, 48u) == AttnPath::Mme,
          "case A: today's plan says a bucket where attention runs (32 on TPC, 48 on the matrix engine)");
}

void test_bucket_values(const PlanChoice& one) {
    check(one.plan.attn.size() == one.plan.buckets.size(), "one attention entry a bucket");
    check(attn_of(one.plan, 6u) == AttnPath::Tpc && attn_of(one.plan, 24u) == AttnPath::Mme,
          "bucket 6 keeps its direct decode attention, bucket 24 runs on the matrix engine");
    const BucketValue* b24 = value_of(one, 24u);
    check(b24 != nullptr && contains(b24->serves, 2u) && contains(b24->serves, 3u) && contains(b24->serves, 4u),
          "bucket 24 serves 2, 3 and 4 chats");
    check(b24 != nullptr && b24->arena_bytes == 24ull * 2558213ull && b24->warm_ms == 182.0,
          "bucket 24 costs 58.6 MiB and 182 ms of warm build");
    bool b24_top = b24 != nullptr;
    for (const BucketValue& v : one.values) b24_top = b24_top && v.loss_saved <= b24->loss_saved;
    check(b24_top, "bucket 24 saves the most loss of all buckets");
    const BucketValue* b64 = value_of(one, 64u);
    check(b24 != nullptr && b64 != nullptr && b64->loss_saved > 0.0 && b64->loss_saved < b24->loss_saved &&
              b64->warm_ms == 2368.0,
          "bucket 64 saves little and costs 2,368 ms of warm build");
    check(value_of(one, 512u) == nullptr, "fixed prompt buckets are not weighed");
}

void test_prices(const CostTable& a) {
    Limits priced;
    priced.loss_per_boot_s = 0.01;
    const PlanResult r = plan_shapes(a, a.layout, case_a_counts(16u), priced);
    check(!r.best.empty() && !contains(r.best.back().plan.buckets, 64u),
          "at 1 loss point a second of start, bucket 64 (2,368 ms warm build) is not worth keeping");
    check(!r.best.empty() && r.best.back().cost > r.best.back().loss, "the cost carries the start time price");
    check(!r.best.empty() && contains(r.best.back().plan.buckets, 24u), "bucket 24 is still worth its start time");
}

void test_case_a_plans(const PlanResult& r) {
    const PlanChoice* zero = best_with(r, 0u);
    check(zero != nullptr, "case A: a plan with no new shape exists");
    if (zero != nullptr) {
        check(zero->loss < r.live.loss, "case A: the plan without new shapes loses less than today's");
        check(!contains(zero->plan.buckets, 32u), "case A: bucket 32 goes, 5 chats move to a matrix engine bucket");
        check(zero->arena_bytes <= r.live.arena_bytes, "case A: the plan needs no more arena than today");
        check(zero->plan.large_expert_tile_min_rows == 128u, "case A: no tile prices, today's tile threshold stays");
        // Measured: 24 rows take 44.1 ms in bucket 24 on the matrix engine, which no plan without that shape
        // reaches, so the holes at 2 to 5 shrink but stay.
        for (uint32_t n : {2u, 3u, 4u, 5u}) {
            check(hole_chats(*zero).count(n) == 1u && zero->counts[n - 1u].loss < r.live.counts[n - 1u].loss,
                  "case A: no new shape lowers but keeps the hole at " + std::to_string(n));
        }
        std::printf("case A, no new shape:\n%s", format_choice(*zero).c_str());
    }
    const PlanChoice* one = best_with(r, 1u);
    check(one != nullptr, "case A: a plan with one new shape exists");
    if (one == nullptr) return;
    for (uint32_t n : {2u, 3u, 4u, 5u}) {
        check(hole_chats(*one).count(n) == 0u, "case A: one new shape closes " + std::to_string(n));
    }
    check(contains(one->plan.buckets, 24u) && one->plan.attn_mme_min_rows == 24u,
          "case A: the new shape is bucket 24 with matrix engine attention");
    check(!contains(one->plan.buckets, 32u), "case A: bucket 32 goes, it would be a second new shape");
    test_bucket_values(*one);
    std::printf("case A today:\n%s", format_choice(r.live).c_str());
    std::printf("case A, one new shape:\n%s", format_choice(*one).c_str());
}

void test_case_b(const CostTable& b) {
    const auto targets = counts(1u, 8u, {"s8", "plain"}, "s8", 1u, "plain");
    const PlanResult r = plan_shapes(b, b.layout, targets, Limits{});
    check(r.refusal.empty(), "case B plans: " + r.refusal);
    const std::set<uint32_t> holes = hole_chats(r.live);
    check(holes.count(1u) == 0u, "case B: one chat with drafts is no hole");
    for (uint32_t n = 2u; n <= 8u; ++n) {
        check(holes.count(n) == 1u, "case B: " + std::to_string(n) + " chats without drafts is a hole");
        check(hole_why(r.live, n).find("rows a chat 1 (best 8)") != std::string::npos,
              "case B: the hole at " + std::to_string(n) + " names the rows a chat: " + hole_why(r.live, n));
    }
    const PlanChoice* zero = best_with(r, 0u);
    check(zero != nullptr, "case B: a plan with no new shape exists");
    bool two_launches = false;
    if (zero != nullptr) {
        for (const CountResult& c : zero->counts) two_launches = two_launches || c.launches > 1u;
        check(zero->draft_changes == 7u, "case B: 2 to 8 chats move to drafts");
    }
    check(two_launches, "case B: 5 to 8 chats with drafts pass the largest bucket and need two launches");
    std::printf("case B today:\n%s", format_choice(r.live).c_str());
    std::printf("case B, best:\n%s", format_choice(r.best.empty() ? r.live : r.best.back()).c_str());
}

void test_six_layouts(const CostTable& a) {
    struct Case {
        Layout   l;
        uint32_t hi;
    };
    const std::vector<Case> six = {{{1, 1, 1}, 8u}, {{2, 2, 1}, 12u}, {{4, 4, 1}, 16u},
                                   {{8, 8, 1}, 32u}, {{4, 4, 4}, 16u}, {{8, 8, 8}, 32u}};
    for (const Case& c : six) {
        const std::string name = layout_name(c.l);
        const PlanResult r = plan_shapes(a, c.l, case_a_counts(c.hi), Limits{});
        check(r.refusal.empty(), name + " plans: " + r.refusal);
        const PlanChoice* zero = best_with(r, 0u);
        check(zero != nullptr && zero->counts.size() == c.hi, name + ": every count has a result");
        if (zero == nullptr) continue;
        bool sane = true;
        for (const CountResult& cr : zero->counts) {
            sane = sane && std::isfinite(cr.tok_s_chat) && cr.tok_s_chat > 0.0 && cr.bucket > 0u;
            sane = sane && cr.loss >= -1e-9 && cr.loss <= 1.0 && !(cr.measured && name != "EP4");
        }
        check(sane, name + ": finite rates, losses in [0, 1], measured steps only on the table's layout");
        check(zero->loss <= r.live.loss + 1e-9, name + ": the chosen plan never loses more than today's");
        std::printf("%s 1-%u: loss today %.3f, no new shape %.3f, best %.3f; holes %zu -> %zu -> %zu; measured %zu/%u"
                    "\n",
                    name.c_str(), c.hi, r.live.loss, zero->loss, r.best.back().loss, r.live.holes.size(),
                    zero->holes.size(), r.best.back().holes.size(), measured_counts(r.live), c.hi);
    }
}

void test_limits(const CostTable& a) {
    const PlanResult open = plan_shapes(a, a.layout, case_a_counts(8u), Limits{});
    Limits tight;
    tight.arena_bytes = open.live.arena_bytes - (100ull << 20);
    tight.boot_ms = open.live.boot_ms - 300.0;
    const PlanResult r = plan_shapes(a, a.layout, case_a_counts(8u), tight);
    check(r.refusal.empty() && !r.best.empty(), "a plan fits 100 MiB less arena and 300 ms less boot: " + r.refusal);
    for (const PlanChoice& c : r.best) {
        check(c.arena_bytes <= tight.arena_bytes, "every plan keeps the arena limit");
        check(c.boot_ms <= tight.boot_ms + 1e-9, "every plan keeps the boot limit");
    }
    const PlanResult again = plan_shapes(a, a.layout, case_a_counts(8u), tight);
    check(!r.best.empty() && !again.best.empty() &&
              format_choice(again.best.back()) == format_choice(r.best.back()),
          "the planner is deterministic");
    Limits impossible;
    impossible.arena_bytes = 1ull << 20;
    const PlanResult none = plan_shapes(a, a.layout, case_a_counts(8u), impossible);
    check(!none.refusal.empty() && none.best.empty(), "no plan fits 1 MiB: refused with a reason");
    check(none.live.counts.size() == 8u, "a refusal still reports today's plan");
}

void test_refusals(const CostTable& a) {
    const PlanResult bad_layout = plan_shapes(a, {4, 2, 1}, case_a_counts(4u), Limits{});
    check(bad_layout.refusal.find("layout") != std::string::npos, "a bad layout is refused: " + bad_layout.refusal);
    auto targets = case_a_counts(2u);
    targets[1].options.push_back("zz");
    const PlanResult bad_option = plan_shapes(a, a.layout, targets, Limits{});
    check(bad_option.refusal.find("zz") != std::string::npos, "an unknown draft option is refused by name");
    const PlanResult no_counts = plan_shapes(a, a.layout, {}, Limits{});
    check(!no_counts.refusal.empty(), "no counts is refused");
}

void test_layout_data(const std::string& case_a_text) {
    const CostTable t = parse_or_fail(
        case_a_text +
            "live layout=TP1 buckets=1,5,6,8,24,48,64,96,128,256,512,2048 warm=6,8,24,48 attn_mme_min_rows=24\n"
            "measured layout=TP1 bucket=24 rows=18 attn=mme ms=99.5\n",
        "case A with a TP1 entry");
    const ShapePlan* tp1 = live_plan(t, {1, 1, 1});
    const ShapePlan* tp4 = live_plan(t, {4, 4, 1});
    check(tp1 != nullptr && tp1->attn_mme_min_rows == 24u, "TP1 has its own matrix engine threshold");
    check(tp1 != nullptr && attn_of(*tp1, 24u) == AttnPath::Mme && attn_of(*tp1, 8u) == AttnPath::Tpc &&
              tp1->attn.size() == tp1->buckets.size(),
          "a parsed plan carries the attention path a bucket");
    check(tp4 != nullptr && tp4->attn_mme_min_rows == 48u, "TP4 has no entry and takes the table layout's plan");
    bool m = false;
    check(step_ms(t, {1, 1, 1}, 24u, 18u, AttnPath::Mme, &m) == 99.5 && m, "a TP1 step answers on TP1");
    step_ms(t, t.layout, 24u, 18u, AttnPath::Mme, &m);
    check(!m, "and not on the table's layout");
    const PlanResult r1 = plan_shapes(t, {1, 1, 1}, case_a_counts(8u), Limits{});
    const PlanResult r4 = plan_shapes(t, t.layout, case_a_counts(8u), Limits{});
    check(r1.live.plan.attn_mme_min_rows == 24u && r4.live.plan.attn_mme_min_rows == 48u,
          "today's plan in the result is the one of the asked layout");
}

void test_positions(const CostTable& a) {
    const CostTable t = parse_or_fail(
        "layout cards=4 dense=4 expert=4\n"
        "fixed ms=10\n"
        "part name=padded follows=bucket scale=copied pts=8:1,64:8\n"
        "attn path=tpc follows=bucket scale=dense pts=8:2,16:4,32:8,64:16 pos=4096:0.5,32768:1,262144:8\n"
        "attn path=mme follows=rows scale=dense pts=1:5,64:8 pos=4096:0.8,32768:1,262144:3 buckets=8,16,32,64\n"
        "experts total=64 ms_per_expert=0.5 imbalance=0 distinct=1:2,64:16\n"
        "draft name=w4 rows=4 tokens=3 host=1:1,16:2\n"
        "memory arena_bytes_per_row=1000 warm_ms=10\n"
        "allowed buckets=8,16,32,64\n"
        "live buckets=8,16,32,64 warm=8,16,32,64 attn_mme_min_rows=64\n",
        "context table");
    const PlanResult near = plan_shapes(t, t.layout, counts(1u, 16u, {"w4"}, "w4", 16u, "w4", 32768u), Limits{});
    const PlanResult far = plan_shapes(t, t.layout, counts(1u, 16u, {"w4"}, "w4", 16u, "w4", 262144u), Limits{});
    check(!near.best.empty() && near.best.back().plan.attn_mme_min_rows == 32u,
          "32K positions: matrix engine attention from bucket 32");
    check(!far.best.empty() && far.best.back().plan.attn_mme_min_rows == 16u,
          "262,144 positions: the threshold moves down to 16 (2 new shapes)");
    check(!far.live.counts.empty() && far.live.counts[0].positions == 262144u, "results carry the context");
    const PlanResult rule10 =
        plan_shapes(a, {4, 4, 1}, counts(1u, 8u, {"d5", "d3", "d0"}, "d5", 8u, "d0", 262144u), Limits{});
    check(rule10.refusal.empty() && !rule10.best.empty(), "TP4 plans 8 chats of 262,144 tokens: " + rule10.refusal);
}

void test_expert_tile() {
    const CostTable t = parse_or_fail(
        "layout cards=1 dense=1 expert=1\n"
        "fixed ms=2\n"
        "attn path=tpc follows=bucket scale=dense pts=8:0.5,128:4\n"
        "experts total=128 ms_per_expert=0.1 imbalance=0 distinct=8:20,128:100 "
        "large_tile=1:1.6,32:1.0,64:0.6,128:0.5\n"
        "draft name=w8 rows=8 tokens=4 host=1:1,16:2\n"
        "memory arena_bytes_per_row=1000 warm_ms=10\n"
        "allowed buckets=8,16,32,64,128\n"
        "live buckets=8,16,32,64,128 warm=8,16,32,64,128 attn_mme_min_rows=0 large_expert_tile_min_rows=0\n",
        "tile table");
    const PlanResult r = plan_shapes(t, t.layout, counts(1u, 16u, {"w8"}, "w8", 16u, "w8"), Limits{});
    check(r.refusal.empty(), "tile table plans: " + r.refusal);
    const PlanChoice* two = best_with(r, 2u);
    check(two != nullptr && two->plan.large_expert_tile_min_rows == 64u,
          "the large tile runs from bucket 64, where it gets cheaper (2 new shapes)");
    check(two != nullptr && two->loss < r.live.loss, "the tile threshold lowers the loss");
}

void test_no_model_names(const std::string& root) {
    const std::vector<std::string> files = {"engine/include/banz/shape_plan.hpp",
                                            "engine/include/banz/autotune_shapes.hpp",
                                            "engine/src/autotune_shapes.cpp", "tools/banz_shape_plan.cpp"};
    const std::vector<std::string> names = {"deepseek", "qwen", "glm", "dsv4", "minimax", "ernie", "mimo", "gemma"};
    for (const std::string& f : files) {
        std::string text = read_file(root + "/" + f);
        check(!text.empty(), "source file readable: " + f);
        std::transform(text.begin(), text.end(), text.begin(), [](unsigned char ch) { return std::tolower(ch); });
        for (const std::string& n : names) {
            check(text.find(n) == std::string::npos, f + " names no model (" + n + ")");
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::printf("usage: %s <data dir> <source root>\n", argv[0]);
        return 2;
    }
    const std::string data = argv[1];
    test_curve();
    test_layouts();
    test_parse_errors();
    test_path_residuals();
    test_repeated_steps();
    test_launches();
    const std::string case_a_text = read_file(data + "/case_a_4card.cost");
    const CostTable a = parse_or_fail(case_a_text, "case A");
    const CostTable b = parse_or_fail(read_file(data + "/case_b_1card.cost"), "case B");
    test_model_terms(a);
    test_exchange(a);
    const PlanResult ra = plan_shapes(a, a.layout, case_a_counts(16u), Limits{});
    check(ra.refusal.empty(), "case A plans: " + ra.refusal);
    test_case_a_today(ra);
    test_case_a_plans(ra);
    test_case_b(b);
    test_six_layouts(a);
    test_limits(a);
    test_refusals(a);
    test_prices(a);
    test_layout_data(case_a_text);
    test_estimate_marks(a);
    test_positions(a);
    test_expert_tile();
    test_no_model_names(argv[2]);
    if (g_failures != 0) {
        std::printf("FAILED: %d checks\n", g_failures);
        return 1;
    }
    std::printf("PASS: shape planner\n");
    return 0;
}
