// banz/core/key_search/run_windows.hpp: the key index of a step with rows of several chat slots, in whole tile windows
// inside each slot's run, every shorter run alone on the slow score wherever it sits. Shapes (writers before, after and
// on both sides of the prompt rows, two prompts in one piece, up to 24 chats, more runs than windows), and a host
// model of the index showing that the windows give the same picks as scoring every row with its own slot (the slow
// score), for the index heads split over 1, 2, 4 and 8 cards; two controls show the model can see a wrong plan.
#include "../include/banz/core/key_search/run_windows.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <vector>

namespace ks = banz::core::key_search;

namespace {

int g_checks = 0, g_fails = 0;
void check(bool ok, const char* what) {
    ++g_checks;
    if (ok) return;
    ++g_fails;
    std::printf("FAIL %s\n", what);
}

struct Step {
    std::vector<int32_t> slots, pos;
};

// Runs of `rows` rows of `slot` from position `p0` on, appended in order (p0 < 0: padding rows).
void add_run(Step& s, int32_t slot, uint32_t rows, int32_t p0) {
    for (uint32_t i = 0u; i < rows; ++i) {
        s.slots.push_back(slot);
        s.pos.push_back(p0 < 0 ? -1 : p0 + static_cast<int32_t>(i));
    }
}

ks::WindowPlan plan_of(const Step& s, uint32_t tile, uint32_t plan_rows) {
    return ks::plan_windows(s.slots.data(), s.slots.size(), s.pos.data(), s.pos.size(),
                            static_cast<uint32_t>(s.slots.size()), tile, plan_rows);
}

bool sound(const Step& s, const ks::WindowPlan& p, uint32_t tile, uint32_t plan_rows) {
    const auto runs = ks::split_runs(s.slots.data(), s.slots.size(), s.pos.data(), s.pos.size(),
                                     static_cast<uint32_t>(s.slots.size()));
    return ks::plan_sound(p, runs, tile, plan_rows);
}

bool window_is(const ks::RowWindow& w, uint32_t r0, uint32_t rows, int32_t slot) {
    return w.r0 == r0 && w.rows == rows && w.slot == slot;
}

bool range_is(const ks::RowRun& r, uint32_t r0, uint32_t rows, int32_t slot) {
    return r.r0 == r0 && r.rows == rows && r.slot == slot;
}

void test_shapes() {
    Step one;
    add_run(one, 3, 2048u, 9000);
    const auto p1 = plan_of(one, 128u, 2048u);
    check(p1.ok && p1.slow.empty() && p1.windows.size() == 1u && window_is(p1.windows[0], 0u, 2048u, 3),
          "one slot of whole tiles: one window, nothing slow");
    Step mixed;
    add_run(mixed, 1, 6u, 41000);
    add_run(mixed, 2, 6u, 39000);
    add_run(mixed, 9, 2036u, 12000);
    const auto p2 = plan_of(mixed, 128u, 2048u);
    check(p2.ok && p2.slow.size() == 1u && range_is(p2.slow[0], 0u, 12u, -1) && p2.windows.size() == 2u,
          "two writing chats then a prompt: the writers in one slow range, two windows");
    check(p2.windows.size() == 2u && window_is(p2.windows[0], 12u, 1920u, 9) &&
              window_is(p2.windows[1], 1920u, 128u, 9),
          "first window from the run start, the last tile ends on the run end");
    check(sound(mixed, p2, 128u, 2048u), "mixed plan sound");
    Step two;
    add_run(two, 4, 700u, 30000);
    add_run(two, 5, 1348u, 0);
    const auto p3 = plan_of(two, 256u, 2048u);
    check(p3.ok && p3.slow.empty() && p3.windows.size() == 4u && sound(two, p3, 256u, 2048u),
          "end of one prompt and start of the next, tile 256: two windows each, sound");
    Step pad;
    add_run(pad, 2, 6u, 500);
    add_run(pad, 7, 300u, 0);
    add_run(pad, 0, 206u, -1);
    const auto p4 = plan_of(pad, 128u, 512u);
    check(p4.ok && p4.slow.size() == 1u && range_is(p4.slow[0], 0u, 6u, 2) && p4.windows.size() == 2u &&
              sound(pad, p4, 128u, 512u),
          "padding rows at the end are in no window and no slow range");
}

void test_short_runs_alone() {
    Step after;
    add_run(after, 9, 512u, 100);
    add_run(after, 1, 6u, 4000);
    const auto pa = plan_of(after, 128u, 1024u);
    check(pa.ok && pa.windows.size() == 1u && pa.slow.size() == 1u && range_is(pa.slow[0], 512u, 6u, 1) &&
              sound(after, pa, 128u, 1024u),
          "a writer after the prompt rows: slow alone, the prompt still on windows");
    Step both;
    add_run(both, 1, 6u, 3000);
    add_run(both, 5, 260u, 64);
    add_run(both, 2, 6u, 2000);
    const auto pb = plan_of(both, 128u, 512u);
    check(pb.ok && pb.slow.size() == 2u && range_is(pb.slow[0], 0u, 6u, 1) && range_is(pb.slow[1], 266u, 6u, 2) &&
              pb.windows.size() == 2u && sound(both, pb, 128u, 512u),
          "writers on both sides of the prompt rows: two slow ranges, each alone");
    Step piece;
    add_run(piece, 1, 6u, 900);
    add_run(piece, 4, 200u, 1800);
    add_run(piece, 6, 100u, 0);
    add_run(piece, 2, 6u, 700);
    const auto pc = plan_of(piece, 128u, 512u);
    check(pc.ok && pc.windows.size() == 2u && pc.slow.size() == 2u && range_is(pc.slow[0], 0u, 6u, 1) &&
              range_is(pc.slow[1], 206u, 106u, -1) && sound(piece, pc, 128u, 512u),
          "two prompts in one piece, the second under a tile: its rows and the writer after it in one slow range");
    Step many;
    for (int32_t c = 0; c < 23; ++c) add_run(many, c, 6u, 1000 + 50 * c);
    add_run(many, 23, 1910u, 0);
    const auto pm = plan_of(many, 256u, 2048u);
    check(pm.ok && pm.slow.size() == 1u && range_is(pm.slow[0], 0u, 138u, -1) && pm.windows.size() == 2u &&
              sound(many, pm, 256u, 2048u),
          "24 chats: 23 writers in one slow range, the prompt on two windows (more runs than windows)");
}

void test_merge_ranges() {
    const auto m = ks::merge_ranges({{20u, 5u, 3}, {0u, 6u, 1}, {6u, 4u, 1}, {25u, 1u, 4}, {40u, 0u, 2}});
    check(m.size() == 2u && range_is(m[0], 0u, 10u, 1) && range_is(m[1], 20u, 6u, -1),
          "merge: sorted, touching joined, one slot kept, two slots -1, empty dropped");
    const auto o = ks::merge_ranges({{0u, 256u, 7}, {128u, 256u, 7}});
    check(o.size() == 1u && range_is(o[0], 0u, 384u, 7), "merge: overlapping ranges of one slot");
}

void test_refusals() {
    Step small;
    add_run(small, 1, 6u, 10);
    add_run(small, 2, 6u, 20);
    check(!plan_of(small, 128u, 2048u).ok, "only short runs: nothing for the matrix, refused (today's slow score)");
    Step big;
    add_run(big, 1, 300u, 10);
    check(!plan_of(big, 128u, 256u).ok, "more real rows than the plan is refused");
    check(!plan_of(big, 0u, 2048u).ok, "a zero tile is refused");
    check(ks::run_windows(ks::RowRun{0u, 127u, 1}, 128u).empty(), "a run under one tile has no window");
    check(!ks::plan_windows(nullptr, 0u, nullptr, 0u, 300u, 128u, 512u).ok, "no slot table: refused");
}

// ---- host model of the index: score(r, j) = sum over heads of w[r][h] * relu(q[r][h] . k[slot][j]) ----

constexpr uint32_t kDim = 8u, kHeads = 8u, kRatio = 4u, kTopK = 16u;

float bf16(float x) {
    uint32_t u = 0u;
    std::memcpy(&u, &x, 4u);
    u += 0x7FFFu + ((u >> 16u) & 1u);
    u &= 0xFFFF0000u;
    std::memcpy(&x, &u, 4u);
    return x;
}

struct Model {
    uint32_t           s_act = 0u, world = 1u;
    std::vector<float> q, w, keys;  // q [rows][heads][dim], w [rows][heads], keys [slots][s_act][dim]
};

uint32_t g_seed = 12345u;
float rnd() {
    g_seed = g_seed * 1664525u + 1013904223u;
    return bf16(static_cast<float>(static_cast<int32_t>(g_seed >> 8u) % 2001 - 1000) / 1000.0f);
}

Model make_model(uint32_t rows, uint32_t slots, uint32_t s_act, uint32_t world) {
    Model m;
    m.s_act = s_act;
    m.world = world;
    m.q.resize(size_t(rows) * kHeads * kDim);
    m.w.resize(size_t(rows) * kHeads);
    m.keys.resize(size_t(slots) * s_act * kDim);
    for (float& v : m.q) v = rnd();
    for (float& v : m.w) v = rnd();
    for (float& v : m.keys) v = rnd();
    return m;
}

// One card's heads in FP32, rounded to BF16 (its plane), then the planes summed in rank order in FP32, one rounding.
float score(const Model& m, uint32_t r, int32_t slot, uint32_t j) {
    const uint32_t per = kHeads / m.world;
    float          sum = 0.0f;
    for (uint32_t c = 0u; c < m.world; ++c) {
        float plane = 0.0f;
        for (uint32_t h = c * per; h < (c + 1u) * per; ++h) {
            const float* qv = &m.q[(size_t(r) * kHeads + h) * kDim];
            const float* kv = &m.keys[(size_t(slot) * m.s_act + j) * kDim];
            float        d  = 0.0f;
            for (uint32_t i = 0u; i < kDim; ++i) d += qv[i] * kv[i];
            plane += m.w[size_t(r) * kHeads + h] * std::max(d, 0.0f);
        }
        sum += bf16(plane);
    }
    return bf16(sum);
}

uint32_t reach(int32_t pos, uint32_t s_act) {
    return pos < 0 ? 0u : std::min(s_act, (static_cast<uint32_t>(pos) + 1u) / kRatio);
}

using Scores = std::vector<float>;  // [rows][s_act]
const float kNegInf = -std::numeric_limits<float>::infinity();

// The slow score: every row with its own slot, keys past the row's reach masked.
void score_rows(const Model& m, const Step& s, uint32_t r0, uint32_t r1, Scores& out) {
    for (uint32_t r = r0; r < r1; ++r) {
        const uint32_t n = reach(s.pos[r], m.s_act);
        for (uint32_t j = 0u; j < m.s_act; ++j) {
            out[size_t(r) * m.s_act + j] = j < n ? score(m, r, s.slots[r], j) : kNegInf;
        }
    }
}

// A matrix launch: rows [r0, r0 + rows) all read with `slot`'s keys, tile by tile, keys past the tile's largest
// reach filled with -inf (as the chain's skip pass does), rows past the step's real rows not written.
void launch(const Model& m, const Step& s, const ks::RowWindow& win, uint32_t tile, Scores& out) {
    const uint32_t real = static_cast<uint32_t>(s.pos.size());
    for (uint32_t t0 = win.r0; t0 < win.r0 + win.rows; t0 += tile) {
        const uint32_t t1      = std::min(t0 + tile, real);
        uint32_t       t_reach = 0u;
        for (uint32_t r = t0; r < t1; ++r) t_reach = std::max(t_reach, reach(s.pos[r], m.s_act));
        for (uint32_t r = t0; r < t1; ++r) {
            float* row = &out[size_t(r) * m.s_act];
            for (uint32_t j = 0u; j < m.s_act; ++j) row[j] = j < t_reach ? score(m, r, win.slot, j) : kNegInf;
        }
    }
}

// Top k keys of a row among its own reach, largest score first, lower key first on a tie.
std::vector<uint32_t> picks(const Scores& sc, uint32_t s_act, uint32_t r, uint32_t n) {
    std::vector<uint32_t> idx(n);
    for (uint32_t j = 0u; j < n; ++j) idx[j] = j;
    const float* row = &sc[size_t(r) * s_act];
    const auto   by  = [row](uint32_t a, uint32_t b) { return row[a] > row[b] || (row[a] == row[b] && a < b); };
    const size_t k   = std::min<size_t>(kTopK, n);
    std::partial_sort(idx.begin(), idx.begin() + static_cast<std::ptrdiff_t>(k), idx.end(), by);
    idx.resize(k);
    return idx;
}

// Rows whose picks or in reach scores differ between the two score sets.
uint32_t rows_differing(const Scores& a, const Scores& b, const Step& s, uint32_t s_act) {
    uint32_t bad = 0u;
    for (uint32_t r = 0u; r < s.pos.size(); ++r) {
        const uint32_t n = reach(s.pos[r], s_act);
        if (n == 0u) continue;
        const bool same = std::memcmp(&a[size_t(r) * s_act], &b[size_t(r) * s_act], n * sizeof(float)) == 0;
        bad += (same && picks(a, s_act, r, n) == picks(b, s_act, r, n)) ? 0u : 1u;
    }
    return bad;
}

Scores run_plan(const Model& m, const Step& s, const std::vector<ks::RowWindow>& wins,
                const std::vector<ks::RowRun>& slow,
                uint32_t tile) {
    Scores out(s.pos.size() * m.s_act, std::numeric_limits<float>::quiet_NaN());
    for (const ks::RowWindow& w : wins) launch(m, s, w, tile, out);
    for (const ks::RowRun& r : slow) score_rows(m, s, r.r0, r.r0 + r.rows, out);
    return out;
}

// Writing chats (3 x 6 rows at deep positions), the end of one prompt and the start of the next, one more writer
// after them: 518 plan rows.
Step model_step() {
    Step s;
    add_run(s, 0, 6u, 1500);
    add_run(s, 1, 6u, 1300);
    add_run(s, 2, 6u, 900);
    add_run(s, 3, 200u, 600);
    add_run(s, 4, 294u, 0);
    add_run(s, 5, 6u, 1100);
    return s;
}

void test_picks_equal() {
    const Step     s    = model_step();
    const uint32_t tile = 128u, s_act = 384u, rows = static_cast<uint32_t>(s.pos.size());
    const auto     plan = plan_of(s, tile, rows);
    check(plan.ok && plan.slow.size() == 2u && range_is(plan.slow[0], 0u, 18u, -1) &&
              range_is(plan.slow[1], 512u, 6u, 5) && sound(s, plan, tile, rows),
          "model step plan ok and sound: writers before and after the prompts, each block alone");
    for (uint32_t world : {1u, 2u, 4u, 8u}) {
        const Model m = make_model(rows, 6u, s_act, world);
        Scores      ref(size_t(rows) * s_act);
        score_rows(m, s, 0u, rows, ref);
        const Scores split = run_plan(m, s, plan.windows, plan.slow, tile);
        std::printf("world %u: rows differing %u of %u\n", world, rows_differing(ref, split, s, s_act), rows);
        check(rows_differing(ref, split, s, s_act) == 0u, "split picks and scores equal to the slow score");
        std::vector<ks::RowWindow> rev(plan.windows.rbegin(), plan.windows.rend());
        check(rows_differing(ref, run_plan(m, s, rev, plan.slow, tile), s, s_act) == 0u,
              "any launch order gives the same picks");
    }
}

void test_controls_fail() {
    const Step     s    = model_step();
    const uint32_t tile = 128u, s_act = 384u, rows = static_cast<uint32_t>(s.pos.size());
    const Model    m    = make_model(rows, 6u, s_act, 4u);
    Scores         ref(size_t(rows) * s_act);
    score_rows(m, s, 0u, rows, ref);
    // Rounded up windows (whole tiles from each run's start) launched last run first: a spill stands.
    const std::vector<ks::RowWindow> spill = {{218u, 256u, 4}, {18u, 256u, 3}};
    check(rows_differing(ref, run_plan(m, s, spill, {{0u, 18u, -1}, {512u, 6u, 5}}, tile), s, s_act) > 0u,
          "control: a window past its run into the next slot changes picks");
    const auto plan  = plan_of(s, tile, rows);
    auto       wrong = plan.windows;
    if (!wrong.empty()) wrong[0].slot = 4;
    check(!wrong.empty() && rows_differing(ref, run_plan(m, s, wrong, plan.slow, tile), s, s_act) > 0u,
          "control: a window read with another slot's keys changes picks");
}

}  // namespace

int main() {
    test_shapes();
    test_short_runs_alone();
    test_merge_ranges();
    test_refusals();
    test_picks_equal();
    test_controls_fail();
    std::printf("core_run_windows: %d checks, %d failed\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
