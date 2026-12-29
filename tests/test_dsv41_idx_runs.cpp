// banz/core/key_search/idx_runs.hpp: a step's rows split into runs of one chat slot, the moved row addresses of a run, and the
// launch order (matrix runs first by row, then the slow score of the rest) that keeps the rows a 256 row matrix
// launch writes past its run from standing as the final scores of another run. Pure host code, not hooked.
#include "../engine/include/banz/core/key_search/idx_runs.hpp"

#include <cstdint>
#include <cstdio>
#include <vector>

namespace ir = banz::core::key_search::idx_runs;

namespace {

int g_checks = 0, g_fails = 0;
void check(bool ok, const char* what) {
    ++g_checks;
    if (ok) return;
    ++g_fails;
    std::printf("FAIL %s\n", what);
}

bool same_run(const ir::Run& r, uint32_t r0, uint32_t rows, int32_t slot) {
    return r.r0 == r0 && r.rows == rows && r.slot == slot;
}

void test_split() {
    const std::vector<int32_t> slots = {1, 2, 2, 3, 3, 3, 3, 7, 7, 7}, pos = {50, 9, 10, 0, 1, 2, 3, 70, 71, -1};
    const auto runs = ir::split_runs(slots.data(), slots.size(), pos.data(), pos.size(), 10u);
    check(runs.size() == 4u, "four runs (the padding row is in none)");
    check(runs.size() == 4u && same_run(runs[0], 0u, 1u, 1) && same_run(runs[1], 1u, 2u, 2) &&
              same_run(runs[2], 3u, 4u, 3) && same_run(runs[3], 7u, 2u, 7),
          "runs keep their first row, row count and slot");
    const auto cut = ir::split_runs(slots.data(), slots.size(), pos.data(), pos.size(), 5u);
    check(cut.size() == 3u && same_run(cut[2], 3u, 2u, 3), "only the first r_real rows");
    const std::vector<int32_t> again = {1, 1, 2, 1}, apos = {5, 6, 0, 7};
    check(ir::split_runs(again.data(), again.size(), apos.data(), apos.size(), 4u).size() == 3u,
          "a slot that comes back is a run of its own");
    const std::vector<int32_t> gap = {4, 4, 4}, gpos = {1, -1, 2};
    const auto g = ir::split_runs(gap.data(), gap.size(), gpos.data(), gpos.size(), 3u);
    check(g.size() == 2u && same_run(g[0], 0u, 1u, 4) && same_run(g[1], 2u, 1u, 4), "a padding row ends a run");
    check(ir::split_runs(nullptr, 0u, nullptr, 0u, 3u).empty(), "no slot table: no runs (the caller keeps today's way)");
}

void test_moved() {
    const ir::RowAddrs   base{0x1000u, 0x2000u, 0x3000u, 0x4000u, 0x5000u, 0x6000u};
    const ir::RowStrides st{512u, 64u, 4u, 128u, 4096u, 2u * 16384u};
    const ir::RowAddrs   m = ir::moved(base, st, 8u);
    check(m.q == 0x1000u + 8u * 512u && m.w == 0x2000u + 8u * 64u && m.positions == 0x3000u + 32u &&
              m.block_tables == 0x4000u + 8u * 128u && m.cand == 0x5000u + 8u * 4096u &&
              m.scores == 0x6000u + 8u * 2u * 16384u,
          "every per-row tensor moves by r0 rows of its own stride (scores r0 * s_act * 2)");
    const ir::RowAddrs z = ir::moved(base, st, 0u);
    check(z.q == base.q && z.scores == base.scores, "run 0 keeps the base addresses");
}

void test_plan() {
    // Decode rows first (1, 1 and 6 rows), then a 2,048 row prompt piece and a 100 row last piece.
    const std::vector<ir::Run> runs = {{0u, 1u, 1}, {1u, 1u, 2}, {2u, 6u, 3}, {8u, 2048u, 4}, {2056u, 100u, 5}};
    const auto l = ir::plan(runs, 256u, 2304u, 256u);
    check(l.size() == 5u && l[0].matrix && l[0].run.r0 == 8u && l[0].padded == 2048u, "the big piece is matrix, first");
    check(l.size() == 5u && !l[1].matrix && !l[4].matrix && l[4].run.r0 == 2056u, "the rest is slow score, after");
    check(ir::order_safe(l), "that order is safe");

    const std::vector<ir::Run> spill = {{0u, 2u, 1}, {2u, 300u, 4}, {302u, 40u, 5}};
    const auto s = ir::plan(spill, 256u, 1024u, 256u);
    check(s[0].matrix && s[0].padded == 512u && !s[1].matrix && !s[2].matrix,
          "300 rows round up to 512; the rows it writes past its run are slow scored after it");
    check(ir::order_safe(s), "spill into later slow rows is safe");

    const auto edge = ir::plan(spill, 256u, 400u, 256u);
    check(!edge[0].matrix && !edge[1].matrix && !edge[2].matrix,
          "refused when rounding up would write past the plan's rows: all slow");

    const std::vector<ir::Run> two = {{0u, 300u, 1}, {300u, 1000u, 2}};
    const auto t = ir::plan(two, 256u, 1536u, 256u);
    check(t[0].matrix && t[1].matrix && t[0].run.r0 == 0u && t[1].run.r0 == 300u && ir::order_safe(t),
          "two matrix runs go by row, so the second writes its rows after the first's spill");
}

void test_unsafe_orders() {
    const ir::Launch first{{0u, 300u, 1}, true, 512u}, second{{300u, 1000u, 2}, true, 1024u};
    check(!ir::order_safe({second, first}), "a matrix run whose spill covers a run launched before it is refused");
    const ir::Launch slow{{300u, 40u, 2}, false, 40u};
    check(!ir::order_safe({slow, first}), "slow rows scored before a matrix spill over them are refused");
    check(ir::order_safe({first, slow}), "slow after the spill is safe");
}

void test_off_by_default() {
    check(!ir::on(), "BANZ_DSV41_IDX_RUNS unset: off");
}

}  // namespace

int main() {
    test_split();
    test_moved();
    test_plan();
    test_unsafe_orders();
    test_off_by_default();
    std::printf("test_dsv41_idx_runs: %d checks, %d failed\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
