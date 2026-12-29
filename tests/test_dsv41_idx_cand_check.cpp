// banz/core/key_search/idx_cand_check.hpp: the byte check of the dense candidate scores against the TPC idx_score_bf16 fallback
// (BANZ_DSV41_IDX_CAND_DENSE_CHECK=1). The compare counts every value whose bits differ (+0 against -0 and NaN payloads
// too) and its distance in BF16 steps; the hook point tests read the sources: the dense path writes a scratch, not
// the layer's scores, and the session checks after the fallback launch.
#include "../engine/include/banz/core/key_search/idx_cand_check.hpp"

#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace cc = banz::core::key_search::cand_check;

namespace {

int g_checks = 0, g_fails = 0;
void check(bool ok, const char* what) {
    ++g_checks;
    if (ok) return;
    ++g_fails;
    std::printf("FAIL %s\n", what);
}

bool has_text(const std::vector<std::string>& lines, const char* part) {
    for (const auto& l : lines)
        if (l.find(part) != std::string::npos) return true;
    return false;
}

constexpr uint16_t kNegInf = 0xFF80u, kOne = 0x3F80u, kNegZero = 0x8000u, kNan = 0x7FC0u;

void test_compare() {
    std::vector<uint16_t> a = {kOne, 0x4000u, kNegInf, 0x0000u, kNan, 0xC040u}, b = a;
    cc::Diff d = cc::compare_bf16(a.data(), b.data(), a.size());
    check(d.values == 6u && d.differ == 0u && d.first < 0, "same bytes: nothing differs");
    b[1] = 0x4001u;
    d = cc::compare_bf16(a.data(), b.data(), a.size());
    check(d.differ == 1u && d.first == 1 && d.max_steps == 1u && d.one_step == 1u, "one BF16 step: found, distance 1");
    b = a;
    b[3] = kNegZero;
    d = cc::compare_bf16(a.data(), b.data(), a.size());
    check(d.differ == 1u && d.max_steps == 0u, "+0 against -0: the bits differ, distance 0");
    b = a;
    b[4] = 0x7FC1u;
    d = cc::compare_bf16(a.data(), b.data(), a.size());
    check(d.differ == 1u && d.first == 4, "another NaN payload differs");
    b = a;
    b[2] = 0xFF7Fu;
    b[5] = 0xC042u;
    d = cc::compare_bf16(a.data(), b.data(), a.size());
    check(d.differ == 2u && d.first == 2 && d.max_steps == 2u && d.one_step == 1u, "-inf against the largest finite (one step) and a two step pair");
    check(cc::compare_bf16(nullptr, b.data(), 6u).values == 0u, "null buffer: nothing compared");
}

void test_report() {
    cc::Diff d;
    d.values = 2048u * 16384u;
    const std::string same = cc::report(24, 7u, 18432, 16384u, 2048u, d);
    check(same.find("L24 step=7") != std::string::npos && same.find("0 of 33554432") != std::string::npos &&
              same.find("SAME") != std::string::npos,
          "report names the layer, the step, the count and SAME");
    d.differ = 3u;
    d.first  = 70000;
    d.real   = 995u;
    const std::string diff = cc::report(28, 7u, 18432, 16384u, 2048u, d);
    check(diff.find("DIFF") != std::string::npos && diff.find("first row 4 slot 4464") != std::string::npos &&
              diff.find("rows=2048 real=995: 3 of 33554432 read scores differ") != std::string::npos,
          "report gives the first difference as row and slot ([S, R], slots innermost: index = row * S + slot)");
}

// What idx_select_bf16 mode 0 reads of a row (kernels/src/banz_dsv41_idx_select_bf16.c:226-233).
void test_reach() {
    cc::Reach cand{1u, 1u, 2048u};
    check(cc::row_reach(18432, 16384u, cand) == 16384u && cc::row_reach(120024, 16384u, cand) == 16384u,
          "a last piece row past 16K reads all 16384 slots (8 x min(ceil(C / 8), mc))");
    check(cc::row_reach(7959, 16384u, cand) == 7960u && cc::row_reach(100, 16384u, cand) == 104u,
          "a short row reads up to its last block of 8");
    check(cc::row_reach(-1, 16384u, cand) == 0u, "a padding row reads nothing");
    check(cc::row_reach(20000, 16384u, cc::Reach{1u, 1u, 4096u}) == 0u, "a reach past S: the kernel picks nothing");
    check(cc::row_reach(99, 1024u, cc::Reach{2u, 0u, 0u}) == 50u, "no candidates: n = C = (pos + 1) / ratio");
    check(cc::row_k(18432, 512u, cand) == 512u && cc::row_k(100, 512u, cand) == 101u && cc::row_k(-1, 512u, cand) == 0u,
          "K = min(C, topk)");
}

// Only the scores select reads are compared: real rows, slots below the row's reach.
void test_read_compare() {
    const cc::Reach cand{1u, 1u, 2u};   // mc 2: a row reads at most 16 slots
    const uint32_t s = 128u, rows = 3u;
    std::vector<uint16_t> want(size_t(s) * rows, kOne), got = want;
    const std::vector<int32_t> pos = {9, 20000, -1};   // row 0 reads 16 (8 x ceil(10 / 8)), row 1 16, row 2 nothing
    got[2u * s + 0u] = 0x4000u;     // padding row: never read
    got[0u * s + 16u] = 0x4000u;    // row 0 past its reach
    got[1u * s + 100u] = 0x4000u;   // row 1 past mc x 8
    cc::Diff d = cc::compare_read(want.data(), got.data(), s, rows, pos.data(), cand);
    check(d.differ == 0u && d.values == 32u && d.real == 2u, "padding rows and slots past a row's reach are not read");
    got[1u * s + 15u] = 0x4000u;
    d = cc::compare_read(want.data(), got.data(), s, rows, pos.data(), cand);
    check(d.differ == 1u && d.first == int64_t(1u * s + 15u), "a read slot that differs is found at row * S + slot");
    d = cc::compare_read(want.data(), got.data(), s, rows, nullptr, cand);
    check(d.real == 3u && d.values == size_t(s) * rows && d.differ == 4u, "no positions: every row, every slot");
}

std::string read_source(const char* rel) {
    std::ifstream     src(std::string(BANZ_SOURCE_DIR) + "/" + rel);
    std::stringstream text;
    text << src.rdbuf();
    return text.str();
}

void test_hook_points() {
    const std::string idx = read_source("engine/include/banz/core/key_search/mme_indexer.hpp");
    const std::string ses = read_source("tools/banz_dsv41_session.hpp");
    const std::string lau = read_source("engine/include/banz/core/key_search/slot_launch.hpp");
    check(!idx.empty() && !ses.empty() && !lau.empty(), "sources are readable");
    const size_t run = idx.find("bool run_cand_dense(");
    const size_t end = run == std::string::npos ? run : idx.find("\n    }\n", run);
    const std::string body = end == std::string::npos ? std::string() : idx.substr(run, end - run);
    const size_t branch = body.find("if (cand_check::on()) {");
    const size_t branch_end = branch == std::string::npos ? branch : body.find("\n        }\n", branch);
    const std::string check_mode =
        branch_end == std::string::npos ? std::string() : body.substr(branch, branch_end - branch);
    check(check_mode.find("return run_cand_check(") != std::string::npos &&
              idx.find("cand_gather_op(lp, s_d, eff_s_act, check_hbm.dev_va)") != std::string::npos,
          "in check mode the dense path writes its own scratch, never the layer's scores");
    check(lau.find(": dev.launch_prepared_sync(pl, nullptr, err, pl.code_hash)) && checked(op, ask, err);") != std::string::npos &&
              lau.find("return r.mme_indexer.finish_cand_check(") != std::string::npos,
          "the session checks right after the prepared fallback launch");
    check(lau.find("return r.card.dev().launch_tpc_sync(params, nullptr, err) && checked(op, ask, err);") != std::string::npos,
          "the plain fallback launch (no prepared slot) checks too");
    check(lau.find("r.mme_indexer.drop_cand_check(op.layer_idx, r.rank,") != std::string::npos,
          "a layer the other matrix index path takes is said as not compared");
    check(ses.find("r.mme_indexer.end_cand_check_step(r.rank);") != std::string::npos,
          "the end of a step says an entry still waiting");
    check(body.find("check_track.refuse(") != std::string::npos,
          "a refused dense path is said as not compared in check mode");
    check(idx.find("check_track.arm(") != std::string::npos && idx.find("check_pending") == std::string::npos,
          "every waiting entry goes through the tracker (a replaced one is said)");
}

void test_tracker() {
    cc::Tracker t;
    cc::Pending a;
    a.lid   = 24;
    a.s_act = 18432u;
    check(t.arm(a).empty() && t.waiting(24) && !t.waiting(28), "first entry waits, nothing said");
    cc::Pending b = a;
    b.lid = 28;
    const std::string replaced = t.arm(b);
    check(replaced.find("L24 step=0 s_act=18432: not compared (replaced by L28)") != std::string::npos,
          "an entry replaced before its fallback is said");
    check(t.waiting(28) && t.take().lid == 28 && !t.waiting(28), "take hands over the entry and clears it");
    check(t.drop(28, "x").empty(), "nothing waiting: drop says nothing");
    t.arm(a);
    check(t.drop(28, "x").empty() && t.waiting(24), "drop of another layer leaves the entry");
    check(t.drop(24, "the mme_idx path took the layer").find("L24 step=0") != std::string::npos && !t.waiting(24),
          "drop of the waiting layer says it");
    t.arm(a);
    check(t.end_step().find("not compared (the step ended before its fallback)") != std::string::npos &&
              t.step() == 1u && !t.waiting(24),
          "the end of a step says an entry still waiting and counts the step");
    check(t.end_step().empty() && t.step() == 2u, "a step with nothing waiting says nothing");
    check(t.arm(a).empty() && t.take().step == 2u, "an entry carries the step it ran in");
    check(cc::not_compared(32, 5u, 20480u, "block tables differ across rows") ==
              "[CAND_CHECK] L32 step=5 s_act=20480: not compared (block tables differ across rows)",
          "the not compared line");
}

// Scores [S, R] as the kernels store them (dim 0, the slot, innermost): col[r][s] lands at r * S + s.
std::vector<uint16_t> layout(const std::vector<std::vector<uint16_t>>& col) {
    const size_t rows = col.size(), s = col[0].size();
    std::vector<uint16_t> out(rows * s);
    for (size_t r = 0; r < rows; ++r)
        for (size_t i = 0; i < s; ++i) out[r * s + i] = col[r][i];
    return out;
}

constexpr uint16_t k5 = 0x40A0u, k4 = 0x4080u, k4up = 0x4081u, k3 = 0x4040u, k1 = 0x3F80u;

void test_top_k() {
    // Order of banz_dsv41_idx_select_bf16 mode 0: NaN above +inf, value descending, -0 equal to +0, lowest slot first.
    const std::vector<uint16_t> s = layout({{k4, k5, k4, k1, kNegInf}});
    const std::vector<uint32_t> two = cc::top_k(s.data(), 5u, 1u, 0u, 2u);
    check(two == std::vector<uint32_t>({0u, 1u}), "top 2: the larger value, then the lower slot of a tie");
    const std::vector<uint16_t> z = layout({{0x0000u, kNegZero, kNan, k1}});
    check(cc::top_k(z.data(), 4u, 1u, 0u, 2u) == std::vector<uint32_t>({2u, 3u}), "NaN ranks above every value");
    check(cc::top_k(z.data(), 4u, 1u, 0u, 3u) == std::vector<uint32_t>({0u, 2u, 3u}),
          "+0 and -0 are equal: the lower slot wins");
    check(cc::valid_slots(s.data(), 5u, 1u, 0u) == 4u, "valid slots: all but -inf");
}

void test_picks() {
    // Two rows, three picks wanted, five slots each; row 1 is the same in both.
    const auto today = layout({{k5, k4, k4, k3, kNegInf}, {k1, k3, k4, k5, kNegInf}});
    cc::PickReport same = cc::compare_picks(today.data(), today.data(), 5u, 2u, nullptr, 3u);
    check(same.rows == 2u && same.rows_differ == 0u && same.picks_differ == 0u, "same scores: picks agree");
    check(cc::picks_report(24, 3u, same).find("AGREE") != std::string::npos, "agreeing layer says AGREE");

    // Row 0: slot 2 (4.0, a pick in today's search) falls to 3.0 in the dense one; slot 3 (3.0) moves up to 4.0.
    const auto dense = layout({{k5, k4, k3, k4, kNegInf}, {k1, k3, k4, k5, kNegInf}});
    cc::PickReport lost = cc::compare_picks(today.data(), dense.data(), 5u, 2u, nullptr, 3u);
    check(lost.rows_differ == 1u && lost.picks_differ == 2u && lost.diffs.size() == 2u, "one row, two picks differ");
    const cc::PickDiff& a = lost.diffs[0];
    check(a.row == 0u && a.slot == 2u && a.in_today && a.today == k4 && a.dense == k3 && a.gap == 64u && !a.tie,
          "slot 2: picked today only, 64 BF16 steps apart, not a tie (its dense score is below the dense cut)");
    check(lost.diffs[1].slot == 3u && !lost.diffs[1].in_today && lost.max_gap == 64u, "slot 3: picked dense only");
    const std::string sum = cc::picks_report(28, 3u, lost);
    check(sum.find("[CAND_PICKS] L28 step=3") != std::string::npos && sum.find("1 of 2 rows") != std::string::npos &&
              sum.find("LOSES") != std::string::npos,
          "losing layer: rows counted, LOSES");
    const std::string line = cc::pick_line(28, 3u, a);
    check(line.find("row 0 slot 2 today-only today=0x4080 dense=0x4040 cut today=0x4080 dense=0x4080 gap=64 tie=0") !=
              std::string::npos,
          "pick line: row, slot, side, both scores, both cuts, gap, tie");

    // Ties: today row [4, 5, 4, 1] picks slots 1, 0 (slot 0 wins the tie at 4); dense [4, 5, 4up, 1] picks 1, 2.
    const auto t_today = layout({{k4, k5, k4, k1}}), t_dense = layout({{k4, k5, k4up, k1}});
    cc::PickReport moved = cc::compare_picks(t_today.data(), t_dense.data(), 4u, 1u, nullptr, 2u);
    check(moved.picks_differ == 2u && !moved.diffs[0].tie && !moved.diffs[1].tie,
          "a tie broken by a one step change is a real difference (the dense value is not the today cut)");
    const auto e_today = layout({{k4, k5, k4, k1}}), e_dense = layout({{k4, k5, k4, k1}});
    check(cc::compare_picks(e_today.data(), e_dense.data(), 4u, 1u, nullptr, 2u).picks_differ == 0u,
          "equal ties: the same lowest slot rule picks the same slot");
    cc::PickDiff tie_pick{};
    tie_pick.in_today = true;
    tie_pick.today = tie_pick.cut_today = k4;
    tie_pick.dense = tie_pick.cut_dense = k4;
    check(cc::is_tie(tie_pick), "a pick at the cut value in both searches is a tie");

    // Padding rows (position -1) are untouched by both kernels: their bytes are not compared.
    const auto p_today = layout({{k5, k4, k3}, {k1, k3, k4}}), p_dense = layout({{k5, k4, k3}, {k4, k3, k1}});
    const std::vector<int32_t> pos = {2, -1};
    cc::PickReport pad = cc::compare_picks(p_today.data(), p_dense.data(), 3u, 2u, pos.data(), 1u);
    check(pad.rows == 1u && pad.rows_differ == 0u, "a padding row is skipped");

    // Slots past a row's reach are never read by select: a difference there is no pick and goes to no dump.
    const auto r_today = layout({{k3, k1, k1, k1, k5, k5}}), r_dense = layout({{k3, k1, k1, k1, k1, k1}});
    const std::vector<int32_t> short_pos = {3};   // no candidates: n = C = 4
    cc::PickReport bound = cc::compare_picks(r_today.data(), r_dense.data(), 6u, 1u, short_pos.data(), 1u);
    check(bound.rows == 1u && bound.rows_differ == 0u && bound.diffs.empty(), "slots past the reach are not picked");

    // A slot -inf in one search only: the rows' valid counts differ (a mask or window rule), counted apart.
    const auto m_today = layout({{k5, k4, k3, k1}}), m_dense = layout({{k5, k4, kNegInf, k1}});
    cc::PickReport mask = cc::compare_picks(m_today.data(), m_dense.data(), 4u, 1u, nullptr, 8u);
    check(mask.rows_valid_differ == 1u && cc::picks_report(32, 0u, mask).find("valid slots differ in 1") !=
                                              std::string::npos,
          "valid slot counts that differ are counted and said");
}

void test_pick_hook() {
    const std::string idx = read_source("engine/include/banz/core/key_search/mme_indexer.hpp");
    const size_t fin = idx.find("bool finish_cand_check(");
    const size_t end = fin == std::string::npos ? fin : idx.find("\n    }\n", fin);
    const std::string body = end == std::string::npos ? std::string() : idx.substr(fin, end - fin);
    const size_t say = idx.find("static bool say_picks(");
    const size_t say_end = say == std::string::npos ? say : idx.find("\n    }\n", say);
    const std::string picks = say_end == std::string::npos ? std::string() : idx.substr(say, say_end - say);
    check(body.find("cand_check::layer_lines(") != std::string::npos && picks.empty(),
          "the picks are compared after the fallback whenever a score differs (layer_lines)");
    check(body.find("p.positions_va") != std::string::npos && idx.find("lp.positions_t.base_addr_high") != std::string::npos,
          "padding rows come from the layer's positions");
    check(idx.find("cand_check::dump_picks(") != std::string::npos, "every differing pick goes to the dump file");
    // The select launch's reach: mc is the candidate tensor's MC, which the binder sizes from the same
    // OpIndexerPayload::cand it passes as the select's mc (addons/dsv41/src/tpc_arg_bind_dsv41_indexer.cpp cand_view and
    // rule_idx_select).
    check(idx.find("cand_check::Reach{lp.ratio, lp.use_cand, lp.cand_t.dim_0_size}") != std::string::npos &&
              body.find("p.reach") != std::string::npos,
          "the compare bounds each row by the select launch's reach (ratio, use_cand, mc)");
}

// Review round 1, item 1: every rank reports; a difference planted on rank 2 of 4 is said by rank 2.
void test_every_rank() {
    check(cc::rank_line("[CAND_CHECK] L28 step=3 s_act=20480: x", 2u) == "[CAND_CHECK] r2 L28 step=3 s_act=20480: x" &&
              cc::rank_line("[CAND_PICKS] L28 step=3: y", 0u) == "[CAND_PICKS] r0 L28 step=3: y" &&
              cc::rank_line("", 1u).empty(),
          "every line names its rank");
    const auto same = layout({{k5, k4, k4, k3, kNegInf}, {k1, k3, k4, k5, kNegInf}});
    const auto moved = layout({{k5, k4, k3, k4, kNegInf}, {k1, k3, k4, k5, kNegInf}});
    const std::vector<int32_t> pos = {4, 4};   // no candidates: each row reads its 5 slots
    std::vector<std::string> said;
    for (uint32_t rank = 0u; rank < 4u; ++rank) {
        const auto& dense = rank == 2u ? moved : same;
        // layer_lines leaves the rank out; say_check puts it in once.
        for (const std::string& l : cc::layer_lines(28, 3u, 5u, 5u, 2u, same.data(), dense.data(), pos.data(), cc::Reach{}, 3u)) {
            check(l.rfind("[CAND_CHECK] L", 0) == 0u || l.rfind("[CAND_PICKS] L", 0) == 0u, "layer_lines has no rank tag");
            said.push_back(cc::rank_line(l, rank));
        }
    }
    check(!has_text(said, "r2 r2") && !has_text(said, "r0 r0"), "one rank tag a line");
    auto has = [&](const char* part) {
        for (const auto& l : said)
            if (l.find(part) != std::string::npos) return true;
        return false;
    };
    check(has("[CAND_CHECK] r0 L28 step=3") && has("[CAND_CHECK] r1 L28") && has("[CAND_CHECK] r3 L28"),
          "ranks 0, 1 and 3 each say their layer");
    check(has("[CAND_CHECK] r2 L28 step=3") && has("[CAND_PICKS] r2 L28 step=3") && has("LOSES") &&
              has("[CAND_PICKS] r2 L28 step=3 row 0 slot 2 today-only"),
          "rank 2 says its difference, its picks and LOSES");
    check(!has("[CAND_PICKS] r0") && !has("[CAND_PICKS] r1") && !has("[CAND_PICKS] r3"), "equal ranks say no picks");
    const std::string idx = read_source("engine/include/banz/core/key_search/mme_indexer.hpp");
    const size_t say = idx.find("static void say_check(");
    const std::string body = say == std::string::npos ? std::string() : idx.substr(say, idx.find("\n    }\n", say) - say);
    check(!body.empty() && body.find("rank == 0u") == std::string::npos && body.find("cand_check::rank_line(") != std::string::npos,
          "say_check prints from every rank with its rank");
    const size_t fin = idx.find("bool finish_cand_check(");
    const std::string f = fin == std::string::npos ? std::string() : idx.substr(fin, idx.find("\n    }\n", fin) - fin);
    check(f.find("cand_check::layer_lines(") != std::string::npos && f.find("rank == 0u") == std::string::npos,
          "finish_cand_check says the lines of every rank");
}

// Item 2: the select order is fixed, so equal scores give equal picks; a tie-only difference still LOSES.
void test_ties_lose() {
    cc::PickReport tie_only{};
    tie_only.rows = 4u, tie_only.rows_differ = 1u, tie_only.rows_ties_only = 1u, tie_only.picks_differ = 2u;
    const std::string sum = cc::picks_report(28, 3u, tie_only);
    check(sum.find("LOSES") != std::string::npos && sum.find("TIES") == std::string::npos &&
              sum.find("1 rows ties only") != std::string::npos,
          "a tie-only difference says LOSES and keeps the tie count");
}

// Item 3: a fallback past 16K of a checked layer with no entry is said as not compared. "Past 16K" is a position
// fact (pos + 1 > 16384, where candidate lists start to differ), not s_act: 8 x mc caps s_act at 16384.
void test_missing() {
    const std::vector<int32_t> short_rows = {-1, 16000, 16383}, long_rows = {16383, 16384, -1};
    check(!cc::past_16k(short_rows.data(), short_rows.size()) && cc::past_16k(long_rows.data(), long_rows.size()) &&
              !cc::past_16k(nullptr, 3u),
          "past 16K: some row's position + 1 above 16,384");
    cc::Tracker t;
    check(t.missing(24, 16384u, true).empty(), "a layer never checked says nothing");
    cc::Pending a;
    a.lid = 24, a.s_act = 16384u;
    t.arm(a);
    t.take();
    check(t.missing(24, 16384u, true) ==
              "[CAND_CHECK] L24 step=0 s_act=16384: not compared (the fallback ran with no dense entry)",
          "a checked layer whose fallback runs past 16K at the capped s_act of 16,384 with no entry is said");
    check(t.missing(24, 16384u, false).empty(), "not past 16K (or no matrix indexer for the bucket): nothing expected");
    t.seen(28);
    check(!t.missing(28, 16384u, true).empty(), "a seen layer counts as checked");
    check(t.refuse(32, 16384u, "block tables differ across rows").find("L32 step=0") != std::string::npos &&
              t.missing(32, 16384u, true).empty() && !t.missing(32, 16384u, true).empty(),
          "a refused layer's own fallback is said once (by the refusal); a second one is missing");
    const std::string idx = read_source("engine/include/banz/core/key_search/mme_indexer.hpp");
    const std::string ses = read_source("engine/include/banz/core/key_search/slot_launch.hpp");
    const size_t fin = idx.find("bool finish_cand_check(");
    const std::string f = fin == std::string::npos ? std::string() : idx.substr(fin, idx.find("\n    }\n", fin) - fin);
    check(f.find("check_track.missing(lid, s_act, past)") != std::string::npos, "finish_cand_check says a missing entry");
    check(idx.find("say_check(check_track.refuse(lid, eff_s_act, why), rank);") != std::string::npos,
          "a refused dense path goes through the tracker (the layer counts as checked)");
    size_t calls = 0u;
    const char* call = "checked(op, ask, err)";
    for (size_t at = ses.find(call); at != std::string::npos; at = ses.find(call, at + 1u)) ++calls;
    check(calls == 3u, "every fallback launch hands its s_act and whether it is past 16K to the check");
    check(ses.find("const bool past = ask.mmi != nullptr && ask.mmi->covers_layer(op.layer_idx) &&") != std::string::npos &&
              ses.find("cand_check::past_16k(ask.mmi_rows.positions, ask.mmi_rows.positions_n);") != std::string::npos,
          "past 16K only where the matrix indexer covers the layer (its bucket), from the step's positions");
}

// Item 4: the read waits for the fallback on every launch kind (all go to the compute stream wait_chain waits on).
void test_read_waits() {
    const std::string idx = read_source("engine/include/banz/core/key_search/mme_indexer.hpp");
    const size_t fin = idx.find("bool finish_cand_check(");
    const std::string f = fin == std::string::npos ? std::string() : idx.substr(fin, idx.find("\n    }\n", fin) - fin);
    const size_t wait = f.find("dev.wait_chain(err, 5000.0)"), read = f.find("read_bf16(dev, p.scores_va");
    check(wait != std::string::npos && read != std::string::npos && wait < read, "wait_chain comes before the read");
    const std::string hw = read_source("engine/src/hw_direct_scal.cpp");
    auto fn = [&](const char* head) {
        const size_t at = hw.find(head);
        return at == std::string::npos ? std::string() : hw.substr(at, hw.find("\n}\n", at) - at);
    };
    const std::string async = fn("bool DirectScalCard::launch_prepared_async(");
    check(async.find("submit_stream_ccb(compute_,") != std::string::npos &&
              async.find("async_chain_target_ = target;") != std::string::npos,
          "the async fallback goes to compute_ and records its target");
    const std::string temp = fn("bool DirectScalCard::launch_temp_chain_async(");
    check(temp.find("temp_ecb_ring_.commit(") != std::string::npos, "the temp chain fallback is in the ring wait_chain reads");
    const std::string w = fn("bool DirectScalCard::wait_chain(");
    check(w.find("temp_ecb_ring_.max_target()") != std::string::npos && w.find("async_chain_target_") != std::string::npos &&
              w.find("wait_compute_cg(target") != std::string::npos,
          "wait_chain waits for the later of both on compute_");
    for (const char* sync : {"bool DirectScalCard::launch_prepared_sync(", "bool DirectScalCard::launch_tpc_sync("})
        check(fn(sync).find("wait_compute_cg(target") != std::string::npos, "a sync fallback has ended when it returns");
}

void test_prebuild_hook() {
    const std::string idx = read_source("engine/include/banz/core/key_search/mme_indexer.hpp");
    const std::string ses = read_source("tools/banz_dsv41_session.hpp");
    check(idx.find("void say_prebuild(uint32_t rank)") != std::string::npos &&
              idx.find("prebuilt.step_line(rank)") != std::string::npos,
          "the indexer says its prebuild counters through step_line");
    const size_t end = ses.find("r.mme_indexer.end_cand_check_step(r.rank);");
    check(end != std::string::npos && ses.find("r.mme_indexer.say_prebuild(r.rank);", end) - end < 200u,
          "every step end says the prebuild counters");
}

}  // namespace

int main() {
    test_prebuild_hook();
    test_every_rank();
    test_ties_lose();
    test_missing();
    test_read_waits();
    test_reach();
    test_read_compare();
    test_top_k();
    test_picks();
    test_pick_hook();
    test_compare();
    test_report();
    test_tracker();
    test_hook_points();
    std::printf("test_dsv41_idx_cand_check: %d checks, %d failed\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
