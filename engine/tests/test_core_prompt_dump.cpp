// CTest test_core_prompt_dump: the core prompt dump (banz/core/prompt_dump.hpp): the switch and its row floor, the latch
// (a prompt's last piece only, never a draft rollback, at most three a worker, workers apart), the piece end dump
// (BANZ_CORE_PROMPT_DUMP_AT), runs of back to back rows (a gap or an
// unplaced row starts a run), the part files (written byte for byte, a folder that is missing says so), which rows
// give an answer, and the store of the drafter's input rows.
#include "banz/core/prompt_dump.hpp"

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace {

int g_checks = 0, g_failures = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (ok) return;
    ++g_failures;
    std::printf("FAIL: %s\n", what.c_str());
}

namespace core = banz::core;

void test_config() {
    check(!core::parse_prompt_dump(nullptr, nullptr).on() && !core::parse_prompt_dump("", "5").on(), "unset or empty: off");
    const core::PromptDumpConfig c = core::parse_prompt_dump("/tmp/x", nullptr);
    check(c.on() && c.dir == "/tmp/x" && c.min_rows == 8192u && c.max_prompts == 4u, "a folder: on, floor 8192, 4 prompts");
    check(core::parse_prompt_dump("d", "4096").min_rows == 4096u, "a floor it reads");
    check(core::parse_prompt_dump("d", "12x").min_rows == 8192u && core::parse_prompt_dump("d", "0").min_rows == 8192u,
          "an unreadable or zero floor keeps 8192");
    check(c.at_rows == 0u && c.max_pieces == 6u, "no piece end by default, 6 piece dumps a worker");
    check(core::parse_prompt_dump("d", nullptr, "8192").at_rows == 8192u, "a piece end it reads");
    check(core::parse_prompt_dump("d", nullptr, "8k").at_rows == 0u && core::parse_prompt_dump("d", nullptr, "").at_rows == 0u,
          "an unreadable or empty piece end: off");
}

void test_latch() {
    core::PromptDumpConfig c = core::parse_prompt_dump("d", "8192");
    c.max_prompts            = 3u;
    core::PromptDumpLatch l;
    check(l.take(0u, 3u, 100u, true, c) == -1, "a prompt under the floor: no dump");
    check(l.take(0u, 3u, 14000u, true, c) == 0, "a long prompt's last piece: prompt 0");
    check(l.take(0u, 3u, 14001u, false, c) == -1 && l.take(0u, 3u, 14005u, false, c) == -1, "its answer steps: no dump");
    check(l.take(1u, 3u, 14000u, true, c) == 0, "another worker counts its own");
    check(l.take(0u, 3u, 14000u, true, c) == 1, "the same prompt again in the slot (a new chat): prompt 1");
    check(l.take(0u, 4u, 9000u, false, c) == 2 && l.take(0u, 5u, 20000u, true, c) == -1,
          "at most max_prompts a worker (a slot's first answer row counts)");
    check(l.take(0u, 4u, 9100u, false, c) == -1, "a jump forward past the answer window is a new prompt, here over the cap");
}

// cmp1b (12-24 3:3x PM): read 1 ended at 13975, its answer steps verified drafts and went back (ends 13977, 13988), and
// the old latch took both as new prompts, so read 2 of the same prompt (end 13975 again) was never dumped.
void test_latch_rollback() {
    core::PromptDumpConfig c = core::parse_prompt_dump("d", "8192");
    core::PromptDumpLatch  l;
    check(l.take(0u, 0u, 13975u, true, c) == 0, "read 1's last piece: prompt 0");
    bool none = true;
    for (uint32_t e = 13976u; e <= 13979u; ++e) none = none && l.take(0u, 0u, e, false, c) == -1;
    check(none, "a verify step's rows (answer rows only): no dump");
    check(l.take(0u, 0u, 13977u, false, c) == -1, "a draft rollback (an end at or below the last, no prompt rows): no dump");
    check(l.take(0u, 0u, 13988u, false, c) == -1, "the next answer steps: no dump");
    check(l.take(0u, 0u, 13975u, true, c) == 1, "read 2 of the same prompt in the same slot: prompt 1");
}

void test_piece() {
    core::PromptDumpConfig c = core::parse_prompt_dump("d", "8192", "8192");
    c.max_pieces             = 2u;
    core::PromptDumpLatch l;
    check(l.take_piece(0u, 8192u, false, c) == core::kPromptDumpPieceBase, "a piece ending at 8192 rows: piece 100");
    check(l.take_piece(0u, 8192u, true, c) == -1, "a row asking an answer ends no piece");
    check(l.take_piece(0u, 6144u, false, c) == -1, "a piece ending elsewhere: no dump");
    check(l.take_piece(1u, 8192u, false, c) == core::kPromptDumpPieceBase, "another worker counts its own");
    check(l.take_piece(0u, 8192u, false, c) == core::kPromptDumpPieceBase + 1 && l.take_piece(0u, 8192u, false, c) == -1,
          "at most max_pieces a worker");
    check(l.take(0u, 0u, 13975u, true, c) == 0, "piece dumps leave the prompt count alone");
    core::PromptDumpLatch off;
    check(off.take_piece(0u, 8192u, false, core::parse_prompt_dump("d", "8192")) == -1, "no piece end set: off");
}

void test_runs() {
    const std::vector<uint64_t> vas = {1000u, 1010u, 1020u, 2000u, 0u, 0u, 2010u, 2020u};
    const auto                  r   = core::contiguous_runs(vas, 10u);
    const std::vector<std::pair<size_t, size_t>> want = {{0u, 3u}, {3u, 1u}, {4u, 1u}, {5u, 1u}, {6u, 2u}};
    check(r == want, "back to back rows join, a gap or an unplaced row starts a run");
    check(core::contiguous_runs({}, 10u).empty(), "no rows, no runs");
}

void test_files(const std::string& tmp) {
    const std::string           path = core::prompt_dump_path(tmp, 1, 2u, "L0_comp");
    const std::vector<uint8_t>  data = {1u, 2u, 3u, 250u};
    std::string                 err;
    check(path == tmp + "/p1_w2_L0_comp.bin", "the part's file name");
    check(core::write_dump_part(path, data.data(), data.size(), &err), "a part is written: " + err);
    std::ifstream              f(path, std::ios::binary);
    const std::vector<uint8_t> back((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    check(back == data, "byte for byte");
    std::remove(path.c_str());
    check(!core::write_dump_part(tmp + "/no_such_folder/x.bin", data.data(), data.size(), &err) &&
              err.find("cannot open") != std::string::npos,
          "a missing folder says so");
}

void test_answer_row() {
    check(core::answer_row(false, true, false) && core::answer_row(false, false, true) &&
              core::answer_row(true, false, false),
          "a row asking for greedy, top k or logits gives an answer (cmp1: live rows ask greedy only)");
    check(!core::answer_row(false, false, false), "a row asking nothing gives none");
}

void test_row_store() {
    core::RowStore s(4u);
    const std::vector<uint16_t> a = {1u, 2u}, b = {3u, 4u}, c = {5u, 6u};
    s.put(0u, 2u, 10, a);
    s.put(0u, 2u, 11, b);
    s.put(0u, 2u, 11, c);  // a later write of the same position wins
    s.put(1u, 2u, 10, a);
    s.put(0u, 2u, 20, a);  // an answer step after the prompt
    const core::RowStore::Taken got = s.take(0u, 2u, 0, 12);
    check(got.positions == std::vector<int32_t>{10, 11} && got.rows == std::vector<uint16_t>{1u, 2u, 5u, 6u},
          "rows of the slot in [from, to), position order");
    check(s.take(0u, 2u, 0, 12).positions.empty() && !s.take(1u, 2u, 0, 12).positions.empty(),
          "take empties the worker's slot, other workers keep theirs");
    core::RowStore small(2u);
    for (int32_t p = 0; p < 5; ++p) small.put(0u, 0u, p, a);
    check(small.take(0u, 0u, 0, 5).positions == std::vector<int32_t>{3, 4}, "the store keeps the newest positions only");
}

}  // namespace

int main() {
    test_config();
    test_latch();
    test_latch_rollback();
    test_piece();
    test_runs();
    test_answer_row();
    test_row_store();
    test_files(".");  // the working folder (the build folder under ctest)
    std::printf("test_core_prompt_dump: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
