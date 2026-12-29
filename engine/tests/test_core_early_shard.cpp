// Core early shard list read (engine/include/banz/core/key_search/early_shard.hpp). With the tile plan built in
// shards over the ranks, each rank reads only its own rows of a key index layer's list; BANZ_CORE_EARLY_SHARD_LIST=1
// (off by default) emits those rows first, in their own launch, and lets the builder read them at that launch's target
// while the card still emits the other rows, so the read, the build and the shared wait leave the cards' idle path.
// Checks: the own first parts cover every row exactly once, own rows first, and refuse a split that saves nothing;
// a part launch keeps every field of its base but the row offset, row count and row box, and refuses any base that
// is not one member a row from row 0; the step note gives its rows only in the step it was taken; the builder's wait
// target is the early one only when it is set, not later than the full one and covers the rows it reads; only "1"
// turns the switch on; the tally counts early and full waits; the trace form cuts only prompt steps, cuts the emit
// own rows first or keeps it whole (no note, nothing to cut, a refused base) and keys each launch by all its words;
// the hook files call the core functions (file paths are
// the arguments, so a move of a file moves only the CMake line).
// Usage: test_core_early_shard <attention file> <key index file> <session file>
#include "banz/core/key_search/early_shard.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

namespace ks = banz::core::key_search;

int g_checks = 0;
int g_failures = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (ok) return;
    ++g_failures;
    std::printf("FAIL %s\n", what.c_str());
}

// The fields of a TPC launch the part launch touches, as the engine's launch parameters hold them.
struct FakeTensor {
    uint32_t base_low = 0x1000u;
    uint32_t dim_1 = 2048u;
};

struct FakeLaunch {
    uint64_t kernel_text_hbm_va = 0x1234ULL;
    uint64_t code_hash = 0x99ULL;
    bool small_vlm = false;
    std::vector<FakeTensor> tensors{FakeTensor{}, FakeTensor{0x2000u, 2048u}};
    std::vector<uint32_t> srfs{0u, 4u, 1u, 128u, 0u};
    uint32_t base_cord[5] = {0, 0, 0, 0, 0};
    uint32_t grid_size[5] = {1, 2048, 1, 1, 1};
    uint32_t box_size[5] = {1, 86, 1, 1, 1};
};

// How many times each row is covered by the parts, and whether the own rows come first.
bool covers_once(const ks::RowParts& p, uint32_t rows, ks::RowSpan own) {
    std::vector<uint32_t> seen(rows, 0u);
    for (uint32_t i = 0u; i < p.count; ++i) {
        for (uint32_t r = p.part[i].r0; r < p.part[i].r1 && r < rows; ++r) ++seen[r];
    }
    for (uint32_t r = 0u; r < rows; ++r) {
        if (seen[r] != 1u) return false;
    }
    return p.count > 0u && p.part[0].r0 == own.r0 && p.part[0].r1 == own.r1;
}

void check_parts() {
    const uint32_t rows = 2048u;
    for (uint32_t r0 = 0u; r0 < rows; r0 += 128u) {
        for (uint32_t r1 = r0 + 128u; r1 <= rows; r1 += 128u) {
            const ks::RowSpan own{r0, r1};
            const ks::RowParts p = ks::own_first_parts(rows, own);
            if (r0 == 0u && r1 == rows) {
                check(p.count == 0u, "own span of every row: no split");
                continue;
            }
            check(covers_once(p, rows, own), "parts cover rows once, own first, own " + std::to_string(r0) + ".." +
                                                 std::to_string(r1));
            check(p.count == (r0 > 0u ? 2u : 1u) + (r1 < rows ? 1u : 0u), "part count: own, before, after");
        }
    }
    check(ks::own_first_parts(rows, ks::RowSpan{0u, 0u}).count == 0u, "empty own span: no split");
    check(ks::own_first_parts(rows, ks::RowSpan{512u, 256u}).count == 0u, "reversed own span: no split");
    check(ks::own_first_parts(rows, ks::RowSpan{1024u, 4096u}).count == 0u, "own span past the rows: no split");
    check(ks::own_first_parts(0u, ks::RowSpan{0u, 1u}).count == 0u, "no rows: no split");
    const ks::RowParts mid = ks::own_first_parts(rows, ks::RowSpan{512u, 1024u});
    check(mid.count == 3u && mid.part[1].r0 == 0u && mid.part[1].r1 == 512u && mid.part[2].r0 == 1024u &&
              mid.part[2].r1 == rows,
          "middle shard: before, then after");
}

void check_part_launch() {
    const FakeLaunch base;
    FakeLaunch out;
    check(ks::row_part_launch(base, 2048u, ks::RowSpan{512u, 1024u}, 24u, out), "part launch of a row launch");
    check(out.base_cord[1] == 512u && out.grid_size[1] == 512u && out.box_size[1] == 22u, "offset, rows, box");
    check(out.kernel_text_hbm_va == base.kernel_text_hbm_va && out.srfs == base.srfs && out.grid_size[0] == 1u && out.box_size[0] == 1u &&
              out.base_cord[0] == 0u && out.grid_size[2] == 1u,
          "every other field as the base");
    check(ks::row_part_launch(base, 2048u, ks::RowSpan{2047u, 2048u}, 24u, out) && out.box_size[1] == 1u &&
              out.grid_size[1] == 1u,
          "one row part");
    check(ks::part_box(2048u, 24u) == 86u && ks::part_box(1u, 24u) == 1u && ks::part_box(0u, 24u) == 1u,
          "box as the binder's row box");
    FakeLaunch shifted = base;
    shifted.base_cord[1] = 1u;
    check(!ks::row_part_launch(shifted, 2048u, ks::RowSpan{0u, 512u}, 24u, out), "refuse a base not from row 0");
    FakeLaunch other = base;
    other.grid_size[1] = 1024u;
    check(!ks::row_part_launch(other, 2048u, ks::RowSpan{0u, 512u}, 24u, out), "refuse a base of other rows");
    FakeLaunch wide = base;
    wide.grid_size[0] = 2u;
    check(!ks::row_part_launch(wide, 2048u, ks::RowSpan{0u, 512u}, 24u, out), "refuse more than one member a row");
    FakeLaunch deep = base;
    deep.grid_size[2] = 2u;
    check(!ks::row_part_launch(deep, 2048u, ks::RowSpan{0u, 512u}, 24u, out), "refuse a third dimension");
    check(!ks::row_part_launch(base, 2048u, ks::RowSpan{0u, 0u}, 24u, out), "refuse an empty part");
    check(!ks::row_part_launch(base, 2048u, ks::RowSpan{0u, 4096u}, 24u, out), "refuse a part past the rows");
    check(!ks::row_part_launch(base, 2048u, ks::RowSpan{0u, 512u}, 0u, out), "refuse zero members");
}

void check_note() {
    ks::ShardRowsNote note;
    ks::RowSpan got{};
    check(!note.get(1u, got), "nothing noted");
    note.note(7u, ks::RowSpan{512u, 1024u});
    check(note.get(7u, got) && got.r0 == 512u && got.r1 == 1024u, "rows of this step");
    check(!note.get(8u, got), "not in the next step");
    note.note(9u, ks::RowSpan{0u, 0u});
    check(!note.get(9u, got), "an empty span is no note");
    note.note(0u, ks::RowSpan{0u, 512u});
    check(!note.get(0u, got), "step 0 is no step");
}

void check_wait_target() {
    const ks::RowSpan want{512u, 1024u};
    check(ks::wait_target(100u, ks::EarlyTarget{90u, {512u, 1024u}}, want) == 90u, "early target covers the rows");
    check(ks::wait_target(100u, ks::EarlyTarget{90u, {0u, 2048u}}, want) == 90u, "early target of more rows");
    check(ks::wait_target(100u, ks::EarlyTarget{90u, {640u, 1024u}}, want) == 100u, "early rows short at the start");
    check(ks::wait_target(100u, ks::EarlyTarget{90u, {512u, 896u}}, want) == 100u, "early rows short at the end");
    check(ks::wait_target(100u, ks::EarlyTarget{0u, {512u, 1024u}}, want) == 100u, "no early target");
    check(ks::wait_target(100u, ks::EarlyTarget{110u, {512u, 1024u}}, want) == 100u, "early target after the full");
    check(ks::wait_target(0u, ks::EarlyTarget{90u, {512u, 1024u}}, want) == 0u, "no full target: whole chain");
    check(ks::wait_target(100u, ks::EarlyTarget{90u, {512u, 1024u}}, ks::RowSpan{0u, 0u}) == 100u,
          "no rows wanted: full");
}

void check_switch_and_tally() {
    check(ks::early_shard_parse("1"), "1 is on");
    check(!ks::early_shard_parse(nullptr) && !ks::early_shard_parse("") && !ks::early_shard_parse("0") &&
              !ks::early_shard_parse("true") && !ks::early_shard_parse("11") && !ks::early_shard_parse("1 "),
          "anything else is off");
    ks::EarlyTally t;
    check(t.note(true) && t.early() == 1u && t.full() == 0u, "first early wait is printed");
    check(!t.note(false) && t.full() == 1u, "a full wait is counted, not printed");
    for (uint32_t i = 0u; i < 61u; ++i) (void)t.note(true);
    check(t.early() == 62u, "early count");
    check(t.note(true) && t.early() == 63u, "printed again on the 64th wait");
}

void check_trace_emit() {
    check(ks::trace_emit_split(true, 2048u) && ks::trace_emit_split(true, ks::kTraceEmitMinRows), "prompt step cut");
    check(!ks::trace_emit_split(true, ks::kTraceEmitMinRows - 1u) && !ks::trace_emit_split(true, 16u),
          "decode step keeps its chain");
    check(!ks::trace_emit_split(false, 2048u), "switch off keeps the chain");
    const FakeLaunch whole;
    std::array<FakeLaunch, 3> out{};
    check(ks::trace_emit_parts(whole, ks::RowSpan{512u, 1024u}, 24u, out) == 3u && out[0].base_cord[1] == 512u &&
              out[0].grid_size[1] == 512u && out[1].base_cord[1] == 0u && out[1].grid_size[1] == 512u &&
              out[2].base_cord[1] == 1024u && out[2].grid_size[1] == 1024u,
          "middle shard: own, before, after");
    check(ks::trace_emit_parts(whole, ks::RowSpan{0u, 512u}, 24u, out) == 2u && out[0].grid_size[1] == 512u &&
              out[1].base_cord[1] == 512u,
          "first shard: own, after");
    check(ks::trace_emit_parts(whole, ks::RowSpan{0u, 0u}, 24u, out) == 1u && out[0].grid_size[1] == 2048u &&
              out[0].base_cord[1] == 0u,
          "no note: the whole emit alone");
    check(ks::trace_emit_parts(whole, ks::RowSpan{0u, 2048u}, 24u, out) == 1u, "own rows of every row: whole");
    check(ks::trace_emit_parts(whole, ks::RowSpan{1024u, 4096u}, 24u, out) == 1u, "own rows past the emit: whole");
    FakeLaunch wide = whole;
    wide.grid_size[0] = 24u;
    check(ks::trace_emit_parts(wide, ks::RowSpan{512u, 1024u}, 24u, out) == 1u && out[0].grid_size[0] == 24u,
          "refused base: the whole emit alone, as it was");
    const uint64_t k0 = ks::launch_key(whole, 7u);
    check(k0 == ks::launch_key(whole, 7u), "key is stable");
    check(k0 != ks::launch_key(whole, 8u), "key holds the salt");
    FakeLaunch t = whole;
    t.tensors[1].base_low = 0x2100u;
    check(ks::launch_key(t, 7u) != k0, "key holds the tensors");
    t = whole;
    t.srfs[3] = 64u;
    check(ks::launch_key(t, 7u) != k0, "key holds the scalars");
    t = whole;
    t.base_cord[1] = 512u;
    check(ks::launch_key(t, 7u) != k0, "key holds the row offset");
    t = whole;
    t.code_hash = 0x98ULL;
    check(ks::launch_key(t, 7u) != k0, "key holds the kernel");
    ks::EmitTally tally;
    check(tally.note(3u) && !tally.note(3u), "first cut emit printed once");
    check(tally.note(1u) && !tally.note(1u), "first whole emit printed once");
    for (uint32_t i = 4u; i < 255u; ++i) (void)tally.note(2u);
    check(tally.note(2u) && tally.cut() == 254u && tally.whole() == 2u, "printed again on the 256th emit");
}

std::string read_file(const char* path) {
    std::ifstream f(path);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

void check_hooks(const char* attn, const char* idx, const char* session, const char* emit, const char* hooks,
                 const char* step) {
    const std::string a = read_file(attn);
    const std::string i = read_file(idx);
    const std::string s = read_file(session), m = read_file(emit), h = read_file(hooks), t = read_file(step);
    check(!a.empty() && !i.empty() && !s.empty() && !m.empty() && !h.empty() && !t.empty(), "hook files readable");
    check(a.find("#include \"banz/core/key_search/early_shard.hpp\"") != std::string::npos, "attention includes it");
    check(a.find("ks_early::wait_target(") != std::string::npos, "attention picks the wait target in the core");
    check(a.find("early_rows_note.note(") != std::string::npos, "attention notes its shard rows");
    check(a.find("record_early_target(") != std::string::npos, "attention takes the early target");
    check(i.find("ks_early::own_first_parts(") != std::string::npos, "key index cuts the emit in the core");
    check(i.find("ks_early::row_part_launch(") != std::string::npos, "key index builds part launches in the core");
    check(h.find("run_post_ar_emit_early(") != std::string::npos, "the step hooks call the early emit");
    check(h.find("early_shard_rows(") != std::string::npos && m.find("early_shard_rows(") != std::string::npos, "both ask the attention for its rows");
    check(s.find("hang_attention(") != std::string::npos && t.find("install_early_emit_hooks(") != std::string::npos,
          "the session's attention step hooks the trace emit");
    check(m.find("trace_emit_parts(") != std::string::npos, "the early emit cuts the trace emit in the core");
    check(m.find("launch_key(") != std::string::npos, "the early emit keys its part chains in the core");
    check(m.find("StepExecutor::bind_tpc_launch(") != std::string::npos, "the early emit binds the emit as the executor");
}

}  // namespace

int main(int argc, char** argv) {
    check_parts();
    check_part_launch();
    check_note();
    check_wait_target();
    check_switch_and_tally();
    check_trace_emit();
    if (argc >= 7) {
        check_hooks(argv[1], argv[2], argv[3], argv[4], argv[5], argv[6]);
    } else {
        check(false, "usage: test_core_early_shard <attention file> <key index file> <session file> <early emit file> <step hooks file> "
                     "<attention step file>");
    }
    std::printf("test_core_early_shard: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
