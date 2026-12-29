// Core list need (engine/include/banz/core/key_search/list_need.hpp): a key index layer makes only the lists and rows
// that this launch reads (BANZ_CORE_LIST_NEED, off by default).
// Checks: only "1" and "2" turn the switch on, anything else is off and said to be bad; a block list counts as read
// when one op of a reading layer lies inside the launch's op range, after the list's own layer, and an op range of 0
// is the whole step; the rows cut keeps a launch whole when it names no row, all rows or rows past the grid; the step's
// notes give a list's rows only in the step they were taken and only for that list, and refuse a read outside them;
// a list is cut only when every layer that reads it takes its tiles from one build; the tally prints the first of each
// kind and then every 256th; the session and attention files call the core functions (file paths are the arguments).
// Usage: test_core_list_need <attention file> <session file> <slot launch file> <early emit file> <attention step file>
#include "banz/core/key_search/list_need.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>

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

void check_switch() {
    bool bad = true;
    check(ks::list_need_parse(nullptr, &bad) == 0u && !bad, "unset is off");
    check(ks::list_need_parse("", &bad) == 0u && !bad, "empty is off");
    check(ks::list_need_parse("0", &bad) == 0u && !bad, "0 is off");
    check(ks::list_need_parse("1", &bad) == 1u && !bad, "1 leaves out unread block lists");
    check(ks::list_need_parse("2", &bad) == 2u && !bad, "2 also cuts the rows");
    for (const char* v : {"3", "on", "10", "-1", " 1"}) {
        check(ks::list_need_parse(v, &bad) == 0u && bad, std::string("refused: ") + v);
    }
    check(ks::list_need_parse("2") == 2u, "the flag is optional");
}

void check_readers() {
    ks::ListReaders none;
    check(!none.read_in(0u) && !none.read_in(100u), "no reading layer: never read");
    ks::ListReaders r;
    r.add(500u);
    r.add(300u);
    r.add(700u);
    check(r.read_in(0u), "the whole step reads it");
    check(!r.read_in(300u), "a range that ends before the first reader");
    check(r.read_in(301u) && r.read_in(9000u), "a range with the first reader");
    check(!r.read_in(1u), "a range of one op");
}

void check_rows() {
    using ks::RowSpan;
    const auto same = [](RowSpan a, RowSpan b) { return a.r0 == b.r0 && a.r1 == b.r1; };
    check(same(ks::cut_rows({512u, 1024u}, 2048u), {512u, 1024u}), "a middle part");
    check(same(ks::cut_rows({0u, 1u}, 2048u), {0u, 1u}), "one row");
    check(ks::cut_rows({0u, 2048u}, 2048u).empty(), "all rows: whole launch");
    check(ks::cut_rows({}, 2048u).empty(), "no rows: whole launch");
    check(ks::cut_rows({7u, 7u}, 2048u).empty(), "empty rows: whole launch");
    check(ks::cut_rows({1536u, 2048u}, 1536u).empty(), "rows past the grid: whole launch");
}

void check_notes() {
    ks::ListRowsNotes n;
    ks::RowSpan got{1u, 2u};
    check(!n.get(5u, 0xA0u, got) && got.r0 == 1u, "nothing noted, the answer is left alone");
    check(n.holds(5u, 0xA0u, {0u, 2048u}), "a list without a note is whole");
    n.begin(5u);
    n.note(0xA0u, {512u, 1024u});
    n.note(0xB0u, {0u, 384u});
    n.note(0xC0u, {});
    check(n.get(5u, 0xA0u, got) && got.r0 == 512u && got.r1 == 1024u, "the list's rows");
    check(n.get(5u, 0xB0u, got) && got.r1 == 384u, "another list has its own");
    check(!n.get(5u, 0xC0u, got), "no rows: no note");
    check(!n.get(6u, 0xA0u, got) && !n.get(0u, 0xA0u, got), "another step, and no step");
    check(n.holds(5u, 0xA0u, {512u, 1024u}) && n.holds(5u, 0xA0u, {600u, 700u}), "a read inside the rows");
    check(!n.holds(5u, 0xA0u, {511u, 1024u}) && !n.holds(5u, 0xA0u, {512u, 1025u}), "a read outside the rows");
    check(n.holds(5u, 0xA0u, {}), "no rows read");
    check(n.holds(6u, 0xA0u, {0u, 2048u}), "the next step starts whole");
    n.begin(6u);
    check(!n.get(6u, 0xA0u, got) && !n.get(5u, 0xA0u, got), "a new step drops the notes");
}

void check_group() {
    std::array<uint8_t, 8> on{0u, 0u, 1u, 1u, 1u, 1u, 0u, 1u};
    std::array<uint8_t, 8> group{0u, 0u, 1u, 1u, 2u, 1u, 9u, 3u};
    const std::array<int, 8> list{0, 0, 7, 7, 8, 7, 7, 8};
    const auto same = [&list](size_t a) { return [&list, a](size_t b) { return list[a] == list[b]; }; };
    check(ks::one_build(on, group, 2u, same(2u)), "all readers in one group; a layer that is off does not count");
    check(!ks::one_build(on, group, 4u, same(4u)), "a reader of another group builds from the list again");
    group[5] = 0u;
    check(!ks::one_build(on, group, 2u, same(2u)), "a reader without a group");
    group[2] = group[3] = group[5] = 0u;
    check(!ks::one_build(on, group, 2u, same(2u)), "group 0 is no group");
    check(!ks::one_build(on, group, 0u, same(0u)), "a layer that is off");
    check(!ks::one_build(on, group, 99u, same(0u)), "a layer past the plan");
}

void check_tally() {
    ks::NeedTally t;
    check(t.note_unread() && !t.note_unread(), "the first list left out is printed once");
    check(t.note_cut() && !t.note_cut(), "the first row cut is printed once");
    for (uint32_t i = 4u; i < 255u; ++i) (void)t.note_cut();
    check(t.note_cut() && t.unread() == 2u && t.cut() == 254u, "printed again on the 256th");
}

std::string read_file(const char* path) {
    std::ifstream f(path);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

void check_hooks(const char* attn, const char* session, const char* launch, const char* emit, const char* step) {
    const std::string a = read_file(attn), s = read_file(session), l = read_file(launch), m = read_file(emit), p = read_file(step);
    const auto has = [](const std::string& t, const char* what) { return t.find(what) != std::string::npos; };
    check(!a.empty() && !s.empty() && !p.empty(), "hook files readable");
    check(has(a, "list_rows.note("), "attention notes the rows its builder will read");
    check(has(a, "ks_early::one_build("), "attention asks the core whether one build serves every reader");
    check(has(a, "list_rows.holds("), "attention refuses a read of rows that were not made");
    check(has(l, "readers.add("), "the plan index collects the readers of the block list");
    check(has(m, "cand_readers.read_in("), "the hooks ask whether this launch reads the block list");
    check(has(s, "hang_attention(") && has(p, "note_list_rows("), "the session's attention step has the rows noted");
    check(has(l, "cut_rows(") && has(m, "cut_rows("), "select and emit are cut to the same rows");
}

}  // namespace

int main(int argc, char** argv) {
    check_switch();
    check_readers();
    check_rows();
    check_notes();
    check_group();
    check_tally();
    if (argc >= 6) {
        check_hooks(argv[1], argv[2], argv[3], argv[4], argv[5]);
    } else {
        check(false, "usage: test_core_list_need <attention file> <session file> <slot launch file> <early emit file> <attention step file>");
    }
    std::printf("test_core_list_need: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
