// Two forms of a step taking turns inside one start (core ab_turns.hpp, BANZ_CORE_AB, off by default): the text and
// what is refused by name, the order (a b b a, up to four switches crossed, no straight drift left in any of them),
// blocks counted in decode steps and in prompt pieces apart, first steps after a change left out, one line a block,
// four rank threads that all see one arm in one step, off = the caller's own value, the chain key with a form, and the
// hook points in the four card runner.
#include "banz/core/ab_turns.hpp"
#include "banz/core/chain_segment_key.hpp"

#include <array>
#include <barrier>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

namespace ab = banz::core::ab;

int g_checks = 0;
int g_fails  = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_fails;
        std::printf("FAIL: %s\n", what.c_str());
    }
}

ab::Live<uint32_t> g_rows{"TEST_AB_ROWS", ab::parse_u32};
ab::Live<bool>     g_flag{"TEST_AB_FLAG", ab::parse_01};
ab::Live<bool>     g_third{"TEST_AB_THIRD", ab::parse_01};
ab::Live<bool>     g_fourth{"TEST_AB_FOURTH", ab::parse_01};
ab::Live<bool>     g_fifth{"TEST_AB_FIFTH", ab::parse_01};
ab::Fixed          g_boot{"TEST_AB_BOOT", "its buffers are sized at the start"};

struct Book {
    std::vector<std::string> lines;
    ab::Turns                turns{[this](const std::string& l) { lines.push_back(l); }};
};

std::string refusal(const char* text, const char* steps = nullptr) {
    Book        b;
    std::string err;
    const bool  ok = b.turns.open(ab::Text{text, steps, nullptr, nullptr}, err);
    return ok ? std::string("taken") : err;
}

bool has(const std::string& s, const std::string& part) { return s.find(part) != std::string::npos; }

void test_text() {
    check(refusal("TEST_AB_ROWS=24,16") == "taken", "one switch");
    check(refusal("TEST_AB_ROWS=24,16;TEST_AB_FLAG=0,1") == "taken", "two switches");
    check(refusal("TEST_AB_ROWS=24,24") == "taken", "the same value twice is a run of the noise");
    check(has(refusal("TEST_AB_NOBODY=0,1"), "TEST_AB_NOBODY"), "an unknown switch is refused by name");
    check(has(refusal("TEST_AB_BOOT=0,1"), "sized at the start"), "a start switch is refused with its reason");
    check(has(refusal("TEST_AB_ROWS=24,16;TEST_AB_BOOT=0,1"), "TEST_AB_BOOT"), "also behind a good one");
    check(!g_rows.live(), "a refused text leaves no switch live");
    check(has(refusal("TEST_AB_ROWS=24"), "TEST_AB_ROWS"), "one value is refused");
    check(has(refusal("TEST_AB_ROWS=24,16,8"), "TEST_AB_ROWS"), "three values are refused");
    check(has(refusal("TEST_AB_ROWS=24,x"), "x"), "a bad value is refused");
    check(has(refusal("TEST_AB_FLAG=0,2"), "2"), "a flag takes 0 and 1");
    check(has(refusal("TEST_AB_FLAG=0,1;TEST_AB_FLAG=1,0"), "twice"), "a switch named twice");
    check(has(refusal(";"), "BANZ_CORE_AB"), "nothing in it");
    check(has(refusal("TEST_AB_ROWS=1,2;TEST_AB_FLAG=0,1;TEST_AB_THIRD=0,1;TEST_AB_FOURTH=0,1;TEST_AB_FIFTH=0,1"), "4"),
          "five switches are refused");
    check(has(refusal("TEST_AB_FLAG=0,1", "1"), "BANZ_CORE_AB_STEPS"), "a block of one step has nothing left to time");
    check(has(refusal("TEST_AB_FLAG=0,1", "8x"), "BANZ_CORE_AB_STEPS"), "a bad block size");
}

int sign(size_t j, uint64_t b) { return ab::side_of(j, b) != 0u ? 1 : -1; }

void test_order() {
    std::string first;
    for (uint64_t b = 0; b < 8u; ++b) first += ab::side_of(0u, b) != 0u ? 'b' : 'a';
    check(first == "abbaabba", "the first switch runs a b b a");
    for (size_t j = 0; j < ab::kMaxSwitches; ++j) {
        int sum = 0, drift = 0;
        for (uint64_t b = 0; b < ab::kCycle; ++b) sum += sign(j, b), drift += sign(j, b) * int(b);
        check(sum == 0 && drift == 0, "switch " + std::to_string(j) + ": even, and a straight drift cancels");
        check(ab::side_of(j, 0u) == 0u && ab::side_of(j, ab::kCycle) == 0u, "each cycle starts with every a");
    }
    for (size_t i = 0; i < ab::kMaxSwitches; ++i) {
        for (size_t j = i + 1u; j < ab::kMaxSwitches; ++j) {
            int cross = 0;
            for (uint64_t b = 0; b < ab::kCycle; ++b) cross += sign(i, b) * sign(j, b);
            check(cross == 0, "two switches do not hide in each other");
            for (size_t k = 0; k < ab::kMaxSwitches; ++k) {
                int pair = 0;
                for (uint64_t b = 0; b < ab::kCycle; ++b) pair += sign(i, b) * sign(j, b) * sign(k, b);
                check(k == i || k == j || pair == 0, "nor does what two do together look like a third");
            }
        }
    }
}

void step(ab::Turns& t, ab::Kind kind, uint32_t rows, double& now, double ms, double gap) {
    (void)t.begin(kind, rows, now);
    t.end(true, now + ms);
    now += ms + gap;
}

void test_blocks() {
    Book        b;
    std::string err;
    check(b.turns.open(ab::Text{"TEST_AB_ROWS=24,16", "4", "2", "1"}, err), "opens: " + err);
    check(b.lines.size() == 1u && has(b.lines[0], "[INFO] BANZ_CORE_AB: TEST_AB_ROWS=24,16"), "one line at the start");
    check(g_rows.pick(99u) == 24u, "starts with a");
    double      now = 0.0;
    std::string seen;
    for (int i = 0; i < 17; ++i) {
        const bool changed = b.turns.begin(ab::Kind::kStep, 12u, now);
        check(changed == (i == 4 || i == 12), "the arm changes only at step 4 and 12, not at 8: step " + std::to_string(i));
        seen += g_rows.pick(99u) == 24u ? 'a' : 'b';
        b.turns.end(true, now + 10.0);
        check((g_rows.pick(99u) == 24u ? 'a' : 'b') == seen.back(), "no change at a step's end");
        now += 13.0;
    }
    check(seen == "aaaabbbbbbbbaaaaa", "four steps a block in the order a b b a: " + seen);
    check(b.lines.size() == 5u, "one line a finished block");
    check(b.lines[1] == "[CORE_AB] block=0 arm=a at=0 steps=4 pieces=0 left=1 cells=s12:3:10.000:13.000",
          "block 0, its first step left out: " + b.lines[1]);
    check(has(b.lines[2], "block=1 arm=b") && has(b.lines[2], "left=1"), "block 1 changed: " + b.lines[2]);
    check(has(b.lines[3], "block=2 arm=b") && has(b.lines[3], "left=0") && has(b.lines[3], "s12:4:"),
          "block 2 keeps b, nothing to leave out: " + b.lines[3]);
}

// The words the chats kept in a timed step, by rows: what a switch of the drafter is judged by.
void test_kept() {
    Book        b;
    std::string err;
    check(b.turns.open(ab::Text{"TEST_AB_FLAG=0,1", "3", "2", "1"}, err), "opens: " + err);
    b.turns.kept(1u, 9u);  // before any step: not counted
    double now = 0.0;
    for (const uint32_t rows : {12u, 12u, 18u}) {
        step(b.turns, ab::Kind::kStep, rows, now, 10.0, 0.0);
        b.turns.kept(rows / 6u, 7u);
    }
    step(b.turns, ab::Kind::kStep, 12u, now, 10.0, 0.0);
    check(b.lines.back() == "[CORE_AB] block=0 arm=a at=0 steps=3 pieces=0 left=1 "
                            "cells=s12:1:10.000:10.000,s18:1:10.000:10.000 kept=12:2:7,18:3:7",
          "chats and words of the timed steps by rows, the first step left out: " + b.lines.back());
    b.turns.end(false, now);
    b.turns.kept(2u, 7u);
    b.turns.close();
    check(!has(b.lines.back(), "kept="), "a step left out or failed keeps nothing: " + b.lines.back());
    b.turns.kept(2u, 7u);
    check(b.lines.size() == 3u, "off: nothing");
}

void test_kinds() {
    Book        b;
    std::string err;
    check(b.turns.open(ab::Text{"TEST_AB_FLAG=0,1", "4", "2", "1"}, err), "opens: " + err);
    double now = 0.0;
    step(b.turns, ab::Kind::kPiece, 2048u, now, 250.0, 1.0);
    step(b.turns, ab::Kind::kStep, 6u, now, 20.0, 5.0);
    step(b.turns, ab::Kind::kStep, 6u, now, 21.0, 5.0);
    step(b.turns, ab::Kind::kStep, 12u, now, 40.0, 5.0);
    step(b.turns, ab::Kind::kPiece, 2048u, now, 260.0, 1.0);
    check(!g_flag.pick(false), "two pieces: the block is full, the arm stays until the next order");
    check(b.turns.begin(ab::Kind::kStep, 6u, now) && g_flag.pick(false), "and changes there");
    check(b.lines.size() == 2u, "one line");
    check(b.lines.back() == "[CORE_AB] block=0 arm=a at=0 steps=3 pieces=2 left=2 "
                            "cells=s6:1:21.000:26.000,s12:1:40.000:0.000,p2048:1:260.000:0.000",
          "steps and pieces apart, by rows; a cycle ends at a step only: " + b.lines.back());
    b.turns.end(false, now + 9999.0);
    b.turns.close();
    check(has(b.lines.back(), "steps=1") && !has(b.lines.back(), "9999"), "a failed step is counted, never timed");
}

// A piece's time follows its place in the prompt: the caller's tag keeps the places apart.
void test_tags() {
    Book        b;
    std::string err;
    check(b.turns.open(ab::Text{"TEST_AB_FLAG=0,1", "4", "3", "0"}, err), "opens: " + err);
    double now = 0.0;
    for (const uint32_t tag : {2u, 4u, 2u}) {
        (void)b.turns.begin(ab::Kind::kPiece, 2048u, now, tag);
        b.turns.end(true, now + 100.0 * tag);
        now += 1000.0;
    }
    b.turns.close();
    check(has(b.lines.back(), "cells=p2048@2:2:200.000:0.000,p2048@4:1:400.000:0.000"), "pieces by place: " + b.lines.back());
}

void test_crossed() {
    Book        b;
    std::string err;
    check(b.turns.open(ab::Text{"TEST_AB_ROWS=24,16;TEST_AB_FLAG=0,1;TEST_AB_THIRD=0,1;TEST_AB_FOURTH=0,1", "2", "2", "0"},
                       err), "opens: " + err);
    double now  = 0.0;
    bool   same = true;
    for (uint64_t i = 0; i < 2u * ab::kCycle; ++i) {
        (void)b.turns.begin(ab::Kind::kStep, 6u, now);
        const uint64_t blk = i / 2u;
        same = same && (g_rows.pick(0u) == 16u) == (ab::side_of(0u, blk) != 0u) &&
               g_flag.pick(false) == (ab::side_of(1u, blk) != 0u) && g_third.pick(false) == (ab::side_of(2u, blk) != 0u) &&
               g_fourth.pick(false) == (ab::side_of(3u, blk) != 0u);
        b.turns.end(true, now + 1.0);
        now += 2.0;
    }
    check(same, "every switch follows its own order");
    check(has(b.lines[1], "arm=aaaa") && has(b.lines[2], "arm=baab"), "the arm names every switch: " + b.lines[2]);
}

// The crew's shape: the loop thread begins a step, four ranks run it behind a barrier, the loop thread ends it.
void test_ranks() {
    Book        b;
    std::string err;
    check(b.turns.open(ab::Text{"TEST_AB_ROWS=24,16", "3", nullptr, nullptr}, err), "opens: " + err);
    constexpr int                kSteps = 3000;
    std::barrier<>               go(5), done(5);
    std::array<uint32_t, 4>      saw{};
    std::vector<std::thread>     ranks;
    for (size_t r = 0; r < saw.size(); ++r) {
        ranks.emplace_back([&, r] {
            for (int i = 0; i < kSteps; ++i) {
                go.arrive_and_wait();
                saw[r] = g_rows.pick(0u);
                done.arrive_and_wait();
            }
        });
    }
    bool equal = true;
    for (int i = 0; i < kSteps; ++i) {
        (void)b.turns.begin(ab::Kind::kStep, 6u, i);
        const uint32_t want = g_rows.pick(0u);
        go.arrive_and_wait();
        done.arrive_and_wait();
        for (uint32_t s : saw) equal = equal && s == want;
        b.turns.end(true, i + 0.5);
    }
    for (std::thread& t : ranks) t.join();
    check(equal, "all four ranks run one arm in every step");
}

void test_off() {
    Book        b;
    std::string err;
    check(b.turns.open(ab::Text{nullptr, nullptr, nullptr, nullptr}, err) && !b.turns.on(), "unset: off");
    check(b.turns.open(ab::Text{"", "8x", nullptr, nullptr}, err) && !b.turns.on(), "empty: off, nothing else is read");
    check(!b.turns.begin(ab::Kind::kStep, 6u, 0.0) && g_rows.pick(77u) == 77u && !g_rows.live(), "off: the caller's own value");
    b.turns.end(true, 1.0);
    b.turns.close();
    check(b.lines.empty(), "off: no line");
    check(!g_flag.any(false, [](bool v) { return v; }), "off: a start prepares what its own value asks");
    Book on;
    check(on.turns.open(ab::Text{"TEST_AB_FLAG=0,1", nullptr, nullptr, nullptr}, err), "opens");
    check(g_flag.any(false, [](bool v) { return v; }), "on: the start prepares what either value asks");
    on.turns.close();
    check(!g_flag.live() && !g_flag.pick(false), "closed: the caller's own value again");
}

void test_chain_key() {
    using banz::core::chain_segment_key;
    const uint64_t today = (uint64_t(48u) << 48u) | (uint64_t(77u) << 32u) | 24481u;
    check(chain_segment_key(48u, 77u, 0u, 24481u) == today, "form 0: today's key");
    check(chain_segment_key(48u, 0u, 1u, 5u) != chain_segment_key(48u, 0u, 0u, 5u), "each form keeps its own chain");
    check((chain_segment_key(48u, 77u, 3u, 5u) >> 32u) == (today >> 32u), "rows and cut read as before");
    uint32_t form = 0u;
    ab::set_form(form, ab::kFormLateMix, true);
    ab::set_form(form, ab::kFormSplitSums, true);
    ab::set_form(form, ab::kFormLateMix, false);
    check(form == ab::kFormSplitSums, "a form bit is set and taken back");
}

std::string source(const char* rel) {
    std::ifstream     f(std::string(BANZ_SOURCE_DIR) + "/" + rel);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

size_t count(const std::string& s, const std::string& part) {
    size_t n = 0u;
    for (size_t at = s.find(part); at != std::string::npos; at = s.find(part, at + part.size())) ++n;
    return n;
}

void test_hook_points() {
    const std::string run = source("engine/include/banz/core/session/chat_crew.hpp");
    check(count(run, "const TurnScope turn(*this, ") == 4u && count(run, "TurnScope turn(*this, rows);") == 3u, "every step door of the crew takes a turn");
    check(has(run, "ok = settle_turn(r, seen_turn, err) && (w.rerun"), "a changed arm waits for the card first");
    check(has(run, "if (!turns_open(err)) return false;"), "a refused text stops the start");
    const std::string exec = source("engine/src/step_executor.cpp");
    check(has(exec, "return core::chain_segment_key(row_bucket, cut, bufs.step_form | core::key_search::list_form(), op_pos);"), "the executor's key has the form");
}

}  // namespace

int main() {
    test_off();
    test_text();
    test_order();
    test_blocks();
    test_kinds();
    test_kept();
    test_tags();
    test_crossed();
    test_ranks();
    test_chain_key();
    test_hook_points();
    std::printf("SUMMARY: %d checks, %d failed\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
