// CPU unit test for the CompactMoE turn overlap (`BANZ_DSV41_CM_TURN_OVERLAP`, bit mask, default 0).
//
// Bit 0 issues the first cold Down pair unpack before the fused mid, into the SRAM half the last cold Up expert does
// not use. Bit 1 ends the stage-1 kickoff chain with the unpack of stage 2's first cold Up expert, again into the free
// half, and stage 2 then starts with that expert's GEMMs. The planners below decide halves and skips; the builder only
// follows them. Checks: the flag parse, today's half formulas kept when the flag is off, the planner cases, and a sweep
// proving every moved unpack writes a half the GEMMs still running do not read. CTest runs the binary once per
// environment: argv[1] = expected mode (0..3).

#include "banz_dsv41_experts.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>

namespace {

using namespace banz::dsv41;

int g_checks = 0;
int g_fails  = 0;

void check(bool cond, const std::string& msg) {
    ++g_checks;
    if (!cond) {
        ++g_fails;
        std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
    }
}

void test_parse() {
    check(parse_cm_turn_overlap(nullptr) == 0u, "unset is off");
    check(parse_cm_turn_overlap("") == 0u, "empty is off");
    check(parse_cm_turn_overlap("0") == 0u, "0 is off");
    check(parse_cm_turn_overlap("1") == kCmTurnEarlyDown, "1 is early Down");
    check(parse_cm_turn_overlap("2") == kCmTurnStagePreload, "2 is stage preload");
    check(parse_cm_turn_overlap("3") == (kCmTurnEarlyDown | kCmTurnStagePreload), "3 is both");
    for (const char* bad : {"4", "12", "x", "-1", "1 ", "on"}) {
        check(parse_cm_turn_overlap(bad) == 0u, std::string("garbage is off: '") + bad + "'");
    }
}

// Today's builder: Up `cold_use_quad ? (p & 1) : 0`, Down the same, odd Down tail `cold_use_quad ? (pairs & 1) * 2 : 0`.
void test_today_kept() {
    for (uint32_t p = 0u; p < 64u; ++p) {
        check(cm_cold_half(p, true, 0u) == (p & 1u), "alternating half with first 0 is p & 1");
        check(cm_cold_half(p, false, 0u) == 0u, "single half with first 0 is 0");
        check(cm_cold_half(p, true, 1u) == ((p + 1u) & 1u), "alternating half with first 1 starts at 1");
    }
    const CmUpTurn up = cm_plan_up_turn(CmUpTurnIn{0u, true, true, true, true, 7u, true, true, 3u, true,
                                                   CmUpPreload{true, 3u, 1u}});
    check(up.first_half == 0u && !up.consume && !up.emit_preload, "flag off: Up plan is today's");
    const CmDnTurn dn = cm_plan_dn_turn(CmDnTurnIn{0u, true, true, true, true, true, 4u, 0u});
    check(!dn.early && dn.first_half == 0u, "flag off: Down plan is today's");
}

void test_half_helpers() {
    check(cm_last_up_half(0u, true, 0u) == kCmNoHalf, "no cold expert: no half");
    check(cm_last_up_half(5u, true, 0u) == 0u, "5 alternating from 0 end in 0");
    check(cm_last_up_half(4u, true, 0u) == 1u, "4 alternating from 0 end in 1");
    check(cm_last_up_half(4u, true, 1u) == 0u, "4 alternating from 1 end in 0");
    check(cm_last_up_half(1u, false, 1u) == 1u, "one expert stays in its first half");
    check(cm_free_half(kCmNoHalf) == 0u, "nothing running: half 0");
    check(cm_free_half(0u) == 1u && cm_free_half(1u) == 0u, "free half is the other half");
}

void test_stage_preload() {
    const uint32_t m = kCmTurnStagePreload;
    // Stage 1 (feeds stage 2): preload into the half its last cold expert does not use.
    CmUpTurn t = cm_plan_up_turn(CmUpTurnIn{m, true, false, true, true, 5u, true, true, 0u, true, CmUpPreload{}});
    check(t.emit_preload && t.preload_half == 1u && t.last_half == 0u, "5 cold: last half 0, preload 1");
    t = cm_plan_up_turn(CmUpTurnIn{m, true, false, true, true, 4u, true, true, 0u, true, CmUpPreload{}});
    check(t.emit_preload && t.preload_half == 0u, "4 cold: preload 0");
    t = cm_plan_up_turn(CmUpTurnIn{m, true, false, true, true, 1u, false, true, 0u, true, CmUpPreload{}});
    check(t.emit_preload && t.preload_half == 1u, "1 cold: preload 1");
    t = cm_plan_up_turn(CmUpTurnIn{m, true, false, true, true, 0u, false, true, 0u, false, CmUpPreload{}});
    check(t.emit_preload && t.preload_half == 0u, "all hot: preload 0");
    t = cm_plan_up_turn(CmUpTurnIn{kCmTurnEarlyDown, true, false, true, true, 5u, true, true, 0u, true, CmUpPreload{}});
    check(!t.emit_preload, "bit 1 off: no preload");
    t = cm_plan_up_turn(CmUpTurnIn{m, false, false, true, true, 5u, true, true, 0u, true, CmUpPreload{}});
    check(!t.emit_preload, "chain without a stage 2: no preload");
    t = cm_plan_up_turn(CmUpTurnIn{m, true, false, false, true, 5u, true, true, 0u, true, CmUpPreload{}});
    check(!t.emit_preload && t.last_half == kCmBothHalves, "pair bursts fill both halves: no preload");
    t = cm_plan_up_turn(CmUpTurnIn{m, true, false, true, false, 5u, true, true, 0u, true, CmUpPreload{}});
    check(!t.emit_preload, "no second half: no preload");
    t = cm_plan_up_turn(CmUpTurnIn{m, true, false, true, true, 5u, true, false, 0u, true, CmUpPreload{}});
    check(!t.emit_preload, "no next cold expert: no preload");
    // Stage 2 (Up tail): take the preload only when its first cold expert is the one stage 1 unpacked.
    t = cm_plan_up_turn(CmUpTurnIn{m, false, true, true, true, 6u, true, false, 7u, true, CmUpPreload{true, 7u, 1u}});
    check(t.consume && t.first_half == 1u && t.last_half == 0u, "match: consume, start in 1, 6 cold end in 0");
    t = cm_plan_up_turn(CmUpTurnIn{m, false, true, true, true, 6u, true, false, 8u, true, CmUpPreload{true, 7u, 1u}});
    check(!t.consume && t.first_half == 0u, "other expert first: unpack it as today");
    t = cm_plan_up_turn(CmUpTurnIn{m, false, true, true, true, 6u, true, false, 7u, true, CmUpPreload{false, 7u, 1u}});
    check(!t.consume, "no record: no consume");
    t = cm_plan_up_turn(CmUpTurnIn{m, false, false, true, true, 6u, true, false, 7u, true, CmUpPreload{true, 7u, 1u}});
    check(!t.consume, "a chain that is not the Up tail never consumes");
    t = cm_plan_up_turn(CmUpTurnIn{m, false, true, true, true, 0u, false, false, 7u, false, CmUpPreload{true, 7u, 1u}});
    check(!t.consume, "no cold expert in the tail: no consume");
}

void test_early_down() {
    const uint32_t m = kCmTurnEarlyDown;
    CmDnTurn d = cm_plan_dn_turn(CmDnTurnIn{m, true, true, true, true, true, 4u, 1u});
    check(d.early && d.first_half == 0u, "last Up in 1: Down starts in 0");
    d = cm_plan_dn_turn(CmDnTurnIn{m, true, true, true, true, true, 4u, 0u});
    check(d.early && d.first_half == 1u, "last Up in 0: Down starts in 1");
    d = cm_plan_dn_turn(CmDnTurnIn{m, true, true, true, true, true, 1u, kCmNoHalf});
    check(d.early && d.first_half == 0u, "no cold Up: Down starts in 0");
    const CmDnTurnIn base{m, true, true, true, true, true, 4u, 0u};
    CmDnTurnIn in = base;
    in.mode = kCmTurnStagePreload;
    check(!cm_plan_dn_turn(in).early, "bit 0 off: no early Down");
    in = base;
    in.mid_and_down = false;
    check(!cm_plan_dn_turn(in).early, "mid and Down in different chains: no early Down");
    in = base;
    in.explicit_up = false;
    check(!cm_plan_dn_turn(in).early, "Up without per-slot SOBs: no early Down");
    in = base;
    in.same_banks = false;
    check(!cm_plan_dn_turn(in).early, "Down banks differ from Up banks: no early Down");
    in = base;
    in.alternate = false;
    check(!cm_plan_dn_turn(in).early, "Down in one half: no early Down");
    in = base;
    in.pair_ok = false;
    check(!cm_plan_dn_turn(in).early, "first pair not a pair unpack: no early Down");
    in = base;
    in.cold_pairs = 0u;
    check(!cm_plan_dn_turn(in).early, "no cold Down pair: no early Down");
    in = base;
    in.up_last_half = kCmBothHalves;
    check(!cm_plan_dn_turn(in).early, "Up pair bursts in both halves: no early Down");
}

// Every moved unpack must target a half the GEMMs still in flight do not read: the preload against stage 1's last cold
// expert, the early Down pair against stage 2's last cold expert. Stage 2 must start where the preload sits.
void sweep_one(uint32_t c1, uint32_t c2, uint32_t pairs) {
    const uint32_t both = kCmTurnEarlyDown | kCmTurnStagePreload;
    const std::string tag = " c1=" + std::to_string(c1) + " c2=" + std::to_string(c2) + " pairs=" + std::to_string(pairs);
    const CmUpTurn s1 =
        cm_plan_up_turn(CmUpTurnIn{both, true, false, true, true, c1, c1 >= 2u, true, 0u, c1 > 0u, CmUpPreload{}});
    check(s1.emit_preload, "stage 1 preloads" + tag);
    if (c1 > 0u) check(s1.preload_half != s1.last_half, "preload avoids stage 1's last half" + tag);
    const CmUpPreload rec{s1.emit_preload, 9u, s1.preload_half};
    const CmUpTurn s2 = cm_plan_up_turn(CmUpTurnIn{both, false, true, true, true, c2, c2 >= 2u, false, 9u, true, rec});
    check(s2.consume && s2.first_half == s1.preload_half, "stage 2 starts in the preload half" + tag);
    for (uint32_t p = 1u; c2 >= 2u && p < c2; ++p) {
        const uint32_t a = cm_cold_half(p - 1u, true, s2.first_half);
        check(a != cm_cold_half(p, true, s2.first_half), "stage 2 halves alternate" + tag);
    }
    const CmDnTurn dn = cm_plan_dn_turn(CmDnTurnIn{both, true, true, true, true, true, pairs, s2.last_half});
    check(dn.early && dn.first_half != s2.last_half, "early Down avoids the last Up half" + tag);
}

void test_sweep() {
    for (uint32_t c1 = 0u; c1 <= 10u; ++c1) {
        for (uint32_t c2 = 1u; c2 <= 24u; ++c2) {
            for (uint32_t pairs = 1u; pairs <= 12u; ++pairs) sweep_one(c1, c2, pairs);
        }
    }
}

// Three-stage kickoff (BANZ_DSV41_CM_KICKOFF_3STAGE) with the stage preload: chains head, kUpOnly, tail.
// Each build takes the preload the build before it left (every build clears it), so a preload must be taken by the
// next chain or not be made: an unpack nobody takes is pure TPC cost. A preload for another expert is never taken.
struct ChainStep {
    bool     head, up_only, tail;
    uint32_t first_cold_gi, next_gi;
};

void run_chain_seq(const ChainStep* steps, uint32_t n, uint32_t& made, uint32_t& taken) {
    CmUpPreload pre{};
    made  = 0u;
    taken = 0u;
    for (uint32_t i = 0u; i < n; ++i) {
        const ChainStep& s    = steps[i];
        const CmTurnRole role = cm_turn_role(s.head, s.up_only, s.tail);
        const CmUpPreload in  = role.takes ? pre : CmUpPreload{};
        pre                   = CmUpPreload{};
        const bool next_ok    = role.feeds && i + 1u < n;
        const CmUpTurn t = cm_plan_up_turn(CmUpTurnIn{kCmTurnStagePreload, role.feeds, role.takes, true, true, 4u,
                                                      true, next_ok, s.first_cold_gi, true, in});
        taken += t.consume ? 1u : 0u;
        if (t.emit_preload) {
            pre = CmUpPreload{true, s.next_gi, t.preload_half};
            ++made;
        }
    }
}

void test_kickoff_3stage() {
    const CmTurnRole head = cm_turn_role(true, false, false);
    const CmTurnRole mid  = cm_turn_role(false, true, false);
    const CmTurnRole tail = cm_turn_role(false, false, true);
    const CmTurnRole all  = cm_turn_role(false, false, false);
    check(head.feeds && !head.takes, "head feeds, takes nothing");
    check(mid.feeds && mid.takes, "kUpOnly takes the head's preload and feeds the tail");
    check(!tail.feeds && tail.takes, "tail takes, feeds nothing");
    check(!all.feeds && !all.takes, "other phases neither feed nor take");
    uint32_t made = 0u, taken = 0u;
    const ChainStep three[] = {{true, false, false, 0u, 2u}, {false, true, false, 2u, 6u},
                               {false, false, true, 6u, 0u}};
    run_chain_seq(three, 3u, made, taken);
    check(made == 2u && taken == 2u, "head, kUpOnly, tail: two preloads made, both taken");
    const ChainStep two[] = {{true, false, false, 0u, 2u}, {false, false, true, 2u, 0u}};
    run_chain_seq(two, 2u, made, taken);
    check(made == 1u && taken == 1u, "head, tail (kickoff split off): one preload, taken");
    const ChainStep wrong[] = {{true, false, false, 0u, 3u}, {false, true, false, 2u, 6u}};
    run_chain_seq(wrong, 2u, made, taken);
    check(taken == 0u, "a preload for another expert is never taken");
}

}  // namespace

int main(int argc, char** argv) {
    test_parse();
    test_today_kept();
    test_half_helpers();
    test_stage_preload();
    test_early_down();
    test_sweep();
    test_kickoff_3stage();
    if (argc > 1) {
        const uint32_t want = static_cast<uint32_t>(std::strtoul(argv[1], nullptr, 10));
        check(cm_turn_overlap_mode() == want, "env mode equals argv[1]");
    }
    std::printf("%s: %d checks, %d failures\n", g_fails == 0 ? "ALL CM_TURN_OVERLAP TESTS PASSED" : "FAILED",
                g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
