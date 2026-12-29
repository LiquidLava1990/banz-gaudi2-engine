// CTest test_core_plan_facts: the core plan facts (engine/include/banz/core/plan_facts.hpp) and the core step head
// clock (engine/include/banz/core/step_head_clock.hpp).
//   The layer chain rule finds the same layers as the step head's old per step scan (copied here as the reference) on
//   hand cases and 2,000 random record lists; the kept facts answer for their own plan only (generation and record
//   count) and are read without touching the records; BANZ_PLAN_FACTS and BANZ_PROF_HEAD turn on only at "1".
//   The clock's line: marks in order, the total, nothing when not started, at most kMaxMarks marks.
//   Hook points (paths as arguments): the session works the split index layers out through the core read, with no
//   scan of its own; the DeepSeek driver builds the facts where it makes the plan; the executor marks its plan step.
#include "banz/core/plan_facts.hpp"
#include "banz/core/step_head_clock.hpp"
#include "banz/dsv41_head_facts.hpp"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

int g_checks = 0;
int g_fails  = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_fails;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

struct Rec {
    int32_t     layer_idx = -1;
    std::string op_name;
};

// The step head's scan before the core rule (tools/banz_dsv41_session.hpp, execute_on), word for word but the names.
std::array<uint8_t, 128> old_split_scan(const std::vector<Rec>& ops) {
    std::array<uint8_t, 128> split_idx_layers{};
    std::array<uint8_t, 128> seen_score{};
    std::array<uint8_t, 128> seen_qb_after{};
    for (const Rec& op : ops) {
        if (op.layer_idx < 0 || op.layer_idx >= 128) continue;
        const size_t lid = static_cast<size_t>(op.layer_idx);
        if (op.op_name == "idx_score") {
            seen_score[lid] = 1u;
        } else if (seen_score[lid] != 0u && op.op_name.rfind("mla_q_b_proj", 0) == 0u) {
            seen_qb_after[lid] = 1u;
        } else if (seen_qb_after[lid] != 0u && op.op_name == "idx_allreduce") {
            split_idx_layers[lid] = 1u;
        }
    }
    return split_idx_layers;
}

const banz::core::PlanLayerChain& split_rule() {
    return banz::dsv41::kHeadFactChains[static_cast<size_t>(banz::dsv41::HeadFact::kSplitIdxLayers)];
}

std::vector<Rec> layer_of(int32_t lid, std::initializer_list<const char*> names) {
    std::vector<Rec> out;
    for (const char* n : names) out.push_back(Rec{lid, n});
    return out;
}

void append(std::vector<Rec>& a, const std::vector<Rec>& b) { a.insert(a.end(), b.begin(), b.end()); }

void test_hand_cases() {
    std::vector<Rec> ops;
    append(ops, layer_of(0, {"attn_norm", "idx_score", "mla_q_b_proj_tile_0", "idx_allreduce"}));   // split
    append(ops, layer_of(1, {"mla_q_b_proj", "idx_score", "idx_allreduce"}));                      // no q_b after
    append(ops, layer_of(2, {"idx_score", "idx_allreduce", "mla_q_b_proj"}));                      // wrong order
    append(ops, layer_of(3, {"idx_score", "mla_q_b", "idx_allreduce"}));                           // short prefix
    append(ops, layer_of(4, {"idx_score", "mla_q_b_projX", "idx_allreduce", "idx_allreduce"}));    // prefix only
    append(ops, layer_of(-1, {"idx_score", "mla_q_b_proj", "idx_allreduce"}));                     // left out
    append(ops, layer_of(128, {"idx_score", "mla_q_b_proj", "idx_allreduce"}));                    // left out
    append(ops, layer_of(127, {"idx_score", "mla_q_b_proj", "idx_allreduce"}));                    // last layer
    ops.push_back(Rec{5, "idx_score"});
    ops.push_back(Rec{6, "mla_q_b_proj"});  // another layer: no chain across layers
    ops.push_back(Rec{5, "idx_allreduce"});
    const auto got = banz::core::plan_layer_chain(ops, split_rule());
    const auto ref = old_split_scan(ops);
    check(got == ref, "hand cases: core rule equals the old scan");
    check(got[0] == 1u && got[1] == 0u && got[2] == 0u && got[3] == 0u, "hand cases: layers 0 to 3");
    check(got[4] == 1u && got[5] == 0u && got[127] == 1u, "hand cases: layer 4 (prefix), 5 (no q_b), 127");
}

void test_random_lists() {
    const char* const pool[] = {"idx_score", "mla_q_b_proj", "mla_q_b_proj_tile_3", "mla_q_b", "idx_allreduce",
                                "idx_allreduce_x", "idx_score2", "attn_norm", "", "moe_combine"};
    std::mt19937 rng(20261223u);
    std::uniform_int_distribution<int> pick(0, 9), layer(-2, 130), len(0, 400);
    int equal = 0;
    for (int t = 0; t < 2000; ++t) {
        std::vector<Rec> ops(static_cast<size_t>(len(rng)));
        for (Rec& r : ops) {
            r.layer_idx = layer(rng) % 8 == 0 ? layer(rng) : (layer(rng) & 7);
            r.op_name   = pool[pick(rng)];
        }
        equal += banz::core::plan_layer_chain(ops, split_rule()) == old_split_scan(ops) ? 1 : 0;
    }
    check(equal == 2000, "random lists: core rule equals the old scan on " + std::to_string(equal) + " of 2000");
}

void test_kept_facts() {
    std::vector<Rec> a;
    append(a, layer_of(2, {"idx_score", "mla_q_b_proj", "idx_allreduce"}));
    std::vector<Rec> b;
    append(b, layer_of(7, {"idx_score", "mla_q_b_proj", "idx_allreduce"}));
    banz::core::PlanFacts facts;
    check(facts.layer_chain(0u, a.size(), 1u) == nullptr, "kept: nothing before a build");
    facts.build(a, std::span(banz::dsv41::kHeadFactChains), 1u);
    check(facts.builds() == 1u, "kept: one build");
    const banz::core::PlanLayerSet* kept = facts.layer_chain(0u, a.size(), 1u);
    check(kept != nullptr && (*kept)[2] == 1u && (*kept)[7] == 0u, "kept: the plan's layers");
    check(facts.layer_chain(0u, a.size(), 2u) == nullptr, "kept: another plan generation gets none");
    check(facts.layer_chain(0u, a.size() + 1u, 1u) == nullptr, "kept: another record count gets none");
    check(facts.layer_chain(1u, a.size(), 1u) == nullptr, "kept: a rule past the list gets none");
    // Kept and asked for this plan: the kept answer, the records are not read (b has another answer, same size).
    const auto read_kept = banz::core::plan_layer_chain_of(facts, 0u, b, 1u, split_rule(), true);
    check(read_kept[2] == 1u && read_kept[7] == 0u, "read: kept answer used, records not scanned");
    const auto read_off = banz::core::plan_layer_chain_of(facts, 0u, b, 1u, split_rule(), false);
    check(read_off[7] == 1u && read_off[2] == 0u, "read: switch off works the records out");
    const auto read_stale = banz::core::plan_layer_chain_of(facts, 0u, b, 2u, split_rule(), true);
    check(read_stale[7] == 1u && read_stale[2] == 0u, "read: kept for another plan, worked out from the records");
    facts.build(b, std::span(banz::dsv41::kHeadFactChains), 2u);
    check(facts.builds() == 2u && facts.layer_chain(0u, b.size(), 2u) != nullptr &&
              (*facts.layer_chain(0u, b.size(), 2u))[7] == 1u,
          "kept: a new plan builds once more");
}

void test_switches() {
    const char* const offs[] = {"0", "", "yes", "true", "11", " 1"};
    unsetenv("BANZ_PLAN_FACTS");
    unsetenv("BANZ_PROF_HEAD");
    check(!banz::core::plan_facts_on_from_env() && !banz::core::step_head_clock_on_from_env(), "switches: unset off");
    for (const char* v : offs) {
        setenv("BANZ_PLAN_FACTS", v, 1);
        setenv("BANZ_PROF_HEAD", v, 1);
        check(!banz::core::plan_facts_on_from_env() && !banz::core::step_head_clock_on_from_env(),
              std::string("switches: '") + v + "' is off");
    }
    setenv("BANZ_PLAN_FACTS", "1", 1);
    setenv("BANZ_PROF_HEAD", "1", 1);
    check(banz::core::plan_facts_on_from_env() && banz::core::step_head_clock_on_from_env(), "switches: 1 is on");
    unsetenv("BANZ_PLAN_FACTS");
    unsetenv("BANZ_PROF_HEAD");
}

void test_clock() {
    using C = banz::core::StepHeadClock;
    const C::Clock::time_point t0{};
    C c;
    check(c.finish(0u, 48u).empty(), "clock: no line before start");
    c.mark("lost", t0);
    check(c.marks() == 0u, "clock: a mark before start is dropped");
    c.start(t0);
    c.mark("inputs", t0 + std::chrono::microseconds(10));
    c.mark("attn", t0 + std::chrono::microseconds(35));
    check(c.running() && c.marks() == 2u, "clock: two marks");
    const std::string line = c.finish(1u, 48u);
    check(line == "[PROF_HEAD] rank=1 b=48 inputs=10.0 attn=25.0 tot=35.0 us\n", "clock: line " + line);
    check(!c.running() && c.finish(1u, 48u).empty(), "clock: one line a start");
    c.start(t0);
    for (size_t i = 0; i < C::kMaxMarks + 5u; ++i) c.mark("m", t0 + std::chrono::microseconds(i + 1u));
    check(c.marks() == C::kMaxMarks, "clock: at most kMaxMarks marks");
    // Off (the process has no BANZ_PROF_HEAD): the hook calls leave the thread's clock untouched.
    banz::core::head_start();
    banz::core::head_mark("x");
    check(!banz::core::step_head_clock().running() && banz::core::step_head_clock().marks() == 0u,
          "clock: hooks do nothing while off");
}

std::string read_file(const char* path) {
    std::ifstream f(path, std::ios::binary);
    std::stringstream s;
    s << f.rdbuf();
    return s.str();
}

size_t count_of(const std::string& text, const std::string& what) {
    size_t n = 0, at = 0;
    while ((at = text.find(what, at)) != std::string::npos) {
        ++n;
        at += what.size();
    }
    return n;
}

void test_hook_points(int argc, char** argv) {
    if (argc < 5) {
        check(false, "hook points: give the session, driver, executor and live step paths");
        return;
    }
    const std::string ses = read_file(argv[1]);
    const std::string drv = read_file(argv[2]);
    const std::string exe = read_file(argv[3]);
    const std::string walk = read_file(argv[4]);  // the step the session runs
    check(!ses.empty() && !drv.empty() && !exe.empty() && !walk.empty(), "hook points: files readable");
    check(count_of(ses + walk, "seen_qb_after") == 0u, "hook points: the session has no split scan of its own");
    check(count_of(ses, "core::plan_layer_chain_of(") == 1u, "hook points: the session reads the core fact once");
    check(count_of(ses, "run_live_step(") == 1u, "hook points: the session runs the core's step");
    check(count_of(ses, "head_start()") == 0u && count_of(walk, "head_start()") == 1u, "hook points: one clock start in the step head");
    check(count_of(ses + walk, "head_mark(\"") >= 9u, "hook points: the step head blocks are marked");
    check(count_of(ses, "StepHeadLine ") == 0u && count_of(walk, "StepHeadLine ") == 1u, "hook points: one clock line a step");
    const size_t gen_at   = drv.find("plan_gen_ += 1u;");
    const size_t build_at = drv.find("facts_.build(");
    check(count_of(drv, "facts_.build(") == 1u && gen_at != std::string::npos && build_at > gen_at,
          "hook points: the driver builds the facts where it makes the plan");
    check(count_of(exe, "core::head_mark(\"exec_plan\")") == 1u, "hook points: the executor marks its plan step");
}

}  // namespace

int main(int argc, char** argv) {
    test_hand_cases();
    test_random_lists();
    test_kept_facts();
    test_switches();
    test_clock();
    test_hook_points(argc, argv);
    std::printf("test_core_plan_facts: %d checks, %d failed\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
