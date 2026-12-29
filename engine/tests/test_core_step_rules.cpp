// SPDX-License-Identifier: Apache-2.0
// CTest core_step_rules: the rules that rewrite a recorded step (core/player/step_graph.hpp, step_rules.hpp, step_file.hpp) on small
// steps made by hand. What may run beside what follows from the memory alone; a lost wait, a turned order and a lost launch are planted.
#include "banz/core/player/kernel_spans.hpp"
#include "banz/core/player/step_file.hpp"
#include "banz/core/player/step_rules.hpp"
#include "banz/kernel_binders.hpp"

#include <bit>
#include <cstdio>
#include <random>
#include <sstream>

namespace {

namespace pl = banz::core::player;
namespace sc = banz::core::chain;
namespace bi = banz::binders;

int bad = 0;
void check(bool ok, const std::string& what) {
    if (!ok) ++bad, std::printf("[FAIL] %s\n", what.c_str());
}

constexpr uint64_t kBase = 1ull << 36u, kScaleText = 0x1000u, kQuantText = 0x2000u, kOddText = 0x3000u, kGateText = 0x4000u, kNormText = 0x5000u;
constexpr uint32_t kRows = 48u, kWide = 4096u;

pl::Kernels kernels() {
    pl::Kernels k;
    k.names = {{kScaleText, "banz_block_scale_bf16"}, {kQuantText, "banz_row_quant_plain_bf16"}, {kOddText, "nobody_knows"},
               {kGateText, "core_fused_sigmoid_mul_row_quant_f8"}, {kNormText, "core_fused_scale_norm_row_quant_f8"}};
    return k;
}
uint64_t at(uint32_t buffer) { return kBase + uint64_t(buffer) * (4u << 20u); }
ge::BlockTpcTensor tensor(uint32_t buffer, ge::TpcTensorDataType type, uint32_t a, uint32_t b) { return bi::to_block(bi::tensor_2d(at(buffer), type, a, b)); }

sc::StepListOp launch(uint64_t text, std::vector<ge::BlockTpcTensor> tensors, std::array<uint32_t, 2> grid, std::array<uint32_t, 2> box) {
    sc::StepListOp one;
    one.op.engine_group           = ge::kScalGroupTpc;
    one.op.tpc.kernel_text_hbm_va = text;
    one.op.tpc.tensors            = std::move(tensors);
    for (int d = 0; d < 2; ++d) one.op.tpc.grid_size[d] = grid[size_t(d)], one.op.tpc.box_size[d] = box[size_t(d)];
    return one;
}
sc::StepListOp scale(uint32_t from, uint32_t to) {
    return launch(kScaleText, {tensor(from, ge::kTpcDtFp32, kWide, kRows), tensor(90u, ge::kTpcDtFp32, 32u, 1u), tensor(91u, ge::kTpcDtFp32, kRows, 1u),
                               tensor(to, ge::kTpcDtBf16, kWide, kRows)}, {32u, kRows}, {8u, 8u});
}
sc::StepListOp quant(uint32_t from, uint32_t to) {
    return launch(kQuantText, {tensor(from, ge::kTpcDtBf16, kWide, kRows), tensor(to, ge::kTpcDtUint8, kWide, kRows), tensor(to + 50u, ge::kTpcDtFp32, kRows, 1u)},
                  {kRows, 1u}, {2u, 1u});
}
// The two fused kernels of tools/banz_codegen_tpc.py, a member a row. Codes at `to`, scales at `to` + 50.
sc::StepListOp gate_quant(uint32_t x, uint32_t gate, uint32_t to) {
    return launch(kGateText, {tensor(x, ge::kTpcDtBf16, kWide, kRows), tensor(gate, ge::kTpcDtBf16, kWide, kRows), tensor(to, ge::kTpcDtUint8, kWide, kRows),
                              tensor(to + 50u, ge::kTpcDtFp32, kRows, 1u)}, {kRows, 1u}, {2u, 1u});
}
sc::StepListOp norm_quant(uint32_t x, uint32_t residual, uint32_t residual_out, uint32_t to) {
    return launch(kNormText, {tensor(x, ge::kTpcDtBf16, kWide, kRows), tensor(91u, ge::kTpcDtFp32, kRows, 1u), tensor(residual, ge::kTpcDtBf16, kWide, kRows),
                              tensor(90u, ge::kTpcDtBf16, kWide, 1u), tensor(residual_out, ge::kTpcDtBf16, kWide, kRows), tensor(to, ge::kTpcDtUint8, kWide, kRows),
                              tensor(to + 50u, ge::kTpcDtFp32, kRows, 1u)}, {kRows, 1u}, {2u, 1u});
}
sc::StepListOp odd(uint32_t buffer) { return launch(kOddText, {tensor(buffer, ge::kTpcDtBf16, 128u, 4u)}, {4u, 1u}, {1u, 1u}); }

std::vector<sc::StepListPiece> step_of(std::vector<sc::StepListOp> ops) {
    sc::StepListPiece p;
    for (auto& o : ops) p.groups.push_back({std::move(o)});
    return {p};
}

struct Made {
    pl::StepPlan                       plan;
    pl::RuleLog                        log;
    std::vector<sc::StepListChain>     chains;
    std::vector<std::vector<uint32_t>> jobs;
    std::string                        why;
    bool                               ok = false;
};
Made make(const std::vector<sc::StepListPiece>& step, const pl::RuleAsk& ask, uint32_t launches = 0u) {
    Made                     m;
    std::vector<std::string> kinds;
    for (const auto& p : step) for (const auto& g : p.groups) for (const auto& o : g) kinds.push_back(o.op.tpc.kernel_text_hbm_va == kScaleText ? "scale" : o.op.tpc.kernel_text_hbm_va == kQuantText ? "quant" : "odd");
    m.ok = pl::plan_step(step, kinds, kernels(), ask, {}, m.plan, m.log, m.why) && pl::chains_of_plan(m.plan, launches, m.chains, m.jobs, m.why);
    return m;
}
pl::RuleAsk ask(pl::RuleAsk::Order order, bool memory) {
    pl::RuleAsk a;
    a.order = order;
    if (memory) a.free.insert("*");
    return a;
}

void areas() {
    const pl::Area left{0u, 1000u, 100u, 40u}, right{40u, 1040u, 100u, 60u}, wide{40u, 1040u, 100u, 61u}, all{0u, 1000u, 0u, 0u};
    check(pl::apart(left, right) && pl::apart(right, left), "two column blocks of the same rows lie apart");
    check(!pl::apart(left, wide) && !pl::apart(wide, left), "a block that runs into the next row's first bytes does not");
    check(!pl::apart(left, all) && pl::apart(all, {1000u, 1001u, 0u, 0u}), "whole ranges");
    check(!pl::apart(left, {40u, 1040u, 101u, 60u}), "other pitches: not known to lie apart");
    std::mt19937 dice(7u);
    for (int i = 0; i < 4000; ++i) {  // against bytes
        const uint64_t p = 8u + dice() % 9u;
        pl::Area       a{dice() % 40u, 0u, p, 1u + dice() % p}, b{dice() % 40u, 0u, p, 1u + dice() % p};
        a.hi = a.lo + p * (dice() % 4u) + a.row, b.hi = b.lo + p * (dice() % 4u) + b.row;
        bool meet = false;
        const auto in = [](const pl::Area& x, uint64_t at) { return at >= x.lo && at < x.hi && (at - x.lo) % x.pitch < x.row; };
        for (uint64_t at = 0u; at < 120u; ++at) meet = meet || (in(a, at) && in(b, at));
        if (meet && pl::apart(a, b)) return check(false, "areas called apart share a byte");
    }
}

// a makes 1 from 0, b makes 3 from 2, c reads 1, d reads 3: two pairs that do not touch.
void beside() {
    const auto step = step_of({scale(0u, 1u), quant(1u, 5u), scale(2u, 3u), quant(3u, 7u)});
    const Made tight = make(step, ask(pl::RuleAsk::Order::kTight, false)), memory = make(step, ask(pl::RuleAsk::Order::kTight, true));
    check(tight.ok && tight.plan.groups.size() == 2u && tight.plan.groups[0].jobs.size() == 2u, "what does not touch runs side by side: " + tight.why);
    check(memory.ok && memory.plan.groups.size() == 2u, "readers with the same waits are one group: " + memory.why);
    const Made apart = make(step_of({scale(0u, 1u), quant(1u, 5u), scale(5u, 9u), scale(5u, 10u), quant(1u, 11u), quant(9u, 12u)}), ask(pl::RuleAsk::Order::kTight, true));
    check(apart.ok && apart.plan.groups.size() == 4u && apart.plan.groups[3].after == std::vector<uint32_t>{2u}, "a wait that another one brings along is left out: " + apart.why);
    const Made shared = make(step_of({scale(0u, 1u), quant(1u, 5u), scale(2u, 1u), quant(1u, 7u)}), ask(pl::RuleAsk::Order::kTight, true));
    check(shared.ok && shared.plan.groups.size() == 4u, "a buffer in turns keeps the four in a row");
    const Made wall = make(step_of({scale(0u, 1u), odd(20u), scale(2u, 3u)}), ask(pl::RuleAsk::Order::kTight, true));
    check(wall.ok && wall.plan.groups.size() == 3u, "a kernel nobody wrote down is a wall");
}

void splits() {
    pl::RuleAsk a = ask(pl::RuleAsk::Order::kTight, true);
    a.splits      = {{"scale", 2u, 1}, {"quant", 2u, -1}, {"odd", 2u, -1}};
    const Made m  = make(step_of({scale(0u, 1u), quant(1u, 5u), odd(20u)}), a);
    check(m.ok && m.plan.jobs.size() == 5u, "rows in two parts: " + m.why);
    if (!m.ok || m.plan.jobs.size() != 5u) return;
    const auto before = pl::before_of(m.plan.jobs);
    check(before[2] == std::vector<uint32_t>{0u} && before[3] == std::vector<uint32_t>{1u}, "each half waits for its own half alone");
    check(m.plan.jobs[1].op.tpc.base_cord[1] == 24u && m.plan.jobs[1].op.tpc.grid_size[1] == 24u && m.plan.jobs[1].op.tpc.box_size[1] == 4u, "the second half, with boxes for as many cores");
    check(m.log.refused.size() == 1u && m.log.refused.begin()->first.find("nobody wrote down") != std::string::npos, "an unknown kernel is not split, and it is counted");
    a.splits      = {{"scale", 2u, 0}};
    const Made w  = make(step_of({scale(0u, 1u), quant(1u, 5u)}), a);
    check(w.ok && pl::before_of(w.plan.jobs)[2].size() == 2u, "a reader of whole rows waits for both halves of the width");
}

// The fused kernels run beside what they do not touch, wait for what they read, and split by rows with their writes.
void fused() {
    const auto  tight = ask(pl::RuleAsk::Order::kTight, true);
    const Made  free  = make(step_of({gate_quant(0u, 1u, 5u), norm_quant(2u, 3u, 3u, 7u), scale(8u, 9u)}), tight);
    check(free.ok && free.plan.groups.size() == 1u, "fused launches that touch nothing of each other's are no walls: " + free.why);
    const Made  chain = make(step_of({scale(0u, 1u), gate_quant(1u, 2u, 5u), norm_quant(5u, 3u, 4u, 7u), scale(4u, 9u)}), tight);
    check(chain.ok && chain.plan.groups.size() == 4u, "each waits for what it reads: " + chain.why);
    // every written tensor counts: a second launch that reads it, or writes it too, waits
    std::vector<uint32_t> groups;
    const auto jobs = pl::jobs_of(step_of({gate_quant(0u, 1u, 5u), norm_quant(2u, 3u, 4u, 7u), scale(5u, 10u), scale(55u, 11u), scale(4u, 12u), scale(7u, 13u), scale(57u, 14u),
                                           scale(0u, 15u), scale(1u, 16u), scale(2u, 17u), scale(3u, 18u)}), kernels(), groups);
    const auto before = pl::before_of(jobs);
    const std::vector<std::vector<uint32_t>> want{{}, {}, {0u}, {0u}, {1u}, {1u}, {1u}, {}, {}, {}, {}};
    check(before == want, "codes, scales and the residual are written, the rest is read");
    pl::RuleAsk a = tight;
    a.splits      = {{"odd", 2u, 0}};  // make() calls every kernel but scale and quant "odd"
    const Made m  = make(step_of({norm_quant(2u, 3u, 4u, 7u), gate_quant(4u, 1u, 5u)}), a);
    check(m.ok && m.plan.jobs.size() == 4u && m.log.refused.empty(), "both split by rows: " + m.why);
    if (!m.ok || m.plan.jobs.size() != 4u) return;
    const auto half = pl::before_of(m.plan.jobs);
    check(half[2] == std::vector<uint32_t>{0u} && half[3] == std::vector<uint32_t>{1u}, "each half of the rows waits for its own half alone");
}

// Random steps in every form: the proof over pairs holds, and calls each planted fault.
void random_steps() {
    std::mt19937 dice(3u);
    uint32_t     lost = 0u, called = 0u;
    for (int round = 0; round < 40; ++round) {
        std::vector<sc::StepListOp> ops;
        for (int i = 0; i < 60; ++i) {
            const uint32_t from = uint32_t(dice() % 12u), to = 12u + uint32_t(dice() % 12u);
            ops.push_back(dice() % 30u == 0u ? odd(from) : dice() % 2u == 0u ? scale(from, to) : quant(to, from));
        }
        pl::RuleAsk a = ask(round % 2 == 0 ? pl::RuleAsk::Order::kTight : pl::RuleAsk::Order::kPath, round % 3 != 0);
        if (round % 4 >= 2) a.splits = {{"scale", 2u + uint32_t(dice() % 3u), -1}, {"quant", 2u, -1}};
        if (round % 5 == 1) a.late = {"scale"};
        if (round % 7 == 3) a.free = {"quant"};
        Made m = make(step_of(ops), a, round % 2 == 0 ? 25u : 0u);
        check(m.ok, "round " + std::to_string(round) + ": " + m.why);
        for (size_t c = 0u; m.ok && c < m.chains.size(); ++c) {
            for (size_t i = 0u; i < m.chains[c].ops.size(); ++i) {
                auto& op = m.chains[c].ops[i];
                if ((op.flags & ge::kChainOpSameGroupAsPrev) != 0u || op.wait_sob_mask == 0u) continue;
                const uint32_t kept = op.wait_sob_mask;
                op.wait_sob_mask &= op.wait_sob_mask - 1u;
                ++lost, called += pl::waits_hold(m.plan, m.chains, m.jobs, m.why) ? 0u : 1u;
                op.wait_sob_mask = kept;
            }
        }
    }
    std::printf("[INFO] %u of %u lost waits called\n", called, lost);
    check(lost > 500u && called == lost, "every wait in the chains is needed, and a lost one is called");
}

void planted_order() {
    Made m = make(step_of({scale(0u, 1u), quant(1u, 5u), scale(2u, 1u)}), ask(pl::RuleAsk::Order::kTight, true));
    check(m.ok, m.why);
    std::swap(m.plan.jobs[0].origin, m.plan.jobs[2].origin);
    check(!pl::waits_hold(m.plan, m.chains, m.jobs, m.why), "a writer that overtook a reader is called");
    std::swap(m.plan.jobs[0].origin, m.plan.jobs[2].origin);
    m.jobs[0][2] = 1u;
    check(!pl::waits_hold(m.plan, m.chains, m.jobs, m.why), "a launch that runs twice is called");
}

pl::PlaceNames names() {
    pl::PlaceNames n;
    for (uint32_t b = 0u; b < 92u; ++b) n.add("L" + std::to_string(b / 10u) + ".b" + std::to_string(b), at(b), 4u << 20u);
    return n;
}

void file() {
    const auto  step = step_of({scale(0u, 1u), quant(1u, 5u), scale(2u, 3u), quant(3u, 7u)});
    pl::RuleAsk a    = ask(pl::RuleAsk::Order::kPath, true);
    a.splits         = {{"scale", 2u, -1}};
    const Made            m = make(step, a);
    std::vector<uint32_t> groups;
    const auto            today = pl::jobs_of(step, kernels(), groups);
    pl::StepFile          f, back;
    std::string           why;
    check(m.ok && pl::lines_of_plan(m.plan, today, kernels(), names(), f, why), "a plan becomes lines: " + m.why + why);
    f.says = "test", f.places = {{"L0.b1", false, 4096u}, {"L0.b2", true, 0u}};
    const std::string text = pl::step_file_text(f);
    check(text.find("L0.b1") != std::string::npos && text.find("banz_block_scale_bf16") != std::string::npos, "by names");
    check(pl::read_step_file(text, back, &why) && pl::step_file_text(back) == text, "read back the same: " + why);
    pl::StepPlan                       again;
    std::vector<sc::StepListChain>     chains;
    std::vector<std::vector<uint32_t>> jobs;
    check(pl::plan_of_lines(back, today, kernels(), names(), again, why) && pl::chains_of_plan(again, 0u, chains, jobs, why), "the same form in a fresh start: " + why);
    bool same = chains.size() == m.chains.size() && chains[0].ops.size() == m.chains[0].ops.size();
    for (size_t i = 0u; same && i < chains[0].ops.size(); ++i) {
        const auto &x = chains[0].ops[i], &y = m.chains[0].ops[i];
        same = sc::launch_equal(x, y) && x.wait_sob_mask == y.wait_sob_mask && x.signal_sob_slot == y.signal_sob_slot && x.flags == y.flags && x.tpc.base_cord[1] == y.tpc.base_cord[1];
    }
    check(same, "launch by launch, wait by wait");
    const auto refused = [&](pl::StepFile g, const std::string& says, const std::string& what) {
        const bool ok = pl::plan_of_lines(g, today, kernels(), names(), again, why) && pl::chains_of_plan(again, 0u, chains, jobs, why);
        check(!ok && why.find(says) != std::string::npos, what + ": " + why);
    };
    pl::StepFile g = back;
    g.groups.pop_back(), g.after.pop_back();
    refused(g, "not all there", "a file without its last launch");
    g = back, g.after.back().clear();
    refused(g, "does not wait", "a file without a wait");
    g = back, g.groups[0][0].launch += "x";
    refused(g, "no launch", "a launch this step does not have");
    check(!pl::read_step_file(text.substr(0u, text.size() / 2u), back, &why), "half a file");
}

void path() {
    const auto   step  = step_of({scale(0u, 1u), quant(1u, 5u), scale(2u, 3u)});
    const Made   m     = make(step, ask(pl::RuleAsk::Order::kTight, false));
    pl::Prices   price{{"scale", 10.0}, {"quant", 3.0}};
    const auto   p     = pl::longest_path(m.plan, price);
    check(std::abs(p.us - (20.0 + pl::kWaitUs + 3.0)) < 1e-9 && p.kinds.count("quant") == 1u, "the longest way: two scales on the same cores, a wait, a quant");
}

// Every line together is the step, and each wait has somebody to answer for it.
void where_the_time_goes() {
    const Made        m = make(step_of({scale(0u, 1u), quant(1u, 5u), odd(20u), scale(2u, 3u)}), ask(pl::RuleAsk::Order::kTight, false));
    const std::string t = pl::time_list(m.plan, {{"scale", 10.0}, {"quant", 3.0}, {"odd", 5.0}}, 0.1);
    double            sum = 0.0;
    std::istringstream in(t);
    for (std::string line; std::getline(in, line);) {
        const bool   part = line.rfind("job |", 0u) == 0u || line.rfind("wait |", 0u) == 0u || line.rfind("beside |", 0u) == 0u || line.rfind("unknown |", 0u) == 0u;
        const size_t ms   = line.find(" ms |");
        if (part) sum += std::strtod(line.c_str() + line.rfind('|', ms - 1u) + 1u, nullptr);
    }
    check(m.ok && std::abs(sum - 0.1) < 1e-9, "the lines add up to the step: " + std::to_string(sum) + "\n" + t);
    check(t.find("memory of scale") != std::string::npos && t.find("nobody wrote down: odd") != std::string::npos && t.find("unknown | ") != std::string::npos, "who causes a wait\n" + t);
}

}  // namespace

int main() {
    areas(), beside(), splits(), fused(), random_steps(), planted_order(), file(), path(), where_the_time_goes();
    std::printf("%s\n", bad == 0 ? "PASS" : "FAIL");
    return bad == 0 ? 0 : 1;
}
