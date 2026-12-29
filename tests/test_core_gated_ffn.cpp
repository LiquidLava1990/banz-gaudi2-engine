// CTest core_gated_ffn: two core parts on made up ops and no card: what a gated feed forward block's fused middle puts
// into a step's chain (core/ffn/gated_ffn_mid.hpp) and the slot waits of a launch block (core/chain/slot_waits.hpp).
#include "banz/core/chain/slot_waits.hpp"
#include "banz/core/ffn/gated_ffn_mid.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace {

namespace cc  = banz::core::chain;
namespace ffn = banz::core::ffn;
using Kind    = ffn::GatedMidKind;
using Rec     = banz::OpDispatchRecord;
using Wait    = ge::ChainBarrierMode;

int g_checks = 0, g_failures = 0;

void check(bool ok, const char* what) {
    ++g_checks;
    if (ok) return;
    ++g_failures;
    std::printf("[FAIL] %s\n", what);
}

Rec rec(const char* name, uint32_t idx, int32_t layer = 2) {
    Rec r{};
    r.op_name      = name;
    r.dispatch_idx = idx;
    r.layer_idx    = layer;
    return r;
}

ge::ChainOpSpec matrix_op(uint8_t flags = 0u) {
    ge::ChainOpSpec op{};
    op.engine_group = ge::kScalGroupMme;
    op.wait_before  = Wait::kWaitTpc;
    op.flags        = flags;
    return op;
}

ffn::GatedMidAction action(Kind kind, const Rec& r) {
    ffn::GatedMidAction a;
    a.kind      = kind;
    a.layer_idx = r.layer_idx;
    a.name_hash = banz::core::part_ops::hash_text(r.op_name);
    a.sig       = 5u;
    return a;
}

struct Chain {
    std::vector<ge::ChainOpSpec> ops{};
    uint64_t                     sig  = 1u;
    uint8_t                      last = 9u;
    std::string                  err{};

    bool put(const ffn::GatedMidAction& a, const Rec& r, uint8_t prev) {
        return ffn::gated_mid_detail::emit("part", a, r, banz::core::HookChainOut{prev, ops, sig, last}, &err);
    }
};

void test_claims() {
    ffn::GatedMidPlan plan;
    const Rec         up = rec("up", 1u);
    plan.actions.resize(3u);
    check(plan.find(up) == nullptr, "an op with no action is nobody's");
    plan.actions[1] = action(Kind::kMid, up);
    check(plan.find(up) == &plan.actions[1], "its own op");
    check(plan.find(rec("up", 1u, 3)) == nullptr && plan.find(rec("down", 1u)) == nullptr && plan.find(rec("up", 9u)) == nullptr,
          "another layer, another op and an index past the plan are not");
}

void test_chain_ops() {
    const Rec up = rec("up", 1u);
    Chain     c;
    check(c.put(action(Kind::kAbsorbed, up), up, ge::kScalGroupMme) && c.ops.empty() && c.last == ge::kScalGroupMme && c.sig != 1u,
          "an absorbed op launches nothing, keeps the wait and tells the chain apart");
    check(c.put(action(Kind::kMid, up), up, ge::kScalGroupMme) && c.ops.size() == 1u && c.ops[0].wait_before == Wait::kWaitMme &&
              c.last == ge::kScalGroupTpc, "the mid launch waits for the matrix job before it");
    check(c.put(action(Kind::kMidBehindAll, up), up, ge::kScalGroupTpc) && c.ops[1].wait_before == Wait::kWaitAll,
          "behind a neighbour's up job it waits for all");
    check(c.put(action(Kind::kMidBehindAll, up), up, 0xFFu) && c.ops[2].wait_before != Wait::kWaitAll, "not at a chain's start");
}

void test_chain_runs() {
    const Rec           down = rec("down", 2u);
    ffn::GatedMidAction a    = action(Kind::kOps, down);
    Chain               c;
    check(!c.put(a, down, ge::kScalGroupTpc) && c.err == "part: empty op sequence for down" && c.ops.empty(), "no ops: refused");
    a.ops        = {matrix_op(), matrix_op(ge::kChainOpSameGroupAsPrev), matrix_op()};
    a.last_group = ge::kScalGroupMme;
    check(c.put(a, down, ge::kScalGroupMme) && c.ops.size() == 3u && c.last == ge::kScalGroupMme, "the run goes in whole");
    check(c.ops[0].wait_before == Wait::kWaitMme && c.ops[1].wait_before == Wait::kWaitMme && c.ops[2].wait_before == Wait::kWaitTpc,
          "both halves of the first job take the entry's wait, the next op keeps its own");
}

void test_slot_waits() {
    using P = cc::SlotWaitPlanner;
    P           plan(P::slot_range(0u, 2u), P::slot_range(0u, 1u));
    P::Slots    s{};
    std::string err;
    check(plan.add({.is_mme = false, .writes = 1u}, true, s, &err) && s.wait_mask == 0u && s.signal_slot == 0, "a first writer waits for nobody");
    check(plan.add({.is_mme = true, .reads = 1u, .writes = 2u}, true, s, &err) && s.wait_mask == cc::tpc_sob_bit(0u) && plan.done_before(0u, 1u),
          "a reader of the other group waits for it");
    check(plan.add({.is_mme = false, .reads = 2u, .writes = 4u}, true, s, &err) && s.wait_mask == cc::mme_sob_bit(0u) && plan.done_before(0u, 2u),
          "and the next one for the reader, which waited itself");
    check(!plan.add({.is_mme = false, .writes = 4u}, true, s, &err) && !err.empty(), "one group on one buffer with no proof is refused");
    check(cc::grid_covers_all_cores(24u) && cc::grid_covers_all_cores(48u) && !cc::grid_covers_all_cores(16u) && !cc::grid_covers_all_cores(0u),
          "grids on every core");
}

}  // namespace

int main() {
    test_claims();
    test_chain_ops();
    test_chain_runs();
    test_slot_waits();
    std::printf("core_gated_ffn: %d checks, %d failed\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
