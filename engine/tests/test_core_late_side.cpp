// CTest core_late_side: the late side job (banz/core/chain/late_side.hpp). The two stages of a step chain that use it
// are built twice, as today (matrix mix, then the norm with the side work in it) and late (mix beside the norm, the
// side work tucked behind the next matrix job), and proven with the chain verifier and the out of order chain
// simulator: no hazard, no counter spoof, the wanted jobs side by side, each planted fault caught. Host only.
#include "banz/core/chain/late_side.hpp"
#include "banz_pchain_adapter.hpp"

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

namespace cc = banz::core::chain;
using Mode = ge::ChainBarrierMode;

int g_checks = 0, g_failures = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (ok) return;
    ++g_failures;
    std::printf("[FAIL] %s\n", what.c_str());
}

// Buffers of one stage.
enum Va : uint64_t {
    kStreams = 0x1000000ULL, kMixW = 0x2000000ULL, kMix = 0x3000000ULL, kNormed = 0x4000000ULL, kPre = 0x5000000ULL,
    kNextW = 0x6000000ULL, kNextOut = 0x7000000ULL, kLast = 0x8000000ULL, kSum = 0x9000000ULL, kUse = 0xA000000ULL
};

struct Chain {
    std::vector<ge::ChainOpSpec>             ops;
    std::vector<banz_pchain::OpMemFootprint> feet;
};

ge::MmeDescriptorTemplate matrix_template() {
    ge::MmeDescriptorTemplate t{};
    t.key = ge::MmeShapeKey{16u, 64u, 32u, ge::MmeDType::BF16, 0u, 0u, ge::MmeDType::BF16, 1u};
    return t;
}

const ge::MmeDescriptorTemplate& shared_template() {
    static const ge::MmeDescriptorTemplate t = matrix_template();
    return t;
}

ge::ChainOpSpec tpc(uint32_t members, std::vector<uint64_t> vas, Mode wait) {
    ge::ChainOpSpec op{};
    op.engine_group           = ge::kScalGroupTpc;
    op.wait_before            = wait;
    op.tpc.kernel_text_hbm_va = 0x6000010000ULL;
    op.tpc.grid_size[0]       = members;
    for (uint64_t va : vas) op.tpc.tensors.push_back(ge::make_tpc_tensor_2d(va, ge::kTpcDtBf16, 128u, 16u));
    return op;
}

ge::ChainOpSpec mme(uint64_t a, uint64_t b, uint64_t c, Mode wait) {
    ge::ChainOpSpec op{};
    op.engine_group = ge::kScalGroupMme;
    op.wait_before  = wait;
    op.mme_tmpl     = &shared_template();
    op.mme_addr_a   = a;
    op.mme_addr_b   = b;
    op.mme_addr_c   = c;
    return op;
}

banz_pchain::OpMemFootprint foot(std::vector<uint64_t> reads, std::vector<uint64_t> writes) {
    banz_pchain::OpMemFootprint f{};
    for (uint64_t va : reads) f.reads.push_back({va, va + 4096ULL});
    for (uint64_t va : writes) f.writes.push_back({va, va + 4096ULL});
    return f;
}

ge::ChainOpSpec side_job() { return tpc(1u, {kMix, kPre}, Mode::kNone); }

void put(Chain& c, ge::ChainOpSpec op, banz_pchain::OpMemFootprint f) {
    c.ops.push_back(std::move(op));
    c.feet.push_back(std::move(f));
}

// scatter, mix, norm with the side work in it, matrix job, its reader, a later reader of the side's output.
Chain today(uint32_t rows) {
    Chain c;
    put(c, tpc(rows, {kSum, kStreams}, Mode::kNone), foot({kSum}, {kStreams}));
    put(c, mme(kMixW, kStreams, kMix, Mode::kWaitTpc), foot({kMixW, kStreams}, {kMix}));
    put(c, tpc(rows, {kStreams, kMix, kNormed, kPre}, Mode::kWaitMme), foot({kStreams, kMix}, {kNormed, kPre}));
    put(c, mme(kNormed, kNextW, kNextOut, Mode::kWaitTpc), foot({kNormed, kNextW}, {kNextOut}));
    put(c, tpc(24u, {kNextOut, kLast}, Mode::kWaitMme), foot({kNextOut}, {kLast}));
    put(c, tpc(rows, {kLast, kPre, kUse}, Mode::kWaitTpc), foot({kLast, kPre}, {kUse}));
    return c;
}

Chain late(uint32_t rows) {
    Chain c;
    put(c, tpc(rows, {kSum, kStreams}, Mode::kNone), foot({kSum}, {kStreams}));
    put(c, mme(kMixW, kStreams, kMix, Mode::kWaitTpc), foot({kMixW, kStreams}, {kMix}));
    ge::ChainOpSpec norm = tpc(rows, {kStreams, kNormed}, Mode::kWaitMme);
    cc::join_lead(norm, c.ops.back());
    put(c, norm, foot({kStreams}, {kNormed}));
    const size_t from = c.ops.size();
    c.ops.push_back(mme(kNormed, kNextW, kNextOut, Mode::kWaitTpc));
    c.ops.push_back(tpc(24u, {kNextOut, kLast}, Mode::kWaitMme));
    size_t at = 0u;
    check(cc::tuck_behind_matrix(c.ops, from, side_job(), at) && at == from + 1u, "side sits right behind the matrix job");
    c.feet.push_back(foot({kNormed, kNextW}, {kNextOut}));
    c.feet.push_back(foot({kMix}, {kPre}));
    c.feet.push_back(foot({kNextOut}, {kLast}));
    put(c, tpc(rows, {kLast, kPre, kUse}, Mode::kWaitTpc), foot({kLast, kPre}, {kUse}));
    return c;
}

// Every op its own bar: the verifier then proves siblings apart too, where one shared bar would take them as given.
std::vector<uint32_t> bars_of(const Chain& c) {
    std::vector<uint32_t> bars(c.ops.size());
    for (size_t i = 0u; i < bars.size(); ++i) bars[i] = static_cast<uint32_t>(i);
    return bars;
}

banz_pchain::VerifyResult verify(const Chain& c) {
    return banz_pchain::verify_chain_schedule(c.ops, c.feet, bars_of(c), 24u, 2u, false, true);
}

bool runs_clean(const Chain& c, uint32_t seeds) {
    for (uint32_t s = 1u; s <= seeds; ++s) {
        const auto r = banz_pchain::simulate_chain_out_of_order(c.ops, c.feet, bars_of(c), 24u, 2u, false, true,
                                                                banz_pchain::SimPolicy::kRandom, s);
        if (!r.ok) return false;
    }
    return true;
}

void test_schedules() {
    for (uint32_t rows : {1u, 6u, 16u, 24u}) {
        const std::string at = " at " + std::to_string(rows) + " rows";
        const auto        a = verify(today(rows)), b = verify(late(rows));
        check(a.ok, "today's chain is safe" + at + ": " + a.reason);
        check(b.ok, "the late chain is safe" + at + ": " + b.reason);
        check(a.concurrent_mme_tpc_pairs == 0u, "today nothing runs beside a matrix job" + at);
        check(b.concurrent_mme_tpc_pairs == 2u, "late: mix beside norm, side beside the next matrix job" + at + ", got " +
                                                    std::to_string(b.concurrent_mme_tpc_pairs));
        check(runs_clean(late(rows), 200u), "the late chain runs clean out of order" + at);
    }
}

void test_planted_faults() {
    Chain no_wait = late(16u);  // the side job does not wait for the mix
    no_wait.ops[4].wait_before = Mode::kWaitTpc;
    check(!verify(no_wait).ok, "a side job that skips the mix is caught");
    Chain shared = late(16u);  // the next matrix job starts without the mix's count
    shared.ops[3].wait_before = Mode::kWaitTpc;
    check(!verify(shared).ok, "one engine's two jobs taken for both engines' mix is caught");
    Chain early = late(16u);  // the norm does not wait for the scatter
    early.ops[2].wait_before = Mode::kNone;
    check(!verify(early).ok, "a norm that skips the scatter is caught");
    Chain same = late(16u);  // the mix lands on the normed rows
    same.feet[1].writes[0] = {kNormed, kNormed + 4096ULL};
    check(!verify(same).ok, "a mix over the normed rows is caught");
}

void test_tuck_forms() {
    size_t                       at = 99u;
    std::vector<ge::ChainOpSpec> pair{tpc(4u, {kLast}, Mode::kNone), mme(kNormed, kNextW, kNextOut, Mode::kWaitTpc),
                                      mme(kNormed, kNextW, kUse, Mode::kWaitTpc)};
    pair[2].flags = ge::kChainOpSameGroupAsPrev;
    check(cc::tuck_behind_matrix(pair, 0u, side_job(), at) && at == 3u && pair.size() == 4u, "behind both halves of a pair");
    check(pair[1].wait_before == Mode::kWaitAll && pair[2].wait_before == Mode::kWaitAll,
          "the matrix job and its sibling wait for the mix too");
    const uint8_t want = ge::kChainOpSameGroupAsPrev | ge::kChainOpExplicitTpcStart;
    check(pair[3].wait_before == Mode::kWaitAll && pair[3].flags == want && pair[3].tpc_start_engine == 0u &&
              pair[3].signal_after,
          "the side job waits for all before the matrix job, on core 0, and signals");
    std::vector<ge::ChainOpSpec> none{tpc(4u, {kLast}, Mode::kNone)};
    check(!cc::tuck_behind_matrix(none, 0u, side_job(), at) && none.size() == 1u, "no matrix job: refused, chain untouched");
    std::vector<ge::ChainOpSpec> half{mme(kNormed, kNextW, kNextOut, Mode::kWaitTpc),
                                      mme(kNormed, kNextW, kUse, Mode::kWaitTpc)};
    half[1].flags = ge::kChainOpSameGroupAsPrev;
    check(!cc::tuck_behind_matrix(half, 1u, side_job(), at) && half.size() == 2u, "a sibling is no lead: refused");
    std::vector<ge::ChainOpSpec> slots{mme(kNormed, kNextW, kNextOut, Mode::kWaitTpc)};
    slots[0].flags = ge::kChainOpExplicitSobSlots;
    check(!cc::tuck_behind_matrix(slots, 0u, side_job(), at) && slots.size() == 1u, "a lead on its own slots: refused");
}

void test_last_lead() {
    std::vector<ge::ChainOpSpec> ops{mme(kNormed, kNextW, kNextOut, Mode::kWaitTpc)};
    check(cc::last_matrix_lead(ops) == 0u, "the last matrix job is the lead");
    ops.push_back(mme(kNormed, kNextW, kUse, Mode::kWaitTpc));
    ops[1].flags = ge::kChainOpSameGroupAsPrev;
    check(cc::last_matrix_lead(ops) == 0u, "a pair's lead");
    ops.push_back(tpc(4u, {kLast}, Mode::kWaitMme));
    check(cc::last_matrix_lead(ops) == cc::kNoLead, "a TPC job came after: no lead");
    check(cc::last_matrix_lead({}) == cc::kNoLead, "an empty chain has no lead");
}

void test_ledger() {
    cc::LateLedger l;
    check(l.idle() && l.open(7) && !l.idle(), "one side job owed");
    check(!l.open(8), "a second one before the first ran: refused");
    check(!l.settle(8) && l.settle(7) && l.idle(), "only the owed one settles it");
    check(!l.settle(7), "settled once");
    check(l.open(7), "open again");
    l.reset();
    check(l.idle(), "a new step starts clean");
}

void test_switch() {
    check(!cc::parse_late_mix(nullptr) && !cc::parse_late_mix("") && !cc::parse_late_mix("0") && !cc::parse_late_mix("yes"),
          "off unless 1 or on");
    check(cc::parse_late_mix("1") && cc::parse_late_mix("on"), "1 and on");
}

}  // namespace

int main() {
    test_schedules();
    test_planted_faults();
    test_tuck_forms();
    test_last_lead();
    test_ledger();
    test_switch();
    std::printf("core_late_side: %d checks, %d failed\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
