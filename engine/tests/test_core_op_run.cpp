// Host test of the core op run (banz/core/chain/op_run.hpp), lane q4prompt 12-24: launches queued while a run is open
// go out as one chain in their order, each waiting for all before it; a closed run sends; a full run sends at once; a
// refused send reports and empties the queue; the switch reads 1 and on only.
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "banz/core/chain/op_run.hpp"

namespace {
int g_failed = 0;
int g_checks = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (ok) return;
    ++g_failed;
    std::printf("FAIL %s\n", what.c_str());
}

struct Card {
    std::vector<std::vector<::ge::ChainOpSpec>> sent;
    bool                                        refuse = false;
    banz::core::chain::OpRun::SendFn fn() {
        return [this](const std::vector<::ge::ChainOpSpec>& ops, std::string* err) {
            if (refuse) {
                if (err != nullptr) *err = "refused";
                return false;
            }
            sent.push_back(ops);
            return true;
        };
    }
};

::ge::TpcLaunchParams tpc(uint32_t mark) {
    ::ge::TpcLaunchParams p{};
    p.kernel_text_hbm_va = mark;
    return p;
}
}  // namespace

int main() {
    namespace ch = banz::core::chain;
    check(!ch::parse_op_run_switch(nullptr) && !ch::parse_op_run_switch("0") && !ch::parse_op_run_switch("yes"),
          "switch off unless 1 or on");
    check(ch::parse_op_run_switch("1") && ch::parse_op_run_switch("on"), "switch on for 1 and on");

    Card       card;
    ch::OpRun  run(8u);
    std::string err;
    ::ge::MmeDescriptorTemplate t{};
    run.begin();
    check(run.open(), "a begun run is open");
    check(run.add_tpc(tpc(11u), card.fn(), &err) && run.add_mme(&t, 1u, 2u, 3u, card.fn(), &err) &&
              run.add_tpc(tpc(12u), card.fn(), &err),
          "ops queue while open");
    check(card.sent.empty() && run.queued() == 3u, "nothing reaches the card before the run closes");
    check(run.end(card.fn(), &err) && !run.open(), "end sends and closes");
    check(card.sent.size() == 1u && card.sent[0].size() == 3u, "one chain of three ops");
    const auto& c0 = card.sent[0];
    check(c0[0].engine_group == ::ge::kScalGroupTpc && c0[0].tpc.kernel_text_hbm_va == 11u &&
              c0[1].engine_group == ::ge::kScalGroupMme && c0[1].mme_tmpl == &t && c0[1].mme_addr_a == 1u &&
              c0[1].mme_addr_b == 2u && c0[1].mme_addr_c == 3u && c0[2].tpc.kernel_text_hbm_va == 12u,
          "ops keep their order and their arguments");
    bool all_wait = true;
    for (const auto& op : c0) all_wait = all_wait && op.wait_before == ::ge::ChainBarrierMode::kWaitAll;
    check(all_wait, "every op waits for all before it (the order of a wait per op)");
    check(run.counts().runs == 1u && run.counts().ops == 3u && run.counts().waits_saved == 2u, "counts");
    check(run.end(card.fn(), &err) && card.sent.size() == 1u, "an empty run sends nothing");

    run.begin();
    for (uint32_t i = 0u; i < 10u; ++i) check(run.add_tpc(tpc(100u + i), card.fn(), &err), "add");
    check(card.sent.size() == 2u && card.sent[1].size() == 8u && run.queued() == 2u && run.open(),
          "a full run is sent at once and the run stays open");
    check(run.end(card.fn(), &err) && card.sent.size() == 3u && card.sent[2][0].tpc.kernel_text_hbm_va == 108u,
          "the rest follows in order");

    check(!run.add_mme(nullptr, 0u, 0u, 0u, card.fn(), &err) && err.find("template") != std::string::npos,
          "an MME op without a template is refused");
    run.begin();
    card.refuse = true;
    err.clear();
    check(run.add_tpc(tpc(1u), card.fn(), &err) && !run.end(card.fn(), &err) && err == "refused" &&
              run.queued() == 0u,
          "a refused send reports and leaves the queue empty");

    card.refuse = false;
    const size_t sent_before = card.sent.size();
    run.begin();
    check(run.add_tpc(tpc(7u), card.fn(), &err), "add before a failed caller leaves");
    run.discard();
    check(!run.open() && run.queued() == 0u && card.sent.size() == sent_before,
          "discard (a caller that left on an error) drops the run unsent and closes it");
    std::printf("%s core_op_run: %d checks, %d failed\n", g_failed == 0 ? "PASS" : "FAIL", g_checks, g_failed);
    return g_failed == 0 ? 0 : 1;
}
