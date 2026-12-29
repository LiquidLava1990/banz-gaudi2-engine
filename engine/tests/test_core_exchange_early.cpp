// CTest test_core_exchange_early: the core early second hop (exchange_early.hpp) on TP1, TP2, TP4 and TP8. For each
// card count the doorbells are one a link to each peer (3 links); the two command buffers must hold the one piece
// form's doorbells, waits, resets and patch offsets, the send behind the sum's fence and the cast behind the wait. One
// card has no doorbell and is refused. The place of the send (exchange_send_after) does not depend on the card count;
// it is still run on every TP. No card.
#include "banz/core/exchange_early.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

namespace {

namespace core = banz::core;
namespace ir   = banz::inchain_roce;

int                     g_checks   = 0;
int                     g_failures = 0;
std::map<uint32_t, int> g_checks_per_tp;
uint32_t                g_tp = 0u;

void check(bool ok, const std::string& what) {
    ++g_checks;
    ++g_checks_per_tp[g_tp];
    if (!ok) {
        ++g_failures;
        std::fprintf(stderr, "FAIL TP%u: %s\n", g_tp, what.c_str());
    }
}

constexpr uint32_t kLinks = 3u;

struct Rig {
    std::vector<ir::KsobDoorbellTarget> targets;
    std::array<uint8_t, 2>              groups{::ge::kScalGroupMme, ::ge::kScalGroupTpc};
    ir::KsobCcbBuildSpec                hop{};
    ir::KsobReduceEcbSpec               cast{};

    explicit Rig(uint32_t ways) : targets((ways - 1u) * kLinks) {
        for (uint32_t i = 0u; i < targets.size(); ++i) {
            targets[i].db_fifo_lbu_addr = 0xF0001000u + 64u * i;
            targets[i].dw1              = 0x100u + i;
        }
        const uint32_t n          = static_cast<uint32_t>(targets.size());
        hop.bar_target            = 26u;
        hop.bar_grps              = groups.data();
        hop.bar_ngrps             = 2u;
        hop.mon_arm_lbu32         = 0xF0002000u;
        hop.bank_sob_id           = 1090u;
        hop.bank_sob_lbu32        = 0xF0003000u;
        hop.wait_target           = 2u * n;
        hop.doorbells             = n == 0u ? nullptr : targets.data();
        hop.num_doorbells         = n;
        hop.pre_sig.enabled       = true;
        hop.pre_sig.exec_dev_va   = 0x1001000000100000ULL;
        hop.pre_sig.dyn_core_addr = 0x1100u;
        hop.pre_sig.pre_sob_id    = 1073u;
        hop.pre_sig.pre_sob_lbu32 = 0xF0004000u;
        cast.exec_dev_va          = 0x1001000000200000ULL;
        cast.dyn_core_addr        = 0x2200u;
        cast.static_chunks        = 1u;
        cast.single_static        = true;
        cast.single_dynamic       = true;
    }
};

void check_two_pieces(uint32_t ways) {
    Rig                    rig(ways);
    core::ExchangeSecondHop two{};
    std::string            err;
    if (ways == 1u) {
        check(!core::build_exchange_second_hop(rig.hop, rig.cast, two, &err) && !err.empty(), "one card: refused");
        return;
    }
    ir::KsobCcbBuildResult one{};
    check(ir::build_ksob_ag_ccb(rig.hop, one, &err), "one piece " + err);
    check(core::build_exchange_second_hop(rig.hop, rig.cast, two, &err), "two pieces " + err);
    ir::KsobCcbBuildSpec finish = rig.hop;
    finish.doorbells            = nullptr;
    finish.num_doorbells        = 0u;
    finish.pre_sig              = {};
    finish.reduce               = rig.cast;
    ir::KsobCcbVerifySummary whole{}, send{}, wait{};
    check(ir::verify_ksob_ccb_packets(one.ccb_bytes, rig.hop, ir::KsobCcbMode::kAgWaitOnly, &whole, &err), "whole " + err);
    check(ir::verify_ksob_ccb_packets(two.send.ccb_bytes, rig.hop, ir::KsobCcbMode::kSplitKick, &send, &err), "send " + err);
    check(ir::verify_ksob_ccb_packets(two.finish.ccb_bytes, finish, ir::KsobCcbMode::kSplitFinish, &wait, &err),
          "wait " + err);
    check(send.doorbell_pairs == whole.doorbell_pairs && wait.doorbell_pairs == 0u, "every doorbell once, in the send");
    check(send.doorbell_pairs == (ways - 1u) * kLinks, "one doorbell a link to each peer");
    check(send.pre_sig_before_db && send.pre_sig_resets == whole.pre_sig_resets, "doorbells behind the sum's fence");
    check(send.rx_arms == 0u && send.rx_resets == 0u, "the send does not wait for the peers");
    check(wait.rx_arms == whole.rx_arms && wait.rx_resets == whole.rx_resets, "one wait and one reset, in the finish");
    check(wait.decoded_wait_target == whole.decoded_wait_target, "same number of arrivals");
    check(wait.rx_wait_before_red, "the cast runs behind the wait");
    check(std::equal(two.send.dw0_byte_offsets.begin(), two.send.dw0_byte_offsets.end(), one.dw0_byte_offsets.begin()),
          "queue positions are patched at the same offsets");
    rig.hop.pre_sig.enabled = false;
    check(!core::build_exchange_second_hop(rig.hop, rig.cast, two, &err) && !err.empty(), "no fence, no send");
}

banz::OpDispatchRecord op(uint32_t idx, int32_t layer, const char* name) {
    banz::OpDispatchRecord r{};
    r.dispatch_idx = idx;
    r.layer_idx    = layer;
    r.op_name      = name;
    return r;
}

void check_place() {
    const std::vector<banz::OpDispatchRecord> ops = {
        op(0, 0, "kick"), op(1, 0, "up"), op(2, 0, "act"), op(3, 0, "down"), op(4, 0, "sum"), op(5, 0, "after"),
        op(6, 1, "kick"), op(7, 1, "up"), op(8, 1, "up"), op(9, 1, "sum"),
        op(10, 2, "up"), op(11, 2, "kick"), op(12, 2, "sum"),
        op(13, 3, "kick"), op(14, 3, "sum"), op(15, 3, "up"),
        op(16, 4, "kick"), op(17, 4, "up")};
    const auto at = [&ops](int32_t layer, const char* kick) {
        return core::exchange_send_after(ops, layer, kick, "up", "sum");
    };
    check(at(0, "kick") == 1u, "after the named op");
    check(at(1, "kick") == 8u, "after the last of several");
    check(at(2, "kick") == core::kExchangeNoSend, "named op before the kick");
    check(at(3, "kick") == core::kExchangeNoSend, "named op after the reduce");
    check(at(4, "kick") == core::kExchangeNoSend, "no reduce in the layer");
    check(at(0, "other") == core::kExchangeNoSend, "no kick");
    check(at(9, "kick") == core::kExchangeNoSend, "layer not in the step");
}

}  // namespace

int main() {
    for (const uint32_t ways : {1u, 2u, 4u, 8u}) {
        g_tp = ways;
        check_two_pieces(ways);
        check_place();
    }
    for (const auto& [tp, n] : g_checks_per_tp) std::printf("test_core_exchange_early: TP%u %d checks\n", tp, n);
    std::printf("test_core_exchange_early: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
