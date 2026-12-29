// CPU tests of the early second hop of the split MoE all-reduce (engine/include/banz/core/exchange_ksob_early.hpp): the switch, the
// two command buffers against the one-piece form, and the place in the step where the second hop is sent.
#include "banz/core/exchange_ksob_early.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <string>
#include <vector>

namespace ke = banz::dsv41::ksob_early;
namespace ir = banz::inchain_roce;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool ok, const std::string& what) {
    ok ? ++g_pass : ++g_fail;
    if (!ok) std::printf("FAIL %s\n", what.c_str());
}

constexpr uint32_t kDoorbells = 9u;

struct Rig {
    std::array<ir::KsobDoorbellTarget, kDoorbells> targets{};
    std::array<uint8_t, 2>                         groups{::ge::kScalGroupMme, ::ge::kScalGroupTpc};
    ir::KsobCcbBuildSpec                           hop{};
    ir::KsobReduceEcbSpec                          cast{};

    Rig() {
        for (uint32_t i = 0u; i < kDoorbells; ++i) {
            targets[i].db_fifo_lbu_addr = 0xF0001000u + 64u * i;
            targets[i].dw1              = 0x100u + i;
        }
        hop.bar_target            = 26u;
        hop.bar_grps              = groups.data();
        hop.bar_ngrps             = 2u;
        hop.mon_arm_lbu32         = 0xF0002000u;
        hop.bank_sob_id           = 1090u;
        hop.bank_sob_lbu32        = 0xF0003000u;
        hop.wait_target           = 2u * kDoorbells;
        hop.doorbells             = targets.data();
        hop.num_doorbells         = kDoorbells;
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

void test_switch() {
    check(ke::parse_switch("1"), "1 is on");
    for (const char* text : {"", "0", "2", "on", "11", " 1"}) check(!ke::parse_switch(text), std::string("off: ") + text);
    check(!ke::parse_switch(nullptr), "unset is off");
}

void test_commands_equal_one_piece() {
    Rig                    rig;
    ir::KsobCcbBuildResult one{};
    ke::SecondHop          two{};
    std::string            err;
    check(ir::build_ksob_ag_ccb(rig.hop, one, &err), "one piece " + err);
    check(ke::build_second_hop(rig.hop, rig.cast, two, &err), "two pieces " + err);

    ir::KsobCcbBuildSpec finish = rig.hop;
    finish.doorbells            = nullptr;
    finish.num_doorbells        = 0u;
    finish.pre_sig              = {};
    finish.reduce               = rig.cast;
    ir::KsobCcbVerifySummary whole{}, send{}, wait{};
    check(ir::verify_ksob_ccb_packets(one.ccb_bytes, rig.hop, ir::KsobCcbMode::kAgWaitOnly, &whole, &err), "whole " + err);
    check(ir::verify_ksob_ccb_packets(two.send.ccb_bytes, rig.hop, ir::KsobCcbMode::kSplitKick, &send, &err), "send " + err);
    check(ir::verify_ksob_ccb_packets(two.finish.ccb_bytes, finish, ir::KsobCcbMode::kSplitFinish, &wait, &err), "wait " + err);

    check(send.doorbell_pairs == whole.doorbell_pairs && wait.doorbell_pairs == 0u, "every doorbell once, in the send");
    check(send.pre_sig_before_db && send.pre_sig_resets == whole.pre_sig_resets, "doorbells behind the sum's fence");
    check(send.rx_arms == 0u && send.rx_resets == 0u, "the send does not wait for the peers");
    check(wait.rx_arms == whole.rx_arms && wait.rx_resets == whole.rx_resets, "one wait and one reset, in the finish");
    check(wait.decoded_wait_target == whole.decoded_wait_target, "same number of arrivals");
    check(wait.rx_wait_before_red, "the cast runs behind the wait");
    check(std::equal(two.send.dw0_byte_offsets.begin(), two.send.dw0_byte_offsets.end(), one.dw0_byte_offsets.begin()),
          "queue positions are patched at the same offsets");
}

void test_refuses_without_fence() {
    Rig           rig;
    ke::SecondHop two{};
    std::string   err;
    rig.hop.pre_sig.enabled = false;
    check(!ke::build_second_hop(rig.hop, rig.cast, two, &err) && !err.empty(), "no fence, no send");
}

banz::OpDispatchRecord op(uint32_t idx, int32_t layer, const char* name) {
    banz::OpDispatchRecord r{};
    r.dispatch_idx = idx;
    r.layer_idx    = layer;
    r.op_name      = name;
    return r;
}

void test_place() {
    const std::vector<banz::OpDispatchRecord> ops = {
        op(0, 0, "moe_combine"), op(1, 0, "dsv4_shared_up"), op(2, 0, "moe_shared_act"), op(3, 0, "dsv4_shared_down"),
        op(4, 0, "ffn_allreduce"), op(5, 0, "moe_combine_shared"),
        op(6, 1, "moe_combine"), op(7, 1, "dsv4_shared_up"), op(8, 1, "dsv4_shared_up"), op(9, 1, "ffn_allreduce"),
        op(10, 2, "dsv4_shared_up"), op(11, 2, "moe_combine"), op(12, 2, "ffn_allreduce"),
        op(13, 3, "moe_combine"), op(14, 3, "ffn_allreduce"), op(15, 3, "dsv4_shared_up"),
        op(16, 4, "moe_combine"), op(17, 4, "dsv4_shared_up")};
    check(ke::send_after(ops, 0, "moe_combine") == 1u, "after the up matrix");
    check(ke::send_after(ops, 1, "moe_combine") == 8u, "after the last of several up launches");
    check(ke::send_after(ops, 2, "moe_combine") == ke::kNoSend, "shared expert before the first hop");
    check(ke::send_after(ops, 3, "moe_combine") == ke::kNoSend, "shared expert after the all-reduce");
    check(ke::send_after(ops, 4, "moe_combine") == ke::kNoSend, "no all-reduce in the layer");
    check(ke::send_after(ops, 0, "moe_route") == ke::kNoSend, "no first hop");
    check(ke::send_after(ops, 9, "moe_combine") == ke::kNoSend, "layer not in the step");
}

} // namespace

int main() {
    test_switch();
    test_commands_equal_one_piece();
    test_refuses_without_fence();
    test_place();
    std::printf("test_dsv41_ksob_early_send: %d checks passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
