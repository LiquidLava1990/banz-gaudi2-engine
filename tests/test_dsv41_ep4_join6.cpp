// SPDX-License-Identifier: Apache-2.0
// Offline CPU tests of the joined 6-row expert loop program (addons/dsv41/runner/banz_dsv41_ep4_join6.hpp, BANZ_DSV41_EP4_JOIN6):
//   1) the switch is off unless BANZ_DSV41_EP4_JOIN6=1 and the scaled-LUT half unpack is the one picked;
//   2) apply points the unpack and SwiGLU entries and the EP4 shared mid form at the joined program with modes
//      0, 1 and 2, and changes nothing when the joined program or a live program is missing;
//   3) the op builders put a form's mode word first and leave a live kernel's launch exactly as it was;
//   4) only the EP4 chain bank carries the shared mid form;
//   5) BANZ_DSV41_EP4_JOIN6_LU=1 swaps the joined program and the row pack together or refuses with a reason, so rows
//      and weights never sit in two K orders.
// The EP4 chain built with the joined entries is checked op by op in test_dsv41_ep4_pingpong.cpp.
#include "banz_dsv41_ep4_join6.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

namespace dd = banz::dsv41;

int g_pass = 0;
int g_fail = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (cond) {
        ++g_pass;
        return;
    }
    ++g_fail;
    std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, line, expr);
}

#define CHECK(c) check_impl((c), #c, __LINE__)

dd::DirectDecodeKernelEntry entry(uint64_t va) {
    dd::DirectDecodeKernelEntry e{};
    e.hbm_va    = va;
    e.code_hash = va ^ 0x5A5AULL;
    e.small_vlm = false;
    return e;
}

dd::Ep4PingPongKernels live_ep4() {
    dd::Ep4PingPongKernels pk{};
    pk.pack_qman      = entry(0x1100);
    pk.deq_batched_f8 = entry(0x2000);
    pk.sram_swiglu_f8 = entry(0x3000);
    pk.mme_reduce_f8  = entry(0x1200);
    return pk;
}

bool same_entry(const dd::DirectDecodeKernelEntry& a, const dd::DirectDecodeKernelEntry& b) {
    return a.hbm_va == b.hbm_va && a.code_hash == b.code_hash && a.small_vlm == b.small_vlm &&
           a.join_mode == b.join_mode;
}

bool same_ep4(const dd::Ep4PingPongKernels& a, const dd::Ep4PingPongKernels& b) {
    return same_entry(a.pack_qman, b.pack_qman) && same_entry(a.deq_batched_f8, b.deq_batched_f8) &&
           same_entry(a.sram_swiglu_f8, b.sram_swiglu_f8) && same_entry(a.mme_reduce_f8, b.mme_reduce_f8) &&
           same_entry(a.shared_mid_join, b.shared_mid_join);
}

void set_env(const char* key, const char* value) {
    if (value != nullptr) {
        setenv(key, value, 1);
    } else {
        unsetenv(key);
    }
}

void test_switch() {
    set_env("BANZ_DSV41_A2_SRAM_UNPACK", nullptr);
    set_env("BANZ_DSV41_FAST5_SWZ", "1");
    set_env("BANZ_DSV41_DEQ_SLUT", "2");
    set_env("BANZ_DSV41_EP4_JOIN6", nullptr);
    CHECK(!dd::ep4_join6_wanted());  // default off
    set_env("BANZ_DSV41_EP4_JOIN6", "0");
    CHECK(!dd::ep4_join6_wanted());
    set_env("BANZ_DSV41_EP4_JOIN6", "yes");
    CHECK(!dd::ep4_join6_wanted());
    set_env("BANZ_DSV41_EP4_JOIN6", "1");
    CHECK(dd::ep4_join6_wanted());
    set_env("BANZ_DSV41_DEQ_SLUT", "1");  // full scaled LUT: the program holds the half table unpack only
    CHECK(!dd::ep4_join6_wanted());
    set_env("BANZ_DSV41_DEQ_SLUT", nullptr);
    CHECK(!dd::ep4_join6_wanted());
    set_env("BANZ_DSV41_DEQ_SLUT", "2");
    set_env("BANZ_DSV41_FAST5_SWZ", nullptr);  // batched unpack
    CHECK(!dd::ep4_join6_wanted());
    set_env("BANZ_DSV41_FAST5_SWZ", "1");
    set_env("BANZ_DSV41_A2_SRAM_UNPACK", "1");  // linear SRAM unpack
    CHECK(!dd::ep4_join6_wanted());
    set_env("BANZ_DSV41_A2_SRAM_UNPACK", nullptr);
    CHECK(dd::ep4_join6_wanted());
    set_env("BANZ_DSV41_EP4_JOIN6", nullptr);
    std::printf("[PASS] (1) switch off by default and only with the half table unpack\n");
}

void test_apply() {
    CHECK(dd::kEp4Join6ModeDeq == 0 && dd::kEp4Join6ModeSwiglu == 1 && dd::kEp4Join6ModeMid == 2);
    const auto joined = entry(0x1000);
    const auto mid    = entry(0x4000);
    auto pk = live_ep4();
    CHECK(dd::ep4_join6_apply(joined, mid, pk));
    CHECK(pk.deq_batched_f8.hbm_va == joined.hbm_va && pk.sram_swiglu_f8.hbm_va == joined.hbm_va &&
          pk.shared_mid_join.hbm_va == joined.hbm_va);
    CHECK(pk.deq_batched_f8.code_hash == joined.code_hash && pk.shared_mid_join.code_hash == joined.code_hash);
    CHECK(pk.deq_batched_f8.join_mode == 0 && pk.sram_swiglu_f8.join_mode == 1 && pk.shared_mid_join.join_mode == 2);
    CHECK(pk.pack_qman.hbm_va == 0x1100 && pk.mme_reduce_f8.hbm_va == 0x1200 && pk.pack_qman.join_mode == -1);
    CHECK(!dd::ep4_join6_apply(joined, mid, pk));  // forms are not programs of their own: no second apply

    const auto live = live_ep4();
    auto p2 = live;
    CHECK(!dd::ep4_join6_apply(dd::DirectDecodeKernelEntry{}, mid, p2));  // joined program not loaded
    CHECK(same_ep4(p2, live));
    CHECK(!dd::ep4_join6_apply(joined, dd::DirectDecodeKernelEntry{}, p2));  // shared mid not loaded
    CHECK(same_ep4(p2, live));
    p2.sram_swiglu_f8 = dd::DirectDecodeKernelEntry{};
    CHECK(!dd::ep4_join6_apply(joined, mid, p2));  // SwiGLU not loaded
    CHECK(p2.deq_batched_f8.hbm_va == 0x2000 && p2.deq_batched_f8.join_mode == -1 && !p2.shared_mid_join.valid());
    auto p3 = live;
    auto big_vlm = joined;
    big_vlm.small_vlm = true;  // a program with SFU tables would run the live kernels with a smaller VLM
    CHECK(!dd::ep4_join6_apply(big_vlm, mid, p3));
    CHECK(same_ep4(p3, live));
    std::printf("[PASS] (2) apply sets modes 0/1/2 on one address and refuses without every program\n");
}

void test_mode_word_first() {
    const std::vector<::ge::BlockTpcTensor> t(5);
    const auto live = entry(0x2000);
    const auto op_live = dd::detail_dag::make_tpc_op(live, t, {7u, 1u}, 24u, 24u, 0x3u, 5);
    CHECK(op_live.tpc.srfs == std::vector<uint32_t>({7u, 1u}));  // a live kernel: SRFs as given
    CHECK(op_live.tpc.kernel_text_hbm_va == 0x2000 && op_live.signal_after && op_live.signal_sob_slot == 5u);

    const auto form = dd::ep4_join6_form(entry(0x1000), dd::kEp4Join6ModeDeq);
    const auto op_form = dd::detail_dag::make_tpc_op(form, t, {7u, 1u}, 24u, 24u, 0x3u, 5);
    CHECK(op_form.tpc.srfs == std::vector<uint32_t>({0u, 7u, 1u}));
    CHECK(op_form.tpc.kernel_text_hbm_va == 0x1000 && op_form.tpc.code_hash == form.code_hash);
    CHECK(op_form.tpc.grid_size[0] == op_live.tpc.grid_size[0] && op_form.tpc.box_size[0] == op_live.tpc.box_size[0]);
    CHECK(op_form.wait_sob_mask == op_live.wait_sob_mask && op_form.signal_sob_slot == op_live.signal_sob_slot);
    CHECK(op_form.flags == op_live.flags && op_form.tpc.tensors.size() == 5u);

    const auto op_quiet = dd::detail_dag::make_tpc_op(live, t, {}, 6u, 6u, 0u, -1, true, 3);
    CHECK(!op_quiet.signal_after && op_quiet.signal_sob_slot == 0u && op_quiet.tpc.srfs.empty());
    CHECK(op_quiet.tpc_start_engine == 3u && (op_quiet.flags & ::ge::kChainOpExplicitTpcStart) != 0u);

    const auto live3 = entry(0x3000);
    const auto op3_live = dd::detail_dag::make_tpc_op_3d(live3, t, {1u, 2u, 3u, 4u}, 12u, 1u, 1u, 1u, 1u, 1u, 0u, -1);
    CHECK(op3_live.tpc.srfs == std::vector<uint32_t>({1u, 2u, 3u, 4u}));
    const auto sw  = dd::ep4_join6_form(entry(0x1000), dd::kEp4Join6ModeSwiglu);
    const auto op3 = dd::detail_dag::make_tpc_op_3d(sw, t, {1u, 2u, 3u, 4u}, 12u, 1u, 1u, 1u, 1u, 1u, 0u, -1);
    CHECK(op3.tpc.srfs == std::vector<uint32_t>({1u, 1u, 2u, 3u, 4u}));
    CHECK(op3.tpc.grid_size[0] == 12u && op3.tpc.kernel_text_hbm_va == 0x1000);
    std::printf("[PASS] (3) a form's mode word goes first; live launches keep their SRFs\n");
}

void test_chain_bank() {
    dd::DirectDecodeKernelBank kb{};
    kb.shared_mid_f8 = entry(0x4000);
    kb.router_f32    = entry(0x5000);
    auto pk = live_ep4();
    const auto same = dd::pingpong_chain_bank(kb, pk);
    CHECK(same_entry(same.shared_mid_f8, kb.shared_mid_f8) && same_entry(same.router_f32, kb.router_f32));
    CHECK(dd::ep4_join6_apply(entry(0x1000), kb.shared_mid_f8, pk));
    const auto joined = dd::pingpong_chain_bank(kb, pk);
    CHECK(joined.shared_mid_f8.hbm_va == 0x1000 && joined.shared_mid_f8.join_mode == dd::kEp4Join6ModeMid);
    CHECK(same_entry(joined.router_f32, kb.router_f32));
    CHECK(kb.shared_mid_f8.hbm_va == 0x4000 && kb.shared_mid_f8.join_mode == -1);  // the decode bank stays live
    std::printf("[PASS] (4) only the EP4 chain bank carries the shared mid form\n");
}

dd::Ep4LuFacts lu_facts() {
    dd::Ep4LuFacts f{};
    f.join6_wanted = true;
    f.hidden       = 5120u;
    f.inter        = 2304u;
    return f;
}

void test_lu_facts() {
    set_env("BANZ_DSV41_EP4_JOIN6_LU", nullptr);
    CHECK(!dd::ep4_join6_lu_wanted());  // default off
    set_env("BANZ_DSV41_EP4_JOIN6_LU", "0");
    CHECK(!dd::ep4_join6_lu_wanted());
    set_env("BANZ_DSV41_EP4_JOIN6_LU", "1");
    CHECK(dd::ep4_join6_lu_wanted());
    set_env("BANZ_DSV41_EP4_JOIN6_LU", nullptr);

    CHECK(dd::ep4_join6_lu_refusal(lu_facts()).empty());
    auto f = lu_facts();
    f.join6_wanted = false;
    CHECK(dd::ep4_join6_lu_refusal(f).find("BANZ_DSV41_EP4_JOIN6=1") != std::string::npos);
    f = lu_facts();
    f.stage_counts = true;  // the pack has a K-permuted counting build
    CHECK(dd::ep4_join6_lu_refusal(f).empty());
    f = lu_facts();
    f.inter = 576u;  // the kernels have LU loops for K 5120 and 2304 only
    CHECK(dd::ep4_join6_lu_refusal(f).find("576") != std::string::npos);
    f = lu_facts();
    f.hidden = 4096u;
    CHECK(dd::ep4_join6_lu_refusal(f).find("4096") != std::string::npos);
    std::printf("[PASS] (5a) the LU pair is off by default and names what stands in its way\n");
}

// The K-permuted pack of a start that wants the stage counts is the counting build; without it the plain one, which
// writes no rows, and the caller hears so.
void test_lu_counting_pack() {
    std::vector<std::string> asked;
    bool have_counts = true;
    auto load = [&](const char* name, dd::DirectDecodeKernelEntry& e, bool) {
        asked.push_back(name);
        if (std::string(name) == dd::kEp4PackKpermCountsKernel && !have_counts) return false;
        e = entry(std::string(name) == dd::kEp4Join6LuKernel ? 0x6000 : 0x7000 + 0x100 * int(asked.size()));
        return true;
    };
    const auto  mid = entry(0x4000);
    std::string why;
    auto        f = lu_facts();
    auto        pk = live_ep4();
    pk.stage_counts = false;
    CHECK(dd::ep4_join6_lu_enable(load, f, mid, pk, why) && !pk.stage_counts && asked.size() == 2u &&
          asked[1] == dd::kEp4PackKpermKernel);
    asked.clear();
    f.stage_counts  = true;
    pk              = live_ep4();
    pk.stage_counts = true;
    CHECK(dd::ep4_join6_lu_enable(load, f, mid, pk, why) && pk.stage_counts && asked.size() == 2u &&
          asked[1] == dd::kEp4PackKpermCountsKernel);
    have_counts     = false;
    pk              = live_ep4();
    pk.stage_counts = true;
    CHECK(dd::ep4_join6_lu_enable(load, f, mid, pk, why) && !pk.stage_counts && pk.pack_qman.valid());
    f              = lu_facts();
    f.copies       = true;  // second expert copies: the pack that reads them
    pk             = live_ep4();
    asked.clear();
    CHECK(dd::ep4_join6_lu_enable(load, f, mid, pk, why) && pk.copies && !pk.stage_counts && asked.size() == 2u &&
          asked[1] == dd::kEp4PackKpermHolderKernel);
    f.stage_counts = true;
    pk             = live_ep4();
    CHECK(!dd::ep4_join6_lu_enable(load, f, mid, pk, why) && !pk.copies && why.find("both") != std::string::npos);
    std::printf("[PASS] (5c) the LU pair takes the counting pack when the stage counts are wanted\n");
}

void test_lu_apply() {
    const auto  joined = entry(0x6000);
    const auto  pack   = entry(0x7000);
    const auto  mid    = entry(0x4000);
    std::string why;
    auto        pk = live_ep4();
    CHECK(dd::ep4_join6_lu_apply({joined, pack}, mid, pk, why) && why.empty());
    CHECK(pk.pack_qman.hbm_va == 0x7000 && pk.pack_qman.join_mode == -1);
    CHECK(pk.deq_batched_f8.hbm_va == 0x6000 && pk.deq_batched_f8.join_mode == dd::kEp4Join6ModeDeq);
    CHECK(pk.sram_swiglu_f8.hbm_va == 0x6000 && pk.sram_swiglu_f8.join_mode == dd::kEp4Join6ModeSwiglu);
    CHECK(pk.shared_mid_join.hbm_va == 0x6000 && pk.mme_reduce_f8.hbm_va == 0x1200);

    const auto live = live_ep4();
    auto       p2   = live;
    CHECK(!dd::ep4_join6_lu_apply({joined, {}}, mid, p2, why) && same_ep4(p2, live) &&
          why.find(dd::kEp4PackKpermKernel) != std::string::npos);
    why.clear();
    CHECK(!dd::ep4_join6_lu_apply({{}, pack}, mid, p2, why) && same_ep4(p2, live) &&
          why.find(dd::kEp4Join6LuKernel) != std::string::npos);
    auto other_vlm      = pack;
    other_vlm.small_vlm = true;  // the pack twin must launch as the live pack does
    why.clear();
    CHECK(!dd::ep4_join6_lu_apply({joined, other_vlm}, mid, p2, why) && same_ep4(p2, live) && !why.empty());
    why.clear();
    CHECK(!dd::ep4_join6_lu_apply({joined, pack}, {}, p2, why) && same_ep4(p2, live) && !why.empty());
    std::printf("[PASS] (5b) both programs of the LU pair or neither\n");
}

}  // namespace

int main() {
    test_switch();
    test_apply();
    test_mode_word_first();
    test_chain_bank();
    test_lu_facts();
    test_lu_counting_pack();
    test_lu_apply();
    std::printf("test_dsv41_ep4_join6: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
