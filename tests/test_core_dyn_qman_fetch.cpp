// The core rule for dynamic HBM QMAN stages fetched before their patch (banz/core/dyn_qman_fetch.hpp): the count is
// 2 (measured: W13 stages 0 and 1 stale on card digests, 2 to 7 never), the host check refuses a run where a stage at
// or above it waits directly on the pack signal, and the slot words are the pack kernels' bytes.
#include "banz/core/dyn_qman_fetch.hpp"

#include <array>
#include <cstdio>
#include <string>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool ok, const char* what) {
    if (ok) {
        ++g_pass;
    } else {
        ++g_fail;
        std::printf("FAIL %s\n", what);
    }
}

void test_count() {
    check(banz::core::kDynQmanEarlyFetchStages == 2u, "early fetch count is 2 (stages 0 and 1)");
}

void test_check_accepts_first_stages() {
    std::string err;
    using V = std::vector<bool>;
    check(banz::core::dyn_qman_check_early_fetch(V{true, true, false, false, false}, "ep4", &err), "ep4 order ok");
    check(err.empty(), "no message when ok");
    check(banz::core::dyn_qman_check_early_fetch(V{true}, "one", &err), "a one stage run on the pack is ok");
    check(banz::core::dyn_qman_check_early_fetch(V{}, "none", &err), "an empty run is ok");
}

void test_check_refuses_late_stage_on_pack() {
    std::string err;
    using V = std::vector<bool>;
    // The TP4 order before the cure: every W13 stage waited on the pack signal.
    check(!banz::core::dyn_qman_check_early_fetch(V(9, true), "tp4", &err), "tp4 old order refused");
    check(err.find("stage 2") != std::string::npos, "message names stage 2");
    err.clear();
    check(!banz::core::dyn_qman_check_early_fetch(V{true, false, false, true}, "x", &err), "stage 3 on pack refused");
    check(err.find("stage 3") != std::string::npos && err.find("x: ") == 0u, "message names run and stage 3");
    err.clear();
    check(!banz::core::dyn_qman_check_early_fetch(V{false, false, false}, "y", &err), "run with no pack wait refused");
    check(!err.empty(), "message when no stage waits on the pack");
}

void test_slot_words() {
    std::array<uint32_t, 16> s{};
    banz::core::dyn_qman_put_mme_exec(s.data(), 0x1122334455ULL, 0x66778899AAULL, 0xBBCCDDEEFF00ULL);
    const std::array<uint32_t, 16> want = {4u,          0x82B00800u, 0u,          0u,
                                           0x22334455u, 0x11u,       0x778899AAu, 0x66u,
                                           0xDDEEFF00u, 0xBBCCu,     0u,          0x8A000000u,
                                           0x3FFu,      0x81B00400u, 0u,          0x8A000000u};
    check(s == want, "MME active slot words equal the pack kernels' lanes 0 to 15");
    std::array<uint32_t, 64> t{};
    banz::core::dyn_qman_put_tpc_exec(t.data());
    bool rest_nop = true;
    for (size_t i = 4u; i < 64u; i += 2u) rest_nop = rest_nop && t[i] == 0u && t[i + 1u] == 0x8A000000u;
    check(t[0] == 1u && t[1] == 0x81BD9800u && t[2] == 0u && t[3] == 0xAA000000u && rest_nop,
          "TPC trigger window equals the pack kernels' v_tpc_exec");
}

}  // namespace

int main() {
    test_count();
    test_check_accepts_first_stages();
    test_check_refuses_late_stage_on_pack();
    test_slot_words();
    std::printf("SUMMARY test_core_dyn_qman_fetch: PASS=%d FAIL=%d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
