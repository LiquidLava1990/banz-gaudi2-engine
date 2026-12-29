// SPDX-License-Identifier: Apache-2.0
// Host test of banz/core/experts/join6_plan.hpp and the slot counts of banz/core/direct/pingpong_rows.hpp on a made up
// shape: a joined program goes in whole or not at all, a K permuted one only with its pack.
#include "banz/core/experts/join6_plan.hpp"

#include <cstdio>

namespace {

namespace ex = banz::core::experts;
namespace dd = banz::core::direct;

int g_fail = 0;
#define CHECK(c) ((c) ? void() : (++g_fail, void(std::fprintf(stderr, "[FAIL] line %d: %s\n", __LINE__, #c))))

struct ToyShape {
    static constexpr uint32_t kMinKSram = 4u, kKSram = 12u;
};

ex::JoinKernel kernel(uint64_t va, bool small_vlm = false) {
    ex::JoinKernel k{};
    k.hbm_va    = va;
    k.small_vlm = small_vlm;
    return k;
}

ex::JoinKernels live() {
    ex::JoinKernels pk{};
    pk.pack_qman      = kernel(0x10);
    pk.deq_batched_f8 = kernel(0x20);
    pk.sram_swiglu_f8 = kernel(0x30);
    return pk;
}

bool untouched(const ex::JoinKernels& pk) {
    return pk.pack_qman.hbm_va == 0x10 && pk.deq_batched_f8.hbm_va == 0x20 && pk.sram_swiglu_f8.hbm_va == 0x30 &&
           pk.deq_batched_f8.join_mode == -1 && !pk.shared_mid_join.valid();
}

void test_join() {
    auto pk = live();
    CHECK(ex::join6_apply(kernel(0x90), kernel(0x40), pk));
    CHECK(pk.deq_batched_f8.hbm_va == 0x90 && pk.deq_batched_f8.join_mode == ex::kJoin6ModeUnpack);
    CHECK(pk.sram_swiglu_f8.hbm_va == 0x90 && pk.sram_swiglu_f8.join_mode == ex::kJoin6ModeSwiglu);
    CHECK(pk.shared_mid_join.hbm_va == 0x90 && pk.shared_mid_join.join_mode == ex::kJoin6ModeMid);
    CHECK(pk.pack_qman.hbm_va == 0x10);
    CHECK(!ex::join6_apply(kernel(0x91), kernel(0x40), pk) && pk.deq_batched_f8.hbm_va == 0x90);  // joined once already
    pk = live();
    CHECK(!ex::join6_apply({}, kernel(0x40), pk) && untouched(pk));
    CHECK(!ex::join6_apply(kernel(0x90), {}, pk) && untouched(pk));
    CHECK(!ex::join6_apply(kernel(0x90, true), kernel(0x40), pk) && untouched(pk));
    CHECK(!ex::join6_apply(ex::join6_form(kernel(0x90), 0), kernel(0x40), pk) && untouched(pk));
}

void test_pair() {
    using F = ex::Join6PairFault;
    auto pk = live();
    CHECK(ex::join6_pair_apply(kernel(0x90), {}, kernel(0x40), pk) == F::pack && untouched(pk));
    CHECK(ex::join6_pair_apply(kernel(0x90), kernel(0xA0, true), kernel(0x40), pk) == F::pack && untouched(pk));
    CHECK(ex::join6_pair_apply({}, kernel(0xA0), kernel(0x40), pk) == F::joined && untouched(pk));
    CHECK(ex::join6_pair_apply(kernel(0x90), kernel(0xA0), kernel(0x40), pk) == F::none);
    CHECK(pk.pack_qman.hbm_va == 0xA0 && pk.pack_qman.join_mode == -1 && pk.sram_swiglu_f8.hbm_va == 0x90);
}

void test_slots() {
    for (const char* bad : {"", "x", "8x", "7", "2", "14", "-8"}) CHECK(dd::pingpong_ksram_from_text<ToyShape>(bad, 6u) == 6u);
    CHECK(dd::pingpong_ksram_from_text<ToyShape>(nullptr, 6u) == 6u && dd::pingpong_ksram_from_text<ToyShape>("12", 6u) == 12u);
    CHECK(dd::pingpong_fallback_ksram_from_text<ToyShape>("12", 6u) == 12u);
    for (const char* none : {"6", "4", "14", "0", ""}) CHECK(dd::pingpong_fallback_ksram_from_text<ToyShape>(none, 6u) == 0u);
    CHECK(dd::pingpong_fallback_ksram_from_text<ToyShape>(nullptr, 6u) == 0u);
}

}  // namespace

int main() {
    test_join();
    test_pair();
    test_slots();
    std::printf("core join6 plan: %d failed\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
