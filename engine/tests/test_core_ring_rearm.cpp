// Host test of the drafter ring's rearm plan (banz/core/drafts/ring_rearm.hpp). No card.
#include "banz/core/drafts/ring_rearm.hpp"

#include <cstdio>

namespace {

using banz::core::drafts::plan_ring_rearm;
int g_failures = 0;

void check(bool ok, const char* what) {
    if (ok) return;
    ++g_failures;
    std::printf("FAIL: %s\n", what);
}

void test_rearm_plan() {
    constexpr uint32_t kBlocks = 18u;
    constexpr uint32_t kTok = 128u;
    const auto same = plan_ring_rearm(40000u, 40010u, kBlocks, kTok);
    check(same.valid && !same.full && same.blocks == 1u && same.first_block == (40000u / kTok) % kBlocks,
          "a 10 token gap inside one block clears that block only");
    const auto two = plan_ring_rearm(40000u, 40100u, kBlocks, kTok);
    check(two.valid && !two.full && two.blocks == 2u && two.first_block == 312u % kBlocks,
          "a gap across a block edge clears both blocks");
    const auto wrap = plan_ring_rearm(17u * kTok + 5u, 18u * kTok + 5u, kBlocks, kTok);
    check(wrap.valid && !wrap.full && wrap.first_block == 17u && wrap.blocks == 2u,
          "a gap at the ring end wraps to block 0");
    const auto whole = plan_ring_rearm(1000u, 1000u + 17u * kTok, kBlocks, kTok);
    check(whole.valid && whole.full && whole.blocks == kBlocks, "a gap of 18 or more blocks clears the whole ring");
    const auto back = plan_ring_rearm(5000u, 4000u, kBlocks, kTok);
    check(!back.valid, "a position behind the loss point is refused");
    check(!plan_ring_rearm(0u, 10u, 0u, kTok).valid, "an empty ring is refused");
    static_assert(plan_ring_rearm(0u, 0u, 18u, 128u).blocks == 1u, "constexpr planner");
}

}  // namespace

int main() {
    test_rearm_plan();
    std::printf("test_core_ring_rearm: %s\n", g_failures == 0 ? "PASS" : "FAIL");
    return g_failures == 0 ? 0 : 1;
}
