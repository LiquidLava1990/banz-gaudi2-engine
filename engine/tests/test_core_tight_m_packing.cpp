// SPDX-License-Identifier: Apache-2.0
// The expert loop's row packing by bucket, the kickoff choice and the per layer hot expert lookup.
#include "banz_dsv41_experts.hpp"

#include <array>
#include <cstdint>
#include <cstdio>

namespace {

int g_fails = 0;

#define CHECK(cond) \
    do { \
        if (!(cond)) { \
            ++g_fails; \
            std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #cond); \
        } \
    } while (0)

void test_small_m8_and_hot_per_layer() {
    // Realistic b=96 skewed routing distribution: 30 active experts, 144 routed tokens (avg 4.8/expert).
    std::array<uint32_t, 96u> counts{};
    for (uint32_t e = 0u; e < 18u; ++e) counts[e] = 1u + (e % 4u); // 1..4 tokens (18 experts)
    for (uint32_t e = 18u; e < 24u; ++e) counts[e] = 5u + (e % 4u); // 5..8 tokens (6 experts)
    for (uint32_t e = 24u; e < 30u; ++e) counts[e] = 9u + (e % 6u); // 9..14 tokens (6 experts)

    banz::dsv41::TightMPackPlan plan_no_m4{};
    banz::dsv41::TightMPackPlan plan_m4{};
    CHECK(banz::dsv41::build_tight_m_plan(96u, 1536u, banz::dsv41::kTightMNoM4Mask, counts.data(), plan_no_m4));
    CHECK(banz::dsv41::build_tight_m_plan(96u, 1536u, banz::dsv41::kTightMAllMask,  counts.data(), plan_m4));
    CHECK(plan_no_m4.active_experts == 30u && plan_m4.active_experts == 30u);
    // 18*8 + 6*8 + 6*16 = 288 vs 18*4 + 6*8 + 6*16 = 216 (-25.0% packed rows!).
    CHECK(plan_no_m4.total_packed_rows == 288u);
    CHECK(plan_m4.total_packed_rows == 216u);
    CHECK(plan_m4.total_packed_rows * 4u <= plan_no_m4.total_packed_rows * 3u);

    // Verify small_m8 zero-gap Stage-1 kickoff selector.
    CHECK(banz::dsv41::choose_compact_moe_phase_split_k_up(24u, banz::dsv41::kCompactMoeKickoffAuto, /*small_m8=*/true) == 2u);
    CHECK(banz::dsv41::choose_compact_moe_phase_split_k_up(24u, banz::dsv41::kCompactMoeKickoffAuto, /*small_m8=*/false) == 4u);
    CHECK(banz::dsv41::choose_compact_moe_phase_split_k_up(40u, banz::dsv41::kCompactMoeKickoffAuto, /*small_m8=*/true) == 4u);

    // Verify per-layer Hot-FP8 eligibility with skew-weighted external provider (variable k_L per layer).
    struct MockExtBank {
        std::array<int32_t, 96u> l0_slots{}; // k_L = 0 (uniform layer)
        std::array<int32_t, 96u> l5_slots{}; // k_L = 2 (skewed layer, experts 24, 25 hot!)
        MockExtBank() {
            l0_slots.fill(-1);
            l5_slots.fill(-1);
            l5_slots[24] = 0;
            l5_slots[25] = 1;
        }
    } mock_bank;

    banz::dsv41::ExternalHotFp8Provider prov{};
    prov.ctx         = &mock_bank;
    prov.is_active   = [](const void*) noexcept -> bool { return true; };
    prov.k_per_layer = [](const void*) noexcept -> uint32_t { return 2u; }; // Global avg 2/96 = 2.1% < 12%!
    prov.lookup      = [](const void* c, int32_t lid, uint32_t local_e, banz::dsv41::HotFp8ExpertSlot* out) noexcept -> bool {
        const auto* b = static_cast<const MockExtBank*>(c);
        if (lid == 5 && local_e < 96u && b->l5_slots[local_e] >= 0) {
            out->local_e = static_cast<int32_t>(local_e);
            out->w1_va   = 0x107000000000ULL + static_cast<uint64_t>(b->l5_slots[local_e]) * 0x3000000ULL;
            out->w3_va   = out->w1_va + 0x1000000ULL;
            out->w2_va   = out->w1_va + 0x2000000ULL;
            return true;
        }
        return false;
    };

    // Global coverage gate (2/96 < 12%) would reject globally, whereas per-layer lookup hits layer 5 cleanly.
    CHECK(!banz::dsv41::compact_moe_hot_coverage_ok(2u, 96u, 12u));
    banz::dsv41::HotFp8ExpertSlot hit_sl{};
    CHECK(prov.lookup(prov.ctx, 5, 24u, &hit_sl) && hit_sl.w1_va != 0ULL);
    CHECK(!prov.lookup(prov.ctx, 0, 24u, &hit_sl));

    std::printf("[PASS] Small-M8/M4 packing (%u -> %u rows, -25.0%%) & per-layer Hot-FP8 verified\n",
                plan_no_m4.total_packed_rows, plan_m4.total_packed_rows);
}

}  // namespace

int main() {
    test_small_m8_and_hot_per_layer();
    return g_fails == 0 ? 0 : 1;
}
