// Host unit tests for Gaudi 2 eFuse TPC mapping (including Mod 6 spare TPC24 skew)
// and 16 KiB vs 80 KiB VLM occupancy selection policy. Pure CPU only.
#include "banz/core/tpc/efuse_tpc_map.hpp"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace {

int g_checks = 0;
int g_fails  = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_fails;
        std::printf("[FAIL] %s\n", what.c_str());
    }
}

void test_clean_all_enabled() {
    using namespace banz::core::tpc;
    EfuseTpcMap map{};
    std::string err;

    // 24 primaries enabled, spare TPC24 parked (0x00FFFFFF / cpucp binning 0x01000000).
    check(from_cpucp_binning_mask(0x01000000ULL, map, &err), "clean cpucp mask accepted");
    check(map.raw_enabled_mask == kGaudi2PrimaryMask24, "clean cpucp enabled mask is 0x00FFFFFF");
    check(map.is_clean_identity(), "clean die reports identity");
    check(!map.spare_available && !map.spare_active, "clean die spare parked");
    check(map.active_count == 24u, "clean die active_count == 24");
    check(!map.has_dcore_skew(), "clean die has no skew");
    check(map.dcore_active_counts == std::array<uint8_t, 4>{6u, 6u, 6u, 6u}, "clean die 6/6/6/6");

    std::array<uint8_t, kGaudi2PrimaryTpcs> phys{};
    check(build_logical_to_physical(map, 24u, true, EfuseMapOrder::kSpareReplacesSlot, phys, &err),
          "clean 24-worker map succeeds");
    for (uint32_t i = 0u; i < 24u; ++i) {
        check(phys[i] == i, "clean identity idx " + std::to_string(i));
    }

    // All 25 bits enabled (0x01FFFFFF / cpucp binning 0x00000000) still yields 24-worker identity.
    check(from_enabled_mask(kGaudi2ValidPhysicalMask25, map, &err), "all-25 enabled mask accepted");
    check(map.is_clean_identity(), "all-25 mask reports identity");
    check(map.spare_available && !map.spare_active, "all-25 spare available but parked");
    check(map.active_count == 24u, "all-25 active_count == 24");
    check(!map.has_dcore_skew(), "all-25 no skew");
    check(build_logical_to_physical(map, 24u, true, EfuseMapOrder::kUnderloadedDcoreFirst, phys, &err),
          "all-25 underloaded order identity");
    for (uint32_t i = 0u; i < 24u; ++i) {
        check(phys[i] == i, "all-25 identity idx " + std::to_string(i));
    }
}

void test_mod6_spare_tpc24_skew() {
    using namespace banz::core::tpc;
    EfuseTpcMap map{};
    std::string err;

    // Live Mod 6 eFuse signature: primary TPC6 fused off, spare TPC24 (DCORE0_TPC6) active.
    constexpr uint64_t kMod6BinningMask = 0x00000040ULL;
    constexpr uint64_t kMod6EnabledMask = 0x01FFFFBFULL;
    check(from_cpucp_binning_mask(kMod6BinningMask, map, &err), "mod6 cpucp mask accepted");
    check(map.raw_enabled_mask == kMod6EnabledMask, "mod6 enabled mask matches complement");
    check(!map.is_clean_identity(), "mod6 is not clean identity");
    check(map.spare_available && map.spare_active, "mod6 spare TPC24 active");
    check(map.disabled_primary_count == 1u, "mod6 has 1 disabled primary");
    check(map.binned_primary_tpc == 6, "mod6 binned_primary_tpc == 6");
    check(map.active_count == 24u, "mod6 active_count == 24 with spare");
    check(map.has_dcore_skew(), "mod6 has DCORE skew");
    check(map.dcore_skew() == 2u, "mod6 skew magnitude is 7 - 5 == 2");
    check(map.underloaded_dcore == 1, "mod6 underloaded_dcore == 1");
    check(map.overloaded_dcore == 0, "mod6 overloaded_dcore == 0");
    check(map.preferred_tpc_start == 7u, "mod6 preferred_tpc_start == 7");
    check(map.dcore_active_counts == std::array<uint8_t, 4>{7u, 5u, 6u, 6u}, "mod6 counts 7/5/6/6");
    check(physical_dcore_of(kGaudi2SpareTpcId) == 0, "spare TPC24 belongs to DCORE0");
    check(map.dcore_weight_ratio(0u) == 60u && map.dcore_weight_ratio(1u) == 84u &&
              map.dcore_weight_ratio(2u) == 70u && map.dcore_weight_ratio(3u) == 70u,
          "mod6 exact inverse-capacity weights 60:84:70:70 (30:42:35)");

    // kSpareReplacesSlot: logical 6 -> physical TPC24, all other i -> i.
    std::array<uint8_t, kGaudi2PrimaryTpcs> phys{};
    check(build_logical_to_physical(map, 24u, true, EfuseMapOrder::kSpareReplacesSlot, phys, &err),
          "mod6 spare-replaces-slot 24 workers");
    std::array<bool, kGaudi2MaxPhysicalTpcs> seen{};
    for (uint32_t i = 0u; i < 24u; ++i) {
        const uint8_t expect = (i == 6u) ? static_cast<uint8_t>(kGaudi2SpareTpcId) : static_cast<uint8_t>(i);
        check(phys[i] == expect, "mod6 slot map idx " + std::to_string(i));
        check(phys[i] != 6u, "mod6 never emits fused TPC6");
        check(!seen[phys[i]], "mod6 unique physical TPC");
        seen[phys[i]] = true;
    }

    // kPhysicalAscending: 0..5, 7..23, 24.
    check(build_logical_to_physical(map, 24u, true, EfuseMapOrder::kPhysicalAscending, phys, &err),
          "mod6 ascending 24 workers");
    check(phys[5] == 5u && phys[6] == 7u && phys[22] == 23u && phys[23] == 24u,
          "mod6 ascending skips 6 and appends 24");

    // kUnderloadedDcoreFirst: partial-width launch avoids DCORE0 (7 TPCs + TPC24).
    check(build_logical_to_physical(map, 17u, true, EfuseMapOrder::kUnderloadedDcoreFirst, phys, &err),
          "mod6 underloaded-first 17 workers");
    check(phys[0] == 7u, "mod6 underloaded-first starts at TPC7");
    for (uint32_t i = 0u; i < 17u; ++i) {
        check(physical_dcore_of(phys[i]) != 0, "mod6 17-worker launch avoids DCORE0/TPC24");
    }
    check(build_logical_to_physical(map, 24u, true, EfuseMapOrder::kUnderloadedDcoreFirst, phys, &err),
          "mod6 underloaded-first 24 workers");
    check(phys[23] == 24u, "mod6 underloaded-first places spare TPC24 last");

    // Defect in DCORE0 (primary TPC3 fused off, TPC24 active): DCORE0 stays 6, no skew.
    check(from_cpucp_binning_mask(1ULL << 3, map, &err), "dcore0 defect accepted");
    check(map.dcore_active_counts == std::array<uint8_t, 4>{6u, 6u, 6u, 6u}, "dcore0 defect balanced 6/6/6/6");
    check(!map.has_dcore_skew(), "dcore0 defect has no skew");
    check(map.binned_primary_tpc == 3, "dcore0 defect binned_primary_tpc == 3");
}

void test_multi_defect_and_out_of_range() {
    using namespace banz::core::tpc;
    EfuseTpcMap map{};
    std::string err;

    // 2 primary TPCs fused off (6 and 13), spare TPC24 active -> 23 enabled physical TPCs.
    constexpr uint64_t kTwoDefectsWithSpare = (1ULL << 6) | (1ULL << 13);
    check(from_cpucp_binning_mask(kTwoDefectsWithSpare, map, &err), "multi-defect with spare accepted");
    check(map.disabled_primary_count == 2u, "multi-defect disabled_primary_count == 2");
    check(map.spare_active, "multi-defect spare active");
    check(map.binned_primary_tpc == -1, "multi-defect not single-binned");
    check(map.active_count == 23u, "multi-defect active_count == 23");
    check(map.dcore_active_counts == std::array<uint8_t, 4>{7u, 5u, 5u, 6u}, "multi-defect counts 7/5/5/6");
    check(map.has_dcore_skew(), "multi-defect reports skew");

    std::array<uint8_t, kGaudi2PrimaryTpcs> phys{};
    check(!build_logical_to_physical(map, 24u, true, EfuseMapOrder::kSpareReplacesSlot, phys, &err),
          "multi-defect rejects 24 workers when only 23 active");
    check(build_logical_to_physical(map, 23u, true, EfuseMapOrder::kSpareReplacesSlot, phys, &err),
          "multi-defect accepts 23 workers");
    std::array<bool, kGaudi2MaxPhysicalTpcs> seen{};
    for (uint32_t i = 0u; i < 23u; ++i) {
        check(phys[i] != 6u && phys[i] != 13u, "multi-defect never emits fused TPC");
        check(!seen[phys[i]], "multi-defect unique physical TPC");
        seen[phys[i]] = true;
    }
    check(phys[6] == kGaudi2SpareTpcId, "multi-defect places spare TPC24 in first fused slot");

    // 1 primary fused off (6) AND spare TPC24 also fused off -> 23 enabled, no spare.
    check(from_cpucp_binning_mask((1ULL << 6) | (1ULL << 24), map, &err), "defect + fused spare accepted");
    check(!map.spare_available && !map.spare_active, "fused spare inactive");
    check(map.active_count == 23u, "defect + fused spare active_count == 23");
    check(map.dcore_active_counts == std::array<uint8_t, 4>{6u, 5u, 6u, 6u}, "defect + fused spare counts 6/5/6/6");
    check(build_logical_to_physical(map, 23u, true, EfuseMapOrder::kPhysicalAscending, phys, &err),
          "defect + fused spare accepts 23 workers");
    for (uint32_t i = 0u; i < 23u; ++i) {
        check(phys[i] != 6u && phys[i] != 24u, "defect + fused spare never emits 6 or 24");
    }

    // All-zero enabled mask: valid encoding, 0 active TPCs, rejects any worker request.
    check(from_enabled_mask(0ULL, map, &err), "zero enabled mask valid encoding");
    check(map.active_count == 0u, "zero enabled mask active_count == 0");
    check(!build_logical_to_physical(map, 1u, true, EfuseMapOrder::kPhysicalAscending, phys, &err),
          "zero enabled mask rejects 1 worker");

    // Out-of-range masks (bits >= 25 set) rejected cleanly.
    check(!from_enabled_mask(1ULL << 25, map, &err), "enabled mask bit 25 rejected");
    check(!from_enabled_mask(0xFFFFFFFFULL, map, &err), "enabled mask 32-bit all-ones rejected");
    check(!from_cpucp_binning_mask(1ULL << 25, map, &err), "binning mask bit 25 rejected");
    check(!from_cpucp_binning_mask(1ULL << 63, map, &err), "binning mask bit 63 rejected");

    // Invalid worker counts rejected.
    check(from_enabled_mask(kGaudi2PrimaryMask24, map, &err), "restore clean map");
    check(!build_logical_to_physical(map, 0u, true, EfuseMapOrder::kPhysicalAscending, phys, &err),
          "worker_count 0 rejected");
    check(!build_logical_to_physical(map, 25u, true, EfuseMapOrder::kPhysicalAscending, phys, &err),
          "worker_count 25 rejected");
}

void test_switch_off_identity() {
    using namespace banz::core::tpc;
    EfuseTpcMap map{};
    std::string err;

    // Even on a Mod 6 defect mask or multi-defect mask, switch off returns strict identity.
    check(from_cpucp_binning_mask(0x00002040ULL, map, &err), "load multi-defect map");
    std::array<uint8_t, kGaudi2PrimaryTpcs> phys{};
    check(build_logical_to_physical(map, 24u, false, EfuseMapOrder::kUnderloadedDcoreFirst, phys, &err),
          "switch off succeeds with identity");
    for (uint32_t i = 0u; i < 24u; ++i) {
        check(phys[i] == i, "switch off identity idx " + std::to_string(i));
    }

    uint8_t single = 255u;
    check(map_logical_tpc(0x01FFFFBFULL, 6u, 24u, false, EfuseMapOrder::kSpareReplacesSlot, single, &err),
          "map_logical_tpc switch off");
    check(single == 6u, "map_logical_tpc switch off returns logical idx 6");

    check(map_logical_tpc(0x01FFFFBFULL, 6u, 24u, true, EfuseMapOrder::kSpareReplacesSlot, single, &err),
          "map_logical_tpc switch on");
    check(single == 24u, "map_logical_tpc switch on maps 6 -> TPC24");

    check(!map_logical_tpc(0x01FFFFBFULL, 24u, 24u, true, EfuseMapOrder::kSpareReplacesSlot, single, &err),
          "map_logical_tpc rejects logical_idx >= worker_count");

    // Env parser checks (default off).
    check(!parse_efuse_bool_env(nullptr), "env nullptr is off");
    check(!parse_efuse_bool_env(""), "env empty is off");
    check(!parse_efuse_bool_env("0"), "env 0 is off");
    check(!parse_efuse_bool_env("off"), "env off is off");
    check(parse_efuse_bool_env("1"), "env 1 is on");
    check(parse_efuse_bool_env("true"), "env true is on");
    check(!efuse_tpc_map_env_enabled(), "BANZ_CORE_EFUSE_TPC_MAP unset defaults off");
}

void test_vlm_16k_vs_80k_policy() {
    using namespace banz::core::tpc;
    VlmBudgetPolicy policy{};
    std::string err;

    // Default / unset env is off-by-default (auto max valid tier).
    check(parse_vlm_budget_kb_env(nullptr, policy, &err) && !policy.enabled, "vlm env nullptr disabled");
    check(parse_vlm_budget_kb_env("0", policy, &err) && !policy.enabled, "vlm env 0 disabled");
    check(parse_vlm_budget_kb_env("auto", policy, &err) && !policy.enabled, "vlm env auto disabled");
    check(read_vlm_budget_policy_from_env(policy, &err) && !policy.enabled,
          "BANZ_CORE_VLM_BUDGET_KB unset defaults disabled");

    // Auto mode selects 80 KiB for pure VPU, 16 KiB for SFU, rejecting over-budget kernels.
    VlmSelection s = select_vlm_tier(64u * 1024u, false, policy, &err);
    check(s.accepted && !s.small_vlm && s.active_budget_kb == 80u && s.headroom_bytes == 16u * 1024u,
          "auto pure VPU 64 KiB picks 80 KiB tier");
    s = select_vlm_tier(kGaudi2LargeVlmBytes, false, policy, &err);
    check(s.accepted && !s.small_vlm && s.headroom_bytes == 0u, "auto pure VPU exact 80 KiB accepted");
    s = select_vlm_tier(kGaudi2LargeVlmBytes + 1u, false, policy, &err);
    check(!s.accepted, "auto pure VPU 80 KiB + 1 B rejected");

    s = select_vlm_tier(12u * 1024u, true, policy, &err);
    check(s.accepted && s.small_vlm && s.active_budget_kb == 16u && s.headroom_bytes == 4u * 1024u,
          "auto SFU 12 KiB picks 16 KiB tier");
    s = select_vlm_tier(kGaudi2SmallVlmBytes + 1u, true, policy, &err);
    check(!s.accepted, "auto SFU 16 KiB + 1 B rejected");

    // Explicit 16 KiB cap.
    check(parse_vlm_budget_kb_env("16", policy, &err) && policy.enabled && policy.budget_kb == 16u,
          "vlm env 16 accepted");
    s = select_vlm_tier(kGaudi2SmallVlmBytes, false, policy, &err);
    check(s.accepted && s.small_vlm && s.active_budget_kb == 16u, "pin 16 KiB accepts exact 16 KiB pure VPU");
    s = select_vlm_tier(kGaudi2SmallVlmBytes + 1u, false, policy, &err);
    check(!s.accepted, "pin 16 KiB rejects 16 KiB + 1 B pure VPU");
    s = select_vlm_tier(kGaudi2SmallVlmBytes, true, policy, &err);
    check(s.accepted && s.small_vlm, "pin 16 KiB accepts exact 16 KiB SFU");

    // Explicit 80 KiB cap rejects SFU kernels that require 16 KiB small_vlm.
    check(parse_vlm_budget_kb_env("80", policy, &err) && policy.enabled && policy.budget_kb == 80u,
          "vlm env 80 accepted");
    s = select_vlm_tier(4096u, true, policy, &err);
    check(!s.accepted, "pin 80 KiB rejects SFU kernel");
    s = select_vlm_tier(kGaudi2LargeVlmBytes, false, policy, &err);
    check(s.accepted && !s.small_vlm && s.active_budget_kb == 80u, "pin 80 KiB accepts exact 80 KiB pure VPU");
    s = select_vlm_tier(kGaudi2LargeVlmBytes + 1u, false, policy, &err);
    check(!s.accepted, "pin 80 KiB rejects 80 KiB + 1 B pure VPU");

    // Invalid env values rejected cleanly.
    check(!parse_vlm_budget_kb_env("32", policy, &err), "vlm env 32 rejected");
    check(!parse_vlm_budget_kb_env("64", policy, &err), "vlm env 64 rejected");
    check(!parse_vlm_budget_kb_env("128", policy, &err), "vlm env 128 rejected");
    check(!parse_vlm_budget_kb_env("bogus", policy, &err), "vlm env bogus rejected");
}

}  // namespace

int main() {
    test_clean_all_enabled();
    test_mod6_spare_tpc24_skew();
    test_multi_defect_and_out_of_range();
    test_switch_off_identity();
    test_vlm_16k_vs_80k_policy();
    std::printf("test_core_efuse_tpc_map: %d checks, %d failures\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}

