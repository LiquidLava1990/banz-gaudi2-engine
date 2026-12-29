#pragma once

// Pure-header Gaudi 2 eFuse TPC mapping and 16K vs 80K VLM occupancy selector.
//
// Both controls are off by default:
//   - BANZ_CORE_EFUSE_TPC_MAP=1 : enable eFuse-aware logical-to-physical TPC mapping
//                                 (including spare TPC24 on DCORE0_TPC6 skew handling).
//   - BANZ_CORE_VLM_BUDGET_KB   : optional explicit VLM tier cap (16 or 80 KiB).
//
// Gaudi 2 physical topology:
//   - 4 DCOREs (DCORE0..DCORE3), 6 primary TPCs per DCORE (IDs 0..23).
//   - 1 physical spare TPC24 (ID 24), physically located on DCORE0_TPC6.
//   - cpucp_info.tpc_binning_mask (HL_INFO_DEV_SIGNED): bit i == 1 means fused off.
//     Bit 24 set with bits 0..23 clear (0x01000000) is a clean 24/24 primary die with
//     spare TPC24 parked. Bit 24 clear with bit b in [6..23] set substitutes TPC24 on
//     DCORE0, producing 7 physical TPCs on DCORE0 and 5 on DCORE(b / 6).
//   - Enabled mask convention: bit i == 1 means physical TPC i is enabled.
//     The two encodings are exact complements over bits [0..24]:
//     enabled_mask == (~binning_mask) & kGaudi2ValidPhysicalMask25.
//
// Gaudi 2 VLM tiers (QM_KERNEL_CONFIG bit [0], small_vlm):
//   - small_vlm = 1 : 16 KiB VLM (required when .tpc_metadata[4] special_function_used != 0).
//   - small_vlm = 0 : 80 KiB VLM (pure VPU kernels with no SFU/LUT reservation).

#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>

namespace banz::core::tpc {

inline constexpr uint32_t kGaudi2DcoreCount          = 4u;
inline constexpr uint32_t kGaudi2TpcsPerDcore        = 6u;
inline constexpr uint32_t kGaudi2PrimaryTpcs         = kGaudi2DcoreCount * kGaudi2TpcsPerDcore; // 24
inline constexpr uint32_t kGaudi2SpareTpcId          = 24u; // DCORE0_TPC6
inline constexpr uint32_t kGaudi2MaxPhysicalTpcs     = 25u;
inline constexpr uint64_t kGaudi2PrimaryMask24       = 0x00FFFFFFULL;
inline constexpr uint64_t kGaudi2ValidPhysicalMask25 = 0x01FFFFFFULL;
inline constexpr uint32_t kGaudi2DcoreWeightLcm      = 420u; // lcm(1..7); yields 60:70:84 (== 30:35:42) for 7:6:5

inline constexpr uint32_t kGaudi2SmallVlmKb          = 16u;
inline constexpr uint32_t kGaudi2LargeVlmKb          = 80u;
inline constexpr uint32_t kGaudi2SmallVlmBytes       = kGaudi2SmallVlmKb * 1024u;
inline constexpr uint32_t kGaudi2LargeVlmBytes       = kGaudi2LargeVlmKb * 1024u;

enum class EfuseMapOrder : uint8_t {
    kSpareReplacesSlot     = 0, // Substitute TPC24 at the first disabled primary slot (Mod 6: 6 -> 24)
    kPhysicalAscending     = 1, // Enabled primaries ascending, then spare TPC24 if active
    kUnderloadedDcoreFirst = 2, // Fill least-loaded DCOREs first, deferring DCORE0 7-TPC cluster
};

struct EfuseTpcMap {
    uint64_t raw_enabled_mask       = kGaudi2PrimaryMask24;
    uint64_t raw_binning_mask       = (1ULL << kGaudi2SpareTpcId);
    bool     spare_available        = false; // Bit 24 enabled
    bool     spare_active           = false; // Bit 24 enabled and >= 1 primary disabled
    uint8_t  disabled_primary_count = 0u;    // Number of clear bits in [0..23]
    uint8_t  active_count           = kGaudi2PrimaryTpcs;
    int8_t   binned_primary_tpc     = -1;    // Single fused primary 0..23 with spare active, else -1
    int8_t   underloaded_dcore      = -1;    // DCORE with min active count when skewed, else -1
    int8_t   overloaded_dcore       = -1;    // DCORE with max active count when skewed, else -1
    uint8_t  preferred_tpc_start    = 0u;    // First enabled primary TPC in underloaded DCORE when skewed
    std::array<uint8_t, kGaudi2DcoreCount> dcore_active_counts{6u, 6u, 6u, 6u};

    constexpr bool is_clean_identity() const noexcept {
        return disabled_primary_count == 0u;
    }

    constexpr bool has_dcore_skew() const noexcept {
        uint8_t lo = dcore_active_counts[0];
        uint8_t hi = dcore_active_counts[0];
        for (uint32_t d = 1u; d < kGaudi2DcoreCount; ++d) {
            if (dcore_active_counts[d] < lo) lo = dcore_active_counts[d];
            if (dcore_active_counts[d] > hi) hi = dcore_active_counts[d];
        }
        return lo < hi;
    }

    constexpr uint8_t dcore_skew() const noexcept {
        uint8_t lo = dcore_active_counts[0];
        uint8_t hi = dcore_active_counts[0];
        for (uint32_t d = 1u; d < kGaudi2DcoreCount; ++d) {
            if (dcore_active_counts[d] < lo) lo = dcore_active_counts[d];
            if (dcore_active_counts[d] > hi) hi = dcore_active_counts[d];
        }
        return static_cast<uint8_t>(hi - lo);
    }

    constexpr bool is_physical_enabled(uint32_t phys_tpc) const noexcept {
        if (phys_tpc >= kGaudi2MaxPhysicalTpcs) return false;
        return ((raw_enabled_mask >> phys_tpc) & 1ULL) != 0ULL;
    }

    // Exact inverse-capacity integer weight for a physical DCORE (0..3).
    // On a Mod 6 die ({7, 5, 6, 6}), returns {60, 84, 70, 70} (ratio 30:42:35).
    constexpr uint32_t dcore_weight_ratio(uint32_t dcore) const noexcept {
        if (dcore >= kGaudi2DcoreCount) return 0u;
        const uint8_t count = dcore_active_counts[dcore];
        if (count == 0u) return 0u;
        return kGaudi2DcoreWeightLcm / static_cast<uint32_t>(count);
    }
};

inline constexpr bool efuse_enabled_mask_is_valid(uint64_t enabled_mask) noexcept {
    return (enabled_mask & ~kGaudi2ValidPhysicalMask25) == 0ULL;
}

inline constexpr bool efuse_binning_mask_is_valid(uint64_t binning_mask) noexcept {
    return (binning_mask & ~kGaudi2ValidPhysicalMask25) == 0ULL;
}

// Physical DCORE owning a Gaudi 2 TPC ID: 0..3 for primaries 0..23, 0 for spare TPC24, -1 if invalid.
inline constexpr int8_t physical_dcore_of(uint32_t phys_tpc) noexcept {
    if (phys_tpc == kGaudi2SpareTpcId) return 0;
    if (phys_tpc < kGaudi2PrimaryTpcs) return static_cast<int8_t>(phys_tpc / kGaudi2TpcsPerDcore);
    return -1;
}

inline bool set_err(std::string* err, const char* msg) {
    if (err != nullptr) *err = msg;
    return false;
}

// Build an EfuseTpcMap from a 25-bit enabled mask (bit i == 1 means physical TPC i is enabled).
inline bool from_enabled_mask(uint64_t enabled_mask,
                              EfuseTpcMap& out,
                              std::string* err = nullptr) {
    if (!efuse_enabled_mask_is_valid(enabled_mask)) {
        return set_err(err, "out-of-range eFuse enabled mask: bits above TPC24 set");
    }

    EfuseTpcMap m{};
    m.raw_enabled_mask    = enabled_mask;
    m.raw_binning_mask    = (~enabled_mask) & kGaudi2ValidPhysicalMask25;
    m.spare_available     = ((enabled_mask & (1ULL << kGaudi2SpareTpcId)) != 0ULL);
    m.dcore_active_counts = {0u, 0u, 0u, 0u};

    uint8_t disabled_prim  = 0u;
    int8_t  first_disabled = -1;
    uint8_t enabled_prim   = 0u;
    for (uint32_t t = 0u; t < kGaudi2PrimaryTpcs; ++t) {
        if (((enabled_mask >> t) & 1ULL) != 0ULL) {
            ++enabled_prim;
            ++m.dcore_active_counts[t / kGaudi2TpcsPerDcore];
        } else {
            ++disabled_prim;
            if (first_disabled < 0) first_disabled = static_cast<int8_t>(t);
        }
    }

    m.disabled_primary_count = disabled_prim;
    m.spare_active           = (m.spare_available && disabled_prim > 0u);
    if (m.spare_active) {
        // Spare TPC24 is physically located on DCORE0_TPC6.
        ++m.dcore_active_counts[0];
        m.active_count = static_cast<uint8_t>(enabled_prim + 1u);
    } else {
        m.active_count = enabled_prim;
    }

    if (disabled_prim == 1u && m.spare_active) {
        m.binned_primary_tpc = first_disabled;
    }

    if (m.has_dcore_skew()) {
        uint8_t lo = m.dcore_active_counts[0];
        uint8_t hi = m.dcore_active_counts[0];
        int8_t  lo_dc = 0;
        int8_t  hi_dc = 0;
        for (uint32_t d = 1u; d < kGaudi2DcoreCount; ++d) {
            if (m.dcore_active_counts[d] < lo) {
                lo = m.dcore_active_counts[d];
                lo_dc = static_cast<int8_t>(d);
            }
            if (m.dcore_active_counts[d] > hi) {
                hi = m.dcore_active_counts[d];
                hi_dc = static_cast<int8_t>(d);
            }
        }
        m.underloaded_dcore = lo_dc;
        m.overloaded_dcore  = hi_dc;

        const uint32_t base = static_cast<uint32_t>(lo_dc) * kGaudi2TpcsPerDcore;
        for (uint32_t k = 0u; k < kGaudi2TpcsPerDcore; ++k) {
            const uint32_t cand = base + k;
            if (((enabled_mask >> cand) & 1ULL) != 0ULL) {
                m.preferred_tpc_start = static_cast<uint8_t>(cand);
                break;
            }
        }
    }

    out = m;
    return true;
}

// Build an EfuseTpcMap from cpucp_info.tpc_binning_mask (bit i == 1 means fused off).
inline bool from_cpucp_binning_mask(uint64_t raw_binning_mask,
                                    EfuseTpcMap& out,
                                    std::string* err = nullptr) {
    if (!efuse_binning_mask_is_valid(raw_binning_mask)) {
        return set_err(err, "out-of-range eFuse binning mask: bits above TPC24 set");
    }
    const uint64_t enabled_mask = (~raw_binning_mask) & kGaudi2ValidPhysicalMask25;
    return from_enabled_mask(enabled_mask, out, err);
}

inline bool parse_efuse_bool_env(const char* raw) noexcept {
    if (raw == nullptr || raw[0] == '\0') return false;
    for (const char* on : {"1", "true", "TRUE", "on", "ON", "yes", "YES"}) {
        if (std::strcmp(raw, on) == 0) return true;
    }
    return false;
}

// Runtime toggle for eFuse TPC remapping (BANZ_CORE_EFUSE_TPC_MAP, off by default).
inline bool efuse_tpc_map_env_enabled() noexcept {
    return parse_efuse_bool_env(std::getenv("BANZ_CORE_EFUSE_TPC_MAP"));
}

// Map logical worker indices [0 .. worker_count - 1] to physical Gaudi 2 TPC IDs.
// Returns identity [0 .. worker_count - 1] when switch_enabled is false or when all
// 24 primary TPCs are enabled (including clean 0x00FFFFFF and 0x01FFFFFF masks).
inline bool build_logical_to_physical(const EfuseTpcMap& map,
                                      uint32_t worker_count,
                                      bool switch_enabled,
                                      EfuseMapOrder order,
                                      std::array<uint8_t, kGaudi2PrimaryTpcs>& out_phys,
                                      std::string* err = nullptr) {
    if (worker_count == 0u || worker_count > kGaudi2PrimaryTpcs) {
        return set_err(err, "worker_count must be in [1, 24]");
    }
    out_phys.fill(0u);

    if (!switch_enabled || map.is_clean_identity()) {
        for (uint32_t i = 0u; i < worker_count; ++i) {
            out_phys[i] = static_cast<uint8_t>(i);
        }
        return true;
    }

    if (!efuse_enabled_mask_is_valid(map.raw_enabled_mask)) {
        return set_err(err, "out-of-range eFuse enabled mask: bits above TPC24 set");
    }
    if (worker_count > map.active_count) {
        return set_err(err, "requested worker_count exceeds enabled physical TPC count");
    }

    std::array<uint8_t, kGaudi2PrimaryTpcs> candidates{};
    uint32_t n = 0u;

    if (order == EfuseMapOrder::kSpareReplacesSlot) {
        bool spare_placed = false;
        for (uint32_t t = 0u; t < kGaudi2PrimaryTpcs; ++t) {
            if (map.is_physical_enabled(t)) {
                candidates[n++] = static_cast<uint8_t>(t);
            } else if (map.spare_active && !spare_placed) {
                candidates[n++] = static_cast<uint8_t>(kGaudi2SpareTpcId);
                spare_placed = true;
            }
        }
    } else if (order == EfuseMapOrder::kPhysicalAscending) {
        for (uint32_t t = 0u; t < kGaudi2PrimaryTpcs; ++t) {
            if (map.is_physical_enabled(t)) {
                candidates[n++] = static_cast<uint8_t>(t);
            }
        }
        if (map.spare_active && n < kGaudi2PrimaryTpcs) {
            candidates[n++] = static_cast<uint8_t>(kGaudi2SpareTpcId);
        }
    } else {
        // EfuseMapOrder::kUnderloadedDcoreFirst: sort DCOREs by ascending active TPC count
        // (tie-break by DCORE id) so partial-width launches avoid overloaded DCORE0 (TPC24).
        std::array<uint8_t, kGaudi2DcoreCount> dc_order{0u, 1u, 2u, 3u};
        for (uint32_t i = 0u; i < kGaudi2DcoreCount; ++i) {
            for (uint32_t j = i + 1u; j < kGaudi2DcoreCount; ++j) {
                const uint8_t ca = map.dcore_active_counts[dc_order[i]];
                const uint8_t cb = map.dcore_active_counts[dc_order[j]];
                if (cb < ca || (cb == ca && dc_order[j] < dc_order[i])) {
                    const uint8_t tmp = dc_order[i];
                    dc_order[i] = dc_order[j];
                    dc_order[j] = tmp;
                }
            }
        }
        for (uint32_t d_idx = 0u; d_idx < kGaudi2DcoreCount; ++d_idx) {
            const uint32_t d = dc_order[d_idx];
            const uint32_t base = d * kGaudi2TpcsPerDcore;
            for (uint32_t k = 0u; k < kGaudi2TpcsPerDcore; ++k) {
                const uint32_t t = base + k;
                if (map.is_physical_enabled(t) && n < kGaudi2PrimaryTpcs) {
                    candidates[n++] = static_cast<uint8_t>(t);
                }
            }
            if (d == 0u && map.spare_active && n < kGaudi2PrimaryTpcs) {
                candidates[n++] = static_cast<uint8_t>(kGaudi2SpareTpcId);
            }
        }
    }

    if (n < worker_count) {
        return set_err(err, "insufficient enabled physical TPC candidates");
    }
    for (uint32_t i = 0u; i < worker_count; ++i) {
        out_phys[i] = candidates[i];
    }
    return true;
}

inline bool map_logical_tpc(uint64_t enabled_mask,
                            uint32_t logical_idx,
                            uint32_t worker_count,
                            bool switch_enabled,
                            EfuseMapOrder order,
                            uint8_t& out_phys_tpc,
                            std::string* err = nullptr) {
    if (worker_count == 0u || worker_count > kGaudi2PrimaryTpcs) {
        return set_err(err, "worker_count must be in [1, 24]");
    }
    if (logical_idx >= worker_count) {
        return set_err(err, "logical_idx out of range for worker_count");
    }
    if (!switch_enabled) {
        out_phys_tpc = static_cast<uint8_t>(logical_idx);
        return true;
    }
    EfuseTpcMap map{};
    if (!from_enabled_mask(enabled_mask, map, err)) {
        return false;
    }
    std::array<uint8_t, kGaudi2PrimaryTpcs> phys{};
    if (!build_logical_to_physical(map, worker_count, true, order, phys, err)) {
        return false;
    }
    out_phys_tpc = phys[logical_idx];
    return true;
}

// ============================================================================
// Gaudi 2 16 KiB vs 80 KiB VLM occupancy selector policy
// ============================================================================

enum class VlmTier : uint8_t {
    kSmall16K = 0, // small_vlm = 1 (16 KiB VLM; SFU/LUT hardware reservation active)
    kLarge80K = 1, // small_vlm = 0 (80 KiB VLM; pure VPU)
};

inline constexpr uint32_t vlm_tier_kb(VlmTier tier) noexcept {
    return (tier == VlmTier::kSmall16K) ? kGaudi2SmallVlmKb : kGaudi2LargeVlmKb;
}

inline constexpr uint32_t vlm_tier_bytes(VlmTier tier) noexcept {
    return (tier == VlmTier::kSmall16K) ? kGaudi2SmallVlmBytes : kGaudi2LargeVlmBytes;
}

struct VlmBudgetPolicy {
    bool     enabled   = false; // True iff BANZ_CORE_VLM_BUDGET_KB explicitly selects 16 or 80
    uint32_t budget_kb = 0u;    // 0 when disabled/auto, else 16 or 80
    VlmTier  tier      = VlmTier::kLarge80K;
};

struct VlmSelection {
    bool        accepted            = false;
    bool        small_vlm           = false; // Maps directly to QM_KERNEL_CONFIG bit [0]
    VlmTier     tier                = VlmTier::kLarge80K;
    uint32_t    active_budget_kb    = 0u;
    uint32_t    active_budget_bytes = 0u;
    uint32_t    required_bytes      = 0u;
    uint32_t    headroom_bytes      = 0u;
    std::string reason;
};

// Parse BANZ_CORE_VLM_BUDGET_KB. Valid values:
//   - unset, "", "0", "off", "OFF", "auto", "AUTO" : policy disabled (auto-select max valid tier)
//   - "16" : pin 16 KiB tier (small_vlm = 1)
//   - "80" : pin 80 KiB tier (small_vlm = 0)
// Any other value is rejected with an explicit error message.
inline bool parse_vlm_budget_kb_env(const char* raw,
                                    VlmBudgetPolicy& out,
                                    std::string* err = nullptr) {
    out = VlmBudgetPolicy{};
    if (raw == nullptr || raw[0] == '\0') return true;
    for (const char* off : {"0", "off", "OFF", "auto", "AUTO"}) {
        if (std::strcmp(raw, off) == 0) return true;
    }
    if (std::strcmp(raw, "16") == 0) {
        out.enabled   = true;
        out.budget_kb = kGaudi2SmallVlmKb;
        out.tier      = VlmTier::kSmall16K;
        return true;
    }
    if (std::strcmp(raw, "80") == 0) {
        out.enabled   = true;
        out.budget_kb = kGaudi2LargeVlmKb;
        out.tier      = VlmTier::kLarge80K;
        return true;
    }
    return set_err(err, "BANZ_CORE_VLM_BUDGET_KB must be 0/off/auto, 16, or 80");
}

// Read BANZ_CORE_VLM_BUDGET_KB from the process environment (off by default).
inline bool read_vlm_budget_policy_from_env(VlmBudgetPolicy& out,
                                            std::string* err = nullptr) {
    return parse_vlm_budget_kb_env(std::getenv("BANZ_CORE_VLM_BUDGET_KB"), out, err);
}

// Select the highest active VLM tier compatible with kernel SFU usage and policy,
// rejecting kernels that exceed the selected tier or conflict with SFU requirements.
inline VlmSelection select_vlm_tier(uint32_t kernel_vlm_bytes,
                                    bool uses_sfu,
                                    const VlmBudgetPolicy& policy,
                                    std::string* err = nullptr) {
    VlmSelection sel{};
    sel.required_bytes = kernel_vlm_bytes;

    VlmTier chosen = VlmTier::kLarge80K;
    if (policy.enabled) {
        if (policy.budget_kb != kGaudi2SmallVlmKb && policy.budget_kb != kGaudi2LargeVlmKb) {
            sel.reason = "invalid VLM budget policy tier (expected 16 or 80 KiB)";
            if (err != nullptr) *err = sel.reason;
            return sel;
        }
        chosen = policy.tier;
        if (uses_sfu && chosen == VlmTier::kLarge80K) {
            sel.tier                = chosen;
            sel.active_budget_kb    = vlm_tier_kb(chosen);
            sel.active_budget_bytes = vlm_tier_bytes(chosen);
            sel.reason = "SFU/LUT kernel requires 16 KiB small_vlm tier and cannot run in 80 KiB tier";
            if (err != nullptr) *err = sel.reason;
            return sel;
        }
    } else {
        // Off-by-default / auto policy: choose max active hardware VLM budget.
        chosen = uses_sfu ? VlmTier::kSmall16K : VlmTier::kLarge80K;
    }

    const uint32_t cap_bytes = vlm_tier_bytes(chosen);
    sel.tier                = chosen;
    sel.small_vlm           = (chosen == VlmTier::kSmall16K);
    sel.active_budget_kb    = vlm_tier_kb(chosen);
    sel.active_budget_bytes = cap_bytes;

    if (kernel_vlm_bytes > cap_bytes) {
        sel.reason = (chosen == VlmTier::kSmall16K)
                         ? "kernel VLM usage exceeds selected 16 KiB small_vlm tier"
                         : "kernel VLM usage exceeds selected 80 KiB VLM tier";
        if (err != nullptr) *err = sel.reason;
        return sel;
    }

    sel.accepted       = true;
    sel.headroom_bytes = cap_bytes - kernel_vlm_bytes;
    return sel;
}

}  // namespace banz::core::tpc

