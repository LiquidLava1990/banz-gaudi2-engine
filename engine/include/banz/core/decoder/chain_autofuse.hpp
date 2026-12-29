// SPDX-License-Identifier: Apache-2.0
// Post-plan producer->consumer chain autofuser (BANZ_CORE_CHAIN_AUTOFUSE, 1 or on; off by default).
// Model-agnostic scan over adjacent TPC records within the same layer, lane, and row count.
// Reports fused groups and eliminated redundant SOB barriers without altering off-path plans.
#pragma once

#include "banz/activation_plan.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace banz::core::decoder {

inline constexpr char kChainAutofuseEnv[] = "BANZ_CORE_CHAIN_AUTOFUSE";

bool chain_autofuse_from_env() noexcept;

enum class ChainKind : uint8_t {
    ScaleNormQuant = 0u,
    QkvRopeKvWrite = 1u,
    ResidualNorm   = 2u,
};

struct ChainGroup {
    ChainKind             kind = ChainKind::ScaleNormQuant;
    std::vector<uint32_t> members;

    uint32_t barriers_removed() const noexcept {
        return members.size() > 1u ? static_cast<uint32_t>(members.size() - 1u) : 0u;
    }
};

struct ChainAutofuseReport {
    bool                    enabled            = false;
    std::vector<ChainGroup> groups;
    uint32_t                scale_norm_quant   = 0u;
    uint32_t                qkv_rope_kv_write  = 0u;
    uint32_t                residual_norm      = 0u;
    uint32_t                barriers_removed   = 0u;

    uint32_t fused_launches() const noexcept { return static_cast<uint32_t>(groups.size()); }
};

class CoreChainAutoFuser {
public:
    // Scans adjacent TPC records for eligible producer->consumer chains.
    // When `enabled` is false, returns an empty report immediately and never inspects or alters plans.
    ChainAutofuseReport analyze(const StepExecTrace& trace, const act::ActivationPlan& plan, bool enabled) const;
};

// Convenience helper gated directly by BANZ_CORE_CHAIN_AUTOFUSE.
ChainAutofuseReport autofuse_chains(const StepExecTrace& trace, const act::ActivationPlan& plan);

}  // namespace banz::core::decoder
