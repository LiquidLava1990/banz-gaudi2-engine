// The V4.1 step head's plan facts: the core::PlanFacts rules over its record names, by index. The driver
// builds them when it makes its plan (RankDriver::plan, BANZ_PLAN_FACTS=1); the session's step head reads them.
#pragma once

#include "banz/core/plan_facts.hpp"

#include <array>
#include <cstddef>

namespace banz::dsv41 {

enum class HeadFact : size_t {
    // Layers whose index all-reduce comes after idx_score and then the q_b projection (the async index all-reduce
    // can split there).
    kSplitIdxLayers = 0u,
    kCount
};

inline constexpr std::array<core::PlanLayerChain, static_cast<size_t>(HeadFact::kCount)> kHeadFactChains{{
    {"idx_score", "mla_q_b_proj", "idx_allreduce"},
}};

}  // namespace banz::dsv41
