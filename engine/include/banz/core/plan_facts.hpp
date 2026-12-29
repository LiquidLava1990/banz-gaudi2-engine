// Core plan facts: what a step head reads from its plan that follows the plan alone, worked out once when the plan is
// made (one pass over the plan's records a rule) and kept beside the plan, so no step walks the records for it again.
//
// The fault it closes: a model's step head walked all 24,482 records of its 48 row plan on every step to find the
// same layers (158 us warm, 675 us cold on the Gaudi host) while every card waited for its first launch.
//
// A rule names records by op name; the names come from the model's side, the core holds none. Rule kinds:
//   layer chain: the layers where a record named `first`, then (later, same layer) one whose name starts with
//                `then_prefix`, then one named `last` appear, each link only after the one before it.
// The plan's maker calls PlanFacts::build when it makes the plan (BANZ_PLAN_FACTS=1, off by default); a step reads a
// fact with plan_layer_chain_of, which falls back to working it out from the records when nothing is kept for that
// plan (switch off, never built, or another plan), so off is the old cost with the same answer.
#pragma once

#include "banz/core/switch_text.hpp"
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <span>
#include <string_view>
#include <vector>

namespace banz::core {

inline constexpr size_t kPlanFactLayers = 128u;
using PlanLayerSet = std::array<uint8_t, kPlanFactLayers>;

struct PlanLayerChain {
    std::string_view first;
    std::string_view then_prefix;
    std::string_view last;
};

// The layers of `records` (any record with layer_idx and op_name) where `rule` holds; layers outside 0 to 127 are left
// out.
template <class Rec>
PlanLayerSet plan_layer_chain(const std::vector<Rec>& records, const PlanLayerChain& rule) {
    PlanLayerSet seen_first{};
    PlanLayerSet seen_then{};
    PlanLayerSet out{};
    for (const Rec& rec : records) {
        if (rec.layer_idx < 0 || static_cast<size_t>(rec.layer_idx) >= kPlanFactLayers) continue;
        const size_t           lid = static_cast<size_t>(rec.layer_idx);
        const std::string_view name(rec.op_name);
        if (name == rule.first) {
            seen_first[lid] = 1u;
        } else if (seen_first[lid] != 0u && name.starts_with(rule.then_prefix)) {
            seen_then[lid] = 1u;
        } else if (seen_then[lid] != 0u && name == rule.last) {
            out[lid] = 1u;
        }
    }
    return out;
}

// The kept facts of one plan, by rule index as given to build, for the plan generation and record count built from.
class PlanFacts {
public:
    template <class Rec>
    void build(const std::vector<Rec>& records, std::span<const PlanLayerChain> chains, uint64_t plan_gen) {
        chains_.clear();
        chains_.reserve(chains.size());
        for (const PlanLayerChain& rule : chains) chains_.push_back(plan_layer_chain(records, rule));
        records_  = records.size();
        plan_gen_ = plan_gen;
        ++builds_;
    }

    // The kept layers of chain rule `i` when kept for the plan of generation `plan_gen` with `records` records, else
    // nullptr (never built, another plan, or `i` past the rules).
    const PlanLayerSet* layer_chain(size_t i, size_t records, uint64_t plan_gen) const noexcept {
        if (builds_ == 0u || records != records_ || plan_gen != plan_gen_ || i >= chains_.size()) return nullptr;
        return &chains_[i];
    }

    uint64_t builds() const noexcept { return builds_; }

private:
    std::vector<PlanLayerSet> chains_;
    size_t                    records_  = 0u;
    uint64_t                  plan_gen_ = 0u;
    uint64_t                  builds_   = 0u;
};

// BANZ_PLAN_FACTS: only "1" keeps the facts.
inline bool plan_facts_on_from_env() noexcept { return ::banz::core::sw::is_one("BANZ_PLAN_FACTS"); }

// Read once per process.
inline bool plan_facts_on() noexcept {
    static const bool on = plan_facts_on_from_env();
    return on;
}

// A step's read of chain rule `i`: the kept layers when `keep` and kept for this plan, else worked out from `records`.
template <class Rec>
PlanLayerSet plan_layer_chain_of(const PlanFacts& facts, size_t i, const std::vector<Rec>& records, uint64_t plan_gen,
                                 const PlanLayerChain& rule, bool keep) {
    if (keep) {
        if (const PlanLayerSet* kept = facts.layer_chain(i, records.size(), plan_gen)) return *kept;
    }
    return plan_layer_chain(records, rule);
}

}  // namespace banz::core
