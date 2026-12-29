// Admission to a chain that runs every layer of a step in one submission (core, any model). Such a chain has no host
// step between layers, so a block joins it only when nothing of the block is written by the host between layers, the
// chain must build the block exactly where the per-layer chains run it, and a step may run the chain only while every
// address the chain baked into its images is still the one the step names. The model names the block, its fix and the
// address lists of its step.
// Header only.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace banz::core::chain {

// Stage time: empty when a block may join, else why not. `host_writes`: the block needs a host write between layers
// (a list staged from the host, say); `fix` says how the model avoids it.
inline std::string join_refusal(std::string_view block, bool host_writes, std::string_view fix) {
    if (!host_writes) return {};
    std::string why(block);
    why += " needs a host write between layers, which a one-submission chain does not have (";
    why += fix;
    why += ")";
    return why;
}

// Stage time, once the chain is built: it runs the block on a layer exactly when the per-layer chains do, and with
// nothing the host writes between layers (`chain_on_card`, e.g. its lists built on the card).
constexpr bool joined_as_planned(bool per_layer_runs, bool chain_runs, bool chain_on_card) noexcept {
    return per_layer_runs == chain_runs && (!chain_runs || chain_on_card);
}

// Run time: the address a step names for layer `layer` is none (past its list or 0) or the baked one.
inline bool keeps_baked(const std::vector<uint64_t>& step_vas, uint32_t layer, uint64_t baked) noexcept {
    return layer >= step_vas.size() || step_vas[layer] == 0ULL || step_vas[layer] == baked;
}

// Run time: keeps_baked for every layer whose bit is set in `layers` (layers 0 to 63), all against one baked address.
inline bool keeps_baked_all(const std::vector<uint64_t>& step_vas, uint64_t layers, uint64_t baked) noexcept {
    for (uint32_t layer = 0u; layer < 64u; ++layer) {
        if (((layers >> layer) & 1ULL) != 0ULL && !keeps_baked(step_vas, layer, baked)) return false;
    }
    return true;
}

}  // namespace banz::core::chain
