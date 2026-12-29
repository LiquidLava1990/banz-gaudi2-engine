// Core step chain: a group of prepared launches as one command buffer for the ordered compute queue (the launches of a
// barrier group, side by side). Built once, its bytes fixed: one all engine barrier on the card's compute completion
// group, each launch with its own recipe base and its cold static chunks (no host tracker is read, so the bytes do
// not depend on what ran before; launches whose ECBs are patched in place each step stay valid), the barrier's
// dispatch, padded to 256 bytes. The queue submits it with no host wait (ChainQueue::launch_ordered_ccb). Model free,
// header only.
#pragma once

#include "banz/hw_direct_scal.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace banz::core::chain {

template <typename CardT>
bool build_ordered_group_ccb(const CardT& card, const std::vector<const ::ge::PreparedLaunch*>& ops,
                             std::vector<uint8_t>& out, std::string* err = nullptr) {
    out.clear();
    if (ops.empty()) {
        if (err != nullptr) *err = "ordered group: an empty launch group";
        return false;
    }
    static constexpr uint8_t kAll[4] = {::ge::kScalGroupMme, ::ge::kScalGroupTpc, ::ge::kScalGroupEdma,
                                        ::ge::kScalGroupRtr};
    ::ge::CommandStreamBuilder ccb;
    ccb.set_command_alignment(card.compute_cmd_align());
    ccb.emit_alloc_barrier_v2(static_cast<uint8_t>(card.compute_cg_index()), card.compute_barrier_target_all(), kAll,
                              4u, true, true, 1u, false);
    for (const auto* pl : ops) {
        if (pl == nullptr) {
            if (err != nullptr) *err = "ordered group: a null launch";
            return false;
        }
        ccb.emit_update_recipe_base0(pl->exec_dev_va, &pl->engine_group, 1u);
        ccb.emit_dispatch_ecb_v3(pl->engine_group, pl->dyn_core_addr, pl->static_chunks, pl->single_static,
                                 pl->single_dynamic, pl->eng_offset_chunks);
    }
    ccb.emit_dispatch_barrier(kAll, 4u);
    ccb.pad_to_256();
    if (ccb.has_error()) {
        if (err != nullptr) *err = "ordered group: the command stream builder refused the group";
        return false;
    }
    out = ccb.bytes();
    return true;
}

}  // namespace banz::core::chain
