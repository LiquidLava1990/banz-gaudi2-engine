#pragma once
// A chain kept from one layer and pointed at another must hold, launch by launch, what a chain built for that other
// layer holds. The kernels' simulator tests cannot see a miss here: every launch they run is built for its own tensors.
// A chain switch that gives a launch another kernel, another tensor order or another scalar order needs this check.
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include "banz/chained_step_ecb.hpp"

namespace chain_reuse {

inline bool same_tensors(const ge::TpcLaunchParams& a, const ge::TpcLaunchParams& b) {
    if (a.tensors.size() != b.tensors.size()) return false;
    for (size_t i = 0u; i < a.tensors.size(); ++i) {
        if (std::memcmp(&a.tensors[i], &b.tensors[i], sizeof(ge::BlockTpcTensor)) != 0) return false;
    }
    return true;
}

inline bool same_op(const ge::ChainOpSpec& a, const ge::ChainOpSpec& b) {
    if (a.engine_group != b.engine_group || a.wait_sob_mask != b.wait_sob_mask || a.signal_sob_slot != b.signal_sob_slot ||
        a.wait_before != b.wait_before) {
        return false;
    }
    if (a.engine_group == ge::kScalGroupMme) {
        return a.mme_tmpl == b.mme_tmpl && a.mme_addr_a == b.mme_addr_a && a.mme_addr_b == b.mme_addr_b &&
               a.mme_addr_c == b.mme_addr_c;
    }
    return same_tensors(a.tpc, b.tpc) && a.tpc.srfs == b.tpc.srfs &&
           a.tpc.kernel_text_hbm_va == b.tpc.kernel_text_hbm_va && a.tpc.code_hash == b.tpc.code_hash &&
           a.tpc.small_vlm == b.tpc.small_vlm && a.tpc.grid_size[0] == b.tpc.grid_size[0] &&
           a.tpc.box_size[0] == b.tpc.box_size[0];
}

// Places of the launches of `kept` (pointed at a layer) that are not those of `fresh` (built for it).
inline std::vector<size_t> stale_ops(const std::vector<ge::ChainOpSpec>& kept, const std::vector<ge::ChainOpSpec>& fresh) {
    std::vector<size_t> out;
    const size_t n = kept.size() > fresh.size() ? kept.size() : fresh.size();
    for (size_t i = 0u; i < n; ++i) {
        if (i >= kept.size() || i >= fresh.size() || !same_op(kept[i], fresh[i])) out.push_back(i);
    }
    return out;
}

}  // namespace chain_reuse
