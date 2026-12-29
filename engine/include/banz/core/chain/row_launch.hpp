// Core step chain: one row (step_rows.hpp) as the parameters of a launch of its own, for the paths that launch op by
// op instead of through a step's chain. Same tensors, words and grid notation as the rows of a chain.
#pragma once

#include "banz/core/chain/step_rows.hpp"

#include <algorithm>
#include <utility>
#include <vector>

namespace banz::core::chain {

// `Kernel`: a loaded kernel with va, code_hash and small_vlm. `large_vlm`: the large vector memory whatever it names.
template <typename Kernel>
::ge::TpcLaunchParams row_launch(const Kernel& kernel, std::vector<::ge::BlockTpcTensor>&& tensors, RowWords&& words,
                                 const RowGrid& grid, bool large_vlm = false) {
    ::ge::TpcLaunchParams p{};
    p.kernel_text_hbm_va = kernel.va;
    p.code_hash          = kernel.code_hash;
    p.small_vlm          = kernel.small_vlm && !large_vlm;
    p.tensors            = std::move(tensors);
    p.srfs               = std::move(words.words);
    for (size_t i = 0u; i < 3u; ++i) {
        p.grid_size[i] = std::max(1u, grid.size[i]);
        p.box_size[i]  = std::max(1u, grid.box[i]);
    }
    for (size_t i = 3u; i < 5u; ++i) p.grid_size[i] = p.box_size[i] = 1u;
    return p;
}

}  // namespace banz::core::chain
