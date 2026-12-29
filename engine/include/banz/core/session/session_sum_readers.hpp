// SPDX-License-Identifier: Apache-2.0
#pragma once
// The readers of the sums that end at the wire (banz/core/session/deferred_sums.hpp): the scatter behind the mixer's sum
// and the combine behind the experts' sum, each told where the ranks' parts lie, with what the fused kernels around them
// left for it. `Mixes` says where a scatter puts its mean square (ms_out_va_for_post_op), `Plan` which combine rescales
// the shared expert's product (find_shdown_combine, patch_moe_combine_rescale). Header only, no switch.
#include "banz/core/chain/launch_fields.hpp"
#include "banz/core/session/deferred_sums.hpp"
#include "banz/core/session/staged_chains.hpp"
#include "banz/step_executor.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace banz::core::session {

template <class Mixes, class Plan, class Parts>
struct WireSumReaders {
    using Rescale = typename Plan::ShdownCombineInfo;
    struct Form {
        uint64_t       key     = 0u;
        uint64_t       ms_va   = 0u;       // the scatter's mean square goes there
        const Rescale* rescale = nullptr;  // the combine rescales the shared output
    };
    static constexpr size_t kScatter = 0u;  // the mixer's lane

    const Mixes* mixes      = nullptr;
    const Plan*  skip_quant = nullptr;

    Form form(const banz::OpDispatchRecord& rec, size_t lane, const Parts&) const {
        Form f;
        if (lane == kScatter) {
            f.ms_va = mixes->ms_out_va_for_post_op(rec.dispatch_idx);
            f.key   = f.ms_va != 0ULL ? 0x0100ULL : 0ULL;
            return f;
        }
        f.rescale = skip_quant != nullptr ? skip_quant->find_shdown_combine(rec) : nullptr;
        f.key     = (f.rescale != nullptr ? 0x4000000000000000ULL : 0ULL) ^
                (f.rescale != nullptr && f.rescale->shared_va_override != 0ULL ? 0x1000ULL : 0ULL);
        return f;
    }
    const ::ge::TpcLaunchParams* whole(const Form&) const { return nullptr; }

    void aim(const banz::OpDispatchRecord& rec, size_t lane, const Parts& parts, const Form& f, ::ge::TpcLaunchParams& tp) const {
        if (f.ms_va != 0ULL && tp.tensors.size() >= 5u && tp.srfs.size() >= 2u) write_mean_square(rec, f.ms_va, tp);
        if (parts.active && parts.world == 4u) {
            if (lane == kScatter) {
                scatter_parts(parts, tp);
            } else {
                combine_parts(parts, tp);
            }
        }
        if (f.rescale != nullptr) Plan::patch_moe_combine_rescale(tp, *f.rescale);
    }

private:
    static void write_mean_square(const banz::OpDispatchRecord& rec, uint64_t va, ::ge::TpcLaunchParams& tp) {
        tp.tensors.resize(5u);
        tp.tensors.push_back(::ge::make_tpc_tensor_2d(va, ::ge::kTpcDtFp32, rec.rows, 1u));
        tp.srfs[0] = (tp.srfs[0] & ~0x0Fu) | 3u;
        tp.srfs[1] = 0u;
        chain::put_grid(tp, {1u, rec.rows, 1u}, {1u, std::max(1u, (rec.rows + 23u) / 24u), 1u});
    }
    // The scatter reads rank 0's part in tensor 1, the others behind its six.
    static void scatter_parts(const Parts& parts, ::ge::TpcLaunchParams& tp) {
        if (tp.tensors.size() < 5u || tp.srfs.empty()) return;
        const ::ge::BlockTpcTensor like = tp.tensors[1];
        set_tensor_va(tp.tensors[1], parts.rank_va[0]);
        if (tp.tensors.size() == 5u) {  // no mean square: a tensor of one element in its place
            ::ge::BlockTpcTensor none = tp.tensors[3];
            none.dim_0_size = none.dim_1_size = 1u;
            set_tensor_va(none, parts.rank_va[0]);
            tp.tensors.push_back(none);
        }
        tp.tensors.resize(6u);
        add_rank_parts(tp, like, parts);
        tp.srfs[0] = (tp.srfs[0] & 0x0Fu) | (3u << 4u);
    }
    // The combine reads rank 0's part in tensor 3, the others behind its six; the parts may be BF16.
    static void combine_parts(const Parts& parts, ::ge::TpcLaunchParams& tp) {
        if (tp.tensors.size() < 6u || tp.srfs.empty()) return;
        ::ge::BlockTpcTensor& y = tp.tensors[3];
        if (parts.is_bf16) {
            y = ::ge::make_tpc_tensor_2d(parts.rank_va[0], ::ge::kTpcDtBf16, y.dim_0_size, y.dim_1_size, false);
        }
        set_tensor_va(y, parts.rank_va[0]);
        const ::ge::BlockTpcTensor like = y;
        tp.tensors.resize(6u);
        add_rank_parts(tp, like, parts);
        tp.srfs[0] = (tp.srfs[0] & 0x0Fu) | 16u | (parts.is_bf16 ? 64u : 0u);
    }
};

}  // namespace banz::core::session
