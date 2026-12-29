// SPDX-License-Identifier: Apache-2.0
#pragma once
// A step's dense matrix ops whose weights lie on the card in FP8 (dense_fp8_gemms.hpp) run from the kept FP8 jobs in
// place of the planned ones: inside a chain from a bound of rows on, else as a chain of their own. Hooks set before
// keep the ops they know.
#include "banz/core/chain/hook_part.hpp"
#include "banz/core/ffn/dense_fp8_gemms.hpp"
#include "banz/core/ffn/quant_skip_plan.hpp"
#include "banz/step_executor.hpp"

#include <cstdint>
#include <string>

namespace banz::core::ffn {

struct DenseJobStep {
    const QuantSkipPlan* left_out     = nullptr;  // quants and rescales that neighbours do in this step
    uint64_t             key          = 0u;       // of the step's plan, in the kept chains' keys
    uint32_t             rows         = 0u;       // of an op whose planned shape names none
    uint32_t             inline_rows  = 0u;       // jobs of fewer rows stay out of the step's chains
    bool                 two_engines  = false;
};

// `Gemms`: DenseFp8Gemms, or a type with its find, expand_op_into_chain and run_op.
template <class Dev, class Gemms>
inline void hang_dense_jobs(banz::LiveStepBuffers& bufs, Dev& dev, Gemms& gemms, const DenseJobStep& s) {
    using Rec = banz::OpDispatchRecord;
    const auto rows_of = [s](const Rec& rec) { return rec.mme_shape.m > 0u ? rec.mme_shape.m : s.rows; };
    const auto held    = [&gemms](const Rec& rec) -> bool {
        return rec.op_kind == banz::StepOpKind::MME && !rec.rmw_fused && rec.layer_idx >= 0 &&
               gemms.find(rec.layer_idx, rec.op_name) != nullptr;
    };
    const auto args = [s, rows_of, addrs = &bufs.mme_addrs_cb](const Rec& rec, DenseFp8Gemms::DispatchArgs& a, std::string* e) {
        if (!(*addrs)(rec, a.a_bf16_va, a.c_bf16_va, e)) return false;
        a.rows           = rows_of(rec);
        a.allow_dual_mme = s.two_engines;
        if (s.left_out != nullptr) s.left_out->apply_to_dispatch(rec, a);
        return true;
    };
    add_part_hooks<HookOrder::kEarlierFirst>(
        bufs.op_hooks, "dense_fp8",
        [s, rows_of, held](const Rec& rec) { return rows_of(rec) >= s.inline_rows && held(rec); },
        [&dev, &gemms, args](bool, const Rec& rec, const HookChainOut& out, std::string* e) {
            DenseFp8Gemms::DispatchArgs a{};
            return args(rec, a, e) && gemms.expand_op_into_chain(dev, rec.layer_idx, rec.op_name, a, out.prev_group, out.ops,
                                                                 out.seg_sig, out.last_group, e);
        },
        held,
        [&dev, &gemms, args, key = s.key](bool, const Rec& rec, std::string* e) {
            DenseFp8Gemms::DispatchArgs a{};
            return args(rec, a, e) && gemms.run_op(dev, key, rec.layer_idx, rec.op_name, a, e, /*async_launch=*/true);
        });
}

}  // namespace banz::core::ffn
