// SPDX-License-Identifier: Apache-2.0
#pragma once
// DeepSeek V4.1's shared expert on the core's gated feed forward part (banz/core/ffn/gated_ffn_mid.hpp): the op names,
// the kernel banz_dsv4_shared_mid_f8 (rescale of `dsv4_shared_up`, SwiGLU with clip and Q32 UE8M0, FP8 quant of
// `dsv4_shared_down`) and what the few rows expert loop did of a layer.
// BANZ_DSV41_SHARED_MID_FUSED (on, "0" is off): 2 vector launches and 2 barriers a layer less. Needs
// BANZ_DSV41_DENSE_FP8=1. With BANZ_DSV41_VMOE=1 and BANZ_DSV41_VMOE_SHARED_OVERLAP=1 the loop runs `dsv4_shared_up`
// and the mid launch takes its late rescale; with 2 the loop runs the whole shared expert and the layer is left alone.
// Call init() before the loop's plan_for(): a kernel loaded later makes the kept chains stale.
#include "banz/core/chain/launch_fields.hpp"
#include "banz/core/chain/part_ops.hpp"
#include "banz/core/experts/few_rows_loop.hpp"
#include "banz/core/experts/shared_in_route.hpp"
#include "banz/core/ffn/gated_ffn_mid.hpp"
#include "banz/core/rows_once.hpp"
#include "banz/core/switch_text.hpp"
#include "banz_dsv41_dense_fp8.hpp"

#include "banz/dsv41_driver.hpp"
#include "banz/step_executor.hpp"

#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <string>

namespace banz::dsv41 {

inline constexpr uint32_t kSharedMidPreallocRows = 2048u;

inline bool shared_mid_fused_on() noexcept { return ::banz::core::sw::not_zero("BANZ_DSV41_SHARED_MID_FUSED"); }

using SharedMidFusedPlanIndex = ::banz::core::ffn::GatedMidPlan;

namespace shared_mid_detail {

namespace ffn = ::banz::core::ffn;

// `banz_dsv4_swiglu_q32_bf16`: rows in, the weight, rows out; srf 0 is the clip, srf 1 asks for a row weight.
inline bool read_activation(const ::ge::TpcLaunchParams& p, ffn::GatedActivation& out) {
    if (p.tensors.size() < 3u || p.srfs.size() < 2u || p.srfs[1] != 0u) return false;
    out = {&p.tensors[0], &p.tensors[2], p.srfs[0]};
    return true;
}

inline ::ge::TpcLaunchParams mid_launch(const ::banz::core::CardKernel& k, const ffn::GatedMidArgs& a) {
    const uint32_t box0 = std::max(1u, ::banz::core::part_ops::ceil_div_u32(a.rows, ::banz::kG2DefaultTpcCores));
    ::ge::TpcLaunchParams p{};
    ::banz::core::chain::put_kernel(p, k.va, k.hash, k.small_vlm);
    ::banz::core::chain::put_grid(p, {a.rows, 1u, 1u}, {box0, 1u, 1u});
    p.tensors = {
        ::ge::make_tpc_tensor_2d(a.gate_up_va, ::ge::kTpcDtBf16, 2u * a.inter, a.rows),
        ::ge::make_tpc_tensor_2d(a.in_scale_va, ::ge::kTpcDtFp32, a.rows, 1u),
        ::ge::make_tpc_tensor_2d(a.col_scale_va, ::ge::kTpcDtFp32, 2u * a.inter, 1u),
        ::ge::make_tpc_tensor_2d(a.out_f8_va, ::ge::kTpcDtFp8_143, a.inter, a.rows),
        ::ge::make_tpc_tensor_2d(a.out_scale_va, ::ge::kTpcDtFp32, a.rows, 1u),
    };
    p.srfs = {a.word, a.rows, a.inter, /*flags=*/0u};
    return p;
}

inline constexpr ffn::GatedFfnForm kForm{
    .up_op           = "dsv4_shared_up",
    .act_op          = "moe_shared_act",
    .down_op         = "dsv4_shared_down",
    .mid             = {"banz_dsv4_shared_mid_f8", "banz_dsv4_shared_mid_f8.o"},
    .who             = "shared_mid_fused",
    .log_name        = "dsv41 shared_mid_fused",
    .off_note        = "leaving shared-expert mid unfused",
    .least_rows      = kSharedMidPreallocRows,
    .moved_inter     = 2304u,
    .moved_out       = 5120u,
    .read_activation = read_activation,
    .mid_launch      = mid_launch,
};

// What the few rows loop's plan (null: it does not run) took of layer `lid`.
inline ffn::GatedFfnTaken taken_by_few_rows(const VmoePlanIndex* loop, int32_t lid) noexcept {
    const auto l = static_cast<size_t>(lid);
    if (loop == nullptr || l >= loop->layer_plans.size() || loop->layer_plans[l] == nullptr) return ffn::GatedFfnTaken::kNothing;
    const VmoeLayerPlan& p = *loop->layer_plans[l];
    if (p.shared_overlap_mode == 0) return ffn::GatedFfnTaken::kNothing;
    const bool up_only = p.shared_overlap_mode == 1 && p.shared_uses_fp8 && p.has_deferred_rescale;
    return up_only ? ffn::GatedFfnTaken::kUpJob : ffn::GatedFfnTaken::kAll;
}

}  // namespace shared_mid_detail

struct SharedMidFusedCache : ::banz::core::ffn::GatedFfnMid {
    ::banz::core::RowsOnce in_route_said;

    SharedMidFusedCache() : GatedFfnMid(shared_mid_detail::kForm) {}

    // The kernel and the row scales, before any chain is built.
    bool init(::ge::DirectScalCard& dev, RankDriver& d, const std::string& elfs_dir,
              uint32_t max_rows = kSharedMidPreallocRows, std::string* err = nullptr) {
        return shared_mid_fused_on() && load_kernel(dev, d.registry(), elfs_dir, err) && ensure_out_row_scale(dev, max_rows, err);
    }

    // The plan of a step of `d`; `few_rows`: the few rows loop's plan when it runs the step's experts. The layers of
    // `moved` run where the caller starts them. Null: switched off, no FP8 weights or no layer to fuse.
    SharedMidFusedPlanIndex* plan_for(::ge::DirectScalCard& dev, RankDriver& d, uint64_t arena, const LiveStepBuffers& bufs,
                                      DenseFp8Cache* dense_fp8, const VmoePlanIndex* few_rows, const std::string& elfs_dir,
                                      uint32_t rank, bool move = false, const uint8_t* moved = nullptr,
                                      size_t moved_len = 0u) {
        if (!shared_mid_fused_on() || !dev.is_open() || !dev.has_qman_chain_sync()) return nullptr;
        if (!bufs.tpc_params_cb || !bufs.mme_addrs_cb || d.traces_batch_diff()) return nullptr;
        if (dense_fp8 == nullptr || !dense_fp8->ready || !dense_fp8->kernels_ready) return nullptr;
        const VmoePlanIndex* loop = few_rows != nullptr && few_rows->usable ? few_rows : nullptr;
        ::banz::core::ffn::GatedFfnStep s{
            .ops = d.trace().ops, .bufs = bufs, .elfs_dir = elfs_dir, .rows = d.rows(), .rank = rank, .dual = dual_mme_on()};
        s.key = step_key(d, arena, bufs, loop);
        if (move && moved != nullptr) s.moved = {moved, moved_len};
        s.taken           = [loop](int32_t lid) { return shared_mid_detail::taken_by_few_rows(loop, lid); };
        s.reader_rescales = [&d](int32_t lid) { return DenseFp8Cache::can_fuse_shdown_combine(d, lid); };
        return plan_step(dev, d.registry(), *dense_fp8, s);
    }

private:
    static uint64_t step_key(const RankDriver& d, uint64_t arena, const LiveStepBuffers& bufs, const VmoePlanIndex* loop) noexcept {
        const uint64_t mode = loop == nullptr ? 0ULL
                                              : static_cast<uint64_t>(loop->shared_overlap_mode & 0xFF) |
                                                    (loop->shared_overlap_fp8 ? 1ULL << 8u : 0ULL);
        uint64_t h = ::banz::core::part_ops::kSigSeed;
        for (uint64_t v : std::initializer_list<uint64_t>{reinterpret_cast<uintptr_t>(&d), arena, bufs.tpc_bind_key, mode,
                                                          dense_fp8_fuse_shdown_combine_on() ? 1u : 0u}) {
            h = ::banz::core::part_ops::mix_u64(h, v);
        }
        return h;
    }
};

} // namespace banz::dsv41

namespace banz::dsv41_weights {
using ::banz::dsv41::SharedMidFusedCache;
using ::banz::dsv41::SharedMidFusedPlanIndex;
using ::banz::dsv41::shared_mid_fused_on;
} // namespace banz::dsv41_weights
