// SPDX-License-Identifier: Apache-2.0
#pragma once
// Batched post matrix rescale runs and their kernel arguments.

#include "banz/core/chain/launch_fields.hpp"
#include "banz/core/experts/wc_copy.hpp"
#include "banz/core/experts/tight_m_plan.hpp"

namespace banz::core::experts {

struct TightMRescaleRun {
    bool     is_replica = false;
    uint32_t e_id       = 0u; // valid when is_replica == true
    uint32_t row_off    = 0u;
    uint32_t rows       = 0u;
};

// Coalesce active Tight-M expert groups `[eg_beg, eg_end)` into minimal rescale runs:
// - Maximal contiguous runs of primary local experts (`local_e < n_local`) merge into ONE
//   batched Mode-2 rescale op (1 single 24-TPC op covering the entire layer when EPLB is inactive).
// - EPLB replica experts (`local_e >= n_local`, whose column scales live in the replica slab)
//   emit 1 Mode-1 rescale op each on their exact disjoint row slice.
inline void build_tight_m_rescale_runs(const std::vector<TightMExpertGroup>& groups,
                                       uint32_t eg_beg,
                                       uint32_t eg_end,
                                       uint32_t n_local,
                                       std::vector<TightMRescaleRun>& out_runs) {
    out_runs.clear();
    for (uint32_t gi = eg_beg; gi < eg_end; ++gi) {
        const TightMExpertGroup& eg = groups[gi];
        if (eg.total_rows == 0u) continue;
        if (eg.local_e < n_local) {
            if (!out_runs.empty() && !out_runs.back().is_replica &&
                out_runs.back().row_off + out_runs.back().rows == eg.row_off) {
                out_runs.back().rows += eg.total_rows;
            } else {
                out_runs.push_back(TightMRescaleRun{false, 0u, eg.row_off, eg.total_rows});
            }
        } else {
            out_runs.push_back(TightMRescaleRun{true, eg.local_e, eg.row_off, eg.total_rows});
        }
    }
}

// Allocate `n_tpc` cores proportionally to each rescale run's row count (`2 <= runs.size() <= n_tpc`),
// guaranteeing at least 1 core per run and exact sum `== n_tpc`.
inline void allocate_tight_m_rescale_tpcs(const std::vector<TightMRescaleRun>& runs,
                                          uint32_t n_tpc,
                                          std::array<uint32_t, 32>& out_tpcs) noexcept {
    const uint32_t k = static_cast<uint32_t>(runs.size());
    uint64_t tot_rows = 0ULL;
    for (uint32_t i = 0u; i < k && i < 32u; ++i) {
        out_tpcs[i] = 1u;
        tot_rows += runs[i].rows;
    }
    const uint32_t rem = (n_tpc > k) ? (n_tpc - k) : 0u;
    if (rem == 0u || tot_rows == 0ULL || k == 0u) return;
    uint32_t given = 0u;
    for (uint32_t i = 0u; i < k && i < 32u; ++i) {
        const uint32_t extra = static_cast<uint32_t>((uint64_t(rem) * runs[i].rows) / tot_rows);
        out_tpcs[i] += extra;
        given += extra;
    }
    while (given < rem) {
        uint32_t best = 0u;
        uint64_t best_num = uint64_t(runs[0].rows);
        uint64_t best_den = uint64_t(out_tpcs[0]);
        for (uint32_t i = 1u; i < k && i < 32u; ++i) {
            if (uint64_t(runs[i].rows) * best_den > best_num * uint64_t(out_tpcs[i])) {
                best = i;
                best_num = uint64_t(runs[i].rows);
                best_den = uint64_t(out_tpcs[i]);
            }
        }
        ++out_tpcs[best];
        ++given;
    }
}

// Populate `TpcLaunchParams` in-place for batched per-row-expert post-MME rescale via
// `banz_moe_mme_ops_bf16.o` Mode 2 (`flags = 2` or `18` [per-column FP32 `w_scales`, BF16 in-place,
// optional bit 4 = skip invalid/pad-row stores], `num_kb = 1`):
//   `out_bf16[n, m] = (mme_out[n, m] * w_scales[n, 0, slot_exp[m]]) * row_scale[m]`.
inline void fill_tight_m_batched_rescale_params_into(::ge::TpcLaunchParams& p,
                                                     uint64_t moe_ops_va,
                                                     uint64_t moe_ops_hash,
                                                     bool moe_ops_small_vlm,
                                                     uint64_t io_va,
                                                     uint64_t col_scale_base_va,
                                                     uint32_t col_scale_stride_elems,
                                                     uint32_t n_local,
                                                     uint64_t slot_exp_va,
                                                     uint64_t row_scale_va,
                                                     uint64_t dummy_va,
                                                     uint32_t n_dim,
                                                     uint32_t m_rows,
                                                     uint32_t alloc_tpcs,
                                                     bool skip_invalid_store = false) {
    const uint32_t n_chunks = (n_dim + 127u) / 128u;
    uint32_t box0 = 1u;
    uint32_t box1 = 1u;
    if (skip_invalid_store && alloc_tpcs == 24u && (n_chunks % 8u) == 0u && m_rows >= 6u) {
        // 8x3 2D decomposition across N-chunks and rows: each TPC spans 1/3 of all rows
        // (smoothing hot-expert-first real/pad skew by 3-4x) and touches only 1/8 of the
        // per-expert column-scale table (2.5 KiB/expert -> 100% L0 hit rate, 24 exact boxes).
        box0 = n_chunks / 8u;
        box1 = (m_rows + 2u) / 3u;
    } else {
        choose_tpc_2d_box(n_chunks, m_rows, std::max(1u, alloc_tpcs), box0, box1);
    }

    auto mk_t3d = [](uint64_t va, ::ge::TpcTensorDataType dt,
                     uint32_t d0, uint32_t d1, uint32_t d2,
                     uint32_t s1, uint32_t s2) noexcept -> ::ge::BlockTpcTensor {
        const uint32_t ad0 = std::max(1u, d0);
        const uint32_t ad1 = std::max(1u, d1);
        const uint32_t ad2 = std::max(1u, d2);
        ::ge::BlockTpcTensor t = ::ge::make_tpc_tensor_2d(va, dt, ad0, ad1);
        t.dim_1_stride = (s1 != 0u) ? s1 : ad0;
        t.dim_2_size   = ad2;
        t.dim_2_stride = (s2 != 0u) ? s2 : (t.dim_1_stride * ad1);
        t.dim_3_size   = 1u;
        t.dim_3_stride = t.dim_2_stride * ad2;
        t.dim_4_size   = 1u;
        t.dim_4_stride = t.dim_3_stride;
        const uint32_t last_dim = (ad2 > 1u) ? 2u : ((ad1 > 1u) ? 1u : 0u);
        t.tensor_config = (t.tensor_config & ~(0x7u << 16)) | (last_dim << 16);
        return t;
    };

    ::banz::core::chain::put_kernel(p, moe_ops_va, moe_ops_hash, moe_ops_small_vlm);
    p.wr_rate_limit_rst_token = ::ge::kTpcDefaultWrRateLimitRstToken;
    p.rd_rate_limit_rst_token = ::ge::kTpcDefaultRdRateLimitRstToken;
    for (int i = 0; i < 5; ++i) {
        p.base_cord[i] = 0u;
        p.grid_size[i] = 1u;
        p.box_size[i]  = 1u;
    }
    ::banz::core::chain::put_grid(p, {n_chunks, m_rows}, {box0, box1});

    if (p.tensors.size() != 6u) p.tensors.resize(6u);
    p.tensors[0] = mk_t3d(io_va, ::ge::kTpcDtBf16, n_dim, m_rows, 1u, n_dim, n_dim * m_rows);
    p.tensors[1] = mk_t3d(col_scale_base_va, ::ge::kTpcDtFp32, n_dim, 1u, n_local, n_dim, col_scale_stride_elems);
    p.tensors[2] = ::ge::make_tpc_tensor_2d(slot_exp_va, ::ge::kTpcDtInt32, m_rows, 1u);
    p.tensors[3] = ::ge::make_tpc_tensor_2d(row_scale_va, ::ge::kTpcDtFp32, m_rows, 1u);
    p.tensors[4] = ::ge::make_tpc_tensor_2d(io_va, ::ge::kTpcDtBf16, n_dim, m_rows);
    p.tensors[5] = ::ge::make_tpc_tensor_2d(dummy_va, ::ge::kTpcDtFp32, 1u, 1u);

    if (p.srfs.size() != 6u) p.srfs.resize(6u);
    p.srfs[0] = 2u;
    p.srfs[1] = n_dim;
    p.srfs[2] = m_rows;
    p.srfs[3] = 1u;
    p.srfs[4] = skip_invalid_store ? 18u : 2u;
    p.srfs[5] = 0u;
}

// Populate `TpcLaunchParams` in-place for fused post-Up-MME Up-Rescale + Clamped SwiGLU * route_w +
// UE8M0 Q32 + dynamic per-row FP8_143 quant via `banz_moe_mme_ops_bf16.o` Mode 6 (0-ULP bit-exact).
inline void fill_fused_up_swiglu_q32_f8_params_into(::ge::TpcLaunchParams& p,
                                                    uint64_t moe_ops_va,
                                                    uint64_t moe_ops_hash,
                                                    bool moe_ops_small_vlm,
                                                    uint64_t gu_va,
                                                    uint64_t col_scale_base_va,
                                                    uint32_t col_scale_stride_elems,
                                                    uint32_t n_experts,
                                                    uint64_t slot_exp_va,
                                                    uint64_t act_f8_va,
                                                    uint64_t x_rs_va,
                                                    uint64_t act_rs_va,
                                                    uint64_t route_w_va,
                                                    uint32_t inter,
                                                    uint32_t m_rows,
                                                    uint32_t m_exp_arg,
                                                    uint32_t mode6_flags,
                                                    uint32_t alloc_tpcs) {
    const uint32_t eff_tpcs = std::max(1u, alloc_tpcs);
    const bool use_blk8_cyclic = ((mode6_flags & 2u) == 0u) && eff_tpcs >= 2u && m_rows >= eff_tpcs * 8u;
    const uint32_t tpcs = use_blk8_cyclic ? eff_tpcs : std::min(std::max(1u, m_rows), eff_tpcs);
    const uint32_t box0 = use_blk8_cyclic ? 1u : std::max(1u, (m_rows + tpcs - 1u) / tpcs);
    const uint32_t eff_m_exp = use_blk8_cyclic ? tpcs : m_exp_arg;
    const uint32_t eff_flags = use_blk8_cyclic ? (mode6_flags | 16u) : mode6_flags;

    auto mk_t2d_s = [](uint64_t va, ::ge::TpcTensorDataType dt,
                       uint32_t d0, uint32_t d1, uint32_t s1) noexcept -> ::ge::BlockTpcTensor {
        const uint32_t ad0 = std::max(1u, d0);
        const uint32_t ad1 = std::max(1u, d1);
        ::ge::BlockTpcTensor t = ::ge::make_tpc_tensor_2d(va, dt, ad0, ad1);
        t.dim_1_stride = (s1 != 0u) ? s1 : ad0;
        t.dim_2_size   = 1u;
        t.dim_2_stride = t.dim_1_stride * ad1;
        t.dim_3_size   = 1u;
        t.dim_3_stride = t.dim_2_stride;
        t.dim_4_size   = 1u;
        t.dim_4_stride = t.dim_3_stride;
        const uint32_t last_dim = (ad1 > 1u) ? 1u : 0u;
        t.tensor_config = (t.tensor_config & ~(0x7u << 16)) | (last_dim << 16);
        return t;
    };

    const bool in_place_rs = (act_rs_va == x_rs_va);
    const uint32_t rs_stride_elems =
        in_place_rs ? std::max(1u, m_rows)
                    : static_cast<uint32_t>((act_rs_va - x_rs_va) / sizeof(float));

    ::banz::core::chain::put_kernel(p, moe_ops_va, moe_ops_hash, moe_ops_small_vlm);
    p.wr_rate_limit_rst_token = ::ge::kTpcDefaultWrRateLimitRstToken;
    p.rd_rate_limit_rst_token = ::ge::kTpcDefaultRdRateLimitRstToken;
    for (int i = 0; i < 5; ++i) {
        p.base_cord[i] = 0u;
        p.grid_size[i] = 1u;
        p.box_size[i]  = 1u;
    }
    p.grid_size[0] = use_blk8_cyclic ? tpcs : m_rows;
    p.box_size[0]  = box0;

    if (p.tensors.size() != 6u) p.tensors.resize(6u);
    p.tensors[0] = ::ge::make_tpc_tensor_2d(gu_va, ::ge::kTpcDtBf16, 2u * inter, m_rows);
    p.tensors[1] = mk_t2d_s(col_scale_base_va, ::ge::kTpcDtFp32, 2u * inter, n_experts, col_scale_stride_elems);
    p.tensors[2] = ::ge::make_tpc_tensor_2d(
        slot_exp_va, ::ge::kTpcDtInt32, ((eff_flags & 3u) != 0u) ? 1u : m_rows, 1u);
    p.tensors[3] = ::ge::make_tpc_tensor_2d(act_f8_va, ::ge::kTpcDtUint8, inter, m_rows);
    p.tensors[4] = mk_t2d_s(x_rs_va, ::ge::kTpcDtFp32, m_rows, in_place_rs ? 1u : 2u, rs_stride_elems);
    p.tensors[5] = ::ge::make_tpc_tensor_2d(route_w_va, ::ge::kTpcDtFp32, m_rows, 1u);

    uint32_t limit_bits = 0u;
    const float limit = 10.0f;
    std::memcpy(&limit_bits, &limit, sizeof(limit_bits));
    if (p.srfs.size() != 6u) p.srfs.resize(6u);
    p.srfs[0] = 6u;
    p.srfs[1] = inter;
    p.srfs[2] = m_rows;
    p.srfs[3] = eff_m_exp;
    p.srfs[4] = eff_flags;
    p.srfs[5] = limit_bits;
}

inline ::ge::TpcLaunchParams make_tight_m_batched_rescale_params(uint64_t moe_ops_va,
                                                                 uint64_t moe_ops_hash,
                                                                 bool moe_ops_small_vlm,
                                                                 uint64_t io_va,
                                                                 uint64_t col_scale_base_va,
                                                                 uint32_t col_scale_stride_elems,
                                                                 uint32_t n_local,
                                                                 uint64_t slot_exp_va,
                                                                 uint64_t row_scale_va,
                                                                 uint64_t dummy_va,
                                                                 uint32_t n_dim,
                                                                 uint32_t m_rows,
                                                                 uint32_t alloc_tpcs = banz::kG2DefaultTpcCores) {
    ::ge::TpcLaunchParams p{};
    fill_tight_m_batched_rescale_params_into(p, moe_ops_va, moe_ops_hash, moe_ops_small_vlm,
                                             io_va, col_scale_base_va, col_scale_stride_elems, n_local,
                                             slot_exp_va, row_scale_va, dummy_va, n_dim, m_rows, alloc_tpcs);
    return p;
}

} // namespace banz::core::experts
