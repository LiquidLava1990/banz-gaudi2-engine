// SPDX-License-Identifier: Apache-2.0
#pragma once
// One dense GEMM in native FP8, any model: C[rows, n] BF16 = A[rows, k] FP8 x B[n, k]^T FP8. The launches around the
// matrix job (BF16 rows to FP8 with one scale a row, the rescale by row and column behind it, plain or with groups),
// the matrix job's templates (one job on both engines, or one half of the columns on each) and the launch that turns
// stored block scaled FP8 pieces into one power of two scale a column. Header only, no switch.
#include "banz/core/chain/launch_fields.hpp"
#include "banz/core/chain/row_quant_params.hpp"
#include "banz/core/chain/tpc_tensor.hpp"
#include "banz/core/experts/expert_mme.hpp"
#include "banz/core/mme_template_find.hpp"
#include "banz/direct_roce_nic.hpp"
#include "banz/mme_cache.hpp"
#include "banz/native_mme_desc.hpp"
#include "banz/scal_packets.hpp"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>

namespace banz::core::ffn {

using ::banz::core::chain::make_bf16_to_f8_quant_params;

// From this many rows on a job may go as two halves, one an engine; below, both engines share one job, so that the
// few rows of A are not read twice.
inline constexpr uint32_t kDenseFp8DualMmeMinRows = 5u;

inline constexpr uint32_t align_up_64_u32(uint32_t v) noexcept { return (v + 63u) & ~63u; }

inline bool dual_mme_shape_eligible(const ::ge::MmeShapeKey& key) noexcept {
    return key.batch == 1u && key.m > 0u && key.k > 0u && key.n >= 64u && (key.n % 64u) == 0u;
}

inline void choose_tpc_2d_box(uint32_t g0, uint32_t g1, uint32_t max_tpcs,
                              uint32_t& out_b0, uint32_t& out_b1) noexcept {
    const uint32_t s0   = std::max(1u, g0);
    const uint32_t s1   = std::max(1u, g1);
    const uint32_t tpcs = std::max(1u, max_tpcs);
    // Prefer splitting dim 1 across TPCs so each TPC reuses L0-cached col scales across rows,
    // while factoring dim 0 when dim 1 alone would leave TPC cores idle.
    uint32_t best_d0 = 1u;
    uint32_t best_d1 = std::min(s1, tpcs);
    uint64_t best_cost = uint64_t(-1);
    for (uint32_t d0 = 1u; d0 <= tpcs; ++d0) {
        if ((tpcs % d0) != 0u) continue;
        const uint32_t d1 = tpcs / d0;
        if (d0 > s0 && d0 > 1u) continue;
        if (d1 > s1 && d1 > 1u) continue;
        const uint32_t b0 = (s0 + d0 - 1u) / d0;
        const uint32_t b1 = (s1 + d1 - 1u) / d1;
        const uint64_t cost = uint64_t(b0) * uint64_t(b1);
        if (cost < best_cost || (cost == best_cost && d1 > best_d1)) {
            best_cost = cost;
            best_d0   = d0;
            best_d1   = d1;
        }
    }
    out_b0 = std::max(1u, (s0 + best_d0 - 1u) / best_d0);
    out_b1 = std::max(1u, (s1 + best_d1 - 1u) / best_d1);
}

// Compile an FP8_143 -> BF16 Gaudi 2 MME descriptor template (`fp8_bias_a = fp8_bias_b = 7`,
// `trans_a = 0`, `trans_b = 1`). Optionally enables `single_engine_independent` for Dual-MME.
inline std::optional<::ge::MmeDescriptorTemplate> compile_fp8_mme_template(
    const ::ge::MmeShapeKey& base_key,
    bool single_engine_independent = false,
    ::ge::MmeMemorySpace mem_b = ::ge::MmeMemorySpace::SRAM,
    std::string* err = nullptr) {
    ::ge::MmeShapeKey key = base_key;
    key.dtype     = ::ge::MmeDType::FP8_143;
    key.out_dtype = ::ge::MmeDType::BF16;
    key.trans_a   = 0u;
    key.trans_b   = 1u;

    ::ge::NativeMmeOptions opts{};
    opts.mem_b                     = mem_b;
    opts.fp8_bias_a                = 7u;
    opts.fp8_bias_b                = 7u;
    opts.fp8_bias_out              = 0u;
    opts.single_engine_independent = single_engine_independent;
    return ::banz::core::experts::compile_expert_mme({key, opts, /*need_engine_descs=*/true, "fp8_mme"}, err);
}

// Split a `single_engine_independent` template into dedicated MME engine 0 and engine 1 templates
// so adjacent independent tiles execute concurrently on MME Pair 0 and MME Pair 1.
inline bool split_dual_mme_template(const ::ge::MmeDescriptorTemplate& combined,
                                    ::ge::MmeDescriptorTemplate& out_e0,
                                    ::ge::MmeDescriptorTemplate& out_e1) {
    out_e0 = combined;
    out_e1 = combined;
    out_e0.descs.clear();
    out_e1.descs.clear();
    for (const auto& ed : combined.descs) {
        if (ed.engine_id == 0u) {
            out_e0.descs.push_back(ed);
        } else if (ed.engine_id == 1u) {
            out_e1.descs.push_back(ed);
        }
    }
    if (out_e0.descs.empty() || out_e1.descs.empty()) {
        out_e0.descs.clear();
        out_e1.descs.clear();
        return false;
    }
    out_e0.dwords = out_e0.descs.front().dwords;
    out_e1.dwords = out_e1.descs.front().dwords;
    return true;
}

// The rescale behind a job, in place safe with BF16 in (mode 1; mode 2 reads FP32):
// `out_bf16[n, t] = (mme_out[n, t] * c_scale[n]) * row_scale[t]` (in-place safe in Mode 1).
inline ::ge::TpcLaunchParams make_f8_post_mme_rescale_params(uint64_t kernel_va,
                                                             uint64_t code_hash,
                                                             bool small_vlm,
                                                             uint64_t in_va,
                                                             uint64_t out_va,
                                                             uint64_t row_scale_va,
                                                             uint64_t col_scale_va,
                                                             uint32_t n_dim,
                                                             uint32_t rows,
                                                             bool f32_in = false) {
    const uint32_t n_chunks = (n_dim + 127u) / 128u;
    uint32_t box0 = 1u;
    uint32_t box1 = 1u;
    choose_tpc_2d_box(n_chunks, rows, banz::kG2DefaultTpcCores, box0, box1);
    ::ge::TpcLaunchParams p{};
    chain::put_kernel(p, kernel_va, code_hash, small_vlm);
    chain::put_grid(p, {n_chunks, rows}, {box0, box1});
    p.tensors = {
        ::ge::make_tpc_tensor_2d(in_va, f32_in ? ::ge::kTpcDtFp32 : ::ge::kTpcDtBf16, n_dim, rows),
        ::ge::make_tpc_tensor_2d(out_va, ::ge::kTpcDtBf16, n_dim, rows),
        ::ge::make_tpc_tensor_2d(row_scale_va, ::ge::kTpcDtFp32, rows, 1u),
        ::ge::make_tpc_tensor_2d(col_scale_va, ::ge::kTpcDtFp32, n_dim, 1u),
    };
    p.srfs = {f32_in ? 2u : 1u, rows, n_dim};
    return p;
}

// Batched 3D post-MME rescale across `batch` experts in ONE TPC launch:
// `out_bf16[n, t, b] = (mme_out[n, t, b] * c_scale[n, b]) * row_scale[t, b]`.
inline ::ge::TpcLaunchParams make_f8_post_mme_rescale_batched_params(uint64_t kernel_va,
                                                                     uint64_t code_hash,
                                                                     bool small_vlm,
                                                                     uint64_t in_va,
                                                                     uint64_t out_va,
                                                                     uint64_t row_scale_va,
                                                                     uint64_t col_scale_va,
                                                                     uint32_t col_scale_stride_elems,
                                                                     uint32_t n_dim,
                                                                     uint32_t rows,
                                                                     uint32_t batch,
                                                                     bool f32_in = false) {
    const uint32_t n_chunks = (n_dim + 127u) / 128u;
    const uint32_t box2     = std::max(1u, (batch + banz::kG2DefaultTpcCores - 1u) / banz::kG2DefaultTpcCores);
    ::ge::TpcLaunchParams p{};
    chain::put_kernel(p, kernel_va, code_hash, small_vlm);
    chain::put_grid(p, {n_chunks, rows, batch}, {n_chunks, rows, box2});
    auto mk3d = [](uint64_t va, ::ge::TpcTensorDataType dt, uint32_t d0, uint32_t d1, uint32_t d2) {
        ::ge::BlockTpcTensor t = ::ge::make_tpc_tensor_2d(va, dt, d0, d1);
        t.dim_2_size   = d2;
        t.dim_2_stride = d0 * d1;
        return t;
    };
    ::ge::BlockTpcTensor cs = ::ge::make_tpc_tensor_2d(col_scale_va, ::ge::kTpcDtFp32, n_dim, batch);
    cs.dim_1_stride         = col_scale_stride_elems;
    p.tensors.reserve(4u);
    p.tensors.push_back(mk3d(in_va, f32_in ? ::ge::kTpcDtFp32 : ::ge::kTpcDtBf16, n_dim, rows, batch));
    p.tensors.push_back(mk3d(out_va, ::ge::kTpcDtBf16, n_dim, rows, batch));
    p.tensors.push_back(::ge::make_tpc_tensor_2d(row_scale_va, ::ge::kTpcDtFp32, rows, batch));
    p.tensors.push_back(cs);
    p.srfs = {f32_in ? 2u : 1u, rows, n_dim};
    return p;
}

// The quant launch with the shared exponent rounding of 32 value blocks before the FP8 values (kernel mode 3).
inline ::ge::TpcLaunchParams make_bf16_q32_to_f8_params(uint64_t kernel_va,
                                                        uint64_t code_hash,
                                                        bool small_vlm,
                                                        uint64_t in_bf16_va,
                                                        uint64_t out_f8_va,
                                                        uint64_t row_scale_va,
                                                        uint64_t dummy_col_va,
                                                        uint32_t k_dim,
                                                        uint32_t rows) {
    ::ge::TpcLaunchParams p = make_bf16_to_f8_quant_params(kernel_va, code_hash, small_vlm, in_bf16_va, out_f8_va,
                                                           row_scale_va, dummy_col_va, k_dim, rows);
    if (!p.srfs.empty()) p.srfs[0] = 3u;
    return p;
}

// Stored FP8 with one scale a 32 x 32 block -> FP8 with one power of two scale a column (B's rows, `piece_rows`).
//   mode 0: the piece holds the whole k: values and scales in one pass
//   mode 1: k in several pieces, pass 1: the scales alone (`flags` 0 writes them, else keeps the larger)
//   mode 2: pass 2: the values with the finished scales, rows `out_stride_k` apart
inline ::ge::TpcLaunchParams make_block_fp8_to_f8_params(uint64_t kernel_va,
                                                         uint64_t code_hash,
                                                         bool small_vlm,
                                                         uint64_t in_w_va,
                                                         uint64_t in_scale_va,
                                                         uint64_t out_f8_va,
                                                         uint64_t c_scale_va,
                                                         uint32_t piece_cols,
                                                         uint32_t piece_rows,
                                                         uint32_t out_stride_k,
                                                         uint32_t mode,
                                                         uint32_t flags = 0u) {
    const uint32_t sb_k = (piece_cols + 31u) / 32u;
    const uint32_t sb_n = (piece_rows + 31u) / 32u;
    const uint32_t box0 = std::max(1u, (piece_rows + banz::kG2DefaultTpcCores - 1u) / banz::kG2DefaultTpcCores);
    ::ge::TpcLaunchParams p{};
    chain::put_kernel(p, kernel_va, code_hash, small_vlm);
    chain::put_grid(p, {piece_rows, 1u}, {box0, 1u});
    p.tensors = {
        ::ge::make_tpc_tensor_2d(in_w_va, ::ge::kTpcDtUint8, piece_cols, piece_rows),
        ::ge::make_tpc_tensor_2d(in_scale_va, ::ge::kTpcDtUint8, sb_k, sb_n),
        // Mode 1 never touches the values: a valid address of one element.
        mode == 1u ? ::ge::make_tpc_tensor_2d(c_scale_va, ::ge::kTpcDtFp8_143, 1u, 1u)
                   : chain::tpc_tensor_2d_strided(out_f8_va, ::ge::kTpcDtFp8_143, piece_cols, piece_rows, out_stride_k),
        ::ge::make_tpc_tensor_2d(c_scale_va, ::ge::kTpcDtFp32, piece_rows, 1u),
    };
    p.srfs = {mode, flags};
    return p;
}

// `groups` GEMMs whose rows lie token by token, [rows, groups, k]: FP8 in the same order, the scales [groups, rows]
// with 64 value rows.
inline ::ge::TpcLaunchParams make_bf16_to_f8_grouped_params(uint64_t kernel_va,
                                                            uint64_t code_hash,
                                                            bool small_vlm,
                                                            uint64_t in_bf16_va,
                                                            uint64_t out_f8_va,
                                                            uint64_t row_scale_va,
                                                            uint64_t dummy_col_va,
                                                            uint32_t k_dim,
                                                            uint32_t rows,
                                                            uint32_t groups) {
    uint32_t box0 = 1u;
    uint32_t box1 = 1u;
    choose_tpc_2d_box(rows, groups, banz::kG2DefaultTpcCores, box0, box1);
    ::ge::TpcLaunchParams p{};
    chain::put_kernel(p, kernel_va, code_hash, small_vlm);
    chain::put_grid(p, {rows, groups}, {box0, box1});
    p.tensors = {
        chain::tpc_tensor_3d_strided(in_bf16_va, ::ge::kTpcDtBf16, k_dim, rows, groups * k_dim, groups, k_dim),
        chain::tpc_tensor_3d_strided(out_f8_va, ::ge::kTpcDtFp8_143, k_dim, rows, groups * k_dim, groups, k_dim),
        chain::tpc_tensor_2d_strided(row_scale_va, ::ge::kTpcDtFp32, rows, groups, align_up_64_u32(rows)),
        ::ge::make_tpc_tensor_2d(dummy_col_va, ::ge::kTpcDtFp32, 1u, 1u),
    };
    p.srfs = {0u, rows, k_dim};
    return p;
}

struct GroupedBox {
    uint32_t chunks = 1u;
    uint32_t rows   = 1u;
    uint32_t groups = 1u;
};

// How a grouped rescale of `n_chunks` x rows x groups is dealt to the TPC cores: whole rows while there are enough.
inline GroupedBox grouped_rescale_box(uint32_t n_chunks, uint32_t rows, uint32_t groups) noexcept {
    const uint32_t n_tpc = banz::kG2DefaultTpcCores;
    if (uint64_t(rows) * uint64_t(groups) >= uint64_t(n_tpc)) {
        const uint32_t g_split = std::min(groups, n_tpc);
        const uint32_t r_split = std::max(1u, n_tpc / g_split);
        return {n_chunks, (rows + r_split - 1u) / r_split, (groups + g_split - 1u) / g_split};
    }
    const uint32_t c_split = std::max(1u, n_tpc / std::max(1u, rows * groups));
    return {std::max(1u, (n_chunks + c_split - 1u) / c_split), 1u, 1u};
}

// The rescale behind a grouped job: out[n, t, g] = (in[n, t, g] * col_scale[n, g]) * row_scale[t, g].
inline ::ge::TpcLaunchParams make_f8_rescale_grouped_params(uint64_t kernel_va,
                                                            uint64_t code_hash,
                                                            bool small_vlm,
                                                            uint64_t in_va,
                                                            uint64_t out_va,
                                                            uint64_t row_scale_va,
                                                            uint64_t col_scale_va,
                                                            uint32_t n_dim,
                                                            uint32_t rows,
                                                            uint32_t groups) {
    const uint32_t   n_chunks = (n_dim + 127u) / 128u;
    const GroupedBox box      = grouped_rescale_box(n_chunks, rows, groups);
    ::ge::TpcLaunchParams p{};
    chain::put_kernel(p, kernel_va, code_hash, small_vlm);
    chain::put_grid(p, {n_chunks, rows, groups}, {box.chunks, box.rows, box.groups});
    p.tensors = {
        chain::tpc_tensor_3d_strided(in_va, ::ge::kTpcDtBf16, n_dim, rows, groups * n_dim, groups, n_dim),
        chain::tpc_tensor_3d_strided(out_va, ::ge::kTpcDtBf16, n_dim, rows, groups * n_dim, groups, n_dim),
        chain::tpc_tensor_2d_strided(row_scale_va, ::ge::kTpcDtFp32, rows, groups, align_up_64_u32(rows)),
        chain::tpc_tensor_2d_strided(col_scale_va, ::ge::kTpcDtFp32, n_dim, groups, n_dim),
    };
    p.srfs = {1u, rows, n_dim};
    return p;
}

// The dense job's template: B in HBM, A in HBM or SRAM.
inline std::optional<::ge::MmeDescriptorTemplate> compile_dense_fp8_mme_template(
    const ::ge::MmeShapeKey& base_key,
    bool single_engine_independent = false,
    ::ge::MmeMemorySpace mem_a = ::ge::MmeMemorySpace::HBM,
    std::string* err = nullptr) {
    if (mem_a == ::ge::MmeMemorySpace::HBM) {
        return compile_fp8_mme_template(base_key, single_engine_independent, ::ge::MmeMemorySpace::HBM, err);
    }
    ::ge::MmeShapeKey key = base_key;
    key.dtype             = ::ge::MmeDType::FP8_143;
    key.out_dtype         = ::ge::MmeDType::BF16;
    key.trans_a           = 0u;
    key.trans_b           = 1u;
    ::ge::NativeMmeOptions opts{};
    opts.mem_a                     = mem_a;
    opts.mem_b                     = ::ge::MmeMemorySpace::HBM;
    opts.mem_c                     = ::ge::MmeMemorySpace::HBM;
    opts.fp8_bias_a                = 7u;
    opts.fp8_bias_b                = 7u;
    opts.fp8_bias_out              = 0u;
    opts.single_engine_independent = single_engine_independent;
    std::string why;
    auto tmpl = ::banz::core::mme::build_template(key, opts, &why);
    if (!tmpl.has_value() && err != nullptr) *err = "dense_fp8_mme: " + why;
    return tmpl;
}

}  // namespace banz::core::ffn
