// SPDX-License-Identifier: Apache-2.0
#pragma once
// The launches of the packed 4 bit to FP8 unpack kernel: the channel scale scan, one matrix into a bank, two matrices
// in one launch. Sizes and addresses are arguments.

#include "banz/core/chain/launch_fields.hpp"
#include "banz/direct_roce_nic.hpp"
#include "banz/hw_direct_scal.hpp"

#include <algorithm>
#include <cstdint>

namespace banz::core::experts {

// Mode 0 (`compute_chan_scale`): computes per-channel PoT `c_code` (u8 [N]) and `c_scale` (FP32 [N])
// from UE8M0 block scales `[K/32, N]`.
// K the per-channel scale scan and the FP8 unpack take: whole 256 wide tiles, or those plus one 64 wide tail (the
// 576 wide side of a TP4-sharded routed expert).
inline constexpr bool fp8_chan_k_ok(uint32_t k_dim) noexcept {
    return k_dim >= 64u && ((k_dim % 256u) == 0u || (k_dim % 256u) == 64u);
}

// SRF 0 of the Mode 0 scan: K / 256 tiles, or 0 for a K with a tail, which makes the kernel scan every scale block
// of `in_scales` dim 0 (K / 32, the tail's two included) instead of 8 a tile.
inline constexpr uint32_t fp8_chan_scan_tiles_k(uint32_t k_dim) noexcept {
    return (k_dim % 256u) == 0u ? k_dim / 256u : 0u;
}

inline ::ge::TpcLaunchParams make_fp8_chan_scale_params(uint64_t kernel_va,
                                                        uint64_t code_hash,
                                                        bool small_vlm,
                                                        uint64_t in_scales_va,
                                                        uint64_t c_code_va,
                                                        uint64_t c_scale_va,
                                                        uint32_t k_dim,
                                                        uint32_t n_dim) {
    const uint32_t tiles_k = fp8_chan_scan_tiles_k(k_dim);
    const uint32_t kb_dim  = k_dim / 32u;
    const uint32_t box0    = std::max(1u, (n_dim + banz::kG2DefaultTpcCores - 1u) / banz::kG2DefaultTpcCores);
    ::ge::TpcLaunchParams p{};
    p.kernel_text_hbm_va = kernel_va;
    p.code_hash          = code_hash;
    p.small_vlm          = small_vlm;
    p.grid_size[0]       = n_dim;
    p.grid_size[1]       = 1u;
    p.box_size[0]        = box0;
    p.box_size[1]        = 1u;
    p.tensors.reserve(5u);
    // t0 (in_packed_w) and t2 (out_sram_f8) are dummies (>=1 elem) in Mode 0.
    p.tensors.push_back(::ge::make_tpc_tensor_2d(in_scales_va, ::ge::kTpcDtUint8, 1u, 1u));
    p.tensors.push_back(::ge::make_tpc_tensor_2d(in_scales_va, ::ge::kTpcDtUint8, kb_dim, n_dim));
    p.tensors.push_back(::ge::make_tpc_tensor_2d(c_code_va, ::ge::kTpcDtUint8, 1u, 1u));
    p.tensors.push_back(::ge::make_tpc_tensor_2d(c_code_va, ::ge::kTpcDtUint8, n_dim, 1u));
    p.tensors.push_back(::ge::make_tpc_tensor_2d(c_scale_va, ::ge::kTpcDtFp32, n_dim, 1u));
    p.srfs = {tiles_k, n_dim, 0u};
    return p;
}

// Modes 1 / 2 (`unpack_sram_f8`): unpacks OCP MXFP4 `[K/2, N]` + UE8M0 `[K/32, N]` + `c_code[N]`
// directly to contiguous 1-byte/weight `FP8_143` `[K, N]` in 48 MiB SRAM.
inline ::ge::TpcLaunchParams make_fp8_unpack_sram_params(uint64_t kernel_va,
                                                         uint64_t code_hash,
                                                         bool small_vlm,
                                                         uint64_t in_packed_w_va,
                                                         uint64_t in_scales_va,
                                                         uint64_t out_sram_f8_va,
                                                         uint64_t c_code_va,
                                                         uint64_t c_scale_va,
                                                         uint32_t k_dim,
                                                         uint32_t n_dim,
                                                         bool is_swz) {
    const uint32_t tiles_k = k_dim / 256u;
    const uint32_t box1    = std::max(1u, (n_dim + banz::kG2DefaultTpcCores - 1u) / banz::kG2DefaultTpcCores);
    ::ge::TpcLaunchParams p{};
    ::banz::core::chain::put_kernel(p, kernel_va, code_hash, small_vlm);
    ::banz::core::chain::put_grid(p, {tiles_k, n_dim}, {tiles_k, box1});
    p.tensors = {
        ::ge::make_tpc_tensor_2d(in_packed_w_va, ::ge::kTpcDtUint8, k_dim / 2u, n_dim),
        ::ge::make_tpc_tensor_2d(in_scales_va, ::ge::kTpcDtUint8, k_dim / 32u, n_dim),
        ::ge::make_tpc_tensor_2d(out_sram_f8_va, ::ge::kTpcDtFp8_143, k_dim, n_dim),
        ::ge::make_tpc_tensor_2d(c_code_va, ::ge::kTpcDtUint8, n_dim, 1u),
        ::ge::make_tpc_tensor_2d(c_scale_va, ::ge::kTpcDtFp32, n_dim, 1u),
    };
    p.srfs = {tiles_k, n_dim, is_swz ? 1u : 2u};
    return p;
}

// core_mxfp4_unpack_fast_f8: the linear unpack of one matrix of whole 256 wide tiles, the channel codes ready (mode 0 of
// the kernel above wrote them). Same grid, box, sources and output bytes as make_fp8_unpack_sram_params with is_swz false.
inline constexpr bool fp8_unpack_fast_takes(bool is_swz, uint32_t k_dim) noexcept {
    return !is_swz && k_dim != 0u && (k_dim % 256u) == 0u;
}

// core_mxfp4_unpack_fast_f8_swz: SWZ-0x100 fast unpack, same 9-tensor/3-SRF ABI as stock_lu.
// Enabled only for K=4096 (T=16); K=2304 (T=9) stays on stock_lu.
inline constexpr bool fp8_unpack_fast_swz_takes(bool is_swz, uint32_t k_dim) noexcept {
    return is_swz && k_dim == 4096u;
}

inline ::ge::TpcLaunchParams make_fp8_unpack_fast_params(uint64_t kernel_va, uint64_t code_hash, bool small_vlm,
                                                         uint64_t in_packed_w_va, uint64_t in_scales_va, uint64_t out_sram_f8_va,
                                                         uint64_t c_code_va, uint32_t k_dim, uint32_t n_dim) {
    ::ge::TpcLaunchParams p = make_fp8_unpack_sram_params(kernel_va, code_hash, small_vlm, in_packed_w_va, in_scales_va,
                                                          out_sram_f8_va, c_code_va, c_code_va, k_dim, n_dim, false);
    p.tensors.pop_back();  // no channel scale table
    p.srfs.pop_back();     // no mode
    return p;
}

// Mode 3 (`unpack_sram_f8_dual_w13`): fused dual-matrix SWZ 0x100 unpack of w1 (T0..T3) + w3 (T5..T8)
// into two SRAM banks simultaneously in ONE 24-TPC launch (`grid = {K/256, 2*N}`, `box = {K/256, ceil(2*N/24)}`).
inline ::ge::TpcLaunchParams make_fp8_unpack_sram_dual_w13_params(uint64_t kernel_va,
                                                                  uint64_t code_hash,
                                                                  bool small_vlm,
                                                                  uint64_t w1_packed_va,
                                                                  uint64_t w1_scales_va,
                                                                  uint64_t w1_out_sram_va,
                                                                  uint64_t w1_c_code_va,
                                                                  uint64_t dummy_c_scale_va,
                                                                  uint64_t w3_packed_va,
                                                                  uint64_t w3_scales_va,
                                                                  uint64_t w3_out_sram_va,
                                                                  uint64_t w3_c_code_va,
                                                                  uint32_t k_dim,
                                                                  uint32_t n_dim) {
    const uint32_t tiles_k    = k_dim / 256u;
    const uint32_t total_cols = n_dim * 2u;
    const uint32_t box1       = std::max(1u, (total_cols + banz::kG2DefaultTpcCores - 1u) / banz::kG2DefaultTpcCores);
    ::ge::TpcLaunchParams p{};
    ::banz::core::chain::put_kernel(p, kernel_va, code_hash, small_vlm);
    ::banz::core::chain::put_grid(p, {tiles_k, total_cols}, {tiles_k, box1});
    p.tensors = {
        ::ge::make_tpc_tensor_2d(w1_packed_va,     ::ge::kTpcDtUint8,   k_dim / 2u,  n_dim),
        ::ge::make_tpc_tensor_2d(w1_scales_va,     ::ge::kTpcDtUint8,   k_dim / 32u, n_dim),
        ::ge::make_tpc_tensor_2d(w1_out_sram_va,   ::ge::kTpcDtFp8_143, k_dim,       n_dim),
        ::ge::make_tpc_tensor_2d(w1_c_code_va,     ::ge::kTpcDtUint8,   n_dim,       1u),
        ::ge::make_tpc_tensor_2d(dummy_c_scale_va, ::ge::kTpcDtFp32,    n_dim,       1u),
        ::ge::make_tpc_tensor_2d(w3_packed_va,     ::ge::kTpcDtUint8,   k_dim / 2u,  n_dim),
        ::ge::make_tpc_tensor_2d(w3_scales_va,     ::ge::kTpcDtUint8,   k_dim / 32u, n_dim),
        ::ge::make_tpc_tensor_2d(w3_out_sram_va,   ::ge::kTpcDtFp8_143, k_dim,       n_dim),
        ::ge::make_tpc_tensor_2d(w3_c_code_va,     ::ge::kTpcDtUint8,   n_dim,       1u),
    };
    p.srfs = {tiles_k, n_dim, 3u};
    return p;
}

}  // namespace banz::core::experts
