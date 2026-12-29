// SPDX-License-Identifier: Apache-2.0
#pragma once
// The unpack form of DeepSeek's routed expert weights for the core expert loop (banz/core/experts/unpack_kernel.hpp):
// swizzled or linear MXFP4 to FP8 [C][K] with the builders of banz_dsv41_fp8_mme.hpp, registered before main.

#include "banz/core/experts/unpack_kernel.hpp"
#include "banz_dsv41_fp8_mme.hpp"

namespace banz::dsv41 {

inline ::ge::TpcLaunchParams swz_unpack_one(const ::banz::core::experts::UnpackKernelRef& kernel,
                                            const ::banz::core::experts::UnpackSource& src, uint64_t dst_va,
                                            uint32_t k_dim, uint32_t n_dim) {
    if (kernel.fast_f8) {
        return ::banz::core::experts::make_fp8_unpack_fast_params(kernel.va, kernel.hash, kernel.small_vlm, src.packed_va,
                                                                  src.scale_va, dst_va, src.c_code_va, k_dim, n_dim);
    }
    return make_fp8_unpack_sram_params(kernel.va, kernel.hash, kernel.small_vlm, src.packed_va, src.scale_va, dst_va,
                                       src.c_code_va, src.c_scale_va, k_dim, n_dim, src.swizzled);
}

// The pair kernel takes one per channel scale table (w1's); w3's scale field is not read.
inline ::ge::TpcLaunchParams swz_unpack_pair(const ::banz::core::experts::UnpackKernelRef& kernel,
                                             const ::banz::core::experts::UnpackSource& w1, uint64_t w1_dst_va,
                                             const ::banz::core::experts::UnpackSource& w3, uint64_t w3_dst_va,
                                             uint32_t k_dim, uint32_t n_dim) {
    return make_fp8_unpack_sram_dual_w13_params(kernel.va, kernel.hash, kernel.small_vlm, w1.packed_va, w1.scale_va,
                                                w1_dst_va, w1.c_code_va, w1.c_scale_va, w3.packed_va, w3.scale_va,
                                                w3_dst_va, w3.c_code_va, k_dim, n_dim);
}

inline const bool kSwzUnpackFormRegistered = ::banz::core::experts::register_unpack_kernel_form(
    {"mxfp4 swizzled or linear to FP8 [C][K]", true, &swz_unpack_one, &swz_unpack_pair});

}  // namespace banz::dsv41
