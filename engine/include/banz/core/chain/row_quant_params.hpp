// SPDX-License-Identifier: Apache-2.0
#pragma once
// The launch that turns BF16 rows into FP8 with one scale a row.
#include "banz/core/chain/launch_fields.hpp"
#include "banz/direct_roce_nic.hpp"
#include "banz/scal_packets.hpp"

#include <algorithm>
#include <cstdint>

namespace banz::core::chain {

inline ::ge::TpcLaunchParams make_bf16_to_f8_quant_params(uint64_t kernel_va,
                                                          uint64_t code_hash,
                                                          bool small_vlm,
                                                          uint64_t in_bf16_va,
                                                          uint64_t out_f8_va,
                                                          uint64_t row_scale_va,
                                                          uint64_t dummy_col_va,
                                                          uint32_t k_dim,
                                                          uint32_t rows) {
    const uint32_t box0 = std::max(1u, (rows + banz::kG2DefaultTpcCores - 1u) / banz::kG2DefaultTpcCores);
    ::ge::TpcLaunchParams p{};
    ::banz::core::chain::put_kernel(p, kernel_va, code_hash, small_vlm);
    ::banz::core::chain::put_grid(p, {rows, 1u}, {box0, 1u});
    p.tensors = {
        ::ge::make_tpc_tensor_2d(in_bf16_va, ::ge::kTpcDtBf16, k_dim, rows),
        ::ge::make_tpc_tensor_2d(out_f8_va, ::ge::kTpcDtFp8_143, k_dim, rows),
        ::ge::make_tpc_tensor_2d(row_scale_va, ::ge::kTpcDtFp32, rows, 1u),
        ::ge::make_tpc_tensor_2d(dummy_col_va, ::ge::kTpcDtFp32, 1u, 1u),
    };
    p.srfs = {0u, rows, k_dim};
    return p;
}

}  // namespace banz::core::chain
