// SPDX-License-Identifier: Apache-2.0
#pragma once
// The launch makers of the direct decode chains over the bank's kernels.

#include "banz/core/chain/chain_ops.hpp"
#include "banz/core/chain/tpc_tensor.hpp"
#include "banz/core/direct/bank.hpp"
#include <utility>
#include <vector>

namespace banz::core::direct {

using ::banz::core::chain::tpc_tensor_1d;
using ::banz::core::chain::tpc_tensor_2d;
using ::banz::core::chain::tpc_tensor_2d_strided;
using ::banz::core::chain::tpc_tensor_3d;
using ::banz::core::chain::tpc_tensor_3d_strided;
using ::banz::core::chain::tpc_tensor_4d;
using ::banz::core::chain::tpc_tensor_4d_strided;
using ::banz::core::chain::tpc_tensor_va;
inline void dd_set_tensor_va(::ge::BlockTpcTensor& t, uint64_t va) noexcept {
    t.base_addr_low  = static_cast<uint32_t>(va & 0xFFFFFFFFULL);
    t.base_addr_high = static_cast<uint32_t>(va >> 32u);
}

namespace launches {

inline constexpr int32_t dd_disjoint_tpc_start(bool enabled,
                                               uint32_t start_core,
                                               uint32_t max_tpcs = kDirectDecodeDefaultTpcCores) noexcept {
    return (enabled && start_core < max_tpcs) ? static_cast<int32_t>(start_core) : -1;
}

inline constexpr uint8_t dd_smart_inv_flag(bool enabled, uint8_t flag) noexcept {
    return enabled ? flag : 0u;
}

// The TPC and MME op makers are the core ones (banz/core/chain/chain_ops.hpp); these names stay for the other
// areas' files.
inline ::banz::core::chain::TpcKernelRef dd_kernel_ref(const DirectDecodeKernelEntry& k) noexcept {
    return ::banz::core::chain::TpcKernelRef{k.hbm_va, k.code_hash, k.small_vlm, k.join_mode};
}

inline ::ge::ChainOpSpec make_tpc_op(const DirectDecodeKernelEntry& k,
                                     std::vector<::ge::BlockTpcTensor> tensors,
                                     std::vector<uint32_t> srfs,
                                     uint32_t grid0,
                                     uint32_t active_tpcs,
                                     uint32_t wait_mask,
                                     int32_t signal_slot,
                                     bool pin_tpc0 = false,
                                     int32_t explicit_start_tpc = -1,
                                     uint8_t extra_flags = 0u) {
    return ::banz::core::chain::tpc_op(dd_kernel_ref(k), std::move(tensors), std::move(srfs), grid0, active_tpcs,
                                       wait_mask, signal_slot, pin_tpc0, explicit_start_tpc, extra_flags);
}

inline ::ge::ChainOpSpec make_tpc_op_3d(const DirectDecodeKernelEntry& k,
                                         std::vector<::ge::BlockTpcTensor> tensors,
                                         std::vector<uint32_t> srfs,
                                         uint32_t grid0,
                                         uint32_t grid1,
                                         uint32_t grid2,
                                         uint32_t box0,
                                         uint32_t box1,
                                         uint32_t box2,
                                         uint32_t wait_mask,
                                         int32_t signal_slot,
                                         bool pin_tpc0 = false,
                                         int32_t explicit_start_tpc = -1,
                                         uint8_t extra_flags = 0u) {
    return ::banz::core::chain::tpc_op_3d(dd_kernel_ref(k), std::move(tensors), std::move(srfs), {grid0, grid1, grid2},
                                          {box0, box1, box2}, wait_mask, signal_slot, pin_tpc0, explicit_start_tpc,
                                          extra_flags);
}

inline ::ge::ChainOpSpec make_mme_op(const ::ge::MmeDescriptorTemplate* tmpl,
                                     uint64_t addr_a,
                                     uint64_t addr_b,
                                     uint64_t addr_c,
                                     uint32_t wait_mask,
                                     int32_t signal_slot,
                                     uint64_t addr_cout1 = 0ULL) {
    return ::banz::core::chain::mme_op(tmpl, addr_a, addr_b, addr_c, wait_mask, signal_slot, addr_cout1);
}

using ::banz::core::chain::mme_sob_bit;
using ::banz::core::chain::tpc_sob_bit;

} // namespace launches

} // namespace banz::core::direct
