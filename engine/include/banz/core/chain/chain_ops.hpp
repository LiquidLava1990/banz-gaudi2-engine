// Core step chain: the TPC and MME op makers every model step chain builds its ops with. Header only, no switch.
// One TPC op form: barriers, SOB slots, an optional fixed start engine and extra flags; a joined program's form
// (kernel join_mode >= 0) takes its mode word as SRF 0 ahead of the kernel's own SRFs. One MME op form: the three
// (or four, with Cout1) addresses; the exact memory footprint for back to back MME elision is a separate stamp a
// chain asks for with its own sentinel VA base (a sentinel address leaves the footprint invalid).
#pragma once

#include "banz/hw_direct_scal.hpp"
#include "banz/mme_cache.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <utility>
#include <vector>

namespace banz::core::chain {

// A loaded TPC kernel as a chain op needs it (a model's kernel bank entry is turned into this at the op maker).
struct TpcKernelRef {
    uint64_t hbm_va    = 0ULL;
    uint64_t code_hash = 0ULL;
    bool     small_vlm = false;
    int32_t  join_mode = -1;  // >= 0: a form of a joined program, launched with this mode word as SRF 0; -1: its own
    bool     valid() const noexcept { return hbm_va != 0ULL; }
};

inline constexpr uint32_t tpc_sob_bit(uint32_t slot) noexcept {
    return 1u << (slot & 15u);
}

inline constexpr uint32_t mme_sob_bit(uint32_t slot) noexcept {
    return 1u << (16u + (slot & 7u));
}

inline ::ge::ChainOpSpec tpc_op_base(const TpcKernelRef& k,
                                     std::vector<::ge::BlockTpcTensor> tensors,
                                     std::vector<uint32_t> srfs,
                                     uint32_t wait_mask,
                                     int32_t signal_slot,
                                     bool pin_tpc0,
                                     int32_t explicit_start_tpc,
                                     uint8_t extra_flags) {
    ::ge::ChainOpSpec op{};
    op.engine_group = ::ge::kScalGroupTpc;
    op.kind         = ::ge::ChainOpKind::kNormal;
    op.wait_before  = ::ge::ChainBarrierMode::kNone;
    const bool has_explicit_start = pin_tpc0 || (explicit_start_tpc >= 0);
    op.flags        = static_cast<uint8_t>(::ge::kChainOpExplicitSobSlots |
                                           (has_explicit_start ? ::ge::kChainOpExplicitTpcStart : 0u) |
                                           extra_flags);
    op.tpc_start_engine = (explicit_start_tpc >= 0) ? static_cast<uint8_t>(explicit_start_tpc) : 0u;
    op.wait_sob_mask    = wait_mask;
    op.signal_after     = signal_slot >= 0;
    op.signal_sob_slot  = (signal_slot >= 0) ? static_cast<uint8_t>(signal_slot) : 0u;
    if (k.join_mode >= 0) srfs.insert(srfs.begin(), static_cast<uint32_t>(k.join_mode));
    op.tpc.kernel_text_hbm_va = k.hbm_va;
    op.tpc.code_hash          = k.code_hash;
    op.tpc.small_vlm          = k.small_vlm;
    op.tpc.tensors            = std::move(tensors);
    op.tpc.srfs               = std::move(srfs);
    return op;
}

// One dim grid spread over active_tpcs engines (box = ceil(grid / engines)).
inline ::ge::ChainOpSpec tpc_op(const TpcKernelRef& k,
                                std::vector<::ge::BlockTpcTensor> tensors,
                                std::vector<uint32_t> srfs,
                                uint32_t grid0,
                                uint32_t active_tpcs,
                                uint32_t wait_mask,
                                int32_t signal_slot,
                                bool pin_tpc0 = false,
                                int32_t explicit_start_tpc = -1,
                                uint8_t extra_flags = 0u) {
    ::ge::ChainOpSpec op = tpc_op_base(k, std::move(tensors), std::move(srfs), wait_mask, signal_slot, pin_tpc0,
                                       explicit_start_tpc, extra_flags);
    const uint32_t engines = std::max(1u, active_tpcs);
    op.tpc.grid_size[0] = std::max(1u, grid0);
    op.tpc.box_size[0]  = std::max(1u, (op.tpc.grid_size[0] + engines - 1u) / engines);
    return op;
}

// Three dim grid and box as given (each at least 1).
inline ::ge::ChainOpSpec tpc_op_3d(const TpcKernelRef& k,
                                   std::vector<::ge::BlockTpcTensor> tensors,
                                   std::vector<uint32_t> srfs,
                                   const std::array<uint32_t, 3>& grid,
                                   const std::array<uint32_t, 3>& box,
                                   uint32_t wait_mask,
                                   int32_t signal_slot,
                                   bool pin_tpc0 = false,
                                   int32_t explicit_start_tpc = -1,
                                   uint8_t extra_flags = 0u) {
    ::ge::ChainOpSpec op = tpc_op_base(k, std::move(tensors), std::move(srfs), wait_mask, signal_slot, pin_tpc0,
                                       explicit_start_tpc, extra_flags);
    for (size_t i = 0u; i < 3u; ++i) {
        op.tpc.grid_size[i] = std::max(1u, grid[i]);
        op.tpc.box_size[i]  = std::max(1u, box[i]);
    }
    return op;
}

inline ::ge::ChainOpSpec mme_op(const ::ge::MmeDescriptorTemplate* tmpl,
                                uint64_t addr_a,
                                uint64_t addr_b,
                                uint64_t addr_c,
                                uint32_t wait_mask,
                                int32_t signal_slot,
                                uint64_t addr_cout1 = 0ULL) {
    ::ge::ChainOpSpec op{};
    op.engine_group    = ::ge::kScalGroupMme;
    op.kind            = ::ge::ChainOpKind::kNormal;
    op.wait_before     = ::ge::ChainBarrierMode::kNone;
    op.flags           = ::ge::kChainOpExplicitSobSlots;
    op.wait_sob_mask   = wait_mask;
    op.signal_after    = signal_slot >= 0;
    op.signal_sob_slot = (signal_slot >= 0) ? static_cast<uint8_t>(signal_slot) : 0u;
    op.mme_tmpl        = tmpl;
    op.mme_addr_a      = addr_a;
    op.mme_addr_b      = addr_b;
    op.mme_addr_c      = addr_c;
    op.mme_addr_cout1  = addr_cout1;
    return op;
}

// Stamps the exact A and B read and C write ranges of an MME op so the engine may drop a back to back EB. Left
// invalid when the template has an empty shape, an address is 0, or an address lies in the chain's sentinel range
// (same top 23 bits as sentinel_va_base: patched later, not known now).
inline void stamp_mme_footprint(::ge::ChainOpSpec& op, uint64_t sentinel_va_base) noexcept {
    const ::ge::MmeDescriptorTemplate* tmpl = op.mme_tmpl;
    const uint64_t a = op.mme_addr_a;
    const uint64_t b = op.mme_addr_b;
    const uint64_t c = op.mme_addr_c;
    auto is_sentinel = [sentinel_va_base](uint64_t va) noexcept { return (va >> 41u) == (sentinel_va_base >> 41u); };
    if (tmpl == nullptr || tmpl->key.m == 0u || tmpl->key.k == 0u || tmpl->key.n == 0u) return;
    if (a == 0ULL || b == 0ULL || c == 0ULL || is_sentinel(a) || is_sentinel(b) || is_sentinel(c)) return;
    const bool     fp8_in = tmpl->key.dtype == ::ge::MmeDType::FP8_143 || tmpl->key.dtype == ::ge::MmeDType::FP8_152;
    const uint64_t in_eb  = fp8_in ? 1ULL : 2ULL;
    const uint64_t out_eb = (tmpl->key.out_dtype == ::ge::MmeDType::FP32) ? 4ULL : 2ULL;
    op.mme_b2b_reads[0]        = {a, a + uint64_t(tmpl->key.m) * uint64_t(tmpl->key.k) * in_eb};
    op.mme_b2b_reads[1]        = {b, b + uint64_t(tmpl->key.k) * uint64_t(tmpl->key.n) * in_eb};
    op.mme_b2b_read_count      = 2u;
    op.mme_b2b_writes[0]       = {c, c + uint64_t(tmpl->key.m) * uint64_t(tmpl->key.n) * out_eb};
    op.mme_b2b_write_count     = 1u;
    op.mme_b2b_footprint_valid = true;
}

}  // namespace banz::core::chain
