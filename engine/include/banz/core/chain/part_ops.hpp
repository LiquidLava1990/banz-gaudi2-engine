// Core step chain: the small tools every fused step part (a planner that replaces some of a step's ops by its own
// launches) works with: the signature mix, what a TPC tensor descriptor covers, the barrier after the op before, the
// exact MME footprint for back to back elision, and an MME job given whole or split over the two engines.
// Header only, no switch.
#pragma once

#include "banz/core/switch_text.hpp"
#include "banz/core/chain/tpc_tensor.hpp"
#include "banz/hw_direct_scal.hpp"
#include "banz/mme_cache.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace banz::core::part_ops {

// False, with the reason for whoever asked.
inline bool fail_text(std::string* err, const std::string& text) {
    if (err != nullptr) *err = text;
    return false;
}

// 64 bit FNV-1a over whole words: the signature of plans, launches and chain segments (kept in memory only).
inline constexpr uint64_t kSigSeed  = 14695981039346656037ULL;
inline constexpr uint64_t kSigPrime = 1099511628211ULL;

inline constexpr uint64_t mix_u64(uint64_t h, uint64_t v) noexcept {
    return (h ^ v) * kSigPrime;
}

inline uint64_t hash_text(std::string_view s) noexcept {
    uint64_t h = kSigSeed;
    for (unsigned char c : s) h = mix_u64(h, static_cast<uint64_t>(c));
    return h;
}

inline constexpr uint64_t pair_u32(uint32_t hi, uint32_t lo) noexcept {
    return (static_cast<uint64_t>(hi) << 32u) | static_cast<uint64_t>(lo);
}

inline constexpr uint32_t ceil_div_u32(uint32_t a, uint32_t b) noexcept {
    return (b == 0u) ? 0u : (a + b - 1u) / b;
}

inline uint64_t block_va(const ::ge::BlockTpcTensor& t) noexcept {
    return chain::tpc_tensor_va(t);
}

inline void set_block_va(::ge::BlockTpcTensor& t, uint64_t va) noexcept {
    t.base_addr_low  = static_cast<uint32_t>(va & 0xFFFFFFFFULL);
    t.base_addr_high = static_cast<uint32_t>(va >> 32u);
}

inline ::ge::TpcTensorDataType block_dtype(const ::ge::BlockTpcTensor& t) noexcept {
    return static_cast<::ge::TpcTensorDataType>(t.tensor_config & 0xFu);
}

inline bool ranges_overlap(uint64_t a0, uint64_t a_sz, uint64_t b0, uint64_t b_sz) noexcept {
    return (a_sz > 0ULL && b_sz > 0ULL) && (a0 < b0 + b_sz) && (b0 < a0 + a_sz);
}

// Bytes from the first to the last element of the tensor, holes of its strides counted.
inline uint64_t tensor_span_bytes(const ::ge::BlockTpcTensor& t) noexcept {
    const auto dt     = block_dtype(t);
    uint64_t   elem_b = 4ULL;
    if (dt == ::ge::kTpcDtBf16) elem_b = 2ULL;
    else if (dt == ::ge::kTpcDtFp8_143 || dt == ::ge::kTpcDtUint8) elem_b = 1ULL;
    const auto past_first = [](uint32_t size, uint32_t stride) noexcept -> uint64_t {
        return size > 1u ? uint64_t(size - 1u) * std::max<uint64_t>(1ULL, stride) : 0ULL;
    };
    uint64_t span = std::max<uint64_t>(1ULL, t.dim_0_size);
    span += past_first(t.dim_1_size, t.dim_1_stride);
    span += past_first(t.dim_2_size, t.dim_2_stride);
    span += past_first(t.dim_3_size, t.dim_3_stride);
    span += past_first(t.dim_4_size, t.dim_4_stride);
    return span * elem_b;
}

// True when the tensor is exactly d0 x d1 x d2 x d3 with no holes (a size of 1 has no stride to check).
inline bool is_dense_4d(const ::ge::BlockTpcTensor& t, uint32_t d0, uint32_t d1, uint32_t d2, uint32_t d3) noexcept {
    if (t.dim_0_size != d0 || t.dim_1_size != d1 || t.dim_2_size != d2 || t.dim_3_size != d3) return false;
    if (t.dim_4_size > 1u) return false;
    if (t.dim_0_stride != 1u) return false;
    if (d1 > 1u && t.dim_1_stride != d0) return false;
    if (d2 > 1u && t.dim_2_stride != d0 * d1) return false;
    if (d3 > 1u && t.dim_3_stride != d0 * d1 * d2) return false;
    return true;
}

// d0 x d1 x d2; the dims above may read 0 or 1.
inline bool is_dense_3d(const ::ge::BlockTpcTensor& t, uint32_t d0, uint32_t d1, uint32_t d2) noexcept {
    return t.dim_3_size <= 1u && is_dense_4d(t, d0, d1, d2, t.dim_3_size);
}

inline bool is_dense_2d(const ::ge::BlockTpcTensor& t, uint32_t d0, uint32_t d1) noexcept {
    return t.dim_2_size <= 1u && is_dense_3d(t, d0, d1, t.dim_2_size);
}

// The signature of a launch: kernel, index space and tensors (address, config and what `mix_dims(h, tensor)` takes of
// sizes and strides), then the SRFs.
template <typename MixDims>
uint64_t hash_tpc_launch(uint64_t tag, const ::ge::TpcLaunchParams& p, const MixDims& mix_dims) noexcept {
    uint64_t h = mix_u64(kSigSeed, tag);
    h = mix_u64(h, p.kernel_text_hbm_va);
    h = mix_u64(h, p.code_hash);
    h = mix_u64(h, p.small_vlm ? 1ULL : 0ULL);
    for (uint32_t d = 0u; d < 5u; ++d) h = mix_u64(h, pair_u32(p.grid_size[d], p.box_size[d]));
    h = mix_u64(h, static_cast<uint64_t>(p.tensors.size()));
    for (const ::ge::BlockTpcTensor& t : p.tensors) {
        h = mix_u64(h, block_va(t));
        h = mix_u64(h, static_cast<uint64_t>(t.tensor_config));
        h = mix_dims(h, t);
    }
    h = mix_u64(h, static_cast<uint64_t>(p.srfs.size()));
    for (uint32_t s : p.srfs) h = mix_u64(h, static_cast<uint64_t>(s));
    return h;
}

// Sizes with strides of the first `n` dims (2 or 4).
template <uint32_t n>
uint64_t mix_size_stride(uint64_t h, const ::ge::BlockTpcTensor& t) noexcept {
    static_assert(n == 2u || n == 4u);
    h = mix_u64(h, pair_u32(t.dim_0_size, t.dim_0_stride));
    h = mix_u64(h, pair_u32(t.dim_1_size, t.dim_1_stride));
    if constexpr (n == 4u) {
        h = mix_u64(h, pair_u32(t.dim_2_size, t.dim_2_stride));
        h = mix_u64(h, pair_u32(t.dim_3_size, t.dim_3_stride));
    }
    return h;
}

// Sizes of three dims with the strides of dims 1 and 2.
inline uint64_t mix_sizes_3d(uint64_t h, const ::ge::BlockTpcTensor& t) noexcept {
    h = mix_u64(h, pair_u32(t.dim_0_size, t.dim_1_size));
    h = mix_u64(h, pair_u32(t.dim_2_size, t.dim_1_stride));
    return mix_u64(h, static_cast<uint64_t>(t.dim_2_stride));
}

// The barrier an op needs after an op of `prev_group` (0xFF: it is the chain's first op).
inline ::ge::ChainBarrierMode wait_for_prev_group(uint8_t prev_group) noexcept {
    if (prev_group == ::ge::kScalGroupMme) return ::ge::ChainBarrierMode::kWaitMme;
    if (prev_group == ::ge::kScalGroupTpc) return ::ge::ChainBarrierMode::kWaitTpc;
    if (prev_group != 0xFFu) return ::ge::ChainBarrierMode::kWaitAll;
    return ::ge::ChainBarrierMode::kNone;
}

inline ::ge::ChainOpSpec tpc_op_after(::ge::ChainBarrierMode wait, const ::ge::TpcLaunchParams& p) {
    ::ge::ChainOpSpec op{};
    op.engine_group = ::ge::kScalGroupTpc;
    op.wait_before  = wait;
    op.signal_after = true;
    op.tpc          = p;
    return op;
}

// The segment signature after an op of signature `op_sig` entered with `wait` behind `prev_group`.
inline constexpr uint64_t mix_entry(uint64_t seg_sig, uint64_t op_sig, ::ge::ChainBarrierMode wait,
                                    uint8_t prev_group) noexcept {
    return mix_u64(mix_u64(seg_sig, op_sig), (static_cast<uint64_t>(static_cast<uint8_t>(wait)) << 8u) |
                                                 static_cast<uint64_t>(prev_group));
}

// Adds one core kernel launch of signature `op_sig` behind `prev_group` to a chain being built.
inline void add_tpc_op(const ::ge::TpcLaunchParams& p, uint64_t op_sig, uint8_t prev_group,
                       std::vector<::ge::ChainOpSpec>& ops, uint64_t& seg_sig, uint8_t& last_group) {
    const ::ge::ChainBarrierMode wait = wait_for_prev_group(prev_group);
    ops.push_back(tpc_op_after(wait, p));
    last_group = ::ge::kScalGroupTpc;
    seg_sig    = mix_entry(seg_sig, op_sig, wait, prev_group);
}

// BANZ_STEP_FAMILY_TIMING=1: every op family is timed alone, so a part launches and waits op by op.
inline bool family_timing_on() noexcept {
    static const bool on = ::banz::core::sw::is_one("BANZ_STEP_FAMILY_TIMING");
    return on;
}

// The exact read (A, B) and write (C) ranges of an MME op; an empty range leaves the op without a footprint.
inline void stamp_mme_b2b(::ge::ChainOpSpec& op, uint64_t a_lo, uint64_t a_sz, uint64_t b_lo, uint64_t b_sz,
                          uint64_t c_lo, uint64_t c_sz) noexcept {
    if (a_sz == 0ULL || b_sz == 0ULL || c_sz == 0ULL) return;
    op.mme_b2b_reads[0]        = {a_lo, a_lo + a_sz};
    op.mme_b2b_reads[1]        = {b_lo, b_lo + b_sz};
    op.mme_b2b_read_count      = 2u;
    op.mme_b2b_writes[0]       = {c_lo, c_lo + c_sz};
    op.mme_b2b_write_count     = 1u;
    op.mme_b2b_footprint_valid = true;
}

// One matrix job C[rows, n] BF16 = A[rows, k] FP8 x B[k, n] FP8, `groups` of them in one descriptor.
struct Fp8MmeJob {
    uint64_t a_va   = 0ULL;
    uint64_t b_va   = 0ULL;
    uint64_t c_va   = 0ULL;
    uint32_t rows   = 0u;
    uint32_t k      = 0u;
    uint32_t n      = 0u;
    uint32_t groups = 1u;
};

inline ::ge::ChainOpSpec signaled_mme_op(const ::ge::MmeDescriptorTemplate& tmpl, ::ge::ChainBarrierMode wait,
                                         uint64_t a_va, uint64_t b_va, uint64_t c_va) {
    ::ge::ChainOpSpec op{};
    op.engine_group = ::ge::kScalGroupMme;
    op.wait_before  = wait;
    op.signal_after = true;
    op.mme_tmpl     = &tmpl;
    op.mme_addr_a   = a_va;
    op.mme_addr_b   = b_va;
    op.mme_addr_c   = c_va;
    return op;
}

// The job as one op on both engines (tmpls.coop), or with `split` and a split template pair as two ops, each engine
// half of the columns (tmpls.dual_e0, dual_e1), both behind `wait`. Templates must outlive the ops.
template <typename Templates>
void append_fp8_mme_ops(const Fp8MmeJob& j, const Templates& tmpls, bool split, ::ge::ChainBarrierMode wait,
                        std::vector<::ge::ChainOpSpec>& out) {
    const uint64_t a_bytes = uint64_t(j.rows) * uint64_t(j.groups) * uint64_t(j.k);
    const uint64_t b_bytes = uint64_t(j.groups) * uint64_t(j.n) * uint64_t(j.k);
    const uint64_t c_bytes = uint64_t(j.rows) * uint64_t(j.groups) * uint64_t(j.n) * sizeof(uint16_t);
    if (!split || !tmpls.has_dual_split) {
        out.push_back(signaled_mme_op(tmpls.coop, wait, j.a_va, j.b_va, j.c_va));
        stamp_mme_b2b(out.back(), j.a_va, a_bytes, j.b_va, b_bytes, j.c_va, c_bytes);
        return;
    }
    const uint32_t half_n = j.n / 2u;
    const uint64_t b_half = uint64_t(half_n) * uint64_t(j.k);
    const uint64_t c_half = uint64_t(half_n) * sizeof(uint16_t);
    out.push_back(signaled_mme_op(tmpls.dual_e0, wait, j.a_va, j.b_va, j.c_va));
    stamp_mme_b2b(out.back(), j.a_va, a_bytes, j.b_va, b_half, j.c_va, (j.rows == 1u) ? c_half : c_bytes);
    out.push_back(signaled_mme_op(tmpls.dual_e1, wait, j.a_va, j.b_va + b_half, j.c_va + c_half));
    out.back().flags = static_cast<uint8_t>(out.back().flags | ::ge::kChainOpSameGroupAsPrev);
    stamp_mme_b2b(out.back(), j.a_va, a_bytes, j.b_va + b_half, b_bytes - b_half, j.c_va + c_half, c_bytes - c_half);
}

}  // namespace banz::core::part_ops
