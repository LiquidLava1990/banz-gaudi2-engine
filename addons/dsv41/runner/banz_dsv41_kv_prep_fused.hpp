// SPDX-License-Identifier: Apache-2.0
#pragma once
// DeepSeek V4.1's rows around the rotary tails on the core's part (banz/core/attention/rope_quant_fuse.hpp): the op names
// and what the kernels' launches hold. BANZ_DSV41_KV_PREP_FUSED (on, "0" is off), kernel banz_dsv4_kv_prep_fused_bf16:
//   mode 0: mla_kv_norm, mla_kv_rope and mla_kv_act_quant in one launch (2 launches a layer less),
//   mode 1: attn_o_rope_inverse and attn_o_act_quant in one (1 a layer less).
#include "banz/core/attention/rope_quant_fuse.hpp"
#include "banz/core/chain/launch_fields.hpp"
#include "banz/core/switch_text.hpp"

#include "banz/dsv41_driver.hpp"
#include "banz/step_executor.hpp"

#include <cstdint>
#include <initializer_list>
#include <string>

namespace banz::dsv41 {

inline constexpr const char* kKvPrepNormOpName   = "mla_kv_norm";
inline constexpr const char* kKvPrepRopeOpName   = "mla_kv_rope";
inline constexpr const char* kKvPrepQuantOpName  = "mla_kv_act_quant";
inline constexpr const char* kAttnORopeInvOpName = "attn_o_rope_inverse";
inline constexpr const char* kAttnOQuantOpName   = "attn_o_act_quant";

inline bool kv_prep_fused_on() noexcept { return ::banz::core::sw::not_zero("BANZ_DSV41_KV_PREP_FUSED"); }

using KvPrepAction         = ::banz::core::attention::RopeQuantAction;
using KvPrepActionKind     = ::banz::core::attention::RopeQuantKind;
using KvPrepFusedPlanIndex = ::banz::core::attention::RopeQuantPlan;

namespace kv_prep_detail {

namespace ca = ::banz::core::attention;

// Tensors x, (unused), weight, out; srfs epsilon, flags (2: BF16 in and out).
inline bool read_norm(const ::ge::TpcLaunchParams& p, ca::NormLaunch& n) {
    if (p.tensors.size() < 5u || p.srfs.size() < 2u || p.srfs[1] != 2u) return false;
    n = {&p.tensors[0], &p.tensors[2], &p.tensors[3], p.srfs[0]};
    return true;
}

// Tensors in, positions, table, out; srfs inverse, group, rotated values.
inline bool read_rope(const ::ge::TpcLaunchParams& p, ca::RopeLaunch& r) {
    if (p.tensors.size() < 4u || p.srfs.size() < 3u || p.srfs[1] != 0u || p.srfs[0] > 1u) return false;
    r = {&p.tensors[0], &p.tensors[1], &p.tensors[2], &p.tensors[3], p.srfs[0], p.srfs[2]};
    return true;
}

// Tensors in, out; srf 0 the format (0: block quant of 32).
inline bool read_quant(const ::ge::TpcLaunchParams& p, ca::QuantLaunch& q) {
    if (p.tensors.size() < 2u || p.srfs.empty() || p.srfs[0] != 0u) return false;
    q = {&p.tensors[0], &p.tensors[1]};
    return true;
}

inline ::ge::TpcLaunchParams fused_launch(const ::banz::core::CardKernel& k, const ca::RopeQuantLaunch& f) {
    ::ge::TpcLaunchParams p{};
    ::banz::core::chain::put_kernel(p, k.va, k.hash, k.small_vlm);
    ::banz::core::chain::put_grid(p, {f.grid[0], f.grid[1], f.grid[2]}, {f.box[0], f.box[1], f.box[2]});
    if (f.norm.x != nullptr) {
        p.tensors = {*f.norm.x, *f.norm.weight, *f.rope.pos, *f.rope.table, *f.norm.out};
        p.srfs    = {0u, f.norm.eps, f.rope.inverse, f.rope.dim};
        return p;
    }
    // Mode 1 does not read the weight: its slot gets a valid row at the output.
    const auto no_weight = ::ge::make_tpc_tensor_2d(::banz::core::part_ops::block_va(*f.rope.out), ::ge::kTpcDtBf16,
                                                    f.rope.in->dim_0_size, 1u);
    p.tensors = {*f.rope.in, no_weight, *f.rope.pos, *f.rope.table, *f.rope.out};
    p.srfs    = {1u, 0u, f.rope.inverse, f.rope.dim};
    return p;
}

inline constexpr ca::RopeQuantForm kForm{
    .norm_op       = kKvPrepNormOpName,
    .rope_op       = kKvPrepRopeOpName,
    .quant_op      = kKvPrepQuantOpName,
    .back_rope_op  = kAttnORopeInvOpName,
    .back_quant_op = kAttnOQuantOpName,
    .kernel        = {"banz_dsv4_kv_prep_fused_bf16", "banz_dsv4_kv_prep_fused_bf16.o"},
    .who           = "kv_prep_fused",
    .log_name      = "dsv41 kv_prep_fused",
    .off_note      = "leaving KV prep & inverse RoPE unfused",
    .read_norm     = read_norm,
    .read_rope     = read_rope,
    .read_quant    = read_quant,
    .fused         = fused_launch,
};

}  // namespace kv_prep_detail

struct KvPrepFusedCache : ::banz::core::attention::RopeQuantFuse {
    KvPrepFusedCache() : RopeQuantFuse(kv_prep_detail::kForm) {}

    bool ensure_kernel(::ge::DirectScalCard& dev, RankDriver& d, const std::string& elfs_dir, std::string* err = nullptr) {
        return load_kernel(dev, d.registry(), elfs_dir, err);
    }

    // The plan of a step of `d`. Null: switched off, no kernel or no layer that fits.
    KvPrepFusedPlanIndex* plan_for(::ge::DirectScalCard& dev, RankDriver& d, uint64_t arena, const LiveStepBuffers& bufs,
                                   const std::string& elfs_dir, uint32_t rank) {
        if (!kv_prep_fused_on() || !dev.is_open() || !dev.has_qman_chain_sync() || !bufs.tpc_params_cb) return nullptr;
        if (d.traces_batch_diff()) return nullptr;
        uint64_t key = ::banz::core::part_ops::kSigSeed;
        for (uint64_t v : std::initializer_list<uint64_t>{reinterpret_cast<uintptr_t>(&d), arena, bufs.tpc_bind_key}) {
            key = ::banz::core::part_ops::mix_u64(key, v);
        }
        return plan_step(dev, d.registry(), {d.trace().ops, d.activation_plan(), bufs, elfs_dir, d.rows(), rank, key});
    }
};

} // namespace banz::dsv41

namespace banz::dsv41_weights {
using ::banz::dsv41::KvPrepFusedCache;
using ::banz::dsv41::KvPrepFusedPlanIndex;
using ::banz::dsv41::kv_prep_fused_on;
} // namespace banz::dsv41_weights
