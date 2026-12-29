// SPDX-License-Identifier: Apache-2.0
// Model-agnostic banz::binders op rules for FP8/FP4 weight expand, sparse top-k MoE dispatch,
// active-expert compaction, routed FP4 GEMV, and vector MoE kernels.
#include "../tpc_arg_bind_rule.hpp"

#include <array>
#include <cstddef>
#include <string>
#include <vector>

namespace banz::binders::detail {
namespace {

using Size5 = std::array<uint32_t, 5>;

uint64_t elem_bytes(ge::TpcTensorDataType dt) {
    if (dt == kBf16) return 2u;
    return (dt == kF32 || dt == kI32) ? 4u : 1u;
}

std::string dims_text(const Size5& s) {
    std::string t = "{";
    for (std::size_t i = 0; i < s.size(); ++i) t += (i ? ", " : "") + std::to_string(s[i]);
    return t + "}";
}

bool strides_cover(const TensorArg& v) {
    uint64_t extent = v.size[0];
    for (std::size_t d = 1; d < v.size.size(); ++d) {
        if (v.size[d] <= 1u) continue;
        if (v.stride[d] < extent) return false;
        extent += uint64_t(v.stride[d]) * (v.size[d] - 1u);
    }
    return true;
}

uint64_t span_bytes(const TensorArg& v) {
    uint64_t last = v.size[0] - 1u;
    for (std::size_t d = 1; d < v.size.size(); ++d) last += uint64_t(v.stride[d]) * (v.size[d] - 1u);
    return (last + 1u) * elem_bytes(v.dtype);
}

bool overlaps(const TensorArg& a, const TensorArg& b) {
    return a.va < b.va + span_bytes(b) && b.va < a.va + span_bytes(a);
}

bool shape_ok(Rule& r, const char* name, const TensorArg& v, ge::TpcTensorDataType dt, const Size5& size) {
    if (v.dtype != dt || v.size != size) {
        r.fail(std::string("view '") + name + "' has dtype " + std::to_string(int(v.dtype)) + " and sizes " +
               dims_text(v.size) + "; the kernel needs dtype " + std::to_string(int(dt)) + " and " + dims_text(size));
        return false;
    }
    if (!strides_cover(v)) r.fail(std::string("view '") + name + "' has strides that overlap its own rows");
    return r.error.empty();
}

bool owned(Rule& r, const char* name, ge::TpcTensorDataType dt, const Size5& size, TensorArg& out) {
    const TensorArg* v = r.peek(name);
    if (v == nullptr) {
        r.fail(std::string("'") + name + "' needs a view: the executor owns its layout");
        return false;
    }
    if (!shape_ok(r, name, *v, dt, size)) return false;
    out = *v;
    r.view(name);
    return true;
}

bool planned(Rule& r, const char* name, TensorArg canon, TensorArg& out) {
    const TensorArg* v = r.peek(name);
    if (v != nullptr && !shape_ok(r, name, *v, canon.dtype, canon.size)) return false;
    const uint64_t* va = r.in.tensors->find_va(name);
    if (v == nullptr && va == nullptr) {
        r.fail(std::string("tensor '") + name + "' needs a VA or a view in the tensor table");
        return false;
    }
    out = v ? *v : canon;
    if (v == nullptr) out.va = *va;
    r.t(name, canon);
    return true;
}

bool owned_cached(Rule& r, const char* name, ge::TpcTensorDataType dt, const Size5& size, TensorArg& out) {
    const TensorArg* v = r.peek(name);
    if (v == nullptr) {
        r.fail(std::string("'") + name + "' needs a view: the executor owns its layout");
        return false;
    }
    if (!shape_ok(r, name, *v, dt, size)) return false;
    out           = *v;
    out.bypass_l0 = false;
    r.t_fixed(name, out);
    return true;
}

bool planned_cached(Rule& r, const char* name, TensorArg canon, TensorArg& out) {
    const TensorArg* v = r.peek(name);
    if (v != nullptr && !shape_ok(r, name, *v, canon.dtype, canon.size)) return false;
    const uint64_t* va = r.in.tensors->find_va(name);
    if (v == nullptr && va == nullptr) {
        r.fail(std::string("tensor '") + name + "' needs a VA or a view in the tensor table");
        return false;
    }
    out = v ? *v : canon;
    if (v == nullptr) out.va = *va;
    out.bypass_l0 = false;
    r.t_fixed(name, out);
    return true;
}

std::string alias_of(const std::vector<TensorArg>& b, const std::vector<const char*>& names, std::size_t first_out) {
    for (std::size_t o = first_out; o < b.size(); ++o) {
        for (std::size_t i = 0; i < b.size(); ++i) {
            if (i != o && overlaps(b[o], b[i])) return std::string(names[o]) + " overlaps " + names[i];
        }
    }
    return "";
}

}  // namespace

void bind_core_moe_fp8b32_expand(Rule& r) {
    const TensorArg* wv = r.peek("w");
    const uint32_t   k  = wv ? wv->size[0] : 0u;
    const uint32_t   n  = wv ? wv->size[1] : 0u;
    if (k == 0u || n == 0u || k % 32u != 0u || n % 32u != 0u) {
        return r.fail("fp8 expand needs a 'w' view U8 {K, n} with K and n positive multiples of 32, got K " +
                      std::to_string(k) + ", n " + std::to_string(n));
    }
    if (r.fact_u32("mode", 0u) != 0u) {
        return r.fail("fp8 expand has one exact decode; mode 1 is gone (FP8 subnormals flushed on the card)");
    }
    std::vector<TensorArg> b(3);
    if (!owned(r, "w", kU8, {k, n, 1u, 1u, 1u}, b[0]) ||
        !owned(r, "scale", kU8, {k / 32u, n / 32u, 1u, 1u, 1u}, b[1]) ||
        !owned(r, "out", kBf16, {k, n, 1u, 1u, 1u}, b[2])) {
        return;
    }
    const std::string alias = alias_of(b, {"w", "scale", "out"}, 2u);
    if (!alias.empty()) return r.fail("fp8 expand: " + alias);
    r.space2(ceil_div(k, 128u), n / 32u);
}

void bind_core_moe_dispatch(Rule& r, const char* fallback_hint) {
    const auto*      moe     = r.payload<ge::OpMoeDispatchPayload>();
    const uint32_t   k       = moe ? moe->top_k : 0u;
    const uint32_t   local   = moe ? moe->n_local_experts : 0u;
    const uint32_t   t       = r.in.rows;
    const uint32_t   experts = moe ? moe->n_routed_experts : 0u;
    const TensorArg* rt      = r.peek("row_tok");
    const uint32_t   cap     = rt ? rt->size[0] : k * t;
    if (local > 128u && local == experts) {
        const std::string hint = fallback_hint ? std::string(fallback_hint) : std::string("unpack_sram");
        return r.fail("moe dispatch: this rank holds all " + std::to_string(local) + " routed experts (a TP-sharded "
                      "MoE pack); the compact dispatch kernel takes at most 128 local experts a launch and "
                      "the FP4 routed GEMV needs K on the 256 grid (a rank's slice is 576 wide), so the compact "
                      "kernel mode cannot run this pack: " + hint);
    }
    if (k == 0u || k > 16u || local == 0u || local > 128u || experts < local || experts > 512u || t == 0u) {
        return r.fail("moe dispatch needs a MoE payload with top_k 1..16, 1..128 local experts, at most 512 experts "
                      "and at least one row");
    }
    if (cap < k * t) {
        return r.fail("moe dispatch 'row_tok' holds " + std::to_string(cap) + " rows; top_k x rows is " +
                      std::to_string(k * t));
    }
    std::vector<TensorArg> b(7);
    const bool ok = planned(r, "topk_ids", tensor_2d(0, kI32, k, t), b[0]) &&
                    planned(r, "topk_w", tensor_2d(0, kF32, k, t), b[1]) &&
                    planned(r, "owner", tensor_1d(0, kI32, experts), b[2]) &&
                    planned(r, "seg", tensor_1d(0, kI32, local + 1u), b[3]) &&
                    planned(r, "row_tok", tensor_1d(0, kI32, cap), b[4]) &&
                    planned(r, "row_w", tensor_1d(0, kF32, cap), b[5]) &&
                    planned(r, "slot_row", tensor_2d(0, kI32, k, t), b[6]);
    if (!ok) return;
    const std::string alias = alias_of(b, {"topk_ids", "topk_w", "owner", "seg", "row_tok", "row_w", "slot_row"}, 3u);
    if (!alias.empty()) return r.fail("moe dispatch: " + alias);
    r.i32_fixed("top_k", static_cast<int32_t>(k));
    r.i32_fixed("n_local", static_cast<int32_t>(local));
    r.space({1u, 1u, 1u});
}

void bind_core_moe_fp4_rgemv(Rule& r) {
    const auto*      moe    = r.payload<ge::OpMoeDispatchPayload>();
    const TensorArg* wv     = r.peek("w");
    const TensorArg* ov     = r.peek("out");
    const uint32_t   kb     = wv ? wv->size[0] : 0u;
    const uint32_t   nh     = wv ? wv->size[1] : 0u;
    const uint32_t   parts  = wv ? wv->size[2] : 0u;
    const uint32_t   slots  = wv ? wv->size[3] : 0u;
    const uint32_t   by_row = r.fact_u32("x_by_row", 0u);
    const uint32_t   k      = 2u * kb;
    const uint32_t   t      = r.in.rows;
    const uint32_t   rows   = moe ? moe->top_k * t : 0u;
    const uint32_t   cap    = ov ? ov->size[1] : rows;
    if (moe == nullptr || k == 0u || k % 256u != 0u || nh == 0u || nh % 32u != 0u || parts == 0u || parts > 2u ||
        slots != moe->n_local_experts || by_row > 1u || t == 0u) {
        return r.fail("fp4 routed GEMV needs a MoE payload, a 'w' view U8 {K/2, Nh, P, L} with K on the 256 grid, Nh on "
                      "the 32 grid, P 1 or 2 and L the payload's local experts, and x_by_row 0 or 1");
    }
    if (cap < rows) return r.fail("fp4 routed GEMV 'out' holds " + std::to_string(cap) + " rows, below top_k x rows");
    std::vector<TensorArg> b(6);
    const bool ok = planned(r, "x", tensor_2d(0, kBf16, k, by_row ? cap : t), b[0]) &&
                    owned(r, "w", kU8, {kb, nh, parts, slots, 1u}, b[1]) &&
                    owned(r, "scale", kU8, {k / 32u, nh, parts, slots, 1u}, b[2]) &&
                    planned(r, "seg", tensor_1d(0, kI32, slots + 1u), b[3]) &&
                    planned(r, "row_tok", tensor_1d(0, kI32, cap), b[4]) &&
                    planned(r, "out", tensor_2d(0, kBf16, parts * nh, cap), b[5]);
    if (!ok) return;
    const std::string alias = alias_of(b, {"x", "w", "scale", "seg", "row_tok", "out"}, 5u);
    if (!alias.empty()) return r.fail("fp4 routed GEMV: " + alias);
    r.i32_fixed("x_by_row", static_cast<int32_t>(by_row));
    r.space({parts * nh / 32u, 1u, 1u}, {row_box(parts * nh / 32u), 1u, 1u});
}

void bind_core_moe_fp4b32_expand(Rule& r) {
    const TensorArg* wv = r.peek("w");
    const uint32_t   kb = wv ? wv->size[0] : 0u;
    const uint32_t   n  = wv ? wv->size[1] : 0u;
    const uint32_t   k  = 2u * kb;
    if (k == 0u || n == 0u || k % 256u != 0u || n % 32u != 0u) {
        return r.fail("fp4 expand needs a 'w' view U8 {K/2, n} with K a positive multiple of 256 and n of 32, got K " +
                      std::to_string(k) + ", n " + std::to_string(n));
    }
    std::vector<TensorArg> b(3);
    if (!owned(r, "w", kU8, {kb, n, 1u, 1u, 1u}, b[0]) ||
        !owned(r, "scale", kU8, {k / 32u, n, 1u, 1u, 1u}, b[1]) ||
        !owned(r, "out", kBf16, {k, n, 1u, 1u, 1u}, b[2])) {
        return;
    }
    if (b[1].va % 4u != 0u || b[1].stride[1] % 4u != 0u) {
        return r.fail("fp4 expand: the scale view's base and row pitch must sit on 4 bytes (the kernel's word loads)");
    }
    const std::string alias = alias_of(b, {"w", "scale", "out"}, 2u);
    if (!alias.empty()) return r.fail("fp4 expand: " + alias);
    r.space2(k / 256u, n / 32u);
}

void bind_core_moe_active_plan(Rule& r) {
    const auto*    moe     = r.payload<ge::OpMoeDispatchPayload>();
    const uint32_t k       = moe ? moe->top_k : 0u;
    const uint32_t local   = moe ? moe->n_local_experts : 0u;
    const uint32_t experts = moe ? moe->n_routed_experts : 0u;
    const uint32_t t       = r.in.rows;
    if (moe == nullptr || k == 0u || k > 16u || local == 0u || local > 128u || experts < local ||
        (experts % local) != 0u || t == 0u || t > 32u) {
        return r.fail("moe active plan needs a MoE payload with top_k 1..16, 1..128 local experts dividing "
                      "n_routed_experts, and rows 1..32");
    }
    const uint32_t world = experts / local;
    const uint32_t rank  = moe->ep_rank;
    if (world == 0u || rank >= world) {
        return r.fail("moe active plan: ep_rank " + std::to_string(rank) + " out of range for world " +
                      std::to_string(world));
    }
    const TensorArg* atv       = r.peek("active_tok");
    const TensorArg* mv        = r.peek("meta_out");
    const uint32_t   max_slots = atv ? atv->size[0] : t;
    const uint32_t   meta_d0   = mv ? mv->size[0] : 64u;
    if (max_slots < t) {
        return r.fail("moe active plan 'active_tok' holds " + std::to_string(max_slots) + " slots, below rows " +
                      std::to_string(t));
    }
    if (meta_d0 < 64u) {
        return r.fail("moe active plan 'meta_out' holds " + std::to_string(meta_d0) + " ints, below 64");
    }
    std::vector<TensorArg> b(7);
    const bool ok = planned_cached(r, "topk_ids", tensor_2d(0, kI32, k, t), b[0]) &&
                    planned_cached(r, "topk_w", tensor_2d(0, kF32, k, t), b[1]) &&
                    planned_cached(r, "active_e", tensor_1d(0, kI32, local), b[2]) &&
                    planned_cached(r, "active_cnt", tensor_1d(0, kI32, local), b[3]) &&
                    planned_cached(r, "active_tok", tensor_2d(0, kI32, max_slots, local), b[4]) &&
                    planned_cached(r, "active_w", tensor_2d(0, kF32, max_slots, local), b[5]) &&
                    planned_cached(r, "meta_out", tensor_1d(0, kI32, meta_d0), b[6]);
    if (!ok) return;
    const std::string alias =
        alias_of(b, {"topk_ids", "topk_w", "active_e", "active_cnt", "active_tok", "active_w", "meta_out"}, 2u);
    if (!alias.empty()) return r.fail("moe active plan: " + alias);
    r.i32_fixed("num_tokens", static_cast<int32_t>(t));
    r.i32_fixed("top_k", static_cast<int32_t>(k));
    r.i32_fixed("n_local", static_cast<int32_t>(local));
    r.i32_fixed("rank", static_cast<int32_t>(rank));
    r.i32_fixed("world", static_cast<int32_t>(world));
    r.space({1u, 1u, 1u});
}

void bind_core_moe_mxfp4_vmoe(Rule& r) {
    const auto*      moe   = r.payload<ge::OpMoeDispatchPayload>();
    const TensorArg* wv    = r.peek("w");
    const uint32_t   kb    = wv ? wv->size[0] : 0u;
    const uint32_t   n_dim = wv ? wv->size[1] : 0u;
    const uint32_t   parts = wv ? wv->size[2] : 0u;
    const uint32_t   slots = wv ? wv->size[3] : 0u;
    const uint32_t   k     = 2u * kb;
    const uint32_t   t     = r.in.rows;
    const uint32_t   mode  = r.fact_u32("mode", parts == 2u ? 0u : 1u);
    const uint32_t   flags = r.fact_u32("flags", 0u);
    if (moe == nullptr || t == 0u || t > 32u || mode > 1u || k == 0u || (k % 256u) != 0u || n_dim == 0u ||
        slots == 0u || slots > 128u || slots != moe->n_local_experts) {
        return r.fail("mxfp4 vmoe needs a MoE payload, rows 1..32, mode 0 or 1, and a 'w' view U8 {K/2, N, P, L} "
                      "with K on the 256 grid and L matching n_local_experts");
    }
    if ((flags & ~0xFu) != 0u) {
        return r.fail("mxfp4 vmoe: unknown flag bits in flags=" + std::to_string(flags));
    }
    if (mode == 0u && (parts != 2u || (n_dim % 32u) != 0u)) {
        return r.fail("mxfp4 vmoe mode 0 needs P=2 (w1,w3) and N a multiple of 32, got P=" + std::to_string(parts) +
                      ", N=" + std::to_string(n_dim));
    }
    if (mode == 1u && (parts != 1u || (n_dim % 64u) != 0u)) {
        return r.fail("mxfp4 vmoe mode 1 needs P=1 (w2) and N a multiple of 64, got P=" + std::to_string(parts) +
                      ", N=" + std::to_string(n_dim));
    }
    const TensorArg* atv       = r.peek("active_tok");
    const TensorArg* mv        = r.peek("meta_out");
    const TensorArg* mid_v     = mode == 0u ? r.peek("out") : r.peek("x");
    const uint32_t   max_slots = atv ? atv->size[0] : t;
    const uint32_t   def_ae    = std::min(slots, std::max(1u, moe->top_k * t));
    const uint32_t   max_ae    = mid_v ? mid_v->size[2] : def_ae;
    const uint32_t   meta_d0   = mv ? mv->size[0] : 64u;
    if (max_slots < t) {
        return r.fail("mxfp4 vmoe 'active_tok' holds " + std::to_string(max_slots) + " slots, below rows " +
                      std::to_string(t));
    }
    if (max_ae == 0u || max_ae > slots) {
        return r.fail("mxfp4 vmoe max_ae=" + std::to_string(max_ae) + " must be in 1.." + std::to_string(slots));
    }
    if (meta_d0 < 64u) {
        return r.fail("mxfp4 vmoe 'meta_out' holds " + std::to_string(meta_d0) + " ints, below 64");
    }
    const TensorArg x_canon   = mode == 0u ? tensor_2d(0, kBf16, k, t) : tensor_3d(0, kBf16, k, max_slots, max_ae);
    const TensorArg out_canon = mode == 0u ? tensor_3d(0, kBf16, n_dim, max_slots, max_ae) : tensor_2d(0, kF32, n_dim, t);
    std::vector<TensorArg> b(9);
    const bool ok = planned_cached(r, "x", x_canon, b[0]) &&
                    owned_cached(r, "w", kU8, {kb, n_dim, parts, slots, 1u}, b[1]) &&
                    owned_cached(r, "scale", kU8, {k / 32u, n_dim, parts, slots, 1u}, b[2]) &&
                    planned_cached(r, "active_e", tensor_1d(0, kI32, slots), b[3]) &&
                    planned_cached(r, "active_cnt", tensor_1d(0, kI32, slots), b[4]) &&
                    planned_cached(r, "active_tok", tensor_2d(0, kI32, max_slots, slots), b[5]) &&
                    planned_cached(r, "active_w", tensor_2d(0, kF32, max_slots, slots), b[6]) &&
                    planned_cached(r, "meta_out", tensor_1d(0, kI32, meta_d0), b[7]) &&
                    planned(r, "out", out_canon, b[8]);
    if (!ok) return;
    const std::string alias =
        alias_of(b, {"x", "w", "scale", "active_e", "active_cnt", "active_tok", "active_w", "meta_out", "out"}, 8u);
    if (!alias.empty()) return r.fail("mxfp4 vmoe: " + alias);
    r.i32_fixed("mode", static_cast<int32_t>(mode));
    r.i32_fixed("num_tokens", static_cast<int32_t>(t));
    r.i32_fixed("flags", static_cast<int32_t>(flags));
    r.f32("swiglu_limit", 10.0f);
    if (mode == 0u) {
        r.space({n_dim / 32u, max_ae, 1u}, {1u, 1u, 1u});
    } else {
        r.space({n_dim / 64u, 1u, 1u}, {1u, 1u, 1u});
    }
}

}  // namespace banz::binders::detail
