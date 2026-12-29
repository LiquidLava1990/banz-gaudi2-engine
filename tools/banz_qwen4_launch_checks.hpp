// Qwen4's shape on 1, 2 or 4 cards and the host side checks of its fused launches: one copy for both runners.
#pragma once

#include "banz/core/chain/tpc_tensor.hpp"
#include "banz/hw_direct_scal.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace banz::qwen4 {
namespace ge = ::ge;

namespace shape {
inline constexpr uint32_t kNumLayers        = 40u;
inline constexpr uint32_t kHidden           = 2048u;
inline constexpr uint32_t kHcCount          = 4u;
inline constexpr uint32_t kHidden4          = kHidden * kHcCount; // 8192
inline constexpr uint32_t kHcLowRank        = 256u;
inline constexpr float    kRmsEps           = 1e-6f;
inline constexpr uint32_t kVocabGlobal      = 248320u;

// GDN linear attention (30 layers, i % 4 != 3) and QSA full attention (10 layers)
inline constexpr uint32_t kGdnQkHeadsGlobal = 16u;
inline constexpr uint32_t kGdnVHeadsGlobal  = 32u;
inline constexpr uint32_t kGdnHeadDim       = 128u;
inline constexpr uint32_t kQsaQHeadsGlobal  = 16u;
inline constexpr uint32_t kQsaKvHeadsGlobal = 2u;
inline constexpr uint32_t kQsaHeadDim       = 256u;
inline constexpr uint32_t kQsaRotaryDim     = 64u;
inline constexpr double   kRopeTheta        = 10000000.0;
inline constexpr uint32_t kKvBlockToks      = 128u;

// Layer 1 PLE / Engram
inline constexpr uint32_t kPleLayerIdx   = 1u;
inline constexpr int64_t  kEosPle        = 248044LL;
inline constexpr uint32_t kPleHeads      = 16u;
inline constexpr uint32_t kPleHeadDim    = 128u;

// Mixture of experts (all 40 layers)
inline constexpr uint32_t kNumExperts       = 256u;
inline constexpr uint32_t kTopK             = 8u;
inline constexpr uint32_t kMoeInterGlobal   = 512u;

// Parameterized per-rank geometry for TP1 / TP2 / TP4 (verified directly against BNZW TOCs)
struct TpGeom {
    uint32_t tp_size         = 2u;
    uint32_t rank            = 0u;
    uint32_t vocab_local     = 124160u;
    uint32_t vocab_base      = 0u;
    // GDN linear attention (`fused3` for in_proj_qkv & conv1d; `rep:-1` for A_log & dt_bias!)
    uint32_t gdn_qk_heads    = 8u;
    uint32_t gdn_v_heads     = 16u;
    uint32_t gdn_q_dim       = 1024u;
    uint32_t gdn_k_dim       = 1024u;
    uint32_t gdn_v_dim       = 2048u;
    uint32_t gdn_z_dim       = 2048u;
    uint32_t gdn_qkv_dim     = 4096u;
    uint32_t gdn_qkvz_dim    = 6144u;
    uint32_t gdn_ab_dim      = 32u;
    uint32_t gdn_head_off    = 0u;      // slice offset inside replicated [32] A_log / dt_bias
    uint32_t gdn_conv_tiles  = 32u;
    // QSA full attention (TP2: `shard:0` 1 KV head/rank; TP4: `kv_rep_shard:0` 1 KV head/rank!)
    uint32_t qsa_q_heads     = 8u;
    uint32_t qsa_kv_heads    = 1u;
    uint32_t qsa_qg_dim      = 4096u;
    uint32_t qsa_q_dim       = 2048u;
    uint32_t qsa_kv_dim      = 256u;
    uint32_t qsa_kv_i4_bytes = 128u;
    uint32_t qsa_kv_sc_elems = 1u;
    uint32_t qsa_fwht_blks   = 2u;
    uint32_t qsa_sig_tiles   = 16u;
    // MoE + shared expert
    uint32_t moe_inter       = 256u;
    uint32_t moe_gate_up     = 512u;
    uint32_t moe_inter_tiles = 2u;
    uint32_t moe_inter_nb    = 2u;
    uint32_t moe_gu_nb       = 4u;
    uint32_t moe_gu_g0       = 2u;
    uint32_t moe_dn_g0       = 8u;

    // The geometry below splits heads, experts and the vocab 1, 2 or 4 ways; no other card count.
    static bool supported(uint32_t tp) { return tp == 1u || tp == 2u || tp == 4u; }

    static TpGeom make(uint32_t tp, uint32_t r) {
        if (!supported(tp)) {
            std::fprintf(stderr, "[FATAL] Unsupported --tp %u (must be 1, 2, or 4)\n", tp);
            std::abort();
        }
        if (r >= tp) {
            std::fprintf(stderr, "[FATAL] Invalid rank %u for tp=%u\n", r, tp);
            std::abort();
        }
        TpGeom g{};
        g.tp_size         = tp;
        g.rank            = r;
        g.vocab_local     = kVocabGlobal / tp;
        g.vocab_base      = r * g.vocab_local;
        g.gdn_qk_heads    = kGdnQkHeadsGlobal / tp;
        g.gdn_v_heads     = kGdnVHeadsGlobal / tp;
        g.gdn_q_dim       = g.gdn_qk_heads * kGdnHeadDim;
        g.gdn_k_dim       = g.gdn_qk_heads * kGdnHeadDim;
        g.gdn_v_dim       = g.gdn_v_heads * kGdnHeadDim;
        g.gdn_z_dim       = g.gdn_v_dim;
        g.gdn_qkv_dim     = g.gdn_q_dim + g.gdn_k_dim + g.gdn_v_dim;
        g.gdn_qkvz_dim    = g.gdn_qkv_dim + g.gdn_z_dim;
        g.gdn_ab_dim      = 2u * g.gdn_v_heads;
        g.gdn_head_off    = r * g.gdn_v_heads;
        g.gdn_conv_tiles  = g.gdn_qkv_dim / 128u;
        g.qsa_q_heads     = kQsaQHeadsGlobal / tp;
        g.qsa_kv_heads    = std::max(1u, kQsaKvHeadsGlobal / tp);
        g.qsa_qg_dim      = g.qsa_q_heads * 2u * kQsaHeadDim;
        g.qsa_q_dim       = g.qsa_q_heads * kQsaHeadDim;
        g.qsa_kv_dim      = g.qsa_kv_heads * kQsaHeadDim;
        g.qsa_kv_i4_bytes = g.qsa_kv_heads * (kQsaHeadDim / 2u);
        g.qsa_kv_sc_elems = g.qsa_kv_heads;
        g.qsa_fwht_blks   = g.qsa_kv_dim / 128u;
        g.qsa_sig_tiles   = g.qsa_q_dim / 128u;
        g.moe_inter       = kMoeInterGlobal / tp;
        g.moe_gate_up     = 2u * g.moe_inter;
        g.moe_inter_tiles = g.moe_inter / 128u;
        g.moe_inter_nb    = g.moe_inter / 128u;
        g.moe_gu_nb       = g.moe_gate_up / 128u;
        g.moe_gu_g0       = g.moe_gate_up / 256u;
        g.moe_dn_g0       = kHidden / 256u;
        return g;
    }
};
}  // namespace shape

using core::chain::tpc_tensor_va;

inline bool va_ranges_overlap(uint64_t a, uint64_t len_a, uint64_t b, uint64_t len_b) noexcept {
    if (len_a == 0u || len_b == 0u) return false;
    return (a < b + len_b) && (b < a + len_a);
}

inline uint64_t tpc_tensor_span_bytes_2d(const ge::BlockTpcTensor& t, uint32_t elem_bytes) noexcept {
    const uint64_t s1 = std::max<uint64_t>(t.dim_0_size, t.dim_1_stride);
    const uint64_t rows = std::max<uint64_t>(1u, t.dim_1_size);
    return ((rows - 1u) * s1 + t.dim_0_size) * uint64_t(elem_bytes);
}

// ---------------------------------------------------------------------------
// audit audit_doc REQUIRED host precondition validator + bad-shape test
// ---------------------------------------------------------------------------
inline bool validate_prmoe_fast_host(const ge::TpcLaunchParams& p, std::string* err_out = nullptr) noexcept {
    auto fail = [&](const std::string& msg) -> bool {
        if (err_out) *err_out = msg;
        return false;
    };
    if (p.tensors.size() != 7u) return fail("prmoe_fast: expected 7 tensors");
    if (p.srfs.size() != 6u)    return fail("prmoe_fast: expected 6 SRFs");
    const auto& x_in   = p.tensors[0];
    const auto& w_fp8  = p.tensors[1];
    const auto& w_sc   = p.tensors[2];
    const auto& r_exp  = p.tensors[3];
    const auto& r_tok  = p.tensors[4];
    const auto& r_wt   = p.tensors[5];
    const auto& out    = p.tensors[6];
    auto dt_of = [](const ge::BlockTpcTensor& t) noexcept { return t.tensor_config & 0xFu; };
    if (dt_of(x_in)  != uint32_t(ge::kTpcDtBf16))  return fail("x_in: dtype must be BF16");
    if (dt_of(w_fp8) != uint32_t(ge::kTpcDtUint8)) return fail("w_fp8: dtype must be UINT8");
    if (dt_of(w_sc)  != uint32_t(ge::kTpcDtFp32))  return fail("w_scales: dtype must be FP32");
    if (dt_of(r_exp) != uint32_t(ge::kTpcDtInt32)) return fail("route_expert: dtype must be INT32");
    if (dt_of(r_tok) != uint32_t(ge::kTpcDtInt32)) return fail("route_tok: dtype must be INT32");
    if (dt_of(r_wt)  != uint32_t(ge::kTpcDtFp32))  return fail("route_weight: dtype must be FP32");
    if (dt_of(out)   != uint32_t(ge::kTpcDtBf16))  return fail("out: dtype must be BF16");

    const int num_routes   = static_cast<int>(p.srfs[0]);
    const int num_tokens   = static_cast<int>(p.srfs[1]);
    const int x_per_route  = static_cast<int>(p.srfs[2]);
    const int use_router_w = static_cast<int>(p.srfs[3]);
    const int accum_out    = static_cast<int>(p.srfs[4]);
    const int layout_mode  = static_cast<int>(p.srfs[5]);
    const int base_mode    = layout_mode & 0x0F;
    const int ks_raw       = (layout_mode >> 4) & 0x0F;
    const int k_split      = (ks_raw == 0) ? 1 : ks_raw;
    const int dedup        = (layout_mode >> 8) & 0x01;
    if ((layout_mode & ~0x1FF) != 0 || (base_mode != 1 && base_mode != 2) || k_split < 1 || k_split > 4) {
        return fail("layout_mode: invalid base_mode/k_split/dedup bits");
    }
    if (num_routes <= 0) return fail("num_routes: must be > 0");
    if (num_tokens <= 0) return fail("num_tokens: must be > 0");
    if (accum_out != 0 && num_tokens > 16) return fail("accum_out: num_tokens must be <= 16");
    if (accum_out != 0 && k_split != 1)    return fail("accum_out: incompatible with k_split > 1");
    if (accum_out != 0 && dedup != 0)      return fail("accum_out: incompatible with expert_dedup");

    const uint32_t N = w_fp8.dim_0_size;
    const uint32_t K = w_fp8.dim_1_size;
    const uint32_t E = w_fp8.dim_2_size;
    if (N == 0u || (N & 255u) != 0u) return fail("w_fp8: dim0 (N) must be positive multiple of 256");
    if (K == 0u || (K & 127u) != 0u) return fail("w_fp8: dim1 (K) must be positive multiple of 128");
    if (E == 0u)                     return fail("w_fp8: dim2 (num_exp) must be > 0");
    if (x_in.dim_0_stride != 1u)     return fail("x_in: dim_0_stride must be 1");
    if ((x_in.dim_1_stride & 1u) != 0u) return fail("x_in: dim_1_stride must be even");
    if ((x_in.base_addr_low & 3u) != 0u) return fail("x_in: base_addr must be 4-byte aligned");
    if (x_in.dim_0_size < K)         return fail("x_in: dim0 < K");
    const uint32_t need_x_r = (x_per_route != 0) ? uint32_t(num_routes) : uint32_t(num_tokens);
    if (x_in.dim_1_size < need_x_r)  return fail("x_in: dim1 < required input rows");
    if (out.dim_0_size < N)          return fail("out: dim0 < N");
    if (w_sc.dim_0_size < (N >> 7))  return fail("w_scales: dim0 < N/128");
    if (w_sc.dim_1_size < (K >> 7))  return fail("w_scales: dim1 < K/128");
    if (w_sc.dim_2_size < E)         return fail("w_scales: dim2 < num_exp");
    if (int(r_exp.dim_0_size) < num_routes) return fail("route_expert: dim0 < num_routes");
    if (int(r_tok.dim_0_size) < num_routes) return fail("route_tok: dim0 < num_routes");
    if ((use_router_w != 0 || accum_out != 0) && int(r_wt.dim_0_size) < num_routes) {
        return fail("route_weight: dim0 < num_routes");
    }
    const uint32_t need_out_r = (accum_out != 0) ? uint32_t(num_tokens)
                                                 : uint32_t(num_routes * k_split);
    if (out.dim_1_size < need_out_r) return fail("out: dim1 < required rows (r >= r_out_m)");
    return true;
}

// audit audit_doc F2 assert for `qwen4_hc_post_norm_fused_bf16`.
inline bool validate_hc_post_norm_fused_host(uint64_t h_va, uint64_t h_out_va,
                                             uint64_t h_norm_out_va, float weight_offset,
                                             std::string* err_out = nullptr) noexcept {
    if (weight_offset != 1.0f) {
        if (err_out) *err_out = "hc_post_norm_fused: weight_offset must be 1.0f for Qwen4 GemmaRMSNorm";
        return false;
    }
    if (h_norm_out_va == h_va || h_norm_out_va == h_out_va) {
        if (err_out) *err_out = "hc_post_norm_fused: h_norm_out must not alias h or h_out";
        return false;
    }
    return true;
}

// audit audit_doc P1-3: host precondition validator for `qwen4_hc_pre_fused_bf16`.
inline bool validate_hc_pre_fused_host(const ge::TpcLaunchParams& p, std::string* err_out = nullptr) noexcept {
    auto fail = [&](const std::string& msg) -> bool {
        if (err_out) *err_out = msg;
        return false;
    };
    if (p.small_vlm) return fail("hc_pre_fused: small_vlm must be 0");
    if (p.tensors.size() != 10u) return fail("hc_pre_fused: expected 10 tensors");
    if (p.srfs.size() != 6u)     return fail("hc_pre_fused: expected 6 SRFs");
    auto dt_of = [](const ge::BlockTpcTensor& t) noexcept { return t.tensor_config & 0xFu; };
    const int mode = static_cast<int>(p.srfs[0]);
    if (mode < 0 || mode > 4) return fail("hc_pre_fused: mode must be in 0..4");
    const auto& t0   = p.tensors[0];
    const auto& t1   = p.tensors[1];
    const auto& t2   = p.tensors[2];
    const auto& t3   = p.tensors[3];
    const auto& t4   = p.tensors[4];
    const auto& t5   = p.tensors[5];
    const auto& t6   = p.tensors[6];
    const auto& t7   = p.tensors[7];
    const auto& out0 = p.tensors[8];
    const auto& out1 = p.tensors[9];

    if (mode == 0) {
        const int H = static_cast<int>(p.srfs[1]);
        const int K = static_cast<int>(p.srfs[2]);
        const int do_norm = static_cast<int>(p.srfs[3]);
        if (H <= 0 || (H & 127) != 0 || H > 4096) return fail("hc_pre_fused m0: H must be mult of 128 in 128..4096");
        if (K <= 0) return fail("hc_pre_fused m0: K must be > 0");
        if (do_norm != 0 && do_norm != 1) return fail("hc_pre_fused m0: do_norm must be 0 or 1");
        if (dt_of(t0) != uint32_t(ge::kTpcDtBf16) || dt_of(t1) != uint32_t(ge::kTpcDtFp32) ||
            dt_of(t2) != uint32_t(ge::kTpcDtBf16) || dt_of(t3) != uint32_t(ge::kTpcDtBf16) ||
            dt_of(t4) != uint32_t(ge::kTpcDtBf16) || dt_of(t5) != uint32_t(ge::kTpcDtBf16) ||
            dt_of(t6) != uint32_t(ge::kTpcDtBf16) || dt_of(out0) != uint32_t(ge::kTpcDtBf16)) {
            return fail("hc_pre_fused m0: bad tensor dtype");
        }
        const uint32_t Hu = uint32_t(H), H4 = Hu * 4u, Ku = uint32_t(K);
        if (t0.dim_0_size < Hu || t0.dim_1_size < Ku || t1.dim_0_size < Ku ||
            t2.dim_0_size < Hu || t3.dim_0_size < Hu || t4.dim_0_size < Hu ||
            t5.dim_0_size < H4 || t6.dim_0_size < 4u || out0.dim_0_size < H4) {
            return fail("hc_pre_fused m0: tensor dim0/dim1 too small");
        }
        uint32_t B = std::min({t0.dim_2_size, t1.dim_1_size, t2.dim_1_size, t4.dim_1_size,
                               t5.dim_1_size, t6.dim_1_size, out0.dim_1_size});
        if (B == 0u) return fail("hc_pre_fused m0: batch dim B == 0");
        if (do_norm != 0) {
            if (dt_of(t7) != uint32_t(ge::kTpcDtBf16) || dt_of(out1) != uint32_t(ge::kTpcDtBf16)) {
                return fail("hc_pre_fused m0: bad norm tensor dtype");
            }
            if (t7.dim_0_size < H4 || out1.dim_0_size < H4 || out1.dim_1_size < B) {
                return fail("hc_pre_fused m0: norm tensor dims too small");
            }
            const uint64_t l_h  = tpc_tensor_span_bytes_2d(t5, 2u);
            const uint64_t l_o0 = tpc_tensor_span_bytes_2d(out0, 2u);
            const uint64_t l_o1 = tpc_tensor_span_bytes_2d(out1, 2u);
            if (va_ranges_overlap(tpc_tensor_va(out1), l_o1, tpc_tensor_va(t5), l_h) ||
                va_ranges_overlap(tpc_tensor_va(out1), l_o1, tpc_tensor_va(out0), l_o0)) {
                return fail("hc_pre_fused m0: h_norm_out overlaps h or h_out");
            }
        }
        return true;
    }
    if (mode == 1) {
        const int num_heads = static_cast<int>(p.srfs[1]);
        const int W = num_heads * 128;
        if (num_heads <= 0 || W <= 0 || W > 4096) return fail("hc_pre_fused m1: H=num_heads*128 must be in 128..4096");
        if (dt_of(t0) != uint32_t(ge::kTpcDtBf16) || dt_of(t1) != uint32_t(ge::kTpcDtBf16) ||
            dt_of(t2) != uint32_t(ge::kTpcDtBf16) || dt_of(out0) != uint32_t(ge::kTpcDtBf16)) {
            return fail("hc_pre_fused m1: bad tensor dtype");
        }
        const uint32_t Wu = uint32_t(W);
        if (t0.dim_0_size < Wu || t1.dim_0_size < 128u || t2.dim_0_size < Wu || out0.dim_0_size < Wu) {
            return fail("hc_pre_fused m1: tensor dim0 too small");
        }
        if (std::min({t0.dim_1_size, t2.dim_1_size, out0.dim_1_size}) == 0u) {
            return fail("hc_pre_fused m1: batch dim B == 0");
        }
        // audit P1-3: z (t2) must not overlap out0.
        if (va_ranges_overlap(tpc_tensor_va(t2), tpc_tensor_span_bytes_2d(t2, 2u),
                              tpc_tensor_va(out0), tpc_tensor_span_bytes_2d(out0, 2u))) {
            return fail("hc_pre_fused m1: z_gate (t2) overlaps gdn_out (out0)");
        }
        return true;
    }
    if (mode == 2) {
        const int num_heads = static_cast<int>(p.srfs[1]);
        if (num_heads <= 0) return fail("hc_pre_fused m2: num_heads must be > 0");
        if (dt_of(t0) != uint32_t(ge::kTpcDtBf16) || dt_of(t1) != uint32_t(ge::kTpcDtBf16) ||
            dt_of(t2) != uint32_t(ge::kTpcDtInt32) || dt_of(t3) != uint32_t(ge::kTpcDtFp32) ||
            dt_of(out0) != uint32_t(ge::kTpcDtBf16)) {
            return fail("hc_pre_fused m2: bad tensor dtype");
        }
        const uint32_t nh = uint32_t(num_heads);
        if (t0.dim_0_size < 256u || out0.dim_0_size < 256u ||
            t0.dim_1_size < nh || out0.dim_1_size < nh ||
            t1.dim_0_size < 256u || t3.dim_0_size < 128u || t3.dim_1_size == 0u) {
            return fail("hc_pre_fused m2: tensor dims too small");
        }
        if (std::min({t0.dim_2_size, out0.dim_2_size, t2.dim_0_size}) == 0u) {
            return fail("hc_pre_fused m2: batch dim B == 0");
        }
        if (tpc_tensor_va(t0) == tpc_tensor_va(out0) &&
            (t0.dim_1_stride != out0.dim_1_stride || t0.dim_2_stride != out0.dim_2_stride)) {
            return fail("hc_pre_fused m2: in-place alias requires identical strides");
        }
        return true;
    }
    if (mode == 3) {
        const int nr = static_cast<int>(p.srfs[1]);
        const int ks = static_cast<int>(p.srfs[2]);
        const int half_n = static_cast<int>(p.srfs[3]);
        if (nr <= 0) return fail("hc_pre_fused m3: nr must be > 0");
        if (ks < 1 || ks > 4) return fail("hc_pre_fused m3: k_split must be in 1..4");
        if (half_n <= 0 || (half_n & 127) != 0 || half_n > 4096) {
            return fail("hc_pre_fused m3: half_n must be mult of 128 in 128..4096");
        }
        if (dt_of(t0) != uint32_t(ge::kTpcDtBf16) || dt_of(out0) != uint32_t(ge::kTpcDtBf16)) {
            return fail("hc_pre_fused m3: bad tensor dtype");
        }
        if (t0.dim_0_size < uint32_t(half_n * 2) || t0.dim_1_size < uint32_t(nr * ks) ||
            out0.dim_0_size < uint32_t(half_n) || out0.dim_1_size < uint32_t(nr)) {
            return fail("hc_pre_fused m3: tensor dims too small");
        }
        // audit P1-3: out0 must not alias/overlap partials (t0).
        if (va_ranges_overlap(tpc_tensor_va(t0), tpc_tensor_span_bytes_2d(t0, 2u),
                              tpc_tensor_va(out0), tpc_tensor_span_bytes_2d(out0, 2u))) {
            return fail("hc_pre_fused m3: output overlaps partials");
        }
        return true;
    }
    // mode == 4
    const int H = static_cast<int>(p.srfs[1]);
    const int hc_rank = static_cast<int>(p.srfs[2]);
    const int write_tap = static_cast<int>(p.srfs[3]);
    if (H <= 0 || (H & 127) != 0 || H > 4096) return fail("hc_pre_fused m4: H must be mult of 128 in 128..4096");
    if (hc_rank != 256) return fail("hc_pre_fused m4: hc_rank must be 256");
    if (write_tap != 0 && write_tap != 1) return fail("hc_pre_fused m4: write_tap must be 0 or 1");
    if (dt_of(t0) != uint32_t(ge::kTpcDtBf16) || dt_of(t1) != uint32_t(ge::kTpcDtBf16) ||
        dt_of(t2) != uint32_t(ge::kTpcDtBf16) || dt_of(out0) != uint32_t(ge::kTpcDtBf16)) {
        return fail("hc_pre_fused m4: bad tensor dtype");
    }
    if (tpc_tensor_va(t1) == 0ULL) return fail("hc_pre_fused m4: w_up_T base VA is 0");
    const uint32_t Hu = uint32_t(H), H4 = Hu * 4u;
    if (t0.dim_0_size < 256u || t1.dim_0_size < H4 || t1.dim_1_size < 256u ||
        t2.dim_0_size < H4 || out0.dim_0_size < Hu) {
        return fail("hc_pre_fused m4: tensor dims too small");
    }
    const uint32_t B = std::min({t0.dim_1_size, t2.dim_1_size, out0.dim_1_size});
    if (B == 0u) return fail("hc_pre_fused m4: batch dim B == 0");
    if (va_ranges_overlap(tpc_tensor_va(out0), tpc_tensor_span_bytes_2d(out0, 2u),
                          tpc_tensor_va(t2), tpc_tensor_span_bytes_2d(t2, 2u))) {
        return fail("hc_pre_fused m4: mixed_out overlaps h_norm");
    }
    if (write_tap != 0) {
        if (dt_of(out1) != uint32_t(ge::kTpcDtBf16) || out1.dim_0_size < Hu || out1.dim_1_size < B) {
            return fail("hc_pre_fused m4: tap_out invalid dtype or dims");
        }
    }
    return true;
}

// audit audit_doc host precondition validator for `banz_prmoe_f8mac_fast`
// (and Phase 3 `banz_prmoe_f8mac_dedup_t8` when `allow_worker_flags == true`).
inline bool validate_prmoe_f8mac_host(const ge::TpcLaunchParams& p,
                               std::string* err_out = nullptr,
                               bool allow_worker_flags = false) noexcept {
    auto fail = [&](const std::string& msg) -> bool {
        if (err_out) *err_out = msg;
        return false;
    };
    if (p.small_vlm) return fail("prmoe_f8mac: small_vlm must be 0 (21 KiB VLM)");
    if (p.tensors.size() != 8u) return fail("prmoe_f8mac: expected 8 tensors");
    if (p.srfs.size() != 8u)    return fail("prmoe_f8mac: expected 8 SRFs");
    auto dt_of = [](const ge::BlockTpcTensor& t) noexcept { return t.tensor_config & 0xFu; };
    auto is_u8_or_f8 = [&](const ge::BlockTpcTensor& t) noexcept {
        const uint32_t d = dt_of(t);
        return d == uint32_t(ge::kTpcDtUint8) || d == uint32_t(ge::kTpcDtFp8_143);
    };
    const auto& x_in  = p.tensors[0];
    const auto& w_fp8 = p.tensors[1];
    const auto& w_sc  = p.tensors[2];
    const auto& r_exp = p.tensors[3];
    const auto& r_tok = p.tensors[4];
    const auto& r_wt  = p.tensors[5];
    const auto& out   = p.tensors[6];
    const auto& x_sc  = p.tensors[7];
    if (!is_u8_or_f8(x_in))  return fail("prmoe_f8mac: x_in dtype must be UINT8 or FP8_143");
    if (!is_u8_or_f8(w_fp8)) return fail("prmoe_f8mac: w_fp8 dtype must be UINT8 or FP8_143");
    if (dt_of(w_sc)  != uint32_t(ge::kTpcDtFp32))  return fail("prmoe_f8mac: w_scales must be FP32");
    if (dt_of(r_exp) != uint32_t(ge::kTpcDtInt32)) return fail("prmoe_f8mac: route_expert must be INT32");
    if (dt_of(r_tok) != uint32_t(ge::kTpcDtInt32)) return fail("prmoe_f8mac: route_tok must be INT32");
    if (dt_of(r_wt)  != uint32_t(ge::kTpcDtFp32))  return fail("prmoe_f8mac: route_weight must be FP32");
    if (dt_of(out)   != uint32_t(ge::kTpcDtBf16))  return fail("prmoe_f8mac: out must be BF16");
    if (dt_of(x_sc)  != uint32_t(ge::kTpcDtFp32))  return fail("prmoe_f8mac: x_scales must be FP32");
    // Enforce l0cd = 0 on x_in, w_scales, route_*, x_scales.
    for (size_t idx : {size_t(0), size_t(2), size_t(3), size_t(4), size_t(5), size_t(7)}) {
        if ((p.tensors[idx].tensor_config & (1u << 25u)) != 0u) {
            return fail("prmoe_f8mac: l0cd must be 0 on cached operands");
        }
    }
    const int num_routes   = static_cast<int>(p.srfs[0]);
    const int num_tokens   = static_cast<int>(p.srfs[1]);
    const int x_per_route  = static_cast<int>(p.srfs[2]);
    const int use_router_w = static_cast<int>(p.srfs[3]);
    const int accum_out    = static_cast<int>(p.srfs[4]);
    const uint32_t flags   = p.srfs[5];
    const int use_dyn_xsc  = static_cast<int>(p.srfs[7]);
    const uint32_t allowed_mask = allow_worker_flags ? 0x3F3Fu : 0x3Fu;
    if ((flags & ~allowed_mask) != 0u) return fail("prmoe_f8mac: invalid reserved flag bits");
    const uint32_t num_workers = allow_worker_flags ? ((flags >> 8u) & 0x3Fu) : 0u;
    const uint32_t ks_raw = flags & 0x0Fu;
    const uint32_t k_split = (ks_raw == 0u) ? 1u : ks_raw;
    if (k_split < 1u || k_split > 4u) return fail("prmoe_f8mac: k_split must be 0..4");
    if (num_routes <= 0 || num_tokens <= 0) return fail("prmoe_f8mac: num_routes and num_tokens must be > 0");
    if (accum_out < 0 || accum_out > 2) return fail("prmoe_f8mac: accum_out must be 0, 1, or 2");
    if (num_workers > 0u) {
        if ((flags & 0x20u) == 0u) return fail("prmoe_f8mac: num_workers requires expert_dedup flag (0x20)");
        if (accum_out != 0)        return fail("prmoe_f8mac: num_workers requires accum_out == 0");
        if (num_routes > 256)      return fail("prmoe_f8mac: num_workers requires num_routes <= 256");
        if (p.grid_size[1] != num_workers) return fail("prmoe_f8mac: grid_size[1] must equal num_workers");
        if (p.box_size[1] != 1u)   return fail("prmoe_f8mac: num_workers requires box_size[1] == 1");
    }
    const uint32_t N = w_fp8.dim_0_size;
    const uint32_t K = w_fp8.dim_1_size;
    const uint32_t E = w_fp8.dim_2_size;
    if (N == 0u || (N & 255u) != 0u) return fail("prmoe_f8mac: N must be positive multiple of 256");
    if (K == 0u || (K & 127u) != 0u) return fail("prmoe_f8mac: K must be positive multiple of 128");
    if (E == 0u) return fail("prmoe_f8mac: E must be > 0");
    const uint32_t rx = (x_per_route != 0) ? uint32_t(num_routes) : uint32_t(num_tokens);
    if (x_in.dim_0_size < K || x_in.dim_1_size < rx) return fail("prmoe_f8mac: x_in dims < [K, R_x]");
    if (out.dim_0_size < N) return fail("prmoe_f8mac: out dim0 < N");
    if (w_sc.dim_0_size < (N >> 7) || w_sc.dim_1_size < (K >> 7) || w_sc.dim_2_size < E) {
        return fail("prmoe_f8mac: w_scales dims too small");
    }
    if (r_exp.dim_0_size < uint32_t(num_routes) || r_tok.dim_0_size < uint32_t(num_routes)) {
        return fail("prmoe_f8mac: route_expert/tok dim0 < num_routes");
    }
    if ((use_router_w != 0 || accum_out != 0) && r_wt.dim_0_size < uint32_t(num_routes)) {
        return fail("prmoe_f8mac: route_weight dim0 < num_routes");
    }
    if (use_dyn_xsc != 0 && x_sc.dim_0_size < rx) {
        return fail("prmoe_f8mac: x_scales dim0 < R_x");
    }
    if (accum_out != 0) {
        if (num_tokens > 16) return fail("prmoe_f8mac: accum_out requires num_tokens <= 16");
        if (k_split > 1u)    return fail("prmoe_f8mac: accum_out incompatible with k_split > 1");
        if (p.grid_size[1] != 1u) return fail("prmoe_f8mac: accum_out requires grid_size[1] == 1");
        if (out.dim_1_size < uint32_t(num_tokens)) return fail("prmoe_f8mac: out dim1 < num_tokens");
    } else {
        if ((K >> 7) < k_split) return fail("prmoe_f8mac: K/128 < k_split");
        if (out.dim_1_size < uint32_t(num_routes) * k_split) return fail("prmoe_f8mac: out dim1 < R * k_split");
        if (p.grid_size[2] != k_split) return fail("prmoe_f8mac: grid_size[2] != k_split");
        const uint32_t nt = N >> 8;
        if (num_workers == 0u && nt * uint32_t(num_routes) > 1024u && p.box_size[1] < 2u) {
            return fail("prmoe_f8mac: box_size[1] must be >= 2 when (N/256)*R > 1024");
        }
    }
    return true;
}

// audit audit_doc host precondition validator for `banz_swiglu_f8quant_bf16`.
inline bool validate_swiglu_f8quant_host(const ge::TpcLaunchParams& p, std::string* err_out = nullptr) noexcept {
    auto fail = [&](const std::string& msg) -> bool {
        if (err_out) *err_out = msg;
        return false;
    };
    if (p.small_vlm) return fail("swiglu_f8quant: small_vlm must be 0 (16 KiB VLM)");
    if (p.tensors.size() != 4u) return fail("swiglu_f8quant: expected 4 tensors");
    if (p.srfs.size() != 5u)    return fail("swiglu_f8quant: expected 5 SRFs");
    auto dt_of = [](const ge::BlockTpcTensor& t) noexcept { return t.tensor_config & 0xFu; };
    const auto& t_in  = p.tensors[0];
    const auto& t_w   = p.tensors[1];
    const auto& t_out = p.tensors[2];
    const auto& t_sc  = p.tensors[3];
    const uint32_t odt = dt_of(t_out);
    if (dt_of(t_in) != uint32_t(ge::kTpcDtBf16)) return fail("swiglu_f8quant: t_in must be BF16");
    if (dt_of(t_w)  != uint32_t(ge::kTpcDtBf16)) return fail("swiglu_f8quant: t_weight must be BF16");
    if (odt != uint32_t(ge::kTpcDtUint8) && odt != uint32_t(ge::kTpcDtFp8_143)) {
        return fail("swiglu_f8quant: t_out_f8 must be UINT8 or FP8_143");
    }
    if (dt_of(t_sc) != uint32_t(ge::kTpcDtFp32)) return fail("swiglu_f8quant: t_scales must be FP32");
    const int mode = static_cast<int>(p.srfs[0]);
    if (mode < 0 || mode > 2) return fail("swiglu_f8quant: mode must be 0, 1, or 2");
    const uint32_t W = t_out.dim_0_size;
    const uint32_t R = t_out.dim_1_size;
    if (W == 0u || (W & 255u) != 0u) return fail("swiglu_f8quant: W must be positive multiple of 256");
    if (R == 0u) return fail("swiglu_f8quant: R must be > 0");
    if (t_in.dim_1_size < R) return fail("swiglu_f8quant: t_in dim1 < R");
    if (mode == 0 && t_in.dim_0_size < 2u * W) return fail("swiglu_f8quant m0: t_in dim0 < 2*W");
    if (mode != 0 && t_in.dim_0_size < W)      return fail("swiglu_f8quant m1/2: t_in dim0 < W");
    if (mode == 1) {
        if (t_w.dim_0_size < W) return fail("swiglu_f8quant m1: t_weight dim0 < W");
        float eps = 0.0f;
        std::memcpy(&eps, &p.srfs[1], sizeof(eps));
        if (!(eps > 0.0f) || !std::isfinite(eps)) return fail("swiglu_f8quant m1: eps must be finite and > 0");
    }
    if (t_sc.dim_0_size < R) return fail("swiglu_f8quant: t_scales dim0 < R");
    return true;
}

}  // namespace banz::qwen4
