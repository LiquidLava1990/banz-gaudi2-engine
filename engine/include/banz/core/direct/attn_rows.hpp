// SPDX-License-Identifier: Apache-2.0
#pragma once
// The attention stage of a direct decode layer as rows of the core step (banz/core/chain/step_rows.hpp): the stage head,
// queries, the window and the paged attention, the output projections and the send.

#include "banz/core/attention/dd_mme_attn.hpp"
#include "banz/core/attention/kv_page_fp4.hpp"
#include "banz/core/chain/launch_fields.hpp"
#include "banz/core/chain/step_rows.hpp"
#include "banz/core/direct/ops.hpp"
#include "banz/core/direct/patch.hpp"
#include "banz/core/direct/sram.hpp"
#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

namespace banz::core::direct {

namespace launches {

using ::banz::core::attention::latent_block_rows;

// ---- The decode step as rows of the core part (banz/core/chain/step_rows.hpp) ----
//
// The builders below give each launch as a row: kernel, tensors, words, spread and the rows it runs after. Slots stay
// fixed ones (the names below); waits, grids and flags are the core part's.
using rw = ::banz::core::chain::RowTensors<false>;
using ::banz::core::chain::kRowQuiet;
using ::banz::core::chain::RowGrid;
using ::banz::core::chain::RowPlace;
using ::banz::core::chain::StepRows;

// The grouped column rescale of `o_a`: chunks of 128 columns by rows by groups, the groups first over the engines.
inline RowGrid out_rescale_grid(uint32_t chunks, uint32_t rows, uint32_t groups) noexcept {
    RowGrid g{{chunks, rows, groups}, {chunks, 1u, 1u}};
    if (rows * groups >= kDirectDecodeDefaultTpcCores) {
        const uint32_t spread = std::min(groups, kDirectDecodeDefaultTpcCores);
        g.box[2] = dd_ceil_div(groups, spread);
        g.box[1] = dd_ceil_div(rows, std::max(1u, kDirectDecodeDefaultTpcCores / spread));
    } else {
        g.box[0] = dd_ceil_div(chunks, std::max(1u, kDirectDecodeDefaultTpcCores / std::max(1u, rows * groups)));
    }
    return g;
}

// What the rows of one layer read.
struct LayerRows {
    uint32_t                          rows;
    const Dims&           d;
    const ChainSwitches&         cfg;
    const DirectDecodeAttnSramLayout& S;
    const DirectDecodeKernelBank&     kb;
    const DirectDecodeMmeBank&        mb;
    const DirectDecodeLayerWeights&   lw;
    const DirectDecodeWorkspaceVas&   ws;

    // Slot and first engine of a row; `start` counts only with disjoint_tpc_cores.
    RowPlace at(int32_t slot, int32_t start = -1, uint8_t skip = 0u) const noexcept {
        return {slot, cfg.disjoint_tpc_cores ? start : -1, dd_smart_inv_flag(cfg.smart_cache_inv, skip)};
    }
    // The first engine of a small branch by row count: up to 6, 8 and 12 rows; any engine above.
    int32_t band(int32_t to6, int32_t to8, int32_t to12) const noexcept {
        return rows <= 6u ? to6 : rows <= 8u ? to8 : rows <= 12u ? to12 : -1;
    }
    RowGrid  rescale_grid(uint32_t chunks) const noexcept { return out_rescale_grid(chunks, rows, d.o_local_groups); }
    uint64_t out_bf16_va() const noexcept { return S.mla_pv; }  // what a BF16 `o_a` reads
};
inline constexpr uint8_t kSkipD   = ::ge::kChainOpSkipDcacheInv;
inline constexpr uint8_t kSkipDlt = ::ge::kChainOpSkipDltCacheInv;

// `bf16_to_f8_row` Mode 3 (4T, 3 SRF): exact `act_quant(x, 32, "ue8m0")` + dynamic per-row FP8_143 of
// normed BF16 rows `[width, rows]`. The FP8 linear layer fake-quantizes its input on the per-32 UE8M0 grid;
// `hc_fused_fp8` emits per-row codes of the unquantized rows, so this rewrites codes and scale on the
// exact grid before any FP8 matrix launch reads them.
inline uint32_t quant_q32_row(StepRows& r, const auto& a, uint32_t width, uint64_t in_va, uint64_t fp8_va, uint64_t scale_va,
                              uint64_t unread_va, uint32_t after, const RowPlace& at, uint32_t unread_n = 1u, uint32_t mode = 3u) {
    return r.tpc(a.kb.bf16_to_f8_row, {rw::bf16(in_va, width, a.rows), rw::fp8(fp8_va, width, a.rows), rw::fp32(scale_va, a.rows),
                                       rw::fp32(unread_va, unread_n)},
                 {mode, a.rows, width}, RowGrid::over(a.rows), after, at);
}

// ---- Folded stage input: `hc_norm_q32_bf16`, the collapse kernel the StepExecutor runs ----
//
// One launch computes what `hc_fused_fp8` Mode 1 plus `bf16_to_f8_row` Mode 3 compute in two:
// the hc_pre collapse of the 4 streams, RMSNorm, the BF16 normed rows, and `act_quant(n, 32, "ue8m0")` as per-row
// FP8_143 codes with the FP32 row scale on plane 1 of the code tensor (`fp8_va + dim_2_stride`).
inline constexpr uint32_t kHcNormFlagHcPre   = 1u;  // x is the 4-stream state [D, 4, R], collapsed with `pre`
inline constexpr uint32_t kHcNormFlagOut     = 2u;  // write BF16 normed rows to T3
inline constexpr uint32_t kHcNormFlagOutQ    = 4u;  // write BF16 act_quant rows to T4
inline constexpr uint32_t kHcNormFlagFp8Q    = 8u;  // T4 is FP8_143 [D, R, 2]: codes on plane 0, row scale on plane 1
inline constexpr uint32_t kHcNormFlagDualFp8 = 32u; // keep BF16 T4 and emit the FP8 planes to trailing T12
inline constexpr uint32_t kHcNormSinkhornPad = 7u;  // T5..T11: the fused Sinkhorn slots, unread without flag 16

// The FP8 code tensor of the collapse kernel: plane 1 starts `scale_va - fp8_va` bytes behind the codes.
inline ::ge::BlockTpcTensor make_fp8_scale_planes_tensor(uint64_t fp8_va, uint64_t scale_va, uint32_t width,
                                                         uint32_t rows) noexcept {
    // Use 3D builder so `tensor_config` sets `last_dim = 2`; otherwise the TPC AGU drops dim 2 and overwrites fp8_va.
    ::ge::BlockTpcTensor t = rw::fp8(fp8_va, width, rows, 2u);
    t.dim_2_stride         = static_cast<uint32_t>(scale_va - fp8_va);
    return t;
}

// Whether `scale_va` can be plane 1 of the codes at `fp8_va`: behind every code byte, on the 256 B grid the
// StepExecutor uses (`align_up_256(width * rows)` there), and within a 32-bit stride.
inline constexpr bool fp8_scale_planes_ok(uint64_t fp8_va, uint64_t scale_va, uint32_t width, uint32_t rows) noexcept {
    if (fp8_va == 0ULL || scale_va <= fp8_va || (fp8_va % 256ULL) != 0ULL) return false;
    const uint64_t stride = scale_va - fp8_va;
    return stride >= static_cast<uint64_t>(width) * rows && (stride % 256ULL) == 0ULL && stride <= 0xFFFFFFFFULL;
}

// Whether a stage may fold its collapse and input quant into the one launch (`attn_compact`).
inline bool stage_norm_q32_foldable(const ChainSwitches& cfg, const DirectDecodeKernelBank& kb, uint64_t fp8_va,
                                    uint64_t scale_va, uint32_t width, uint32_t rows) noexcept {
    return cfg.attn_compact && kb.hc_norm_q32.valid() && (width % 128u) == 0u &&
           fp8_scale_planes_ok(fp8_va, scale_va, width, rows);
}

// The stream state launches: what they scatter into the 4 streams, what they collapse them with, what they write.
struct HcVas {
    uint64_t sub = 0ULL, post = 0ULL, comb = 0ULL;    // scatter: the block's output, its post mix and stream mix
    uint64_t pre = 0ULL, weight = 0ULL;               // collapse: pre mix and RMSNorm weight
    uint64_t norm = 0ULL, fp8 = 0ULL, scale = 0ULL;   // out: normed rows, FP8 codes (0: none), row scale
    uint64_t q32 = 0ULL;                              // out: BF16 act_quant rows (0: none; the Vector-MoE reads them)
};

// The seven tensors every scatter launch starts with, and the normed rows it writes.
inline std::vector<::ge::BlockTpcTensor> hc_state_tensors(const auto& a, const HcVas& v) {
    const uint32_t H = a.d.hidden_size, R = a.rows, M = a.d.hc_mult;
    std::vector<::ge::BlockTpcTensor> t = {
        rw::bf16(a.ws.x_res_va, H, M, R), rw::bf16(v.sub, H, R),    rw::fp32(v.post, R, M),       rw::fp32(v.comb, R, M * M),
        rw::fp32(v.pre, R, M),            rw::bf16(v.weight, H),    rw::fp32(a.ws.hc_ms_va, R),   rw::bf16(v.norm, H, R)};
    t.reserve(11u);
    return t;
}

inline constexpr uint32_t kHcfWriteNorm = 2u, kHcfSkipMs = 16u, kHcfPostBcast = 32u;

// `hc_fused_fp8` (10T, 5 SRF): mode 0 scatter + mean square, 1 collapse + RMSNorm + FP8, 2 both.
inline uint32_t hc_fused_row(StepRows& r, const auto& a, const HcVas& v, uint32_t mode, uint32_t flags, uint32_t after,
                             const RowPlace& at) {
    std::vector<::ge::BlockTpcTensor> t = hc_state_tensors(a, v);
    t.push_back(rw::fp8(v.fp8, a.d.hidden_size, a.rows));
    t.push_back(rw::fp32(v.scale, a.rows));
    return r.tpc(a.kb.hc_fused_fp8, std::move(t), {mode, flags, a.d.hc_rms_eps, a.d.rms_norm_eps, a.rows}, RowGrid::over(a.rows),
                 after, at);
}

// `hc_stage_q32_bf16`: scatter, mean square, collapse and act_quant codes in one launch.
inline uint32_t hc_stage_row(StepRows& r, const LayerRows& a, const HcVas& v, uint32_t flags, const RowPlace& at) {
    std::vector<::ge::BlockTpcTensor> t = hc_state_tensors(a, v);
    t.push_back(rw::bf16(v.q32 != 0ULL ? v.q32 : v.norm, a.d.hidden_size, a.rows));
    t.push_back(make_fp8_scale_planes_tensor(v.fp8, v.scale, a.d.hidden_size, a.rows));
    if (v.q32 != 0ULL) flags |= 8u; // HCS_FLAG_OUT_Q32
    return r.tpc(a.kb.hc_stage_q32, std::move(t), {flags, a.d.rms_norm_eps, a.rows}, RowGrid::over(a.rows), 0u, at);
}

// The collapse launch for the outputs `v` names: 5 tensors as the StepExecutor binds them, or 13 when BF16
// act_quant rows and FP8 codes are both wanted (flags 4 | 32, the codes on trailing T12).
inline uint32_t hc_norm_q32_row(StepRows& r, const LayerRows& a, const HcVas& v, uint32_t after, const RowPlace& at) {
    const uint32_t H = a.d.hidden_size, R = a.rows;
    const bool     want_q = v.q32 != 0ULL, want_f8 = v.fp8 != 0ULL, dual = want_q && want_f8;
    uint32_t       flags  = kHcNormFlagHcPre | kHcNormFlagOut;
    if (want_q) flags |= kHcNormFlagOutQ;
    if (want_f8) flags |= dual ? kHcNormFlagDualFp8 : kHcNormFlagFp8Q;
    const auto pre = rw::fp32(v.pre, R, a.d.hc_mult);
    const auto f8  = want_f8 ? make_fp8_scale_planes_tensor(v.fp8, v.scale, H, R) : ::ge::BlockTpcTensor{};
    std::vector<::ge::BlockTpcTensor> t = {rw::bf16(a.ws.x_res_va, H, a.d.hc_mult, R), pre, rw::bf16(v.weight, H), rw::bf16(v.norm, H, R),
                                           (want_f8 && !dual) ? f8 : rw::bf16(want_q ? v.q32 : v.norm, H, R)};
    if (dual) {
        t.insert(t.end(), kHcNormSinkhornPad, pre);
        t.push_back(f8);
    }
    return r.tpc(a.kb.hc_norm_q32, std::move(t), {a.d.rms_norm_eps, flags}, RowGrid::over(R), after, at);
}

// Whether a stage computes its own mixes on card (`hc_proj` and the Sinkhorn), and in which form it collapses.
struct StageForm {
    bool inline_hc  = false;
    bool fold_stage = false;  // scatter, collapse and quant in one launch
    bool fold_q32   = false;  // collapse and quant in one launch
};

inline StageForm stage_form(const LayerRows& a, uint64_t fn_va, uint64_t mix_scale_va, uint64_t base_va, uint64_t fp8_va,
                            uint64_t scale_va) noexcept {
    const uint32_t H = a.d.hidden_size;
    StageForm      f{};
    f.inline_hc  = (direct_decode_few_rows(a.rows) ? a.cfg.inline_hc_small_b : a.cfg.inline_hc_large_b) &&
                   DirectDecodeMmeBank::tmpl_ready(a.mb.hc_proj_bf16) && fn_va != 0ULL && mix_scale_va != 0ULL && base_va != 0ULL;
    f.fold_stage = f.inline_hc && a.cfg.fused_tpc_ops && a.kb.hc_stage_q32.valid() && (H % 256u) == 0u &&
                   fp8_scale_planes_ok(fp8_va, scale_va, H, a.rows);
    f.fold_q32   = f.fold_stage || (f.inline_hc && stage_norm_q32_foldable(a.cfg, a.kb, fp8_va, scale_va, H, a.rows));
    return f;
}

// The head of a stage: the block before is scattered into the streams, the streams are collapsed to the stage's normed
// input, and that is quantized. The mixes (`hc_proj`) run beside the collapse.
struct StageHead {
    StageForm form{};
    bool      split    = false;  // the collapse runs behind the scatter as a launch of its own
    bool      scatter  = true;   // false: there is nothing to scatter and no mean square either (collapse only)
    HcVas     in{};              // the one launch forms, and the scatter
    HcVas     collapse{};        // the split collapse
    uint32_t  post_flags = 0u;   // kHcfPostBcast: identity post mix, for the exact mean square alone
    int32_t   t_norm = 0, t_scatter = 0, t_quant = 0;
};
struct StageReady {
    uint32_t norm  = 0u;  // the normed rows
    uint32_t codes = 0u;  // their FP8 codes
    uint32_t state = 0u;  // the stream state and its mean square, which `hc_proj` reads
};

inline StageReady stage_head_rows(StepRows& r, const LayerRows& a, const StageHead& h) {
    const auto     at      = [&](int32_t slot, uint8_t skip = 0u) { return a.at(slot, 0, skip); };
    const uint32_t skip_ms = h.form.inline_hc ? 0u : kHcfSkipMs;
    StageReady     out{};
    if (h.form.fold_stage) {
        out.norm = out.state = hc_stage_row(r, a, h.in, h.post_flags, at(h.t_norm));
    } else if (h.split) {
        out.state = hc_fused_row(r, a, h.in, 0u, h.post_flags | skip_ms, 0u, at(h.t_scatter));
    } else {
        out.norm = out.state = hc_fused_row(r, a, h.in, h.scatter ? 2u : 1u, kHcfWriteNorm | h.post_flags | skip_ms, 0u, at(h.t_norm));
    }
    return out;
}

// The rest of a split head, behind the mixes' matrix launch.
inline void stage_collapse_rows(StepRows& r, const LayerRows& a, const StageHead& h, StageReady& s) {
    if (h.split) {
        s.norm = h.form.fold_q32 ? hc_norm_q32_row(r, a, h.collapse, s.state, a.at(h.t_norm, 0))
                                 : hc_fused_row(r, a, h.collapse, 1u, kHcfWriteNorm, s.state, a.at(h.t_norm, 0, kSkipDlt));
    }
    s.codes = h.form.fold_q32 ? s.norm
                              : quant_q32_row(r, a, a.d.hidden_size, h.in.norm, h.in.fp8, h.in.scale, h.in.scale, s.norm,
                                              a.at(h.t_quant, 0, kSkipD));
}

// `mhc_sinkhorn_f32` (7T, 5 SRF): the raw mixes to a block's pre, post and stream mix.
struct MixVas {
    uint64_t scale = 0ULL, base = 0ULL;             // the layer's weights
    uint64_t pre = 0ULL, post = 0ULL, comb = 0ULL;  // out
};

inline std::vector<::ge::BlockTpcTensor> sinkhorn_tensors(const auto& a, const MixVas& m) {
    const uint32_t R = a.rows, M = a.d.hc_mult;
    return {rw::fp32(a.ws.hc_raw_mixes_va, R, 24u), rw::fp32(a.ws.hc_ms_va, R), rw::fp32(m.scale, 3u), rw::fp32(m.base, 24u),
            rw::fp32(m.pre, R, M), rw::fp32(m.post, R, M), rw::fp32(m.comb, R, M * M)};
}

inline uint32_t sinkhorn_row(StepRows& r, const auto& a, const MixVas& m, uint32_t after, const RowPlace& at) {
    const auto& d = a.d;
    return r.tpc(a.kb.hc_sinkhorn_f32, sinkhorn_tensors(a, m),
                 {d.hc_rms_eps, d.hc_pre_eps, d.hc_sinkhorn_eps, d.hc_post_mult, d.hc_sinkhorn_iters},
                 RowGrid::over(dd_ceil_div(a.rows, 64u)), after, at);
}

// ---- Attention ----

// SOB slots of the attention chains.
enum AttnSlot : int32_t {
    kAttnT0_Norm = 0, kAttnT1_GlueM0 = 1, kAttnT2_GlueM1 = 2, kAttnT3_Attn = 3, kAttnT4_OutPrep = 4, kAttnT5_WoaResc = 5,
    kAttnT6_WobQuant = 6, kAttnT7_PostMs = 7, kAttnT8_Sink = 8, kAttnT9_NormQ = 9,
    kAttnM0_QkvA = 0, kAttnM1_HcProj = 1, kAttnM2_QB = 2, kAttnM3_MlaQk = 3, kAttnM4_MlaPv = 4, kAttnM5_OA = 5, kAttnM6_OB = 6,
};

inline uint64_t attn_rope_tab(const LayerRows& a, uint32_t layer_id) noexcept {
    return (a.d.layers.compress_ratio(layer_id) > 0u && a.ws.rope_yarn_tab_va != 0ULL) ? a.ws.rope_yarn_tab_va
                                                                                                  : a.ws.rope_base_tab_va;
}

// The head of an attention stage. A layer that follows no fused FFN scatter (L0, L1, L14) runs the launch with the
// identity post mix when `zero_post_va` is there, for the exact mean square. The collapse reads the pre mix handed in by
// the block before (`ws.pre_mix_va`), the pairing the StepExecutor routes as `prev.ffn_pre`.
inline StageHead attn_head(const LayerRows& a, uint32_t layer_id, uint64_t comm_rx_va, uint64_t norm_va) noexcept {
    const auto& ws    = a.ws;
    const bool  fuse  = a.d.layers.fuses_head(layer_id);
    const bool  id_ms = !fuse && ws.zero_post_va != 0ULL;
    StageHead   h{};
    h.form       = stage_form(a, a.lw.hc_attn_fn_va, a.lw.hc_attn_scale_va, a.lw.hc_attn_base_va, a.S.x_fp8, a.S.x_scale);
    h.scatter    = fuse || id_ms;
    h.in         = {id_ms ? ws.x_res_va : comm_rx_va, id_ms ? ws.zero_post_va : ws.ffn_hc_post_va, ws.ffn_hc_comb_va, ws.pre_mix_va,
                    a.lw.attn_norm_va, norm_va, a.S.x_fp8, a.S.x_scale};
    h.collapse   = h.in;
    h.collapse.sub  = ws.x_res_va;
    h.collapse.post = ws.ffn_hc_post_va;
    h.post_flags = id_ms ? kHcfPostBcast : 0u;
    h.t_norm = kAttnT0_Norm, h.t_scatter = kAttnT7_PostMs, h.t_quant = kAttnT9_NormQ;
    return h;
}

inline uint32_t attn_mix_row(StepRows& r, const auto& a, uint32_t after) {
    return r.mme(a.mb.hc_proj_bf16, a.lw.hc_attn_fn_va, a.ws.x_res_va, a.ws.hc_raw_mixes_va, after, kAttnM1_HcProj);
}

// The window ring and what places a row in it.
struct RingVas {
    uint64_t win = 0ULL, rope = 0ULL, pos = 0ULL, kv_pos = 0ULL, slots = 0ULL;
};
inline RingVas attn_ring(const LayerRows& a, uint64_t rope_va) noexcept {
    return {make_ecb_sentinel_va(EcbPatchTag::kWinKvAddr), rope_va, a.ws.rope_pos_va,
            a.ws.kv_pos_va != 0ULL ? a.ws.kv_pos_va : a.ws.rope_pos_va, a.ws.row_slots_va};
}
inline ::ge::BlockTpcTensor ring_tensor(const auto& a, uint64_t win_va) noexcept {
    auto win = rw::bf16(win_va, a.d.kv_lora_rank, a.lw.kv_ring > 0u ? a.lw.kv_ring : a.d.kv_ring, 1u, std::max(1u, a.lw.kv_slots));
    if (a.lw.kv_slot_elem_stride > 0u) win.dim_3_stride = a.lw.kv_slot_elem_stride;
    return win;
}

// `attn_glue_bf16` (13T, 4 SRF). Mode 0: qkv_a dq + q_norm/Q32/FP8 + kv_norm/RoPE/FQ + window ring
// scatter (+ linear KV with flag 16). Mode 1: q_b dq + tail-64 Q-RoPE to `q_all` [512, heads, R].
struct GlueVas {
    uint64_t in = 0ULL, in_scale = 0ULL, qr_fp8 = 0ULL, qr_s = 0ULL, q_all = 0ULL, kv_lin = 0ULL;
};
inline uint32_t glue_row(StepRows& r, const auto& a, const RingVas& k, const GlueVas& v, uint32_t mode, uint32_t flags, uint32_t items,
                         uint32_t after, const RowPlace& at) {
    const auto&    d  = a.d;
    const uint32_t R  = a.rows;
    const bool     kv = mode == 0u;
    const uint32_t w  = kv ? d.qa_kv_dim : d.qb_dim;
    const auto     q_all = rw::bf16(v.q_all, d.head_dim, d.num_local_heads, R);
    return r.tpc(a.kb.attn_glue_bf16,
                 {rw::bf16(v.in, w, R), rw::fp32(v.in_scale, R), rw::fp32(kv ? a.lw.qkv_a_s_va : a.lw.q_b_s_va, w),
                  rw::bf16(a.lw.q_norm_va, d.q_lora_rank), rw::bf16(a.lw.kv_norm_va, d.kv_lora_rank),
                  kv ? rw::fp8(v.qr_fp8, d.q_lora_rank, R) : q_all, rw::fp32(v.qr_s, R), kv ? ring_tensor(a, k.win) : q_all,
                  rw::i32(k.pos, R), rw::i32(k.kv_pos, R), rw::i32(k.slots, R), rw::fp32(k.rope, 128u, d.max_rope_seq),
                  rw::bf16(v.kv_lin, d.kv_lora_rank, R)},
                 {mode, d.rms_norm_eps, d.rope_dim, flags}, RowGrid::over(items), after, at);
}
inline uint32_t glue_kv_row(StepRows& r, const auto& a, const RingVas& k, uint32_t flags, uint32_t after) {
    const auto& S     = a.S;
    const bool  split = a.rows <= 12u;
    return glue_row(r, a, k, {S.qa_kv_raw, S.x_scale, S.qr_fp8, S.qr_s, 0ULL, S.comp_lat_bf16}, 0u,
                    1u /*q_q32_fq*/ | (split ? 4u : 0u) | flags, split ? 2u * a.rows : a.rows, after, a.at(kAttnT1_GlueM0, a.band(6, -1,
                        -1)));
}

// Normed input to queries and the step's own keys: qkv_a, glue, q_b, glue. Returns the glue rows' bits.
struct QueryReady {
    uint32_t kv = 0u, q = 0u, mix = 0u;
};
inline QueryReady attn_query_rows(StepRows& r, const auto& a, const RingVas& k, const StageReady& s, bool mix_beside,
                                  uint32_t kv_flags, int32_t q_slot) {
    const auto&    S = a.S;
    QueryReady     out{};
    const uint32_t qkv = r.mme(a.mb.qkv_a, S.x_fp8, a.lw.qkv_a_w_va, S.qa_kv_raw, s.codes, kAttnM0_QkvA);
    if (mix_beside) out.mix = attn_mix_row(r, a, s.state);
    out.kv = glue_kv_row(r, a, k, kv_flags, qkv);
    const uint32_t qb = r.mme(a.mb.q_b, S.qr_fp8, a.lw.q_b_w_va, S.q_raw, out.kv, kAttnM2_QB);
    out.q = glue_row(r, a, k, {S.q_raw, S.qr_s, 0ULL, S.qr_s, S.q_all, S.comp_lat_bf16}, 1u, 0u, a.rows * a.d.num_local_heads, qb,
                     a.at(q_slot));
    return out;
}

// `o_a` (grouped, FP8 or BF16), its rescale and quant (one launch with `fused_tpc_ops`), `o_b`.
inline uint32_t attn_out_rows(StepRows& r, const auto& a, bool oa_fp8, uint32_t after) {
    const auto&    d  = a.d;
    const auto&    S  = a.S;
    const uint32_t R  = a.rows, G = d.o_local_groups, L = d.o_lora_rank, stride = dd_align_up_64(R);
    const RowPlace at = a.at(kAttnT6_WobQuant, a.band(0, -1, -1));
    uint32_t       oa = r.mme(oa_fp8 ? a.mb.o_a : a.mb.o_a_bf16, oa_fp8 ? S.o_g_fp8[0] : a.out_bf16_va(), a.lw.o_a_w_va, S.woa_raw[0],
                              after,
                              kAttnM5_OA);
    uint32_t wob = 0u;
    if (oa_fp8 && a.cfg.fused_tpc_ops && (d.wob_in % 256u) == 0u && G == 2u) {
        wob = r.tpc(a.kb.bf16_to_f8_row, {rw::bf16(S.woa_raw[0], d.wob_in, R), rw::fp8(S.wob_fp8, d.wob_in, R), rw::fp32(S.wob_s, R),
                                          rw::fp32(a.lw.o_a_s_va, d.wob_in), rw::fp32.step(S.o_row_scale, R, G, stride)},
                    {4u /*mode: rescale + act_quant*/, R, d.wob_in}, RowGrid::over(R), oa, at);
    } else {
        if (oa_fp8) {
            const auto woa = rw::bf16.step(S.woa_raw[0], L, R, G * L, G, L);
            oa = r.tpc(a.kb.bf16_to_f8_row, {woa, woa, rw::fp32.step(S.o_row_scale, R, G, stride), rw::fp32(a.lw.o_a_s_va, L, G)},
                       {1u /*mode: grouped rescale*/, R, L}, a.rescale_grid(dd_ceil_div(L, 128u)), oa, a.at(kAttnT5_WoaResc));
        }
        wob = quant_q32_row(r, a, d.wob_in, S.woa_raw[0], S.wob_fp8, S.wob_s, a.lw.o_b_s_va, oa,
                            a.at(kAttnT6_WobQuant, a.band(0, -1, -1), kSkipD));
    }
    return r.mme(a.mb.o_b, S.wob_fp8, a.lw.o_b_w_va, S.attn_raw, wob, kAttnM6_OB);
}

// The end of an attention chain: this layer's Sinkhorn (for the scatter behind it and the FFN collapse; it overlaps
// `o_b`) and the partial's way to the AllReduce, in one launch with `fused_sinkhorn`. `mix`: the bit of `hc_proj` when it
// ran in this chain.
inline void attn_send_rows(StepRows& r, const LayerRows& a, bool inline_hc, uint32_t out_ready, uint32_t mix, int32_t sink_slot) {
    const auto&    d = a.d;
    const uint32_t H = d.hidden_size, R = a.rows, parts = R <= 8u ? 4u : 1u;
    const auto     raw = rw::bf16(a.S.attn_raw, H, R), row_scale = rw::fp32(a.S.wob_s, R), col_scale = rw::fp32(a.lw.o_b_s_va, H);
    const auto     dst = rw::bf16(make_ecb_sentinel_va(EcbPatchTag::kFinDstAddr), H, R);
    MixVas m{a.lw.hc_attn_scale_va, a.lw.hc_attn_base_va, a.ws.attn_hc_pre_va, a.ws.attn_hc_post_va, a.ws.attn_hc_comb_va};
    if (a.cfg.fused_sinkhorn && a.kb.dq_sinkhorn_bf16.valid()) {
        if (!inline_hc) m.scale = m.base = a.ws.hc_ms_va;
        std::vector<::ge::BlockTpcTensor> t = {raw, row_scale, col_scale, dst};
        for (const auto& s : sinkhorn_tensors(a, m)) t.push_back(s);
        r.tpc(a.kb.dq_sinkhorn_bf16, std::move(t),
              {parts, inline_hc, d.hc_rms_eps, d.hc_pre_eps, d.hc_sinkhorn_eps, d.hc_post_mult, d.hc_sinkhorn_iters},
              RowGrid::over(R * parts), out_ready | mix, a.at(kRowQuiet));
        return;
    }
    if (inline_hc) sinkhorn_row(r, a, m, mix, a.at(sink_slot, a.band(18, 18, 18), kSkipD));
    const auto unread = rw::fp32(a.S.wob_s, 1u);
    r.tpc(a.kb.dq_pcie_send_bf16, {raw, row_scale, col_scale, raw, dst, rw::i32(a.ws.dev_route_meta_va, 1u), unread, unread},
          {0u /*mode: FP8 dequant and store*/, 0u, 1.0f, parts, 0u}, RowGrid::over(R * parts), out_ready, a.at(kRowQuiet));
}

// The window (and compressed) keys through the matrix engine: scores, the 4-head interleaved softmax with the attention
// sink (`dq_pcie_send_bf16` Mode 1, 8T, 5 SRF), values, and `mla_pv_oq_bf16` (9T, 2 SRF):
// `* inv_l` [+ merge `o_acc`] + tail-64 inverse RoPE + Q32 FQ + `[4096, groups, R]` FP8_143.
inline uint32_t window_attn_rows(StepRows& r, const LayerRows& a, uint32_t layer_id, bool dual, uint64_t rope_va, uint32_t after) {
    const auto&    d  = a.d;
    const auto&    S  = a.S;
    const auto&    ws = a.ws;
    const uint32_t R = a.rows, Q = R * d.num_local_heads, W = d.window_buf_cap, C = d.comp_tile_w, groups = std::max(1u, d.num_local_heads >> 2u);
    const uint64_t win = make_ecb_sentinel_va(EcbPatchTag::kWinKvAddr), comp = make_ecb_sentinel_va(EcbPatchTag::kCompKvAddr);
    const uint32_t qk = r.mme(a.mb.mla_qk_w256_bf16, S.q_all, win, S.mla_s, after, kAttnM3_MlaQk);
    if (dual) r.mme(a.mb.mla_qk_w512_bf16, S.q_all, comp, S.mla_s1, after, kAttnM3_MlaQk);
    const uint64_t comp_mask = (a.d.layers.compress_ratio(layer_id) == 2u && ws.comp_mask_r2_va != 0ULL) ? ws.comp_mask_r2_va
                               : ws.comp_mask_r1_va != 0ULL ? ws.comp_mask_r1_va : ws.win_mask_va;
    const uint32_t soft = r.tpc(a.kb.dq_pcie_send_bf16,
        {rw::bf16(S.mla_s, W, Q), rw::bf16(S.mla_s1, C, Q), rw::bf16(ws.win_mask_va, W, R),
         dual ? rw::bf16(comp_mask, C, R) : rw::bf16(ws.win_mask_va, W, R), rw::fp32(a.lw.attn_sink_va, d.num_local_heads),
         rw::bf16(S.mla_p, W, Q), rw::bf16(S.mla_p1, C, Q), rw::fp32(S.mla_l, 1u, Q)},
        {1u /*mode*/, dual ? 0u : 1u /*window only*/, d.softmax_scale, d.num_local_heads, groups}, RowGrid::over(R * groups), qk,
        a.at(kAttnT3_Attn, -1, kSkipD));
    const uint32_t pv = r.mme(a.mb.mla_pv_w256_bf16, S.mla_p, win, dual ? S.mla_o_acc : S.mla_pv, soft, kAttnM4_MlaPv);
    if (dual) r.mme(a.mb.mla_pv_w512_bf16, S.mla_p1, comp, S.mla_pv, soft, kAttnM4_MlaPv);
    return r.tpc(a.kb.mla_pv_oq_bf16,
        {rw::fp32(S.mla_pv, d.head_dim, Q), rw::fp32(S.mla_o_acc, d.head_dim, Q), rw::fp32(S.mla_alpha, 1u, Q), rw::fp32(S.mla_l, 1u, Q),
         rw::i32(ws.rope_pos_va, R), rw::fp32(rope_va, 128u, d.max_rope_seq), rw::fp8(S.o_g_fp8[0], d.o_group_in, d.o_local_groups, R),
         rw::fp32.step(S.o_row_scale, R, d.o_local_groups, dd_align_up_64(R)), rw::fp8(S.o_g_fp8[1], d.o_group_in, R)},
        {(dual ? 1u /*merge_oacc*/ : 0u) | 4u /*apply_q32_fq*/, d.rope_dim}, RowGrid::over(d.o_local_groups * R), pv,
        a.at(kAttnT4_OutPrep, a.band(6, -1, -1)));
}

// Builds ONE unbroken Attention `ChainOpSpec` DAG for layer `li` (`<= 17` ops on standard layers,
// 0 host breaks, explicit 24-SOB dependencies, sentinel VAs stamped for Host-ECB patching).
inline std::vector<::ge::ChainOpSpec> build_attn_chain_ops(uint32_t layer_id,
                                                           uint32_t rows,
                                                           const Dims& d,
                                                           const ChainSwitches& cfg,
                                                           const DirectDecodeAttnSramLayout& S,
                                                           const DirectDecodeKernelBank& kb,
                                                           const DirectDecodeMmeBank& mb,
                                                           const DirectDecodeLayerWeights& lw,
                                                           const DirectDecodeWorkspaceVas& ws,
                                                           uint64_t comm_rx_va,
                                                           uint64_t /*comm_tx_va: the send row's address is patched*/) {
    std::vector<::ge::ChainOpSpec> ops;
    ops.reserve(18u);
    StepRows        r(ops);
    const LayerRows a{rows, d, cfg, S, kb, mb, lw, ws};
    const uint64_t  rope_va = attn_rope_tab(a, layer_id);
    const bool      dual    = d.layers.compress_ratio(layer_id) > 0u && cfg.dual_tile_comp_kv &&
                              DirectDecodeMmeBank::tmpl_ready(mb.mla_qk_w512_bf16) && DirectDecodeMmeBank::tmpl_ready(mb.mla_pv_w512_bf16);
    StageHead h       = attn_head(a, layer_id, comm_rx_va, S.x_norm);
    h.form.fold_stage = h.form.fold_q32 = false;
    h.t_quant         = kAttnT7_PostMs;
    StageReady s      = stage_head_rows(r, a, h);
    stage_collapse_rows(r, a, h, s);
    const QueryReady q   = attn_query_rows(r, a, attn_ring(a, rope_va), s, h.form.inline_hc,
                                           d.layers.is_kv_source(layer_id) ? 16u : 0u,
                                           kAttnT2_GlueM1);
    const uint32_t   out = attn_out_rows(r, a, true, window_attn_rows(r, a, layer_id, dual, rope_va, q.q));
    attn_send_rows(r, a, h.form.inline_hc, out, q.mix, kRowQuiet);
    return ops;
}

// A layer's key list inputs as its bound sink launch names them (tensors 1 pool, 3 block table, 4 seq_meta, 5 list,
// 9 window ring, 10 row slots; srfs[2] window). An unbound launch gives zero addresses, which never share.
inline ::banz::core::CardAttnListKey dd_kv_group_list_key(const ::ge::TpcLaunchParams& m) noexcept {
    ::banz::core::CardAttnListKey k{};
    if (m.tensors.size() < 11u || m.srfs.size() < 3u) return k;
    k.list_va          = tpc_tensor_va(m.tensors[5]);
    k.seq_meta_va      = tpc_tensor_va(m.tensors[4]);
    k.block_table_va   = tpc_tensor_va(m.tensors[3]);
    k.row_slots_va     = tpc_tensor_va(m.tensors[10]);
    k.window           = m.srfs[2];
    k.ring_rows        = m.tensors[9].dim_1_size;
    k.ring_slots       = m.tensors[9].dim_3_size;
    k.block_tokens     = latent_block_rows(m.tensors[1].dim_0_size, m.tensors[1].dim_1_size);
    k.num_cache_blocks = m.tensors[1].dim_3_size;
    k.list_width       = m.tensors[5].dim_0_size;
    return k;
}

// Key lists once a KV group (BANZ_ATTN_GROUP_KEYS): the core plan over the layers' spec facts and bound launches.
inline ::banz::core::KvGroupPlan dd_kv_group_plan(const std::vector<DirectDecodePagedAttnLayer>& layers) {
    std::vector<::banz::core::KvGroupSpecFacts> facts;
    std::vector<::banz::core::CardAttnListKey>  keys;
    facts.reserve(layers.size());
    keys.reserve(layers.size());
    for (const DirectDecodePagedAttnLayer& pa : layers) {
        facts.push_back(pa.group);
        keys.push_back(dd_kv_group_list_key(pa.mla_attn));
    }
    return ::banz::core::kv_group_plan(facts, keys);
}

// The bound sink launch with the pool and window ring as patched addresses, where they are this layer's own.
inline ::ge::TpcLaunchParams patched_sink_launch(const DirectDecodeLayerWeights& lw, ::ge::TpcLaunchParams m) {
    if (m.tensors.size() < 10u) return m;
    const auto patch = [&m](size_t i, uint64_t own_va, EcbPatchTag tag) {
        if (own_va == 0ULL || tpc_tensor_va(m.tensors[i]) != own_va) return;
        dd_set_tensor_va(m.tensors[i], make_ecb_sentinel_va(tag));
    };
    patch(1u, lw.comp_kv_base_va, EcbPatchTag::kCompKvAddr);
    patch(9u, lw.win_kv_base_va, EcbPatchTag::kWinKvAddr);
    return m;
}

// What the batched matrix attention hands back to the engine.
struct MmeAttnOut {
    std::vector<DdMmeAttnPatchSite>* patch_sites    = nullptr;
    bool*                            used           = nullptr;
    bool*                            ondev_keylist  = nullptr;
    bool*                            used_short_mla = nullptr;
    // Optional per-step host-list short-MLA input (VA-checked against patched sink launch). Never pass for kept chains.
    DdShortMlaStep*                  short_mla      = nullptr;
};

// The on-card key list launch of this layer; false when the host makes the list or the layer reads its group's.
inline bool mme_attn_keylist(const LayerRows& a, const DdMmeAttnPlan& plan, const ::ge::TpcLaunchParams& mla, uint32_t after,
                             ::ge::ChainOpSpec& op) {
    const auto own = [](uint64_t planned, uint64_t shared) { return planned != 0ULL ? planned : shared; };
    const uint32_t mode = plan.shape.keys_per_row <= kDdMmeAttnShortKeys ? kDdKvKeylistModeDense : kDdKvKeylistModeSparse;
    DdKvKeylistParams p{};
    return a.kb.dd_kv_keylist.valid() &&
           DdKvKeylistParams::from_paged_attn(
               mla, a.kb.dd_kv_keylist, latent_block_rows(mla.tensors[1].dim_0_size, mla.tensors[1].dim_1_size), a.rows,
               plan.shape.keys_per_row, mode, own(plan.gather_pb_va, a.ws.dd_mme_attn_pb_va), own(plan.gather_sl_va, a.ws.dd_mme_attn_sl_va),
               own(plan.mask_va, a.ws.dd_mme_attn_mask_va), after, plan.keylist_slot(), p) &&
           build_dd_kv_keylist_tpc_op(p, op);
}

// Batched MME paged attention (batched matrix attention, rows >= 24). `after`: the window ring write on a chain that
// holds it (the key list must not read the ring before), 0 on a split layer. False: not planned for this shape.
inline bool mme_attn_rows(StepRows& r, const LayerRows& a, uint32_t layer_id, const DirectDecodePagedAttnLayer& pa,
                          const DdMmeAttnPlan& plan, uint32_t after, const MmeAttnOut& out) {
    const ::ge::TpcLaunchParams mla = patched_sink_launch(a.lw, pa.mla_attn);
    // A KV group's layer past its first reads the lists the first one made this step (BANZ_ATTN_GROUP_KEYS).
    const bool        reads_group = a.kb.dd_kv_keylist.valid() && ::banz::core::kv_group_reads_list(plan.keylist_source, layer_id);
    ::ge::ChainOpSpec list{};
    const bool        listed = !reads_group && mme_attn_keylist(a, plan, mla, after, list);
    const bool        split  = pa.split_for_idx;
    const auto        slots  = listed        ? DdMmeAttnChainSlots::paged_with_keylist(split, plan.tpc_slot_end)
                               : reads_group ? DdMmeAttnChainSlots::paged_reading_group(split, plan.tpc_slot_end, after)
                                             : DdMmeAttnChainSlots::paged(split, plan.tpc_slot_end);
    if (out.used_short_mla != nullptr) *out.used_short_mla = false;
    DdShortMlaStep* live = (!reads_group && !listed && out.short_mla != nullptr && dd_short_mla_enabled())
                               ? out.short_mla
                               : nullptr;
    DdMmeAttnChain chain{};
    if (!DdBatchedMmeAttn::emit_batched_mme_attn(plan, mla, a.S.q_all, a.S.mla_pv, slots, chain, nullptr, live)) {
        return false;
    }
    if (live != nullptr && out.used_short_mla != nullptr) {
        *out.used_short_mla = dd_short_mla_chain_selected(plan, chain);
    }
    auto& ops = r.ops();
    if (listed) ops.push_back(std::move(list));
    const uint32_t first = static_cast<uint32_t>(ops.size());
    for (::ge::ChainOpSpec& op : chain.ops) ops.push_back(std::move(op));
    if (out.patch_sites != nullptr) {
        for (DdMmeAttnPatchSite& site : chain.patch_sites) site.op_index += first;
        *out.patch_sites = std::move(chain.patch_sites);
    }
    if (out.used != nullptr) *out.used = true;
    if (out.ondev_keylist != nullptr) *out.ondev_keylist = listed || reads_group;
    return true;
}

// `kv_prep_fused_bf16` Mode 3 (FP8 `o_a`) or Mode 1 (BF16 `o_a`): inverse RoPE [+ grouped FP8 codes].
inline uint32_t out_prep_row(StepRows& r, const LayerRows& a, bool oa_fp8, uint64_t rope_va, uint32_t after) {
    const auto&    d = a.d;
    const auto&    S = a.S;
    const uint32_t R = a.rows, G = d.o_local_groups, per = std::max(1u, d.num_local_heads / G), pairs = R * G;
    RowGrid        g{{per, R, G}, {per, 1u, 1u}};
    if (pairs > kDirectDecodeDefaultTpcCores) {
        g.box[1] = dd_ceil_div(R, std::max(1u, kDirectDecodeDefaultTpcCores / G));
    } else if (a.cfg.disjoint_tpc_cores && !oa_fp8 && pairs < kDirectDecodeDefaultTpcCores && per > 1u) {
        // Mode 1 (BF16 inverse RoPE) has zero cross-head reductions: split heads across 24 TPCs (0-ULP exact).
        g.box[0] = dd_ceil_div(per, std::max(1u, std::min(per, kDirectDecodeDefaultTpcCores / std::max(1u, pairs))));
    }
    const auto pv = rw::bf16(S.mla_pv, d.head_dim, per, G, R);
    return r.tpc(a.kb.kv_prep_fused_bf16,
                 {pv, oa_fp8 ? rw::fp32.step(S.o_row_scale, R, G, dd_align_up_64(R)) : rw::bf16(S.mla_pv, d.head_dim, 1u),
                  rw::i32(a.ws.rope_pos_va, R), rw::fp32(rope_va, 128u, d.max_rope_seq),
                  oa_fp8 ? rw::fp8(S.o_g_fp8[0], d.head_dim, per, G, R) : pv},
                 {oa_fp8 ? 3u : 1u, 0u, 1u /*inverse*/, d.rope_dim}, g, after,
                 a.at(kAttnT4_OutPrep, oa_fp8 ? a.band(6, -1, -1) : -1));
}

// Builds live multi-slot paged/sparse Attention chain(s) for layer `layer_id` embedding the
// proven `mla_dsa_attn_decode_sink_bf16` kernel (>= 24 WGs on b=6!) + `kv_prep_fused_bf16`
// directly into the unbroken hardware-SOB chain. On index-source layers (`pa.split_for_idx == true`),
// splits cleanly into `out_pre_ops` (up to `q_all` + `attn_in` + `qr_fp8`) and `out_post_ops` (attention to send)
// so `kv_source_layer_fn(li)` runs `csa_*` + `idx_*` + `idx_allreduce` before sparse attention reads `mask`.
inline void build_paged_attn_chain_ops(uint32_t layer_id,
                                       uint32_t rows,
                                       const Dims& d,
                                       const ChainSwitches& cfg,
                                       const DirectDecodeAttnSramLayout& S,
                                       const DirectDecodeKernelBank& kb,
                                       const DirectDecodeMmeBank& mb,
                                       const DirectDecodeLayerWeights& lw,
                                       const DirectDecodeWorkspaceVas& ws,
                                       const DirectDecodePagedAttnLayer& pa,
                                       uint64_t comm_rx_va,
                                       uint64_t /*comm_tx_va: the send row's address is patched*/,
                                       std::vector<::ge::ChainOpSpec>& out_pre_ops,
                                       std::vector<::ge::ChainOpSpec>& out_post_ops,
                                       const DdMmeAttnPlan* mme_attn_plan = nullptr,
                                       std::vector<DdMmeAttnPatchSite>* out_mme_patch_sites = nullptr,
                                       bool* out_used_mme_attn = nullptr,
                                       bool* out_used_ondev_keylist = nullptr,
                                       DdShortMlaStep* short_mla = nullptr,
                                       bool* out_used_short_mla = nullptr) {
    const bool split = pa.split_for_idx;
    out_pre_ops.clear();
    out_post_ops.clear();
    out_pre_ops.reserve(16u);
    if (split) out_post_ops.reserve(10u);
    if (out_mme_patch_sites != nullptr) out_mme_patch_sites->clear();
    if (out_used_mme_attn != nullptr) *out_used_mme_attn = false;
    if (out_used_ondev_keylist != nullptr) *out_used_ondev_keylist = false;
    if (out_used_short_mla != nullptr) *out_used_short_mla = false;
    StepRows        pre(out_pre_ops), behind(out_post_ops);
    StepRows&       post = split ? behind : pre;
    const LayerRows a{rows, d, cfg, S, kb, mb, lw, ws};
    const uint64_t  rope_va = attn_rope_tab(a, layer_id);
    const bool      oa_fp8  = lw.o_a_is_fp8 && DirectDecodeMmeBank::tmpl_ready(mb.o_a);
    StageHead       h       = attn_head(a, layer_id, comm_rx_va, (split && pa.attn_in_va != 0ULL) ? pa.attn_in_va : S.x_norm);
    h.split = h.form.inline_hc && !h.form.fold_stage;
    if (h.split) h.in.pre = ws.attn_hc_pre_va;
    StageReady s   = stage_head_rows(pre, a, h);
    uint32_t   mix = h.split ? attn_mix_row(pre, a, s.state) : 0u;
    stage_collapse_rows(pre, a, h, s);
    const QueryReady q = attn_query_rows(pre, a, attn_ring(a, rope_va), s, h.form.fold_stage, 0u, split ? kRowQuiet : kAttnT2_GlueM1);

    uint32_t attn = ::banz::core::chain::tpc_sob_bit(kAttnT3_Attn);
    if (mme_attn_plan == nullptr || !mme_attn_rows(post, a, layer_id, pa, *mme_attn_plan, split ? 0u : q.kv,
                                                   {out_mme_patch_sites, out_used_mme_attn, out_used_ondev_keylist,
                                                    out_used_short_mla, short_mla})) {
        ::ge::TpcLaunchParams mla = pa.mla_attn;  // the proven paged launch: `S.q_all` to `S.mla_pv`
        dd_set_tensor_va(mla.tensors[0], S.q_all);
        dd_set_tensor_va(mla.tensors[6], S.mla_pv);
        attn = post.launch(std::move(mla), q.q, {kAttnT3_Attn});
    }
    const uint32_t out = attn_out_rows(post, a, oa_fp8, out_prep_row(post, a, oa_fp8, rope_va, attn));
    attn_send_rows(post, a, h.form.inline_hc, out, split ? 0u : mix | q.mix, kAttnT8_Sink);
}

} // namespace launches

} // namespace banz::core::direct
