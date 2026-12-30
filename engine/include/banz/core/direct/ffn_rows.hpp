// SPDX-License-Identifier: Apache-2.0
#pragma once
// The FFN stage of a direct decode layer as rows: head, router, shared expert, the routed experts' chains (counted by the
// host or picked on the card) and the epilogue.

#include "banz/core/chain/rmw_moe_ops.hpp"
#include "banz/core/direct/attn_rows.hpp"
#include "banz/core/experts/few_rows_chain.hpp"

namespace banz::core::direct {

namespace launches {

// Appends the zero-copy strided alias tensors of one route tier: `exp_meta` writes `[0, t] = local_eid` at
// stride `cap + 1`, then `slot_tok` at `meta_va + 4` overwrites `[1..cap, t]` with token IDs + `-1` tail,
// producing the exact `[cap + 1, T]` table `rmw_2op_f8` consumes, plus `slot_w` `[cap, T]`.
inline void append_route_tier_tensors(std::vector<::ge::BlockTpcTensor>& t,
                                      uint64_t meta_va,
                                      uint64_t weight_va,
                                      uint32_t cap,
                                      uint32_t tiles) {
    t.push_back(tpc_tensor_2d_strided(meta_va, ::ge::kTpcDtInt32, 3u, tiles, cap + 1u));
    t.push_back(tpc_tensor_2d_strided(meta_va + 4ULL, ::ge::kTpcDtInt32, cap, tiles, cap + 1u));
    t.push_back(tpc_tensor_2d(weight_va, ::ge::kTpcDtFp32, cap, tiles));
}

// `shared_mid_f8` (5T, 4 SRF): the gated product and its FP8 codes. `x_scale`, `hs`: row scale in and out.
inline uint32_t shared_mid_row(StepRows& r, const auto& a, uint64_t x_scale, uint64_t hs, uint32_t inter, uint32_t after,
                               const RowPlace& at) {
    return r.tpc(a.kb.shared_mid_f8,
                 {rw::bf16(a.S.se_gu_raw, 2u * inter, a.rows), rw::fp32(x_scale, a.rows), rw::fp32(a.lw.shared_up_s_va, 2u * inter),
                  rw::fp8(a.S.se_hq, inter, a.rows), rw::fp32(hs, a.rows)},
                 {a.d.swiglu_limit, a.rows, inter, 0u}, RowGrid::over(a.rows), after, at);
}

// The replicated shared expert of one layer: `shared_up` FP8 MME -> `shared_mid_f8` -> `shared_down`
// FP8 MME into HBM `ws.se_out_hbm_va` (+ `ws.se_hs_hbm_va`), which the Mode 2 epilogue rescales and adds.
// This is its mid (TPC) and down (MME). Emitted late on rank 0 so `shared_mid` never fences
// `router_f32` / `pack_qman` in the per-core TPC queue while `shared_up` runs on MME.
inline void append_shared_tail_ops(std::vector<::ge::ChainOpSpec>& ops,
                                   uint32_t rows,
                                   const Dims& d,
                                   const DirectDecodeAttnSramLayout& S,
                                   const DirectDecodeKernelBank& kb,
                                   const DirectDecodeMmeBank& mb,
                                   const DirectDecodeLayerWeights& lw,
                                   const DirectDecodeWorkspaceVas& ws,
                                   int32_t m_shared_up,
                                   int32_t t_swiglu,
                                   int32_t m_shared_down,
                                   int32_t swiglu_start_tpc = -1) {
    StepRows        r(ops);
    const LayerRows a{rows, d, {}, S, kb, mb, lw, ws};
    const uint32_t  mid = shared_mid_row(r, a, ws.ffn_x_scale_va, ws.se_hs_hbm_va, d.shared_inter,
                                         ::banz::core::chain::SlotRing::mme_bit(m_shared_up), {t_swiglu, swiglu_start_tpc});
    r.mme(mb.shared_down, S.se_hq, lw.shared_down_w_va, ws.se_out_hbm_va, mid, m_shared_down);
}

// Builds ONE unbroken `ffn_prep` `ChainOpSpec` DAG for layer `li` (9-11 ops, 0 host breaks).
// `route_rmw_i32` runs on TPC0 immediately after `router_f32`, packing
// ascending-sorted local expert assignments via zero-copy strided aliasing directly into
// `rmw_meta` `[cap+1, 96]` + `rmw_w` `[cap, 96]` and publishing the tile counts to `dev_route_meta_va`
// while `shared_down` MME +
// `mhc_sinkhorn_f32` run asynchronously. `two_tier_route` binds the cap=8 tables as tier A and the
// cap=32 tables as tier B: experts routed <= 8 rows stay on M=8 tiles and only hot experts pay M=32.
struct FfnStageOptions {
    bool     two_tier_route         = false; // cap=8 tier A + cap=32 tier B route tables
    bool     with_shared_expert     = true;  // false on a rank whose epilogue drops the shared expert
    bool     defer_shared_tail      = false; // true: caller emits shared_mid + shared_down later (after W13)
    bool     emit_route             = true;  // false: the inline Vector-MoE or TP4 Ping-Pong plans on card
    bool     emit_sinkhorn          = true;  // false: fused reduce+sinkhorn runs Sinkhorn at FFN epilogue
    bool     want_fp8_codes         = false; // true: always emit ffn_x_fp8 + ffn_x_scale even when shared/route off
    uint64_t x_q32_va               = 0ULL;  // Nonzero: also write the BF16 act_quant rows (`ffn_in_q8`) there
};

// SOB slots of the FFN stage chain (TPC 0..5, MME 0..3); the inline Vector-MoE takes TPC 6..8 behind them.
inline constexpr int32_t kFfnT0_Norm     = 0;
inline constexpr int32_t kFfnT1_Swiglu   = 1;
inline constexpr int32_t kFfnT2_Topk     = 2;
inline constexpr int32_t kFfnT3_PostMs   = 3;
inline constexpr int32_t kFfnT4_Sink     = 4;
inline constexpr int32_t kFfnT5_NormQ    = 5;
inline constexpr int32_t kFfnM0_Router   = 0;
inline constexpr int32_t kFfnM1_SharedUp = 1;
inline constexpr int32_t kFfnM2_HcProj   = 2;
inline constexpr int32_t kFfnM3_SharedDn = 3;

// One route set of a layer: `route_rmw_i32` (8T, or 11T with the cap=32 tier B tables; 6 SRF) packs
// the set's routed rows into the set's tile tables and publishes its tile counts. A tile never clamps: rows over
// its cap split across more tiles.
//   EP4: one set, the rank's strided experts (`ROUTE_FLAG_STRIDED_EP`, `e = world * l + rank`).
//   TP4-sharded: the rank holds every expert and the kernel takes at most 128 a launch, so set g is the experts
//     `[g * 96, (g + 1) * 96)`: the kernel's contiguous mapping with `rank = g`, `world = sets`. Every rank plans
//     the same sets, so each rank's partial covers each routed (token, expert) once and the FFN AllReduce sums the
//     ranks' 576 wide slices of it.
inline uint32_t route_set_row(StepRows& r, const LayerRows& a, uint32_t rank, uint32_t set, const FfnStageOptions& o,
                              uint32_t after, int32_t start) {
    const auto&    d       = a.d;
    const auto&    ws      = a.ws;
    const uint32_t sets    = d.route_sets(), e_local = std::max(1u, a.lw.local_n_experts / sets);
    const uint64_t counts  = ws.set_route_counts_va(set);
    std::vector<::ge::BlockTpcTensor> t = {rw::i32(ws.topk_idx_va, d.topk, a.rows), rw::fp32(ws.topk_w_va, d.topk, a.rows),
                                           rw::i32(ws.rope_pos_va, a.rows)};
    append_route_tier_tensors(t, ws.set_meta_cap8_va(set), ws.set_w_cap8_va(set), kDirectDecodeCapSmall, e_local);
    // Two tiers publish {n_cap8, n_cap32, ROUTE_ABI_TWO_TIER}; a single tier keeps its proven 1 + 2 words.
    t.push_back(rw::i32(counts, o.two_tier_route ? 3u : 1u));
    t.push_back(rw::i32(counts, o.two_tier_route ? 3u : 2u));
    if (o.two_tier_route) {
        append_route_tier_tensors(t, ws.set_meta_cap32_va(set), ws.set_w_cap32_va(set), kDirectDecodeCapLarge,
                                  kDirectDecodeMaxM32Slots);
    }
    const uint32_t flags = 1u /*ROUTE_FLAG_CHECK_POS*/ | (d.moe_tp_sharded ? 0u : 2u /*ROUTE_FLAG_STRIDED_EP*/) |
                           4u /*ROUTE_FLAG_LAYOUT_2D*/ | (o.two_tier_route ? kDirectDecodeRouteFlagTwoTier : 0u);
    return r.tpc(a.kb.route_rmw_i32, std::move(t),
                 {a.rows, d.topk, e_local, d.moe_tp_sharded ? set : rank, d.moe_tp_sharded ? sets : d.world_size, flags},
                 RowGrid::over(1u), after, {kRowQuiet, std::max(0, start)});
}

// Whether the FFN stage can also write the BF16 act_quant rows: the collapse kernel must be loaded, and a rank
// that still needs the FP8 codes (its shared expert reads them) must have the row scale as their plane 1.
inline bool ffn_stage_supports_q32(const DirectDecodeKernelBank& kb, const DirectDecodeWorkspaceVas& ws,
                                   const Dims& d, uint32_t rows, bool with_shared_expert) noexcept {
    if (!kb.hc_norm_q32.valid() || (d.hidden_size % 128u) != 0u) return false;
    return !with_shared_expert || fp8_scale_planes_ok(ws.ffn_x_fp8_va, ws.ffn_x_scale_va, d.hidden_size, rows);
}

// `router_f32` (6T, 5 SRF): the router's logits to the top experts and their weights.
// `image_va` stands in when the step has no image flags. With `router_prune` on, the fused router (6T, 7 SRF) in the same
// launch: the picks it drops never reach the route behind it, and no launch or wait is added.
inline uint32_t router_row(StepRows& r, const auto& a, uint64_t image_va, uint32_t after, const RowPlace& at) {
    const auto&    d  = a.d;
    const auto&    lw = a.lw;
    const uint32_t E  = d.num_routed_experts, R = a.rows;
    const uint64_t bias_vl = lw.gate_bias_vl_va != 0ULL ? lw.gate_bias_vl_va : lw.gate_bias_va;
    ::banz::core::chain::RowWords srfs{d.topk, 1.0f / d.gate_temp, d.route_scale, bias_vl != lw.gate_bias_va, 1u /*renorm*/};
    if (const RouterTailPrune& prune = a.kb.router_prune; prune.on()) {
        srfs.words.insert(srfs.words.end(), {::banz::core::scalar::f32_bits(prune.cumprob), prune.min_topk});
    }
    return r.tpc(a.kb.router_f32,
                 {rw::fp32(a.S.router_logits, E, R), rw::fp32(lw.gate_bias_va, E), rw::fp32(bias_vl, E),
                  rw::i32(a.ws.is_image_va != 0ULL ? a.ws.is_image_va : image_va, R), rw::i32(a.ws.topk_idx_va, d.topk, R),
                  rw::fp32(a.ws.topk_w_va, d.topk, R)},
                 std::move(srfs), RowGrid::over(R), after, at);
}

// The head of the FFN stage. Its collapse reads this block's attention Sinkhorn pre (`ws.attn_hc_pre_va`), the pairing
// the StepExecutor routes as `attn_pre`. The collapse runs as its own launch behind the scatter whenever the Sinkhorn is
// inline or the collapse kernel has to write the act_quant rows (unless folded into hc_stage_q32).
inline StageHead ffn_head(const LayerRows& a, uint64_t comm_rx_va, const FfnStageOptions& o) noexcept {
    const auto& ws = a.ws;
    const auto& lw = a.lw;
    StageHead   h{};
    h.form          = stage_form(a, lw.hc_ffn_fn_va, lw.hc_ffn_scale_va, lw.hc_ffn_base_va, ws.ffn_x_fp8_va, ws.ffn_x_scale_va);
    h.form.fold_q32 = h.form.fold_q32 || o.x_q32_va != 0ULL;
    h.split         = !h.form.fold_stage && (h.form.inline_hc || o.x_q32_va != 0ULL);
    h.in            = {comm_rx_va, ws.attn_hc_post_va, ws.attn_hc_comb_va, ws.attn_hc_pre_va, lw.ffn_norm_va, a.S.x_norm,
                       ws.ffn_x_fp8_va, ws.ffn_x_scale_va, o.x_q32_va};
    h.collapse      = h.in;
    if (h.split) h.in.pre = ws.pre_mix_va;
    // The FP8 codes of `ffn_in`: read by the shared expert, RMW-MoE gathers, and TP4 Ping-Pong pack_qman.
    if (h.form.fold_q32 && !(o.with_shared_expert || o.emit_route || o.want_fp8_codes)) h.collapse.fp8 = h.collapse.scale = 0ULL;
    h.t_norm = kFfnT0_Norm, h.t_scatter = kFfnT3_PostMs, h.t_quant = kFfnT5_NormQ;
    return h;
}

// The FFN stage up to its routes: head, router, shared expert, the FFN Sinkhorn (`pre_mix_va` is the pre handed to the
// next block's attention collapse and to `final_norm`; it overlaps the shared expert), and one route launch a set, which
// stay the chain's last TPC ops. Small branches sit on engines of their own with disjoint_tpc_cores:
//   rows <= 6: head [0..5], shared_mid [6..11], router [12..17], Sinkhorn [18], routes [19..22]
//   rows == 8: head [0..7], shared_mid [8..15], router [16..23], Sinkhorn [0],  routes [1..4]
//   rows ==12: shared_mid [12..23], router [0..11], more than one route set [18..21]
inline std::vector<::ge::ChainOpSpec> build_ffn_stage_ops(uint32_t rows,
                                                          uint32_t rank,
                                                          const Dims& d,
                                                          const ChainSwitches& cfg,
                                                          const DirectDecodeAttnSramLayout& S,
                                                          const DirectDecodeKernelBank& kb,
                                                          const DirectDecodeMmeBank& mb,
                                                          const DirectDecodeLayerWeights& lw,
                                                          const DirectDecodeWorkspaceVas& ws,
                                                          uint64_t comm_rx_va,
                                                          const FfnStageOptions& o) {
    std::vector<::ge::ChainOpSpec> ops;
    ops.reserve(14u);
    StepRows        r(ops);
    const LayerRows a{rows, d, cfg, S, kb, mb, lw, ws};
    const auto      mix_row = [&](uint32_t after) {
        return r.mme(mb.hc_proj_bf16, lw.hc_ffn_fn_va, ws.x_res_va, ws.hc_raw_mixes_va, after, kFfnM2_HcProj);
    };
    const StageHead h   = ffn_head(a, comm_rx_va, o);
    StageReady      s   = stage_head_rows(r, a, h);
    uint32_t        mix = h.split && h.form.inline_hc ? mix_row(s.state) : 0u;
    stage_collapse_rows(r, a, h, s);

    const uint32_t scores = r.mme(mb.router_bf16, S.x_norm, lw.gate_weight_va, S.router_logits, s.norm, kFfnM0_Router);
    if (h.form.fold_stage) mix = mix_row(s.state);
    if (o.with_shared_expert) {
        r.mme(mb.shared_up, ws.ffn_x_fp8_va, lw.shared_up_w_va, S.se_gu_raw, s.codes, kFfnM1_SharedUp);
        if (!o.defer_shared_tail) {
            append_shared_tail_ops(ops, rows, d, S, kb, mb, lw, ws, kFfnM1_SharedUp, kFfnT1_Swiglu, kFfnM3_SharedDn,
                                   cfg.disjoint_tpc_cores ? a.band(6, 8, 12) : -1);
        }
    }
    router_row(r, a, ws.rope_pos_va, scores, a.at(kFfnT2_Topk, a.band(12, 16, 0), kSkipD));
    if (h.form.inline_hc && o.emit_sinkhorn) {
        sinkhorn_row(r, a, {lw.hc_ffn_scale_va, lw.hc_ffn_base_va, ws.pre_mix_va, ws.ffn_hc_post_va, ws.ffn_hc_comb_va}, mix,
                     a.at(kFfnT4_Sink, a.band(18, 0, -1), kSkipD));
    }
    for (uint32_t set = 0u; o.emit_route && set < d.route_sets(); ++set) {
        const int32_t first = rows <= 6u ? 19 : rows <= 8u ? 1 : d.route_sets() > 1u ? 18 : -1;
        route_set_row(r, a, rank, set, o, ::banz::core::chain::tpc_sob_bit(kFfnT2_Topk),
                      cfg.disjoint_tpc_cores && first >= 0 ? first + static_cast<int32_t>(set & 3u) : -1);
    }
    return ops;
}

// The `ffn_prep` chain of layer `layer_id`: the FFN stage with its route op (see `build_ffn_stage_ops`).
// `with_shared_expert == false` drops the three shared expert ops on a rank that never adds them.
inline std::vector<::ge::ChainOpSpec> build_ffn_prep_chain_ops(uint32_t layer_id,
                                                               uint32_t rows,
                                                               uint32_t rank,
                                                               const Dims& d,
                                                               const ChainSwitches& cfg,
                                                               const DirectDecodeAttnSramLayout& S,
                                                               const DirectDecodeKernelBank& kb,
                                                               const DirectDecodeMmeBank& mb,
                                                               const DirectDecodeLayerWeights& lw,
                                                               const DirectDecodeWorkspaceVas& ws,
                                                               uint64_t comm_rx_va,
                                                               bool two_tier_route = false,
                                                               bool with_shared_expert = true) {
    (void)layer_id;
    FfnStageOptions o{};
    o.two_tier_route         = two_tier_route;
    o.with_shared_expert     = with_shared_expert;
    return build_ffn_stage_ops(rows, rank, d, cfg, S, kb, mb, lw, ws, comm_rx_va, o);
}

// The addresses of an RMW MoE job that a layer patch fills in: `va(Tag)` is the sentinel of a patch tag.
template <typename Tag, typename Va>
void set_rmw_sentinels(const Va& va, Tag dst, ::banz::core::chain::RmwMoeJob& j) {
    j.w13.pk_va       = va(Tag::kFp4Pk13Addr);
    j.w13.st_va       = va(Tag::kFp4St13Addr);
    j.cc13_va         = va(Tag::kFp4Cc13Addr);
    j.cs13_va         = va(Tag::kFp4Cs13Addr);
    j.w2.pk_va        = va(Tag::kFp4Pk2Addr);
    j.w2.st_va        = va(Tag::kFp4St2Addr);
    j.cc2_va          = va(Tag::kFp4Cc2Addr);
    j.cs2_va          = va(Tag::kFp4Cs2Addr);
    j.shared_scale_va = va(Tag::kSharedDownScaleAddr);
    j.meta_va         = va(Tag::kRmwMetaAddr);
    j.weight_va       = va(Tag::kRmwWeightAddr);
    j.dst_va          = va(dst);
}

// The workspace rows of an RMW MoE job.
template <typename Workspace>
void set_rmw_rows(const Workspace& ws, ::banz::core::chain::RmwMoeJob& j) noexcept {
    j.x_va                = ws.ffn_x_fp8_va;
    j.x_scale_va          = ws.ffn_x_scale_va;
    j.shared_out_va       = ws.se_out_hbm_va;
    j.shared_row_scale_va = ws.se_hs_hbm_va;
    j.acc_va              = ws.comm_acc_f32_va;
}

inline uint64_t rmw_expert_va(uint32_t rel_slot, ::banz::core::chain::ExpertTable t) {
    return make_per_expert_sentinel_va(rel_slot, static_cast<PerExpertFp4Kind>(t));
}

// Builds ONE pre-compiled exact-`k_exp` 45 MiB 4-Slot SRAM RMW-MoE `ChainOpSpec` DAG using the
// single-ISA `rmw_2op_f8` kernel (15 tensors, 7 SRFs, Modes 0/1/2), 0 I-cache
// switches, 0 host breaks, and sentinel VAs stamped for < 10 us per-layer Host-ECB patching!
inline std::vector<::ge::ChainOpSpec> build_rmw_moe_chain_ops(uint32_t k_exp,
                                                              uint32_t cap,
                                                              uint32_t total_slots,
                                                              uint32_t start_slot,
                                                              uint32_t rows,
                                                              bool emit_final_bf16,
                                                              bool use_3op,
                                                              const Dims& d,
                                                              const DirectDecodeRmwSramLayout& S,
                                                              const DirectDecodeKernelBank& kb,
                                                              const ::ge::MmeDescriptorTemplate* w13_tmpl,
                                                              const ::ge::MmeDescriptorTemplate* w2_tmpl,
                                                              const DirectDecodeWorkspaceVas& ws,
                                                              uint32_t fp4_w13_stride = 0u,
                                                              uint32_t fp4_s13_stride = 0u,
                                                              uint32_t fp4_w2_stride = 0u,
                                                              uint32_t fp4_s2_stride = 0u,
                                                              bool per_expert_va_patch = false,
                                                              bool add_shared_in_epilogue = true) {
    (void)use_3op;
    const uint32_t H = d.hidden_size, I = d.rank_moe_inter();
    const auto     or_dense = [](uint32_t given, uint32_t dense) { return given > 0u ? given : dense; };
    ::banz::core::chain::RmwMoeJob j{};
    j.k_exp = k_exp, j.start_slot = start_slot, j.rows = rows, j.cap = cap, j.total_slots = total_slots;
    j.hidden = H, j.inter = I, j.experts = d.local_experts;  // The experts of one route set
    j.swiglu_limit  = d.swiglu_limit;
    j.tpc_cores     = kDirectDecodeDefaultTpcCores;
    j.epilogue      = emit_final_bf16;
    j.add_shared    = add_shared_in_epilogue;
    j.expert_va     = per_expert_va_patch ? &rmw_expert_va : nullptr;
    j.kernel        = dd_kernel_ref(kb.rmw_2op_f8);
    j.w13_tmpl      = w13_tmpl;
    j.w2_tmpl       = w2_tmpl;
    j.w13.pk_stride = or_dense(fp4_w13_stride, (H / 2u) * (2u * I));
    j.w13.st_stride = or_dense(fp4_s13_stride, (H / 32u) * (2u * I));
    j.w2.pk_stride  = or_dense(fp4_w2_stride, (I / 2u) * H);
    j.w2.st_stride  = or_dense(fp4_s2_stride, (I / 32u) * H);
    set_rmw_sentinels<EcbPatchTag>([](EcbPatchTag t) { return make_ecb_sentinel_va(t); }, EcbPatchTag::kFinDstAddr, j);
    j.idle_pk_va = j.w13.pk_va;
    j.idle_st_va = j.w13.st_va;
    set_rmw_rows(ws, j);
    ::banz::core::chain::take_rmw_tiles(S, j);
    return ::banz::core::chain::rmw_moe_ops(j);
}

// 1-op fallback chain when `n_used == 0` (no local routed experts picked on this rank):
// runs `rmw_2op_f8` Mode 2 with `sc_slot = -1`, adding rescaled `shared_down`
// (`ws.se_out_hbm_va`, Rank 0 only) directly to `comm_acc_f32`, storing BF16 directly to
// `comm_tx_hbm_va`, and zeroing `comm_acc_f32`!
// The Mode 2 epilogue alone (`sc_slot = -1`): `fin = bf16(comm_acc + rescaled shared_down)` on the rank that
// adds the shared expert, `fin = bf16(comm_acc)` elsewhere, then `comm_acc = 0`. `sh_cs_va` is the layer's
// `shared_down` column scale and `fin_va` the AllReduce send buffer (sentinels when the image is patched).
inline ::ge::ChainOpSpec make_shared_epilogue_op(uint32_t rows, const Dims& d, const DirectDecodeRmwSramLayout& S,
                                                 const DirectDecodeKernelBank& kb, const DirectDecodeWorkspaceVas& ws,
                                                 bool add_shared_in_epilogue, uint64_t sh_cs_va, uint64_t fin_va,
                                                 uint32_t wait_mask) {
    ::banz::core::chain::RmwMoeJob j{};
    j.rows = rows, j.cap = kDirectDecodeCapSmall, j.total_slots = kDirectDecodeMaxM8Slots;
    j.hidden = d.hidden_size, j.inter = d.rank_moe_inter(), j.experts = 1u;
    j.swiglu_limit = d.swiglu_limit;
    j.tpc_cores    = kDirectDecodeDefaultTpcCores;
    j.epilogue = j.epilogue_if_empty = true;
    j.add_shared   = add_shared_in_epilogue;
    j.kernel       = dd_kernel_ref(kb.rmw_2op_f8);
    j.cc2_va       = S.rmw_slot[2];  // No expert: the launch reads no weight
    j.cs2_va = j.shared_scale_va = sh_cs_va;
    j.meta_va      = ws.rmw_meta_cap8_va;
    j.weight_va    = ws.rmw_w_cap8_va;
    j.dst_va       = fin_va;
    set_rmw_rows(ws, j);
    ::banz::core::chain::take_rmw_tiles(S, j);
    ::ge::ChainOpSpec op = std::move(::banz::core::chain::rmw_moe_ops(j).front());
    op.wait_sob_mask     = wait_mask;
    return op;
}

inline std::vector<::ge::ChainOpSpec> build_zero_expert_send_ops(uint32_t rows,
                                                                 const Dims& d,
                                                                 const DirectDecodeRmwSramLayout& S,
                                                                 const DirectDecodeKernelBank& kb,
                                                                 const DirectDecodeWorkspaceVas& ws,
                                                                 bool add_shared_in_epilogue = true) {
    return {make_shared_epilogue_op(rows, d, S, kb, ws, add_shared_in_epilogue,
                                    make_ecb_sentinel_va(EcbPatchTag::kSharedDownScaleAddr),
                                    make_ecb_sentinel_va(EcbPatchTag::kFinDstAddr), 0u)};
}

// ============================================================================
// Inline on-card Vector-MoE for rows <= 16 (inline_vmoe)
// ============================================================================
//
// One chain per layer runs the whole FFN stage: the collapse, router and shared expert of `ffn_prep`, then
// `moe_active_plan_i32` compacts the routed picks on the card and `mxfp4_vmoe_f8` runs the
// up projections with SwiGLU (Mode 0) and the down projections (Mode 1) straight from the MXFP4 weights in
// HBM, and the Mode 2 epilogue sends the BF16 partial. The host reads no route and drains nothing between the
// stage's launches. Tensor and SRF order are the StepExecutor Vector-MoE's (`engine/include/banz/core/experts/few_rows_loop.hpp`:
// `make_active_plan_params`, `make_vmoe_mode0_params`, `make_vmoe_mode1_params`), weights stay MXFP4.

// The parts (which experts a rank holds, scratch, weight windows, the three rows) are the core's.
using namespace ::banz::core::experts::few_rows_chain;
using DirectDecodeVmoeLayerWeights = DdVmoeWindows;
using DirectDecodeVmoeBinding      = DdVmoeBinding<DirectDecodeKernelEntry>;

// Builds ONE unbroken FFN chain with the routed MoE inline: `[ffn stage without the route] -> active_plan ->
// vmoe Mode 0 -> vmoe Mode 1 -> Mode 2 epilogue`.
// Empty when the stage cannot hand the Vector-MoE its BF16 act_quant rows (`ffn_stage_supports_q32`, or a
// bucket layout built without the `ffn_x_q32` region).
inline std::vector<::ge::ChainOpSpec> build_ffn_vmoe_chain_ops(uint32_t rows,
                                                               uint32_t rank,
                                                               const Dims& d,
                                                               const ChainSwitches& cfg,
                                                               const DirectDecodeAttnSramLayout& S,
                                                               const DirectDecodeRmwSramLayout& rmw_sram,
                                                               const DirectDecodeKernelBank& kb,
                                                               const DirectDecodeMmeBank& mb,
                                                               const DirectDecodeLayerWeights& lw,
                                                               const DirectDecodeWorkspaceVas& ws,
                                                               const DirectDecodeVmoeBinding& b,
                                                               const DirectDecodeVmoeLayerWeights& vw,
                                                               uint64_t comm_rx_va,
                                                               uint64_t comm_tx_va,
                                                               bool with_shared_expert,
                                                               bool add_shared_in_epilogue,
                                                               uint32_t n_tpc) {
    if (S.ffn_x_q32 == 0ULL || !ffn_stage_supports_q32(kb, ws, d, rows, with_shared_expert)) return {};
    FfnStageOptions o{};
    o.with_shared_expert = with_shared_expert;
    o.emit_route         = false;
    o.x_q32_va           = S.ffn_x_q32;
    std::vector<::ge::ChainOpSpec> ops = build_ffn_stage_ops(rows, rank, d, cfg, S, kb, mb, lw, ws, comm_rx_va, o);

    const DdVmoeLayout&       lay = b.layout;
    const DdVmoeScratchLayout sl  = DdVmoeScratchLayout::compute(rows, d.topk, lay.n_local, lay.inter);
    const VmoeRows            v{b, vw, d, ws, sl, dd_vmoe_group_tensors(b.scratch_va, sl, lay.n_local, lay.inter), rows, n_tpc};
    StepRows                  r(ops);
    const uint32_t planned = vmoe_plan_row(r, v, rank, cfg.disjoint_tpc_cores, tpc_sob_bit(kFfnT2_Topk));
    const uint32_t up      = vmoe_up_row(r, v, S.ffn_x_q32, planned | tpc_sob_bit(kFfnT0_Norm));
    const uint32_t down    = vmoe_down_row(r, v, up);
    // The epilogue reads the shared expert's HBM rows on the rank that adds them: wait for `shared_down` too.
    const uint32_t wait_shared = (with_shared_expert && add_shared_in_epilogue) ? mme_sob_bit(kFfnM3_SharedDn) : 0u;
    ops.push_back(make_shared_epilogue_op(rows, d, rmw_sram, kb, ws, add_shared_in_epilogue, lw.shared_down_s_va,
                                          comm_tx_va, down | wait_shared));
    return ops;
}

// Base VAs of a route set's first expert in the layer's packed weights and channel tables (the layer's own for
// set 0, the only set of an EP4 pack). The RMW-MoE chains index a set's experts from these bases with one stride,
// so set g of a TP4-sharded pack reads the experts `[g * 96, (g + 1) * 96)` of the contiguous grid.
struct DdRouteSetBases {
    uint64_t pk13 = 0ULL, st13 = 0ULL, pk2 = 0ULL, st2 = 0ULL, cc13 = 0ULL, cs13 = 0ULL, cc2 = 0ULL, cs2 = 0ULL;
};

inline DdRouteSetBases dd_route_set_bases(const DirectDecodeLayerWeights& lw, const Dims& d,
                                          uint32_t set) noexcept {
    const uint64_t first = uint64_t(set) * d.local_experts;
    const uint64_t H = d.hidden_size, I = d.rank_moe_inter();
    DdRouteSetBases b{};
    b.pk13 = lw.fp4_pk13_va + first * (lw.fp4_w13_stride ? lw.fp4_w13_stride : (H / 2ULL) * (2ULL * I));
    b.st13 = lw.fp4_st13_va + first * (lw.fp4_s13_stride ? lw.fp4_s13_stride : (H / 32ULL) * (2ULL * I));
    b.pk2  = lw.fp4_pk2_va + first * (lw.fp4_w2_stride ? lw.fp4_w2_stride : (I / 2ULL) * H);
    b.st2  = lw.fp4_st2_va + first * (lw.fp4_s2_stride ? lw.fp4_s2_stride : (I / 32ULL) * H);
    b.cc13 = lw.fp4_cc13_va + first * 2ULL * I;                 // U8  [2 * I, E]
    b.cs13 = lw.fp4_cs13_va + first * 2ULL * I * sizeof(float); // F32 [2 * I, E]
    b.cc2  = lw.fp4_cc2_va + first * H;                         // U8  [H, E]
    b.cs2  = lw.fp4_cs2_va + first * H * sizeof(float);         // F32 [H, E]
    return b;
}

} // namespace launches

// The inline Vector-MoE's binding types are part of the engine's interface.
using launches::DdVmoeLayout;
using launches::DdVmoeLayoutKind;
using launches::DirectDecodeVmoeBinding;
using launches::DirectDecodeVmoeLayerWeights;

} // namespace banz::core::direct
