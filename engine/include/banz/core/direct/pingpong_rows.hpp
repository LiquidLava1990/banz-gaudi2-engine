// SPDX-License-Identifier: Apache-2.0
#pragma once
// The unbroken feed forward chain of a layer whose routed experts run in ping pong: the feed forward rows before them, the
// shared expert, the card's own filter and queue writer (pack), two banks in SRAM that the up and the down stages take in
// turn (banz/core/chain/pingpong_step.hpp) and one reduce to the sum's buffer. No host drain, no route read, no host patch.
//   - whole experts a card; both weight forms of a pack (w1 and w3 apart or side by side) with no extra card memory,
//   - an empty stage returns early and its matrix jobs are packets that do nothing,
//   - the queue's moving words stay in card memory (`recipe_base[1]`), checked by `ge::validate_dyn_hbm_qman_pair`.
// `S` is the model's shape: pingpong_plan.hpp's sizes, kWorld, kLocalExperts, kMinKSram, kNeeds (its gate in words),
// configured_ksram() and slim_on().
#include "banz/core/chain/pingpong_step.hpp"
#include "banz/core/direct/attn_rows.hpp"
#include "banz/core/direct/bank.hpp"
#include "banz/core/direct/dims.hpp"
#include "banz/core/direct/ffn_rows.hpp"
#include "banz/core/direct/pingpong_counts.hpp"
#include "banz/core/direct/step_request.hpp"
#include "banz/core/experts/holder_device.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

namespace banz::core::direct {

// Whether the chain runs with `k_sram` expert slots.
template <class S>
inline constexpr bool pingpong_valid_ksram(uint32_t k_sram) noexcept {
    return k_sram >= S::kMinKSram && k_sram <= S::kKSram && (k_sram & 1u) == 0u;
}

// The slots a switch's text asks for, `def` when it is unset, not a number or a count the chain does not run with.
template <class S>
inline uint32_t pingpong_ksram_from_text(const char* raw, uint32_t def) noexcept {
    if (raw == nullptr || raw[0] == '\0') return def;
    char*      end = nullptr;
    const auto val = std::strtoul(raw, &end, 10);
    if (end == raw || *end != '\0') return def;
    const uint32_t k = static_cast<uint32_t>(val);
    return pingpong_valid_ksram<S>(k) ? k : def;
}

// The same for the second, larger size a step past `primary` slots falls back to; 0: none.
template <class S>
inline uint32_t pingpong_fallback_ksram_from_text(const char* raw, uint32_t primary) noexcept {
    const uint32_t k = pingpong_ksram_from_text<S>(raw, 0u);
    return k > primary ? k : 0u;
}

// Even SwiGLU Wave A split (~2/3 of k_sram, capped to 24 TPCs and [4, k_sram - 2]):
//   k_sram = 36 -> Wave A 24 (0..23), Wave B 12 (24..35)
//   k_sram = 24 -> Wave A 16 (0..15), Wave B  8 (16..23)
//   k_sram = 20 -> Wave A 12 (0..11), Wave B  8 (12..19)
//   k_sram = 18 -> Wave A 12 (0..11), Wave B  6 (12..17)
//   k_sram = 16 -> Wave A 10 (0..9),  Wave B  6 (10..15)
//   k_sram = 14 -> Wave A 10 (0..9),  Wave B  4 (10..13)  (covers ~9 typical active experts in Wave A)
//   k_sram = 12 -> Wave A  8 (0..7),  Wave B  4 (8..11)
inline constexpr uint32_t pingpong_wave_a(uint32_t k_sram) noexcept {
    if (k_sram == 14u) return 10u;
    uint32_t wa = ((k_sram * 2u) / 3u) & ~1u;
    if (wa > 24u) wa = 24u;
    if (wa + 2u > k_sram) wa = (k_sram >= 4u) ? (k_sram - 2u) : 2u;
    if (wa < 4u && k_sram >= 6u) wa = 4u;
    return wa;
}

struct PingPongKernels {
    DirectDecodeKernelEntry pack_qman;          // (14T, 2 SRF)
    DirectDecodeKernelEntry deq_batched_f8;     // (5T, 2 SRF)
    DirectDecodeKernelEntry sram_swiglu_f8;     // (8T, 4 SRF)
    DirectDecodeKernelEntry mme_reduce_f8;      // (9T, 2 SRF)
    DirectDecodeKernelEntry reduce_sinkhorn_f8; // optional fused reduce + sinkhorn (16T, 7 SRF)
    DirectDecodeKernelEntry shared_mid_join;    // optional joined program's shared mid form for the deferred
                                                // shared tail (invalid: the bank's own shared_mid_f8)
    bool stage_counts = false;                  // the pack kernels are their stage counts builds
    bool copies       = false;                  // the pack is its build that reads second copies (BANZ_CORE_HOLDER_LIST)

    bool complete() const noexcept {
        return pack_qman.valid() && deq_batched_f8.valid() &&
               sram_swiglu_f8.valid() && mme_reduce_f8.valid();
    }
};

// The kernel bank the ping pong chain launches from: the decode bank, with its shared mid entry swapped for the joined
// program's form when there is one. The other chains keep the bank's own program.
inline DirectDecodeKernelBank pingpong_chain_bank(const DirectDecodeKernelBank& kb, const PingPongKernels& pk) {
    DirectDecodeKernelBank out = kb;
    if (pk.shared_mid_join.valid()) out.shared_mid_f8 = pk.shared_mid_join;
    return out;
}

template <class S>
struct PingPongStagePlan : ::banz::core::chain::PingPongPlan<S> {
    // `ep_strided = true` (default): the pack deals the experts by turns (`gid % world == rank, local_e = gid / world`).
    // `ep_strided = false`: in runs (`gid in [rank*n, (rank+1)*n), local_e = gid - rank*n`).
    // `k_sram_override == 0`: the shape's own (`S::configured_ksram`; even).
    // `slim_qman_override < 0`: the shape's own (`S::slim_on`).
    static bool build(const ::ge::MmeDescriptorTemplate& w13_tmpl,
                      const ::ge::MmeDescriptorTemplate& w2_tmpl,
                      const ::banz::core::chain::PingPongWorkspace<S>& ws,
                      const ::banz::core::chain::PingPongSram<S>& sram,
                      uint32_t rank,
                      PingPongStagePlan& out,
                      std::string* err = nullptr,
                      bool ep_strided = true,
                      uint32_t world_size = S::kWorld,
                      uint32_t k_sram_override = 0u,
                      int slim_qman_override = -1) {
        namespace cc = ::banz::core::chain;
        out = PingPongStagePlan{};
        if (!cc::pingpong_data_ok(ws, sram, err)) return false;
        if (world_size == 0u || rank >= world_size) {
            return cc::pingpong_refuse(S::name, "invalid rank/world_size", err);
        }
        const uint32_t k_sram = (k_sram_override == 0u) ? S::configured_ksram() : k_sram_override;
        if (!pingpong_valid_ksram<S>(k_sram)) {
            const std::string why = "k_sram must be an even integer in [" + std::to_string(S::kMinKSram) + ".." + std::to_string(S::kKSram) + "] (got " +
                                     std::to_string(k_sram) + ")";
            return cc::pingpong_refuse(S::name, why.c_str(), err);
        }
        const cc::PingPongForm form{k_sram, pingpong_wave_a(k_sram),
                                    slim_qman_override < 0 ? S::slim_on() : slim_qman_override != 0};
        const std::array<uint32_t, 6> own{k_sram, S::kLocalExperts, rank, world_size, ep_strided, 0u /*no launch triggers*/};
        std::copy(own.begin(), own.end(), out.cfg_u32.begin() + 132);
        out.cfg_u32[196u] = form.wave_a;
        return cc::build_pingpong_plan<S>(w13_tmpl, w2_tmpl, ws, sram, form, out, err);
    }
};

template <class S>
struct PingPongBinding {
    PingPongKernels      kernels{};
    ::banz::core::chain::PingPongWorkspace<S> ws{};
    ::banz::core::chain::PingPongSram<S>   sram{};
    PingPongStagePlan<S>     plan{};
    PingPongCounts          counts{};  // pingpong_counts.hpp; off: unused
    ::banz::core::experts::HolderDeviceCopies copies{};  // BANZ_CORE_HOLDER_LIST; off: unused

    bool valid(std::string* err = nullptr) const {
        if (!kernels.complete()) {
            if (err != nullptr) *err = std::string(S::name) + ": missing one or more compiled EP4 Ping-Pong TPC ELFs";
            return false;
        }
        if (kernels.copies != copies.on()) {
            if (err != nullptr) *err = std::string(S::name) + ": the pack kernel's build and the second copies' words do not go together";
            return false;
        }
        if (!::banz::core::chain::pingpong_data_ok(ws, sram, err)) return false;
        if (!plan.valid || !pingpong_valid_ksram<S>(plan.k_sram) ||
            plan.n_w13_stages != plan.k_sram || plan.n_w2_stages * S::kW2Batch != plan.k_sram ||
            plan.swiglu_wave_a + plan.swiglu_wave_b != plan.k_sram) {
            if (err != nullptr) *err = std::string(S::name) + ": QMAN stage plan not built or invalid k_sram";
            return false;
        }
        return true;
    }
};

// The binding one layer's chain reads: b itself with stage counts and second copies off. Else scratch filled from b:
// with counts on that layer's own config copy (its count slot, pingpong_counts.hpp; a layer past the slots reads the
// shared config and writes no rows), with copies on that layer's words.
template <class S>
inline const PingPongBinding<S>& pingpong_layer_binding(const PingPongBinding<S>& b, uint32_t layer, PingPongBinding<S>& scratch) {
    const bool counted = b.counts.on && layer < b.counts.layout.slots;
    if (!counted && !b.copies.on()) return b;
    scratch = b;
    if (counted) scratch.ws.cfg_u32_va = b.counts.cfg_copies_va + uint64_t(layer) * kPingPongCountCfgWords * sizeof(uint32_t);
    if (b.copies.on()) scratch.copies.words_va = b.copies.layer_words_va(layer);
    return scratch;
}

namespace launches {

// The pack's and the last stage's slots (banz/core/chain/pingpong_step.hpp), behind `build_ffn_stage_ops` (TPC 0..5, MME 0..3).
inline constexpr int32_t kPingPongPackSlot = ::banz::core::chain::kPingPongPack;
inline constexpr int32_t kPingPongDoneSlot     = ::banz::core::chain::kPingPongDone;

template <class S>
using PingPongRowsJob = ::banz::core::chain::PingPongJob<S, PingPongKernels>;

// Expert filter, dedup, activation gather and queue patch on the card.
template <class S>
inline void pingpong_pack_row(StepRows& r, const LayerRows& a, const PingPongRowsJob<S>& j, uint32_t norm_ready) {
    const auto&    d = a.d;
    const auto&    ws = a.ws;
    const uint32_t R = a.rows, H = d.hidden_size;
    const bool     use_act = j.ws.tok_active_va != 0ULL;
    const auto     x = rw::fp8(ws.ffn_x_fp8_va, H, R), scale = rw::fp32(ws.ffn_x_scale_va, R);
    r.tpc(j.k.pack_qman, j.pack_tensors({x, rw::i32(ws.topk_idx_va, d.topk, R), rw::fp32(ws.topk_w_va, d.topk, R), scale}),
          {0u /*l_off*/, use_act}, RowGrid::over(kDirectDecodeDefaultTpcCores), tpc_sob_bit(kFfnT2_Topk) | norm_ready,
          {kPingPongPackSlot});
}

// Rescaled reduce + shared expert, 4 slices a row, BF16 to `comm_tx_va`; no active expert leaves the shared rows
// (rank 0) or exact zeros. Flags: add the shared rows, rescale them, round each add to BF16, own mixes. The last stage's
// signal is behind every earlier stage and `shared_down` in the one in-order matrix queue. `fused`: with the Sinkhorn step.
template <class S>
inline void pingpong_reduce_row(StepRows& r, const LayerRows& a, const PingPongRowsJob<S>& j, bool fused, bool own_mix, bool add_shared,
                           uint64_t comm_tx_va) {
    const auto&    d = a.d;
    const auto&    lw = a.lw;
    const auto&    ws = a.ws;
    const uint32_t flags = add_shared ? 7u : 4u, done = mme_sob_bit(kPingPongDoneSlot);
    auto           t = j.reduce_tensors(comm_tx_va, ws.se_out_hbm_va, ws.se_hs_hbm_va, lw.shared_down_s_va);
    const RowGrid  grid = RowGrid::over(a.rows * 4u);
    if (!fused) {
        r.tpc(j.k.mme_reduce_f8, std::move(t), {2u, flags}, grid, done, {kRowQuiet});
        return;
    }
    const MixVas m{own_mix ? lw.hc_ffn_scale_va : ws.hc_ms_va, own_mix ? lw.hc_ffn_base_va : ws.hc_ms_va, ws.pre_mix_va, ws.ffn_hc_post_va,
                   ws.ffn_hc_comb_va};
    for (const auto& s : sinkhorn_tensors(a, m)) t.push_back(s);
    r.tpc(j.k.reduce_sinkhorn_f8, std::move(t),
          {2u, flags | (own_mix ? 16u : 0u), d.hc_rms_eps, d.hc_pre_eps, d.hc_sinkhorn_eps, d.hc_post_mult, d.hc_sinkhorn_iters}, grid,
          done | (own_mix ? mme_sob_bit(kFfnM2_HcProj) : 0u), {kRowQuiet});
}

// Builds ONE unbroken per-layer FFN chain (`ffn_prep` + shared expert + device queue pack +
// W13 dual-bank SRAM ping-pong + 2-wave SwiGLU + W2 dual-bank SRAM ping-pong +
// BF16 reduce directly to `comm_tx_va`). Zero host drains, zero route reads, zero Host-ECB TPC writes.
template <class P>
inline std::vector<::ge::ChainOpSpec> build_ffn_pingpong_ops(uint32_t rows,
                                                              uint32_t rank,
                                                              const Dims& d,
                                                              const DirectDecodeSwitches& cfg,
                                                              const DirectDecodeAttnSramLayout& S,
                                                              const DirectDecodeKernelBank& kb,
                                                              const DirectDecodeMmeBank& mb,
                                                              const DirectDecodeLayerWeights& lw,
                                                              const DirectDecodeWorkspaceVas& ws,
                                                              const PingPongBinding<P>& pp,
                                                              uint64_t comm_rx_va,
                                                              uint64_t comm_tx_va,
                                                              bool with_shared_expert,
                                                              bool add_shared_in_epilogue,
                                                              std::string* err = nullptr) {
    if (d.moe_tp_sharded || rows == 0u || rows > P::kMaxRows ||
        d.hidden_size != P::kHidden || d.rank_moe_inter() != P::kInter ||
        d.rank_experts() != P::kLocalExperts || d.topk != P::kTopk ||
        !pp.valid(err)) {
        if (err != nullptr && err->empty()) {
            *err = std::string(P::name) + ": geometry/mode gate rejected (" + P::kNeeds + ")";
        }
        return {};
    }

    DirectDecodeVmoeLayerWeights lw4d{};
    if (!build_vmoe_ep4_layer_weights(lw, d, lw4d, err)) return {};
    add_window_rows(lw4d, pp.copies.rows);

    namespace cc = ::banz::core::chain;
    const auto& pk = pp.kernels;
    const bool inline_hc = (direct_decode_few_rows(rows) ? cfg.inline_hc_small_b : cfg.inline_hc_large_b) &&
                           DirectDecodeMmeBank::tmpl_ready(mb.hc_proj_bf16) && lw.hc_ffn_fn_va != 0ULL &&
                           lw.hc_ffn_scale_va != 0ULL && lw.hc_ffn_base_va != 0ULL;
    const bool fold_stage = inline_hc && cfg.fused_tpc_ops && kb.hc_stage_q32.valid() && (d.hidden_size % 256u) == 0u &&
                            fp8_scale_planes_ok(ws.ffn_x_fp8_va, ws.ffn_x_scale_va, d.hidden_size, rows);
    const bool fold_q32 = fold_stage || (inline_hc && stage_norm_q32_foldable(cfg, kb, ws.ffn_x_fp8_va, ws.ffn_x_scale_va,
                                                                              d.hidden_size, rows));
    const bool fused_sink = cfg.fused_sinkhorn && pk.reduce_sinkhorn_f8.valid();

    FfnStageOptions fo{};
    fo.with_shared_expert = with_shared_expert;
    fo.defer_shared_tail  = with_shared_expert && cfg.late_shared && pp.sram.disjoint_from_attn;
    fo.emit_route         = false;
    fo.emit_sinkhorn      = !fused_sink;
    fo.want_fp8_codes     = true; // Ranks 1..3 must emit ffn_x_fp8 + ffn_x_scale for pack_qman
    const DirectDecodeKernelBank   kb_pp = pingpong_chain_bank(kb, pk);
    std::vector<::ge::ChainOpSpec> ops    = build_ffn_stage_ops(rows, rank, d, cfg, S, kb_pp, mb, lw, ws, comm_rx_va, fo);
    ops.reserve(ops.size() + 2u * pp.plan.n_w13_stages + 2u * pp.plan.n_w2_stages + 8u);

    StepRows                  r(ops);
    const LayerRows           a{rows, d, cfg, S, kb_pp, mb, lw, ws};
    const cc::PingPongWeights weights{lw4d.up_w,      lw4d.up_sc,     lw4d.dn_w,     lw4d.dn_sc,    lw.fp4_cc13_va,
                                      lw.fp4_cs13_va, lw.fp4_cc2_va, lw.fp4_cs2_va, P::kLocalExperts + pp.copies.rows};
    PingPongRowsJob<P>            job{rows, pp.ws, pp.sram, pp.plan, pk, weights};
    job.unread_rows_va   = ws.rope_pos_va;
    job.flag_words       = pp.counts.region_words;
    job.banks_free       = !pp.sram.disjoint_from_attn && with_shared_expert ? mme_sob_bit(kFfnM3_SharedDn) : 0u;
    job.banks_free_until = 2u;
    job.wave_start[0]    = dd_disjoint_tpc_start(cfg.disjoint_tpc_cores && pp.plan.swiglu_wave_a <= 12u, 12u);
    job.wave_start[1]    = dd_disjoint_tpc_start(cfg.disjoint_tpc_cores && pp.plan.swiglu_wave_b <= 6u, 18u);
    job.later_flags      = dd_smart_inv_flag(cfg.smart_cache_inv, kSkipDlt);
    job.act_limit        = d.swiglu_limit;
    job.copy_words_va    = pp.copies.words_va;

    pingpong_pack_row(r, a, job, tpc_sob_bit(fold_q32 ? kFfnT0_Norm : kFfnT5_NormQ));
    // Rank 0's late shared tail: `shared_mid` never holds up the pack, and `shared_down` runs before the last down stage.
    const auto late_shared = [&](StepRows&) {
        if (!fo.defer_shared_tail) return;
        append_shared_tail_ops(ops, rows, d, S, kb_pp, mb, lw, ws, kFfnM1_SharedUp, kFfnT1_Swiglu, kFfnM3_SharedDn);
    };
    if (!cc::pingpong_rows(r, job, late_shared, err)) return {};
    pingpong_reduce_row(r, a, job, fused_sink, inline_hc, add_shared_in_epilogue, comm_tx_va);
    return ops;
}

}  // namespace launches

}  // namespace banz::core::direct
