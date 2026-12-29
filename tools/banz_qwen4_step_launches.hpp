// Qwen4's step launches, one copy for the one card runner and the TP runner (cards 1, 2, 4): which kernel, which
// tensors and words, how far a launch spreads. The runner's class derives from StepLaunches<itself> and holds the
// addresses, kernels and levers under the names used here; what only one of the two has is asked for by name.
#pragma once

#include "banz/core/chain/row_launch.hpp"
#include "banz_qwen4_launch_checks.hpp"
#include "banz_qwen4_p3_helpers.hpp"

#include <cmath>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

namespace banz::qwen4 {

template <class E>
class StepLaunches {
  public:
    // Traits a runner overrides. kPromptBoxes: BANZ_PF_HC_* choose other boxes for pieces of 24 rows and up.
    static constexpr bool kPromptBoxes = false;

    using Launch = ::ge::TpcLaunchParams;
    using Grid   = core::chain::RowGrid;
    using Rows   = core::chain::RowTensors<true>;
    static constexpr auto bf16 = Rows::bf16;
    static constexpr auto fp32 = Rows::fp32;
    static constexpr auto i32  = Rows::i32;
    static constexpr auto u8   = Rows::u8;

    const E& self() const noexcept { return static_cast<const E&>(*this); }

    template <class Kernel>
    static Launch launch(const Kernel& k, std::vector<::ge::BlockTpcTensor>&& t, core::chain::RowWords&& w, const Grid& g,
                         bool large_vlm = false) {
        return core::chain::row_launch(k, std::move(t), std::move(w), g, large_vlm);
    }
    // `a` by `b` cells in at most one box an engine.
    static Grid spread(uint32_t a, uint32_t b) noexcept {
        Grid g{{a, b, 1u}, {1u, 1u, 1u}};
        ::banz_qwen4_p3::choose_boxes_2d_fast(a, b, g.box[0], g.box[1], core::chain::kRowEngines);
        return g;
    }
    static Grid spread(uint32_t a, uint32_t b, bool one_cell_boxes) noexcept {
        return one_cell_boxes ? Grid::each(a, b) : spread(a, b);
    }
    // `items` in one dim; box 0: an equal share an engine.
    static Grid over(uint32_t items, uint32_t box) noexcept {
        return box == 0u ? Grid::over(items) : Grid{{items, 1u, 1u}, {box, 1u, 1u}};
    }
    ::ge::BlockTpcTensor none() const noexcept { return bf16(self().s_dummy, 16u); }

    // The number a switch gives, or `otherwise` when it is unset or outside `least` to `most`.
    static long env_number(const char* text, long least, long most, long otherwise) noexcept {
        const long v = text != nullptr && *text != '\0' ? std::strtol(text, nullptr, 10) : otherwise;
        return v >= least && v <= most ? v : otherwise;
    }

    [[noreturn]] static void refuse(const char* launch, const std::string& why) {
        std::fprintf(stderr, "[FATAL] %s: %s\n", launch, why.c_str());
        std::abort();
    }

    // ---- norms ----
    // Root mean square norm of `rows` rows of `width`: weight w + offset.
    Launch p_rms_norm(uint64_t x, uint64_t w, uint64_t y, uint32_t width, uint32_t rows, float offset,
                      uint32_t box = 0u) const {
        return launch(self().k_rmsnorm, {bf16(x, width, rows), bf16(w, width), bf16(y, width, rows)},
                      {shape::kRmsEps, offset}, over(rows, box));
    }
    Launch p_gdn_norm(uint64_t w, uint32_t rows, uint32_t box = 0u) const {
        const E& e = self();
        return p_rms_norm(e.s_gdn_out, w, e.s_gdn_out, 128u, e.geom.gdn_v_heads * rows, 0.0f, box);
    }
    // The query heads lie beside their gates: 256 of every 512.
    Launch p_q_norm(uint64_t w, uint32_t rows, uint32_t box = 0u) const {
        const E& e = self();
        const uint32_t n = e.geom.qsa_q_heads * rows;
        return launch(e.k_rmsnorm, {bf16.step(e.s_qsa_qg, 256u, n, 512u), bf16(w, 256u), bf16(e.s_qsa_q, 256u, n)},
                      {shape::kRmsEps, 1.0f}, over(n, box));
    }
    Launch p_k_norm(uint64_t w, uint32_t rows, uint32_t box = 0u) const {
        const E& e = self();
        return p_rms_norm(e.s_qsa_k, w, e.s_qsa_k, 256u, e.geom.qsa_kv_heads * rows, 1.0f, box);
    }
    // One head of the index projections, in place: `head` 0 to 3 a query head, 4 the key.
    Launch p_idx_norm(uint32_t head, uint64_t w, uint32_t rows) const {
        const E& e = self();
        const auto x = bf16.step(e.idx_arena.s_qk_proj + uint64_t(head) * 256ULL, 128u, rows,
                                 ::banz_qwen4_p3::kQwen4IndexerQkDim);
        return launch(e.k_rmsnorm, {x, bf16(w, 128u), x}, {e.idx_cfg.rms_eps, 1.0f}, Grid::over(rows));
    }

    // ---- copies, casts and sums ----
    // `rows` rows of `width`; a step of 0: dense.
    Launch p_copy(uint64_t from, uint64_t to, uint32_t width, uint32_t rows, uint32_t from_step = 0u,
                  uint32_t to_step = 0u) const {
        return p_copy(from, to, width, rows, from_step, to_step, spread((width + 127u) / 128u, rows));
    }
    Launch p_copy(uint64_t from, uint64_t to, uint32_t width, uint32_t rows, uint32_t from_step, uint32_t to_step,
                  const Grid& grid) const {
        const auto d = none();
        return launch(self().k_hc_ops, {bf16.step(from, width, rows, from_step), d, d, bf16.step(to, width, rows, to_step)},
                      {3u, 1u, 1.0f}, grid);
    }
    // One long row, an equal share an engine.
    Launch p_copy_flat(uint64_t from, uint64_t to, uint32_t elems) const {
        return p_copy(from, to, elems, 1u, 0u, 0u, Grid::over((elems + 127u) / 128u));
    }
    // One slot's convolution state, 3 rows.
    Launch p_conv_state_copy(uint64_t from, uint64_t to) const {
        const uint32_t tiles = self().geom.gdn_conv_tiles;
        return p_copy(from, to, self().geom.gdn_qkv_dim, 3u, 0u, 0u, Grid{{tiles, 3u, 1u}, {std::min(8u, tiles), 1u, 1u}});
    }
    // The embeddings into the 4 streams.
    Launch p_streams(uint32_t rows) const {
        const E& e = self();
        const auto d = none();
        return launch(e.k_hc_ops, {bf16(e.s_embed, shape::kHidden, rows), d, d, bf16(e.s_h, shape::kHidden4, rows)},
                      {3u, 4u, 1.0f}, spread(shape::kHidden / 128u, rows));
    }
    // A layer's mixed input kept for the drafter: one of 5 taps side by side.
    Launch p_tap(uint64_t tap_va, uint32_t rows) const {
        return p_copy(self().s_mixed, tap_va, shape::kHidden, rows, 0u, 5u * shape::kHidden);
    }
    Launch p_ab_cast(uint32_t rows, uint32_t first = 0u, bool one_cell_boxes = false) const {
        const E& e = self();
        const auto d = none();
        const uint32_t w = e.geom.gdn_ab_dim;
        const uint64_t at = uint64_t(first) * w;
        return launch(e.k_hc_ops, {bf16(e.s_ab_bf + at * 2ULL, w, rows), d, d, fp32(e.s_ab_f32 + at * 4ULL, w, rows)},
                      {4u, 0u, 1.0f}, spread(1u, rows, one_cell_boxes));
    }
    // The routed experts' outputs summed by their router weights.
    Launch p_route_sum(uint32_t rows) const {
        const E& e = self();
        return launch(e.k_hc_ops, {bf16(e.s_exp_outs, shape::kHidden, shape::kTopK, rows), fp32(e.s_topk_w, shape::kTopK, rows),
                                   none(), bf16(e.s_sub_out, shape::kHidden, rows)},
                      {6u, shape::kTopK, 1.0f}, spread(shape::kHidden / 128u, rows));
    }
    // The shared expert through its gate onto the sum.
    Launch p_shared_add(uint64_t gate_w, uint32_t rows, uint32_t box = 0u) const {
        const E& e = self();
        return launch(e.k_hc_ops, {bf16(e.s_mixed, shape::kHidden, rows), bf16(gate_w, shape::kHidden, 1u),
                                   bf16(e.s_sh_out, shape::kHidden, rows), bf16(e.s_sub_out, shape::kHidden, rows)},
                      {5u, 0u, 1.0f}, over(rows, box));
    }

    // ---- gates ----
    Launch p_gdn_gate(uint32_t rows, bool one_cell_boxes = false) const {
        const E& e = self();
        const auto& g = e.geom;
        const auto out = bf16(e.s_gdn_out, g.gdn_z_dim, rows);
        return launch(e.k_sigmul, {out, bf16.step(e.s_qkvz + uint64_t(g.gdn_qkv_dim) * 2ULL, g.gdn_z_dim, rows, g.gdn_qkvz_dim), out},
                      {0u, 0u}, spread(g.gdn_v_heads, rows, one_cell_boxes));
    }
    Launch p_qsa_gate(uint32_t rows) const { return p_qsa_gate(rows, self().s_qsa_qg, false); }
    Launch p_qsa_gate(uint32_t rows, uint64_t gate_va, bool one_cell_boxes) const {
        const E& e = self();
        const auto out = bf16(e.s_qsa_out, e.geom.qsa_q_dim, rows);
        return launch(e.k_sigmul, {out, bf16(gate_va, e.geom.qsa_qg_dim, rows), out}, {2u, 256u},
                      spread(e.geom.qsa_sig_tiles, rows, one_cell_boxes));
    }

    // ---- the 4 streams: norm, mix, post ----
    // The rows one hc launch works on: the whole piece (hc_rows_all) or a card's rows of a sum (hc_rows_at, whose sum
    // rows are both the summed input of the post and the place of the mixed output that the gather half carries).
    struct HcRows {
        uint64_t h, h_norm, sub, inj, hc_dn, hc_up, mixed;
        uint32_t rows;
    };
    HcRows hc_rows_all(uint32_t rows) const noexcept {
        const E& e = self();
        return {e.s_h, e.s_h_norm, e.s_sub_out, e.s_hc_inj, e.s_hc_dn, e.s_hc_up, e.s_mixed, rows};
    }
    HcRows hc_rows_at(uint32_t first, uint32_t rows, uint64_t sum_rows) const noexcept {
        const E& e = self();
        const uint64_t wide = uint64_t(first) * shape::kHidden4 * 2ULL;
        return {e.s_h + wide, e.s_h_norm + wide, sum_rows, e.s_hc_inj + uint64_t(first) * shape::kHcCount * 2ULL,
                e.s_hc_dn + uint64_t(first) * shape::kHcLowRank * 2ULL, e.s_hc_up + wide, sum_rows, rows};
    }
    Launch p_grouped_rmsnorm(uint64_t x, uint64_t w, uint64_t y, uint32_t rows) const {
        return launch(self().k_hc_ops, {bf16(x, shape::kHidden4, rows), bf16(w, shape::kHidden4), none(), bf16(y, shape::kHidden4, rows)},
                      {7u, shape::kHidden, shape::kRmsEps}, spread(4u, rows));
    }

    static uint32_t box_units_if(const char* set, uint32_t units) noexcept {
        return E::kPromptBoxes && set && set[0] == '1' ? units : 0u;
    }
    static Grid hc_grid(uint32_t units, uint32_t rows, uint32_t box) noexcept {
        if (box == 0u || rows < 24u) return spread(units, rows);
        const uint32_t b = std::min(units, box), across = (units + b - 1u) / b;
        return Grid{{units, rows, 1u}, {b, core::chain::row_box(rows, core::chain::kRowEngines / across), 1u}};
    }

    const auto& hc_act_kernel() const noexcept {
        if constexpr (requires(const E& e) { e.k_hc_act; }) {
            if (self().has_hc_act && self().k_hc_act.valid()) return self().k_hc_act;
        }
        return self().k_hc_ops;
    }
    const auto& hc_mean_kernel() const noexcept {
        if constexpr (requires(const E& e) { e.k_hc_mean; }) {
            if (self().has_hc_mean && self().k_hc_mean.valid()) return self().k_hc_mean;
        }
        return self().k_hc_ops;
    }

    Launch p_hc_silu(uint32_t rows) const { return p_hc_silu(hc_rows_all(rows)); }
    Launch p_hc_silu(const HcRows& r) const {
        static const uint32_t box = box_units_if(std::getenv("BANZ_PF_HC_SILU_B2"), 2u);
        const auto x = bf16(r.hc_dn, shape::kHcLowRank, r.rows), d = none();
        return launch(hc_act_kernel(), {x, d, d, x}, {0u, 0u, 0.25f}, hc_grid(2u, r.rows, box));
    }
    // The down projection came in `parts` partial sums.
    Launch p_hc_silu_split(uint64_t from, uint32_t rows, uint32_t parts) const {
        const auto d = none();
        return launch(hc_act_kernel(), {bf16(from, shape::kHcLowRank, rows * parts), d, d, bf16(self().s_hc_dn, shape::kHcLowRank, rows)},
                      {0u, parts, 0.25f}, spread(2u, rows));
    }

    Launch p_hc_gmean(uint32_t rows) const { return p_hc_gmean(hc_rows_all(rows)); }
    Launch p_hc_gmean(const HcRows& r) const {
        static const uint32_t box = E::kPromptBoxes ? uint32_t(env_number(std::getenv("BANZ_PF_HC_GM_BOX"), 1, 16, 0)) : 0u;
        return launch(hc_mean_kernel(), {bf16(r.hc_up, shape::kHidden4, r.rows), bf16(r.h_norm, shape::kHidden4, r.rows), none(),
                                         bf16(r.mixed, shape::kHidden, r.rows)},
                      {1u, shape::kHidden, 0.25f}, hc_grid(shape::kHidden / 128u, r.rows, box));
    }

    Launch p_hc_post(uint32_t rows) const { return p_hc_post(hc_rows_all(rows)); }
    Launch p_hc_post(const HcRows& r) const {
        const auto h = bf16(r.h, shape::kHidden4, r.rows);
        return launch(self().k_hc_ops, {h, bf16(r.sub, shape::kHidden, r.rows), bf16(r.inj, shape::kHcCount, r.rows), h},
                      {2u, shape::kHidden, 0.25f}, spread(shape::kHidden / 128u, r.rows));
    }

    static void check_post_norm(const HcRows& r) {
        std::string why;
        if (!validate_hc_post_norm_fused_host(r.h, r.h, r.h_norm, 1.0f, &why)) refuse("hc post with the next norm", why);
    }
    // The post and the next layer's norm in one launch.
    Launch p_hc_post_norm_fused(uint64_t next_gamma, uint32_t rows) const {
        return p_hc_post_norm_fused(next_gamma, hc_rows_all(rows));
    }
    Launch p_hc_post_norm_fused(uint64_t next_gamma, const HcRows& r) const {
        static const uint32_t box = box_units_if(std::getenv("BANZ_PF_HC_PN_BOX4"), 4u);
        check_post_norm(r);
        const auto h = bf16(r.h, shape::kHidden4, r.rows);
        return launch(self().k_hc_post_norm, {h, bf16(r.sub, shape::kHidden, r.rows), bf16(r.inj, shape::kHcCount, r.rows),
                                              bf16(next_gamma, shape::kHidden4), h, bf16(r.h_norm, shape::kHidden4, r.rows)},
                      {shape::kHidden, 0.25f, shape::kRmsEps, 1.0f}, hc_grid(4u, r.rows, box));
    }

    // ---- fused mixes (one kernel, the first word its mode) ----
    // At most this many rows run one cell a box under tpc_two_boxes; more always spread.
    static constexpr uint32_t kOneBoxRows = 2u;
    bool one_cell_boxes(uint32_t rows) const noexcept { return self().levers.tpc_two_boxes && rows <= E::kOneBoxRows; }

    template <class Kernel>
    static Launch checked_mix(const char* what, const Kernel& k, std::vector<::ge::BlockTpcTensor>&& t,
                              core::chain::RowWords&& w, const Grid& g) {
        Launch      p = launch(k, std::move(t), std::move(w), g);
        std::string why;
        if (!validate_hc_pre_fused_host(p, &why)) refuse(what, why);
        return p;
    }
    // The recurrent layer's norm and its gate.
    template <class Layer>
    Launch p_gdn_norm_sig_fused(const Layer& lw, uint32_t rows) const {
        const E&    e = self();
        const auto& g = e.geom;
        const auto  out = bf16(e.s_gdn_out, g.gdn_z_dim, rows), d = none();
        return checked_mix("gdn norm and gate", e.k_hc_pre_fused,
                           {out, bf16(lw.gdn_norm, 128u),
                            bf16.step(e.s_qkvz + uint64_t(g.gdn_qkv_dim) * 2ULL, g.gdn_z_dim, rows, g.gdn_qkvz_dim), d, d, d, d, d, out, d},
                           {1u, g.gdn_v_heads, 0u, 0u, 0.0f, shape::kRmsEps}, spread(g.gdn_v_heads, rows, one_cell_boxes(rows)));
    }

    // Where the rows stand and the turns by position; a runner with its own positions overrides both.
    uint64_t rope_pos_va() const noexcept { return self().s_positions; }
    uint32_t rope_table_rows() const noexcept { return self().max_seq; }

    // Norm and position turn of `heads` query or key heads; steps from head to head and from row to row.
    Launch p_qsa_norm_rope_fused(uint64_t in, uint32_t head_step, uint32_t row_step, uint64_t w, uint64_t out,
                                 uint32_t heads, uint32_t rows) const {
        const E& e = self();
        if (head_step < 256u || row_step < heads * head_step) refuse("qsa norm and rope", "steps below the heads' width");
        const auto d = none();
        return checked_mix("qsa norm and rope", e.k_hc_pre_fused,
                           {bf16.step(in, 256u, heads, head_step, rows, row_step), bf16(w, 256u), i32(e.rope_pos_va(), rows),
                            fp32(e.rope_table_va, 128u, e.rope_table_rows()), d, d, d, d, bf16(out, 256u, heads, rows), d},
                           {2u, heads, 0u, 0u, 1.0f, shape::kRmsEps}, spread(heads, rows, one_cell_boxes(rows)));
    }
    // The routed gate and up product came in `parts` partial sums.
    Launch p_ksplit_swiglu(uint32_t routes, uint32_t parts) const {
        const E& e = self();
        const auto d = none();
        const uint32_t w = e.geom.moe_inter;
        return checked_mix("split routed swiglu", e.k_hc_pre_fused,
                           {bf16(e.s_exp_gu_ks, 2u * w, routes * parts), d, d, d, d, d, d, d, bf16(e.s_exp_act, w, routes), d},
                           {3u, routes, parts, w, 0.0f, 0.0f}, spread(w / 128u, routes));
    }
    // Activation, up projection and mean of the streams; `tap_va`: the mixed rows once more for the drafter.
    template <class Streams>
    Launch p_hc_pre_mix_fused(const Streams& hc, uint32_t rows, uint64_t tap_va = 0ULL,
                              uint32_t tap_step = shape::kHidden) const {
        using namespace shape;
        const E& e = self();
        if (hc.w_up_T == 0ULL) refuse("hc pre mix", "needs the N fastest w_up_T (--build-w-up-t)");
        const auto d = none();
        return checked_mix("hc pre mix", e.k_hc_pre_fused,
                           {bf16(e.s_hc_dn, kHcLowRank, rows), bf16(hc.w_up_T, kHidden4, kHcLowRank), bf16(e.s_h_norm, kHidden4, rows),
                            d, d, d, d, d, bf16(e.s_mixed, kHidden, rows), tap_va != 0ULL ? bf16.step(tap_va, kHidden, rows, tap_step) : d},
                           {4u, kHidden, kHcLowRank, tap_va != 0ULL, 0.25f, 0.25f},
                           spread(kHidden / 128u, rows, one_cell_boxes(rows)));
    }

    // ---- router, gates and routed experts ----
    const auto& active_router_kernel() const noexcept { return self().k_router; }
    Launch p_router(uint32_t rows) const {
        using namespace shape;
        const E& e = self();
        return launch(e.active_router_kernel(), {bf16(e.s_rlogits, kNumExperts, rows), fp32(e.s_dummy, kNumExperts), i32(e.s_topk_ids, kTopK, rows),
                                                 fp32(e.s_topk_w, kTopK, rows), i32(e.s_exp_hist, kNumExperts)},
                      {kTopK, 0u, 1u, 0u, 1.0f, 0u, 0u, 0u}, Grid::over(rows));
    }
    // Gate and up side by side in `in`, `width` each.
    Launch p_swiglu(uint64_t in, uint64_t out, uint32_t width, uint32_t rows) const {
        return launch(self().k_swiglu, {bf16(in, 2u * width, rows), bf16(out, width, rows)}, {1.0f, 0.0f, 0.0f, 0u},
                      spread(width / 128u, rows));
    }
    Launch p_swiglu_routed(uint32_t routes) const { return p_swiglu(self().s_exp_gu, self().s_exp_act, self().geom.moe_inter, routes); }
    Launch p_swiglu_shared(uint32_t rows) const { return p_swiglu(self().s_sh_gu, self().s_sh_act, self().geom.moe_inter, rows); }

    // One matrix of every expert: N by K weights and a scale a 128 by 128 block.
    struct ExpertMatrix {
        uint64_t w, scales;
        uint32_t n, k;
    };
    template <class Layer>
    ExpertMatrix gate_up_of(const Layer& lw) const noexcept {
        return {lw.w_gate_up_T, lw.s_gate_up_T, self().geom.moe_gate_up, shape::kHidden};
    }
    template <class Layer>
    ExpertMatrix down_of(const Layer& lw) const noexcept {
        return {lw.w_down_T, lw.s_down_T, shape::kHidden, self().geom.moe_inter};
    }
    // Input, weights, scales and the routes: which expert, which row, what weight.
    std::vector<::ge::BlockTpcTensor> expert_tensors(const ExpertMatrix& m, const ::ge::BlockTpcTensor& x, uint32_t routes) const {
        const E& e = self();
        return {x, u8(m.w, m.n, m.k, shape::kNumExperts), fp32(m.scales, m.n / 128u, m.k / 128u, shape::kNumExperts),
                i32(e.s_topk_ids, routes), i32(e.s_route_tok, routes), fp32(e.s_topk_w, routes)};
    }
    static Grid expert_grid(uint32_t units, uint32_t routes, uint32_t parts) noexcept {
        Grid g = spread(units, routes, units * routes * parts <= 256u);
        g.size[2] = parts;
        return g;
    }
    Launch fast_experts(const char* what, std::vector<::ge::BlockTpcTensor>&& t, core::chain::RowWords&& w, const Grid& g) const {
        Launch      p = launch(self().k_prmoe_fast, std::move(t), std::move(w), g);
        std::string why;
        if (!validate_prmoe_fast_host(p, &why)) refuse(what, why);
        return p;
    }
    bool fast_experts_ready() const noexcept { return self().levers.fp8_hw && self().has_prmoe_fast; }
    // Partial sums of a single row's gate and up: 8 routes alone leave engines idle.
    uint32_t active_gu_ksplit(uint32_t rows) const noexcept {
        const bool on = fast_experts_ready() && self().has_hc_pre_fused && rows == 1u;
        return on ? std::max(1u, std::min(4u, self().levers.prmoe_ksplit)) : 1u;
    }
    // Layout word: linear weight rows, partial sums, one weight read for routes of the same expert.
    uint32_t expert_layout(uint32_t rows, uint32_t parts, bool may_dedup) const noexcept {
        const bool dedup = may_dedup && self().levers.prmoe_expert_dedup && rows >= 2u && parts == 1u;
        return 1u | (parts > 1u ? parts << 4u : 0u) | (dedup ? 1u << 8u : 0u);
    }

    template <class Layer>
    Launch p_prmoe_gu(const Layer& lw, uint32_t rows) const {
        const E& e = self();
        const uint32_t n = rows * shape::kTopK, parts = e.active_gu_ksplit(rows);
        const ExpertMatrix m = gate_up_of(lw);
        auto t = expert_tensors(m, bf16(e.s_mixed, shape::kHidden, rows), n);
        const Grid g = expert_grid(e.geom.moe_gu_g0, n, parts);
        if (e.fast_experts_ready()) {
            t.push_back(bf16(parts > 1u ? e.s_exp_gu_ks : e.s_exp_gu, m.n, n * parts));
            return fast_experts("routed gate and up", std::move(t), {n, rows, 0u, 0u, 0u, expert_layout(rows, parts, true)}, g);
        }
        t.push_back(bf16(e.s_exp_gu, m.n, n));
        return launch(e.k_prmoe, std::move(t), {n, rows, 0u, 0u, 0u, 0u, 1.0f}, g);
    }
    // The down product: a row a route for the sum launch (`split`, always above 16 rows), else summed in place.
    template <class Layer>
    Launch p_prmoe_dn(const Layer& lw, uint32_t rows, bool split) const {
        const E& e = self();
        const uint32_t n = rows * shape::kTopK, units = e.geom.moe_dn_g0;
        split = split || rows > 16u;
        const uint32_t sum = split ? 0u : 1u;
        const ExpertMatrix m = down_of(lw);
        auto t = expert_tensors(m, bf16(e.s_exp_act, m.k, n), n);
        t.push_back(bf16(split ? e.s_exp_outs : e.s_sub_out, m.n, split ? n : rows));
        const Grid g = split ? expert_grid(units, n, 1u) : Grid::each(units);
        if (!e.fast_experts_ready()) return launch(e.k_prmoe, std::move(t), {n, rows, 0u, 1u, sum, sum, 1.0f}, g);
        return fast_experts("routed down", std::move(t), {n, rows, 1u, sum, sum, expert_layout(rows, 1u, split)}, g);
    }

    // ---- table rows, position turn ----
    // `out[i] = scale * table[ids[i]]`, each row in `parts` pieces.
    Launch p_table_rows(uint64_t table, uint32_t width, uint32_t table_rows, uint64_t ids, uint64_t out, uint32_t rows,
                        uint32_t parts, float scale, uint32_t box = 0u) const {
        return launch(self().k_embed, {bf16(table, width, table_rows), i32(ids, rows), bf16(out, width, rows)},
                      {rows, parts, 1u, scale}, over(rows * parts, box));
    }
    Launch p_embed(uint64_t ids, uint64_t out, uint32_t rows, uint32_t parts, uint32_t box = 0u) const {
        return p_table_rows(self().embed_w, shape::kHidden, shape::kVocabGlobal, ids, out, rows, parts, 1.0f, box);
    }
    Launch p_rope(uint64_t x, uint32_t heads, uint32_t rows, bool one_cell = false) const {
        const E&   e = self();
        const auto t = bf16(x, 256u, heads, rows);
        return launch(e.k_rope_neox, {t, i32(e.rope_pos_va(), rows), fp32(e.rope_table_va, 128u, e.rope_table_rows()), t},
                      {0u, 0u, shape::kQsaRotaryDim}, spread(heads, rows, one_cell));
    }
    Launch p_rope_q(uint32_t rows, bool one_cell = false) const { return p_rope(self().s_qsa_q, self().geom.qsa_q_heads, rows, one_cell); }
    Launch p_rope_k(uint32_t rows, bool one_cell = false) const { return p_rope(self().s_qsa_k, self().geom.qsa_kv_heads, rows, one_cell); }

    // ---- key and value rows: 4 bit codes, a scale a head ----
    bool kv_codes_swizzled() const noexcept { return self().levers.int4_kv_swizzled; }
    Launch kv_convert(std::vector<::ge::BlockTpcTensor>&& t, bool quant, uint32_t rows, uint32_t box) const {
        const E&       e = self();
        const uint32_t heads = e.geom.qsa_kv_heads;
        const Grid     g{{heads, rows, 1u}, {heads, box != 0u ? box : core::chain::row_box(rows, core::chain::kRowEngines), 1u}};
        return launch(quant ? e.k_kv_quant : e.k_kv_deq, std::move(t), {heads, e.kv_codes_swizzled() ? 0u - rows : rows}, g);
    }
    Launch p_kv_quant(uint64_t x, uint64_t codes, uint64_t scales, uint32_t rows, uint32_t box = 0u) const {
        const auto& g = self().geom;
        return kv_convert({bf16(x, g.qsa_kv_dim, rows), u8(codes, g.qsa_kv_i4_bytes, rows), fp32(scales, g.qsa_kv_heads, rows)}, true, rows, box);
    }
    Launch p_kv_dequant(uint64_t codes, uint64_t scales, uint64_t x, uint32_t rows) const {
        const auto& g = self().geom;
        return kv_convert({u8(codes, g.qsa_kv_i4_bytes, rows), fp32(scales, g.qsa_kv_heads, rows), bf16(x, g.qsa_kv_dim, rows)}, false, rows, 0u);
    }
    // Hadamard turn of 128 wide blocks in place; sign 1 forward, -1 back.
    Launch p_fwht(uint64_t x, uint32_t blocks, uint32_t rows, int32_t sign) const {
        const auto t = bf16(x, 128u, blocks, rows);
        return launch(self().k_fwht, {t, t}, {rows, blocks, 128u, sign}, spread(blocks, rows));
    }
    Launch p_fwht_kv(uint64_t x, uint32_t rows, int32_t sign) const { return p_fwht(x, self().geom.qsa_fwht_blks, rows, sign); }
    Launch p_fwht_q(uint64_t x, uint32_t rows, int32_t sign) const { return p_fwht(x, self().geom.qsa_q_heads * 2u, rows, sign); }

    // Attention over BF16 keys and values that lie in blocks of a table; `at`: the first row of queries and outputs.
    struct KvBlocks {
        uint64_t k, v;
        uint32_t blocks;
    };
    ::ge::BlockTpcTensor kv_blocks(uint64_t va, uint32_t blocks) const noexcept {
        const auto& g = self().geom;
        return core::chain::raw_tensor::make_tpc_tensor_nd(va, ::ge::kTpcDtBf16, 3u, {256u, shape::kKvBlockToks, g.qsa_kv_heads, blocks, 1u},
                                                           {1u, g.qsa_kv_dim, 256u, shape::kKvBlockToks * g.qsa_kv_dim, 0u});
    }
    Launch p_qsa_attn(const KvBlocks& kv, uint64_t table, uint32_t table_cols, uint32_t rows, uint32_t head_box = 4u,
                      uint32_t row_box = 0u, uint32_t at = 0u) const {
        const E&       e = self();
        const uint32_t heads = e.geom.qsa_q_heads;
        const uint64_t off = uint64_t(at) * heads * 512ULL;
        const Grid     g{{heads, rows, 1u}, {head_box, row_box != 0u ? row_box : core::chain::row_box(rows, 6u), 1u}};
        return launch(e.k_attn, {bf16(e.s_qsa_q + off, 256u, heads, rows), kv_blocks(kv.k, kv.blocks), kv_blocks(kv.v, kv.blocks),
                                 i32(table, table_cols, rows), i32(e.s_qsa_meta, 4u, rows), i32(e.s_qsa_mask, 4u, rows),
                                 bf16(e.s_qsa_out + off, 256u, heads, rows), fp32(e.s_qsa_lse, heads, rows)},
                      {0.0625f, 0u, 0u, 0u, e.geom.qsa_kv_heads, 0u, 0u, 0.0f}, g);
    }

    // ---- per layer embeddings and causal convolutions ----
    Launch p_ple_gate(uint32_t rows) const { return p_ple_gate(rows, self().s_ple_k, self().s_ple_v, false); }
    Launch p_ple_gate(uint32_t rows, uint64_t keys, uint64_t values, bool one_cell) const {
        using namespace shape;
        const E& e = self();
        return launch(e.k_ple_gate, {bf16(keys, kHidden4, rows), bf16(e.s_ple_qn, kHidden4, rows), bf16(values, kHidden, rows), none(),
                                     bf16(e.s_ple_gv, kHidden4, rows)},
                      {0u, kHidden, 1.0f / std::sqrt(float(kHidden)), kRmsEps}, spread(4u, rows, one_cell));
    }
    // Adds the gated values and their convolution to the streams; `delta`: writes the sum alone too (mode 2 reads it back).
    Launch p_ple_fuse(uint32_t rows, bool delta = false, uint32_t mode = 1u) const {
        using namespace shape;
        const E&   e = self();
        const auto h = bf16(e.s_h, kHidden4, rows);
        return launch(e.k_ple_gate, {bf16(e.s_ple_gv, kHidden4, rows), bf16(e.s_ple_conv, kHidden4, rows), h,
                                     delta ? bf16(e.s_ple_delta, kHidden4, rows) : none(), h},
                      {mode, 1u, 1.0f, kRmsEps}, spread(kHidden4 / 128u, rows));
    }
    // `commit`: 0 keeps the state after all steps, n after n steps, -1 leaves it.
    Launch p_ple_conv(uint64_t x, uint64_t state, uint32_t state_rows, uint64_t y, uint32_t steps, uint32_t seqs,
                      uint32_t has_init, int32_t commit, const Grid& g) const {
        using namespace shape;
        const E& e = self();
        return launch(e.k_ple_conv_d3, {bf16(x, kHidden4, steps, seqs), bf16(e.ple_w.conv_t, kHidden4, 4u),
                                        bf16(state, kHidden4, 9u, state_rows), bf16(y, kHidden4, steps, seqs)},
                      {1u, has_init, steps, commit}, g);
    }
    uint64_t ple_state_at(uint32_t slot) const noexcept { return self().ple_conv_state + uint64_t(slot) * 9ULL * shape::kHidden4 * 2ULL; }
    // `row`: the first of the step's rows, `slot` its state.
    Launch p_ple_conv_d3(uint32_t steps, uint32_t seqs, uint32_t has_init, int32_t commit, uint32_t slot = 0u, uint32_t row = 0u) const {
        const E&       e  = self();
        const uint64_t at = uint64_t(row) * steps * shape::kHidden4 * 2ULL;
        return p_ple_conv(e.s_ple_gvn + at, ple_state_at(slot), slot < e.max_batch ? e.max_batch - slot : 1u, e.s_ple_conv + at, steps, seqs, has_init,
                          commit, spread(shape::kHidden4 / 128u, seqs, e.levers.tpc_two_boxes && seqs <= 2u));
    }
    // One sequence's state after `kept` of `steps` checked steps.
    Launch p_ple_conv_keep(uint64_t x, uint32_t slot, uint64_t y, uint32_t steps, uint32_t has_init, uint32_t kept) const {
        return p_ple_conv(x, ple_state_at(slot), 1u, y, steps, 1u, has_init, int32_t(kept), Grid{{shape::kHidden4 / 128u, 1u, 1u}, {4u, 1u, 1u}});
    }
    // The recurrent layer's convolution of its q, k, v in place. `each`: the state after every step too, by a table.
    struct ConvEach {
        uint64_t states = 0ULL;
        uint32_t count = 0u;
        uint64_t table = 0ULL;
        uint32_t step = 0u;
        uint32_t rows = 0u;
    };
    Launch p_gdn_conv(uint64_t x, uint64_t w, uint64_t state, uint32_t state_rows, uint32_t steps, uint32_t seqs, uint32_t has_init,
                      uint32_t box = 0u, const ConvEach& each = {}) const {
        const E&       e = self();
        const auto&    g = e.geom;
        const uint32_t w0 = g.gdn_qkv_dim, tiles = g.gdn_conv_tiles;
        const bool     cow = each.states != 0ULL;
        const auto     t = bf16.step(x, w0, steps, g.gdn_qkvz_dim, seqs, g.gdn_qkvz_dim * steps);
        return launch(e.k_conv1d, {t, bf16(w, w0, 4u), bf16(e.s_dummy, w0), bf16(state, w0, 3u, state_rows), t,
                                   cow ? bf16(each.states, w0, 3u, each.count) : bf16(e.s_dummy, 128u, 3u, 1u),
                                   cow ? i32(each.table, each.step, each.rows) : i32(e.s_dummy, 1u, 1u), i32(e.s_dummy, 2u)},
                      {0u, 1u, has_init, cow, 0u, seqs}, box == 0u ? spread(tiles, seqs) : Grid{{tiles, seqs, 1u}, {box, 1u, 1u}});
    }
};

}  // namespace banz::qwen4
