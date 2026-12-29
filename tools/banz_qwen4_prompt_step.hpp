// SPDX-License-Identifier: Apache-2.0
// Qwen4's one prompt step for 1 to N chats on one card: the chats' rows packed (banz/core/prompt_rows.hpp), 40 layers
// over all of them, one row a chat through the head. Launches whose rows do not know each other (projections, norms,
// experts) run once over the step; what keeps a chat's state (convolutions, the recurrent layer, keys and values,
// attention) runs a chat at a time. PromptForm says where a step of one chat takes another launch than one of several.
// `E`: the runner's engine, its rooms, kernels, launches and switches under their own names; `kSeats`: seats it can have.
#pragma once

#include "banz/core/prompt_rows.hpp"
#include "banz/core/switch_text.hpp"
#include "banz_qwen4_experts.hpp"
#include "banz_qwen4_layers.hpp"
#include "banz_qwen4_step_launches.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <future>
#include <initializer_list>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace banz::qwen4 {

// One card holds the whole model: its sizes, on top of the model's own in shape.
namespace one_card {
inline constexpr uint32_t kVocabSize  = shape::kVocabGlobal;
inline constexpr uint32_t kGdnQkvDim  = 8192u;
inline constexpr uint32_t kGdnZDim    = 4096u;
inline constexpr uint32_t kGdnQkvzDim = kGdnQkvDim + kGdnZDim;  // qkv and z side by side
inline constexpr uint32_t kMoeInter   = shape::kMoeInterGlobal;
inline constexpr uint32_t kMoeGateUp  = 2u * kMoeInter;  // gate and up in one
}  // namespace one_card

// What a prompt step gives back besides the greedy word of each chat; a pointer that is null is not wanted.
struct PromptAsk {
    bool                               head = true;           // the chats' last rows go through the head
    std::vector<uint16_t>*             logits = nullptr;      // a row a chat (not when the card's best 64 were read)
    std::vector<uint16_t>*             top_vals = nullptr;    // the card's best 64 a chat
    std::vector<int32_t>*              top_ids = nullptr;
    const banz_penalty::SlotTokenView* penalties = nullptr;   // one a chat
    uint32_t                           tap_rows = 0u;         // first rows whose drafter taps are kept
    bool                               moves_seat0 = true;    // seat 0's position follows the step
};

// The switches of a prompt step, read once a process.
struct PromptSwitches {
    static bool on(const char* name) { return core::sw::starts_one(name); }
    static uint32_t number(const char* name, uint32_t low, uint32_t other) {
        const char* s = std::getenv(name);
        const long  v = s != nullptr && s[0] != '\0' ? std::strtol(s, nullptr, 10) : long(other);
        return v >= long(low) && v <= 4096L ? uint32_t(v) : other;
    }
    const bool     keep_more     = on("BANZ_PF_ALLOW_PREP_EXTRA");
    const bool     recurrent8    = on("BANZ_PF_WY_FUSED8");
    const bool     late_cast     = on("BANZ_PF_SKIP_DEAD_AB");
    const bool     table_beside  = on("BANZ_PF_PLE_ASYNC");
    const bool     join_mats     = on("BANZ_PF_PAR_OPS");
    const bool     join_kv       = on("BANZ_PF_PAR_KV");
    const bool     join_plain    = on("BANZ_PF_KV_DKV_BATCH");
    const bool     join_norms    = on("BANZ_PF_QNR_BATCH");
    const bool     fused_norms   = on("BANZ_PF_FUSED_NS");
    const bool     inject_beside = on("BANZ_PF_HC_WINJ_OVL");
    const bool     fast_conv     = on("BANZ_PF_FAST_CONV");
    const bool     conv_any_rows = on("BANZ_PF_CONV_ALL_T");
    const bool     conv_thirds   = on("BANZ_PF_CONV_3W");
    const bool     shared_quad   = on("BANZ_PF_SH_SW_QUAD");
    const bool     shared_ahead  = on("BANZ_PF_SH_ASYNC");
    const uint32_t conv_rows     = number("BANZ_PF_CONV_CHUNK", 16u, 128u);
    const uint32_t least_rows    = number("BANZ_PF_BATCH_WY_MIN_T", 16u, 16u);
    const bool     join_chats    = core::sw::nonzero("BANZ_PF_BATCH_COALESCE", true);

    static const PromptSwitches& get() {
        static const PromptSwitches s;
        return s;
    }
};

// Which launches a step takes, from the engine's levers, its kernels, the switches and whether it reads one chat.
struct PromptForm {
    bool     one = true;            // one chat
    bool     keep = false;          // launches may be kept (prepared once, sent again)
    bool     keep_own = false;      // the same for launches on one chat's state
    bool     keep_more = false;
    bool     join_mats = false;     // products of one input go as one group
    bool     join_table = false;    // the n-gram layer's two products too
    bool     join_chats = false;    // the chats' own launches go as one group
    bool     join_kv = false, join_plain = false, join_norms = false;  // a chat's key and value launches do
    bool     seg_cache = false;     // a block's launches as one kept chain
    bool     post_norm = false;     // the block's sum with the next block's norm
    bool     gate_fused = false, rope_fused = false;
    bool     gate_fast = false;     // the recurrent layer's norm and gate by their own kernel
    bool     late_cast = false;     // a and b are cast only for rows the matrix form leaves
    bool     table_beside = false;  // the n-gram rows are looked up while the first layer runs
    bool     inject_beside = false;
    bool     fast_conv = false;
    bool     recurrent_group = false;
    bool     shared_quad = false, shared_ahead = false;
    bool     split_down = false;
    bool     fwht = false, fwht_qo = false;
    uint32_t least_rows = 0u;       // the matrix form's least rows
};

// Where the time of a step goes beyond the engine's stage timers; the sums join those at its end.
struct PromptClock {
    double norm = 0.0, down = 0.0, silu = 0.0, up = 0.0, mean = 0.0, inject = 0.0, post_a = 0.0, post_m = 0.0;
    double shared_up = 0.0, shared_act = 0.0, shared_down = 0.0, shared_add = 0.0, shared_wait = 0.0;
    double conv = 0.0, recurrent = 0.0, gate_norm = 0.0, gate = 0.0;
    double q_norm = 0.0, k_norm = 0.0, q_rope = 0.0, k_rope = 0.0, flash = 0.0, out_gate = 0.0;
};

template <class E, uint32_t kSeats>
class PromptStep {
  public:
    // Runs `rows` (their tokens in `toks`) and writes each chat's greedy word to `next` when ask.head.
    bool run_prompt(const core::PromptRows& rows, std::span<const int32_t> toks, const PromptAsk& ask, std::vector<int32_t>& next) {
        if (toks.size() != rows.rows()) return false;
        Step s{rows, toks, ask};
        if (!begin(s) || !put_rows(s) || !embed(s)) return false;
        for (uint32_t l = 0u; l < shape::kNumLayers; ++l) {
            if (!layer(s, l)) return false;
        }
        next.assign(rows.chats(), -1);
        if (ask.head && !(last_rows(s) && head(s) && words(s, next))) return false;
        end(s);
        return true;
    }

    // What the runner's callers know: one chat's piece at its own position (`pos` below 0: at seat 0's), and several.
    bool prompt_one_chat(const std::vector<int32_t>& toks, int32_t& word, uint32_t seat, int32_t pos, PromptAsk ask) {
        E& e = engine_();
        ask.tap_rows    = e.capture_prefill_taps ? uint32_t(toks.size()) : 0u;
        ask.moves_seat0 = pos < 0;
        const auto rows = core::PromptRows::pack({{seat, pos >= 0 ? uint32_t(pos) : e.cur_seq_pos, uint32_t(toks.size())}}, room());
        std::vector<int32_t> next;
        if (!rows || !run_prompt(*rows, toks, ask, next)) return false;
        if (ask.tap_rows != 0u) e.last_prefill_tap_rows = ask.tap_rows;
        if (ask.head) word = next[0];
        return true;
    }
    bool prompt_chats(const std::vector<int32_t>& toks, const std::vector<uint32_t>& seats, const std::vector<uint32_t>& lens,
                      const std::vector<uint32_t>& pos, const PromptAsk& ask, std::vector<int32_t>& next) {
        if (seats.size() < 2u || lens.size() != seats.size() || pos.size() != seats.size()) return false;
        std::vector<core::PromptPiece> pieces(seats.size());
        for (size_t b = 0u; b < seats.size(); ++b) pieces[b] = {seats[b], pos[b], lens[b]};
        const auto rows = core::PromptRows::pack(std::move(pieces), room());
        return rows && run_prompt(*rows, toks, ask, next);
    }

  private:
    E&       engine_() noexcept { return static_cast<E&>(*this); }
    const E& engine_() const noexcept { return static_cast<const E&>(*this); }
    core::PromptRoom room() const { return {std::min(engine_().max_batch, kSeats), engine_().max_seq, engine_().max_m}; }

    struct Step {
        const core::PromptRows&  rows;
        std::span<const int32_t> toks;
        const PromptAsk&         ask;
        PromptForm               form{};
        PromptClock              clock{};
        uint32_t                 m = 0u;           // the rows' bucket, what a product runs
        ReadShadowPiece          lent{};           // the plain key room lent to the one chat
        std::future<void>        table{};          // the n-gram rows, while they are looked up beside the card
        bool                     normed = false;   // the last launch made the next block's norm too
        bool                     timed = false;    // BANZ_PF_BREAKDOWN prints this step
        uint64_t                 chains = 0u;
        uint32_t                 n() const noexcept { return rows.rows(); }
    };
    struct Mat {
        uint32_t k, n;
        uint64_t in, w, out;
    };
    static constexpr uint64_t row(uint64_t room, uint64_t first, uint64_t width, uint64_t bytes = 2u) noexcept {
        return room + first * width * bytes;
    }

    // ---- the start of a step ----
    bool begin(Step& s) {
        E& e = engine_();
        if (!e.flush_deferred_ple_commit()) return false;
        s.m = e.effective_m_bucket(s.n());
        if (s.m == 0u || s.m > e.max_m) return false;
        if (s.rows.one() && !e.materialize_o1_conv_canonical_slot(s.rows.pieces()[0].seat)) return false;
        for (const core::PromptPiece& p : s.rows.pieces()) {
            if (p.fresh()) e.slot_gdn_is_tile4[p.seat] = 0u;
            if (e.slot_gdn_is_tile4[p.seat] == 0u) continue;
            std::fprintf(stderr, "[ERROR] prompt step: cannot resume Tile4 GDN slot=%u at pos0=%u\n", p.seat, p.pos);
            return false;
        }
        if (s.rows.one()) s.lent = e.begin_read_shadow_piece(s.rows.pieces()[0].seat, s.rows.pieces()[0].pos, s.n());
        // [A-P1-3] The tiled attention wants the on-chip room a writing step's rooms overlay: then the rooms lie in card memory.
        const uint64_t need = e.levers.mme_prefill_flash_fp8 ? (28ULL << 20) : (34ULL << 20);
        e.select_scratch_for_rows(s.n(), e.levers.mme_prefill_flash_attn && e.has_mme_prefill_flash && e.sram_free_tail_bytes < need &&
                                             e.sram_prefill_flash_bytes > e.sram_free_tail_bytes);
        if (!e.materialize_o1_conv_canonical_all()) return false;
        s.form   = form_of(s);
        s.chains = e.ccb_built;
        static const char* const timed_rows = std::getenv("BANZ_PF_BREAKDOWN");
        s.timed = pf_breakdown_wanted(timed_rows, s.n());
        e.card.reset_recipe_base_trackers();
        return true;
    }
    PromptForm form_of(const Step& s) const {
        const E&              e  = engine_();
        const auto&           lv = e.levers;
        const PromptSwitches& sw = PromptSwitches::get();
        const bool stream = e.async_stream.ready && lv.prepared_chain, fused = lv.prefill_fused_ops;
        PromptForm f;
        f.one             = s.rows.one();
        f.keep            = lv.prepared_chain && !e.prep_pool_full && (e.prep_mme.size() + e.prep_tpc.size() < 2048u);
        f.keep_own        = f.one && f.keep;
        f.keep_more       = f.keep_own && sw.keep_more;
        f.seg_cache       = lv.prefill_seg_cache && stream;
        f.join_table      = !f.one && stream && (lv.prefill_seg_cache || sw.join_chats);
        f.join_chats      = f.join_table;
        f.join_mats       = f.one ? stream && sw.join_mats : f.join_table;
        f.join_kv         = f.one && stream && sw.join_kv;
        f.join_plain      = f.one && stream && sw.join_plain;
        f.join_norms      = f.one && stream && sw.join_norms;
        f.post_norm       = lv.fused_hc_post_norm && e.has_hc_post_norm;
        const bool norms  = (fused || (f.one && sw.fused_norms)) && e.has_hc_pre_fused;
        f.gate_fused      = norms && lv.fused_gdn_norm_sig;
        f.rope_fused      = norms && lv.fused_qsa_norm_rope;
        f.gate_fast       = f.one && e.has_gdn_ns_fast && e.k_gdn_ns_fast.va != 0ULL && one_card::kGdnZDim % 1024u == 0u;
        f.late_cast       = f.one && (fused || (sw.late_cast && lv.wy_prefill && e.has_wy_ops && s.n() >= lv.wy_min_t));
        f.table_beside    = f.one && sw.table_beside && shape::kPleLayerIdx > 0u;
        f.inject_beside   = f.one && stream && sw.inject_beside;
        f.recurrent_group = f.one ? stream && (lv.prefill_seg_cache || sw.recurrent8) : f.join_chats;
        f.fast_conv       = f.one && sw.fast_conv && e.has_conv1d_pf && e.wy_ctx.one_plan && f.recurrent_group;
        f.shared_quad     = f.one && sw.shared_quad && e.has_moe_mme_ops && one_card::kMoeInter % 256u == 0u && s.n() >= 16u;
        f.shared_ahead    = f.shared_quad && sw.shared_ahead;
        f.split_down      = e.down_split || s.n() > 16u;
        f.fwht            = lv.fwht_kv && e.has_fwht;
        f.fwht_qo         = f.fwht && lv.qo_side_fwht;
        f.least_rows      = f.one ? lv.wy_min_t : std::min(lv.wy_min_t, sw.least_rows);
        return f;
    }

    // ---- launches ----
    bool tpc(const ge::TpcLaunchParams& p, const char* tag, bool keep, double& ms) { return engine_().sync_tpc(p, tag, keep, ms); }
    bool mat(const Step& s, const Mat& p, bool keep, double& ms) { return engine_().sync_mme(s.m, p.k, p.n, p.in, p.w, p.out, keep, ms); }
    bool mats(const Step& s, std::initializer_list<Mat> ps, bool joined, bool keep, const char* tag, double& ms) {
        E& e = engine_();
        std::vector<typename E::PfMmeOp> ops;
        ops.reserve(ps.size());
        for (const Mat& p : ps) ops.push_back({s.m, p.k, p.n, p.in, p.w, p.out});
        return core::run_side_by_side(ops, joined, [&](const auto& all) { return e.run_batched_mme_group(all, tag, ms); },
                                      [&](const auto& p) { return e.sync_mme(p.m_pad, p.k, p.n, p.a, p.b, p.c, keep, ms); });
    }
    using Launches = std::vector<ge::TpcLaunchParams>;
    bool tpcs(const Launches& ops, bool joined, bool keep, const char* tag, double& ms) {
        E& e = engine_();
        return core::run_side_by_side(ops, joined, [&](const auto& all) { return e.run_batched_tpc_group(all, tag, ms); },
                                      [&](const auto& p) { return e.sync_tpc(p, tag, keep, ms); });
    }

    // ---- the step's rows ----
    bool put_rows(Step& s) {
        E&             e  = engine_();
        const uint32_t n  = s.n();
        const double   t0 = core::scalar::now_ms();
        const auto     seat_of = [&s](uint32_t t) { return s.rows.piece_of(t).seat; };
        const auto     pos     = s.rows.positions();
        if (!e.h2d(e.s_tok_ids, s.toks.data(), uint64_t(n) * 4u) || !e.put_prompt_gates(n, seat_of)) return false;
        // Where pictures lie apart: one chat's before its positions, several chats' behind them.
        const auto pictures = [&] { return !e.vis_rope_split() || e.h2d(e.s_rope_pos, e.vis_rope_rows(pos.data(), n, seat_of).data(), uint64_t(n) * 4u); };
        if (s.form.one && !pictures()) return false;
        if (!e.h2d(e.s_positions, pos.data(), uint64_t(n) * 4u)) return false;
        if (!s.form.one && !pictures()) return false;
        if (s.form.one && !put_one_chat(s)) return false;
        if (s.m > n) clear_padding(n, s.m);
        e.timers.h2d_prep_ms += core::scalar::now_ms() - t0;
        return s.form.table_beside ? table_beside(s) : table_rows(s);
    }
    // One chat's words for its attention and its recurrent layers hold for all of them; several chats' go before each use.
    bool put_one_chat(const Step& s) {
        E&                      e    = engine_();
        const core::PromptPiece& p   = s.rows.pieces()[0];
        const int32_t           cut[2] = {0, int32_t(p.rows)}, init = p.fresh() ? 0 : 1, place = int32_t(state_of(p));
        return put_reach(p) && e.h2d(e.s_gdn_qsl, cut, 8u) && e.h2d(e.s_gdn_init, &init, 4u) && e.h2d(e.s_gdn_cidx, &place, 4u);
    }
    // For each row of the piece how many keys there are and which one is its own.
    bool put_reach(const core::PromptPiece& p) {
        std::vector<int32_t> v(size_t(p.rows) * 4u, 0);
        for (uint32_t t = 0u; t < p.rows; ++t) {
            v[size_t(t) * 4u]      = int32_t(p.end());
            v[size_t(t) * 4u + 1u] = int32_t(p.pos + t);
        }
        return engine_().h2d(engine_().s_qsa_meta, v.data(), v.size() * 4u);
    }
    uint32_t state_of(const core::PromptPiece& p) const { return uint32_t(std::max(0, engine_().cur_gdn_slot[p.seat])); }
    void clear_padding(uint32_t from, uint32_t to) {
        E& e = engine_();
        const std::pair<uint64_t, uint64_t> rooms[] = {{e.s_h, shape::kHidden4}, {e.s_h_norm, shape::kHidden4}, {e.s_mixed, shape::kHidden},
                                                       {e.s_ple_emb, shape::kHidden}, {e.s_gdn_out, one_card::kGdnZDim}, {e.s_qsa_out, 4096u},
                                                       {e.s_sh_act, one_card::kMoeInter}};
        for (const auto& [room, width] : rooms) e.zero_hbm(row(room, from, width), uint64_t(to - from) * width * 2u);
    }
    void look_up(const Step& s) {
        E& e = engine_();
        for (const core::PromptPiece& p : s.rows.pieces()) {
            e.ple_host.lookup_seq(s.toks.data() + p.first, p.rows, e.ple_prev_ctx[p.seat].data(),
                                  e.prefill_ple_bf_scratch.data() + size_t(p.first) * shape::kHidden, nullptr);
        }
    }
    bool table_beside(Step& s) {
        engine_().prefill_ple_bf_scratch.resize(size_t(s.n()) * shape::kHidden);
        s.table = std::async(std::launch::async, [this, &s] { look_up(s); });
        return true;
    }
    bool table_rows(Step& s) {
        E&           e  = engine_();
        const double t0 = core::scalar::now_ms();
        if (s.table.valid()) {
            s.table.get();
        } else {
            e.prefill_ple_bf_scratch.resize(size_t(s.n()) * shape::kHidden);
            look_up(s);
        }
        const auto& v  = e.prefill_ple_bf_scratch;
        const bool  ok = e.h2d(e.s_ple_emb, v.data(), v.size() * 2u);
        e.timers.ple_host_ms += core::scalar::now_ms() - t0;
        return ok;
    }
    bool embed(Step& s) {
        E&             e = engine_();
        const uint32_t n = s.n();
        if (!tpc(e.p_embed(e.s_tok_ids, e.s_embed, n, n <= 4u ? 4u : 1u), "embed", s.form.keep, e.timers.embed_ms)) return false;
        for (const core::PromptPiece& p : s.rows.pieces()) {  // [B6C vision]
            if (!e.vis_splice(p.seat, p.pos, s.toks.data() + p.first, p.rows, p.first)) return false;
        }
        return tpc(e.p_streams(n), "repeat4", s.form.keep, e.timers.embed_ms);
    }

    // ---- a layer ----
    bool layer(Step& s, uint32_t l) {
        E&          e  = engine_();
        const auto& lw = e.layers[l];
        if (l == shape::kPleLayerIdx && !table_layer(s)) return false;
        if (!block_in(s, lw.attn_hc, true) || !taps(s, l)) return false;
        if (!(lw.is_qsa ? attention(s, lw, l) : recurrent(s, lw, l))) return false;
        if (!block_out(s, lw.mlp_hc.hc_norm, s.form.post_norm, "hc_post_norm_a", s.clock.post_a) || !block_in(s, lw.mlp_hc, true)) return false;
        if (!experts(s, lw, l)) return false;
        const bool more = l + 1u < shape::kNumLayers;
        const bool join = s.form.post_norm && l + 1u != shape::kPleLayerIdx && (more || s.n() == 1u) && !e.prompt_steers(l);
        if (!block_out(s, more ? e.layers[l + 1u].attn_hc.hc_norm : e.final_hc.hc_norm, join, "hc_post_norm_m", s.clock.post_m)) return false;
        if (!e.prompt_steers(l)) return true;
        for (const auto& sd : e.runtime_patch.layer_dispatches(l)) {
            if (!tpc(e.p_steer_project(sd, s.n()), "steer_proj", s.form.keep, e.timers.hc_ms)) return false;
        }
        return true;
    }
    // The four streams mixed into a block's input; `inject`: the weights of its way back too.
    template <class Hc>
    bool block_in(Step& s, const Hc& hc, bool inject) {
        E&                e = engine_();
        const PromptForm& f = s.form;
        PromptClock&      c = s.clock;
        const uint32_t    n = s.n();
        const bool        normed = std::exchange(s.normed, false);
        const Mat         in{shape::kHidden4, shape::kHcCount, e.s_h_norm, hc.w_inj, e.s_hc_inj};
        if (f.seg_cache && e.try_run_prefill_hc_seg_cached(hc, n, s.m, inject, normed, e.timers.hc_ms)) return true;
        if (!normed && !tpc(e.p_grouped_rmsnorm(e.s_h, hc.hc_norm, e.s_h_norm, n), "hc_norm", f.keep, c.norm)) return false;
        if (!mat(s, {shape::kHidden4, shape::kHcLowRank, e.s_h_norm, hc.w_down, e.s_hc_dn}, f.keep, c.down)) return false;
        if (E::should_use_fused_hc_pre_mix(e.levers.fused_hc_pre_mix, e.has_hc_pre_fused, e.all_hc_w_up_t_ready(), n, false)) {
            return tpc(e.p_hc_pre_mix_fused(hc, n), "hc_pre_mix", f.keep, e.timers.hc_ms) && (!inject || mat(s, in, f.keep, c.inject));
        }
        if (!tpc(e.p_hc_silu(n), "hc_silu", f.keep, c.silu)) return false;
        if (!mat(s, {shape::kHcLowRank, shape::kHidden4, e.s_hc_dn, hc.w_up, e.s_hc_up}, f.keep, c.up)) return false;
        if (f.inject_beside && inject) return e.mean_beside_inject(hc, n, s.m, c.mean);
        return tpc(e.p_hc_gmean(n), "hc_gmean", f.keep, c.mean) && (!inject || mat(s, in, f.keep, c.inject));
    }
    // A block's output back into the streams, with the next block's norm (`next`) when joined.
    bool block_out(Step& s, uint64_t next, bool joined, const char* tag, double& ms) {
        E& e     = engine_();
        s.normed = joined;
        return joined ? tpc(e.p_hc_post_norm_fused(next, s.n()), tag, s.form.keep, ms)
                      : tpc(e.p_hc_post(s.n()), "hc_post", s.form.keep, e.timers.hc_ms);
    }
    // The drafter reads the input of layers 20, 24, 28, 32 and 36.
    bool taps(Step& s, uint32_t l) {
        E& e = engine_();
        if (s.ask.tap_rows == 0u || e.s_df2_tap_cat == 0ULL || l < 20u || l > 36u || l % 4u != 0u) return true;
        return tpc(e.p_tap(row(e.s_df2_tap_cat, (l - 20u) / 4u, shape::kHidden), std::min(s.ask.tap_rows, s.n())), "df2_tap_cap", false,
                   e.timers.hc_ms);
    }
    // The n-gram table's rows join the streams.
    bool table_layer(Step& s) {
        E&                e  = engine_();
        const PromptForm& f  = s.form;
        const uint32_t    n  = s.n();
        double&           ms = e.timers.ple_dev_ms;
        if (s.table.valid() && !table_rows(s)) return false;
        if (!mats(s, {{shape::kHidden, shape::kHidden4, e.s_ple_emb, e.ple_w.key_proj, e.s_ple_k},
                      {shape::kHidden, shape::kHidden, e.s_ple_emb, e.ple_w.value_proj, e.s_ple_v}}, f.join_table, f.keep, "ple_kv", ms)) return false;
        if (!tpc(e.p_grouped_rmsnorm(e.s_ple_k, e.ple_w.norm_key, e.s_ple_k, n), "ple_nk", f.keep, ms) ||
            !tpc(e.p_grouped_rmsnorm(e.s_h, e.ple_w.norm_query, e.s_ple_qn, n), "ple_nq", f.keep, ms) ||
            !tpc(e.p_ple_gate(n), "ple_gate", f.keep, ms) ||
            !tpc(e.p_grouped_rmsnorm(e.s_ple_gv, e.ple_w.norm_conv, e.s_ple_gvn, n), "ple_nc", f.keep, ms)) return false;
        Launches convs;
        for (const core::PromptPiece& p : s.rows.pieces()) {
            const uint32_t states = f.one && p.seat != 0u ? 1u : e.max_batch - p.seat;
            convs.push_back(e.p_ple_conv(row(e.s_ple_gvn, p.first, shape::kHidden4), e.ple_state_at(p.seat), states,
                                         row(e.s_ple_conv, p.first, shape::kHidden4), p.rows, 1u, p.fresh() ? 0u : 1u, 0,
                                         E::spread(shape::kHidden4 / 128u, 1u, e.levers.tpc_two_boxes)));
        }
        s.normed = false;
        return tpcs(convs, f.join_chats, f.keep_own, "ple_conv", ms) && tpc(e.p_ple_fuse(n, true), "ple_fuse", f.keep, ms);
    }

    // ---- the recurrent layer ----
    template <class Layer>
    bool recurrent(Step& s, const Layer& lw, uint32_t l) {
        E&                e  = engine_();
        const PromptForm& f  = s.form;
        const uint32_t    n  = s.n();
        double&           ms = e.timers.gdn_tpc_ms;
        if (!mats(s, {{shape::kHidden, one_card::kGdnQkvzDim, e.s_mixed, lw.gdn_qkvz, e.s_qkvz}, {shape::kHidden, 64u, e.s_mixed, lw.gdn_ab, e.s_ab_bf}},
                  f.join_mats, false, "gdn_qkvz_ab", e.timers.gdn_mme_ms)) return false;
        Launches first;
        if (!f.late_cast) first.push_back(e.p_ab_cast(n));
        for (const core::PromptPiece& p : s.rows.pieces()) {
            if (f.join_chats) first.push_back(conv_of(lw, l, p));
        }
        if (!tpcs(first, f.join_chats, false, "gdn_cast_conv", ms)) return false;
        bool normed = false;
        for (const core::PromptPiece& p : s.rows.pieces()) {
            if (!recurrent_chat(s, lw, l, p, normed)) return false;
        }
        if (normed) {
            // the norm and the gate went with the matrix form
        } else if (f.gate_fast) {
            if (!tpc(gate_fast(lw, n), "gdn_ns_fast", f.keep_more, s.clock.gate_norm)) return false;
        } else if (f.gate_fused) {
            if (!tpc(e.p_gdn_norm_sig_fused(lw, n), "gdn_norm_sig", false, ms)) return false;
        } else if (!tpc(e.p_gdn_norm(lw.gdn_norm, n), "gdn_norm", false, s.clock.gate_norm) ||
                   !tpc(e.p_gdn_gate(n), "gdn_sig", false, s.clock.gate)) {
            return false;
        }
        return mat(s, {one_card::kGdnZDim, shape::kHidden, e.s_gdn_out, lw.gdn_out, e.s_sub_out}, f.keep_more, e.timers.gdn_mme_ms);
    }
    uint64_t conv_state(uint32_t l, const core::PromptPiece& p) const {
        return row(engine_().gdn_conv_state[kLayerMix.index(l)], uint64_t(p.seat) * 3u, one_card::kGdnQkvDim);
    }
    template <class Layer>
    ge::TpcLaunchParams conv_of(const Layer& lw, uint32_t l, const core::PromptPiece& p) const {
        const E& e = engine_();
        return e.p_gdn_conv(row(e.s_qkvz, p.first, one_card::kGdnQkvzDim), lw.gdn_conv_t, conv_state(l, p), 1u, p.rows, 1u, p.fresh() ? 0u : 1u, 2u);
    }
    // The convolution out of place, into the norm's room, a third of the rows a box.
    template <class Layer>
    ge::TpcLaunchParams conv_fast(const Layer& lw, uint32_t l, const core::PromptPiece& p) const {
        const E&              e    = engine_();
        const PromptSwitches& sw   = PromptSwitches::get();
        const uint32_t        part = sw.conv_thirds && p.rows >= 192u ? (p.rows + 2u) / 3u : sw.conv_rows;
        const uint32_t        parts = (p.rows + part - 1u) / part;
        uint32_t              b0 = 1u, b1 = 1u;
        E::boxes_2d(64u, parts, b0, b1, 24u);
        const auto t2 = [](uint64_t va, uint32_t rows) { return ge::make_tpc_tensor_2d(va, ge::kTpcDtBf16, one_card::kGdnQkvDim, rows); };
        return E::make_tpc_params(e.k_conv1d_pf,
                                  {core::chain::raw_tensor::make_tpc_2d_strided(e.s_qkvz, ge::kTpcDtBf16, one_card::kGdnQkvzDim, p.rows, one_card::kGdnQkvzDim),
                                   t2(lw.gdn_conv_t, 4u), t2(conv_state(l, p), 3u), t2(e.s_h_norm, p.rows)},
                                  {1u, p.fresh() ? 0u : 1u, part, one_card::kGdnQkvDim}, {64u, parts, 1u, 1u, 1u}, {b0, b1, 1u, 1u, 1u});
    }
    template <class Layer>
    ge::TpcLaunchParams gate_fast(const Layer& lw, uint32_t n) const {
        const E& e = engine_();
        return E::make_tpc_params(e.k_gdn_ns_fast,
                                  {ge::make_tpc_tensor_2d(e.s_gdn_out, ge::kTpcDtBf16, one_card::kGdnZDim, n),
                                   core::chain::raw_tensor::make_tpc_1d(lw.gdn_norm, ge::kTpcDtBf16, 128u),
                                   core::chain::raw_tensor::make_tpc_2d_strided(e.s_qkvz + 8192ULL * 2ULL, ge::kTpcDtBf16, one_card::kGdnZDim, n, one_card::kGdnQkvzDim)},
                                  {core::scalar::f32_bits(shape::kRmsEps)}, {n, 1u, 1u, 1u, 1u}, {std::max(1u, (n + 23u) / 24u), 1u, 1u, 1u, 1u});
    }
    // One chat's rows through the recurrence: whole chunks as matrices, the rest (or all, refused) a row at a time.
    template <class Layer>
    bool recurrent_chat(Step& s, const Layer& lw, uint32_t l, const core::PromptPiece& p, bool& normed) {
        E&                    e  = engine_();
        const PromptForm&     f  = s.form;
        const PromptSwitches& sw = PromptSwitches::get();
        banz_qwen4_p3::WyTailSplit cut{};
        if (e.levers.wy_prefill && e.has_wy_ops && p.rows > 1u && p.rows >= f.least_rows) {
            cut = banz_qwen4_p3::split_qwen4_wy_tail(e.wy_ctx.has_extra_cache ? e.wy_ctx.extra_cache : e.mme_cache, p.rows, f.least_rows,
                                                     e.levers.wy_chunk_size, 16u, 32u);
        }
        const bool whole = cut.aligned_t == p.rows;
        bool       fast  = f.fast_conv && cut.use_wy && p.rows >= (sw.conv_any_rows ? 64u : 256u) && (sw.conv_any_rows || whole);
        double&    ms    = e.timers.gdn_tpc_ms;
        const auto conv  = [&] { return timed(s.clock.conv, [&] { return tpc(conv_of(lw, l, p), "gdn_conv", f.keep_own, ms); }); };
        if (fast) {
            if (!timed(s.clock.conv, [&] { return tpc(conv_fast(lw, l, p), "pf_gdn_conv", false, ms); })) return false;
        } else if (!f.join_chats && !conv()) {
            return false;
        }
        uint32_t done = 0u;
        if (cut.use_wy && cut.aligned_t > 0u) {
            const double t0 = core::scalar::now_ms();
            if (e.run_recurrent(lw, matrix_part<typename E::RecurrentPiece>(s, l, p, cut, fast), normed)) {
                done = cut.aligned_t;
                ms += core::scalar::now_ms() - t0;
                s.clock.recurrent += core::scalar::now_ms() - t0;
            } else if (fast) {
                if (!conv()) return false;
                fast = false;
            }
        }
        e.note_wy_refusal(l);
        return done == p.rows || row_part(s, lw, l, p, done, fast);
    }
    template <class Run>
    static bool timed(double& ms, Run&& run) {
        const double t0 = core::scalar::now_ms();
        const bool   ok = run();
        ms += core::scalar::now_ms() - t0;
        return ok;
    }
    template <class Piece>
    Piece matrix_part(const Step& s, uint32_t l, const core::PromptPiece& p, const banz_qwen4_p3::WyTailSplit& cut, bool fast) const {
        const E& e = engine_();
        Piece    w{};
        w.gs       = kLayerMix.index(l);
        w.rows     = cut.aligned_t;
        w.min_rows = s.form.least_rows;
        w.chunk    = cut.chunk_size;
        w.qkv      = fast ? e.s_h_norm : row(e.s_qkvz, p.first, one_card::kGdnQkvzDim);
        w.qkv_step = fast ? one_card::kGdnQkvDim : one_card::kGdnQkvzDim;
        w.ab       = row(e.s_ab_bf, p.first, 64u);
        w.out      = row(e.s_gdn_out, p.first, one_card::kGdnZDim);
        w.state    = state_of(p);
        w.init     = !p.fresh();
        w.grouped  = s.form.recurrent_group;
        if (fast) {
            w.tail_from = row(e.s_qkvz, p.rows - 3u, one_card::kGdnQkvzDim);
            w.tail_to   = conv_state(l, p);
        }
        if (s.form.one && cut.aligned_t == p.rows && e.has_gdn_ns_fast) w.gate = e.s_qkvz + 8192ULL * 2ULL;
        return w;
    }
    // Rows [done, end) of the piece a row at a time, from the state the matrix form left.
    template <class Layer>
    bool row_part(Step& s, const Layer& lw, uint32_t l, const core::PromptPiece& p, uint32_t done, bool fast) {
        E&             e     = engine_();
        const uint32_t left  = p.rows - done, at = p.first + done;
        const bool     whole = s.form.one && done == 0u;  // put_one_chat's words hold
        double&        ms    = e.timers.gdn_tpc_ms;
        if (s.form.late_cast && !tpc(e.p_ab_cast(left, at), "ab_cast_tail", false, ms)) return false;
        if (!whole) {
            const int32_t cut[2] = {0, int32_t(left)}, init = done > 0u || !p.fresh() ? 1 : 0, place = int32_t(state_of(p));
            if (!e.h2d(e.s_gdn_qsl_tail, cut, 8u) || !e.h2d(e.s_gdn_init_tail, &init, 4u) ||
                (!s.form.one && !e.h2d(e.s_gdn_cidx, &place, 4u))) return false;
        }
        namespace rt = core::chain::raw_tensor;
        const uint32_t step = fast ? one_card::kGdnQkvDim : one_card::kGdnQkvzDim;
        const uint64_t q = row(fast ? e.s_h_norm : e.s_qkvz, at, step), ab = row(e.s_ab_f32, at, 64u, 4u);
        const auto     qkv = [&](uint32_t from, uint32_t heads) { return rt::make_tpc_3d_strided(q + from * 2ULL, ge::kTpcDtBf16, 128u, heads, left, 128u, step); };
        const auto     word = [](uint64_t va, uint32_t n) { return rt::make_tpc_1d(va, ge::kTpcDtInt32, n); };
        const auto     state = rt::make_tpc_4d(e.gdn_ssm_state[kLayerMix.index(l)], ge::kTpcDtFp32, 128u, 128u, 32u, e.gdn_total_ssm_slots());
        const auto     launch = E::make_tpc_params(e.k_gdn,
            {qkv(0u, 16u), qkv(2048u, 16u), qkv(4096u, 32u), rt::make_tpc_2d_strided(ab, ge::kTpcDtFp32, 32u, left, 64u),
             rt::make_tpc_2d_strided(ab + 32ULL * 4ULL, ge::kTpcDtFp32, 32u, left, 64u), rt::make_tpc_1d(lw.gdn_a_log_f32, ge::kTpcDtFp32, 32u),
             rt::make_tpc_1d(lw.gdn_dt_bias_f32, ge::kTpcDtFp32, 32u), word(whole ? e.s_gdn_qsl : e.s_gdn_qsl_tail, 2u), word(e.s_gdn_cidx, 1u),
             word(whole ? e.s_gdn_init : e.s_gdn_init_tail, 1u), state, state,
             rt::make_tpc_3d(row(e.s_gdn_out, at, one_card::kGdnZDim), ge::kTpcDtBf16, 128u, 32u, left),
             ge::make_tpc_tensor_2d(e.s_dummy, ge::kTpcDtInt32, 1u, 1u)},
            {1u, 1u, static_cast<uint32_t>(-1), core::scalar::f32_bits(1.0f / std::sqrt(128.0f)), 1u, 0u}, {1u, 32u, 1u, 1u, 1u}, {1u, 1u, 1u, 1u, 1u});
        return tpc(launch, done > 0u ? "gdn_rec_tail" : "gdn_rec", s.form.keep_own, ms);
    }

    // ---- the attention layer ----
    template <class Layer>
    bool attention(Step& s, const Layer& lw, uint32_t l) {
        E&                e  = engine_();
        const PromptForm& f  = s.form;
        const uint32_t    n  = s.n(), qs = kLayerMix.index(l);
        double&           ms = e.timers.kv_int4_ms;
        if (!mats(s, {{shape::kHidden, 8192u, e.s_mixed, lw.qsa_q, e.s_qsa_qg}, {shape::kHidden, 512u, e.s_mixed, lw.qsa_k, e.s_qsa_k},
                      {shape::kHidden, 512u, e.s_mixed, lw.qsa_v, e.s_qsa_v}}, f.join_mats, false, "qsa_qkv", e.timers.qsa_mme_ms) ||
            !norms(s, lw)) return false;
        if (f.fwht && (!tpc(e.p_fwht_kv(e.s_qsa_k, n, 1), "fwht_k_fwd", f.keep, ms) || !tpc(e.p_fwht_kv(e.s_qsa_v, n, 1), "fwht_v_fwd", f.keep, ms) ||
                       (f.fwht_qo && !tpc(e.p_fwht_q(e.s_qsa_q, n, 1), "fwht_q_fwd", f.keep, ms)))) return false;
        Launches packed, plain;
        for (const core::PromptPiece& p : s.rows.pieces()) {
            if (!f.join_chats) break;
            const ChatKeys k = keys_of(s, qs, p);
            pack_keys(p, k, packed);
            unpack_keys(p, k, plain);
        }
        if (!tpcs(packed, true, false, "kv_q", ms) || !tpcs(plain, true, false, "kv_dkv_pl", ms)) return false;
        for (const core::PromptPiece& p : s.rows.pieces()) {
            if (!attend(s, l, qs, p)) return false;
        }
        if (f.fwht_qo && !tpc(e.p_fwht_q(e.s_qsa_out, n, -1), "fwht_o_inv", f.keep, ms)) return false;
        return tpc(e.p_qsa_gate(n), "qsa_sig", f.keep, s.clock.out_gate) &&
               mat(s, {4096u, shape::kHidden, e.s_qsa_out, lw.qsa_o, e.s_sub_out}, f.keep, e.timers.qsa_mme_ms);
    }
    template <class Layer>
    bool norms(Step& s, const Layer& lw) {
        E&             e = engine_();
        PromptClock&   c = s.clock;
        const uint32_t n = s.n();
        if (s.form.rope_fused) {
            return tpcs({e.p_qsa_norm_rope_fused(e.s_qsa_qg, 512u, 8192u, lw.qsa_q_norm, e.s_qsa_q, 16u, n),
                         e.p_qsa_norm_rope_fused(e.s_qsa_k, 256u, 512u, lw.qsa_k_norm, e.s_qsa_k, 2u, n)},
                        s.form.join_norms, false, "qk_nr", e.timers.qsa_tpc_ms);
        }
        return tpc(e.p_q_norm(lw.qsa_q_norm, n), "q_norm", false, c.q_norm) && tpc(e.p_k_norm(lw.qsa_k_norm, n), "k_norm", false, c.k_norm) &&
               tpc(e.p_rope_q(n), "rope_q", false, c.q_rope) && tpc(e.p_rope_k(n), "rope_k", false, c.k_rope);
    }
    // One chat's keys and values of a layer: the packed ones, and a plain copy of them that the attention may read.
    struct ChatKeys {
        uint64_t k, k_sc, v, v_sc;   // packed, from the chat's position 0 on
        uint64_t plain_k, plain_v;   // plain, the same
        bool     plain;              // the piece's rows go into the copy, which is right up to the piece
        uint32_t valid;              // rows of it that are right before the piece
    };
    ChatKeys keys_of(const Step& s, uint32_t qs, const core::PromptPiece& p) const {
        const E&       e    = engine_();
        const uint64_t base = uint64_t(p.seat) * e.max_seq;
        const auto     r    = e.packed_kv(qs, base);
        ChatKeys       k{r.k, r.k_sc, r.v, r.v_sc, e.qsa_k_deq_pl[qs] + base * 1024ULL, e.qsa_v_deq_pl[qs] + base * 1024ULL, false,
                         e.slot_deq_pl_valid_hi[p.seat]};
        k.plain = keeps_plain(s, p) && e.qsa_k_deq_pl[qs] != 0ULL && e.qsa_v_deq_pl[qs] != 0ULL && core::kept_reaches(k.valid, p);
        if (!s.lent.use) return k;
        k.plain_k = e.qsa_k_rd[qs];
        k.plain_v = e.qsa_v_rd[qs];
        k.plain   = true;
        k.valid   = s.lent.valid_before;
        return k;
    }
    bool keeps_plain(const Step& s, const core::PromptPiece& p) const {
        return p.seat < engine_().deq_pl_slots && engine_().levers.incr_kv_deq && !s.form.fwht;
    }
    void pack_keys(const core::PromptPiece& p, const ChatKeys& k, Launches& to) const {
        const E& e = engine_();
        to.push_back(e.p_kv_quant(row(e.s_qsa_k, p.first, 512u), k.k + p.pos * 256ULL, k.k_sc + p.pos * 8ULL, p.rows));
        to.push_back(e.p_kv_quant(row(e.s_qsa_v, p.first, 512u), k.v + p.pos * 256ULL, k.v_sc + p.pos * 8ULL, p.rows));
    }
    void unpack_keys(const core::PromptPiece& p, const ChatKeys& k, Launches& to) const {
        const E& e = engine_();
        if (!k.plain) return;
        to.push_back(e.p_kv_dequant(k.k + p.pos * 256ULL, k.k_sc + p.pos * 8ULL, k.plain_k + p.pos * 1024ULL, p.rows));
        to.push_back(e.p_kv_dequant(k.v + p.pos * 256ULL, k.v_sc + p.pos * 8ULL, k.plain_v + p.pos * 1024ULL, p.rows));
    }
    // One chat's rows against its own keys: tiles on the chip, or the core kernel when those refuse.
    bool attend(Step& s, uint32_t l, uint32_t qs, const core::PromptPiece& p) {
        E&             e = engine_();
        const ChatKeys k = keys_of(s, qs, p);
        if (!s.form.join_chats) {
            Launches packed, plain;
            pack_keys(p, k, packed);
            unpack_keys(p, k, plain);
            if (!tpcs(packed, s.form.join_kv, false, "kv_q", e.timers.kv_int4_ms) ||
                !tpcs(plain, s.form.join_plain, false, "kv_dkv_pl", e.timers.kv_int4_ms)) return false;
        }
        uint64_t       picks_va = 0ULL;
        const uint32_t picks    = index_keys(l, qs, p, picks_va);
        return attend_flash(s, qs, p, k) || (s.form.one && attend_tiled(qs, p, picks, picks_va)) || attend_core(s, p, k);
    }
    // The key index takes the piece's rows (from a copy when its bucket would read past the rooms); returns the rows it picked.
    uint32_t index_keys(uint32_t l, uint32_t qs, const core::PromptPiece& p, uint64_t& picks_va) {
        E& e = engine_();
        if (!e.levers.batched_dsa_indexer_mme || qs >= 10u || e.max_seq <= banz_qwen4_p3::kQwen4IndexerBudget || !e.layers[l].indexer.valid()) return 0u;
        const uint32_t m  = e.effective_m_bucket(p.rows, shape::kHidden, banz_qwen4_p3::kQwen4IndexerQkDim);
        uint64_t       in = row(e.s_mixed, p.first, shape::kHidden);
        bool           ok = m > 0u && m <= e.max_m;
        if (ok && uint64_t(p.first) + m > (e.active_scratch_is_sram ? e.sram_hot_max_t : e.max_m)) {
            const uint64_t to = e.hbm_scratch_vas.s_embed, width = shape::kHidden * 2ULL;
            double         ms = 0.0;
            ok = to != 0ULL && e.validate_hbm_copy_va_or_log(in, p.rows * width, "idx_copy.src") &&
                 e.validate_hbm_copy_va_or_log(to, m * width, "idx_copy.dst") && tpc(e.p_copy(in, to, shape::kHidden, p.rows), "idx_copy", false, ms) &&
                 (m == p.rows || e.zero_hbm(to + p.rows * width, (m - p.rows) * width));
            in = to;
        }
        if (ok) return e.run_qsa_indexer(qs, l, in, p.rows, p.end(), p.pos, picks_va, p.seat);
        if (auto* st = e.idx_arena.state_for(qs, p.seat)) st->reset();
        return 0u;
    }
    bool attend_flash(Step& s, uint32_t qs, const core::PromptPiece& p, const ChatKeys& k) {
        E& e = engine_();
        if (!e.levers.mme_prefill_flash_attn || !e.has_mme_prefill_flash || e.hot_exp_cache_active) return false;
        const bool lent  = s.lent.use;
        const bool plain = banz_qwen4_p3::can_use_prefill_fa_bf16_shadow(
            e.levers.prefill_fa_bf16_shadow, k.plain, s.form.fwht, e.levers.kv_mode == banz::KvMode::Pure3Bit, lent ? e.qsa_k_rd[qs] : e.qsa_k_deq_pl[qs],
            lent ? e.qsa_v_rd[qs] : e.qsa_v_deq_pl[qs], lent ? 0u : p.seat, lent ? 1u : e.deq_pl_slots, k.valid, p.pos, p.rows, p.end(), e.max_seq);
        if (plain && !std::exchange(e.logged_fa_bf16_shadow, true)) {
            std::printf("[P5-FLASH-ATTN] prefill_fa_bf16_shadow ACTIVE (slot=%u/%u pos0=%u T=%u kv_len=%u max_seq=%u row_stride=1024B)\n",
                        p.seat, e.deq_pl_slots, p.pos, p.rows, p.end(), e.max_seq);
        }
        const typename E::KvRooms rooms = plain ? typename E::KvRooms{k.plain_k, 0ULL, k.plain_v, 0ULL} : typename E::KvRooms{k.k, k.k_sc, k.v, k.v_sc};
        double     ms  = 0.0;
        const bool ran = e.run_prompt_flash({qs, p.rows, p.pos, row(e.s_qsa_q, p.first, 4096u), row(e.s_qsa_out, p.first, 4096u), plain,
                                             s.form.fwht, s.form.fwht_qo}, rooms, "tp1_prefill", ms);
        if (ran) e.timers.qsa_tpc_ms += ms;
        if (ran) s.clock.flash += ms;
        return ran;
    }
    // [P3-ATTN-MME] A short piece behind many keys, by the writing step's tiled attention.
    bool attend_tiled(uint32_t qs, const core::PromptPiece& p, uint32_t picks, uint64_t picks_va) {
        E& e = engine_();
        if (!e.levers.mme_longctx_attn || !e.has_mme_attn_tile || !e.kv_direct_int4_layout || p.end() < banz_qwen4_p3::kQwen4MmeAttnDefaultMinKv ||
            p.rows > 32u || e.s_qsa_sl == 0ULL) return false;
        std::vector<int32_t> reach(p.rows);
        for (uint32_t t = 0u; t < p.rows; ++t) reach[t] = int32_t(p.pos + t + 1u);
        const bool ok      = e.h2d(e.s_qsa_sl, reach.data(), size_t(p.rows) * 4u);
        const bool overlay = !e.active_scratch_is_sram && e.sram_prefill_flash_bytes > 0ULL;
        auto       a       = e.tiled_attn_args(qs, p.rows, p.end(), e.max_blocks_per_seq, e.packed_kv(qs, uint64_t(p.seat) * e.max_seq), e.s_qsa_bt_prefill, overlay);
        a.k_sparse     = picks;
        a.idx_table_va = picks_va;
        return ok && e.run_tiled_attn(a, overlay, "tp1_prefill");
    }
    bool attend_core(Step& s, const core::PromptPiece& p, const ChatKeys& k) {
        E&      e  = engine_();
        double& ms = e.timers.kv_int4_ms;
        if (!k.plain && (e.qsa_k_deq == 0ULL || e.qsa_v_deq == 0ULL)) {
            std::fprintf(stderr, "[ERROR] [P6-34] --no-kv-deq-buf active but FlashAttn/Card5 prefill failed closed\n");
            return false;
        }
        if (!k.plain) {
            if (!tpc(e.p_kv_dequant(k.k, k.k_sc, e.qsa_k_deq, p.end()), "kv_dk", false, ms) ||
                !tpc(e.p_kv_dequant(k.v, k.v_sc, e.qsa_v_deq, p.end()), "kv_dv", false, ms)) return false;
            if (s.form.fwht && !s.form.fwht_qo && (!tpc(e.p_fwht_kv(e.qsa_k_deq, p.end(), -1), "fwht_k_inv", false, ms) ||
                                                   !tpc(e.p_fwht_kv(e.qsa_v_deq, p.end(), -1), "fwht_v_inv", false, ms))) return false;
        }
        if (!s.form.one && !put_reach(p)) return false;
        return tpc(e.p_qsa_attn({k.plain ? k.plain_k : e.qsa_k_deq, k.plain ? k.plain_v : e.qsa_v_deq, e.max_blocks_per_seq}, e.s_qsa_bt_prefill,
                                e.max_blocks_per_seq, p.rows, 4u, 0u, p.first), "attn", false, e.timers.qsa_tpc_ms);
    }

    // ---- the experts ----
    template <class Layer>
    bool experts(Step& s, const Layer& lw, uint32_t l) {
        E&                e = engine_();
        const PromptForm& f = s.form;
        const uint32_t    n = s.n();
        const bool        fused = e.levers.prefill_fused_ops;
        if (!e.sync_mme(s.m, shape::kHidden, shape::kNumExperts, e.s_mixed, lw.router_w, e.s_rlogits, false, e.timers.router_ms) ||
            !tpc(e.p_router(n), "router", false, e.timers.router_ms)) return false;
        const bool wave = e.try_run_wave_mme_moe_layer(l, n, e.timers.moe_gu_ms, f.one && !fused);
        bool       shared = false;  // the shared expert went ahead beside the grouped launches
        const bool ran = wave || grouped(s, lw, l, shared);
#ifdef BANZ_WAVE_FP32_PARTIALS
        const bool down = !ran || wave;  // that build's waves run the first matrix only
#else
        const bool down = !ran;
#endif
        if (!ran && !e.routed_up(lw, n, e.prompt_routed_form(n, fused, f.keep))) return false;
        if (down && !e.routed_down(lw, n, f.split_down)) return false;
        return (shared || shared_expert(s, lw)) && shared_sum(s, lw);
    }
    template <class Layer>
    bool grouped(Step& s, const Layer& lw, uint32_t l, bool& shared) {
        E& e = engine_();
        if (!e.levers.mme_grouped_moe_prefill || !banz_qwen4_experts::grouped_ready(e, !e.swz_f8)) return false;
        const bool blocks = e.grouped_moe_prefill_use_c2();
        auto       o      = e.prompt_expert_opts(blocks);
        if (s.form.one) {
            o.windows = e.moe_windows;
            if (e.moe_windows.on && !e.hot_exp_cache_active) {
                const bool overlay = !e.active_scratch_is_sram && e.sram_prefill_flash_bytes > 0ULL;
                const auto [va, bytes] = e.attn_room(overlay);
                o.window_region = {va, bytes};
                if (overlay) e.sram_overlay_dirty_from_flash = true;  // the writing step's overlay is zeroed before its next use
            }
        }
        uint64_t              target = 0ULL;
        std::function<bool()> send, wait;
        if (s.form.shared_ahead) {
            send = [&] { return shared = e.send_shared(lw, s.n(), s.m, target); };
            wait = [&] { return e.wait_shared(target, s.clock.shared_wait); };
        }
        return e.prompt_grouped_experts(l, s.n(), blocks, o, send, wait);
    }
    template <class Layer>
    bool shared_expert(Step& s, const Layer& lw) {
        E&             e = engine_();
        const uint32_t n = s.n();
        return mat(s, {shape::kHidden, one_card::kMoeGateUp, e.s_mixed, lw.sh_gate_up, e.s_sh_gu}, false, s.clock.shared_up) &&
               tpc(s.form.shared_quad ? e.p_shared_act_quad(n) : e.p_swiglu_shared(n), "swiglu_s", false, s.clock.shared_act) &&
               mat(s, {one_card::kMoeInter, shape::kHidden, e.s_sh_act, lw.sh_down, e.s_sh_out}, s.form.keep_more, s.clock.shared_down);
    }
    template <class Layer>
    bool shared_sum(Step& s, const Layer& lw) {
        E&   e = engine_();
        auto p = e.p_shared_add(lw.sh_expert_gate, s.n());
        if (s.form.one && e.has_sh_add_fast && e.k_sh_add_fast.va != 0ULL) {
            p.kernel_text_hbm_va = e.k_sh_add_fast.va;
            p.small_vlm          = e.k_sh_add_fast.small_vlm;
            p.code_hash          = e.k_sh_add_fast.code_hash;
        }
        return tpc(p, "sh_add", s.form.keep_more, s.clock.shared_add);
    }

    // ---- the chats' last rows ----
    // [A-P1-6] Each chat's last row alone through the last mix, packed one after another into rows [0, chats).
    bool last_rows(Step& s) {
        E&             e  = engine_();
        const auto&    hc = e.final_hc;
        const uint32_t n  = s.rows.chats(), m = head_rows(s);
        double&        ms = e.timers.hc_ms;
        if (s.n() == 1u) return block_in(s, hc, false);
        if (m == 0u || m > e.max_m) return false;
        Launches ops;
        for (const core::PromptPiece& p : s.rows.pieces()) {
            ops.push_back(e.p_grouped_rmsnorm(row(e.s_h, p.last_row(), shape::kHidden4), hc.hc_norm, row(e.s_h_norm, ops.size(), shape::kHidden4), 1u));
        }
        if (!tpcs(ops, s.form.join_chats, false, "fhc_norm", ms)) return false;
        if (m > n) e.zero_hbm(row(e.s_h_norm, n, shape::kHidden4), uint64_t(m - n) * shape::kHidden4 * 2u);
        if (!e.sync_mme(m, shape::kHidden4, shape::kHcLowRank, e.s_h_norm, hc.w_down, e.s_hc_dn, false, ms) ||
            !tpc(e.p_hc_silu(n), "fhc_silu", false, ms) ||
            !e.sync_mme(m, shape::kHcLowRank, shape::kHidden4, e.s_hc_dn, hc.w_up, e.s_hc_up, false, ms) ||
            !tpc(e.p_hc_gmean(n), "fhc_gmean", false, ms)) return false;
        if (m > n) e.zero_hbm(row(e.s_mixed, n, shape::kHidden), uint64_t(m - n) * shape::kHidden * 2u);
        return true;
    }
    uint32_t head_rows(const Step& s) const { return s.rows.one() ? 1u : engine_().effective_m_bucket(s.rows.chats()); }
    bool head(Step& s) {
        E&             e  = engine_();
        const uint32_t m  = head_rows(s);
        double&        ms = e.timers.lm_head_ms;
        if (!e.use_lm_head_fp8_for(m, one_card::kVocabSize)) {
            return e.sync_mme(m, shape::kHidden, one_card::kVocabSize, e.s_mixed, e.lm_head_w, e.s_logits, false, ms);
        }
        return tpc(e.p_f8_quant_only(e.s_mixed, e.s_mixed_f8, e.s_mixed_f8_sc, shape::kHidden, m), "f8q_lm", false, ms) &&
               e.sync_mme(m, shape::kHidden, one_card::kVocabSize, e.s_mixed_f8, e.lm_head_w_f8, e.s_logits, false, ms, ge::MmeDType::FP8_143);
    }
    // The chats' next words, from the card's best 64 when they are wanted, else from the whole rows.
    bool words(Step& s, std::vector<int32_t>& next) {
        E&                 e    = engine_();
        const uint32_t     n    = s.rows.chats();
        const bool         fp8  = e.use_lm_head_fp8_for(head_rows(s), one_card::kVocabSize);
        const bool         best = s.ask.top_vals != nullptr && s.ask.top_ids != nullptr;
        const double       t0   = core::scalar::now_ms();
        std::vector<float> scale(n, 1.0f);
        if (fp8 && (s.ask.logits != nullptr || best)) {
            if (!e.d2h(scale.data(), e.s_mixed_f8_sc, n * sizeof(float))) return false;
            for (float& v : scale) v *= e.lm_head_w_f8_scale;
        }
        const auto scaled = [&](uint16_t* v, size_t k, uint32_t b) {
            for (size_t i = 0u; fp8 && i < k; ++i) v[i] = core::scalar::f32_to_bf16_rne(core::scalar::bf16_to_f32(v[i]) * scale[b]);
        };
        bool ok = true;
        if (best && e.levers.device_topk_sample && e.has_topk64 &&
            e.run_device_topk64_rows(e.s_logits, n, *s.ask.top_vals, *s.ask.top_ids, s.ask.penalties, fp8 ? scale.data() : nullptr)) {
            constexpr size_t kBest = banz_topk::kDefaultTopK;
            for (uint32_t b = 0u; b < n; ++b) {
                next[b] = (*s.ask.top_ids)[b * kBest];
                scaled(s.ask.top_vals->data() + b * kBest, kBest, b);
            }
        } else {
            constexpr size_t kRow = one_card::kVocabSize;
            // The caller's rows take the card's own; without a caller one row is read again and again.
            const bool kept = s.ask.logits != nullptr;
            auto&      rows = kept ? *s.ask.logits : e.prefill_logits_scratch;
            rows.resize(kept ? n * kRow : kRow);
            for (uint32_t b = 0u; ok && b < n; ++b) {
                uint16_t* const one = rows.data() + (kept ? b * kRow : 0u);
                ok      = e.d2h(one, row(e.s_logits, b, one_card::kVocabSize), kRow * 2u);
                next[b] = E::best_word(one, one_card::kVocabSize);
                if (kept) scaled(one, kRow, b);
            }
        }
        e.timers.d2h_argmax_ms += core::scalar::now_ms() - t0;
        return ok;
    }

    // ---- what the step leaves for the next one ----
    void end(Step& s) {
        E& e = engine_();
        e.last_h_base_va = e.s_h;
        for (const core::PromptPiece& p : s.rows.pieces()) {
            // [P6-33] The scales behind the last key up to its bucket are zeroed: a padded read finds no left over number.
            e.ensure_kv_scale_tail_zeroed(p.seat, p.end(), std::min(e.max_seq, ((p.end() + E::kDeqBucket - 1u) / E::kDeqBucket) * E::kDeqBucket));
            e.ver_deq_pl_valid_hi[p.seat]  = 0u;
            e.slot_deq_pl_valid_hi[p.seat] = core::kept_after(e.slot_deq_pl_valid_hi[p.seat], p, keeps_plain(s, p));
            if (s.rows.one()) e.end_read_shadow_piece(p.seat, s.lent, s.toks, s.ask.head);
            e.last_accepted_h_row[p.seat] = p.last_row();
            e.snapshot_mtp_slot_hidden(p.seat, e.s_h, p.last_row());
            if (!core::log_piece(e.tokens_for_slot(p.seat), p, s.toks)) e.bump_slot_kv_epoch(p.seat);
            if (p.seat == 0u && s.ask.moves_seat0) e.cur_seq_pos = p.end();
        }
        const PromptClock& c = s.clock;
        e.timers.gdn_tpc_ms += c.gate_norm + c.gate;
        e.timers.qsa_tpc_ms += c.q_norm + c.k_norm + c.q_rope + c.k_rope + c.out_gate;
        e.timers.hc_ms += c.norm + c.down + c.silu + c.up + c.mean + c.inject + c.post_a + c.post_m;
        e.timers.moe_shared_ms += c.shared_up + c.shared_act + c.shared_down + c.shared_add;
        if (s.timed) e.print_prompt_breakdown(s.n(), s.rows.pieces()[0].pos, c, s.chains);
    }
};

}  // namespace banz::qwen4
