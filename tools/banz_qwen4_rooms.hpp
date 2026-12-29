// The card memory of a Qwen4 runner, one copy for the one card runner and the TP runner: the rooms of the chats' state,
// the hot rooms of a step (once for `max_m` rows in card memory, once for few rows on the chip), the weights pinned on
// the chip, and the choice between the two sets a step. What a runner has alone it adds to the same room lists.
#pragma once

#include "banz/core/room_list.hpp"
#include "banz/core/scalar.hpp"
#include "banz/core/state/chat_state.hpp"
#include "banz_directwave_spec.hpp"
#include "banz_qwen4_layers.hpp"
#include "banz_qwen4_step_launches.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace banz::qwen4 {

// The rooms a step writes over and over. A runner's own fields ARE one set of these; the other sets are copies.
struct HotRooms {
    uint64_t s_embed = 0, s_h = 0, s_h_norm = 0, s_hc_dn = 0, s_hc_up = 0, s_hc_inj = 0;
    uint64_t s_mixed = 0, s_mixed_f8 = 0, s_mixed_f8_sc = 0, s_sub_out = 0;
    uint64_t s_ple_k = 0, s_ple_v = 0, s_ple_qn = 0, s_ple_gv = 0, s_ple_gvn = 0, s_ple_conv = 0, s_ple_delta = 0;
    uint64_t s_qkvz = 0, s_ab_bf = 0, s_ab_f32 = 0, s_gdn_out = 0;
    uint64_t s_qsa_qg = 0, s_qsa_q = 0, s_qsa_k = 0, s_qsa_v = 0, s_qsa_out = 0, s_qsa_lse = 0;
    uint64_t s_rlogits = 0, s_topk_ids = 0, s_topk_w = 0, s_exp_hist = 0;
    uint64_t s_exp_gu = 0, s_exp_gu_ks = 0;  // _ks: the split products' parts, up to 4 routes a row
    uint64_t s_exp_act = 0, s_exp_act_f8 = 0, s_exp_act_f8_sc = 0, s_exp_outs = 0;
    uint64_t s_sh_gu = 0, s_sh_act = 0, s_sh_out = 0;
    uint64_t s_lm_xf8 = 0, s_lm_xsc = 0;
    uint64_t qsa_k_deq = 0, qsa_v_deq = 0;  // BF16 [K or V width, max_seq * max_batch], shared by the attention layers
};

// Runner needs: card, geom, levers, max_seq, max_batch, max_m, layers_hbm, layers_sram_pin, final_hc_hbm,
// final_hc_sram_pin, layers, final_hc, hot_exp_cache, h2d, d2h, zero_hbm, effective_m_bucket, reset_kv_qpatch_only and
// whether any KV patch is ready; kInputF8: the FP8 inputs have rooms of their own, kInputPad: spare bytes behind them.
template <class E>
class Rooms : public HotRooms {
  public:
    uint64_t gdn_conv_state[kGdnLayers]{};  // BF16 [qkv width, 3, max_batch]
    uint64_t gdn_conv_cow[kGdnLayers]{};    // BF16 [qkv width, 3, copy on write slots]
    uint64_t gdn_ssm_state[kGdnLayers]{};   // FP32 [128, 128, heads, state slots]
    uint64_t ple_conv_state = 0;            // BF16 [8192, 9, max_batch]
    uint64_t qsa_k_int4[kQsaLayers]{}, qsa_v_int4[kQsaLayers]{};    // packed K and V [row bytes, max_seq * max_batch]
    uint64_t qsa_k_scale[kQsaLayers]{}, qsa_v_scale[kQsaLayers]{};  // their scales [row bytes, max_seq * max_batch]

    HotRooms hbm_scratch_vas{}, sram_decode_vas{};
    bool     sram_active = false, sram_kv_deq_active = false, active_scratch_is_sram = false, kv_qpatch_is_sram = false;
    bool     sram_overlay_dirty_from_flash = false, hot_exp_cache_active = false;
    uint32_t sram_hot_max_t = 0u, sram_pinned_tensors = 0u;
    uint64_t sram_used_bytes = 0, sram_pin_base_va = 0, sram_pinned_bytes = 0, sram_ovl_base_va = 0, sram_ovl_bytes = 0;
    uint64_t sram_free_tail_va = 0, sram_free_tail_bytes = 0, sram_prefill_flash_va = 0, sram_prefill_flash_bytes = 0;

    // A chat's recurrent state: every linear attention layer's matrix, which a step writes to another of the chat's
    // places, and the last rows of its convolution, then the n gram layer's.
    static constexpr uint64_t kPleConvBytes = uint64_t(shape::kHidden4) * 9u * 2u;
    core::state::StateLayout chat_state() const {
        const auto& g = engine_().geom;
        return core::state::StateLayout({{"gdn_ssm", gdn_ssm_state, 128ULL * 128u * g.gdn_v_heads * 4u, true},
                                         {"gdn_conv", gdn_conv_state, uint64_t(g.gdn_qkv_dim) * 3u * 2u, false},
                                         {"ple_conv", {&ple_conv_state, 1u}, kPleConvBytes, false}});
    }

    // ---- rooms ----
    struct StateSizes {
        uint64_t conv_slots, ssm_slots;  // recurrent slots of all chats
        uint64_t pack, scale;            // bytes a token of packed K (or V) and of its scales
        uint64_t deq;                    // bytes of each unpacked room, 0 = none
    };
    void add_state_rooms(core::RoomList& r, const StateSizes& s) {
        const E&       e    = engine_();
        const uint64_t conv = uint64_t(e.geom.gdn_qkv_dim) * 3u * 2u, tokens = uint64_t(e.max_seq) * e.max_batch;
        for (uint32_t i = 0; i < kGdnLayers; ++i) {
            r.add(conv * e.max_batch, gdn_conv_state[i]);
            r.add(conv * s.conv_slots, gdn_conv_cow[i]);
            r.add(128ULL * 128u * e.geom.gdn_v_heads * 4u * s.ssm_slots, gdn_ssm_state[i]);
        }
        r.add(kPleConvBytes * e.max_batch, ple_conv_state);
        for (uint32_t i = 0; i < kQsaLayers; ++i) {
            r.add(s.pack * tokens, qsa_k_int4[i]);
            r.add(s.scale * tokens, qsa_k_scale[i]);
            r.add(s.pack * tokens, qsa_v_int4[i]);
            r.add(s.scale * tokens, qsa_v_scale[i]);
        }
        qsa_k_deq = qsa_v_deq = 0u;
        if (s.deq == 0u) return;
        r.add(s.deq, qsa_k_deq);
        r.add(s.deq, qsa_v_deq);
    }

    // The hot rooms for `m` rows in four parts, so that a runner can put rooms of its own between them.
    static void add_stream_rooms(core::RoomList& r, HotRooms& v, uint64_t m) {
        const auto row = row_of(r, m);
        row(shape::kHidden * 2u, v.s_embed);
        row(shape::kHidden4 * 2u, v.s_h, v.s_h_norm);
        row(shape::kHcLowRank * 2u, v.s_hc_dn);
        row(shape::kHidden4 * 2u, v.s_hc_up);
        row(shape::kHcCount * 2u, v.s_hc_inj);
        row(shape::kHidden * 2u, v.s_mixed);
    }
    static void add_block_rooms(core::RoomList& r, HotRooms& v, uint64_t m) {
        if constexpr (E::kInputF8) {
            r.add(m * shape::kHidden + E::kInputPad, v.s_mixed_f8);
            r.add(m * 4u, v.s_mixed_f8_sc);
        }
        r.add(m * shape::kHidden * 2u, v.s_sub_out);
    }
    void add_mixer_rooms(core::RoomList& r, HotRooms& v, uint64_t m) const {
        const auto  row = row_of(r, m);
        const auto& g   = engine_().geom;
        row(shape::kHidden4 * 2u, v.s_ple_k);
        row(shape::kHidden * 2u, v.s_ple_v);
        row(shape::kHidden4 * 2u, v.s_ple_qn, v.s_ple_gv, v.s_ple_gvn, v.s_ple_conv, v.s_ple_delta);
        row(g.gdn_qkvz_dim * 2u, v.s_qkvz);
        row(g.gdn_ab_dim * 2u, v.s_ab_bf);
        row(g.gdn_ab_dim * 4u, v.s_ab_f32);
        row(g.gdn_z_dim * 2u, v.s_gdn_out);
        row(g.qsa_qg_dim * 2u, v.s_qsa_qg);
        row(g.qsa_q_dim * 2u, v.s_qsa_q);
        row(g.qsa_kv_dim * 2u, v.s_qsa_k, v.s_qsa_v);
        row(g.qsa_q_dim * 2u, v.s_qsa_out);
        row(g.qsa_q_heads * 4u, v.s_qsa_lse);
    }
    static void add_route_rooms(core::RoomList& r, HotRooms& v, uint64_t m) {
        row_of(r, m)(shape::kNumExperts * 2u, v.s_rlogits);
        row_of(r, m)(shape::kTopK * 4u, v.s_topk_ids, v.s_topk_w);
    }
    // `split_rows` rows take the split products' parts.
    void add_expert_rooms(core::RoomList& r, HotRooms& v, uint64_t m, uint64_t split_rows) const {
        const auto     row = row_of(r, m);
        const uint32_t up = engine_().geom.moe_gate_up, inter = engine_().geom.moe_inter;
        r.add(shape::kNumExperts * 4u, v.s_exp_hist);
        row(shape::kTopK * up * 2u, v.s_exp_gu);
        r.add(split_rows * shape::kTopK * 4u * up * 2u, v.s_exp_gu_ks);
        row(shape::kTopK * inter * 2u, v.s_exp_act);
        if constexpr (E::kInputF8) {
            row(shape::kTopK * inter, v.s_exp_act_f8);
            row(shape::kTopK * 4u, v.s_exp_act_f8_sc);
        }
        row(shape::kTopK * shape::kHidden * 2u, v.s_exp_outs);
        row(up * 2u, v.s_sh_gu);
        row(inter * 2u, v.s_sh_act);
        row(shape::kHidden * 2u, v.s_sh_out);
        if constexpr (!E::kInputF8) {
            row(shape::kHidden, v.s_lm_xf8);
            row(4u, v.s_lm_xsc);
        }
    }

    // Static index tables: entry (r, c) of `rows` times `cols` is f(r, c).
    template <class F>
    bool upload_table(uint64_t va, uint32_t rows, uint32_t cols, F f) {
        std::vector<int32_t> t(size_t(rows) * cols);
        for (uint32_t r = 0; r < rows; ++r)
            for (uint32_t c = 0; c < cols; ++c) t[size_t(r) * cols + c] = int32_t(f(r, c));
        return engine_().h2d(va, t.data(), t.size() * 4u);
    }

    // ---- the set in use ----
    void apply_scratch_vas(const HotRooms& v, bool is_sram) noexcept {
        static_cast<HotRooms&>(*this) = v;
        if constexpr (requires(E& e) { e.sub_out_in_sram; }) engine_().sub_out_in_sram = is_sram && v.s_sub_out != engine_().s_sub_out_hbm;
        active_scratch_is_sram = is_sram;
    }
    // The fields as they are now are the card memory's set.
    void keep_hbm_rooms() noexcept {
        hbm_scratch_vas        = static_cast<const HotRooms&>(*this);
        active_scratch_is_sram = kv_qpatch_is_sram = false;
    }
    // The chip's set when the products' row count (the baked one that holds `rows`) fits it. A prompt pass may have
    // written over the chip's rooms: they are cleared before their next use, and stay unused when that fails.
    void select_scratch_for_rows(uint32_t rows, bool force_hbm = false) noexcept {
        E&             e    = engine_();
        const uint32_t m    = e.effective_m_bucket(rows);
        bool           want = sram_active && !force_hbm && m > 0u && m <= sram_hot_max_t && sram_decode_vas.s_h != 0u;
        if (want && !active_scratch_is_sram && sram_overlay_dirty_from_flash && sram_ovl_base_va != 0u && sram_ovl_bytes > 0u) {
            want = e.zero_hbm(sram_ovl_base_va, sram_ovl_bytes);
            if (want) sram_overlay_dirty_from_flash = false;
        }
        if (want != active_scratch_is_sram) apply_scratch_vas(want ? sram_decode_vas : hbm_scratch_vas, want);
        if (kv_qpatch_is_sram != active_scratch_is_sram && e.any_kv_qpatch_ready()) e.reset_kv_qpatch_only();
        kv_qpatch_is_sram = active_scratch_is_sram;
    }

    // ---- the chip's memory ----
    // Lays the hot rooms for `rows` rows at `base` and returns their bytes.
    uint64_t compute_hot_overlay_layout(uint64_t base, uint32_t rows, HotRooms* out = nullptr) const {
        HotRooms       v{};
        core::RoomList r;
        const uint64_t m = std::max(1u, rows);
        add_stream_rooms(r, v, m);
        add_block_rooms(r, v, m);
        add_mixer_rooms(r, v, m);
        add_route_rooms(r, v, m);
        add_expert_rooms(r, v, m, std::max(engine_().max_batch, 8u));
        if (out != nullptr) {
            r.place(core::scalar::align_up(base, 256ULL));
            *out = v;
        }
        return r.bytes();
    }
    void clear_sram_plan() noexcept {
        sram_active = sram_kv_deq_active = hot_exp_cache_active = false;
        sram_hot_max_t = sram_pinned_tensors = 0u;
        sram_used_bytes = sram_pinned_bytes = sram_free_tail_va = sram_free_tail_bytes = 0u;
        sram_prefill_flash_va = sram_prefill_flash_bytes = 0u;
    }
    // Writes a pattern to the chip at `va` and reads it back.
    bool sram_answers(uint64_t va) {
        uint32_t w[64], back[64]{};
        for (uint32_t i = 0; i < 64u; ++i) w[i] = 0xB4170000u ^ (i * 0x9E3779B9u);
        return engine_().h2d(va, w, sizeof(w)) && engine_().d2h(back, va, sizeof(back)) && std::memcmp(w, back, sizeof(w)) == 0;
    }

    // Copies weights a token reads to the chip, one behind the other, while they fit.
    struct Pins {
        uint64_t             next, limit;
        std::vector<uint8_t> tmp{};
    };
    void pin_weight(Pins& p, uint64_t& dst, uint64_t src, uint64_t bytes) {
        const uint64_t room = core::scalar::align_up(bytes, 256ULL);
        if (src == 0u || p.next + room > p.limit) return;
        p.tmp.resize(size_t(bytes));
        if (!engine_().d2h(p.tmp.data(), src, bytes) || !engine_().h2d(p.next, p.tmp.data(), bytes)) return;
        dst = p.next;
        p.next += room;
        sram_pinned_bytes += room;
        ++sram_pinned_tensors;
    }
    void pin_norms(Pins& p) {
        E&          e = engine_();
        const auto& g = e.geom;
        pin_weight(p, e.final_hc_sram_pin.hc_norm, e.final_hc_hbm.hc_norm, shape::kHidden4 * 2ULL);
        for (uint32_t l = 0; l < shape::kNumLayers; ++l) {
            auto&       to   = e.layers_sram_pin[l];
            const auto& from = e.layers_hbm[l];
            pin_weight(p, to.attn_hc.hc_norm, from.attn_hc.hc_norm, shape::kHidden4 * 2ULL);
            pin_weight(p, to.mlp_hc.hc_norm, from.mlp_hc.hc_norm, shape::kHidden4 * 2ULL);
            pin_weight(p, to.sh_expert_gate, from.sh_expert_gate, shape::kHidden * 2ULL);
            if (!from.is_qsa) {
                pin_weight(p, to.gdn_norm, from.gdn_norm, 128ULL * 2u);
                pin_weight(p, to.gdn_a_log_f32, from.gdn_a_log_f32, g.gdn_v_heads * 4ULL);
                pin_weight(p, to.gdn_dt_bias_f32, from.gdn_dt_bias_f32, g.gdn_v_heads * 4ULL);
                pin_weight(p, to.gdn_conv_t, from.gdn_conv_t, uint64_t(g.gdn_qkv_dim) * 4u * 2u);
            } else {
                pin_weight(p, to.qsa_q_norm, from.qsa_q_norm, 256ULL * 2u);
                pin_weight(p, to.qsa_k_norm, from.qsa_k_norm, 256ULL * 2u);
            }
        }
    }
    void pin_products(Pins& p, bool inject, uint64_t router_limit) {
        E& e = engine_();
        for (uint32_t l = 0; inject && l < shape::kNumLayers; ++l) {
            constexpr uint64_t bytes = uint64_t(shape::kHcCount) * shape::kHidden4 * 2u;
            pin_weight(p, e.layers_sram_pin[l].attn_hc.w_inj, e.layers_hbm[l].attn_hc.w_inj, bytes);
            pin_weight(p, e.layers_sram_pin[l].mlp_hc.w_inj, e.layers_hbm[l].mlp_hc.w_inj, bytes);
        }
        for (uint32_t l = 0; l < shape::kNumLayers; ++l)
            if (!e.layers_hbm[l].is_qsa)
                pin_weight(p, e.layers_sram_pin[l].gdn_ab, e.layers_hbm[l].gdn_ab, uint64_t(e.geom.gdn_ab_dim) * shape::kHidden * 2u);
        p.limit = std::min(p.limit, router_limit);
        for (uint32_t l = 0; l < shape::kNumLayers; ++l)
            pin_weight(p, e.layers_sram_pin[l].router_w, e.layers_hbm[l].router_w, uint64_t(shape::kNumExperts) * shape::kHidden * 2u);
    }

    // Opens the hot rooms laid at `base` (their `bytes`, then the unpacked K and V when they fit) and what is behind them.
    bool open_overlay(uint64_t base, uint64_t bytes, uint32_t rows, uint64_t deq_bytes, bool deq_fits) {
        const E&       e    = engine_();
        const uint64_t stop = e.card.sram_base_addr() + e.card.sram_size_bytes();
        uint64_t       end  = base + bytes;
        sram_kv_deq_active  = deq_fits && deq_bytes > 0u && end + 2u * deq_bytes <= stop;
        sram_decode_vas.qsa_k_deq = sram_kv_deq_active ? end : hbm_scratch_vas.qsa_k_deq;
        sram_decode_vas.qsa_v_deq = sram_kv_deq_active ? end + deq_bytes : hbm_scratch_vas.qsa_v_deq;
        if (sram_kv_deq_active) end += 2u * deq_bytes;
        if (end > stop || !engine_().zero_hbm(base, end - base)) return false;
        sram_active                   = true;
        sram_overlay_dirty_from_flash = false;
        sram_hot_max_t                = rows;
        sram_ovl_base_va = sram_prefill_flash_va = base;
        sram_ovl_bytes = sram_used_bytes = end - base;
        sram_prefill_flash_bytes         = stop - base;
        if (end < stop) {
            sram_free_tail_va    = end;
            sram_free_tail_bytes = stop - end;
        }
        apply_scratch_vas(sram_decode_vas, true);
        return true;
    }
    // A cache of often used experts in what the hot rooms leave free, when that is asked for and holds 3 MiB.
    bool open_hot_experts() {
        E& e = engine_();
        if (!e.levers.sram_hot_expert_pin || sram_free_tail_bytes < (3ULL << 20)) return false;
        const uint64_t base = e.card.sram_base_addr();
        std::string    err;
        hot_exp_cache_active = e.hot_exp_cache.init(
            ::banz::spec::SramHotExpertConfig::qwen4_1_5mib(base, e.card.sram_size_bytes(), sram_free_tail_bytes, sram_free_tail_va - base), &err);
        return hot_exp_cache_active;
    }
    // Without the chip's rooms: pinned weights go back to card memory, the whole chip is free for prompt passes.
    void close_overlay(bool chip_wanted) {
        E& e = engine_();
        if (sram_pinned_bytes > 0u) {
            sram_pinned_bytes = sram_pin_base_va = 0u;
            sram_pinned_tensors = 0u;
            e.layers = e.layers_sram_pin = e.layers_hbm;
            e.final_hc = e.final_hc_sram_pin = e.final_hc_hbm;
        }
        const uint64_t base = ::ge::kGaudi2SramBaseAddr + ::ge::kSramReservedBottom, stop = e.card.sram_base_addr() + e.card.sram_size_bytes();
        if (!chip_wanted || e.card.sram_size_bytes() <= ::ge::kSramReservedBottom || base >= stop) return;
        sram_free_tail_va = sram_prefill_flash_va = base;
        sram_free_tail_bytes = sram_prefill_flash_bytes = stop - base;
    }

  private:
    E&       engine_() noexcept { return static_cast<E&>(*this); }
    const E& engine_() const noexcept { return static_cast<const E&>(*this); }

    // Adds a room of `width` bytes a row for each address named.
    static auto row_of(core::RoomList& r, uint64_t m) {
        return [&r, m](uint64_t width, auto&... va) { (r.add(m * width, va), ...); };
    }
};

}  // namespace banz::qwen4
