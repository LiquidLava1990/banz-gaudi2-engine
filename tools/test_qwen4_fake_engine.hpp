// SPDX-License-Identifier: Apache-2.0
// A recording stand in of Qwen4's one card engine (Qwen4FastEngine in banz_qwen4_runner.cpp) for host tests: the same
// names and arguments, no card. A chat's rows are a function of its first prompt token and its length: the greedy
// token leads, four others are near it, so a draw depends on its settings, step and scale. Every row is checked against
// the seat's history and every drafter read against the rows the last call tapped; each call writes one line.
#pragma once

#include "banz/core/drafts/spec_write_stats.hpp"
#include "banz/core/draft_pay.hpp"
#include "banz/core/sampling/penalty.hpp"
#include "banz/core/sampling/row_sampler.hpp"
#include "banz/core/steer/steer_session.hpp"
#include "banz/qwen4_long_batch.hpp"
#include "banz/qwen_vision.hpp"
#include "banz/step_wait_stats.hpp"
#include "test_qwen4_tp_fake_cluster.hpp"

#include <array>
#include <numeric>
#include <optional>

namespace fake_q4 {

using fake_tp::kEnd;
using fake_tp::kVocab;
using fake_tp::reply;
namespace p3 = banz_qwen4_p3;

inline constexpr uint32_t kSeats = 8u;
inline constexpr uint32_t kPiece = 4096u;
inline constexpr float    kScale = 0.5f;  // the FP8 head's row scale: the raw rows are twice the logits

// The levers of a live start.
template <class Lv>
void live_levers(Lv& l) {
    l.drafter_mode              = "dflash2";
    l.batched_dflash2_serve     = l.spec_sampled_verify = l.fused_spec_sampled = l.fused_spec_any_slot = true;
    l.batched_dflash2_max_b     = 8u;
    l.dflash2_early_tap_overlap = l.mixed_prefill_decode = l.mixed_keep_df2 = l.fair_mixed_steps = true;
    l.mixed_piggyback_tokens    = 4096u;
    l.prefill_shortest_first    = l.df2_yield_to_prefix = l.batch_prefill_serve = l.kv_quant_idx = true;
    l.prefix_prefill_skip       = l.system_prefix_checkpoint = l.lm_head_fp8 = l.device_topk_sample = true;
    l.row_sampler               = true;
    l.dflash2_block_size        = 8u;
    l.prefill_chunk             = kPiece;
}

struct Levers {
    std::string drafter_mode, reasoning_effort = "high";
    bool batched_dflash2_serve = false, spec_sampled_verify = false, fused_spec_sampled = false, fused_spec_any_slot = false;
    bool dflash2_early_tap_overlap = false, mixed_prefill_decode = false, mixed_keep_df2 = false, fair_mixed_steps = false;
    bool prefill_shortest_first = false, df2_yield_to_prefix = false, batch_prefill_serve = false, kv_quant_idx = false;
    bool prefix_prefill_skip = false, system_prefix_checkpoint = false, lm_head_fp8 = false, device_topk_sample = false;
    bool row_sampler = false, preserve_thinking = true, async_host_pipeline = true;
    bool perslot_spec_ctrl = false, spec_megachain_k1 = false, async_step_ring = false, prompt_lookup_fastpath = false;
    bool prefill_pool_trim = false, dflash2_block_size_auto = false;
    uint32_t batched_dflash2_max_b = 0u, mixed_piggyback_tokens = 0u, dflash2_block_size = 8u, prefill_chunk = 0u;
    uint32_t prefill_interleave_slice = 256u, mtp_draft_k = 2u;
    float    mtp_conf_threshold = 0.5f;
    bool        effective_batch_prefill_allow_sys_ckpt() const { return true; }
    bool        effective_compact_slot_decode() const { return true; }
    uint32_t    effective_prefix_ckpt_min_tokens() const { return 0u; }
    std::string effective_drafter_mode() const { return drafter_mode; }
    std::string to_json() const { return "{\"fake\":1}"; }
};

struct Saved {
    std::vector<int32_t> toks;
    bool                 ring  = false;
    uint32_t             seat  = 0u;
    uint64_t             epoch = 0u;
};

// The saved prefixes; a seat's state holds one while the seat's epoch and first tokens are still its.
struct Prefixes {
    std::map<std::string, Saved, std::less<>> saved;
    uint64_t                                  next = 0u;

    uint64_t alloc_checkpoint_id(uint64_t) { return ++next; }
    size_t   evict_by_id(std::string_view id) {
        const auto at = saved.find(id);
        return at == saved.end() ? 0u : (saved.erase(at), 1u);
    }
    size_t   size() const { return saved.size(); }
    uint64_t evictions() const { return 0u; }
    bool has_exact_match(const int32_t* ids, size_t n, uint64_t epoch, uint32_t, uint32_t, bool ring, uint32_t) const {
        return std::any_of(saved.begin(), saved.end(), [&](const auto& kv) {
            const Saved& s = kv.second;
            return s.epoch == epoch && s.toks.size() == n && (s.ring || !ring) && std::equal(s.toks.begin(), s.toks.end(), ids);
        });
    }
    template <class Live>
    int32_t pick_best_idle_slot(const int32_t* ids, size_t n, uint64_t idle, uint32_t seats, Live&& live, uint32_t, uint32_t,
                                bool ring, uint32_t, std::string_view, size_t) const {
        const Saved* best = nullptr;
        for (const auto& [id, s] : saved) {
            const bool fits = s.seat < seats && ((idle >> s.seat) & 1u) != 0u && (s.ring || !ring) && s.toks.size() < n &&
                              std::equal(s.toks.begin(), s.toks.end(), ids) && live(s.seat, s.epoch, s.toks);
            if (fits && (best == nullptr || s.toks.size() > best->toks.size())) best = &s;
        }
        return best == nullptr ? -1 : int32_t(best->seat);
    }
};

// What both fake engines of the tests have alike: the parts of the engine that count or are off.
struct Parts {
    static constexpr uint32_t kDf2BlockSize = 8u, kDf2MaxBlockSize = 16u;
    struct DirectFusedSpecSampleOpts {
        bool                                    enabled = false;
        p3::SamplingParams                      sampling{};
        uint64_t                                emitted_base = 0ULL;
        const banz_penalty::SlotPenaltyTracker* pen_tracker  = nullptr;
        const std::vector<int32_t>*             tok_counts   = nullptr;
    };
    struct DirectFusedSpecResult {
        uint32_t acc = 1u, raw_acc = 1u;
        int32_t  bonus = 0;
        uint32_t new_pos = 0u;
        int32_t  stop_reason = 0;
        bool     next_valid = false, sampled = false;
        double   gpu_ms = 0.0;
        std::array<double, kDf2MaxBlockSize> probs{};
        std::array<bool, kDf2MaxBlockSize>   score_nan{};
    };
    banz::qwen4::long_batch::Rule                long_rule;
    banz::qwen4::idx_rule::Coverage              idx_rule_covered{};
    std::optional<banz::core::draft_pay::Switch> draft_pay;
    std::unique_ptr<banz::StepWaitStats>         step_waits;
    banz::spec::WriteStepStats                   write_stats{};
    std::shared_ptr<banz::core::steer::Chats>    steer_chats;
    struct {
        uint64_t host_steps = 0u;
    } row_stats;
    uint64_t s_logits = 16u;
    bool     kv_direct_int4_layout = false;

    void     log_scal_stats_every(double, const char*) {}
    void     note_mixed_plan(bool, const char*) {}
    void     evict_pinned_prefix_by_id(std::string_view) {}
    bool     drain_pending_shadow_prefix_ckpt() { return true; }
    bool     vis_encode(uint32_t, const std::vector<int32_t>&, const std::vector<banz::qvis::Image>&, std::string&) { return true; }
    uint64_t valid_decode_mme_bucket_mask() const { return 0x11EULL; }
    uint32_t decode_kv_bucket(uint32_t rows) const { return (rows + 511u) / 512u * 512u; }
    static constexpr bool can_pad_decode_with_kv_quant_idx(bool on, bool elf, uint32_t, uint32_t) { return on && elf; }
    static bool top64_exact_eligible(const p3::SamplingParams& sp, bool mask, bool fp8) {
        return !mask && !fp8 && !sp.has_penalties() && banz::rows::top64_eligible(banz::rows::row_setting_from(sp));
    }
};

template <class Lv = Levers>
struct Engine : Parts {

    Lv       levers;
    uint32_t max_batch = kSeats, max_seq = 65536u, max_m = 4096u, df2_max_pos = 65536u, cur_seq_pos = 0u;
    bool     df2_ready = true, capture_prefill_taps = false, prefix_shadow_pending = false, has_topk64 = true;
    bool     has_kv_quant_idx = true, last_verify_direct = false;
    uint32_t df2_ring_pos_seq0 = 0u, last_decode_lm_scales_B = 0u;
    std::array<uint32_t, 32> df2_ring_pos_slot{};
    std::array<float, 32>    last_decode_lm_scales{};
    std::array<uint8_t, 32>  slot_gdn_is_tile4{};
    uint64_t s_mixed_f8_sc = 32u;
    float    lm_head_w_f8_scale = 2.0f;
    struct {
        uint64_t s_mixed_f8_sc = 48u;
    } hbm_scratch_vas;
    struct {
        bool poisoned = false, ready = true;
    } async_stream;
    struct {
        bool gone = false;
        bool poisoned() const { return gone; }
    } card;
    struct {
        bool     on = true;
        bool     fused_spec_enabled() const { return on; }
        bool     fused_spec_narrow() const { return false; }
        bool     uses_lm_head_fp8(uint32_t) const { return false; }
    } direct_decode_;
    struct {
        Engine* e = nullptr;
        void    invalidate_slot(uint32_t s) { e->say("index off s" + std::to_string(s)); }
    } idx_arena;
    Prefixes                                  prefix_cache;
    bool                                      patched = false, card_rows = false;  // runtime patch; row sampler ready
    std::vector<std::string>                  calls;
    uint64_t                                  bad = 0u;  // rows out of place, a drafter out of step
    std::function<void()>                     first_call;  // before a wave's first forward

    explicit Engine(const Lv& lv = live()) : levers(lv) { idx_arena.e = this; }
    static Lv live() {
        Lv l;
        live_levers(l);
        return l;
    }
    void say(const std::string& s) { calls.push_back(s); }
    static std::string at(uint32_t seat, uint32_t pos) { return " s" + std::to_string(seat) + " @" + std::to_string(pos); }

    uint32_t effective_prefill_chunk_for(const Lv&, uint32_t) const { return kPiece; }
    uint64_t estimate_free_hbm_bytes() const { return 1ULL << 30; }
    uint32_t effective_m_bucket(uint32_t m) const { return m <= max_m ? m : 0u; }
    bool     use_lm_head_fp8_for(uint32_t, uint32_t) const { return levers.lm_head_fp8; }
    bool     vis_admit(uint32_t s, size_t, const std::vector<banz::qvis::Image>& images, std::string&) {
        if (!images.empty()) say("pictures " + std::to_string(images.size()) + " s" + std::to_string(s));
        return true;
    }
    bool steers() const { return patched && !steer_chats; }
    void steer_seat(uint32_t s, bool on, bool in_think) {
        say("steer s" + std::to_string(s) + (on ? " on" : " off") + (in_think ? " thinks" : ""));
    }
    void idle_trim() { say("trim"); }
    bool serves_mtp() const { return true; }
    bool reset_mtp_slot_kv(uint32_t s) { return (say("mtp off s" + std::to_string(s)), true); }

    // Warm chains: a lone step on every seat, and whole batches of 8.
    bool     has_cached_decode_pchain_bucket(uint32_t b, uint32_t, uint32_t) const { return b == 1u || b == 8u; }
    uint64_t cached_decode_bucket_mask(uint32_t) const { return (1ULL << 1u) | (1ULL << 8u); }

    bool reset_single_slot(uint32_t s) {
        say("reset s" + std::to_string(s));
        ++epoch_[s];
        hist_[s].clear();
        ring_[s] = 0u;
        if (s == 0u) cur_seq_pos = 0u;
        return true;
    }

    bool forward_prefill(const std::vector<int32_t>& toks, int32_t& next, std::vector<uint16_t>* full, bool last, uint32_t s,
                         int32_t pos0, std::vector<uint16_t>* vals, std::vector<int32_t>* ids, const void*) {
        started();
        const uint32_t pos = pos0 < 0 ? cur_seq_pos : uint32_t(pos0);
        say("read" + at(s, pos) + " +" + std::to_string(toks.size()) + (last ? " last" : "") + (full != nullptr ? " rows" : "") +
            (vals != nullptr ? " top" : "") + (capture_prefill_taps ? " taps" : ""));
        taps_.clear();
        take(s, pos, toks.data(), uint32_t(toks.size()), capture_prefill_taps ? 0 : -1);
        if (!last) return true;
        plen_[s] = hist_[s].size();
        next     = reply_of(s);
        if (full != nullptr) *full = row_of(next, 1.0f);
        best(vals, ids, {next});
        return true;
    }

    bool forward_decode_batch(const int32_t* in, uint32_t n, int32_t* out, const uint32_t* pos, const uint32_t* seats,
                              std::vector<uint16_t>* full, bool skip, uint64_t dummy, bool, std::vector<uint16_t>* vals,
                              std::vector<int32_t>* ids, const void*, banz::rows::RowJob* job) {
        started();
        std::string          line = "write";
        std::vector<int32_t> next(n, 0);
        const float          raw = levers.lm_head_fp8 ? 1.0f / kScale : 1.0f;
        if (full != nullptr) full->clear();
        for (uint32_t i = 0u; i < n; ++i) {
            const uint32_t s = seats != nullptr ? seats[i] : i;
            const bool     pad = ((dummy >> i) & 1u) != 0u;
            line += pad ? " pad" : at(s, pos[i]);
            if (!pad) {
                take(s, pos[i], &in[i], 1u, -1);
                next[i] = reply_of(s);
            }
            out[i] = skip ? -1 : next[i];
            if (full != nullptr) add(*full, row_of(next[i], raw));
        }
        last_decode_lm_scales_B = n;
        last_decode_lm_scales.fill(levers.lm_head_fp8 ? kScale : 1.0f);
        best(vals, ids, next);
        draw_job(job, next);
        say(line + (full != nullptr ? " rows" : "") + (vals != nullptr ? " top" : "") + (job != nullptr ? " job" : "") +
            (skip ? " no greedy" : ""));
        return true;
    }

    bool forward_prefill_batch(const std::vector<int32_t>& flat, const std::vector<uint32_t>& seats, const std::vector<uint32_t>& lens,
                               const std::vector<uint32_t>& pos, std::vector<int32_t>& next, std::vector<uint16_t>* full, bool,
                               std::vector<uint16_t>* vals, std::vector<int32_t>* ids, const void*, uint32_t tapped) {
        started();
        std::string line = "together";
        uint32_t    off  = 0u;
        taps_.clear();
        next.assign(seats.size(), 0);
        if (full != nullptr) full->clear();
        for (size_t b = 0u; b < seats.size(); ++b) {
            const uint32_t s = seats[b];
            line += at(s, pos[b]) + " +" + std::to_string(lens[b]);
            if (lens[b] > 1u || pos[b] == 0u) plen_[s] = size_t(pos[b]) + lens[b];
            take(s, pos[b], &flat[off], lens[b], off < tapped ? int32_t(off) : -1);
            off += lens[b];
            next[b] = reply_of(s);
            if (full != nullptr) add(*full, row_of(next[b], 1.0f));
        }
        best(vals, ids, next);
        say(line + (full != nullptr ? " rows" : "") + (vals != nullptr ? " top" : "") +
            (tapped > 0u ? " taps " + std::to_string(tapped) : ""));
        return true;
    }

    bool df2_draft_block(uint32_t n, const int32_t* anchors, const int32_t* pos, int32_t* out, bool,
                         uint32_t rows, const uint32_t* seats) {
        std::string line = "draft";
        for (uint32_t b = 0u; b < n; ++b) {
            const uint32_t s = seats != nullptr ? seats[b] : b;
            line += at(s, uint32_t(pos[b])) + "x" + std::to_string(rows);
            bad += uint32_t(pos[b]) != hist_[s].size() || ring_[s] != uint32_t(pos[b]) ? 1u : 0u;
            block(s, anchors[b], rows, out + size_t(b) * rows);
        }
        say(line);
        return true;
    }
    bool forward_verify_block(const int32_t* toks, uint32_t n, const uint32_t* pos, int32_t* out, bool taps, bool early, double*,
                              uint32_t rows, std::vector<uint16_t>* full, uint32_t seat0, bool skip, bool, banz::rows::RowJob* job,
                              const uint32_t* seats = nullptr) {
        std::string line = "check";
        taps_.clear();
        if (full != nullptr) full->clear();
        std::vector<int32_t> next;
        const float          raw = levers.lm_head_fp8 ? 1.0f / kScale : 1.0f;
        for (uint32_t b = 0u; b < n; ++b) {
            const uint32_t s = n == 1u ? seat0 : seats != nullptr ? seats[b] : b;
            line += at(s, pos[b]) + "x" + std::to_string(rows);
            bad += pos[b] != hist_[s].size() || toks == nullptr ? 1u : 0u;
            for (uint32_t r = 0u; r < rows; ++r) {
                const int32_t t = reply(hist_[s][0], pos[b] + r + 1u, plen_[s]);
                next.push_back(t);
                out[b * rows + r] = skip ? -1 : t;
                if (full != nullptr) add(*full, row_of(t, raw));
                if (taps) taps_[{s, pos[b] + r}] = b * rows + r;
            }
            if (early) ring_[s] = pos[b] + rows;
        }
        draw_job(job, next);
        say(line + (taps ? " taps" : "") + (early ? " reads" : "") + (full != nullptr ? " rows" : "") + (job != nullptr ? " job" : "") +
            (skip ? " no greedy" : ""));
        return true;
    }
    bool df2_ingest_ctx(uint32_t n, const int32_t* pos, const int32_t* seq, bool one, bool, uint32_t off = 0u) {
        std::string line = "ring";
        for (uint32_t i = 0u; i < n; ++i) {
            const uint32_t s  = one || seq == nullptr ? 0u : uint32_t(seq[i]);
            const auto     it = taps_.find({s, uint32_t(pos[i])});
            bad += it == taps_.end() || it->second != off + i || ring_[s] != uint32_t(pos[i]) ? 1u : 0u;
            ring_[s] = uint32_t(pos[i]) + 1u;
            if (i == 0u || (seq != nullptr && !one && seq[i] != seq[i - 1u])) line += at(s, uint32_t(pos[i]));
        }
        say(line + " +" + std::to_string(n));
        return true;
    }
    bool commit_verify_rollback(uint32_t n, uint32_t* pos, const uint32_t* kept, const int32_t* toks, uint32_t rows, uint32_t seat0 = 0u,
                                const uint32_t* seats = nullptr) {
        std::string line = "keep";
        for (uint32_t b = 0u; b < n; ++b) {
            const uint32_t s = n == 1u ? seat0 : seats != nullptr ? seats[b] : b;
            line += at(s, pos[b]) + " " + std::to_string(kept[b]) + "/" + std::to_string(rows);
            hist_[s].insert(hist_[s].end(), toks + b * rows, toks + b * rows + kept[b]);
            covered(s, pos[b], kept[b]);
            pos[b] += kept[b];
            ring_[s] = std::min(ring_[s], pos[b]);
        }
        say(line);
        return true;
    }
    // Declines a block near the token budget, as the engine; draws with the chat's settings when asked.
    bool run_direct_fused_spec_cycle(uint32_t s, uint32_t& pos, const int32_t* blk, uint32_t budget, bool, bool,
                                     DirectFusedSpecResult& res, int32_t* next, bool& declined, uint32_t rows,
                                     const DirectFusedSpecSampleOpts* draw) {
        const bool drawn = draw != nullptr && draw->enabled;
        declined = budget < rows || (drawn && draw->sampling.top_k >= 64) || (drawn && draw->sampling.top_k <= 0 && draw->sampling.top_p < 1.0f);
        std::string line = std::string(declined ? "declined" : "cycle") + at(s, pos) + "x" + std::to_string(rows);
        if (drawn) {
            line += " draws from " + std::to_string(draw->emitted_base);
            if (draw->pen_tracker != nullptr) line += " counts " + std::to_string(held(*draw->pen_tracker));
        }
        say(line);
        if (declined) return false;
        bad += pos != hist_[s].size() || ring_[s] != pos ? 1u : 0u;
        res      = DirectFusedSpecResult{};
        res.acc  = 0u;
        for (bool on = true; on;) {
            const int32_t t = reply(hist_[s][0], pos + res.acc + 1u, plen_[s]);
            res.bonus       = t;
            res.probs[res.acc] = 1.0;
            if (drawn) {
                const auto row = row_of(t, 1.0f);
                const auto r   = p3::host_sample_bf16_logits(row.data(), kVocab, draw->sampling, nullptr, nullptr, draw->emitted_base + res.acc, 1.0f);
                res.bonus          = r.tok;
                res.probs[res.acc] = r.prob;
            }
            ++res.acc;
            on = res.acc < rows && blk[res.acc] == res.bonus && res.bonus != kEnd;
        }
        hist_[s].insert(hist_[s].end(), blk, blk + res.acc);
        covered(s, pos, res.acc);
        pos += res.acc;
        res.raw_acc = res.acc;
        res.new_pos = pos;
        res.sampled = drawn;
        ring_[s] = df2_ring_pos_slot[s] = pos;
        if (s == 0u) df2_ring_pos_seq0 = pos;
        res.next_valid = res.bonus != kEnd && budget > res.acc;
        if (res.next_valid) block(s, res.bonus, rows, next);
        return true;
    }
    bool native_mtp_propose(uint32_t, uint32_t k, const int32_t* anchor, const uint32_t* pos, float, p3::RaggedVerifyBatch& rag) {
        say("mtp @" + std::to_string(*pos));
        const int32_t        drafts[4] = {reply(hist_[0][0], hist_[0].size() + 1u, plen_[0]), 9, 9, 9};  // the first is right
        const uint32_t       n         = std::min<uint32_t>(k, 2u);
        rag.build_from_drafts(1u, anchor, pos, drafts, 4u, &n);
        return true;
    }
    bool rearm_df2_ring(uint32_t s, uint32_t lost, uint32_t now) {
        say("rearm s" + std::to_string(s) + " " + std::to_string(lost) + " to " + std::to_string(now));
        ring_[s] = df2_ring_pos_slot[s] = now;
        if (s == 0u) df2_ring_pos_seq0 = now;
        return true;
    }
    bool start_cold_df2_ring(uint32_t s, uint32_t pos) {
        say("cold ring" + at(s, pos));
        ring_[s] = df2_ring_pos_slot[s] = pos;
        if (s == 0u) df2_ring_pos_seq0 = pos;
        return true;
    }

    int32_t pick_prefix_seat(std::span<const int32_t> ids, uint64_t idle, bool ring, const std::string& hint) {
        const auto live = [this](uint32_t s, uint64_t e, const std::vector<int32_t>& t) { return live_at(s, e, t); };
        return prefix_cache.pick_best_idle_slot(ids.data(), ids.size(), idle, max_batch, live, 32u, 0u, ring, 0u, hint, 0u);
    }
    bool holds_prefix(uint32_t s, std::span<const int32_t> ids, bool ring) const {
        return prefix_cache.has_exact_match(ids.data(), ids.size(), epoch_[s], 32u, 0u, ring, 0u);
    }
    uint64_t                    epoch_for_slot(uint32_t s) const { return epoch_[s]; }
    const std::vector<int32_t>& tokens_for_slot(uint32_t s) const { return hist_[s]; }

    bool df2_ring_costs_prefix(const std::vector<int32_t>& ids, std::string_view, uint32_t) const {
        const Saved *with = find(ids, true), *any = find(ids, false);
        return any != nullptr && any->toks.size() >= 4096u + (with != nullptr ? with->toks.size() : 0u);
    }
    bool restore_prefix_checkpoint(const std::vector<int32_t>& ids, uint32_t& got, bool ring, std::string_view, uint32_t s) {
        const Saved* const hit = find(ids, ring);
        if (hit == nullptr) return false;
        got = uint32_t(hit->toks.size());
        say("restore s" + std::to_string(s) + " " + std::to_string(got) + (ring ? " ring" : ""));
        ++epoch_[s];
        hist_[s] = hit->toks;
        if (ring) ring_[s] = df2_ring_pos_slot[s] = got;
        if (ring && s == 0u) df2_ring_pos_seq0 = got;
        if (s == 0u) cur_seq_pos = got;
        return true;
    }
    bool save_prefix_checkpoint(const std::vector<int32_t>& ids, const std::string& id, bool ring, uint64_t* bytes, bool* spec, bool,
                                uint32_t s, uint32_t pos) {
        say("save s" + std::to_string(s) + " " + std::to_string(pos) + (ring ? " ring" : ""));
        bad += hist_[s].size() != pos || ids.size() != pos || (ring && ring_[s] != pos) ? 1u : 0u;
        prefix_cache.saved[id] = {ids, ring, s, epoch_[s]};
        *bytes                 = ids.size() * 4u;
        *spec                  = ring;
        return true;
    }

    bool d2h(void* dst, uint64_t va, size_t bytes) {
        bad += va != s_mixed_f8_sc && va != hbm_scratch_vas.s_mixed_f8_sc ? 1u : 0u;
        std::vector<float> sc(bytes / sizeof(float), kScale / lm_head_w_f8_scale);
        std::memcpy(dst, sc.data(), bytes);
        return true;
    }
    bool row_sampler_ready() const { return card_rows; }
    p3::HostSampleResult draw_top64_row(uint64_t, uint32_t row, const uint16_t*, const int32_t* ids, const p3::SamplingParams& sp,
                                        uint64_t step) {
        say("top64 row " + std::to_string(row) + " step " + std::to_string(step));
        const auto full = row_of(ids[0], 1.0f);
        return p3::host_sample_bf16_logits(full.data(), kVocab, sp, nullptr, nullptr, step, 1.0f);
    }

    // A row: `tok` first, four others near it (none beside an end token), every other token far below.
    static std::vector<uint16_t> row_of(int32_t tok, float raw) {
        std::vector<uint16_t> r(kVocab, bf16(-60.0f * raw));
        for (int32_t i = 1; tok != kEnd && i <= 4; ++i) r[size_t(tok + 400 * i)] = bf16((4.0f - 0.25f * float(i)) * raw);
        r[size_t(tok)] = bf16(4.0f * raw);
        return r;
    }

protected:
    static uint16_t bf16(float v) {
        uint32_t b = 0u;
        std::memcpy(&b, &v, sizeof(b));
        return uint16_t(b >> 16u);
    }
    static void add(std::vector<uint16_t>& to, const std::vector<uint16_t>& row) { to.insert(to.end(), row.begin(), row.end()); }
    static size_t held(const banz_penalty::SlotPenaltyTracker& t) { return size_t(std::accumulate(t.counts().begin(), t.counts().end(), 0)); }
    void started() {
        if (first_call) std::exchange(first_call, nullptr)();
    }
    int32_t reply_of(uint32_t s) const { return reply(hist_[s][0], hist_[s].size(), plen_[s]); }
    // `n` rows of seat `s` at `pos`; tapped from row `tap` of the call on (-1: none).
    void take(uint32_t s, uint32_t pos, const int32_t* toks, uint32_t n, int32_t tap) {
        bad += pos != hist_[s].size() ? 1u : 0u;
        hist_[s].insert(hist_[s].end(), toks, toks + n);
        for (uint32_t i = 0u; tap >= 0 && i < n; ++i) taps_[{s, pos + i}] = uint32_t(tap) + i;
        if (s == 0u) cur_seq_pos = pos + n;
        covered(s, pos, n);
    }
    void covered(uint32_t s, uint32_t pos, uint32_t n) {
        for (uint32_t l = 0u; l < 32u; ++l) idx_rule_covered.wrote_layer(l, s, pos, n);
    }
    // A drafted block: right up to a depth the position gives.
    void block(uint32_t s, int32_t anchor, uint32_t rows, int32_t* out) const {
        const uint32_t right = uint32_t(hist_[s].size()) % 8u;
        for (uint32_t j = 0u; j < rows; ++j) {
            out[j] = j == 0u ? anchor : j <= right ? reply(hist_[s][0], hist_[s].size() + j, plen_[s]) : 9;
        }
    }
    static void best(std::vector<uint16_t>* vals, std::vector<int32_t>* ids, const std::vector<int32_t>& next) {
        if (vals == nullptr) return;
        vals->assign(next.size() * 64u, 0u);
        ids->assign(next.size() * 64u, 0);
        for (size_t b = 0u; b < next.size(); ++b) (*ids)[b * 64u] = next[b];
    }
    static void draw_job(banz::rows::RowJob* job, const std::vector<int32_t>& next) {
        if (job == nullptr) return;
        job->done = true;
        for (uint32_t r = 0u; r < job->rows; ++r) {
            job->tok[r]  = next[r];
            job->prob[r] = 1.0;
        }
    }
    bool live_at(uint32_t s, uint64_t epoch, const std::vector<int32_t>& t) const {
        return epoch_[s] == epoch && hist_[s].size() >= t.size() && std::equal(t.begin(), t.end(), hist_[s].begin());
    }
    const Saved* find(const std::vector<int32_t>& ids, bool ring) const {
        const Saved* best = nullptr;
        for (const auto& [id, s] : prefix_cache.saved) {
            const bool fits = (s.ring || !ring) && s.toks.size() < ids.size() && std::equal(s.toks.begin(), s.toks.end(), ids.begin());
            if (fits && (best == nullptr || s.toks.size() > best->toks.size())) best = &s;
        }
        return best;
    }

    std::array<std::vector<int32_t>, 32>              hist_{};
    std::array<size_t, 32>                            plen_{};
    std::array<uint64_t, 32>                          epoch_{};
    std::array<uint32_t, 32>                          ring_{};  // rows the drafter's ring holds
    std::map<std::pair<uint32_t, uint32_t>, uint32_t> taps_;    // seat and position to the row of the last call
};

using fake_tp::Chat;
using fake_tp::line_of;
using fake_tp::prompt;
using fake_tp::reply_all;

// A start and its chats: one after the other (`together`: all at once, the first forward waits for them).
struct Case {
    std::string       name;
    std::vector<Chat> chats;
    bool              together = false;
    std::string       set{};  // what differs from a live start, read by set_up()
};

// The switches of a live start.
inline void live_env() {
    for (const char* k : {"BANZ_QWEN4_DF2_REARM", "BANZ_DF2_COLD_RING", "BANZ_EARLY_OV_BLK4", "BANZ_MIXED_KEEP_DF2"}) ::setenv(k, "1", 1);
}

template <class Lv>
void set_up(Engine<Lv>& e, const std::string& set) {
    const auto has = [&set](const char* w) { return set.find(w) != std::string::npos; };
    if (has("bf16 head")) e.levers.lm_head_fp8 = false;
    if (has("card rows")) e.card_rows = true;
    if (has("no fused cycle")) e.direct_decode_.on = false;
    if (has("lookup")) e.levers.drafter_mode = "prompt_lookup";
    if (has("mtp")) e.levers.drafter_mode = "mtp";
    if (has("no drafter")) e.levers.drafter_mode = "off";
    if (has("patched")) e.patched = true;
    if (has("long rule")) {
        e.long_rule = {2u, true};
        e.idx_rule_covered.configure(kSeats);
    }
}

inline std::vector<Chat> drawn_chats() {
    std::vector<Chat> c;
    c.push_back({11u, prompt(1031, 600u), 60u, 0.8f});
    c.push_back({12u, prompt(1034, 400u), 60u, 0.7f, ",\"top_k\":3"});
    c.push_back({13u, prompt(1037, 300u), 60u, 0.9f, ",\"top_p\":0.8"});
    c.push_back({14u, prompt(1038, 90u), 60u, 0.8f, ",\"repetition_penalty\":1.2"});
    c.push_back({15u, prompt(1039, 70u), 40u, 0.0f, ",\"frequency_penalty\":0.6"});
    return c;
}
inline std::vector<Chat> many_chats(uint32_t n, float heat) {
    std::vector<Chat> c;
    for (uint32_t i = 0u; i < n; ++i) c.push_back({21u + i, prompt(1010 + int32_t(i) * 7, 40u + 300u * i), 400u, i % 2u == 1u ? heat : 0.0f});
    return c;
}

// The recorded cases (tools/data/qwen4_card_own_loop_calls.txt).
inline std::vector<Case> cases() {
    std::vector<Case> c;
    c.push_back({"lone chats", fake_tp::lone_chats()});
    c.push_back({"drawn chats", drawn_chats()});
    c.push_back({"drawn, bf16 head", drawn_chats(), false, "bf16 head"});
    c.push_back({"drawn, card rows", drawn_chats(), false, "bf16 head, card rows"});
    c.push_back({"drawn, no fused cycle", drawn_chats(), false, "no fused cycle"});
    c.push_back({"drawn, no drafter", drawn_chats(), false, "no drafter"});
    c.push_back({"lone, no fused cycle", {{1u, prompt(1010, 300u)}, {2u, prompt(1033, 9000u), 90u}}, false, "no fused cycle"});
    c.push_back({"mtp", {{1u, prompt(1010, 300u)}}, false, "mtp"});
    c.push_back({"patched", {{1u, prompt(1010, 30u), 60u}, {2u, prompt(1033, 40u), 60u, 0.0f, ",\"steer\":false"}}, false, "patched"});
    Chat marks{1u, prompt(1010, 7000u), 60u, 0.0f, ",\"sys_ckpt_ends\":[1024,2048]"};
    Chat again = marks;
    again.id   = 2u;
    again.prompt.resize(5000u);
    c.push_back({"marks", {marks, again}});
    c.push_back({"two", many_chats(2u, 0.0f), true});
    c.push_back({"two, one drawn", many_chats(2u, 0.8f), true});
    c.push_back({"four", many_chats(4u, 0.8f), true});
    c.push_back({"eight", many_chats(8u, 0.8f), true});
    c.push_back({"eight, bf16 head", many_chats(8u, 0.8f), true, "bf16 head"});
    c.push_back({"twelve", many_chats(12u, 0.7f), true});
    const std::vector<Chat> far = {{1u, prompt(1010, 6000u), 90u}, {2u, prompt(1017, 7000u), 90u}};
    c.push_back({"long", far, true});
    c.push_back({"long rule", far, true, "long rule"});
    return c;
}

inline std::vector<int32_t> sent(const std::vector<std::string>& frames, uint64_t id) {
    std::vector<int32_t> out;
    const std::string    mine = "\"id\":" + std::to_string(id) + ",";
    for (const std::string& f : frames) {
        for (size_t at = f.find(mine); at != std::string::npos; at = f.find(mine, at + 1u)) {
            const size_t t = f.find("\"tok\":", at);
            if (t != std::string::npos && t < f.find('}', at)) out.push_back(std::stoi(f.substr(t + 6u)));
        }
    }
    return out;
}

// Serves the case; its lines: the calls, then each chat's tokens.
template <class Eng>
std::vector<std::string> run_case(const Case& c, Eng& e, const std::function<void(p3::StdioJsonlChannel&, fake_tp::Lines&)>& serve) {
    set_up(e, c.set);
    fake_tp::Waves w(1u);
    for (const Chat& chat : c.chats) {
        if (!c.together && !w.back().empty()) w.emplace_back();
        w.back().push_back(line_of(chat));
    }
    const auto frames = fake_tp::run_waves(w, [&](p3::StdioJsonlChannel& ch, fake_tp::Lines& in) {
        if (c.together) {
            e.first_call = [&in] {
                while (!in.drained()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
                std::this_thread::sleep_for(std::chrono::milliseconds(30));
            };
        }
        serve(ch, in);
    });
    std::vector<std::string> out = e.calls;
    for (const Chat& chat : c.chats) {
        std::string line = "> " + std::to_string(chat.id) + ":";
        for (const int32_t t : sent(frames, chat.id)) line += " " + std::to_string(t);
        out.push_back(line);
    }
    return out;
}

}  // namespace fake_q4
