// SPDX-License-Identifier: Apache-2.0
// The engine of Qwen4's main runner (Qwen4FastEngine in banz_qwen4_runner.cpp, not moved) behind the core serve
// loop's card calls: a prompt piece (forward_prefill), one write row a seat
// (forward_decode_batch), a row with its logits, a draft verify (forward_verify_block), the drafter's block
// (df2_draft_block) and its settle (commit_verify_rollback), the drafter ring kept in step (df2_ingest_ctx after every
// piece and verify, the ring positions the own loop keeps), the prefix store (restore_prefix_checkpoint,
// save_prefix_checkpoint, the system prompt marks, evictions). Each call is the one the own loop's callbacks make for
// the same rows (on_prefill_chunk, on_decode_batch: the lone cycle, the batched DFlash2 cycle, the plain step), with
// the same arguments. A template over the engine so a host test runs these very callbacks over a fake engine.
// With mixed_prefill_decode the card has the fused step (on_mixed_prefill_decode): its fit is the own loop's planner
// (plan_qwen4_mixed_prefill_decode_step with its budget and gates), its call one forward_prefill_batch of the writers'
// rows and the pieces, the writers whose drafter ring is at their row keep it (mixed_keep_df2, the taps ingested).
// With the fused lone cycle (BANZ_QWEN4_DD_FUSED_SPEC=1) the card has the joined call for a lone greedy writer:
// run_direct_fused_spec_cycle verifies, accepts on the card, commits and drafts the next block, which waits for the
// seat's next cycle (or the two call form after a decline) as the own loop's spec_mc_next_blk.
// Rows that chats' settings draw take the runner's routes (banz_qwen4_core_draws.hpp); a lone chat that draws takes the
// fused cycle too (fused_spec_sampled). A plain step may be padded over seats without a chat to a batch size whose
// chain exists (kv_quant_idx keeps their state). Chats past BANZ_BDF2_MAX_KV draft together by the long rule
// (BANZ_QWEN4_BDF2_LONG, qwen4_long_batch.hpp) and the draft pay table. A chat whose longest saved prefix has no
// drafter ring takes the prefix and starts its ring cold (df2_yield_to_prefix, BANZ_DF2_COLD_RING), which must then earn
// its cost. Pictures: rope rows and tower rows of a chat are made when it takes its seat (banz_qwen4_core_pictures.hpp).
#pragma once

#include "banz/core/serve/draft_rearm.hpp"
#include "banz/core/drafts/spec_write_stats.hpp"
#include "banz/core/sampling/penalty.hpp"
#include "banz/core/serve/stand_in.hpp"
#include "banz/qwen4_long_batch.hpp"
#include "banz_qwen4_core_draws.hpp"
#include "banz_qwen4_core_pictures.hpp"
#include "banz_qwen4_core_serve.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <numeric>
#include <span>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace banz_qwen4_core_serve {

// Who drafts: the DFlash2 drafter (each seat keeps a ring), the core's suffix index (prompt lookup), native MTP on seat
// 0, or nobody.
enum class Drafter : uint8_t { kNone = 0, kDf2 = 1, kLookup = 2, kMtp = 3 };

template <class Eng>
class EngineCard {
public:
    EngineCard(Eng& e, size_t vocab, Drafter kind)
        : e_(e), vocab_(vocab), kind_(kind), drafts_(kind == Drafter::kDf2), ring_(e.max_batch, 0u), rows_(e.max_batch), next_(e.max_batch),
          chats_(e.max_batch), draws_(e, vocab), long_gate_(e.long_rule.most_chats) {
        keep_env_   = q3::read_bool_env_flag("BANZ_MIXED_KEEP_DF2", false);  // drafting writers may join a fused step
        early_blk4_ = q3::read_bool_env_flag("BANZ_EARLY_OV_BLK4", false);   // a batch's verify reads its taps itself
        cold_ring_  = q3::read_bool_env_flag("BANZ_DF2_COLD_RING", false);
    }

    bool healthy() const { return !(e_.async_stream.poisoned || e_.card.poisoned()); }
    // The seat's drafter ring holds every row up to `pos` (its chat may draft there).
    bool ring_at(uint32_t seat, uint32_t pos) const {
        return seat < ring_.size() && ring_[seat] != 0u && e_.df2_ring_pos_slot[seat] == pos;
    }

    cs::PieceCardOps card_ops(uint32_t max_read_rows) {
        cs::PieceCardOps o;
        o.read = [this](uint32_t seat, uint32_t pos, std::span<const int32_t> toks, bool last, int32_t& next,
                        std::vector<float>* lg, std::string& err) { return read(seat, pos, toks, last, next, lg, err); };
        o.write = [this](std::span<const int32_t> t, std::span<const uint32_t> p, std::span<const uint32_t> s,
                         std::vector<int32_t>& n, std::string& err) { return write(t, p, s, n, err); };
        o.write_runs = [this](std::span<const cs::MixedRun> runs, std::vector<int32_t>& n, cs::VerifyLogits& rows,
                              std::string& err) { return plain(runs, n, &rows, err); };
        o.read_run = [this](const cs::MixedRun& r, std::vector<float>& lg, std::string& err) {
            int32_t next = -1;
            return read(r.seat, r.pos, r.toks, true, next, &lg, err, r.ask);
        };
        o.fair_mixed = e_.levers.fair_mixed_steps;
        if (kind_ != Drafter::kNone) {
            o.verify = [this](std::span<const int32_t> t, std::span<const uint32_t> p, std::span<const uint32_t> s,
                              uint32_t rows, std::vector<int32_t>& n, cs::VerifyLogits* lg, std::string& err) {
                return verify(t, p, s, rows, n, lg, err);
            };
        }
        if (e_.levers.mixed_prefill_decode) {
            o.mixed = [this](std::span<const cs::MixedRun> runs, std::vector<int32_t>& n,
                             std::vector<std::vector<float>>& lg, std::string& err) { return mixed(runs, n, lg, err); };
            o.fit = [this](cs::MixedStep& m) { return fit(m); };
        }
        if (joins()) {
            o.joined = [this](const cs::JoinedAsk& a, cs::JoinedOut& out, std::string& err) { return joined(a, out, err); };
            o.joined_draws = e_.levers.fused_spec_sampled && e_.levers.spec_sampled_verify;
        }
        o.reset         = [this](uint32_t seat, std::string& err) { return reset(seat, err); };
        o.max_read_rows = max_read_rows;
        if (reads_batched()) {
            o.read_batch = [this](std::span<const cs::MixedRun> runs, std::vector<int32_t>& n,
                                  std::vector<std::vector<float>>& lg, std::string& err) {
                return read_batch(runs, n, lg, err);
            };
            o.read_fit       = [this](cs::MixedStep& m) { return read_fit(m); };
            o.max_read_seats = std::min<uint32_t>(e_.max_batch, q3::kQwen4MaxBatchHard);
        }
        return o;
    }
    // BANZ_CORE_READ_BATCH=1: the card reads whole last pieces of several seats in one forward_prefill_batch, as the
    // own loop's batched prefill (on_prefill_batch, its planner and gates); needs batch_prefill_serve.
    void set_read_batch(bool on) { read_batch_ = on; }
    bool reads_batched() const { return read_batch_ && e_.levers.batch_prefill_serve; }
    // The batched reads the card ran: calls, pieces and rows (logged at the 1st, 2nd, 4th ... call).
    struct ReadBatchCounts {
        uint64_t calls = 0u, pieces = 0u, rows = 0u;
    };
    const ReadBatchCounts& read_batch_counts() const noexcept { return rb_; }
    // The card offers the joined call: drafts on and the fused lone cycle on (BANZ_QWEN4_DD_FUSED_SPEC=1).
    bool joins() const { return drafts_ && e_.direct_decode_.fused_spec_enabled(); }
    // Chats whose drafter failed inside a joined cycle (the drafter's lost count adds them, Df2Ops::lost).
    uint64_t joined_lost() const noexcept { return joined_lost_; }

    Df2Ops df2_ops() {
        Df2Ops o;
        if (kind_ == Drafter::kMtp) {
            o.propose = [this](uint32_t seat, int32_t a, uint32_t p, uint32_t depth, std::vector<int32_t>& d) {
                return seat != 0u || propose_mtp(a, p, depth, d);
            };
        }
        if (!drafts_) {
            o.settle = [this](std::span<const uint32_t> s, std::span<const uint32_t> p, std::span<const uint32_t> k,
                              uint32_t, std::string& err) {
                for (size_t b = 0u; b < s.size(); ++b) {
                    if (!settle(s.subspan(b, 1u), p.subspan(b, 1u), k.subspan(b, 1u), uint32_t(rows_[s[b]].size()), err)) return false;
                }
                return true;
            };
            return o;
        }
        o.draft = [this](std::span<const int32_t> a, std::span<const uint32_t> p, std::span<const uint32_t> s,
                         uint32_t rows, std::vector<int32_t>& d, std::string& err) { return draft(a, p, s, rows, d, err); };
        o.settle = [this](std::span<const uint32_t> s, std::span<const uint32_t> p, std::span<const uint32_t> k,
                          uint32_t rows, std::string& err) { return settle(s, p, k, rows, err); };
        o.ready = [this](uint32_t seat, int32_t pos) { return ring_at(seat, uint32_t(pos)); };
        o.lost  = [this] { return joined_lost_; };
        o.long_open = [this](std::span<const uint32_t> s, std::span<const int32_t> p) { return long_open(s, p); };
        if (rearm_.on()) {
            o.may_rearm = [this](uint32_t seat, size_t writers) { return rearm_.due(seat, writers); };
            o.rearm     = [this](uint32_t seat, int32_t pos) { return pos >= 0 && give_back(seat, uint32_t(pos)); };
        }
        return o;
    }
    // BANZ_QWEN4_DF2_REARM=1 (live): a chat whose drafter a plain step took gets it back when it writes alone.
    void                  set_rearm(bool on) { rearm_ = cs::DraftRearm(on); }
    const cs::DraftRearm& rearm() const noexcept { return rearm_; }
    // BANZ_BDF2_MAX_KV: the rows past which a batch needs the long gate (0: the gate stays closed).
    void set_long_rows(uint32_t rows) { long_rows_ = rows; }

    // A chat takes the seat: its pictures' rope and tower rows, whether it may draft, its steering.
    bool seat_chat(uint32_t seat, const cs::Request& r, const std::string& pictures, std::string& err) {
        if (seat >= chats_.size()) return (err = "seat " + std::to_string(seat) + " past the card's seats", false);
        std::vector<banz::qvis::Image> images;
        if (!pictures.empty() && !read_pictures(pictures, r.prompt_ids.size(), images, err)) return false;
        if (!e_.vis_admit(seat, r.prompt_ids.size(), images, err)) return false;
        if (!e_.vis_encode(seat, r.prompt_ids, images, err)) return false;
        Chat& c   = chats_[seat];
        c         = Chat{};
        c.id      = r.id;
        c.seated  = c.reading = true;
        c.drafts  = may_draft(r);
        c.draws   = facts().draws_on_host(r);
        if (e_.steers()) {
            c.steer = r.steer_enabled;
            c.think.seed_from_prompt(r.prompt_ids);
            e_.steer_seat(seat, c.steer, c.think.in_think);
        }
        return true;
    }
    void seat_left(uint32_t seat) {
        e_.log_scal_stats_every(30.0, "release");
        if (seat >= chats_.size()) return;
        if (e_.steers()) e_.steer_seat(seat, true, false);
        chats_[seat] = Chat{};
        rearm_.forget(seat);
        forget_next(seat);
    }

    // The runner's prefix checkpoints (prefix_prefill_skip; marks with system_prefix_checkpoint).
    cs::PrefixStoreOps store_ops() {
        cs::PrefixStoreOps o;
        o.restore = [this](uint32_t seat, const cs::Request& r, std::span<const int32_t> ids, uint32_t limit) {
            return restore(seat, r, ids, limit);
        };
        o.seat = [this](const cs::Request& r, std::span<const int32_t> ids, std::span<const uint8_t> open) {
            return pick_seat(r, ids, open);
        };
        if (e_.levers.system_prefix_checkpoint) {
            o.marks = [this](const cs::Request& r, std::span<const int32_t> ids, uint32_t from) {
                return marks(r, ids, from);
            };
        }
        o.save = [this](uint32_t seat, const cs::Request& r, std::span<const int32_t> ids, uint32_t n,
                        cs::PrefixSaved& out) { return save(seat, r, ids, n, out); };
        o.evict = [this](uint64_t id) {
            if (e_.prefix_shadow_pending) (void)e_.drain_pending_shadow_prefix_ckpt();
            const std::string key = std::to_string(id);
            e_.evict_pinned_prefix_by_id(key);
            return e_.prefix_cache.evict_by_id(key);
        };
        return o;
    }

private:
    using WritePath = banz::spec::WritePath;
    using Wants     = std::vector<typename RowDraws<Eng>::Want>;
    // What the card keeps of the chat on a seat.
    struct Chat {
        uint64_t                         id     = 0u;
        bool                             seated = false, reading = false;  // reading: its prompt is not read yet
        bool                             drafts = false, draws = false;
        bool                             cold   = false;                   // its drafter ring started empty
        uint32_t                         cycles = 0u, kept = 0u;           // draft checks and the rows they kept
        uint32_t                         solo   = 0u;                      // plain steps in a row alone on a seat past 0
        bool                             steer  = false;
        q3::ThinkStateTracker            think{}, before{};                // now, and before the last written tokens
        banz_penalty::SlotPenaltyTracker held{};                           // its tokens' counts (joined cycle)
        size_t                           counted = 0u;
    };

    // The chat's settings and prompt let it draft (its verify rows then may be drawn on the host).
    bool may_draft(const cs::Request& r) const {
        const bool draws = facts().draws_on_host(r);
        return (!draws || (e_.levers.spec_sampled_verify && !r.vocab_bitmask.present)) && r.max_tokens > 1u &&
               e_.max_m >= 8u && r.prompt_ids.size() + 8u <= std::min(e_.df2_max_pos, e_.max_seq);
    }
    bool ring_seat(uint32_t seat) const {
        return drafts_ && e_.df2_ready && seat < e_.levers.batched_dflash2_max_b && seat < e_.max_batch &&
               chats_[seat].drafts;
    }
    static double now_ms() {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }
    // A step that writes for `chats` seats starts (the step wait counters).
    void begin(size_t chats) {
        if (!e_.step_waits) return;
        e_.step_waits->serve(uint32_t(chats), std::any_of(chats_.begin(), chats_.end(), [](const Chat& c) { return c.reading; }));
    }
    // The chat's written tokens move its thinking state (runtime patches steer by it).
    void wrote(uint32_t seat, std::span<const int32_t> toks) {
        if (!e_.steers()) return;
        Chat& c  = chats_[seat];
        c.before = c.think;
        for (const int32_t t : toks) (void)c.think.step(t);
        e_.steer_seat(seat, c.steer, c.think.in_think);
    }
    // The drafter ring of `seat` follows to `pos` (the own loop's df2_ring_pos_slot and, for seat 0, seq0).
    void ring_to(uint32_t seat, uint32_t pos) {
        e_.df2_ring_pos_slot[seat] = pos;
        if (seat == 0u) e_.df2_ring_pos_seq0 = pos;
    }

    bool reset(uint32_t seat, std::string& err) {
        if (seat >= ring_.size() || !e_.reset_single_slot(seat)) {
            return (err = "reset_single_slot of seat " + std::to_string(seat) + " failed", false);
        }
        ring_[seat] = ring_seat(seat) ? 1u : 0u;
        if (ring_[seat] != 0u) ring_to(seat, 0u);
        rearm_.forget(seat);
        forget_next(seat);
        return true;
    }

    // BANZ_QWEN4_DF2_REARM=1: the own loop's rearm_df2_ring at the core's word (banz/core/serve/draft_rearm.hpp): the
    // drafter's rows from the loss to `pos` cleared, its ring at `pos`. Logged at the 1st, 2nd, 4th ... time.
    bool give_back(uint32_t seat, uint32_t pos) {
        const std::optional<uint32_t> left = rearm_.take(seat);
        if (!left || !ring_seat(seat)) return false;
        const bool back = e_.rearm_df2_ring(seat, *left, pos);
        rearm_.note(back);
        if (back) {
            ring_[seat] = 1u;
            forget_next(seat);
        }
        if (log_due(back ? rearm_.back() : rearm_.failed())) {
            std::fprintf(stderr, "[CORE_SERVE_LOOP] drafter rearm: seat %u at %u (left at %u) %s; back %llu, failed "
                                 "%llu\n", seat, pos, *left, back ? "back" : "failed",
                         (unsigned long long)rearm_.back(), (unsigned long long)rearm_.failed());
        }
        return back && ring_at(seat, pos);
    }
    // A counter's log lines: at its 1st, 2nd, 4th, 8th ... count.
    static bool log_due(uint64_t n) noexcept { return n != 0u && (n & (n - 1u)) == 0u; }

    // The drafter reads rows [pos, pos + n) of `seat` (taps the last call captured).
    bool ingest(uint32_t seat, uint32_t pos, uint32_t n, bool after_verify) {
        std::vector<int32_t> pc(n), sc(n, int32_t(seat));
        for (uint32_t i = 0u; i < n; ++i) pc[i] = int32_t(pos + i);
        const bool by_seat = seat != 0u;
        return e_.df2_ingest_ctx(n, pc.data(), by_seat ? sc.data() : nullptr, !by_seat, after_verify);
    }

    bool read(uint32_t seat, uint32_t pos, std::span<const int32_t> toks, bool last, int32_t& next,
              std::vector<float>* logits, std::string& err, cs::RowAsk* ask = nullptr) {
        const std::vector<int32_t> chunk(toks.begin(), toks.end());
        const bool                 host = last && logits != nullptr;
        draws_.plan(1u, host ? Wants{{0u, ask}} : Wants{}, false, true);
        const bool                 ring = seat < ring_.size() && ring_[seat] != 0u;
        forget_next(seat);
        int32_t                    tok  = -1;
        e_.capture_prefill_taps = ring;
        const bool ok = e_.forward_prefill(chunk, tok, draws_.logits(), last, seat,
                                           seat == 0u ? -1 : int32_t(pos), draws_.top_vals(), draws_.top_ids(), nullptr);
        e_.capture_prefill_taps = false;
        if (!ok) return (err = "forward_prefill failed", false);
        const uint32_t end = pos + uint32_t(chunk.size());
        if (ring && ingest(seat, pos, uint32_t(chunk.size()), false)) ring_to(seat, end);
        else if (ring) ring_[seat] = 0u;
        if (!last) return true;
        next                 = tok;
        chats_[seat].reading = false;
        return !host || draws_.answer(draws_.wants()[0], 1.0f, *logits) ||
               (err = "forward_prefill gave no logit row", false);
    }

    // A plain step leaves the writers' rings behind (no taps): their chats lose the drafter, as on the own loop
    // (`plain`: the loss may be given back, banz/core/serve/draft_rearm.hpp; a failed drafter is not).
    void lose_rings(std::span<const uint32_t> seats, bool plain = false) {
        for (const uint32_t s : seats) {
            if (plain) left_behind(s);
            if (s < ring_.size()) ring_[s] = 0u;
            forget_next(s);
        }
    }
    void forget_next(uint32_t seat) {
        if (seat < next_.size()) next_[seat].blk.clear();
    }
    // The seat's ring holds the rows before its ring position and no more (the own loop's df2_lost_pos).
    void left_behind(uint32_t seat) {
        if (has_ring(seat)) rearm_.lost(seat, e_.df2_ring_pos_slot[seat]);
    }

    bool write(std::span<const int32_t> toks, std::span<const uint32_t> pos, std::span<const uint32_t> seats,
               std::vector<int32_t>& next, std::string& err) {
        std::vector<cs::MixedRun> runs;
        for (size_t b = 0u; b < seats.size(); ++b) runs.push_back({seats[b], pos[b], toks.subspan(b, 1u), true});
        return plain(runs, next, nullptr, err);
    }

    // The seats a plain step of `runs` runs over: the writers alone, or also seats without a chat up to a batch size
    // whose chain exists (the own rule, plan_stdio_padded_decode); their rows store nothing (kv_quant_idx).
    q3::DecodePadPlan padding(std::span<const cs::MixedRun> runs) {
        if (!Eng::can_pad_decode_with_kv_quant_idx(e_.levers.kv_quant_idx, e_.has_kv_quant_idx, e_.max_batch, e_.max_seq)) {
            return {};
        }
        const uint32_t        B = uint32_t(runs.size());
        std::vector<uint32_t> seats;
        uint64_t              free = 0ULL;
        uint32_t              rows = 1u;
        for (const cs::MixedRun& r : runs) {
            seats.push_back(r.seat);
            rows = std::max(rows, r.pos + 1u);
        }
        for (uint32_t s = 0u; s < chats_.size(); ++s) free |= chats_[s].seated ? 0ULL : q3::slot_bit_u64(s);
        const uint32_t bucket = e_.decode_kv_bucket(rows);
        const bool     alone  = B == 1u && e_.has_cached_decode_pchain_bucket(1u, bucket, seats[0]);
        uint32_t&      solo   = chats_[seats[0]].solo;
        const auto     plan   = q3::plan_stdio_padded_decode(
            seats.data(), B, e_.max_batch, e_.max_m, free, rows, B == 1u ? solo : 0u, alone,
            e_.cached_decode_bucket_mask(bucket), e_.valid_decode_mme_bucket_mask(),
            e_.levers.effective_compact_slot_decode());
        for (const uint32_t s : seats) chats_[s].solo = B == 1u && s > 0u ? chats_[s].solo + 1u : 0u;
        return plan;
    }

    // One row a writer in one call: the card's greedy tokens, and for the runs that want them (`full`) the draw or the
    // logits of their rows (banz_qwen4_core_draws.hpp).
    bool plain(std::span<const cs::MixedRun> runs, std::vector<int32_t>& next, cs::VerifyLogits* full, std::string& err) {
        const auto     pad = padding(runs);
        const uint32_t n   = pad.use_padded ? pad.pad_batch : uint32_t(runs.size());
        std::vector<int32_t>  in(n, 0), out(n, -1);
        std::vector<uint32_t> pos(n, 0u), seats(n, 0u), at, writers;
        std::iota(seats.begin(), seats.end(), 0u);
        Wants wants;
        for (uint32_t b = 0u; b < runs.size(); ++b) {
            const uint32_t row = pad.use_padded ? runs[b].seat : b;
            at.push_back(row);
            writers.push_back(runs[b].seat);
            in[row]    = runs[b].toks[0];
            pos[row]   = runs[b].pos;
            seats[row] = runs[b].seat;
            if (runs[b].logits) wants.push_back({row, runs[b].ask});
            wrote(runs[b].seat, runs[b].toks);
        }
        begin(runs.size());
        draws_.plan(n, std::move(wants), true, true);
        const double t0 = now_ms();
        if (!e_.forward_decode_batch(in.data(), n, out.data(), pos.data(), seats.data(), draws_.logits(),
                                     full != nullptr && !full->greedy, pad.use_padded ? pad.dummy_slot_mask : 0ULL, false,
                                     draws_.top_vals(), draws_.top_ids(), nullptr, draws_.job())) {
            return (err = "forward_decode_batch failed", false);
        }
        e_.write_stats.note_step(WritePath::kPlain, n, now_ms() - t0);
        lose_rings(writers, true);
        const std::vector<float> scales = draws_.any() ? row_scales(n) : std::vector<float>{};
        next.assign(runs.size(), -1);
        for (size_t b = 0u, w = 0u; b < runs.size(); ++b) {
            e_.write_stats.note_lane(WritePath::kPlain, 0u, 1u);
            next[b] = out[at[b]];
            if (!runs[b].logits || full == nullptr) continue;
            full->scales[b] = scales[at[b]];
            if (!draws_.answer(draws_.wants()[w++], scales[at[b]], full->rows[b])) {
                return (err = "forward_decode_batch gave no logit row", false);
            }
        }
        return true;
    }

    // The row scales of an FP8 head after a plain step of `n` rows, 1 without it.
    std::vector<float> row_scales(uint32_t n) {
        std::vector<float> sc(n, 1.0f);
        if (!e_.use_lm_head_fp8_for(e_.effective_m_bucket(n), uint32_t(vocab_))) return sc;
        if (e_.last_decode_lm_scales_B == n) {
            std::copy_n(&e_.last_decode_lm_scales[0], n, sc.begin());
        } else if (std::vector<float> raw(n, 1.0f); e_.d2h(raw.data(), e_.s_mixed_f8_sc, size_t(n) * sizeof(float))) {
            for (uint32_t r = 0u; r < n; ++r) sc[r] = raw[r] * e_.lm_head_w_f8_scale;
        }
        return sc;
    }

    // Seats as the engine names them: nullptr when seat b is b.
    static const uint32_t* seat_ids(const std::vector<uint32_t>& seats) {
        for (size_t b = 0u; b < seats.size(); ++b) {
            if (seats[b] != b) return seats.data();
        }
        return nullptr;
    }

    // The lone cycle (one seat, the seat named apart) or the batched DFlash2 cycle, then the drafter reads the rows.
    // `full` (not null): the rows go to the host whole (BF16, unscaled) with the FP8 head's row scales, as the own
    // loop's sampled verify reads them; no greedy token on the host when no seat wants one (skip_host_argmax).
    bool verify(std::span<const int32_t> toks, std::span<const uint32_t> pos, std::span<const uint32_t> seats,
                uint32_t rows, std::vector<int32_t>& next, cs::VerifyLogits* full, std::string& err) {
        std::vector<int32_t>  ids(toks.begin(), toks.end());
        std::vector<uint32_t> p(pos.begin(), pos.end()), s(seats.begin(), seats.end());
        next.assign(ids.size(), -1);
        const uint32_t B    = uint32_t(s.size());
        const bool     lone = B == 1u;
        const bool     early =
            !drafts_ ? false
            : lone ? e_.levers.dflash2_early_tap_overlap && s[0] == 0u && (rows == 8u || rows == 12u || rows == 16u)
                 : early_blk4_ && (rows == 4u || rows == 8u);
        const bool skip = full != nullptr && !full->greedy;
        if (cycle_t0_ == 0.0) cycle_t0_ = now_ms();  // drafts not of the card
        Wants      wants;
        for (uint32_t r = 0u; full != nullptr && r < ids.size(); ++r) {
            if (r >= full->want.size() || full->want[r] != 0u) wants.push_back({r, r < full->asks.size() ? full->asks[r] : nullptr});
        }
        for (uint32_t b = 0u; b < B; ++b) wrote(s[b], std::span<const int32_t>(&ids[size_t(b) * rows], 1u));
        begin(B);
        draws_.plan(uint32_t(ids.size()), std::move(wants), lone, false);
        const bool ok = lone ? e_.forward_verify_block(ids.data(), 1u, p.data(), next.data(), drafts_, early, nullptr, rows,
                                                       draws_.logits(), s[0], skip, false, draws_.job())
                             : e_.forward_verify_block(ids.data(), B, p.data(), next.data(), true, early, nullptr, rows,
                                                       draws_.logits(), 0u, skip, false, nullptr, seat_ids(s));
        if (!ok) return (err = "forward_verify_block failed", false);
        for (uint32_t b = 0u; b < B; ++b) {
            rows_[s[b]].assign(ids.begin() + std::ptrdiff_t(b * rows), ids.begin() + std::ptrdiff_t((b + 1u) * rows));
            forget_next(s[b]);
        }
        if (drafts_ && !early && lone) ingest_one(s[0], p[0], rows);
        if (drafts_ && !early && !lone) ingest_all(s, p, rows);
        // The own loop reads the row scales after the drafter's ingest.
        return full == nullptr || verify_rows(ids, rows, *full, err);
    }
    // A verify's rows for the host: each row's draw while the draft after it is what was drawn (the loop's accept ends
    // at the first other one), or its logits. The FP8 head's scale is per row (the direct path's scratch or
    // s_mixed_f8_sc) times the weight scale, else 1.
    bool verify_rows(const std::vector<int32_t>& ids, uint32_t rows, cs::VerifyLogits& full, std::string& err) {
        const uint32_t n = uint32_t(ids.size());
        full.rows.assign(n, {});
        full.scales.assign(n, 1.0f);
        const uint32_t mv  = e_.effective_m_bucket(n);
        const bool     fp8 = e_.last_verify_direct ? e_.direct_decode_.uses_lm_head_fp8(n)
                                                   : (mv > 0u && e_.use_lm_head_fp8_for(mv, uint32_t(vocab_)));
        if (fp8 && !draws_.on_card()) {
            const uint64_t va = e_.last_verify_direct ? e_.hbm_scratch_vas.s_mixed_f8_sc : e_.s_mixed_f8_sc;
            if (!e_.d2h(full.scales.data(), va, size_t(n) * sizeof(float))) return (err = "missing verify row scales", false);
            for (float& sc : full.scales) sc *= e_.lm_head_w_f8_scale;
        }
        uint32_t done = UINT32_MAX;  // the seat whose accept ended
        for (const auto& w : draws_.wants()) {
            const uint32_t b = w.row / rows;
            if (b == done) continue;
            if (!draws_.answer(w, full.scales[w.row], full.rows[w.row])) return (err = "forward_verify_block gave no rows", false);
            const bool drawn = w.ask != nullptr && w.ask->drawn.has_value();
            if (drawn && (w.row % rows + 1u == rows || w.ask->drawn->token != ids[w.row + 1u])) done = b;
        }
        return true;
    }
    // The drafter reads the verify rows; a seat whose read fails loses its ring (its chat stops drafting).
    void ingest_one(uint32_t seat, uint32_t pos, uint32_t rows) {
        if (!ingest(seat, pos, rows, true)) ring_[seat] = 0u;
    }
    void ingest_all(const std::vector<uint32_t>& s, const std::vector<uint32_t>& p, uint32_t rows) {
        std::vector<int32_t> pc, sc;
        for (size_t b = 0u; b < s.size(); ++b) {
            for (uint32_t r = 0u; r < rows; ++r) {
                pc.push_back(int32_t(p[b] + r));
                sc.push_back(int32_t(s[b]));
            }
        }
        if (!e_.df2_ingest_ctx(uint32_t(pc.size()), pc.data(), sc.data(), false, true)) lose_rings(s);
    }

    bool has_ring(uint32_t seat) const { return seat < ring_.size() && ring_[seat] != 0u; }

    // The own loop's fused step planner on the core's step: a reader with a drafter ring is not fused, a writer with
    // one fuses only under BANZ_MIXED_KEEP_DF2; the pieces as it cuts them. A writer it leaves out: the core splits.
    bool fit(cs::MixedStep& m) {
        std::vector<q3::PrefillCandidateInfo> pc;
        std::vector<q3::DecodeCandidateInfo>  dc;
        for (const cs::MixedStep::Piece& p : m.pieces) {
            q3::PrefillCandidateInfo c{};
            c.slot_idx       = p.seat;
            c.prompt_len     = size_t(p.start) + p.rows;
            c.prefill_off    = p.start;
            c.needs_df2_ring = p.start == 0u ? ring_seat(p.seat) : has_ring(p.seat);  // a first piece: after its reset
            pc.push_back(c);
        }
        for (size_t i = 0u; i < m.seats.size(); ++i) {
            if (m.pos[i] + 1u >= e_.max_seq || e_.slot_gdn_is_tile4[m.seats[i]]) return false;
            q3::DecodeCandidateInfo d{};
            d.slot_idx      = m.seats[i];
            d.seq_pos       = m.pos[i];
            d.uses_df2_spec = has_ring(m.seats[i]);
            dc.push_back(d);
        }
        const size_t budget = q3::mixed_step_budget(e_.effective_prefill_chunk_for(e_.levers, e_.max_m),
                                                    e_.levers.mixed_piggyback_tokens);
        const auto   plan   = q3::plan_qwen4_mixed_prefill_decode_step(
            pc, dc, budget, e_.max_seq, std::min<uint32_t>(e_.max_batch, q3::kQwen4MaxBatchHard), true,
            e_.levers.effective_batch_prefill_allow_sys_ckpt(), e_.levers.batched_dflash2_serve && keep_env_, budget);
        e_.note_mixed_plan(plan.can_fuse, plan.reject_reason);
        const uint32_t bkt = plan.can_fuse ? e_.effective_m_bucket(plan.total_tokens) : 0u;
        if (bkt == 0u || bkt > e_.max_m || plan.decode_slots.size() != m.seats.size()) return false;
        for (cs::MixedStep::Piece& p : m.pieces) {
            const auto     at   = std::find(plan.prefill_slots.begin(), plan.prefill_slots.end(), p.seat);
            const uint32_t rows = at == plan.prefill_slots.end() ? 0u : plan.prefill_lens[size_t(at - plan.prefill_slots.begin())];
            p.last              = p.last && rows == p.rows;
            p.rows              = rows;
        }
        return true;
    }

    // The fused step: the writers' rows, then the pieces, in one forward_prefill_batch (logits for every row when any
    // run wants them); the writers whose ring is at their row keep their taps.
    bool mixed(std::span<const cs::MixedRun> runs, std::vector<int32_t>& next, std::vector<std::vector<float>>& logits,
               std::string& err) {
        const size_t          n = runs.size();
        std::vector<int32_t>  flat;
        std::vector<uint32_t> sids(n), lens(n), pos0(n);
        std::vector<uint8_t>  keep(n, 0u);
        uint32_t              taps = 0u, writers = 0u;
        Wants                 wants;
        for (size_t b = 0u; b < n; ++b) {
            sids[b] = runs[b].seat;
            lens[b] = uint32_t(runs[b].toks.size());
            pos0[b] = runs[b].pos;
            flat.insert(flat.end(), runs[b].toks.begin(), runs[b].toks.end());
            if (runs[b].logits) wants.push_back({uint32_t(b), runs[b].ask});
            if (runs[b].write && keeps(runs[b].seat, runs[b].pos)) {
                keep[b] = 1u;
                taps    = uint32_t(b) + 1u;
            }
            writers += runs[b].write ? 1u : 0u;
            if (runs[b].write) wrote(runs[b].seat, runs[b].toks);
            else if (runs[b].last) chats_[runs[b].seat].reading = false;
        }
        begin(writers);
        draws_.plan(uint32_t(n), std::move(wants), false, true);
        const double t0 = now_ms();
        if (!e_.forward_prefill_batch(flat, sids, lens, pos0, next, draws_.logits(), true, draws_.top_vals(),
                                      draws_.top_ids(), nullptr, taps) ||
            next.size() != n) {
            return (err = "forward_prefill_batch (mixed) failed", false);
        }
        e_.write_stats.note_step(WritePath::kFused, writers, now_ms() - t0);
        for (uint32_t w = 0u; w < writers; ++w) e_.write_stats.note_lane(WritePath::kFused, 0u, 1u);
        keep_rings(runs, keep, taps);
        return answer_runs(logits, n, err);
    }
    // The rows of a batched read or fused step for the host (the engine scaled them): a missing row is a failed step,
    // not a row with no finite value.
    bool answer_runs(std::vector<std::vector<float>>& logits, size_t n, std::string& err) {
        logits.assign(n, {});
        for (const auto& w : draws_.wants()) {
            if (draws_.answer(w, 1.0f, logits[w.row])) continue;
            const size_t got = draws_.logits()->size() / vocab_;
            return (err = "forward_prefill_batch (mixed step of " + std::to_string(n) + " runs) returned " +
                          std::to_string(got) + " of " + std::to_string(n) + " logit rows", false);
        }
        return true;
    }
    bool keeps(uint32_t seat, uint32_t pos) const {
        return e_.levers.mixed_keep_df2 && e_.df2_ready && e_.async_stream.ready && ring_at(seat, pos) &&
               pos < e_.df2_max_pos;
    }
    // The kept writers' taps go to their rings (runs of kept rows from the highest down, as the own loop ingests
    // them); a kept writer's ring moves past its row, every other run's ring is lost.
    void keep_rings(std::span<const cs::MixedRun> runs, std::vector<uint8_t>& keep, uint32_t taps) {
        std::vector<int32_t> pc(taps), sc(taps);
        for (uint32_t b = 0u; b < taps; ++b) {
            pc[b] = int32_t(runs[b].pos);
            sc[b] = int32_t(runs[b].seat);
        }
        for (int32_t hi = int32_t(taps) - 1; hi >= 0;) {
            if (keep[size_t(hi)] == 0u) {
                --hi;
                continue;
            }
            int32_t lo = hi;
            while (lo > 0 && keep[size_t(lo - 1)] != 0u) --lo;
            const uint32_t cnt = uint32_t(hi - lo + 1);
            if (!e_.df2_ingest_ctx(cnt, pc.data() + lo, sc.data() + lo, cnt == 1u && sc[size_t(lo)] == 0, true,
                                   uint32_t(lo))) {
                std::fill(keep.begin() + lo, keep.begin() + hi + 1, uint8_t(0u));
            }
            hi = lo - 1;
        }
        for (size_t b = 0u; b < runs.size(); ++b) {
            if (keep[b] != 0u) {
                ring_to(runs[b].seat, runs[b].pos + 1u);
            } else if (runs[b].seat < ring_.size()) {
                if (runs[b].write && !keeps(runs[b].seat, runs[b].pos)) left_behind(runs[b].seat);  // a plain row
                ring_[runs[b].seat] = 0u;
            }
        }
    }

    // The own loop's batched prefill planner (plan_batched_prefill_group with its budget for the step's writers): only
    // pieces that end their prompt, no chat that needs its own drafter ring (unless batched_dflash2_serve).
    bool read_fit(cs::MixedStep& m) {
        std::vector<q3::PrefillCandidateInfo> pc;
        for (cs::MixedStep::Piece& p : m.pieces) {
            if (!p.last) continue;
            q3::PrefillCandidateInfo c{};
            c.slot_idx       = p.seat;
            c.prompt_len     = size_t(p.start) + p.rows;
            c.prefill_off    = p.start;
            c.needs_df2_ring = !e_.levers.batched_dflash2_serve && (p.start == 0u ? ring_seat(p.seat) : has_ring(p.seat));
            pc.push_back(c);
        }
        const size_t budget = rows_beside(uint32_t(m.seats.size()));
        const auto grp = q3::plan_batched_prefill_group(pc, budget, e_.max_seq,
                                                        std::min<uint32_t>(e_.max_batch, q3::kQwen4MaxBatchHard),
                                                        e_.levers.effective_batch_prefill_allow_sys_ckpt());
        uint32_t tot = 0u;
        for (cs::MixedStep::Piece& p : m.pieces) {
            if (std::find(grp.begin(), grp.end(), p.seat) == grp.end()) p.rows = 0u;
            tot += p.rows;
        }
        const uint32_t bkt = tot > 0u ? e_.effective_m_bucket(tot) : 0u;
        return grp.size() >= 2u && bkt != 0u && bkt <= e_.max_m;
    }
public:
    // A read step's rows beside `writers` chats that wait to write (prefill_interleave_slice, at least 1,024 up to four).
    uint32_t rows_beside(uint32_t writers) const {
        return uint32_t(q3::choose_prefill_interleave_chunk(e_.effective_prefill_chunk_for(e_.levers, e_.max_m), writers, 0u,
                                                            e_.levers.prefill_interleave_slice, true, antistall_cap()));
    }

private:
    // BANZ_PF_ANTISTALL_SLICE (64 to 4096, else none), read once.
    static uint32_t antistall_cap() {
        static const uint32_t cap = [] {
            const char* v = std::getenv("BANZ_PF_ANTISTALL_SLICE");
            const long  n = (v != nullptr && *v != '\0') ? std::strtol(v, nullptr, 10) : 0L;
            return (n >= 64L && n <= 4096L) ? uint32_t(n) : 0u;
        }();
        return cap;
    }

    // The batched read: the pieces in one forward_prefill_batch (logits only when a run wants them), the drafter
    // taps of every row when a seat keeps its ring; each such seat's ring reads its piece at its row offset.
    bool read_batch(std::span<const cs::MixedRun> runs, std::vector<int32_t>& next,
                    std::vector<std::vector<float>>& logits, std::string& err) {
        const size_t          n = runs.size();
        std::vector<int32_t>  flat;
        std::vector<uint32_t> sids(n), lens(n), pos0(n);
        bool                  rings = false;
        Wants                 wants;
        for (size_t b = 0u; b < n; ++b) {
            sids[b] = runs[b].seat;
            lens[b] = uint32_t(runs[b].toks.size());
            pos0[b] = runs[b].pos;
            flat.insert(flat.end(), runs[b].toks.begin(), runs[b].toks.end());
            if (runs[b].logits) wants.push_back({uint32_t(b), runs[b].ask});
            rings = rings || has_ring(runs[b].seat);
            forget_next(runs[b].seat);
            chats_[runs[b].seat].reading = false;
        }
        draws_.plan(uint32_t(n), std::move(wants), false, true);
        const bool taps = rings && e_.levers.batched_dflash2_serve && e_.df2_ready;
        if (!e_.forward_prefill_batch(flat, sids, lens, pos0, next, draws_.logits(), true, draws_.top_vals(),
                                      draws_.top_ids(), nullptr, taps ? uint32_t(flat.size()) : 0u) ||
            next.size() != n) {
            return (err = "forward_prefill_batch (batched read) failed", false);
        }
        rb_ = ReadBatchCounts{rb_.calls + 1u, rb_.pieces + n, rb_.rows + flat.size()};
        if (log_due(rb_.calls)) {
            std::fprintf(stderr, "[CORE_SERVE_LOOP] batched read: calls %llu, pieces %llu, rows %llu\n",
                         (unsigned long long)rb_.calls, (unsigned long long)rb_.pieces, (unsigned long long)rb_.rows);
        }
        read_rings(runs, taps);
        return answer_runs(logits, n, err);
    }
    // After a batched read: a ringed seat's drafter reads its piece (taps at its row offset in the call), else it
    // loses the ring, as the own loop's batched prefill.
    void read_rings(std::span<const cs::MixedRun> runs, bool taps) {
        uint32_t off = 0u;
        for (const cs::MixedRun& r : runs) {
            const uint32_t cl = uint32_t(r.toks.size());
            if (has_ring(r.seat)) {
                std::vector<int32_t> pc(cl), sc(cl, int32_t(r.seat));
                for (uint32_t i = 0u; i < cl; ++i) pc[i] = int32_t(r.pos + i);
                const bool by_seat = r.seat != 0u;
                const bool ok = taps && e_.df2_ingest_ctx(cl, pc.data(), by_seat ? sc.data() : nullptr, !by_seat, false, off);
                if (ok) ring_to(r.seat, r.pos + cl);
                else ring_[r.seat] = 0u;
            }
            off += cl;
        }
    }

    // Native MTP's drafts after `anchor` on seat 0 (none under its confidence bound).
    bool propose_mtp(int32_t anchor, uint32_t pos, uint32_t depth, std::vector<int32_t>& drafts) {
        q3::RaggedVerifyBatch rag{};
        if (!e_.native_mtp_propose(1u, depth, &anchor, &pos, e_.levers.mtp_conf_threshold, rag)) return false;
        const uint32_t rows = std::min(depth + 1u, rag.total_rows);
        drafts.clear();
        if (rows > 1u) drafts.assign(rag.tokens.begin() + 1, rag.tokens.begin() + std::ptrdiff_t(rows));
        return true;
    }

    bool draft(std::span<const int32_t> anchors, std::span<const uint32_t> pos, std::span<const uint32_t> seats,
               uint32_t rows, std::vector<int32_t>& drafts, std::string& err) {
        const uint32_t B = uint32_t(seats.size());
        std::vector<int32_t> kept;
        cycle_t0_ = now_ms();
        if (B == 1u && take_next(seats[0], pos[0], anchors[0], rows, kept)) {  // a declined cycle's block (own loop)
            drafts.assign(kept.begin() + 1, kept.end());
            return true;
        }
        std::vector<int32_t>  anc(anchors.begin(), anchors.end()), cp(B), blk(size_t(B) * rows, 0);
        std::vector<uint32_t> s(seats.begin(), seats.end());
        for (uint32_t b = 0u; b < B; ++b) cp[b] = int32_t(pos[b]);
        const uint32_t* sids = B == 1u ? (s[0] != 0u ? s.data() : nullptr) : seat_ids(s);
        if (!e_.df2_draft_block(B, anc.data(), cp.data(), blk.data(), true, rows, sids)) {
            lose_rings(seats);
            return (err = "df2_draft_block failed", false);
        }
        drafts.clear();
        for (uint32_t b = 0u; b < B; ++b) {
            drafts.insert(drafts.end(), blk.begin() + std::ptrdiff_t(b * rows + 1u),
                          blk.begin() + std::ptrdiff_t((b + 1u) * rows));
        }
        return true;
    }

    // The block the seat's last fused cycle drafted (or a declined cycle left) when it follows `anchor` at `pos`.
    bool take_next(uint32_t seat, uint32_t pos, int32_t anchor, uint32_t rows, std::vector<int32_t>& blk) {
        if (seat >= next_.size()) return false;
        NextBlock& n  = next_[seat];
        const bool ok = n.pos == pos && n.blk.size() == rows && n.blk[0] == anchor;
        if (ok) blk = std::move(n.blk);
        n.blk.clear();
        return ok;
    }

    // A fresh block for the joined cycle from the drafter. A failed drafter takes the seat's ring, so the chat writes on
    // without drafts (its ring no longer holds its rows; only a read of all of them would bring the drafter back),
    // logged and counted as the two call form's draft failure (Df2Drafts::draft_group).
    bool fresh_block(const cs::JoinedAsk& a, std::vector<int32_t>& blk) {
        blk.assign(a.rows, 0);
        int32_t  anchor = a.anchor, cp = int32_t(a.pos);
        uint32_t seat   = a.seat;
        if (e_.df2_draft_block(1u, &anchor, &cp, blk.data(), true, a.rows, seat != 0u ? &seat : nullptr)) {
            return true;
        }
        std::fprintf(stderr, "[DF2] drafter failed for 1 seats (df2_draft_block in the joined cycle, seat %u): they "
                             "write without drafts\n", seat);
        lose_rings(std::span<const uint32_t>(&seat, 1u));
        ++joined_lost_;
        return false;
    }

    // The fused lone cycle: its gates (the budget and the positions for two blocks, no vocabulary mask), the block it kept or a fresh one from the drafter, then
    // run_direct_fused_spec_cycle with the end token and budget checks. A declined cycle leaves the block for the two
    // call form; a failed drafter takes the ring (that form then writes without drafts).
    bool joined(const cs::JoinedAsk& a, cs::JoinedOut& out, std::string& err) {
        out = cs::JoinedOut{};
        const uint32_t kv_end = std::min(e_.max_seq, e_.df2_max_pos);
        if (a.seat >= ring_.size() || !ring_at(a.seat, a.pos) || a.budget < a.rows || a.pos + 2u * a.rows > kv_end ||
            (a.req != nullptr && a.req->vocab_bitmask.present)) {
            return true;
        }
        const double t0 = now_ms();
        std::vector<int32_t> blk;
        if (!take_next(a.seat, a.pos, a.anchor, a.rows, blk) && !fresh_block(a, blk)) return true;
        typename Eng::DirectFusedSpecResult res{};
        std::vector<int32_t>                next(a.rows, 0);
        uint32_t                            pos      = a.pos;
        bool                                declined = false;
        typename Eng::DirectFusedSpecSampleOpts draw{};
        if (a.req != nullptr) draw = draw_opts(a);
        wrote(a.seat, std::span<const int32_t>(&a.anchor, 1u));
        begin(1u);
        if (!e_.run_direct_fused_spec_cycle(a.seat, pos, blk.data(), a.budget, true, true, res, next.data(), declined,
                                            a.rows, a.req != nullptr ? &draw : nullptr)) {
            if (declined) unwrote(a.seat);
            if (!declined) return (err = "run_direct_fused_spec_cycle failed", false);
            next_[a.seat] = NextBlock{a.pos, std::move(blk)};
            return true;
        }
        if (a.seat == 0u) e_.cur_seq_pos = pos;
        if (res.next_valid) next_[a.seat] = NextBlock{pos, std::move(next)};
        out.declined = false;
        out.drafts.assign(blk.begin() + 1, blk.end());
        out.accepted = res.acc - 1u;
        out.next     = res.bonus;
        for (uint32_t r = 0u; a.req != nullptr && r < res.acc; ++r) {
            const int32_t tok = r + 1u < res.acc ? blk[r + 1u] : res.bonus;
            out.picks.push_back({res.score_nan[r] ? -1 : tok, res.probs[r], std::log(std::max(1e-30, res.probs[r]))});
        }
        wrote(a.seat, std::span<const int32_t>(blk).subspan(1u, out.accepted));
        e_.write_stats.note_one_lane_step(WritePath::kSpecOne, a.rows, a.rows - 1u, res.acc, now_ms() - t0);
        earn(a.seat, res.acc, true);
        return true;
    }
    // A declined cycle ran nothing: the two call form steps the anchor's thinking state again.
    void unwrote(uint32_t seat) {
        if (e_.steers()) chats_[seat].think = chats_[seat].before;
    }
    // The card's draw of a joined cycle's rows: the chat's settings, its step and, with penalties, its token counts (kept
    // from cycle to cycle: only the tokens since the last one are counted).
    typename Eng::DirectFusedSpecSampleOpts draw_opts(const cs::JoinedAsk& a) {
        typename Eng::DirectFusedSpecSampleOpts o{};
        o.enabled      = true;
        o.sampling     = cs::row_settings(a.req->sampling);
        o.emitted_base = a.step;
        if (!o.sampling.has_penalties()) return o;
        Chat& c = chats_[a.seat];
        if (c.counted == 0u || c.counted > a.held.size()) {
            c.held.reset(uint32_t(vocab_), banz_penalty::kDefaultDynamicMaxKPen);
            c.counted = 0u;
        }
        for (; c.counted < a.held.size(); ++c.counted) c.held.record_token(a.held[c.counted]);
        c.held.record_token(a.anchor);
        ++c.counted;
        o.pen_tracker = &c.held;
        return o;
    }

    // A draft check of the seat kept `kept` rows. A ring that started empty must earn its cost: with fewer rows than a
    // plain chat's time buys in 32 checks (48 with the fused cycle, else 74) the chat goes on without its drafter.
    void earn(uint32_t seat, uint32_t kept, bool lone) {
        Chat& c = chats_[seat];
        ++c.cycles;
        c.kept += kept;
        if (!c.cold || !lone || c.cycles < 32u) return;
        c.cold           = false;
        const bool fused = e_.direct_decode_.fused_spec_enabled() && (!c.draws || e_.levers.fused_spec_sampled);
        if (c.kept >= (fused ? 48u : 74u)) return;
        c.drafts    = false;
        ring_[seat] = 0u;
        forget_next(seat);
    }

    // May this batch with a chat past BANZ_BDF2_MAX_KV draft (qwen4_long_batch.hpp: one chain, no slow checks, the pay
    // table)? Its first opening gives every chat its lost drafter back.
    bool long_open(std::span<const uint32_t> seats, std::span<const int32_t> pos) {
        namespace lb = banz::qwen4::long_batch;
        long_ok_     = false;
        pay_ids_.clear();
        std::vector<uint32_t> s(seats.begin(), seats.end()), p(pos.begin(), pos.end());
        const uint32_t        longest = *std::max_element(p.begin(), p.end());
        if (e_.long_rule.most_chats == 0u || long_rows_ == 0u || longest + 4u < long_rows_) return false;
        std::vector<uint64_t> ids;
        uint64_t              group = 14695981039346656037ULL;
        for (const uint32_t seat : s) {
            ids.push_back(chats_[seat].id);
            group = (group ^ (ids.back() + 1u)) * 1099511628211ULL;
        }
        const auto path   = lb::check_path(s, p, e_.idx_rule_covered, e_.long_rule.any_slot);
        const auto answer = lb::long_step(long_gate_, e_.draft_pay ? &e_.draft_pay->table() : nullptr, s.size(), group, path,
                                          rearm_.on(), [&] {
                                              if (!e_.draft_pay->step(ids, longest)) return false;
                                              pay_ids_ = ids;
                                              return true;
                                          });
        for (size_t b = 0u; answer.rearm && b < s.size(); ++b) {
            if (!has_ring(s[b])) (void)give_back(s[b], p[b]);
        }
        return long_ok_ = answer.open;
    }

    bool settle(std::span<const uint32_t> seats, std::span<const uint32_t> pos, std::span<const uint32_t> kept,
                uint32_t rows, std::string& err) {
        const uint32_t        B = uint32_t(seats.size());
        std::vector<uint32_t> s(seats.begin(), seats.end()), p(pos.begin(), pos.end()), acc(kept.begin(), kept.end());
        std::vector<int32_t>  blk;
        for (const uint32_t seat : s) {
            if (rows_[seat].size() != rows) return (err = "settle of seat " + std::to_string(seat) + " with no verify", false);
            blk.insert(blk.end(), rows_[seat].begin(), rows_[seat].end());
        }
        const bool ok = B == 1u ? e_.commit_verify_rollback(1u, p.data(), acc.data(), blk.data(), rows, s[0])
                                : e_.commit_verify_rollback(B, p.data(), acc.data(), blk.data(), rows, 0u, seat_ids(s));
        if (!ok) return (err = "commit_verify_rollback failed", false);
        const double ms   = now_ms() - std::exchange(cycle_t0_, 0.0);
        const auto   path = B == 1u ? WritePath::kSpecOne : WritePath::kSpecBatch;
        if (B > 1u && long_ok_) long_gate_.checked(ms);
        if (B > 1u && !pay_ids_.empty()) e_.draft_pay->checked(pay_ids_, acc);
        e_.write_stats.note_step(path, B * rows, ms);
        for (uint32_t b = 0u; b < B; ++b) {
            e_.write_stats.note_lane(path, rows - 1u, acc[b]);
            wrote(s[b], std::span<const int32_t>(rows_[s[b]]).subspan(1u, acc[b] - 1u));
            rows_[s[b]].clear();
            if (s[b] == 0u) e_.cur_seq_pos = p[b];
            if (ring_[s[b]] != 0u) ring_to(s[b], p[b]);
            earn(s[b], acc[b], B == 1u);
        }
        return true;
    }

    // The open seat the request names, else the one whose live state holds the longest saved prefix of `ids`, else the
    // lowest (its chains are built, and seat 0's check reads its own taps).
    int32_t pick_seat(const cs::Request& r, std::span<const int32_t> ids, std::span<const uint8_t> open) {
        if (r.slot_affinity >= 0 && size_t(r.slot_affinity) < open.size() && open[size_t(r.slot_affinity)] != 0u) {
            return r.slot_affinity;
        }
        uint64_t idle = 0ULL;
        for (uint32_t s = 0u; s < open.size(); ++s) idle |= open[s] != 0u ? q3::slot_bit_u64(s) : 0ULL;
        const int32_t held = e_.pick_prefix_seat(ids, idle, drafts_ && may_draft(r),
                                                 r.has_checkpoint_id ? std::to_string(r.checkpoint_id) : std::string());
        return held >= 0 || idle == 0ULL ? held : int32_t(std::countr_zero(idle));
    }
    // The system prompt marks of the chat past `from` that no saved state of its seat holds yet.
    std::vector<uint32_t> marks(const cs::Request& r, std::span<const int32_t> ids, uint32_t from) {
        const auto at   = std::find_if(chats_.begin(), chats_.end(), [&r](const Chat& c) { return c.seated && c.id == r.id; });
        const auto seat = uint32_t(at - chats_.begin());
        std::vector<uint32_t> out;
        for (const size_t t : q3::resolve_qwen4_sys_ckpt_targets(ids.data(), ids.size(), from, r.sys_ckpt_ends)) {
            if (seat < chats_.size() && e_.holds_prefix(seat, ids.first(t), ring_seat(seat))) continue;
            out.push_back(uint32_t(t));
        }
        return out;
    }

    uint32_t restore(uint32_t seat, const cs::Request& r, std::span<const int32_t> ids, uint32_t limit) {
        if (seat >= ring_.size()) return 0u;
        const std::vector<int32_t> prompt(ids.begin(), ids.begin() + std::ptrdiff_t(std::min<size_t>(limit, ids.size())));
        const std::string          hint = r.has_checkpoint_id ? std::to_string(r.checkpoint_id) : std::string();
        uint32_t                   got  = 0u;
        Chat&                      c    = chats_[seat];
        // A saved prefix without a ring that is much longer wins: the chat keeps it and its drafter starts empty, or it
        // writes without one.
        if (ring_seat(seat) && e_.levers.df2_yield_to_prefix && e_.df2_ring_costs_prefix(prompt, hint, seat)) {
            c.cold = c.drafts = cold_ring_;
        }
        if (!e_.restore_prefix_checkpoint(prompt, got, ring_seat(seat) && !c.cold, hint, seat) || got == 0u) return 0u;
        if (c.cold && !e_.start_cold_df2_ring(seat, got)) c.cold = c.drafts = false;
        (void)e_.reset_mtp_slot_kv(seat);
        e_.idx_arena.invalidate_slot(seat);
        ring_[seat] = ring_seat(seat) ? 1u : 0u;
        rearm_.forget(seat);
        forget_next(seat);
        return got;
    }

    bool save(uint32_t seat, const cs::Request& r, std::span<const int32_t> ids, uint32_t n, cs::PrefixSaved& out) {
        const bool prompt_end = n == ids.size();
        if (prompt_end && !r.has_checkpoint_id && n < e_.levers.effective_prefix_ckpt_min_tokens()) return false;
        const uint64_t id = e_.prefix_cache.alloc_checkpoint_id(0ULL);
        if (id == 0ULL || n > ids.size()) return false;
        const std::vector<int32_t> toks(ids.begin(), ids.begin() + std::ptrdiff_t(n));
        uint64_t                   bytes = 0ULL;
        bool                       spec  = false;
        if (!e_.save_prefix_checkpoint(toks, std::to_string(id), ring_at(seat, n), &bytes, &spec, false, seat, n)) {
            return false;
        }
        out = cs::PrefixSaved{id, bytes, spec};
        return true;
    }

    Eng&                              e_;
    size_t                            vocab_;
    Drafter                           kind_;
    bool                              drafts_;  // DFlash2 rings
    bool                              keep_env_ = false;  // BANZ_MIXED_KEEP_DF2: drafting writers may fuse
    bool                              read_batch_ = false;  // BANZ_CORE_READ_BATCH=1
    std::vector<uint8_t>              ring_;  // the seat's drafter ring follows its chat
    std::vector<std::vector<int32_t>> rows_;  // each seat's last verify rows, for its settle
    struct NextBlock {
        uint32_t             pos = 0u;  // the anchor's position the block follows
        std::vector<int32_t> blk;       // the anchor, then the drafts (empty: none)
    };
    std::vector<NextBlock> next_;  // each seat's next block (the own loop's spec_mc_next_blk)
    uint64_t               joined_lost_ = 0u;
    cs::DraftRearm         rearm_;  // which seats lost their drafter to a plain step, and the switch
    std::vector<Chat>      chats_;
    RowDraws<Eng>          draws_;
    double                 cycle_t0_   = 0.0;  // the running two call cycle's start (0: none)
    bool                   early_blk4_ = false, cold_ring_ = false;
    uint32_t               long_rows_  = 4096u;
    banz::qwen4::long_batch::Gate long_gate_;
    bool                   long_ok_ = false;  // the long gate opened this step
    std::vector<uint64_t>  pay_ids_;          // the chats of a step the pay table opened, in its order
    ReadBatchCounts        rb_;
};

// BANZ_CORE_READ_BATCH: unset, "" or "1" on (1, with batch_prefill_serve), "0" off (0), anything else refused (-1).
inline int read_batch_switch(const char* v) {
    const std::string_view s = v != nullptr ? std::string_view(v) : std::string_view();
    if (s.empty() || s == "1") return 1;
    return s == "0" ? 0 : -1;
}

// Levers and switches of the loop this runner had before, set here and read by nothing now: one line names each.
template <class Eng>
void name_unread(const Eng& e) {
    const auto& lv  = e.levers;
    const auto  env = [](const char* name) {
        const char* v = std::getenv(name);
        return v != nullptr && *v != '\0' && std::string_view(v) != "0";
    };
    const std::pair<bool, const char*> set[] = {
        {lv.perslot_spec_ctrl, "perslot_spec_ctrl"},
        {lv.spec_megachain_k1, "spec_megachain_k1"},
        {lv.async_step_ring, "async_step_ring"},
        {lv.prompt_lookup_fastpath, "prompt_lookup_fastpath"},
        {lv.prefill_pool_trim, "prefill_pool_trim"},
        {lv.dflash2_block_size_auto || lv.dflash2_block_size != 8u, "dflash2_block_size (blocks: BANZ_CORE_DRAFT_ROWS)"},
        {env("BANZ_BDF2_VERIFY_BLK") || env("BANZ_BDF2_BLK_B2") || env("BANZ_BDF2_BLK_B4"),
         "BANZ_BDF2_VERIFY_BLK, BLK_B2, BLK_B4 (blocks: BANZ_CORE_DRAFT_ROWS)"},
        {env("BANZ_MIXED_KEEP_DF2_GATE"), "BANZ_MIXED_KEEP_DF2_GATE"},
        {env("BANZ_BDF2_STATS"), "BANZ_BDF2_STATS"},
        {env("BANZ_PREFIX_STOPS"), "BANZ_PREFIX_STOPS"},
    };
    for (const auto& [on, name] : set) {
        if (on) std::fprintf(stderr, "[WARN] [CORE_SERVE_LOOP] %s is set and read by nothing here\n", name);
    }
}

// The drafts' depth rule of this card: DFlash2 rings a seat, prompt lookup (the core's suffix index) or native MTP for
// a lone chat.
template <class Eng>
Df2Rule card_rule(const Eng& e, Drafter kind, uint32_t long_rows) {
    Df2Rule rule{};
    rule.sampled = e.levers.spec_sampled_verify;
    if (kind == Drafter::kDf2) {
        rule.max_batch = std::min<uint32_t>(rule.max_batch, e.levers.batched_dflash2_max_b);
        // A card whose check reads the index keys as they are has no long rule (nor one with BANZ_BDF2_MAX_KV=0).
        rule.max_kv        = e.kv_direct_int4_layout || long_rows == 0u ? UINT32_MAX : long_rows;
        rule.max_positions = std::min(e.max_seq, e.df2_max_pos);
        rule.past_limit    = true;
        return rule;
    }
    rule.max_batch     = 1u;
    rule.batch_rows    = 1u;
    rule.max_kv        = UINT32_MAX;
    rule.max_positions = e.max_seq;
    rule.suffix        = kind == Drafter::kLookup;
    if (kind == Drafter::kMtp) {
        rule.sampled   = false;
        rule.lone_rows = 1u + std::clamp(e.levers.mtp_draft_k, q3::kQwen4MtpMinK, q3::kQwen4MtpMaxK);
    }
    return rule;
}

template <class Eng>
Drafter card_drafter(Eng& e) {
    const std::string mode = e.levers.effective_drafter_mode();
    if (!e.async_stream.ready || e.max_m < 8u) return Drafter::kNone;
    if (mode == "dflash2") {
        if (e.df2_ready && !e.levers.batched_dflash2_serve) {
            std::fprintf(stderr, "[WARN] [CORE_SERVE_LOOP] no drafts: batched_dflash2_serve is off\n");
        }
        return e.df2_ready && e.levers.batched_dflash2_serve ? Drafter::kDf2 : Drafter::kNone;
    }
    if (mode == "prompt_lookup") return Drafter::kLookup;
    return mode == "mtp" && e.serves_mtp() ? Drafter::kMtp : Drafter::kNone;
}

// The runner's serve on the core loop over its engine: the ready frame, its drafter, its prefix store
// (prefix_prefill_skip), get_levers and pictures; returns the exit code (1: the loop ended on a failed card, the runner
// then exits at once when the card is poisoned).
template <class Eng>
int serve_engine(Eng& e, q3::StdioJsonlChannel& ch, size_t vocab, const char* model) {
    const auto refuse = [](const std::string& why) { return (std::fprintf(stderr, "[CORE_SERVE_LOOP] refused: %s\n", why.c_str()), 2); };
    const uint32_t seats   = std::max<uint32_t>(1u, e.max_batch);
    const uint32_t piece   = std::max<uint32_t>(1u, e.effective_prefill_chunk_for(e.levers, e.max_m));
    const Drafter  kind    = card_drafter(e);
    const int      batched = read_batch_switch(std::getenv("BANZ_CORE_READ_BATCH"));
    if (batched < 0) return refuse("BANZ_CORE_READ_BATCH must be unset, 0 or 1");
    std::string derr;
    auto        rows = banz::core::serve::draft_rows::from_env(derr);  // the core's block per chat count (unset: off)
    if (!derr.empty()) return refuse(derr);
    name_unread(e);
    const char*     max_kv    = std::getenv("BANZ_BDF2_MAX_KV");
    const uint32_t  long_rows = max_kv != nullptr && *max_kv != '\0' ? uint32_t(std::strtoul(max_kv, nullptr, 10)) : 4096u;
    EngineCard<Eng> card(e, vocab, kind);
    card.set_long_rows(long_rows);
    card.set_read_batch(batched == 1);
    card.set_rearm(kind == Drafter::kDf2 && q3::read_bool_env_flag("BANZ_QWEN4_DF2_REARM", false));
    CardStepper stepper(card.card_ops(piece), seats, [&e] { return e.estimate_free_hbm_bytes(); },
                        [&card] { return card.healthy(); });
    if (e.levers.prefix_prefill_skip) stepper.set_prefix_store(card.store_ops());
    stepper.set_steering(e.steer_chats.get());
    stepper.set_seats([&card](uint32_t s, const cs::Request& r, const std::string& p, std::string& err) { return card.seat_chat(s, r, p, err); },
                      [&card](uint32_t s) { card.seat_left(s); });
    stepper.set_all_free([&e] { e.idle_trim(); });
    Df2Rule rule  = card_rule(e, kind, long_rows);
    rule.by_count = kind == Drafter::kDf2 ? std::move(rows) : std::nullopt;
    if (rule.by_count) std::fprintf(stderr, "%s\n", banz::core::serve::draft_rows::start_line(*rule.by_count).c_str());
    std::fprintf(stderr, "[CORE_SERVE_LOOP] batched read %s, drafter rearm %s, joined cycle %s\n",
                 card.reads_batched() ? "on" : "off", card.rearm().on() ? "on" : "off", card.joins() ? "on" : "off");
    Df2Drafts  drafter(card.df2_ops(), rule);
    LoopExtras extras;
    extras.levers        = [&e] { return e.levers.to_json(); };
    extras.pictures      = banz::qvis::lever_on();
    extras.refuse_levers = true;
    extras.tokens_behind = e.levers.async_host_pipeline;
    extras.piece_rows    = [&e](size_t prompt) { return e.effective_prefill_chunk_for(e.levers, uint32_t(prompt)); };
    if (!make_guide(vocab, extras)) return 2;
    auto cfg = sched_config(seats, e.max_seq, piece);
    cfg.solo_prefill_budget = cfg.concurrent_prefill_budget = piece;  // a step reads up to a whole piece, writers or not
    cfg.beside = {4u, card.rows_beside(1u), card.rows_beside(5u)};
    cfg.shortest_remaining_prefill_first = e.levers.prefill_shortest_first;
    cfg.ends_apart                       = true;
    ch.send_ready(model, 1u, e.levers.preserve_thinking, e.levers.reasoning_effort, seats, true, true,
                  e.levers.prefix_prefill_skip, true, 0u, ready_fields(extras));
    return run(stepper, ch, cfg, vocab, kind != Drafter::kNone ? &drafter : nullptr, extras);
}

// --stand-in FILE: the core loop on written replies instead of a card (banz/core/serve/stand_in.hpp); the levers, seats
// and piece are those of the start that was asked. Returns the process exit code.
template <class Levers>
int serve_stand_in(const Levers& levers, q3::StdioJsonlChannel& ch, const std::string& file, const std::string& rank_pack,
                   size_t vocab, const char* model, const sc::SchedConfig& cfg) {
    cs::stand_in::Replies replies;
    std::error_code       none;
    std::string           why  = replies.load(file, uint32_t(vocab));
    const uintmax_t       pack = std::filesystem::file_size(rank_pack, none);
    if (why.empty() && none) why = "stand-in: no " + rank_pack;
    if (!why.empty()) {
        std::fprintf(stderr, "[FAIL] setup: %s\n", why.c_str());
        return 2;
    }
    std::fprintf(stderr, "[WARN] stand-in: no card, the replies are written in a file\n");
    cs::stand_in::Stepper cards(std::move(replies), uint32_t(vocab), pack);
    LoopExtras            extras;
    extras.levers = [&levers] { return levers.to_json(); };
    ch.send_ready(model, 1u, levers.preserve_thinking, levers.reasoning_effort, cfg.max_slots, true, true, false, true, 0u);
    return run(cards, ch, cfg, vocab, nullptr, extras);
}

}  // namespace banz_qwen4_core_serve
