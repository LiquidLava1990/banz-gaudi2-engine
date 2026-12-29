// SPDX-License-Identifier: Apache-2.0
// Serve loop, part 1: the rows of one step (BatchRow), a rollback order, and BatchStepper, the one card call a tick
// that the loop plans apart from (a fake stepper drives the loop on CPU). Moved from the tools serve header
// (coreserve slice 2), in the core namespace since dsloop2.
#pragma once

#include "banz/core/drafts/draft_tree.hpp"
#include "banz/core/kv_host.hpp"
#include "banz/core/prompt_pass.hpp"
#include "banz/core/sampling/topk64.hpp"
#include "banz/core/serve/batch_sched.hpp"
#include "banz/core/serve/best_ids.hpp"
#include "banz/core/serve/joined_cycle.hpp"
#include "banz/core/serve/model_facts.hpp"
#include "banz/core/serve/prefix_store.hpp"
#include "banz/core/serve/stops.hpp"
#include "banz/core/steer/steer_chats.hpp"
#include "banz/core/step_rerun.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace banz::core::serve {

// The page of the host RAM tier the loop drives (BatchStepper::kv_host); a model's tier uses the same page.
inline constexpr uint32_t kKvHostPageTokens = 128u;
using KvHostStore                           = ::banz::core::kvhost::Store<kKvHostPageTokens>;

struct TopkRow {
    std::array<banz_topk::TopkCandidate, kSampleTopK> cands{};
    uint32_t                                         count = 0u;
    bool                                             valid = false;
};

struct BatchRow {
    uint32_t slot_id       = 0u;
    int32_t  position      = 0;
    int32_t  token         = 0;
    bool     want_logits   = false;
    bool     want_greedy   = false;
    bool     want_topk     = false;
    bool     want_tap      = true;
    int32_t  rope_position = -1;  // < 0: equals `position`; >= 0: tree logical depth position P + depth
    uint32_t tree_meta     = 0u;  // 0: linear causal; non-zero: ((node_idx & 7u) << 8u) | tree_mask8
    const uint16_t* embed  = nullptr; // optional BF16 [hidden] vision token override
    int32_t  ladder_end    = 0;  // BANZ_PROMPT_LADDER: a row before it runs the layers below the ladder only (0: none)
    int32_t  ladder_from   = 0;  // BANZ_CORE_LADDER_LAYERS: the slot's ladder start before alignment (0: off)
    RowAsk*  ask           = nullptr;  // a want_logits row its chat's settings draw: the card may draw it itself
};

struct RollbackReq {
    uint32_t                 slot_id   = 0u;
    std::span<const int32_t> tail{};
    uint64_t                 committed = 0u;
};

// Multi-row step interface consumed by BatchLoop (protocol v2).
class BatchStepper {
public:
    virtual ~BatchStepper() = default;
    virtual bool reset_slot(uint32_t slot_id, std::string& err) = 0;
    virtual bool step_batch(const std::vector<BatchRow>& rows,
                            uint32_t padded_bucket,
                            bool zero_overhead_sync,
                            std::vector<std::vector<float>>& logits_out,
                            std::string& err) = 0;
    // Multi-row step that also returns pre-reduced greedy argmax tokens (`greedy_out[i]`, -1 if not requested
    // or non-finite) for rows with `want_greedy == true`, avoiding full-vocab gather on TP ranks.
    virtual bool step_batch_greedy(const std::vector<BatchRow>& rows,
                                   uint32_t padded_bucket,
                                   bool zero_overhead_sync,
                                   std::vector<std::vector<float>>& logits_out,
                                   std::vector<int32_t>& greedy_out,
                                   std::string& err) {
        std::vector<BatchRow> req = rows;
        for (BatchRow& r : req) {
            if (r.want_greedy) r.want_logits = true;
        }
        if (!step_batch(req, padded_bucket, zero_overhead_sync, logits_out, err)) return false;
        greedy_out.assign(rows.size(), -1);
        for (size_t i = 0u; i < rows.size(); ++i) {
            if (!rows[i].want_greedy) continue;
            if (i < logits_out.size() && !logits_out[i].empty()) {
                const std::vector<int32_t> best = best_ids(logits_out[i], 1u);
                if (has_finite_best(logits_out[i], best)) greedy_out[i] = best[0];
            }
            if (!rows[i].want_logits && i < logits_out.size()) logits_out[i].clear();
        }
        return true;
    }
    // Multi-row step that also returns pre-reduced top-64 BF16 candidates (`topk_out[i]`) for rows with
    // `want_topk == true`, avoiding full-vocab gather across TP ranks for T > 0 sampled decode & MTP verify.
    virtual bool step_batch_reduced(const std::vector<BatchRow>& rows,
                                    uint32_t padded_bucket,
                                    bool zero_overhead_sync,
                                    std::vector<std::vector<float>>& logits_out,
                                    std::vector<int32_t>& greedy_out,
                                    std::vector<TopkRow>& topk_out,
                                    std::string& err) {
        std::vector<BatchRow> req = rows;
        for (BatchRow& r : req) {
            if (r.want_topk) r.want_logits = true;
        }
        if (!step_batch_greedy(req, padded_bucket, zero_overhead_sync, logits_out, greedy_out, err)) return false;
        topk_out.assign(rows.size(), TopkRow{});
        for (size_t i = 0u; i < rows.size(); ++i) {
            if (!rows[i].want_topk) continue;
            if (i < logits_out.size() && !logits_out[i].empty()) {
                const std::vector<float>& row = logits_out[i];
                const std::vector<int32_t> top = best_ids(row, kSampleTopK);
                if (has_finite_best(row, top)) {
                    topk_out[i].count = static_cast<uint32_t>(std::min<size_t>(top.size(), kSampleTopK));
                    for (uint32_t j = 0u; j < topk_out[i].count; ++j) {
                        topk_out[i].cands[j] = {banz_topk::f32_to_bf16_rne(row[size_t(top[j])]), top[j]};
                    }
                    topk_out[i].valid = (topk_out[i].count > 0u);
                }
            }
            if (!rows[i].want_logits && i < logits_out.size()) logits_out[i].clear();
        }
        return true;
    }
    virtual uint64_t free_hbm_bytes() const = 0;
    // The chat slots' steering on and off values the loop sets at every seat, nullptr while steering is off
    // (BANZ_CORE_STEER, banz/core/steer/steer_session.hpp).
    virtual ::banz::core::steer::Chats* steering() { return nullptr; }
    // The last failed step_batch* call was a step some rank refused twice (banz/core/step_rerun.hpp): the crew is
    // healthy, so only the chats of that step end. False for any other failure (the default).
    virtual bool last_step_refused() const { return false; }
    // Step reruns since boot and how many of them were refused again (none by default).
    virtual banz::core::rerun::Counts step_rerun_counts() const { return {}; }
    // The deepest speculative verify a slot takes back (session::max_verify_depth); 0: no verify (the default).
    virtual uint32_t max_verify_depth() const { return 0u; }
    // Chat slot `slot_id` back at `committed` positions after a verify, `tail` its last kept tokens (the n-gram look
    // back, FedTail); a stepper with no verify refuses it.
    virtual bool rollback_slot(uint32_t slot_id, std::span<const int32_t> tail, uint64_t committed, std::string& err) {
        (void)slot_id;
        (void)tail;
        (void)committed;
        return (err = "this stepper takes no speculative verify", false);
    }
    // Batched multi-slot rollback (defaults to serial rollback_slot for fake/unit-test steppers).
    virtual bool rollback_slots_batch(std::span<const RollbackReq> reqs, std::string& err) {
        for (const RollbackReq& r : reqs) {
            if (!rollback_slot(r.slot_id, r.tail, r.committed, err)) return false;
        }
        return true;
    }
    // Compacts winning speculative tree branch KV rows from physical slots [root_pos + src_node] into
    // contiguous slots [root_pos + dst_slot]. Never called when Branch A wins (already contiguous: zero copy).
    virtual bool compact_tree_kv(uint32_t slot_id, int32_t root_pos,
                                 std::span<const drafts::KvCompactMove> moves, std::string& err) {
        (void)slot_id;
        (void)root_pos;
        (void)moves;
        (void)err;
        return true;
    }
    // Shared KV pages (BANZ_UNIFIED_KV_POOL=1); with a slice a slot nothing is ever short. kv_pages_short: the pages
    // missing before a chat of `tokens` fits on any slot. kv_reserve: the slot keeps its first `keep` tokens' pages and
    // holds `tokens`. kv_release: the slot's KV is dead.
    virtual uint32_t kv_pages_short(uint32_t tokens) const {
        (void)tokens;
        return 0u;
    }
    virtual bool kv_reserve(uint32_t slot_id, uint32_t keep, uint32_t tokens, std::string& err) {
        (void)slot_id;
        (void)keep;
        (void)tokens;
        (void)err;
        return true;
    }
    virtual void kv_release(uint32_t slot_id) { (void)slot_id; }
    // A chat takes seat `slot_id`, before its prefix is restored or its first row runs: the model prepares what it keeps
    // a seat (its pictures from `pictures`, the request's picture stage, empty for text). False: the chat is answered
    // with `err` and leaves. seat_left: that chat left, however it ended.
    virtual bool seat_chat(uint32_t slot_id, const Request& req, const std::string& pictures, std::string& err) {
        (void)slot_id;
        (void)req;
        (void)pictures;
        (void)err;
        return true;
    }
    virtual void seat_left(uint32_t slot_id) { (void)slot_id; }
    // The last seated chat left its seat: the model may give back what only chats need (default: nothing).
    virtual void all_free() {}
    // Host RAM tier of the pages (the model's switch sizes it), nullptr without one. Its copies ride on every order;
    // kv_host_pump moves them on when no step runs. kv_page: the card page behind page `p` of a slot.
    virtual KvHostStore* kv_host() { return nullptr; }
    virtual bool kv_host_pump(std::string& err) {
        (void)err;
        return true;
    }
    virtual uint32_t kv_page(uint32_t slot_id, uint32_t p) const {
        (void)slot_id;
        return p;
    }
    // Maximum safe truncation depth (ring - window) for bit-exact in-HBM prefix reuse; 0 disables reuse.
    virtual uint32_t max_prefix_truncate_room() const { return 0u; }
    // BANZ_PROMPT_LADDER: the model's prompt ladder (banz/core/prompt_pass.hpp; empty: none) and the rows a prompt piece
    // holds (a ladder end is aligned to it so a single chat's pieces never mix lower only and whole rows).
    virtual banz::core::PromptLadder prompt_ladder() const { return {}; }
    virtual uint32_t                 prompt_piece_rows() const { return 0u; }
    // Resumes an idle slot at `committed` positions for in-HBM prefix reuse; restores n-gram state and
    // optionally clears DSpark MTP state when `clear_mtp` is true (truncation).
    virtual bool resume_slot(uint32_t slot_id, std::span<const int32_t> tail, uint64_t committed,
                             bool clear_mtp, std::string& err) {
        (void)clear_mtp;
        return rollback_slot(slot_id, tail, committed, err);
    }
    // Optional cross-tick lookahead hint for the next prefill chunk's Engram prefetch.
    virtual void set_next_prefill_hint(std::span<const BatchRow> next_rows, uint32_t next_bucket) {
        (void)next_rows;
        (void)next_bucket;
    }
    // The logit scale of row `row`'s logits in the last step: the loop's draw applies it to the row as handed (an FP8
    // head's BF16 row), one rounding as the model's own sampler. 1: the row is final.
    virtual float logit_scale(size_t row) const {
        (void)row;
        return 1.0f;
    }
    // The read and write rule's mixed setting (banz/core/read_write_order.hpp): a step of prompt pieces and writers
    // runs whole when the stepper takes it as one card call; it may cut or drop pieces of `plan` (not every one).
    // False: it cannot, the loop reads the pieces now and the writers write the next step. Default: every step whole.
    virtual bool fit_mixed(sched::StepPlan& plan) {
        (void)plan;
        return true;
    }
    // The joined cycle (banz/core/serve/joined_cycle.hpp): offers_joined says the stepper has it; joined_cycle runs it
    // for one writer, `out.declined` when it ran nothing. False with `err`: a failed call (last_step_refused says
    // whether the card is healthy). Default: no joined cycle, every step takes the two call form.
    virtual bool offers_joined() const { return false; }
    virtual bool joined_cycle(const ::banz::core::serve::JoinedAsk& ask, ::banz::core::serve::JoinedOut& out,
                              std::string& err) {
        (void)ask;
        (void)err;
        out = ::banz::core::serve::JoinedOut{};
        return true;
    }
    // The model's own prefix store (banz/core/serve/prefix_store.hpp), nullptr without one. With it the loop asks the
    // store for a seat and a restore at admission, cuts the prompt's pieces at its marks and has it save there.
    virtual ::banz::core::serve::PrefixStoreOps* prefix_store() { return nullptr; }
    // Prefix stops (banz/core/serve/stops.hpp): one stop order of the crew, the same on every rank (a reader's window to host, or a
    // stop's rows into another slot); a stepper without the stops refuses it.
    virtual bool prefix_stop(prefix_stops::Order& order, std::string& err) {
        (void)order;
        return (err = "this stepper has no prefix stop order", false);
    }
};

}  // namespace banz::core::serve
