// SPDX-License-Identifier: Apache-2.0
// Chats over a row decoder: the serve loop's stepper (core/serve/batch_stepper.hpp) on whatever runs one step of rows,
// and the loop set up from a model's spec. Prompt pieces and writing rows of any chats share a step. A chat slot owns
// its rings (decoder_kv.hpp) for the whole context, so a free slot is all a chat waits for. Header only, model free.
#pragma once

#include "banz/core/decoder/decoder_kv.hpp"
#include "banz/core/decoder/spec_tree_oncard.hpp"
#include "banz/core/decoder/spec_tree_packet.hpp"
#include "banz/core/serve/batch_loop.hpp"
#include "banz/core/serve/beside_writers.hpp"
#include "banz/core/serve/prefill_thermal_guard.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace banz::core::decoder {

struct StepperShape {
    uint32_t slots    = 1u;
    uint32_t context  = 0u;  // tokens a slot's rings hold
    uint32_t max_rows = 1u;  // rows of the largest step
    uint32_t vocab    = 0u;
    uint32_t verify   = 0u;  // the most drafts a slot checks and takes back; 0: none
    uint32_t keep     = 0u;  // rows an ended chat goes back at most for its next turn (RankOptions::keep_rows); 0: none kept
    uint32_t solo     = 0u;  // rows of a prompt's step while nobody writes (solo_prompt_rows); 0: max_rows
};

class DecoderStepper final : public serve::BatchStepper {
public:
    // One step of `rows`, the logits of its first `logit_rows` rows (DecoderCrew::step).
    using Step = std::function<bool(std::span<const StepRow> rows, uint32_t logit_rows,
                                    std::vector<std::vector<float>>& logits, std::string* err)>;

    // The same where the cards find the greedy tokens (DecoderCrew::step_picked): logits only of the rows `full` marks.
    using PickedStep = std::function<bool(std::span<const StepRow> rows, uint32_t logit_rows, std::span<const uint8_t> full,
                                          std::vector<std::vector<float>>& logits, std::vector<int32_t>& picks, std::string* err)>;

    // The memory left on the fullest card (DecoderCrew::free_bytes). It has no default: with a 0 in the frames the HTTP
    // server refuses every chat after its own boot check.
    using FreeBytes = std::function<uint64_t()>;

    static constexpr uint32_t kMaxSpecTreeRows = 144u;

    DecoderStepper(const StepperShape& shape, Step step, FreeBytes free_bytes)
        : shape_(shape),
          step_(std::move(step)),
          free_bytes_(std::move(free_bytes)),
          next_(shape.slots, 0),
          spec_tree_oncard_(spec_tree::spec_tree_oncard_from_env()) {}

    const StepperShape& shape() const noexcept { return shape_; }
    void                pick_on_cards(PickedStep step) { picked_step_ = std::move(step); }
    void                set_spec_tree_oncard(bool on) noexcept { spec_tree_oncard_ = on; }
    bool                spec_tree_oncard() const noexcept { return spec_tree_oncard_; }

    // The card's verify of one packed tree (DecoderRank::verify_trees_card, core_spec_tree_verify_oncard). Unset, false, or
    // a Result no path of the tree gives: the host verifies, as without it.
    using CardVerify = std::function<bool(const spec_tree::wire::Packet& packet, spec_tree::wire::Result& result, std::string* err)>;
    void     verify_on_card(CardVerify verify) { card_verify_ = std::move(verify); }
    uint64_t card_verify_misses() const noexcept { return card_misses_; }

    // Runs on-card spec-tree verification when BANZ_CORE_SPEC_TREE_ONCARD is enabled: on the card through verify_on_card's
    // callback where one is set and the tree packs, else on the host (the same words: card 4 gate 2, diff_words=0);
    // when off, evaluates only root row 0 (exact non-speculative identity).
    bool verify_tree_step(const spec_tree::TreeLayout& tree,
                          std::span<const spec_tree::CandidateRow> target_rows,
                          std::span<const spec_tree::ProbRow> draft_q_rows,
                          const spec_tree::VerifyConfig& cfg, spec_tree::PathResult& out,
                          uint32_t active_chats, std::string& err) const {
        const uint32_t chats = std::max(1u, active_chats);
        if (tree.valid() && uint64_t(chats) * uint64_t(tree.count) > kMaxSpecTreeRows) {
            out = {};
            err = "decoder stepper: tree batch exceeds 144-row planner cap (" +
                  std::to_string(uint64_t(chats) * uint64_t(tree.count)) + " rows)";
            return false;
        }
        if (spec_tree_oncard_ && card_verify_ && card_verified(tree, target_rows, draft_q_rows, cfg, out)) return true;
        const char* why = nullptr;
        const bool ok = spec_tree::verify_tree_or_fallback(
            spec_tree_oncard_, tree, target_rows, draft_q_rows, cfg, out, &why);
        if (!ok && why != nullptr) err = std::string("decoder stepper: ") + why;
        return ok;
    }

    // The rings keep the old chat's rows: a new chat never reads past its own position, and writes each row first.
    bool reset_slot(uint32_t slot_id, std::string& err) override {
        if (slot_id >= shape_.slots) return (err = "decoder stepper: no slot " + std::to_string(slot_id), false);
        next_[slot_id] = 0;
        return true;
    }

    bool step_batch(const std::vector<serve::BatchRow>& rows, uint32_t, bool,
                    std::vector<std::vector<float>>& logits_out, std::string& err) override {
        return run(rows, false, logits_out, err, [this](const std::vector<StepRow>& step, uint32_t want, const std::vector<size_t>&,
                                                 std::vector<std::vector<float>>& logits, std::string& e) {
            return step_(step, want, logits, &e);
        });
    }

    bool step_batch_greedy(const std::vector<serve::BatchRow>& rows, uint32_t bucket, bool overhead,
                           std::vector<std::vector<float>>& logits_out, std::vector<int32_t>& greedy_out, std::string& err) override {
        const bool any = std::any_of(rows.begin(), rows.end(), [](const serve::BatchRow& r) { return r.want_greedy; });
        if (!picked_step_ || !any) return serve::BatchStepper::step_batch_greedy(rows, bucket, overhead, logits_out, greedy_out, err);
        greedy_out.assign(rows.size(), -1);
        return run(rows, true, logits_out, err, [&](const std::vector<StepRow>& step, uint32_t want, const std::vector<size_t>& order,
                                              std::vector<std::vector<float>>& logits, std::string& e) {
            std::vector<uint8_t> full(want);
            std::vector<int32_t> picks;
            for (uint32_t k = 0u; k < want; ++k) full[k] = rows[order[k]].want_logits ? 1u : 0u;
            if (!picked_step_(step, want, full, logits, picks, &e)) return false;
            for (uint32_t k = 0u; k < want; ++k) {
                if (rows[order[k]].want_greedy) greedy_out[order[k]] = picks[k];
            }
            return true;
        });
    }

    uint32_t max_verify_depth() const override { return shape_.verify; }
    // A refused row stays in the rings until its position is fed again: no row reads past its own position.
    bool rollback_slot(uint32_t slot_id, std::span<const int32_t> tail, uint64_t committed, std::string& err) override {
        if (shape_.verify == 0u) return serve::BatchStepper::rollback_slot(slot_id, tail, committed, err);
        if (slot_id >= shape_.slots || committed > uint64_t(next_[slot_id]) ||
            uint64_t(next_[slot_id]) - committed > shape_.verify) {
            return (err = "decoder stepper: slot " + std::to_string(slot_id) + " does not go back to " + std::to_string(committed), false);
        }
        next_[slot_id] = static_cast<int32_t>(committed);
        return true;
    }

    uint32_t max_prefix_truncate_room() const override { return shape_.keep; }
    // An ended chat's slot goes on after its first `committed` tokens: the rings still hold what those rows read.
    bool resume_slot(uint32_t slot_id, std::span<const int32_t>, uint64_t committed, bool, std::string& err) override {
        if (slot_id >= shape_.slots || committed > uint64_t(next_[slot_id]) ||
            uint64_t(next_[slot_id]) - committed > uint64_t(shape_.keep) + shape_.verify) {
            return (err = "decoder stepper: slot " + std::to_string(slot_id) + " does not go on at " + std::to_string(committed), false);
        }
        next_[slot_id] = static_cast<int32_t>(committed);
        return true;
    }

    uint64_t free_hbm_bytes() const override { return free_bytes_(); }
    // Only a step refused before it reached a card leaves the ranks as they were.
    bool last_step_refused() const override { return refused_; }

private:
    // The card's verdict on `tree` in `out`: true when it ran and its words make a path of the tree. A tree the packet
    // cannot carry (a row of more than 64 candidates, past the sampling scratch) goes to the host without a word; a failed
    // launch or a word no path gives is counted, and logged the first time.
    bool card_verified(const spec_tree::TreeLayout& tree, std::span<const spec_tree::CandidateRow> target_rows,
                       std::span<const spec_tree::ProbRow> draft_q_rows, const spec_tree::VerifyConfig& cfg,
                       spec_tree::PathResult& out) const {
        spec_tree::wire::Packet packet;
        spec_tree::wire::Result result{};
        if (!tree.valid() || !spec_tree::wire::pack(tree, target_rows, draft_q_rows, cfg, packet)) return false;
        std::string why;
        if (card_verify_(packet, result, &why) && spec_tree::wire::unpack(tree, result, out)) return true;
        if (card_misses_++ == 0u) {
            std::fprintf(stderr, "[WARN] decoder stepper: the card's tree verify missed, the host verifies: %s\n",
                         why.empty() ? "a Result no path of the tree gives" : why.c_str());
        }
        return false;
    }

    // One step of `rows`, those that want an answer first, through `exec(step rows, rows with logits, their order, logits, err)`.
    // `greedy`: a greedy row wants one too. A step without any still takes one: a plan has at least one.
    template <typename Exec>
    bool run(const std::vector<serve::BatchRow>& rows, bool greedy, std::vector<std::vector<float>>& logits_out, std::string& err, const Exec& exec) {
        std::vector<int32_t> next = next_;
        err                       = refusal(rows, next);
        refused_                  = !err.empty();
        if (refused_) return false;
        std::vector<size_t> order(rows.size());
        for (size_t i = 0u; i < order.size(); ++i) order[i] = i;
        const auto rest = std::stable_partition(order.begin(), order.end(), [&](size_t i) { return rows[i].want_logits || (greedy && rows[i].want_greedy); });
        const auto want = static_cast<uint32_t>(rest - order.begin());
        std::vector<StepRow> step;
        for (const size_t i : order) {
            step.push_back({rows[i].token, rows[i].position, static_cast<int32_t>(rows[i].slot_id)});
        }
        std::vector<std::vector<float>> logits;
        if (!exec(step, std::max(1u, want), order, logits, err)) return false;
        next_ = std::move(next);
        logits_out.assign(rows.size(), {});
        for (uint32_t k = 0u; k < want; ++k) {
            logits[k].resize(std::min<size_t>(logits[k].size(), shape_.vocab));  // a split head may end in padding
            logits_out[order[k]] = std::move(logits[k]);
        }
        return true;
    }

    // Why `rows` cannot run, else empty; `next` moves on to each slot's position after them.
    std::string refusal(const std::vector<serve::BatchRow>& rows, std::vector<int32_t>& next) const {
        if (rows.empty() || rows.size() > shape_.max_rows) {
            return "decoder stepper: a step of " + std::to_string(rows.size()) + " rows, 1 to " +
                   std::to_string(shape_.max_rows) + " fit";
        }
        for (const serve::BatchRow& r : rows) {
            const std::string who = "decoder stepper: slot " + std::to_string(r.slot_id) + " position " +
                                    std::to_string(r.position);
            if (r.slot_id >= shape_.slots || r.position < 0 || r.position >= static_cast<int32_t>(shape_.context)) {
                return who + " is outside the rings";
            }
            if (r.position != next[r.slot_id]) return who + ", the chat stands at " + std::to_string(next[r.slot_id]);
            if (r.token < 0 || r.token >= static_cast<int32_t>(shape_.vocab)) return who + ": token " + std::to_string(r.token);
            if (r.rope_position >= 0 || r.embed != nullptr) {
                return who + ": a tree or picture row, this decoder reads tokens only";
            }
            if (r.tree_meta != 0u) {
                if (!spec_tree_oncard_) {
                    return who + ": a tree or picture row, this decoder reads tokens only";
                }
                if (rows.size() > kMaxSpecTreeRows) {
                    return "decoder stepper: tree batch exceeds 144-row planner cap (" +
                           std::to_string(rows.size()) + " rows)";
                }
                if ((r.tree_meta & 0xFFFFu) == 0u) {
                    return who + ": invalid empty tree ancestor mask";
                }
            }
            ++next[r.slot_id];
        }
        return "";
    }

    StepperShape         shape_;
    Step                 step_;
    PickedStep           picked_step_{};  // unset: the host looks through the logits
    FreeBytes            free_bytes_;
    std::vector<int32_t> next_;  // the next position of each slot
    bool                 refused_          = false;
    bool                 spec_tree_oncard_ = false;
    CardVerify           card_verify_{};       // unset: the host verifies every tree
    mutable uint64_t     card_misses_ = 0u;    // card verifies that fell back to the host
};

// The serve loop of a model over `stepper`: its end tokens, vocabulary and final softcap from the spec. A step holds
// at most the stepper's rows: `prompt_rows` of prompt pieces beside writing chats, a full step when nobody writes.
// The factor before the cap is on the logits already (DecoderRank::logits), so only the cap is handed on.
inline std::unique_ptr<serve::BatchLoop> make_serve_loop(const ge::ModelGraphSpec& spec, DecoderStepper& stepper,
                                                         serve::Wire& wire, serve::Inbox& inbox, uint32_t prompt_rows) {
    const StepperShape&       shape = stepper.shape();
    serve::sched::SchedConfig cfg;
    cfg.max_slots                 = serve::sched::clamp_slots(shape.slots);
    cfg.max_positions             = shape.context;
    cfg.solo_prefill_budget       = shape.solo > 0u ? std::min(shape.solo, shape.max_rows) : shape.max_rows;
    const uint32_t room           = shape.max_rows > shape.slots ? shape.max_rows - shape.slots : 1u;
    // A step holds a row a chat beside its prompt rows, so prompt rows above that room are cut to it; said, never silent.
    if (prompt_rows > room) {
        std::fprintf(stderr, "[WARN] prompt rows %u above the room of a %u row step beside %u chats: prompt pieces beside writers run at %u rows\n",
                     prompt_rows, shape.max_rows, shape.slots, room);
    }
    cfg.concurrent_prefill_budget = std::clamp(prompt_rows, 1u, room);
    cfg.shortest_beside           = serve::beside_writers::shortest_beside();
    cfg.prefill_chunk_isolate     = serve::prefill_thermal::prefill_chunk_isolate_from_env();
    cfg.thermal_guard             = serve::prefill_thermal::thermal_policy_from_env();
    inbox.set_token_bound(spec.vocab_size);
    auto loop = std::make_unique<serve::BatchLoop>(stepper, wire, inbox, spec.vocab_size, cfg);
    serve::ModelFacts facts;
    facts.end_tokens  = spec.eos_token_ids;
    facts.think_marks = {spec.think_open_ids, spec.think_close_ids};
    loop->set_model_facts(std::move(facts));
    loop->set_max_batch_rows(shape.max_rows);
    loop->set_prefix_reuse(shape.keep > 0u);
    loop->set_keep_ended_chats(shape.keep > 0u);
    loop->set_final_softcap(static_cast<float>(spec.final_logit_softcap));
    return loop;
}

}  // namespace banz::core::decoder
