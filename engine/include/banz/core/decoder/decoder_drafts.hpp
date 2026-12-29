// SPDX-License-Identifier: Apache-2.0
// A row decoder's drafter on the core serve loop (core/serve/spec_decoder.hpp): it plans how many tokens each writing
// chat checks, from the core's rows by chat count (BANZ_CORE_DRAFT_ROWS) or by measured price (follow_prices), and gets them from the drafter's one call for
// all chats. The core owns the accept, the take back, the counts and the frames. Nothing to settle here: a refused row
// is written over when its position is fed again (block_drafter_rank.hpp). Header only, model free.
#pragma once

#include "banz/core/decoder/block_drafter_rank.hpp"
#include "banz/core/decoder/decoder_matrix_attn.hpp"
#include "banz/core/decoder/shared_checks.hpp"
#include "banz/core/serve/draft_drawn.hpp"
#include "banz/core/serve/draft_prices.hpp"
#include "banz/core/serve/draft_rows.hpp"
#include "banz/core/serve/owed_rate.hpp"
#include "banz/core/serve/spec_decoder.hpp"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <functional>
#include <map>
#include <mutex>
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace banz::core::decoder {

// Why a drafter with blocks of `block` tokens cannot fill `rows`, else empty. A block holds the last real token too.
inline std::string draft_rows_refusal(const serve::draft_rows::Table& rows, uint32_t block) {
    if (rows.most() < 2u) return "BANZ_CORE_DRAFT_ROWS=" + rows.text() + " never asks for a draft";
    if (rows.most() <= block) return "";
    return "BANZ_CORE_DRAFT_ROWS=" + rows.text() + " asks for " + std::to_string(rows.most()) + " rows a chat, the drafter's block has " +
           std::to_string(block);
}

class DecoderDrafts final : public serve::DraftSource {
public:
    // `depth` tokens after each seat's last one (DecoderCrew::draft).
    using Draft = std::function<bool(std::span<const DraftSeat> seats, uint32_t depth,
                                     std::vector<std::vector<int32_t>>& out, std::string* err)>;

    // `max_rows`: rows of the largest step.
    DecoderDrafts(serve::draft_rows::Table rows, uint32_t max_rows, Draft draft)
        : rows_(std::move(rows)), max_rows_(max_rows), draft_(std::move(draft)) {}

    // The drafts a chat can check at any count.
    uint32_t most() const noexcept { return rows_.most() - 1u; }

    // From here on the table is only the start: the drafts of each chat follow the times told below and what it kept
    // (serve/draft_prices.hpp). `run_rows`, `run_seats`: the sizes steps and draft calls run at; `laid_rows` where chats
    // share readers.
    using Laid = std::function<uint32_t(std::span<const uint32_t>)>;
    void follow_prices(std::function<uint32_t(uint32_t)> run_rows, std::function<uint32_t(uint32_t)> run_seats, Laid laid_rows = {}) {
        laid_rows_ = laid_rows;
        prices_.emplace(serve::draft_prices::Limits{most(), max_rows_, std::move(run_rows), std::move(run_seats), std::move(laid_rows)});
    }
    // Chats that draw their words get drafts as greedy ones do (serve/draft_drawn.hpp).
    void draft_drawn(serve::draft_drawn::Mode mode) noexcept { drawn_.set(mode); }
    void step_took(uint32_t rows, double ms) {
        if (prices_) prices_->step_took(rows, ms);
    }
    // The same for the step of `rows` itself, all with logits.
    void step_took(std::span<const StepRow> rows, double ms) {
        if (prices_ && laid_rows_) return prices_->size_took(laid_rows_(check_runs(rows)), ms);
        step_took(static_cast<uint32_t>(rows.size()), ms);
    }
    // Chats check drafts beside prompt pieces too (serve/beside_writers.hpp).
    void     draft_beside(bool on) noexcept { beside_ = on; }
    bool     fits_beside() const override { return beside_ && !turns_.plain(); }
    // Drafts beside a prompt in turns, by whether the oldest one has the rows it is owed (serve/owed_rate.hpp). Needs
    // follow_prices and draft_beside. `now`: the clock in ms, the steady one if none.
    void prompt_owed(bool on, serve::owed_rate::Turns::Now now = {}) { turns_.set(on, std::move(now)); }
    bool asks_load() const override { return owes(); }
    std::optional<serve::sched::PromptTurn> prompt_turn(const serve::sched::PromptLoad& load) override {
        if (!owes()) return std::nullopt;
        const auto turn = turns_.next(load);
        if (turns_.finished() && turns_.finished()->ms >= kLongReadMs) note_read(*turns_.finished());
        return turn;
    }
    const serve::owed_rate::Turns& turns() const noexcept { return turns_; }
    uint64_t beside_steps() const noexcept { return beside_steps_; }  // that checked drafts
    // The time of the step last planned beside prompt pieces, whose first `logit_rows` rows got logits; any other: nothing.
    void beside_took(std::span<const StepRow> rows, uint32_t logit_rows, double ms) {
        const uint32_t pieces = std::exchange(planned_beside_, 0u);
        if (pieces == 0u || !prices_ || logit_rows > rows.size()) return;
        prices_->beside_took(laid_rows_ ? laid_rows_(check_runs(rows.first(logit_rows))) : logit_rows, pieces, ms);
    }
    void draft_took(uint32_t seats, double ms) {
        if (prices_) prices_->draft_took(seats, ms);
    }

    // The table's drafts for every chat that may draft, cut to its room and to the step. None beside prompt pieces, unless
    // draft_beside asks for them: then cut to the rows the pieces leave.
    bool plan_depths(const serve::DepthAsk& ask, std::vector<uint32_t>& depths) override {
        const auto n = static_cast<uint32_t>(ask.slots.size());
        depths.assign(n, 0u);
        drawn_.step(ask.chats);
        {
            const std::lock_guard<std::mutex> hold(lines_mu_);
            for (uint32_t i = 0u; i < n && i < ask.chats.size() && i < ask.positions.size(); ++i) seen(ask.slots[i], ask.chats[i], ask.positions[i]);
        }
        planned_beside_ = 0u;
        if (n == 0u || (ask.mixed && !beside_) || ask.plain) return true;
        const uint32_t taken = beside_rows(ask);
        if (taken + n > max_rows_ || (ask.mixed && owes() && (turns_.plain() || taken != beside_rows(turns_.drafts_beside(), 1u)))) return true;
        planned_beside_ = taken;
        depths          = prices_ ? priced(ask, taken) : from_table(ask, max_rows_ - taken);
        note_beside(ask, depths);
        return true;
    }

    bool draft(uint32_t slot, int32_t p, int32_t anchor, uint32_t depth, std::vector<int32_t>& out,
               std::string& err) override {
        serve::DraftReq r;
        r.slot = slot, r.p = p, r.anchor = anchor, r.depth = depth;
        std::vector<serve::DraftOut> outs;
        if (!draft_batch({r}, outs, err)) return false;
        out = std::move(outs[0].tokens);
        return true;
    }

    // One call at the deepest chat's depth; each chat keeps what it asked for.
    bool draft_batch(const std::vector<serve::DraftReq>& reqs, std::vector<serve::DraftOut>& outs,
                     std::string& err) override {
        outs.assign(reqs.size(), {});
        std::vector<DraftSeat> seats;
        std::vector<size_t>    whose;
        uint32_t               depth = 0u;
        for (size_t i = 0u; i < reqs.size(); ++i) {
            if (reqs[i].depth == 0u) continue;
            seats.push_back({static_cast<int32_t>(reqs[i].slot), reqs[i].p, reqs[i].anchor});
            whose.push_back(i);
            depth = std::max(depth, reqs[i].depth);
        }
        if (seats.empty()) return true;
        std::vector<std::vector<int32_t>> got;
        if (!draft_(seats, depth, got, &err)) return false;
        if (got.size() != seats.size()) return (err = "the drafter answered for another number of chats", false);
        for (size_t k = 0u; k < whose.size(); ++k) {
            got[k].resize(std::min<size_t>(got[k].size(), reqs[whose[k]].depth));
            outs[whose[k]].tokens = std::move(got[k]);
            asked_[reqs[whose[k]].slot] = {static_cast<uint32_t>(seats.size()), reqs[whose[k]].depth};
        }
        return true;
    }

    // `kept` rows of the check stay: the chat's last token and its first kept - 1 drafts.
    bool commit(uint32_t slot, int32_t p, uint32_t kept, std::string&) override {
        const auto it = asked_.find(slot);
        if (it == asked_.end() || kept == 0u) return true;
        if (prices_) prices_->checked(slot, it->second.second, std::min(kept - 1u, it->second.second));
        {
            const std::lock_guard<std::mutex> hold(lines_mu_);
            std::vector<uint64_t>&            n = kept_[it->second];
            n.resize(std::max<size_t>(n.size(), it->second.second + 1u));
            ++n[std::min(kept - 1u, it->second.second)];
            note_check(slot, p, it->second.second, kept - 1u);
        }
        asked_.erase(it);
        return true;
    }

    // How many checks kept 0, 1, 2, ... drafts, by the chats that drafted together and the drafts each asked: what a
    // smaller table entry would have kept follows from it, as the drafter always fills its whole block.
    // The check that ends a chat is not settled by the core and not in here. Safe from any thread (a signal's watcher).
    std::string kept_lines() const {
        const std::lock_guard<std::mutex> hold(lines_mu_);
        std::string                       out;
        for (const auto& [ask, counts] : kept_) {
            out += "[KEPT] " + std::to_string(ask.first) + " chats, " + std::to_string(ask.second) + " drafts each, checks by drafts kept:";
            for (const uint64_t c : counts) out += " " + std::to_string(c);
            out += "\n";
        }
        return out;
    }

    // The checks of the last kTracedChats chats by place: "<position>:<drafts>:<kept>", for a judge that holds the texts.
    std::string trace_lines() const {
        const std::lock_guard<std::mutex> hold(lines_mu_);
        std::string                       out;
        for (const Trace& t : traces_) {
            out += "[KEPT_AT] chat " + std::to_string(t.chat) + ", prompt " + std::to_string(t.first) + ":";
            for (const Check& c : t.checks) {
                out += " " + std::to_string(c.position) + ":" + std::to_string(c.drafts) + ":" + std::to_string(c.kept);
            }
            out += "\n";
        }
        return out;
    }

    // The drafter's rule for the core: its own depths and nothing else that drafts.
    drafts::DraftPolicy policy() const {
        drafts::DraftPolicy p;
        p.mode        = drafts::DraftMode::Fixed;
        p.fixed_nextn = most();
        p.block_size  = most();
        return p;
    }
    static serve::SpecSwitches switches() {
        serve::SpecSwitches s;
        s.suffix = false;
        return s;
    }

private:
    // A mask or an answer format is not known to the drafter: such a chat, greedy by its settings or not, reads as drawn.
    bool may_draft(const serve::DepthAsk& ask, size_t i) const {
        return ask.greedy[i] != 0u || (drawn_.on() && (i >= ask.masked.size() || ask.masked[i] == 0u));
    }
    // The rows the step's prompt pieces run at: each piece in whole groups, together a power of two of them, and the last row of
    // each, which may be read.
    static uint32_t beside_rows(const serve::DepthAsk& ask) noexcept { return ask.mixed ? beside_rows(ask.prompt_rows, ask.prompt_pieces) : 0u; }
    static uint32_t beside_rows(uint32_t rows, uint32_t pieces) noexcept {
        const uint32_t more = std::max(pieces, 1u) - 1u, groups = (rows + kSharedRows - 1u) / kSharedRows + more;
        return std::bit_ceil(groups) * kSharedRows + more + 1u;
    }
    std::vector<uint32_t> from_table(const serve::DepthAsk& ask, uint32_t rows) const {
        const auto            n     = static_cast<uint32_t>(ask.slots.size());
        const uint32_t        depth = std::min(rows_.rows(n), std::max(1u, rows / n)) - 1u;
        std::vector<uint32_t> depths(n, 0u);
        for (uint32_t i = 0u; i < n; ++i) depths[i] = may_draft(ask, i) ? std::min(depth, ask.rooms[i]) : 0u;
        return depths;
    }
    static constexpr double kLongReadMs = 5000.0;  // questions are not told of
    static void note_read(const serve::owed_rate::Read& r) {
        std::fprintf(stderr, "[PROMPT_OWED] a prompt was read: %.0f rows in %.1f s, plain steps would have read %.0f; %llu steps ahead, %llu behind, %llu plain\n", r.rows, r.ms / 1e3,
                     r.plain_rows, (unsigned long long)r.mixed, (unsigned long long)r.behind, (unsigned long long)r.plain);
    }
    void note_beside(const serve::DepthAsk& ask, const std::vector<uint32_t>& depths) {
        if (!ask.mixed || std::all_of(depths.begin(), depths.end(), [](uint32_t d) { return d == 0u; })) return;
        if (beside_steps_++ > 0u) return;
        std::fprintf(stderr, "[DRAFT_BESIDE] first step of drafts beside a prompt: %zu chats write, %u prompt rows\n", depths.size(), ask.prompt_rows);
    }
    std::vector<uint32_t> priced(const serve::DepthAsk& ask, uint32_t beside) {
        serve::draft_prices::Ask chats;
        chats.beside = beside, chats.readers = ask.prompt_pieces;
        chats.start = rows_.rows(static_cast<uint32_t>(ask.slots.size()));
        for (size_t i = 0u; i < ask.slots.size(); ++i) {
            chats.chats.push_back({ask.slots[i], ask.chats.empty() ? 0u : ask.chats[i], may_draft(ask, i) ? ask.rooms[i] : 0u});
        }
        if (!ask.mixed || !owes()) return prices_->plan(chats);
        return draft_turns_.next(chats.chats, turns_.drafters(uint32_t(chats.chats.size())), std::min(most(), kSharedRows - 1u), max_rows_ - beside, [this](std::span<const uint32_t> rows) { return laid_rows_ ? laid_rows_(rows) : std::accumulate(rows.begin(), rows.end(), 0u); });
    }
    bool owes() const noexcept { return turns_.on() && prices_ && beside_; }

    static constexpr size_t kTracedChats = 128u, kTracedChecks = 1024u;
    struct Check {
        int32_t  position = 0;
        uint32_t drafts = 0u, kept = 0u;
    };
    struct Trace {
        uint64_t           chat  = 0u;
        int32_t            first = 0;  // the position of its first written token: its prompt's length
        std::vector<Check> checks;
    };
    void seen(uint32_t slot, uint64_t chat, int32_t position) {
        const auto [it, fresh] = chat_of_.try_emplace(slot, chat);
        if (!fresh && it->second == chat) return;
        it->second = chat;
        traces_.push_back({chat, position, {}});
        if (traces_.size() > kTracedChats) traces_.pop_front();
    }
    void note_check(uint32_t slot, int32_t position, uint32_t drafts, uint32_t kept) {
        const auto who = chat_of_.find(slot);
        if (who == chat_of_.end()) return;
        const auto t = std::find_if(traces_.rbegin(), traces_.rend(), [&](const Trace& x) { return x.chat == who->second; });
        if (t != traces_.rend() && t->checks.size() < kTracedChecks) t->checks.push_back({position, drafts, kept});
    }

    mutable std::mutex           lines_mu_;  // kept_, traces_ and chat_of_: written by the loop, read by kept_lines from any thread
    std::map<uint32_t, uint64_t> chat_of_;  // by slot
    std::deque<Trace>            traces_;
    std::optional<serve::draft_prices::Planner> prices_;  // none: the table
    Laid                                        laid_rows_;
    serve::owed_rate::Turns  turns_;
    serve::owed_rate::DraftTurns draft_turns_;
    bool                     beside_ = false;
    uint32_t                 planned_beside_ = 0u;  // rows of the prompt pieces of the step last planned
    uint64_t                 beside_steps_ = 0u;
    serve::draft_rows::Table rows_;
    uint32_t                 max_rows_;
    serve::draft_drawn::Side drawn_;
    Draft                    draft_;
    std::map<uint32_t, std::pair<uint32_t, uint32_t>>              asked_;  // by slot: chats of its draft call, its depth
    std::map<std::pair<uint32_t, uint32_t>, std::vector<uint64_t>> kept_;
};

}  // namespace banz::core::decoder
