// SPDX-License-Identifier: Apache-2.0
// Qwen4's DFlash2 drafts on the core serve loop (BANZ_CORE_SERVE_LOOP=1). The model gives two card calls, propose
// (a block of drafts after each anchor) and settle (each seat keeps the rows the core accepted), the verify rows go
// through the card's verify call (banz/core/serve/piece_card.hpp), and the depth rule of the main runner's own loop
// is here. The core (SpecDecoder and BatchLoop) owns the accept, the take back order, the counts and the frames.
// The rule (banz_qwen4_runner.cpp on_decode_batch, live levers dflash2_block_size=8, batched_dflash2_serve with
// max_b 8, BANZ_BDF2_MAX_KV 4096, BANZ_MIXED_KEEP_DF2=1): a lone writer verifies a block of `lone_rows`; 2 to
// `max_batch` writers a block of `batch_rows` each, or none at all; no drafts in a step with prompt pieces (the
// drafter is kept), for a chat that draws on the host unless spec_sampled_verify is on and it has no vocabulary
// mask (the core then draws each verify row as the own loop's sampled verify), past a writer's room (no block is
// cut short), or in a batch with a writer past the long rule unless the card's long gate opens. With the core's rows by
// chat count (BANZ_CORE_DRAFT_ROWS, banz/core/serve/draft_rows.hpp) the block at each count is the table's instead of
// the lone and batch blocks (1 row: plain); a card checks a batch only for the seats it takes together (Df2Ops::takes).
// A chat whose drafter a plain step took gets it back when the step would draft and the core's rule says so
// (Df2Ops::may_rearm, rearm; the own loop's BANZ_QWEN4_DF2_REARM=1: when it writes alone).
#pragma once

#include "banz/core/serve/draft_rows.hpp"
#include "banz_dsv41_serve.hpp"

#include <algorithm>
#include <cstdio>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace banz_qwen4_core_serve {

namespace sv = banz::dsv41::serve;

struct Df2Rule {
    uint32_t lone_rows     = 8u;     // block a lone writer verifies (the anchor and its drafts)
    uint32_t batch_rows    = 4u;     // block each writer of a batch verifies
    uint32_t max_batch     = 8u;     // most writers that draft together
    uint32_t max_kv        = 4096u;  // the long rule: a batch writer at max_kv - 4 or later needs the long gate
    uint32_t max_positions = 0u;     // a chat drafts only when its prompt and a lone block fit
    bool     sampled       = false;  // spec_sampled_verify: a chat that draws on the host drafts too (not with a mask)
    bool     past_limit    = false;  // a chat's last block may run past its token limit
    bool     suffix        = false;  // the core's suffix index drafts first (prompt lookup)
    std::optional<banz::core::serve::draft_rows::Table> by_count{};  // the core's block per chat count (unset: off)
};

// The block `n` writers verify each under `rule` (1: plain).
inline uint32_t df2_rows(const Df2Rule& rule, size_t n) {
    if (rule.by_count) return rule.by_count->rows(uint32_t(std::min<size_t>(n, UINT32_MAX)));
    return n == 1u ? rule.lone_rows : rule.batch_rows;
}
// The deepest block the rule asks at any count.
inline uint32_t df2_top_rows(const Df2Rule& rule) {
    return rule.by_count ? rule.by_count->most() : std::max(rule.lone_rows, rule.batch_rows);
}

struct Df2Ops {
    // Drafts for each seat: `rows - 1` tokens after `anchors[b]` (fed at `pos[b]`) into
    // `drafts[b * (rows - 1) ...]`. False: the drafter failed; those seats stop drafting for their chat.
    std::function<bool(std::span<const int32_t> anchors, std::span<const uint32_t> pos, std::span<const uint32_t> seats,
                       uint32_t rows, std::vector<int32_t>& drafts, std::string& err)>
        draft;
    // Instead of `draft` (left empty): up to `depth` drafts after a seat's anchor, none when it has none to give (the
    // chat writes plain); both empty: only the core's suffix index drafts. False: that seat stops drafting.
    std::function<bool(uint32_t seat, int32_t anchor, uint32_t pos, uint32_t depth, std::vector<int32_t>& drafts)> propose;
    // After the core's accept: seat `seats[b]`, which verified `rows` rows from `pos[b]` (0: as many as its check, the
    // drafts were not a block of `draft`), keeps `kept[b]` of them
    // (its anchor and the accepted drafts); its state and drafter ring follow.
    std::function<bool(std::span<const uint32_t> seats, std::span<const uint32_t> pos, std::span<const uint32_t> kept,
                       uint32_t rows, std::string& err)>
        settle;
    // The card's long gate for a batch with a writer past the long rule (empty: closed).
    std::function<bool(std::span<const uint32_t> seats, std::span<const int32_t> pos)> long_open;
    // The seat's drafter holds every row before `pos` (empty: always); a seat that is not ready drafts no block.
    std::function<bool(uint32_t seat, int32_t pos)> ready;
    // Chats whose drafter the card lost outside a draft call (a joined cycle's drafter; empty: none).
    std::function<uint64_t()> lost;
    // The card checks these seats together in one call (empty: any seats).
    std::function<bool(std::span<const uint32_t> seats)> takes;
    // The seat, not ready, may get its lost drafter back in a step of `writers` writers (empty: never). The rule is
    // the core's (banz/core/serve/draft_rearm.hpp); `rearm` is the card's act: the drafter follows to `pos`.
    std::function<bool(uint32_t seat, size_t writers)> may_rearm;
    std::function<bool(uint32_t seat, int32_t pos)>    rearm;
};

// One step's depths under `rule`. `drafts(seat)`: the seat's chat still has its drafter. `long_open`: the card's
// long gate for this batch. `takes`: the card checks these seats together.
inline std::vector<uint32_t> df2_depths(const Df2Rule& rule, const sv::DepthAsk& ask,
                                        const std::function<bool(uint32_t)>& drafts, bool long_open,
                                        bool takes = true) {
    const size_t          n = ask.slots.size();
    std::vector<uint32_t> none(n, 0u);
    if (n == 0u || ask.mixed || ask.plain || n > rule.max_batch || !takes) return none;
    const uint32_t rows = df2_rows(rule, n);
    if (rows < 2u) return none;
    for (size_t i = 0u; i < n; ++i) {
        const bool long_chat = n > 1u && uint64_t(ask.positions[i]) + 4u >= rule.max_kv;
        const bool masked    = i < ask.masked.size() && ask.masked[i] != 0u;
        const bool verifies  = ask.greedy[i] || (rule.sampled && !masked);  // the own loop's allow_ss
        if (!verifies || !drafts(ask.slots[i]) || ask.rooms[i] < rows - 1u || (long_chat && !long_open)) {
            return none;
        }
    }
    return std::vector<uint32_t>(n, rows - 1u);
}

// The core loop's drafter for Qwen4 (sv::DraftSource over Df2Ops): plans the depths by the rule, proposes through
// the card's drafter, settles the verify rows after the core's accept.
class Df2Drafts final : public sv::DraftSource {
public:
    Df2Drafts(Df2Ops ops, Df2Rule rule) : ops_(std::move(ops)), rule_(rule) {}

    const Df2Rule& rule() const noexcept { return rule_; }
    bool           past_limit() const override { return rule_.past_limit; }
    // Chats that lost their drafter: a failed draft call here, or the card's own (a joined cycle).
    uint64_t       lost() const { return lost_ + (ops_.lost ? ops_.lost() : 0u); }

    bool plan_depths(const sv::DepthAsk& ask, std::vector<uint32_t>& depths) override {
        for (size_t i = 0u; i < ask.slots.size(); ++i) latch(ask.slots[i], ask.chats[i], ask.positions[i]);
        const bool            takes = !ops_.takes || ops_.takes(ask.slots);
        std::vector<uint32_t> back;  // seats whose lost drafter comes back when the step drafts
        depths = df2_depths(
            rule_, ask, [this, &ask, &back](uint32_t s) { return seat(s).drafts && (ready(ask, s) || may_rearm(ask, s, back)); },
            long_open(ask), takes);
        const bool drafts = !depths.empty() && depths[0] != 0u;
        if (drafts && !rearm(ask, back)) depths.assign(depths.size(), 0u);
        return true;
    }

    bool draft(uint32_t slot, int32_t p, int32_t anchor, uint32_t depth, std::vector<int32_t>& out,
               std::string& err) override {
        std::vector<sv::DraftOut> outs;
        sv::DraftReq              r{};
        r.slot   = slot;
        r.p      = p;
        r.anchor = anchor;
        r.depth  = depth;
        if (!draft_batch({r}, outs, err)) return false;
        out = std::move(outs[0].tokens);
        return true;
    }
    bool commit(uint32_t slot, int32_t p, uint32_t kept, std::string& err) override {
        return commit_batch({sv::CommitReq{slot, p, kept, false, {}}}, err);
    }

    // One card call for the seats with the same depth.
    bool draft_batch(const std::vector<sv::DraftReq>& reqs, std::vector<sv::DraftOut>& outs, std::string&) override {
        outs.assign(reqs.size(), sv::DraftOut{});
        if (!ops_.draft) return (propose_each(reqs, outs), true);
        std::vector<bool> done(reqs.size(), false);
        for (size_t i = 0u; i < reqs.size(); ++i) {
            if (done[i] || reqs[i].depth == 0u) continue;
            std::vector<size_t> same;
            for (size_t k = i; k < reqs.size(); ++k) {
                if (!done[k] && reqs[k].depth == reqs[i].depth) same.push_back(k);
            }
            for (size_t k : same) done[k] = true;
            draft_group(reqs, same, outs);
        }
        return true;
    }

    // One card call for the seats that verified as many rows.
    bool commit_batch(const std::vector<sv::CommitReq>& reqs, std::string& err) override {
        std::vector<bool> done(reqs.size(), false);
        for (size_t i = 0u; i < reqs.size(); ++i) {
            if (done[i]) continue;
            const uint32_t        rows = seat(reqs[i].slot).rows;
            std::vector<uint32_t> seats, pos, kept;
            for (size_t k = i; k < reqs.size(); ++k) {
                if (done[k] || seat(reqs[k].slot).rows != rows) continue;
                done[k] = true;
                seats.push_back(reqs[k].slot);
                pos.push_back(uint32_t(reqs[k].p));
                kept.push_back(reqs[k].kept);
            }
            if (!ops_.settle(seats, pos, kept, rows, err)) return false;
        }
        return true;
    }

private:
    struct Seat {
        uint64_t chat   = 0u;
        bool     drafts = false;
        uint32_t rows   = 0u;  // rows of the seat's last verify
    };

    Seat& seat(uint32_t s) {
        if (s >= seats_.size()) seats_.resize(s + 1u);
        return seats_[s];
    }

    // A new chat on a seat drafts when its prompt and a lone block fit.
    void latch(uint32_t s, uint64_t chat, int32_t pos) {
        Seat& st = seat(s);
        if (st.chat == chat) return;
        st.chat   = chat;
        st.drafts = rule_.max_positions == 0u || uint64_t(pos) + df2_top_rows(rule_) <= rule_.max_positions;
        st.rows   = 0u;
    }

    bool ready(const sv::DepthAsk& ask, uint32_t s) const {
        if (!ops_.ready) return true;
        for (size_t i = 0u; i < ask.slots.size(); ++i) {
            if (ask.slots[i] == s) return ops_.ready(s, ask.positions[i]);
        }
        return false;
    }

    bool may_rearm(const sv::DepthAsk& ask, uint32_t s, std::vector<uint32_t>& back) const {
        if (!ops_.may_rearm || !ops_.may_rearm(s, ask.slots.size())) return false;
        back.push_back(s);
        return true;
    }
    // The card gives each seat in `back` its drafter at its position; false when one stays lost.
    bool rearm(const sv::DepthAsk& ask, const std::vector<uint32_t>& back) const {
        for (const uint32_t s : back) {
            const auto at = std::find(ask.slots.begin(), ask.slots.end(), s);
            if (at == ask.slots.end() || !ops_.rearm || !ops_.rearm(s, ask.positions[size_t(at - ask.slots.begin())])) {
                return false;
            }
        }
        return true;
    }

    bool long_open(const sv::DepthAsk& ask) const {
        if (!ops_.long_open || ask.slots.size() < 2u) return false;
        return ops_.long_open(ask.slots, ask.positions);
    }

    // Each seat's own drafts (Df2Ops::propose), as many as it has; a failed one takes the drafter from its chat.
    void propose_each(const std::vector<sv::DraftReq>& reqs, std::vector<sv::DraftOut>& outs) {
        for (size_t i = 0u; ops_.propose && i < reqs.size(); ++i) {
            const sv::DraftReq& r = reqs[i];
            if (ops_.propose(r.slot, r.anchor, uint32_t(r.p), r.depth, outs[i].tokens)) continue;
            outs[i].tokens.clear();
            seat(r.slot).drafts = false;
            ++lost_;
        }
    }

    // The drafts of the seats in `same` (one depth) from one card call; a failed call leaves them without drafts
    // and takes the drafter from their chats.
    void draft_group(const std::vector<sv::DraftReq>& reqs, const std::vector<size_t>& same,
                     std::vector<sv::DraftOut>& outs) {
        const uint32_t        depth = reqs[same[0]].depth;
        std::vector<int32_t>  anchors, drafts;
        std::vector<uint32_t> pos, seats;
        for (size_t k : same) {
            anchors.push_back(reqs[k].anchor);
            pos.push_back(uint32_t(reqs[k].p));
            seats.push_back(reqs[k].slot);
        }
        std::string err;
        if (!ops_.draft(anchors, pos, seats, depth + 1u, drafts, err) || drafts.size() != same.size() * depth) {
            std::fprintf(stderr, "[DF2] drafter failed for %zu seats (%s): they write without drafts\n", same.size(),
                         err.c_str());
            for (size_t k : same) seat(reqs[k].slot).drafts = false;
            lost_ += same.size();
            return;
        }
        for (size_t b = 0u; b < same.size(); ++b) {
            const auto from = drafts.begin() + std::ptrdiff_t(b * depth);
            outs[same[b]].tokens.assign(from, from + std::ptrdiff_t(depth));
            seat(reqs[same[b]].slot).rows = depth + 1u;
        }
    }

    Df2Ops            ops_;
    Df2Rule           rule_;
    std::vector<Seat> seats_;
    uint64_t          lost_ = 0u;
};

}  // namespace banz_qwen4_core_serve
