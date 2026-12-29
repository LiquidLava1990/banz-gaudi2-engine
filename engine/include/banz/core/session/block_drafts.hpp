// SPDX-License-Identifier: Apache-2.0
// The host's side of a block drafter that keeps rings of its own (block_draft.hpp is the ranks' side), as the serve
// loop's DraftSource. No model: the facts say what the block is, `Cards` runs its launches and keeps each chat's books.
//   draft:  the logged tap rows the rings do not hold yet are committed first (flush), then the draft block (the anchor
//           and the noise ids) runs over the window's committed rows and every draft row, and the walk picks up to
//           `depth` drafts over the best walk_width words of each draft row (drafts/walk_width.hpp).
//   commit: the refused draft rows taken back in the books (no card write), then the kept rows' tap committed: by the
//           next draft's flush, or at once with the early commit (drafts/early_commit.hpp).
// A block that would pass the positions drafts nothing. What the host refuses (a chat without books, a list or logits
// off shape) drafts nothing and warns once: the verify runs the anchor alone. A failed launch returns false: the crew
// then refuses every later step.
//
// Cards: chat(slot) -> Chat* {taps, ring, owed(end, most), take_back(p, kept, drafted, why)}, commit_chat, post_commit,
// commit_chats, finish_posted, draft_chat, draft_chats, tops, ask_walk, walk_tables, kept, settled, dropped, vocab.
#pragma once

#include "banz/core/async_host_pipe.hpp"
#include "banz/core/drafts/draft_tree.hpp"
#include "banz/core/drafts/early_commit.hpp"
#include "banz/core/drafts/fast_walk.hpp"
#include "banz/core/drafts/full_walk.hpp"
#include "banz/core/drafts/pair_max_early.hpp"
#include "banz/core/drafts/walk_width.hpp"
#include "banz/core/serve/spec_decoder.hpp"
#include "banz/core/session/block_draft.hpp"
#include "banz/core/session/draft_walk.hpp"
#include "banz/core/worker_pool.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <span>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace banz::core::session {

struct BlockDraftFacts {
    DraftSpec spec;                  // the block, its list and what texts call it
    uint32_t  commit_rows  = 1u;     // of the largest commit launch
    uint32_t  draft_rows   = 1u;     // of the largest draft launch
    size_t    chats        = 1u;     // of one draft launch at most
    uint32_t  positions    = 0u;     // a chat's room
    uint32_t  walk_width   = drafts::kWalkWidthDefault;  // words a draft row the walk scores
    int32_t   end_token    = -1;     // nothing is drafted past it
    bool      early_commit = false;
    bool      prof         = false;  // one [PROF_MTP] line a call
#if defined(BANZ_CORE_DSPINE2) && BANZ_CORE_DSPINE2 == 1
    drafts::spine::Session* sidecar = nullptr;  // borrowed from SidecarGroup
#endif
};

template <class Cards, class Tables>
class BlockDrafts final : public serve::DraftSource {
public:
    BlockDrafts(Cards& cards, const BlockDraftFacts& facts, const drafts::WalkPolicy& rule, Tables tables,
                drafts::PairMaxEarly& pair_early)
        : cards_(cards), f_(facts), rule_(rule), chain_rule_(rule), tables_(std::move(tables)) {
#if defined(BANZ_CORE_DSPINE2) && BANZ_CORE_DSPINE2 == 1
        if (sidecar_enabled_) return;  // never open the built-in pair tables or walk
#endif
        chain_rule_.conf_gate = false;  // a batch's depths are dealt again over the chats by the loop
        if (f_.walk_width > kHead) build_pair_bound(pair_early);
        open_fast_walk();
        open_full_walk();
    }

#if defined(BANZ_CORE_DSPINE2) && BANZ_CORE_DSPINE2 == 1
    bool sidecar_enabled() const noexcept override { return sidecar_enabled_; }
    drafts::spine::Session* sidecar_session() noexcept override {
        return sidecar_enabled_ ? f_.sidecar : nullptr;
    }
#endif
    ~BlockDrafts() override {
        std::string err;
        if (!finish_early(err)) {  // the crew reads early_taps_ until the early commit is done
            std::fprintf(stderr, "[WARN] %s: the early commit failed at shutdown: %s\n", f_.spec.name, err.c_str());
        }
        if (full_walk_) {
            std::fprintf(stderr, "[PROF_FULLWALK] summary card_walks=%llu card_drafts=%llu host_walks=%llu\n", ull(card_walks_),
                         ull(card_drafts_), ull(host_walks_));
        }
        if (f_.prof && (sum_.drafts > 0u || sum_.commits > 0u)) print_sum();
    }

    bool draft(uint32_t slot, int32_t p, int32_t anchor, uint32_t depth, std::vector<int32_t>& out,
               std::string& err) override {
#if defined(BANZ_CORE_DSPINE2) && BANZ_CORE_DSPINE2 == 1
        if (sidecar_enabled_) return (err="sidecar requires direct verification",false);
#endif
        out.clear();
        auto* s = cards_.chat(slot);
        if (s == nullptr) return skip(no_books(slot));
        if (!room(p)) return true;
        Times t{now()};
        if (!flush(slot, *s, p, t, err)) return false;
        t.flushed = now();
        serve::DraftReq r;
        r.slot = slot, r.p = p, r.anchor = anchor, r.depth = depth;
        std::string why;
        if (!lists(*s, p, f_.spec.block, meta_, list_, why)) return skip(why);
        cards_.ask_walk(false, 0u);  // this single draft path keeps the host walk
        if (!cards_.draft_chat(slot, p, anchor, meta_, list_, f_.walk_width, err)) return false;
        t.drafted = now();
        s->ring.drafted(p, f_.spec.block);
        serve::DraftOut got;
        if (!walk(rule_, 0u, r, depth, got, why)) return skip(why);
        out = std::move(got.tokens);
        note_draft(t, "draft slots=1 rows=%u ", f_.spec.block);
        return true;
    }

    bool commit(uint32_t slot, int32_t p, uint32_t kept, std::string& err) override {
#if defined(BANZ_CORE_DSPINE2) && BANZ_CORE_DSPINE2 == 1
        if (sidecar_enabled_) return (err="direct chain already owns settlement",false);
#endif
        auto* s = cards_.chat(slot);
        if (s == nullptr || kept == 0u || p < 0) return skip("a commit of " + std::to_string(kept) + " rows");
        const auto  t0 = now();
        std::string why;
        if (!s->take_back(uint32_t(p), std::min(kept, f_.spec.block), f_.spec.block, why)) return skip(why);
        s->taps.truncate_from(p + int32_t(kept));
        settled_.assign(1u, {slot, p, kept});
        size_t early = 0u;
        if (f_.early_commit && !post_early(early, err)) return false;
        note_commit(t0, "commit slots=1 kept=%zu", kept, early);
        return true;
    }

    // Every chat's owed tap rows in one commit batch, then as many chats a draft launch as it holds.
    bool draft_batch(const std::vector<serve::DraftReq>& reqs, std::vector<serve::DraftOut>& outs,
                     std::string& err) override {
#if defined(BANZ_CORE_DSPINE2) && BANZ_CORE_DSPINE2 == 1
        if (sidecar_enabled_) return (err="use verify_sidecar_batch",false);
#endif
        outs.assign(reqs.size(), serve::DraftOut{});
        Times t{now()};
        owed_.clear();
        ready_.clear();
        for (size_t i = 0u; i < reqs.size(); ++i) {
            const serve::DraftReq& r = reqs[i];
            if (r.depth == 0u) continue;
            if (cards_.chat(r.slot) == nullptr) {
                skip(no_books(r.slot));
            } else if (room(r.p)) {
                owed_.push_back({r.slot, r.p});
                ready_.push_back(i);
            }
        }
        if (ready_.empty()) return true;
        if (!flush_batch(t, err)) return false;
        t.flushed = now();
        return ready_.size() == 1u ? draft_one(reqs[ready_[0]], outs[ready_[0]], t, err) : draft_many(reqs, outs, t, err);
    }

    // The books of every chat; the commit launches are the next flush's, or one goes out at once (the early commit).
    bool commit_batch(const std::vector<serve::CommitReq>& reqs, std::string& err) override {
#if defined(BANZ_CORE_DSPINE2) && BANZ_CORE_DSPINE2 == 1
        if (sidecar_enabled_) return (err="direct chain already owns settlement",false);
#endif
        if (reqs.empty()) return true;
        cards_.kept(reqs);
        const auto t0 = now();
        settled_.clear();
        for (const serve::CommitReq& r : reqs) {
            if (settle(r)) settled_.push_back({r.slot, r.p, r.kept});
        }
        size_t early = 0u;
        if (f_.early_commit && !post_early(early, err)) return false;
        note_commit(t0, "commit_batch slots=%zu", reqs.size(), early);
        return true;
    }

private:
    using Clock = std::chrono::steady_clock;
    using Chat  = std::remove_pointer_t<decltype(std::declval<Cards&>().chat(0u))>;
    static constexpr uint32_t kHead = drafts::kWalkWidthDefault;  // scored first; the walk of 64

    // One draft call: when it began, had flushed and had its launch back, and what it launched.
    struct Times {
        Clock::time_point begun, flushed{}, drafted{};
        size_t            flush_rows = 0u, launches = 0u, rows = 0u;
        double            draft_ms = 0.0, walk_ms = 0.0;
    };
    struct Sum {
        uint64_t drafts = 0u, launches = 0u, commits = 0u;
        double   draft_ms = 0.0, flush_ms = 0.0, walk_ms = 0.0, commit_ms = 0.0;
    };

    static unsigned long long ull(uint64_t v) noexcept { return v; }
    Clock::time_point         now() const { return f_.prof ? Clock::now() : Clock::time_point{}; }
    static double             ms(Clock::time_point a, Clock::time_point b) noexcept {
        return std::chrono::duration<double, std::milli>(b - a).count();
    }

    bool        room(int32_t p) const noexcept { return p >= 0 && uint64_t(p) + f_.spec.block <= f_.positions; }
    std::string no_books(uint32_t slot) const {
        return "slot " + std::to_string(slot) + " has no " + f_.spec.name + " state";
    }
    bool skip(const std::string& why) {
        if (!std::exchange(warned_, true)) {
            std::fprintf(stderr, "[WARN] %s: no drafts (%s); later refusals are not logged\n", f_.spec.name, why.c_str());
        }
        return true;
    }

    // ---- The launches of a draft call.

    bool lists(Chat& s, int32_t p, uint32_t rows, std::vector<int32_t>& meta, std::vector<int32_t>& list, std::string& why) {
        return s.ring.draft_lists(p, rows, f_.spec.list_width, meta, list, &why);
    }

    // One chat alone: the plan of one block, no padding; its draft may be a tree.
    bool draft_one(const serve::DraftReq& r, serve::DraftOut& out, Times& t, std::string& err) {
        auto&       s = *cards_.chat(r.slot);
        std::string why;
        if (!lists(s, r.p, f_.spec.block, meta_, list_, why)) return skip(why);
        cards_.ask_walk(walk_wanted(r), std::min(r.depth, f_.spec.block));
        if (!cards_.draft_chat(r.slot, r.p, r.anchor, meta_, list_, f_.walk_width, err)) return false;
        t.drafted = now();
        s.ring.drafted(r.p, f_.spec.block);
        set_drafted(r.slot, f_.spec.block);
        if (!take_card_walk(0u, r.depth, out) &&
            !(tree_wanted(r) ? grow_tree(r, out, why) : walk(chain_rule_, 0u, r, r.depth, out, why))) {
            return skip(why);
        }
        note_draft(t, "draft_batch slots=1 rows=%u launches=1 ", f_.spec.block);
        return true;
    }

    bool draft_many(const std::vector<serve::DraftReq>& reqs, std::vector<serve::DraftOut>& outs, Times& t, std::string& err) {
        for (size_t at = 0u; at < ready_.size();) {
            const uint32_t rows = pack(reqs, at);
            if (items_.empty()) continue;
            const auto t0 = now();
            cards_.ask_walk(batch_walk_wanted(reqs), f_.spec.block);
            if (!cards_.draft_chats(items_, meta_, list_, f_.walk_width, err)) return false;
            const auto t1 = now();
            ++t.launches;
            t.rows += rows;
            for (const DraftItem& it : items_) {
                cards_.chat(it.slot)->ring.drafted(it.position, it.depth);
                set_drafted(it.slot, it.depth);
            }
            walk_all(reqs, outs);
            t.draft_ms += ms(t0, t1);
            t.walk_ms += ms(t1, now());
        }
        note_many(t);
        return true;
    }

    // The next launch's chats from ready_[at] on, moved past them: each its depth's rows, lists one after another.
    uint32_t pack(const std::vector<serve::DraftReq>& reqs, size_t& at) {
        items_.clear();
        whose_.clear();
        first_row_.clear();
        meta_.clear();
        list_.clear();
        uint32_t rows = 0u;
        for (; at < ready_.size() && items_.size() < f_.chats; ++at) {
            const serve::DraftReq& r     = reqs[ready_[at]];
            const uint32_t         depth = std::clamp(r.draft_cap > 0u ? r.draft_cap : r.depth, 1u, f_.spec.block);
            if (!items_.empty() && rows + depth > f_.draft_rows) break;
            std::string why;
            one_meta_.clear();
            one_list_.clear();
            if (!lists(*cards_.chat(r.slot), r.p, depth, one_meta_, one_list_, why)) {
                skip(why);
                continue;
            }
            items_.push_back({r.slot, r.p, r.anchor, depth});
            whose_.push_back(ready_[at]);
            first_row_.push_back(rows);
            rows += depth;
            meta_.insert(meta_.end(), one_meta_.begin(), one_meta_.end());
            list_.insert(list_.end(), one_list_.begin(), one_list_.end());
        }
        return rows;
    }

    // ---- The walks over a launch's rows.

    // The host's walk over the rows from `row` on into `out`, cut after an end token.
    bool walk(const drafts::WalkPolicy& rule, uint32_t row, const serve::DraftReq& r, uint32_t depth, serve::DraftOut& out,
              std::string& why) const {
        const WalkTables         tables{tables_.pairs(), pair_max_, cards_.vocab(), f_.walk_width, kHead};
        drafts::MarkovWalkResult got;
        if (!walk_draft_rows(rule, tables, cards_.tops(), row, std::min(depth, f_.spec.block), r.anchor, r.shape, r.key,
                             r.base_pos, got, why)) {
            return false;
        }
        out.tokens    = std::move(got.tokens);
        out.q_rows    = std::move(got.q_rows);
        out.cum_probs = std::move(got.cum_probs);
        cut_after_end(out);
        return true;
    }

    void walk_all(const std::vector<serve::DraftReq>& reqs, std::vector<serve::DraftOut>& outs) {
        if (cards_.tops()[0].walk_done) {  // the card walk's drafts: no host read, top k or walk
            for (size_t k = 0u; k < items_.size(); ++k) (void)take_card_walk(k, items_[k].depth, outs[whose_[k]]);
            return;
        }
        std::vector<std::string> whys(items_.size());
        std::vector<uint8_t>     bad(items_.size(), 0u);
        auto some = [&](uint32_t, uint32_t from, uint32_t to) {
            for (uint32_t k = from; k < to; ++k) {
                bad[k] = !walk(chain_rule_, first_row_[k], reqs[whose_[k]], items_[k].depth, outs[whose_[k]], whys[k]);
            }
        };
        const auto n = static_cast<uint32_t>(items_.size());
        if (n >= 4u && !pool_) pool_ = std::make_unique<WorkerPool>(kWalkThreads - 1u);
        if (n >= 4u) pool_->run(kWalkThreads, n, some);
        else some(0u, 0u, n);
        for (uint32_t k = 0u; k < n; ++k) {
            if (bad[k] != 0u) skip(whys[k]);
        }
    }

    bool tree_wanted(const serve::DraftReq& r) const noexcept {
        return r.allow_tree && rule_.tree_enabled && r.max_tree_drafts >= 2u;
    }

    bool grow_tree(const serve::DraftReq& r, serve::DraftOut& out, std::string& why) {
        const uint32_t depth = r.max_depth > 0u ? r.max_depth : r.depth, steps = std::min(depth, f_.spec.block);
        if (!merge_draft_rows(cards_.tops(), 0u, steps, cards_.vocab(), f_.walk_width, kHead, tree_ids_, tree_unary_, why)) {
            return false;
        }
        drafts::DraftTree tree = drafts::build_draft_tree_candidates(rule_, tables_.pairs(), tree_ids_.data(), tree_unary_.data(),
                                                                     f_.walk_width, steps, r.anchor, r.max_tree_drafts, depth,
                                                                     r.shape, r.key, r.base_pos, f_.end_token);
        const bool branched = tree.branched();
        for (uint32_t j = 1u; j < tree.num_nodes(); ++j) {
            out.tokens.push_back(tree.nodes[j].token);
            if (!branched && j < tree.q_rows.size()) out.q_rows.push_back(std::move(tree.q_rows[j]));
        }
        if (branched) out.tree = std::move(tree);
        else cut_after_end(out);
        return true;
    }

    void cut_after_end(serve::DraftOut& out) const {
        const auto   end  = std::find(out.tokens.begin(), out.tokens.end(), f_.end_token);
        const size_t keep = static_cast<size_t>(end - out.tokens.begin()) + 1u;
        if (end == out.tokens.end()) return;
        out.tokens.resize(keep);
        if (out.q_rows.size() > keep) out.q_rows.resize(keep);
        if (out.cum_probs.size() > keep) out.cum_probs.resize(keep);
    }

    // ---- BANZ_DRAFT_FULL_WALK (drafts/full_walk.hpp): the walk over every word on the cards.

    // The pair tables as FP8 once, for the ranks to upload on their first walk. Only the card kernels' rank; other
    // tables keep the host walk with one [WARN].
    void open_full_walk() {
        std::string err;
        if (!drafts::full_walk_from_env(full_walk_, &err) || !full_walk_) return;
        const auto t0 = Clock::now();
        auto       q  = std::make_shared<drafts::Fp8Pairs>();
        const auto p  = tables_.pairs();
        if (p.rank != drafts::kCardWalkRank || !drafts::quantize_pairs_fp8(p, *q, &err)) {
            std::fprintf(stderr, "[WARN] BANZ_DRAFT_FULL_WALK=1 but the pair tables are rank %u (%s): the host walk runs\n",
                         p.rank, err.c_str());
            full_walk_ = false;
            return;
        }
        cards_.walk_tables(std::move(q));
        std::fprintf(stderr, "[INFO] BANZ_DRAFT_FULL_WALK=1: FP8 pair tables for the card walk, %u words, %.0f ms; 1 to %u "
                     "chats a launch walk on the cards\n", p.vocab, ms(t0, Clock::now()), drafts::walk_chats_room());
    }

    // A greedy chain draft (no tree, no sampling) walks on the cards when the switch is on.
    bool walk_wanted(const serve::DraftReq& r) const noexcept { return full_walk_ && r.shape.greedy() && !tree_wanted(r); }

    // A batched launch walks on the cards when every chat wants it with a whole block and the launch holds at most
    // walk_chats() chats; above, the host walk runs (said once).
    bool batch_walk_wanted(const std::vector<serve::DraftReq>& reqs) {
        if (!full_walk_) return false;
        if (const uint32_t most = drafts::walk_chats(); items_.size() > most) {
            if (!std::exchange(above_said_, true)) {
                std::fprintf(stderr, "[INFO] BANZ_DRAFT_FULL_WALK: %zu chats in one draft launch, the card walk serves 1 "
                             "to %u: today's walk runs above\n", items_.size(), most);
            }
            ++host_walks_;
            return false;
        }
        for (size_t k = 0u; k < items_.size(); ++k) {
            if (items_[k].depth != f_.spec.block || !walk_wanted(reqs[whose_[k]])) return false;
        }
        return true;
    }

    // Chat k's card drafts into `out` (at most `depth`, cut after an end token) when the last launch walked on the cards.
    bool take_card_walk(size_t k, uint32_t depth, serve::DraftOut& out) {
        const RankDraftTop& t = cards_.tops()[0];
        if (!t.walk_done || k >= t.walk_drafts.size()) return false;
        const auto& d = t.walk_drafts[k];
        out.tokens.assign(d.begin(), d.begin() + std::ptrdiff_t(std::min<size_t>(depth, d.size())));
        out.q_rows.clear();
        for (const int32_t token : out.tokens) {
            out.q_rows.emplace_back();
            out.q_rows.back().ids.push_back(token);
            out.q_rows.back().probs.push_back(1.0);
        }
        out.cum_probs.clear();  // no walk probabilities: the batch keeps its base cap, as for suffix drafts
        cut_after_end(out);
        card_walks_ += k == 0u ? 1u : 0u;
        card_drafts_ += out.tokens.size();
        return true;
    }

    // ---- The books: what a verify kept, what the rings still owe.

    // False when the chat's rows are left alone (warned once, as skip does).
    bool settle(const serve::CommitReq& r) {
        auto*       s = cards_.chat(r.slot);
        std::string why = "a commit of " + std::to_string(r.kept) + " rows";
        bool        ok  = s != nullptr && r.kept != 0u && r.p >= 0;
        if (ok) {
            move_tap_rows(*s, r);
            const uint32_t drafted = drafted_of(r.slot);
            ok = r.from_suffix || s->take_back(uint32_t(r.p), std::min(r.kept, drafted), drafted, why);
        }
        if (!ok) {
            cards_.dropped(r.slot);
            skip(why);
            return false;
        }
        s->taps.truncate_from(r.p + int32_t(r.kept));
        cards_.settled(r.slot, r.p, r.kept);
        return true;
    }

    // Tree settles: each kept node's tap row moves to its compacted position.
    void move_tap_rows(Chat& s, const serve::CommitReq& r) {
        for (const drafts::KvCompactMove& mv : r.kv_copies) {
            const uint16_t* from = s.taps.row(r.p + int32_t(mv.src_node));
            if (from == nullptr) continue;
            tap_row_.assign(from, from + s.taps.width());
            s.taps.put(r.p + int32_t(mv.dst_slot), std::span<const uint16_t>(tap_row_));
        }
    }

    void set_drafted(uint32_t slot, uint32_t rows) {
        if (slot >= drafted_.size()) drafted_.resize(size_t(slot) + 1u, f_.spec.block);
        drafted_[slot] = rows;
    }
    uint32_t drafted_of(uint32_t slot) const noexcept { return slot < drafted_.size() ? drafted_[slot] : f_.spec.block; }

    // When exactly one chat of settled_ owes one launch, sends it from a copy of its tap rows without a wait; several
    // chats or launches stay with the flush. `rows` is the rows sent; false only when the crew failed.
    bool post_early(size_t& rows, std::string& err) {
        if (!finish_early(err)) return false;  // the crew may still read early_taps_
        early_          = {};
        const auto ends = drafts::early_commit_ends(settled_, f_.positions, f_.spec.block);
        Chat*      s    = ends.size() == 1u ? cards_.chat(ends[0].first) : nullptr;
        if (s == nullptr) return true;
        const auto runs = s->owed(ends[0].second, f_.commit_rows);
        if (runs.size() != 1u || !s->taps.gather(runs[0].first, runs[0].second, early_taps_)) return true;
        const drafts::EarlyRun run{ends[0].first, runs[0].first, runs[0].second};
        if (!cards_.post_commit(run.slot, run.first, run.n, early_taps_.data(), err)) return false;
        early_     = run;
        early_out_ = true;
        rows       = run.n;
        if (f_.prof) pipe::log_line("[PROF_MTP] early_post slot=%u first=%d rows=%u\n", run.slot, run.first, run.n);
        return true;
    }

    // Waits for the early commit the crew may still run; false with the crew's error when it failed.
    bool finish_early(std::string& err) {
        if (!std::exchange(early_out_, false)) return true;
        const auto t0 = now();
        const bool ok = cards_.finish_posted(err);
        if (f_.prof) pipe::log_line("[PROF_MTP] early_wait_ms=%.3f\n", ms(t0, Clock::now()));
        return ok;
    }

    // The owed tap rows of every chat of owed_, packed into as few launches as hold them.
    bool flush_batch(Times& t, std::string& err) {
        if (owed_.size() == 1u) return flush(owed_[0].first, *cards_.chat(owed_[0].first), owed_[0].second, t, err);
        if (!finish_early(err)) return false;
        early_ = {};  // batch launches are not the early one: they commit its rows again
        flush_rows_.clear();
        for (const auto& [slot, end] : owed_) {
            Chat& s = *cards_.chat(slot);
            for (const auto& [first, n] : s.owed(end, f_.commit_rows)) {
                for (int32_t pos = first; pos < first + int32_t(n); ++pos) {
                    flush_rows_.push_back({slot, pos, s.taps.row(pos)});
                    if (flush_rows_.back().tap != nullptr) continue;
                    return (err = std::string(f_.spec.name) + " batch commit missing tap of slot " + std::to_string(slot) +
                                  " at " + std::to_string(pos), false);
                }
            }
        }
        for (size_t at = 0u; at < flush_rows_.size(); at += flush_part_.size()) {
            const size_t n = std::min<size_t>(flush_rows_.size() - at, f_.commit_rows);
            flush_part_.assign(flush_rows_.begin() + std::ptrdiff_t(at), flush_rows_.begin() + std::ptrdiff_t(at + n));
            if (!cards_.commit_chats(flush_part_, err)) return false;
            t.flush_rows += n;
            for (const CommitRow& row : flush_part_) cards_.chat(row.slot)->ring.committed(row.position, 1u);
        }
        return true;
    }

    // One chat's owed tap rows up to `end`, a launch a run. A launch the early commit sent is not made again; the first
    // flush after it uses up its record.
    bool flush(uint32_t slot, Chat& s, int32_t end, Times& t, std::string& err) {
        if (!finish_early(err)) return false;
        const drafts::EarlyRun early = std::exchange(early_, {});
        for (const auto& [first, n] : s.owed(end, f_.commit_rows)) {
            const bool sent = drafts::early_launch_hit(early, slot, first, n, s.taps, early_taps_);
            if (!sent && (!s.taps.gather(first, n, flush_taps_) || !cards_.commit_chat(slot, first, n, flush_taps_.data(), err))) {
                return (err = std::string(f_.spec.name) + " commit of slot " + std::to_string(slot) + " at " +
                              std::to_string(first) + ": " + err, false);
            }
            t.flush_rows += n;
            if (sent && f_.prof) pipe::log_line("[PROF_MTP] early_hit rows=%u\n", n);
            s.ring.committed(first, n);
        }
        return true;
    }

    // ---- The pair tables at the start.

    // The pair bound: joined from the build beside the card load (drafts/pair_max_early.hpp), else built here.
    void build_pair_bound(drafts::PairMaxEarly& early) {
        double     wait_ms = 0.0;
        const auto say     = [&](const std::string& more) {
            std::fprintf(stderr, "[INFO] draft walk width %u: pair bound of %u tokens in %.0f ms%s\n", f_.walk_width,
                         tables_.pairs().vocab, pair_max_.build_ms(), more.c_str());
        };
        if (early.take(pair_max_, wait_ms)) {
            char more[64];
            std::snprintf(more, sizeof(more), ", built early (ready waited %.0f ms)", wait_ms);
            return say(more);
        }
        if (pair_max_.build(tables_.pairs(), 0u)) say("");
    }

    // BANZ_CORE_WALK_FAST=1 on the wide walk: the pair table's word rows once more in BF16 (drafts/half_rows.hpp).
    void open_fast_walk() {
        if (f_.walk_width <= kHead || !drafts::fast_walk_any_on()) return;
        const auto t0   = Clock::now();
        const auto dot  = tables_.pairs().rank >= 16u ? drafts::detail::select_dot_f32() : &drafts::detail::dot_f32_scalar;
        const bool half = pair_max_.build_half(tables_.pairs(), dot);
        std::fprintf(stderr, "[INFO] BANZ_CORE_WALK_FAST: fast drafter walk %s, BF16 pair rows %s (%.0f ms)\n",
                     drafts::fast_walk_usable() ? "on" : "refused (no AVX-512)", half ? "in use" : "refused, FP32 rows",
                     ms(t0, Clock::now()));
    }

    // ---- [PROF_MTP] lines.

    // A call of one launch over `rows` rows; `head` is the line's own beginning.
    void note_draft(Times& t, const char* head, uint32_t rows) {
        if (!f_.prof) return;
        t.launches = 1u;
        t.draft_ms = ms(t.flushed, t.drafted);
        t.walk_ms  = ms(t.drafted, Clock::now());
        char what[96];
        std::snprintf(what, sizeof(what), head, rows);
        note(t, what);
    }
    void note_many(const Times& t) {
        if (!f_.prof) return;
        char what[128];
        std::snprintf(what, sizeof(what), "draft_batch slots=%zu rows=%zu launches=%zu max_slots=%zu ", ready_.size(), t.rows,
                      t.launches, f_.chats);
        note(t, what);
    }
    void note(const Times& t, const char* what) {
        const double flush_ms = ms(t.begun, t.flushed);
        sum_.drafts += 1u;
        sum_.launches += t.launches;
        sum_.draft_ms += t.draft_ms;
        sum_.flush_ms += flush_ms;
        sum_.walk_ms += t.walk_ms;
        pipe::log_line("[PROF_MTP] %sflush_rows=%zu flush_ms=%.3f draft_ms=%.3f walk_ms=%.3f total_ms=%.3f\n", std::string(what),
                     t.flush_rows, flush_ms, t.draft_ms, t.walk_ms, ms(t.begun, Clock::now()));
    }
    void note_commit(Clock::time_point t0, const char* head, size_t n, size_t early) {
        if (!f_.prof) return;
        const double took = ms(t0, Clock::now());
        sum_.commits += 1u;
        sum_.commit_ms += took;
        char what[96];
        std::snprintf(what, sizeof(what), head, n);
        pipe::log_line("[PROF_MTP] %s deferred=%d commit_ms=%.3f\n", std::string(what), early == 0u ? 1 : 0, took);
    }
    void print_sum() const {
        pipe::drain_log();
        std::fprintf(stderr,
                     "[PROF_MTP] summary draft_calls=%llu draft_launches=%llu draft_ms=%.3f (flush_ms=%.3f walk_ms=%.3f) "
                     "commit_calls=%llu commit_launches=0 commit_rows=0 commit_ms=%.3f\n",
                     ull(sum_.drafts), ull(sum_.launches), sum_.draft_ms, sum_.flush_ms, sum_.walk_ms, ull(sum_.commits),
                     sum_.commit_ms);
    }

    static constexpr uint32_t kWalkThreads = 8u;

#if defined(BANZ_CORE_DSPINE2) && BANZ_CORE_DSPINE2 == 1
    const bool sidecar_enabled_ = drafts::sidecar::switch_on(std::getenv(drafts::sidecar::kSwitch));
#endif
    Cards&                      cards_;
    const BlockDraftFacts       f_;
    const drafts::WalkPolicy    rule_;
    drafts::WalkPolicy          chain_rule_;  // rule_ without the confidence gate
    Tables                      tables_;
    drafts::PairMax             pair_max_;  // wider than kHead: every token's largest pair term (drafts/wide_walk.hpp)
    std::unique_ptr<WorkerPool> pool_;      // the walks of four chats and more

    // A draft call's launch: its chats, whose request each is, the first of its rows, all rows' meta and lists.
    std::vector<std::pair<uint32_t, int32_t>> owed_;
    std::vector<size_t>                       ready_, whose_;
    std::vector<DraftItem>                    items_;
    std::vector<uint32_t>                     first_row_, drafted_;  // drafted_: rows of each chat's last draft
    std::vector<int32_t>                      meta_, list_, one_meta_, one_list_, tree_ids_;
    std::vector<float>                        tree_unary_;
    std::vector<CommitRow>                    flush_rows_, flush_part_;
    std::vector<uint16_t>                     flush_taps_, tap_row_;

    std::vector<drafts::SettledRows> settled_;     // the chats the last commit settled
    std::vector<uint16_t>            early_taps_;  // the early launch's tap input (read by the crew)
    drafts::EarlyRun                 early_;       // the early launch no flush has used yet
    bool                             early_out_ = false;  // the crew may still run it

    bool     warned_ = false, full_walk_ = false, above_said_ = false;
    uint64_t card_walks_ = 0u, card_drafts_ = 0u, host_walks_ = 0u;
    Sum      sum_;
};

}  // namespace banz::core::session
