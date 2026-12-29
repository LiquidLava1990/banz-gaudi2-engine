// SPDX-License-Identifier: Apache-2.0
#pragma once
// The commit behind the check (core/drafts/commit_behind.hpp, BANZ_CORE_DRAFT_BEHIND=1). Without it rank 0 reads the
// check's taps to the server and the next draft's flush uploads the kept rows into every card's drafter ring. Behind
// the check every rank keeps its own taps, takes the streams' mean on the card straight into the commit plan's tap
// input (row j, tap t at (j * taps + t) * hidden) and runs the commit plan with that input left as the card wrote it;
// the server reads no tap and flushes nothing for these chats. Here: which chats (from the check's rows and the
// drafter ring's books), how the books move, and the rank's launch. A chat that does not fit keeps the flush.
// No model: the ring and the commit sizes come in as `Behind` (R::kBehind), the drafter as in block_draft.hpp.
#include "banz/core/drafts/commit_behind.hpp"
#include "banz/core/session/block_draft.hpp"
#include "banz/core/session/tap_stage.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace banz::core::session::behind {

namespace bh = ::banz::core::drafts::behind;

// The level of this process (read once); a text the core refuses prints one line and stays off. `start_error` gives
// the refusal so the runner can stop its start on it.
struct Level {
    uint32_t    level = bh::kLevelOff;
    std::string refusal;
};

inline const Level& level() {
    static const Level cached = [] {
        Level l;
        if (!bh::level_from_env(l.level, &l.refusal)) l.level = bh::kLevelOff;
        return l;
    }();
    return cached;
}

// This check's answer; any_on: whether some check of this start may ask for it (what the start prepares).
inline bool on() { return bh::g_turns.pick(level().level == bh::kLevelCommit); }
inline bool any_on() {
    return bh::g_turns.any(level().level == bh::kLevelCommit, [](bool v) { return v; });
}

// What a start commits behind its checks: the drafter's ring and the commit plans' row counts it may use.
struct Behind {
    bh::Ring                ring;
    std::array<uint32_t, 5> sizes{};
    std::vector<uint32_t>   rows() const { return {sizes.begin(), sizes.end()}; }
};

// One check's commit behind: the plan every rank commits, the chats in it, and per slot whether it is planned.
struct StepPlan {
    bh::CommitPlan        plan;
    std::vector<bh::Chat> chats;
    std::vector<uint8_t>  slot_on;
    bool planned(uint32_t slot) const { return slot < slot_on.size() && slot_on[slot] != 0u; }
    bool any() const { return !chats.empty(); }
};

// Whether one row may be part of a planned check: a plain verify row with its tap (no tree, rope, picture, ladder).
template <typename RowT>
bool plain_check_row(const RowT& w) {
    return w.want_tap && w.tree_meta == 0u && w.rope_position < 0 && w.embed == nullptr && w.ladder_end == 0 &&
           (w.want_greedy || w.want_topk || w.want_logits) && w.position >= 0;
}

struct SlotRows {
    bool     seen = false, plain = true;
    int64_t  first = 0, last = 0;
    uint32_t rows = 0u;
};

template <typename RowT>
std::vector<SlotRows> slot_rows_of(const std::vector<RowT>& rows) {
    std::vector<SlotRows> by;
    for (const RowT& w : rows) {
        if (w.slot_id >= by.size()) by.resize(w.slot_id + 1u);
        SlotRows& s = by[w.slot_id];
        if (!s.seen) s = SlotRows{true, true, w.position, w.position, 0u};
        s.plain = s.plain && plain_check_row(w) && w.position == s.first + int64_t(s.rows);
        s.last  = w.position;
        ++s.rows;
    }
    return by;
}

// The chats of a check that take the commit behind: every row of the slot plain and consecutive from its first, at
// least 2 rows (a verify of drafts), and the ring holding the position before the first (or the first is 0), so the
// rows between the committed length and the check are none. `held(slot, position)` reads the drafter ring's books.
template <typename RowT>
StepPlan plan_step(const Behind& b, const std::vector<RowT>& rows,
                   const std::function<bool(uint32_t, int32_t)>& held) {
    StepPlan                    sp;
    const std::vector<SlotRows> by = slot_rows_of(rows);
    sp.slot_on.assign(by.size(), 0u);
    std::vector<bh::Chat> chats;
    for (uint32_t slot = 0u; slot < by.size(); ++slot) {
        const SlotRows& s = by[slot];
        if (!s.seen || !s.plain || s.rows < 2u) continue;
        const bool     gapless   = s.first == 0 || held(slot, int32_t(s.first - 1));
        const uint64_t committed = gapless ? uint64_t(s.first) : uint64_t(s.first) - 1u;
        chats.push_back(bh::Chat{slot, committed, uint64_t(s.first), s.rows});
    }
    sp.plan = bh::plan_commit(chats, b.ring, b.rows());
    for (const bh::Chat& c : chats) {
        bool fell = false;
        for (const bh::Fallback& f : sp.plan.fallbacks) fell = fell || f.slot == c.slot;
        if (fell) continue;
        sp.chats.push_back(c);
        sp.slot_on[c.slot] = 1u;
    }
    return sp;
}

// The books after the check's order: every row a planned chat's commit wrote holds nothing committed yet (the card
// holds the check's rows there, the accept has not picked).
template <class Books>
inline void after_check(Books& ring, const bh::Chat& c) { ring.drafted(int32_t(c.first), c.rows); }

// The books at the accept: the kept rows hold their committed state (the card commit wrote them behind the check).
template <class Books>
inline void settled(Books& ring, const bh::Settled& s, uint64_t first) {
    if (s.committed > first) ring.committed(int32_t(first), uint32_t(s.committed - first));
}

// The planned chats' rows of one launch of the check (`fed`: rows with .row, .slot, .position, in launch order) as
// launch rows and a plan of their own. A chat split over launches commits its part here (an earlier launch committed
// the rows before it, in the check's order); its part must be one consecutive run inside the chat's rows, else false
// with `err` (the step fails rather than leave the books wrong).
template <typename FedT>
bool launch_plan(const Behind& b, const std::vector<FedT>& fed, const StepPlan& sp, std::vector<bh::LaunchRow>& launch,
                 bh::CommitPlan& local, std::string& err) {
    launch.clear();
    for (const FedT& t : fed) {
        if (sp.planned(t.slot) && t.position >= 0) launch.push_back(bh::LaunchRow{t.row, t.slot, uint64_t(t.position)});
    }
    std::vector<bh::Chat> chats;
    for (const bh::Chat& c : sp.chats) {
        uint64_t lo = UINT64_MAX, hi = 0u;
        uint32_t here = 0u;
        for (const bh::LaunchRow& l : launch) {
            if (l.slot != c.slot) continue;
            lo = std::min(lo, l.position), hi = std::max(hi, l.position), ++here;
        }
        if (here == 0u) continue;
        if (hi + 1u - lo != here || lo < c.first || hi >= c.first + c.rows) {
            err = "commit behind: slot " + std::to_string(c.slot) + " rows of this launch are not one run of its check";
            return false;
        }
        chats.push_back(bh::Chat{c.slot, lo == c.first ? c.committed : lo, lo, here});
    }
    local = bh::plan_commit(chats, b.ring, b.rows());
    if (!local.fallbacks.empty()) return (err = "commit behind: " + local.fallbacks.front().why, false);
    return true;
}

// Counters of a run, printed as [DRAFT_BEHIND] lines every 256 planned checks and at the crew's end.
struct Counters {
    uint64_t checks = 0u, chats = 0u, rows = 0u, fallbacks = 0u, settled = 0u, loose = 0u, lost = 0u;
    uint64_t launches = 0u;
    double   card_ms  = 0.0;
};

// The input the card wrote is not uploaded during one execute: a fill_inputs skip for `name`, put back after.
template <class R>
struct KeepCardInput {
    R&                      r;
    std::string             name;
    std::optional<uint64_t> before;
    KeepCardInput(R& rank, std::string n) : r(rank), name(std::move(n)) {
        if (const auto it = r.step_in_dev_va.find(name); it != r.step_in_dev_va.end()) before = it->second;
        r.step_in_dev_va[name] = ~0ULL;
    }
    ~KeepCardInput() {
        if (before) r.step_in_dev_va[name] = *before;
        else r.step_in_dev_va.erase(name);
    }
};

// The commit behind the check of one launch on this rank: the planned chats' rows, chunk by chunk, collapse then
// commit. Rank 0 counts into `ct` (nullptr elsewhere).
template <class R, class Driver, class FedT>
inline bool commit_behind_launch(R& r, const Driver& d, uint64_t arena, const std::vector<FedT>& fed,
                                 const StepPlan& sp,
                                 Counters* ct, std::string& err) {
    if (!sp.any()) return true;
    auto* m = drafter(r);
    if (m == nullptr) return (err = "commit behind: no drafter on rank " + std::to_string(r.rank), false);
    if (r.tap_wb.elf_dir.empty() && r.cfg != nullptr) r.tap_wb.elf_dir = r.cfg->elfs;
    std::vector<bh::LaunchRow> launch;
    bh::CommitPlan             local;
    if (!launch_plan(R::kBehind, fed, sp, launch, local, err)) return false;
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<bh::CopyRun> runs;
    for (size_t k = 0u; k < local.chunks.size(); ++k) {
        const bh::Chunk& c = local.chunks[k];
        auto*            p = commit_plan(*m, c.count);
        const act::PlannedBuffer* tap_pb = p == nullptr ? nullptr : p->driver.activation_plan().find(R::kDraft.tap);
        if (tap_pb == nullptr) return (err = "commit behind: no commit plan of " + std::to_string(c.count) + " rows",
                                       false);
        if (!bh::copy_runs(launch, local, k, runs, &err) ||
            !mean_into_commit(r.card, d, arena, p->arena + tap_pb->offset, r.tap_wb, runs, err)) {
            return false;
        }
        const auto row_of = [&](uint32_t j) {
            const bh::Row& w = local.rows[c.offset + j];
            return CommitRow{w.slot, int32_t(w.position), nullptr};
        };
        if (!fill_commit(R::kDraft, R::kInputs, *p, plan_streams(*p), c.count, row_of, false, p->cached_in,
                         err)) return false;
        const KeepCardInput<R> keep(r, R::kDraft.tap);
        if (!run_draft_plan(r, *p, p->cached_in, err)) return false;
    }
    if (ct != nullptr) {
        ct->launches += local.chunks.size();
        ct->rows += local.rows.size();
        ct->card_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    return true;
}

}  // namespace banz::core::session::behind
