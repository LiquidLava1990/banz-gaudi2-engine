// SPDX-License-Identifier: Apache-2.0
// A batched step on one rank: the scheduler's rows cut into launches of padded row buckets, each launch's tables,
// inputs and live step in order, the rows that must step alone after them, and what a rerun of the step puts back. No
// model: `R` is the caller's rank (chat_memory.hpp, bucket_plans.hpp), its feed crew R::FeedCrew, and it says by
// functions found beside its own type
//   run_row(r, row, head, err)          the one row step: inputs and live step
//   run_launch(r, bucket, in, run, err) a launch's live step (LaunchRun)
//   write_batch_meta(r, bucket, positions, err, defer, tree)  the launch's seq_meta and lists
//   before_tables(r, bucket, rows, l), after_tables(r, bucket)  what it notes around the block tables
//   reads_host_meta(r, rows), prunes_head(r), steps_batched(r), step_timed(r)  its switches
//   kernels_name(r.kernels)             the kernels' name in a failing step's line
//   carried_lanes, carry_block_list, card_copy  a launch's later legs (launch_legs.hpp)
#pragma once

#include "banz/core/prompt_dump.hpp"
#include "banz/core/session/bucket_plans.hpp"
#include "banz/core/session/launch_ladder.hpp"
#include "banz/core/session/launch_legs.hpp"
#include "banz/core/session/logits_rows.hpp"
#include "banz/core/session/prompt_files.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace banz::core::session {

// A launch's parts in ms (tables, meta, inputs, step, taps, logits) when the runner asks for them.
struct StepClock {
    using Clock = std::chrono::steady_clock;
    bool                  on;
    Clock::time_point     from, last;
    std::array<double, 6> ms{};
    explicit StepClock(bool wanted) : on(wanted), from(wanted ? Clock::now() : Clock::time_point{}), last(from) {}
    void lap(size_t part) {
        if (!on) return;
        const auto now = Clock::now();
        ms[part]       = std::chrono::duration<double, std::milli>(now - last).count();
        last           = now;
    }
    double total() const { return std::chrono::duration<double, std::milli>(last - from).count(); }
};

// ops: the ops this launch's step ran of its plan (0/0 on another path).
template <class Executor>
inline void say_launch(const Launch& l, const StepClock& c, const Executor* ran) {
    pipe::log_line(
                 "[PROF_SL] b=%u rows=%zu tbl=%.1f meta=%.1f in=%.1f exec=%.1f tap=%.1f log=%.1f tot=%.1f ms"
                 " ops=%zu/%zu\n",
                 l.bucket, l.at.size(), c.ms[0], c.ms[1], c.ms[2], c.ms[3], c.ms[4], c.ms[5], c.total(),
                 ran == nullptr ? size_t{0} : size_t(ran->last_step_ops()),
                 ran == nullptr ? size_t{0} : size_t(ran->last_step_plan_ops()));
}

// One row on the rank's one row plan (run_row: its inputs and the live step, the tap sink when set, its logits when
// wanted): the m = 1 path.
template <class R>
inline bool step_row(R& r, const BatchRow& w, std::vector<float>& logits, std::string& err,
                     RankArgmax* argmax_out = nullptr, RankTopkRow* topk_out = nullptr) {
    r.feed.drain(r.card.dev());
    r.step_in_dev_va.clear();
    for (auto& hook : r.feed.hook) hook = nullptr;
    const bool need_read = w.want_logits || (w.want_greedy && argmax_out != nullptr) ||
                           (w.want_topk && topk_out != nullptr);
    if (!run_row(r, w, LmHeadHint{!need_read && prunes_head(r), {}}, err)) return false;
    if (r.tap_sink && !r.tap_sink(r.driver, r.arena, {TapRow{0u, w.slot_id, w.position}}, err)) return false;
    if (argmax_out != nullptr) *argmax_out = RankArgmax{};
    if (topk_out != nullptr) *topk_out = RankTopkRow{};
    if (need_read) return read_row_logits(r, w, logits, err, argmax_out, topk_out);
    logits.clear();
    return true;
}

// Row `i` alone (step_row), its results into the step's lists where they hold it.
template <class R>
inline bool step_row_at(R& r, const BatchRow* rows, size_t i, std::vector<std::vector<float>>& out, std::string& err,
                        std::vector<RankArgmax>* argmax_out, std::vector<RankTopkRow>* topk_out) {
    RankArgmax*  best = argmax_out != nullptr && i < argmax_out->size() ? &(*argmax_out)[i] : nullptr;
    RankTopkRow* top  = topk_out != nullptr && i < topk_out->size() ? &(*topk_out)[i] : nullptr;
    return step_row(r, rows[i], out[i], err, best, top);
}

// Rows `at` one at a time on the one row plan, in order.
template <class R>
inline bool step_rows(R& r, const BatchRow* rows, const std::vector<size_t>& at,
                      std::vector<std::vector<float>>& out, std::string& err,
                      std::vector<RankArgmax>* argmax_out = nullptr,
                      std::vector<RankTopkRow>* topk_out = nullptr) {
    for (const size_t i : at) {
        if (!step_row_at(r, rows, i, out, err, argmax_out, topk_out)) return false;
    }
    return true;
}

// The launch rows a batch trace compares (`Pair`: found, low row, high row, token, position): the first real row of the
// bucket's lower half and the last real row of its upper half with the same token at the same position (chat slots in
// lockstep); none for a launch without such a pair (a prefill chunk, a bucket under 4 rows).
template <class Pair>
inline Pair trace_rows(const BatchRow* rows, const Launch& l) {
    const size_t half = l.bucket / 2u;
    for (size_t lo = 0; l.bucket >= 4u && lo < half && lo < l.at.size(); ++lo) {
        const BatchRow& a = rows[l.at[lo]];
        for (size_t hi = l.at.size(); hi-- > std::max(half, lo + 1u);) {
            const BatchRow& b = rows[l.at[hi]];
            if (a.token == b.token && a.position == b.position) {
                return Pair{true, uint32_t(lo), uint32_t(hi), a.token, a.position};
            }
        }
    }
    return Pair{};
}

// The rows of launch `l` the drafter's tap log keeps, launch row j being rows[l.at[j]] as batch_inputs feeds it: a
// slot's rows within `ring` of its newest position in the launch, ascending launch rows.
inline std::vector<TapRow> launch_tap_rows(const BatchRow* rows, const Launch& l, uint32_t ring) {
    std::unordered_map<uint32_t, int32_t> newest;
    for (const size_t i : l.at) {
        const auto [it, fresh] = newest.emplace(rows[i].slot_id, rows[i].position);
        if (!fresh) it->second = std::max(it->second, rows[i].position);
    }
    std::vector<TapRow> out;
    for (size_t j = 0; j < l.at.size(); ++j) {
        const BatchRow& w = rows[l.at[j]];
        if (!w.want_tap) continue;
        if (int64_t(w.position) + ring > newest[w.slot_id]) {
            out.push_back({uint32_t(j), w.slot_id, w.position});
        }
    }
    return out;
}

// A failing launch or the last one leaves no table prefetch running (rank 0 holds the crew's).
template <class R>
inline void join_feed(R& r) {
    if (r.rank == 0u && r.reduce != nullptr) R::FeedCrew::for_crew(r.reduce)->join_prefetch();
}

// Whether a row of the launch carries a tree's meta word; every launch row's then in `out` (padding rows 0).
inline bool tree_metas_of(const BatchRow* rows, const Launch& l, std::vector<uint32_t>& out) {
    if (std::none_of(l.at.begin(), l.at.end(), [&](size_t i) { return rows[i].tree_meta != 0u; })) return false;
    out.assign(l.bucket, 0u);
    for (size_t j = 0; j < l.at.size(); ++j) out[j] = rows[l.at[j]].tree_meta;
    return true;
}

// The step inputs of launch `l` into `in`: its rows', or a later leg's of the launch's own words.
template <class R, class B>
inline bool step_inputs(R& r, B& b, const BatchRow* rows, const Launch& l, const LadderLeg<B>& leg, Inputs& in,
                        const BatchRow* next_rows, const Launch* next_l, std::string& err) {
    if (leg.from == nullptr) return batch_inputs(r, rows, l, b.driver.activation_plan(), in, err, next_rows, next_l);
    leg_inputs(r, leg, l.at.size(), b, in);
    return true;
}

// The launch's tables, seq_meta, lists and step inputs, everything its live step reads; `tree`: a row is a tree's.
template <class R, class B>
inline bool launch_inputs(R& r, B& b, const BatchRow* rows, const Launch& l, const LadderLeg<B>& leg, Inputs& in,
                          bool& tree, const BatchRow* next_rows, const Launch* next_l, StepClock& clock,
                          std::string& err) {
    before_tables(r, b, rows, l);
    if (!point_batch_tables(r, b, launch_slots(rows, l), err)) return false;
    after_tables(r, b);
    clock.lap(0u);
    std::vector<uint32_t> metas;
    tree             = tree_metas_of(rows, l, metas);
    const bool defer = !tree && reads_host_meta(r, l.bucket);
    if (!write_batch_meta(r, b, launch_positions(rows, l), err, defer, tree ? &metas : nullptr)) return false;
    clock.lap(1u);
    if (!step_inputs(r, b, rows, l, leg, in, next_rows, next_l, err)) return false;
    clock.lap(2u);
    return true;
}

// One launch as the model runs it (run_launch): the rows, the head's row runs, the ladder's cut (0: the whole step),
// whether a row is a tree's and whether it is a later leg's (launch_legs.hpp); `direct` comes back true when the step ran
// on another path than its plan's ops.
struct LaunchRun {
    const BatchRow* rows;
    const Launch&   l;
    LmHeadHint      head;
    size_t          cut    = 0u;
    bool            tree   = false;
    bool            later  = false;
    bool            direct = false;
};

// Whether the launch after this one most likely moves every chat on by one row: a whole launch of one read row a chat.
// Drafts, trees and prompt pieces move by what the check or the scheduler says, so nothing is prepared behind those.
inline bool one_row_a_chat(const BatchRow* rows, const Launch& l, const LaunchRun& run) {
    const auto read = [rows](size_t i) { return rows[i].want_logits || rows[i].want_greedy || rows[i].want_topk; };
    return pipe::on() && !run.later && !run.tree && run.cut == 0u && std::all_of(l.at.begin(), l.at.end(), read) &&
           !slot_has_more(rows, l.at, 1u);
}

// One leg of launch `l` past one row on its bucket's plan, the whole launch without BANZ_CORE_LADDER_ROWS: tables,
// seq_meta and lists, step inputs, the live step with one collective a layer for every row, the tap sink when set, then
// the wanted rows' logits.
template <class R, class B>
inline bool step_leg(R& r, B& b, const BatchRow* rows, const Launch& l, std::vector<std::vector<float>>& out,
                     std::string& err, std::vector<RankArgmax>* argmax_out, std::vector<RankTopkRow>* topk_out,
                     const Launch* next_l, const BatchRow* next_rows, const LadderLeg<B>& leg) {
    StepClock clock(r.rank == 0u && step_timed(r));
    LaunchRun run{rows, l, {}};
    run.later  = leg.from != nullptr;
    Inputs& in = run.later ? r.cached_leg_in : r.cached_batch_in;
    if (!launch_inputs(r, b, rows, l, leg, in, run.tree, next_rows, next_l, clock, err)) return false;
    if (prunes_head(r)) run.head = {true, logit_runs(rows, l, argmax_out != nullptr, topk_out != nullptr)};
    run.cut = l.layers_run > 0u ? ladder_cut_of(r, b, l.at.size(), l.layers_run) : 0u;
    const size_t      begin = run.later ? ladder_cut_of(r, b, l.at.size(), leg.first_layer) : 0u;
    const LadderRange range(b.driver, begin, run.cut, leg.goes_on);
    if (run.later && !carry_rows(r, leg, b, uint32_t(l.at.size()), err)) return false;
    if (one_row_a_chat(rows, l, run)) prepare_next_meta(r, b, launch_positions(rows, l));
    if (!run_launch(r, b, in, run, err)) return (join_feed(r), false);
    clock.lap(3u);
    const bool whole = run.cut == 0u;
#if defined(BANZ_CORE_DSPINE2) && BANZ_CORE_DSPINE2 == 1
    // DSpark's want_tap filter may omit a linear verify row that survives
    // rejection. Preserve the physical row number of every nonpadding row.
    if constexpr (requires { r.committed; }) {
        if (whole && r.committed) {
            std::vector<TapRow> fed;
            for (uint32_t j = 0; j < l.at.size(); ++j) {
                const auto& w = rows[l.at[j]];
                if (!w.want_logits && !w.want_greedy && !w.want_topk) continue;
                fed.push_back({j, w.slot_id, w.position});
            }
            if (!fed.empty() && (!r.tap_sink || !r.tap_sink(b.driver, b.arena, fed, err))) return false;
        } else if (whole && r.tap_sink && !r.tap_sink(b.driver,b.arena,launch_tap_rows(rows,l,R::kDraft.ring),err)) {
            return false;
        }
    } else
#endif
    if (whole && r.tap_sink && !r.tap_sink(b.driver, b.arena, launch_tap_rows(rows, l, R::kDraft.ring), err)) {
        return false;
    }
    clock.lap(4u);
    const bool ok = !whole || read_batch_logits(r, b, rows, l, out, err, argmax_out, topk_out);
    clock.lap(5u);
    if (clock.on) say_launch(l, clock, run.direct ? nullptr : &b.driver.executor());
    // Commit behind the check: every rank commits the planned chats' rows from its own taps, in this order.
    return ok && (!whole || !r.behind_sink ||
                  r.behind_sink(b.driver, b.arena, launch_tap_rows(rows, l, R::kDraft.ring), err));
}

// Launch `l` in the legs `steps` (BANZ_CORE_LADDER_ROWS): each runs its layers over the launch's last rows in its own
// bucket's plan; the last one's rows are the ones read back. A leg some rank cannot take along leaves the launch whole.
template <class R, class B>
inline bool step_legs(R& r, B& first, const BatchRow* rows, const Launch& l, const std::vector<LadderRowStep>& steps,
                      std::vector<std::vector<float>>& out, std::string& err, std::vector<RankArgmax>* argmax_out,
                      std::vector<RankTopkRow>* topk_out, const Launch* next_l, const BatchRow* next_rows) {
    std::vector<LadderLeg<B>> legs(steps.size());
    bool                      whole = steps.size() < 2u;
    for (size_t i = 1u; i < steps.size() && !whole; ++i) {
        B *from = bucket_of(r, steps[i - 1u].bucket, err), *to = bucket_of(r, steps[i].bucket, err);
        if (from == nullptr || to == nullptr) return false;
        const auto& carried = ladder_carry_of(r, *from, *to, steps[i].first_layer);
        legs[i]             = {from, &carried, steps[i].first_layer, steps[i].first_row - steps[i - 1u].first_row,
                               steps[i].first_row, l.bucket, i + 1u < steps.size()};
        legs[0].goes_on     = true;
        whole               = carried.empty();
    }
    if (whole) return step_leg(r, first, rows, l, out, err, argmax_out, topk_out, next_l, next_rows, LadderLeg<B>{});
    for (size_t i = 0u; i < steps.size(); ++i) {
        Launch part;
        part.at.assign(l.at.begin() + std::ptrdiff_t(steps[i].first_row), l.at.end());
        part.bucket     = steps[i].bucket;
        part.layers_run = legs[i].goes_on ? steps[i + 1u].first_layer : l.layers_run;
        B* b            = bucket_of(r, part.bucket, err);
        if (b == nullptr || !step_leg(r, *b, rows, part, out, err, argmax_out, topk_out, i == 0u ? next_l : nullptr,
                                      next_rows, legs[i])) {
            return false;
        }
    }
    return true;
}

// One launch of a batched step: a one row bucket on the one row plan, else its legs (one without
// BANZ_CORE_LADDER_ROWS).
template <class R>
inline bool step_launch(R& r, const BatchRow* rows, const Launch& l, std::vector<std::vector<float>>& out,
                        std::string& err, std::vector<RankArgmax>* argmax_out = nullptr,
                        std::vector<RankTopkRow>* topk_out = nullptr, const Launch* next_l = nullptr,
                        const BatchRow* next_rows = nullptr) {
    if (l.bucket == 0u || l.at.empty() || l.at.size() > l.bucket) {
        return (err = std::to_string(l.at.size()) + " rows fit no padded row bucket", false);
    }
    if (l.bucket == 1u) return step_row_at(r, rows, l.at[0], out, err, argmax_out, topk_out);
    auto* b = bucket_of(r, l.bucket, err);
    return b != nullptr && step_legs(r, *b, rows, l, launch_row_steps(r, rows, l), out, err, argmax_out, topk_out,
                                     next_l, next_rows);
}

// The step header of a failing batched step: its rows, the scheduler's padded bucket (0: none, the rows run in
// launches of at most the rank's largest bucket), that largest bucket and the kernels.
template <class R>
inline std::string batch_label(const R& r, size_t n_rows, uint32_t padded_bucket) {
    return "batched step of " + std::to_string(n_rows) + " rows (scheduler bucket " + std::to_string(padded_bucket) +
           ", launches of up to " + std::to_string(r.max_bucket) + " rows, " + kernels_name(r.kernels) + ")";
}

// Several rows in batched launches, each slot's prefill rows in pieces within chunk_limits (with or without the card
// indexer, at any position): rows whose slot may not run batched (chunk_refusal) step alone after the launches (slots
// are independent, each slot's rows keep their order) and count one fallback a step.
template <class R>
inline bool step_batched_rows(R& r, const BatchRow* rows, size_t n, uint32_t padded,
                              std::vector<std::vector<float>>& out, std::string& err,
                              std::vector<RankArgmax>* argmax_out, std::vector<RankTopkRow>* topk_out,
                              const BatchRow* next_hint_rows, size_t next_hint_n) {
    const uint32_t positions = std::max(r.cfg->positions, R::kChat.window);
    if (!check_rows(rows, n, slots_of(r), positions, err)) return false;
    for (size_t i = 0; i < n; ++i) {
        if (!position_mapped(r, rows[i].slot_id, rows[i].position, err)) return false;
    }
    const BatchSplit          split = split_rows(rows, n, slots_of(r));
    // With the finer sizes a launch pads to its own rows' size: the scheduler's `padded` is one of today's.
    std::vector<Launch>       all   = launches(rows, split.batched, tight_launches(r) ? 0u : padded,
                                               chunk_limits(r.views, r.chunk, r.max_bucket, R::kChat.window),
                                               launch_sizes(r));
    mark_lower_only(r, rows, all);
    if (!split.serial.empty()) banz::note_fallback("batch_step", split.why);
    Launch hint_launch{};
    bool   has_hint = false;
    if (next_hint_rows != nullptr && next_hint_n >= 4u && split.serial.empty()) {
        const uint32_t hb = bucket_for(launch_sizes(r), next_hint_n, 0u, r.max_bucket);
        if (hb > 1u && hb <= r.max_bucket) {
            hint_launch.bucket = hb;
            hint_launch.at.resize(next_hint_n);
            for (size_t k = 0u; k < next_hint_n; ++k) hint_launch.at[k] = k;
            has_hint = true;
        }
    }
    for (size_t i = 0; i < all.size(); ++i) {
        const bool      use_hint  = (i + 1u == all.size()) && has_hint;
        const Launch*   next_l    = (i + 1u < all.size()) ? &all[i + 1u] : (use_hint ? &hint_launch : nullptr);
        const BatchRow* next_rows = use_hint ? next_hint_rows : nullptr;
        if (!step_launch(r, rows, all[i], out, err, argmax_out, topk_out, next_l, next_rows)) {
            join_feed(r);
            return (err = launch_label(all[i], i, all.size()) + ": " + err, false);
        }
    }
    if (!has_hint) join_feed(r);
    return step_rows(r, rows, split.serial, out, err, argmax_out, topk_out);
}

// Several rows in batched launches (step_batched_rows), then the prompt dump when BANZ_CORE_PROMPT_DUMP asks for it.
template <class R>
inline bool step_batched(R& r, const BatchRow* rows, size_t n, uint32_t padded, std::vector<std::vector<float>>& out,
                         std::string& err, std::vector<RankArgmax>* argmax_out,
                         std::vector<RankTopkRow>* topk_out,
                         const BatchRow* next_hint_rows, size_t next_hint_n) {
    if (prompt_dump_config().on()) prompt_dump_wrap_taps(r);
    return step_batched_rows(r, rows, n, padded, out, err, argmax_out, topk_out, next_hint_rows, next_hint_n) &&
           prompt_dump_after(r, rows, n, out, argmax_out, topk_out, err);
}

// The rows of step_batch, run: one row with no bucket past 1 on step_slot as is; when the runner batches
// (steps_batched) in batched launches (step_batched), else one at a time.
template <class R>
inline bool run_batch(R& r, const BatchRow* rows, size_t n_rows, uint32_t padded_bucket,
                      std::vector<std::vector<float>>& logits_shards, std::string& err,
                      std::vector<RankArgmax>* argmax_out = nullptr,
                      std::vector<RankTopkRow>* topk_out = nullptr,
                      const BatchRow* next_hint_rows = nullptr, size_t next_hint_n = 0u) {
    if (n_rows == 1u && padded_bucket <= 1u) {
        return step_row_at(r, rows, 0u, logits_shards, err, argmax_out, topk_out);
    }
    if (!steps_batched(r)) {
        std::vector<size_t> all(n_rows);
        for (size_t i = 0; i < n_rows; ++i) all[i] = i;
        return step_rows(r, rows, all, logits_shards, err, argmax_out, topk_out);
    }
    return step_batched(r, rows, n_rows, padded_bucket, logits_shards, err, argmax_out, topk_out,
                        next_hint_rows, next_hint_n);
}

// `n_rows` rows (the scheduler's batch) on the rank: logits_shards gets a shard a row, empty for a row without
// want_logits (run_batch: launches padded to `padded_bucket`, at most the rank's max_bucket). A failure is logged as
// an [ERROR] line naming the rank, the rows and the bucket before it returns. `zero_overhead_sync` is the scheduler's
// hint; the launches sync as the one row step does (BANZ_ASYNC_CHAIN).
template <class R>
inline bool step_batch(R& r, const BatchRow* rows, size_t n_rows, uint32_t padded_bucket, bool zero_overhead_sync,
                       std::vector<std::vector<float>>& logits_shards, std::string& err,
                       std::vector<RankArgmax>* argmax_out = nullptr,
                       std::vector<RankTopkRow>* topk_out = nullptr,
                       const BatchRow* next_hint_rows = nullptr, size_t next_hint_n = 0u) {
    (void)zero_overhead_sync;
    if (rows == nullptr || n_rows == 0u) err = "a batched step needs at least one row";
    if (rows != nullptr && n_rows > 0u) {
        logits_shards.resize(n_rows);
        if (argmax_out != nullptr) argmax_out->assign(n_rows, RankArgmax{});
        if (topk_out != nullptr) topk_out->assign(n_rows, RankTopkRow{});
    }
    const bool ok = rows != nullptr && n_rows > 0u &&
                    run_batch(r, rows, n_rows, padded_bucket, logits_shards, err, argmax_out, topk_out,
                              next_hint_rows, next_hint_n);
    if (!ok) log_error(r, batch_label(r, n_rows, padded_bucket), err);
    return ok;
}

// The deepest verify every slot takes back exactly with no card write: the tightest ring and tail room.
template <class R>
inline uint32_t max_verify_depth(const R& r) {
    const ChunkLimits l = chunk_limits(r.views, r.chunk, r.max_bucket, R::kChat.window);
    return std::min(l.ring_room, l.tail_room);
}

// The crew's step rerun (banz/core/step_rerun.hpp). What a step commits, and where it is put back:
//   card rows    window, compressor tail, compressed block and index key rows at the step's own positions only
//                (execute_on through the plan's KV records; the launch rules keep every row a step reads from
//                earlier steps out of its writes, ChunkLimits tail_room and ring_room): the rerun writes the
//                same rows again from the same inputs, nothing to undo;
//   look back    host state a step advances (batch_inputs, the one row step's inputs): kept by the order's first
//                run here and put back before the rerun (step_put_back);
//   table rows   keyed by the look back and the tokens (RowCrew), so the rerun gathers or reuses the same rows;
//                a prefetch for another key misses and gathers again;
//   tap log      the tap log is written by position (TapLog::put), the rerun overwrites the same rows;
//   page tables  read, not moved, by a step (point_batch_tables); pages are reserved by the loop before it;
//   drafts and   the loop's own state, moved only after the step's outputs come back (apply_decode_outputs),
//   sampling     so the rerun sees them as before.
// The host KV tier's copies ride on the first run only (the crew skips host_io on a rerun).
template <class R>
inline void step_watch_begin(R& r, bool rerun) {
    r.step_refusal.reset();
    r.defer_step_refusal = true;
    if (!rerun) r.ngram_before = r.ngram;
}

template <class R>
inline void step_watch_end(R& r) noexcept { r.defer_step_refusal = false; }

// The host state the refused step moved, back as before its first run (the crew calls it between orders).
template <class R>
inline void step_put_back(R& r) { r.ngram = r.ngram_before; }

}  // namespace banz::core::session
