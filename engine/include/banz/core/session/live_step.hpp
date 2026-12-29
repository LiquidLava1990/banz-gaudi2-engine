// SPDX-License-Identifier: Apache-2.0
#pragma once
// One live step of a plan on a rank's card, from its inputs to its last sum: the late table rows go out, the caller's
// model hangs its parts on the driver's kept buffers, the executor runs the plan, every sum a part started is finished
// or given up, and the buffers get their own hooks back. A step that fails aborts the crew's sums, so no other rank
// waits on this one. No model: `R` is the caller's rank and `D` its step driver, read by field names, and `Model` says
//
//   bool fill(err)                       the step's inputs into the arena
//   bool hang(LiveStep&, cb, err)        the parts of this step, in their order; may wrap the collective `cb`
//   void starts()                        right before the executor runs, every hook hung
//   void ran(bool ok)                    right after it
//   void each_sum(f)                     f(name, sum) for every sum part: end_chain_sum() and end_mesh_sum() are false
//                                        when one was left unfinished (key_index_hooks.hpp, expert_sum_hooks.hpp)
//   bool chain_sums_async()              sums of the chain exchange may still run when the executor is done
//   void ended()                         the buffers' own hooks are back
//   finite::StepLatch& bad_values()      what the step's guard found, and `kGuarded` what it read
#include "banz/core/finite_guard.hpp"
#include "banz/core/session/position_redirect.hpp"
#include "banz/core/session/rank_sums.hpp"
#include "banz/core/session/row_feed.hpp"
#include "banz/core/session/step_hooks.hpp"
#include "banz/core/step_head_clock.hpp"
#include "banz/step_executor.hpp"

#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace banz::core::session {

// The step's buffers and the hooks they had before its first part.
struct LiveStep {
    banz::LiveStepBuffers& bufs;
    banz::StepOpHooks      saved{};
    bool                   wrapped = false;

    banz::StepOpHooks& own_hooks() {  // to change: kept first
        keep_hooks(bufs, saved, wrapped);
        return bufs.op_hooks;
    }
    void put_back() { put_hooks_back(bufs, saved, wrapped); }
};

// ---- What a step's rows ask for beside the plan ----

struct RowExtras {
    const LmHeadHint*                                        head   = nullptr;  // the rows whose logits are read
    const std::vector<int32_t>*                              turned = nullptr;  // rotary positions beside the written ones
    const std::vector<std::pair<uint32_t, const uint16_t*>>* given  = nullptr;  // first hidden rows from the host
};

// Only the wanted rows' logits (step_hooks.hpp): no head without one, else slices of it.
template <class R, class D>
inline void hang_head(LiveStep& s, R& r, const D& d, const LmHeadHint* hint) {
    if (hint == nullptr || !hint->active || d.traces_batch_diff()) return;
    if (hint->runs.empty()) {  // no row of the last layer is read: its steer op goes with the final norm
        skip_head(s.bufs, R::kHead, r.steer_card.on(), s.saved, s.wrapped);
    } else if (r.card.dev().is_open() && s.bufs.mme_addrs_cb) {
        slice_head(r.card.dev(), s.bufs, d.trace().ops, d.rows(), R::kHead, *hint, r.slim_lm_head_tmpls, s.saved, s.wrapped);
    }
}

// Rows whose rotary position is not the one they are written at (branches of a draft tree). `positions`: the plan's
// buffer of the written ones.
template <class R, class D>
inline bool hang_turned_rows(LiveStep& s, R& r, const D& d, uint64_t arena, const std::vector<int32_t>* rows,
                             const char* positions, std::string& err) {
    if (rows == nullptr || rows->empty() || !r.card.dev().is_open() || r.card.dev().poisoned()) return true;
    const act::PlannedBuffer* at = d.activation_plan().find(positions);
    if (at == nullptr || rows->size() * sizeof(int32_t) != at->bytes) return true;
    return redirect_positions(r.card, d.registry(), s.bufs, R::kRopeRows, r.rope_pos, *rows, arena + at->offset, s.saved,
                              s.wrapped, err);
}

// First hidden rows that come from the host, `hidden` the plan's buffer of them, written last by the record `after`.
template <class R, class D, class Rows>
inline void hang_given_rows(LiveStep& s, R& r, const D& d, uint64_t arena, const Rows* rows, const char* hidden,
                            const char* after) {
    if (rows == nullptr || rows->empty() || !r.card.dev().is_open() || !s.bufs.tpc_params_cb) return;
    const act::PlannedBuffer* at = d.activation_plan().find(hidden);
    if (at == nullptr) return;
    const auto& g = d.graph().spec();
    splice_rows(r.card, d.registry(), s.bufs,
                {after, arena + at->offset, uint32_t(g.hidden_size), uint32_t(g.residual.hc_mult), rows}, s.saved, s.wrapped);
}

// ---- The walk ----

namespace detail {

template <class R>
struct FeedDrain {  // no late row copy outlives its step
    R& r;
    ~FeedDrain() { r.feed.drain(r.card.dev()); }
};

template <class R, class Model>
inline void finish_chain_sums(R& r, Model& m, banz::LiveStepStatus& st) {
    const auto fail = [&st](std::string why) {
        if (st.ok) st.ok = false, st.error = std::move(why);
    };
    m.each_sum([&](const char* name, auto& sum) {
        if (!sum.end_chain_sum()) fail(std::string("ksob split ") + name + " token was never finished");
    });
    if (!r.roce_ksob.ready() || !m.chain_sums_async()) return;
    std::string why;
    if (!r.roce_ksob.wait_inflight(kMeshSumTimeoutMs, &why)) fail("roce_ksob wait_inflight: " + why);
}

// The step's own refusal, else the first mesh sum that was never finished; empty: neither.
template <class Model>
inline std::string finish_mesh_sums(Model& m, const banz::LiveStepStatus& st) {
    std::string why = st.ok ? "" : "live step: " + (st.error.empty() ? std::string("refused") : st.error);
    m.each_sum([&](const char* name, auto& sum) {
        if ((!st.ok || why.empty()) && !sum.end_mesh_sum() && st.ok) {
            why = std::string("live step: async ") + name + " handle was never finished";
        }
    });
    return why;
}

// Values that are not finite refuse the step after its sums: every collective is finished, so no peer waits. A crew
// that reruns such a step goes on here and hears of it later, so every later collective pairs up.
template <class R>
inline bool refuse_bad_values(R& r, finite::StepLatch& latch, const char* what, std::string& err) {
    if (!latch.tripped()) return true;
    err = "live step: " + latch.message(r.rank, what);
    std::fprintf(stderr, "[NONFINITE] %s\n", err.c_str());
    latch.reset();
    if (!r.defer_step_refusal) return false;
    r.step_refusal.note(std::move(err));
    err.clear();
    return true;
}

}  // namespace detail

template <class R, class D, class Model>
inline bool run_live_step(R& r, D& d, uint64_t arena, CollectiveCb cb, Model& m, std::string& err) {
    const detail::FeedDrain<R> drain{r};
    if (!m.fill(err)) return false;
    head_start();
    for (uint32_t part = 0u; part < kLateParts; ++part) {
        if (!r.feed.try_submit(r.card.dev(), part, arena, &err)) return false;
    }
    const StepHeadLine head_line{r.rank, d.rows()};  // BANZ_PROF_HEAD=1: one line a step
    head_mark("engram");
    LiveStep s{d.step_buffers(arena)};
    if (!m.hang(s, cb, err)) return s.put_back(), false;
    s.bufs.collective_cb = std::move(cb);
    m.starts();
    banz::LiveStepStatus st;
    d.executor().set_card(&r.card.dev());
    d.executor().execute_live_step_status(d.request(), s.bufs, &st);
    d.executor().set_card(nullptr);
    m.ran(st.ok);
    detail::finish_chain_sums(r, m, st);
    s.bufs.collective_cb = nullptr;  // the kept buffers hold no step's collective between steps
    s.put_back();
    m.ended();
    if (std::string why = detail::finish_mesh_sums(m, st); !why.empty()) {
        r.reduce->abort();
        return (err = std::move(why), false);
    }
    return detail::refuse_bad_values(r, m.bad_values(), Model::kGuarded, err);
}

}  // namespace banz::core::session
