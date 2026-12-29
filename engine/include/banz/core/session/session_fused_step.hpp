// SPDX-License-Identifier: Apache-2.0
#pragma once
// The parts of one live step that fuse launches or move them, any model (the walk: banz/core/session/live_step.hpp): the key
// preparation, the shared expert's middle, the FP8 dense jobs with the quants the fused kernels leave out, the mixing
// stages, the expert loops and the experts' sum. A model's step inherits it and hangs the parts in its order. `Facts`:
//   Few, FewPlan, Loop, LoopPlan, Dense, MovedPlan, Token, Deferred, Readers     types of the rank's parts
//   kOps, kMixer, kReader          the experts' ops, the mixer's sum, the op that reads the experts' one
//   draft_loops(d), loop_first(rows)            which graph and rows the expert loops take
//   dense_on(), skip_quant_on(), shared_on(), key_prep_on(), few_on(), loop_on(), mixes_on(), dual_on()   switches
//   mixes_rows(), inline_rows(), kSharedRows, kMovedInner, kMovedWidth                                    sizes
//   sum_facts(r), step_times()                  what the switches say of the experts' sum; the step is timed part by part
//   sum_split(rows, few_runs, world), sum_split_turns()   that sum starts early in the chain exchange; it is under test by turns
// Header only, no switch of its own.
#include "banz/core/ab_switch.hpp"
#include "banz/core/experts/shared_in_route.hpp"
#include "banz/core/ffn/dense_job_hooks.hpp"
#include "banz/core/session/expert_loops.hpp"
#include "banz/core/session/expert_sum_hooks.hpp"
#include "banz/core/session/live_step.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace banz::core::session {

// Whether this step's shared expert runs in the route wait (banz/core/experts/shared_in_route.hpp).
template <class D>
bool wants_shared_in_route(const D& d) {
    const bool main_graph = d.graph().options().dspark_graph == ::ge::DsparkGraph::Backbone;
    return experts::takes_shared_in_route(d.rows(), experts::shared_in_route_rows(), main_graph);
}

// Every moved shared output is read at its new place `at` by its layer's combine, and no other combine reads there.
template <class Reads, class Moves>
bool shared_in_route_read(const Reads* reads, const Moves* moves, uint64_t at, std::string& err) {
    static const std::vector<uint8_t> none;
    const auto&   moved = moves != nullptr && moves->overlap_active ? moves->overlap_layer_mask : none;
    const int32_t l     = experts::first_misread_layer(moved, 128u, at, [reads](int32_t lid) {
        return reads != nullptr ? reads->shared_read_va(lid) : uint64_t{0u};
    });
    if (l < 0) return true;
    err = "shared expert in the route wait: layer " + std::to_string(l) + " reads its output at another place than it is written";
    return false;
}

template <class Facts, class R, class D>
struct FusedStep {
    using Dense     = typename Facts::Dense;
    using LeftOut   = typename Dense::SkipQuantPlan;
    using MovedPlan = typename Facts::MovedPlan;
    using Loops     = ExpertLoops<R, D, typename Facts::Few, typename Facts::FewPlan, typename Facts::Loop, typename Facts::LoopPlan>;
    using ExpertSum = ExpertSumStep<R, D, typename Facts::Token, typename Facts::Deferred>;

    R&             r;
    D&             d;
    const uint64_t arena;
    const Inputs&  in;
    RowExtras      ask;
    bool           in_tree;  // the caller wrote a draft tree's row meta

    const bool   card_open    = r.cfg != nullptr && r.card.dev().is_open();
    const bool   main_graph   = d.graph().options().dspark_graph == ::ge::DsparkGraph::Backbone;
    const bool   loops_graph  = main_graph || Facts::draft_loops(d);
    Dense* const dense        = Facts::dense_on() && r.dense_fp8.ready ? &r.dense_fp8 : nullptr;
    const bool   shared_fused = Facts::shared_on() && dense != nullptr && card_open;

    Loops loops{r, d, arena, main_graph ? r.vmoe : r.mtp_vmoe, main_graph ? r.compact_moe : r.mtp_compact_moe,
                loops_graph && Facts::few_on() && card_open, loops_graph && Facts::loop_on() && card_open,
                loops_graph && Facts::loop_first(d.rows())};
    std::optional<ExpertSum> expert_sum{};
    const LeftOut*           left_out = nullptr;  // quants and rescales the fused kernels do
    const MovedPlan*         shared   = nullptr;

    bool shared_moved() const { return shared != nullptr && shared->overlap_active; }

    // The fused kernels around the attention and the shared expert, the few rows loop, and the FP8 jobs they leave.
    bool hang_fused(LiveStep& s, std::string& err) {
        auto& dev = r.card.dev();
        if (Facts::key_prep_on() && card_open) {
            if (auto* kp = r.kv_prep_fused.plan_for(dev, d, arena, s.bufs, r.cfg->elfs, r.rank)) {
                r.kv_prep_fused.install_hooks(s.bufs, *kp, s.saved, s.wrapped);
            }
        }
        if (shared_fused) (void)r.shared_mid_fused.init(dev, d, r.cfg->elfs, std::max(d.rows(), Facts::kSharedRows));
        loops.ask_few_rows(s, dense);
        expert_sum.emplace(r, d, arena, Facts::kOps, Facts::sum_facts(r), Facts::kMixer, Facts::kReader);
        const bool reader_adds = expert_sum->reader_adds(s.bufs);
        const bool move        = plan_moved_shared(s.bufs);
        const bool jobs        = dense != nullptr && dev.is_open() && s.bufs.mme_addrs_cb;
        if (jobs) leave_out_quants(s, reader_adds, move);
        if (shared_fused) {
            const auto* loop = loops.loop_plan;
            shared = r.shared_mid_fused.plan_for(dev, d, arena, s.bufs, dense, loops.few_plan, r.cfg->elfs, r.rank, move,
                                                 loop != nullptr ? loop->layer_mask.data() : nullptr,
                                                 loop != nullptr ? loop->layer_mask.size() : 0u);
            if (shared != nullptr) r.shared_mid_fused.install_hooks(s.bufs, *shared, s.saved, s.wrapped);
        }
        if (move && !shared_in_route_read(left_out, shared, r.shared_mid_fused.shared_out_va, err)) return false;
        if (experts::g_shared_in_route_turns.live()) ab::set_form(s.bufs.step_form, ab::kFormSharedInRoute, shared_moved());
        if (!jobs) return true;
        (void)s.own_hooks();
        ffn::hang_dense_jobs(s.bufs, dev, r.dense_fp8,
                             {left_out, static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&d)) ^ arena, d.rows(), Facts::inline_rows(),
                              Facts::dual_on()});
        return true;
    }

    // Whether the shared experts may start in the wait for the route: then the compact loop's plan is made here and the
    // moved outputs get memory of their own.
    bool plan_moved_shared(const banz::LiveStepBuffers& bufs) {
        if (!wants_shared_in_route(d)) return false;
        if (!Facts::step_times() && !d.traces_batch_diff()) loops.plan_loop(bufs);
        if (!shared_fused || loops.loop_plan == nullptr || loops.loop_plan->layer_mask.empty()) return false;
        (void)r.shared_mid_fused.ensure_disjoint_io(r.card.dev(), std::max(d.rows(), experts::shared_in_route_ceiling()), Facts::kMovedInner,
                                                    std::max<uint32_t>(Facts::kMovedWidth, r.dense_fp8.max_k), nullptr);
        return true;
    }

    void leave_out_quants(LiveStep& s, bool reader_adds, bool move) {
        if (!Facts::skip_quant_on()) return;
        const auto& mid = r.shared_mid_fused;
        left_out = r.dense_fp8.plan_skip_quant(r.card.dev(), d, arena, s.bufs, r.rank, reader_adds ? 1 : 0,
                                               Facts::shared_on() ? mid.out_row_scale_va : 0ULL, move ? mid.shared_out_va : 0ULL);
        if (left_out != nullptr) r.dense_fp8.install_skip_quant_hooks(s.bufs, *left_out, s.saved, s.wrapped);
    }

    // The mixes go in behind the FP8 jobs: they take over the launch at the attention's collapse with what the jobs left to
    // it. Steering is hung before them: their kernels fused over a layer's end would carry norms of the rows before
    // steering, so they read the steer points (lead_pred) and fuse none there.
    void hang_mixes(LiveStep& s) {
        if (Facts::mixes_on() && r.hc_mixes_mme.ready && r.card.dev().is_open()) {
            r.hc_mixes_mme.install_hooks(r.card.dev(), d, arena, s.bufs, s.saved, s.wrapped, Facts::mixes_rows());
        }
        if (s.bufs.op_hooks.replace_pred) s.bufs.op_hooks.replace_async_pred = s.bufs.op_hooks.replace_pred;
    }

    void hang_loop(LiveStep& s) {
        const std::span<const uint8_t> moved = shared_moved() ? std::span<const uint8_t>(shared->overlap_layer_mask)
                                                              : std::span<const uint8_t>{};
        loops.hang_loop(s, step_ints(in, "step.positions"), dense, [](const std::string& op) { return op == Facts::kOps.route; }, moved,
                        [this](int32_t layer, std::string* e) {
                            if (!r.shared_mid_fused.launch_moved(r.card.dev(), *shared, layer, e)) return false;
                            if (r.rank == 0u && r.shared_mid_fused.in_route_said.first(d.rows())) {
                                std::fprintf(stderr, "[INFO] shared expert in the route wait: ran at rows=%u, %u layers\n", d.rows(),
                                             shared->overlap_layers);
                            }
                            return true;
                        });
    }

    // The experts' sum starts behind them while the shared expert runs, on the mesh or in the chain exchange (there where
    // the few rows loop runs the experts, or in every bucket), or its reader adds the ranks' parts.
    void hang_expert_sum(LiveStep& s, CollectiveCb& cb) {
        const bool split = !shared_moved() && r.cfg != nullptr && Facts::sum_split(d.rows(), loops.few_runs, r.cfg->world);
        if (Facts::sum_split_turns()) ab::set_form(s.bufs.step_form, ab::kFormSplitSums, split);
        expert_sum->start_early(s.bufs, cb, shared_moved(), split, loops.few_runs, s.saved, s.wrapped);
        expert_sum->leave_to_readers(s.bufs, cb, typename Facts::Readers{&r.hc_mixes_mme, left_out}, s.saved, s.wrapped);
    }
};

}  // namespace banz::core::session
