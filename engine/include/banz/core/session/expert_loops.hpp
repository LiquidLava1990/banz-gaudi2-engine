// SPDX-License-Identifier: Apache-2.0
#pragma once
// Which loop runs a step's routed experts, and how it hangs on the executor's hooks: the few rows loop
// (experts/few_rows_loop.hpp) inside the step's chains, or the compact loop (experts/compact_loop.hpp) behind the route,
// each only where its plan takes the step; without either the planned ops run. A layer whose shared expert was moved
// into the wait for the route starts it there. No model: the caller names its two loops and the route's op.
#include "banz/core/session/layer_hooks.hpp"
#include "banz/core/session/live_step.hpp"
#include "banz/step_executor.hpp"

#include <cstdint>
#include <span>
#include <string>

namespace banz::core::session {

// `Few` and `Loop`: the rank's two loops, `FewPlan` and `LoopPlan` what their plan_for gives.
template <class R, class D, class Few, class FewPlan, class Loop, class LoopPlan>
struct ExpertLoops {
    R&       r;
    D&       d;
    uint64_t arena;
    Few&     few;
    Loop&    loop;
    bool     few_may    = false;  // this graph, the switches and the card let the few rows loop run
    bool     loop_may   = false;  // the same for the compact loop
    bool     loop_first = false;  // the compact loop is asked first at this many rows

    FewPlan*  few_plan  = nullptr;  // taken before the compact loop was asked
    LoopPlan* loop_plan = nullptr;
    bool      few_runs  = false;

    // The few rows loop where it is asked first. `gemms`: the FP8 matrix jobs it may fuse with, nullptr: none.
    template <class Gemms>
    void ask_few_rows(LiveStep& s, Gemms* gemms) {
        if (loop_first || !few_may) return;
        few_plan = take_few_rows(s, gemms);
        few_runs = few_plan != nullptr;
    }
    // The compact loop's plan before the parts around it are planned: they move ops into its wait for the route.
    void plan_loop(const banz::LiveStepBuffers& bufs) {
        if (few_runs || !loop_may || loop_plan != nullptr) return;
        loop_plan = loop.plan_for(r.card.dev(), d, arena, bufs, r.cfg->elfs, r.rank, r.cfg->world);
    }
    // Hangs the compact loop on the step, `rows` of it in use; where it was asked first and declines, the few rows loop
    // may still take the step. `is_route`: the op the loop runs behind. The layers of `moved` have a shared expert that
    // `launch_moved(layer, err)` starts before the host waits for the route.
    template <class Gemms, class LaunchMoved>
    void hang_loop(LiveStep& s, StepInts positions, Gemms* gemms, LayerPart::NameTest is_route,
                   std::span<const uint8_t> moved, LaunchMoved launch_moved) {
        plan_loop(s.bufs);
        if (loop_plan == nullptr) {
            if (!few_runs && loop_first && few_may) few_runs = take_few_rows(s, gemms) != nullptr;
            return;
        }
        const uint32_t  rows = rows_in_use(positions, loop_plan->rows);
        // Rows placed on the card: every layer goes behind its route without a wait, the kernel follows it at once and
        // the one wait is for the kernel.
        const bool      card = card_places();
        const std::span<const uint8_t> all = loop_plan->layer_mask;
        const LayerPart part{all, card ? all : moved, &Loop::is_routed_skip_op, is_route, /*alone=*/true};
        take_layers(s.own_hooks(), part,
                    [this, rows, part, card, moved, launch_moved](const banz::OpDispatchRecord& rec, std::string* e) {
                        const int32_t l = rec.layer_idx;
                        if (card) place_on_card(l, rows);
                        return (!part.overlaps(rec) || start_wait(launch_moved, LayerPart::on(moved, l), l, e)) &&
                               loop.run_layer(r.card.dev(), d, *loop_plan, rec.layer_idx, r.rank, r.cfg->world, rows, e);
                    });
    }

private:
    template <class Gemms>
    FewPlan* take_few_rows(LiveStep& s, Gemms* gemms) {
        FewPlan* p = few.plan_for(r.card.dev(), d, arena, s.bufs, r.cfg->elfs, r.rank, r.cfg->world, gemms);
        if (p != nullptr) few.install_hooks(r.card.dev(), s.bufs, *p, s.saved, s.wrapped);
        return p;
    }
    // A loop that can have the card place a layer's rows (BANZ_CORE_MOE_ONCARD_ROUTE) says so for the step and launches
    // the kernel behind the route.
    bool card_places() {
        if constexpr (requires { loop.oncard_route_takes(r.card.dev(), *loop_plan); }) {
            return loop.oncard_route_takes(r.card.dev(), *loop_plan);
        } else {
            return false;
        }
    }
    void place_on_card(int32_t layer, uint32_t rows) {
        if constexpr (requires { loop.launch_oncard_route(r.card.dev(), *loop_plan, layer, rows); }) {
            loop.launch_oncard_route(r.card.dev(), *loop_plan, layer, rows);
        }
    }
    // The shared expert goes out behind the route; the host's own work for the loop falls into the wait, which ends
    // with the route, not with the shared expert.
    template <class LaunchMoved>
    bool start_wait(const LaunchMoved& launch, bool moved, int32_t layer, std::string* e) {
        auto&          dev   = r.card.dev();
        const uint64_t route = dev.compute_cg_target();
        if (moved && !launch(layer, e)) return false;
        if (loop.on_route_wait) loop.on_route_wait(layer);
        loop.stage1_images.prepare(dev);
        return dev.wait_compute_cg(route, 10000.0, e);
    }
};

}  // namespace banz::core::session
