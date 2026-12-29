// SPDX-License-Identifier: Apache-2.0
#pragma once
// Steering (banz/core/steer/) on a rank, any model: its kernel and tables on the card, the direct decode's steered stage
// kernel, and the gates of a step's rows. `Rank` holds steer_card, steer_kern, steer_stage_kern and steer_buf.
#include "banz/activation_plan.hpp"
#include "banz/core/chain/kernel_text.hpp"
#include "banz/core/session/host_card.hpp"
#include "banz/core/session/live_step.hpp"
#include "banz/core/steer/steer_session.hpp"

#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace banz::core::session {

// The chat of each of a step's `rows` rows, -1 for padding; false when the step does not name them.
inline bool steer_rows(const Inputs& in, uint32_t rows, std::vector<int32_t>& chats, std::string& err) {
    const auto slots = in.find("step.row_slots"), positions = in.find("step.positions");
    if (slots == in.end() || positions == in.end()) return (err = "steer: the step names no chat slots or positions", false);
    const auto i32 = [](const Bytes& b) { return reinterpret_cast<const int32_t*>(b.data()); };
    chats = steer::step_chats(i32(slots->second), slots->second.size() / 4u, i32(positions->second), positions->second.size() / 4u, rows);
    return true;
}

// This step's steering on a plan of the main graph (the drafter's own graphs are not steered: they only guess): the gates
// of its rows' chats and the steer ops in its hooks. Prompt pieces, decode rows and draft rows under check all come here.
template <class R, class D>
bool steer_step(R& r, D& d, uint64_t arena, const Inputs& in, LiveStep& s, std::string& err) {
    const act::ActivationPlan& plan = d.activation_plan();
    steer::StepView            view;
    if (!steer_rows(in, d.rows(), view.chats, err)) return false;
    view.records   = &d.trace().ops;
    view.key       = uint64_t(reinterpret_cast<uintptr_t>(&d));
    view.hidden_of = [&plan, arena](uint32_t layer) -> uint64_t {
        const act::PlannedBuffer* hc = plan.find("L" + std::to_string(layer) + ".hc");
        return hc == nullptr ? 0u : arena + hc->offset;
    };
    return r.steer_card.begin(view, *r.cfg->steer_chats, s.own_hooks(), &err);
}

// Steering in direct decode: the stage kernel's steered build, and the card's tables for the chains of each bucket.
// Without the kernel its steered steps take the planned step; the bucket's [STEER] line says so.
template <class R>
void open_steer_direct(R& r) {
    if (!r.direct_decode_live.ready) return;
    const std::string file = std::string(steer::kStageKernelName) + ".o";
    std::string       why;
    if (load_roce_kernel_file(r.card.dev(), r.cfg->elfs, file.c_str(), r.steer_stage_kern, why)) {
        r.steer_card.set_stage_kernel({steer::kStageKernelName, r.steer_stage_kern.dev_va(), r.steer_stage_kern.small_vlm,
                                       r.steer_stage_kern.code_hash});
    } else if (r.rank == 0u) {
        std::fprintf(stderr, "[WARN] rank 0 direct decode steering: %s\n", why.c_str());
    }
    r.direct_decode.bind_steer(&r.steer_card);
}

// The steer kernel and tables on this card; nothing while steering is off.
template <class R>
bool open_steer(R& r, std::string& err) {
    if (r.cfg == nullptr || r.cfg->steer == nullptr || !r.card.dev().is_open()) return true;
    const std::string file = std::string(steer::kKernelName) + ".o";
    if (!load_roce_kernel_file(r.card.dev(), r.cfg->elfs, file.c_str(), r.steer_kern, err)) return (err = "steer: " + err, false);
    steer::CardPort port;
    port.alloc = [&r](uint64_t bytes, uint64_t& va, std::string* e) {
        r.steer_buf = r.card.dev().alloc_hbm(bytes, e);
        va          = r.steer_buf.dev_va;
        return va != 0u;
    };
    port.put = [&r](uint64_t va, const void* data, uint64_t bytes, std::string* e) {
        std::string why;
        return r.card.put(va, data, bytes, why) || steer::steer_fail(e, why);
    };
    const part_launch::KernelRef kernel{steer::kKernelName, r.steer_kern.dev_va(), r.steer_kern.small_vlm, r.steer_kern.code_hash};
    if (!r.steer_card.open(r.cfg->steer, kernel, banz::kG2DefaultTpcCores, std::move(port), &err)) return false;
    open_steer_direct(r);
    return true;
}

}  // namespace banz::core::session
