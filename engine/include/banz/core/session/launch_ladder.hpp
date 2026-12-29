// SPDX-License-Identifier: Apache-2.0
// The prompt ladder on a rank's launches (banz/core/prompt_pass.hpp): how many layers a launch runs, where its plan is
// cut, and the live step's op range while it lives. No model: the ladder comes from the graph's spec, the rows a
// drafter reads back from R::kDraft.
#pragma once

#include "banz/core/prompt_pass.hpp"
#include "banz/core/session/launch_rows.hpp"

#include <cstdint>
#include <cstdio>
#include <string>
#include <unordered_map>
#include <vector>

namespace banz::core::session {

// BANZ_PROMPT_LADDER (banz/core/prompt_pass.hpp): this rank's prompt ladder, the drafter's tap rows when one runs.
template <class R>
inline PromptLadder rank_ladder(const R& r) {
    const uint32_t tap = (r.cfg != nullptr && r.cfg->mtp) ? R::kDraft.ring : 1u;
    return prompt_ladder_from(r.driver.graph().spec(), tap);
}

// A row before its slot's ladder end that reads nothing back (no logits, greedy, top k or tree).
inline bool row_lower_only(const BatchRow& w) {
    return w.position < w.ladder_end && !w.want_logits && !w.want_greedy && !w.want_topk && w.tree_meta == 0u;
}

// BANZ_CORE_LADDER_LAYERS: a launch row as the core's per launch layer count sees it.
inline LadderRow ladder_row_of(const BatchRow& w) {
    return {w.ladder_from > 0 ? uint32_t(w.ladder_from) : 0u, w.position > 0 ? uint64_t(w.position) : 0u,
            w.want_logits || w.want_greedy || w.want_topk || w.tree_meta != 0u};
}

// The layers launch `l` runs under the ladder `lad` (0: all), only when one slot holds more than 16 of its rows (no
// direct decode takes it): the lower layers when every row is before its slot's ladder end and reads nothing back;
// else, when its rows carry a ladder start (BANZ_CORE_LADDER_LAYERS), the most any of its rows needs
// (ladder_launch_layers). Launches stay as they are: no new shape.
inline uint32_t launch_ladder_layers(const PromptLadder& lad, const BatchRow* rows, const Launch& l) {
    if (lad.empty()) return 0u;
    std::unordered_map<uint32_t, uint32_t> per_slot;
    std::vector<LadderRow>     need;
    need.reserve(l.at.size());
    bool lower = true, many = false, layered = false;
    for (const size_t i : l.at) {
        lower = lower && row_lower_only(rows[i]);
        many  = many || ++per_slot[rows[i].slot_id] > 16u;
        layered = layered || rows[i].ladder_from > 0;
        need.push_back(ladder_row_of(rows[i]));
    }
    if (!many) return 0u;
    if (lower) return lad.first_upper;
    const uint32_t k = layered ? ladder_launch_layers(lad, need) : lad.layers;
    return k < lad.layers ? k : 0u;
}

template <class R>
inline void mark_lower_only(const R& r, const BatchRow* rows, std::vector<Launch>& all) {
    if (!prompt_ladder_on()) return;
    const PromptLadder lad = rank_ladder(r);
    for (Launch& l : all) l.layers_run = launch_ladder_layers(lad, rows, l);
}

// The op a lower only launch of bucket `b` stops before; 0: the plan has no clean cut, a step part runs across it
// (the executor refuses the cut) or another rank has no clean cut (agree_ladder_cut), the launch runs whole. Rank 0
// says once per bucket what it does, so a run shows the ladder took effect (or why not).
// `layer`: the layer the launch stops before (the ladder's first upper layer for a lower only launch; any upper layer
// under BANZ_CORE_LADDER_LAYERS), each met and kept once per bucket.
template <class R, class Bucket>
inline size_t ladder_cut_of(const R& r, Bucket& b, size_t rows, uint32_t layer) {
    if (b.ladder_cuts.size() <= layer) b.ladder_cuts.resize(size_t(layer) + 1u, SIZE_MAX);
    if (b.ladder_cuts[layer] != SIZE_MAX) return b.ladder_cuts[layer];
    std::string  why;
    const bool   part_ok = b.driver.executor().set_op_cut_layer(layer, &why);
    size_t       cut     = part_ok ? ladder_cut_op(b.driver.trace().ops, layer) : 0u;
    const size_t own     = cut;
    const bool   met     = agree_ladder_cut(r.reduce, r.rank, r.cfg != nullptr ? r.cfg->world : 1u, cut,
                                                        &why);
    b.ladder_cuts[layer] = cut;
    if (!part_ok && r.rank == 0u) std::fprintf(stderr, "[WARN] BANZ_PROMPT_LADDER: %s\n", why.c_str());
    if (own != 0u && cut == 0u) {
        std::fprintf(stderr, "[WARN] BANZ_PROMPT_LADDER: rank %u bucket %u: %s, every rank runs whole\n", r.rank,
                     b.driver.rows(), met ? "a rank has no clean cut" : ("the rank meeting failed: " + why).c_str());
    }
    if (r.rank == 0u) {
        std::fprintf(stderr, "[INFO] BANZ_PROMPT_LADDER: bucket %u (%zu rows): %s %zu of %zu ops (layers below %u)\n",
                     b.driver.rows(), rows, cut != 0u ? "lower only launches run" : "no clean cut, runs all",
                     cut != 0u ? cut : b.driver.trace().ops.size(), b.driver.trace().ops.size(), layer);
    }
    return cut;
}

// The live step's op range for one launch: [begin, cut) while it lives (cut 0: to the plan's end; `goes_on`: a later leg
// of the launch follows in another plan, launch_legs.hpp). Set on the driver: every step_buffers call in the launch (execute_on takes them again) gives the step fresh hooks with this range.
template <class Driver>
struct LadderRange {
    Driver& driver;
    LadderRange(Driver& d, size_t begin, size_t cut, bool goes_on) : driver(d) {
        driver.set_step_op_range_end(cut);
        driver.set_step_leg(begin, goes_on);
    }
    ~LadderRange() {
        driver.set_step_op_range_end(0u);
        driver.set_step_leg(0u, false);
    }
    LadderRange(const LadderRange&)            = delete;
    LadderRange& operator=(const LadderRange&) = delete;
};

}  // namespace banz::core::session
