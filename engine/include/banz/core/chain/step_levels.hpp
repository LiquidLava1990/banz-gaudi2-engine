// Core step chain: the launch groups of a step list piece (step_list.hpp) joined by level. In barrier order every group
// waits for all launches before it, also for those it shares no memory with. Here each group moves up to right behind the
// last earlier one it conflicts with (launch_deps.hpp: read after write, write after read, write after write), and groups
// of one level become one: the four projections of a layer run side by side, then their four scales, and so on. A group
// with an unknown footprint stays behind all before it and before all behind it. Header only, model free, no switch here.
#pragma once

#include "banz/core/chain/step_list.hpp"

#include <algorithm>
#include <utility>
#include <vector>

namespace banz::core::chain {

inline void level_groups(std::vector<std::vector<StepListOp>>& groups) {
    std::vector<std::vector<StepListOp>>          out;
    std::vector<std::pair<LaunchTouch, size_t>>   placed;     // since the last unknown one, with their level
    size_t                                        floor = 0u;  // the first level behind it
    for (std::vector<StepListOp>& group : groups) {
        LaunchTouch all;
        all.known = !group.empty();
        for (const StepListOp& op : group) {
            all.known = all.known && op.known;
            all.reads.insert(all.reads.end(), op.reads.begin(), op.reads.end());
            all.writes.insert(all.writes.end(), op.writes.begin(), op.writes.end());
        }
        size_t level = all.known ? floor : out.size();
        for (const auto& [before, at] : placed) {
            if (launch_conflict(before, all.reads, all.writes, all.known)) level = std::max(level, at + 1u);
        }
        if (level == out.size()) out.emplace_back();
        std::move(group.begin(), group.end(), std::back_inserter(out[level]));
        if (all.known) {
            placed.emplace_back(std::move(all), level);
        } else {
            placed.clear();
            floor = out.size();
        }
    }
    groups = std::move(out);
}

}  // namespace banz::core::chain
