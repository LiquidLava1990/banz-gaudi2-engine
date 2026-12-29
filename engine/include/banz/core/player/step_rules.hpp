// SPDX-License-Identifier: Apache-2.0
// The rules that rewrite a recorded step (core/player/step_graph.hpp), and the waits of what comes out. Core, any model.
//
//   split <kind> <parts>[:<dim>]  the launches of a kind in parts along the rows (or grid dimension <dim>)
//   order tight|path         every launch at the earliest level its memory allows; or by the longest path of the measured
//                            times, over the whole step
//   late <kind>              the launches of a kind right before the first one that needs them
//   waits short|memory       a group waits for the one before it alone; or only for the groups it shares memory with
//   waits <kind>             only the launches of a kind leave the common row of waits
//   join matrix              neighbouring products of the same rows as one, where weights and results lie end to end
//
// Whatever the rules do, `waits_hold` proves the finished chains by pairs of launches, apart from the code that made them.
#pragma once

#include "banz/core/player/step_graph.hpp"

#include <map>
#include <set>

namespace banz::core::player {

struct PlanGroup {
    std::vector<uint32_t> jobs;   // side by side, of one or both engines
    std::vector<uint32_t> after;  // earlier groups it waits for; what they waited for is waited for too
};
struct StepPlan {
    std::vector<Job>       jobs;
    std::vector<PlanGroup> groups;
};

struct RuleAsk {
    struct Split {
        std::string kind;
        uint32_t    parts = 2u;
        int32_t     dim   = -1;
    };
    std::vector<Split>    splits;
    std::set<std::string> late, free;  // kinds; "*" in `free`: all of them
    enum class Order : uint8_t { kNone, kTight, kPath } order = Order::kNone;  // kNone: as kTight, when any other rule is asked
    bool                  short_waits = false, join = false;
    bool asked() const noexcept { return !splits.empty() || !late.empty() || !free.empty() || order != Order::kNone || short_waits || join; }
};

// How long the launches of a kind take alone, us; a kind that is not here counts by its memory.
using Prices = std::map<std::string, double>;
double price_of(const Job& j, const Prices& prices);
inline constexpr double kWaitUs = 4.0;  // a wait between two groups, where nothing measured says otherwise

// What a rule was refused for, with the launches it was refused at.
struct RuleLog {
    std::map<std::string, uint32_t> applied, refused;  // "split banz_x", "split banz_x: <why>"
};

// False: `why` names the rule that forbids the ask as a whole.
// `kinds`: a name a launch, the same in every layer.
bool plan_step(const std::vector<chain::StepListPiece>& step, const std::vector<std::string>& kinds, const Kernels& kernels, const RuleAsk& ask,
               const Prices& prices, StepPlan& out, RuleLog& log, std::string& why);

// Puts one more launch of the recorded step into a finished plan, at the first place behind all it has to wait for. False: a
// launch it has to wait for stands behind one that waits for it.
bool add_launch(StepPlan& plan, const Job& job, std::string& why);

// The plan as chains of at most `launches` each; groups stay whole.
bool chains_of_plan(const StepPlan& plan, uint32_t launches, std::vector<chain::StepListChain>& out, std::vector<std::vector<uint32_t>>& jobs,
                    std::string& why);
// Whether every job of the chains waits for all it meets. `jobs`: the job behind each launch.
bool waits_hold(const StepPlan& plan, const std::vector<chain::StepListChain>& chains, const std::vector<std::vector<uint32_t>>& jobs,
                std::string& why);

// The longest way through the plan with its waits: us, and the share of each kind on it.
struct LongestPath {
    double                        us = 0.0, waits_us = 0.0;
    std::map<std::string, double> kinds;
};
LongestPath longest_path(const StepPlan& plan, const Prices& prices);

// Where the time of a step goes, with nothing left over: a line a group (its jobs, how long they take alone, and who it waits for: the
// job of the group before whose memory it needs, a kernel nobody wrote down, or nobody), then the sums by kind and by cause, and
// what the step takes beyond all of them as a line of its own, "unknown".
std::string time_list(const StepPlan& plan, const Prices& prices, double step_ms);

}  // namespace banz::core::player
