// Common core: one rerun of a step a rank refused (the non-finite step guard, banz/core/finite_guard.hpp).
//
// A refusal today ends every chat of the runner. Here the refusing rank only notes its reason and goes on with the
// step, so every collective of the step still pairs up and no peer waits on it. The crew joins the ranks' notes after
// the step: when any rank refused, every rank puts back the host state the step moved and runs the same step once
// more, from the same inputs. The card state needs no undo: a step writes only its own rows at its own positions
// (window rows, compressor tail rows, the compressed blocks and index keys those rows complete), never a row an
// earlier position owns that the step itself reads (the launch rules' tail and ring room), so the rerun writes the
// same places again from the same inputs. Only a second refusal stands; the caller then fails the chats of that step
// alone. Without a refusal nothing changes: one run, no restore, no extra wait.
#pragma once

#include <cstdint>
#include <string>
#include <utility>

namespace banz::core::rerun {

// One rank's refusal of the step it runs: the first reason only, kept until the crew resets it for the next step.
class StepRefusal {
public:
    void note(std::string why) {
        if (refused_) return;
        refused_ = true;
        why_     = std::move(why);
    }
    bool               refused() const noexcept { return refused_; }
    const std::string& why() const noexcept { return why_; }
    void               reset() noexcept {
        refused_ = false;
        why_.clear();
    }

private:
    bool        refused_ = false;
    std::string why_;
};

// What all ranks did with one run of a step.
struct Attempt {
    bool        failed  = false;  // some rank failed for another reason: no rerun, the caller fails as before
    bool        refused = false;  // some rank refused the step's values
    uint32_t    rank    = 0u;     // the first refusing rank (rank order)
    std::string why;              // the failure, else the first refusal's reason
};

// Joins the ranks' results of one run: a failure wins (`failed`, `failure`), then the first refusal in rank order.
// `refusal_of(i)` gives rank i's StepRefusal. Ranks that disagree end in one answer, the same for all of them.
template <class RefusalOf>
Attempt join_ranks(bool failed, const std::string& failure, uint32_t ranks, RefusalOf&& refusal_of) {
    Attempt a;
    if (failed) {
        a.failed = true;
        a.why    = failure;
        return a;
    }
    for (uint32_t i = 0u; i < ranks; ++i) {
        const StepRefusal& r = refusal_of(i);
        if (!r.refused()) continue;
        a.refused = true;
        a.rank    = i;
        a.why     = r.why();
        return a;
    }
    return a;
}

enum class Outcome : uint8_t { kStood, kStoodOnRerun, kRefusedTwice, kFailed };

// Reruns since boot and how many of them were refused again (what /health shows).
struct Counts {
    uint64_t reruns        = 0u;
    uint64_t refused_twice = 0u;
};

// The one line each rerun prints, after the rerun ran.
inline std::string rerun_line(const Attempt& first, const Attempt& second, uint32_t rows, uint32_t ranks) {
    const char* how = second.failed    ? "failed for another reason, the runner stops as before"
                      : second.refused ? "refused again, only the chats of this step fail"
                                       : "stood";
    std::string line = "[STEP_RERUN] a step of " + std::to_string(rows) + " rows was refused by rank " +
                       std::to_string(first.rank) + " (" + first.why + "); ran once more on all " +
                       std::to_string(ranks) + " ranks from the same state: " + how;
    if (second.refused) line += " (rank " + std::to_string(second.rank) + ": " + second.why + ")";
    return line;
}

// Runs a step and, when some rank refused it, once more: `run()` runs it on every rank and returns the joined
// Attempt; `restore(std::string* err) -> bool` puts back on every rank the host state the step moved; `log(line)`
// prints the rerun line. `last` gets the Attempt that decided (the failure or the second refusal).
template <class RunFn, class RestoreFn, class LogFn>
Outcome run_with_rerun(RunFn&& run, RestoreFn&& restore, LogFn&& log, uint32_t rows, uint32_t ranks, Counts& counts,
                       Attempt& last) {
    const Attempt first = run();
    last                = first;
    if (first.failed) return Outcome::kFailed;
    if (!first.refused) return Outcome::kStood;
    ++counts.reruns;
    std::string restore_err;
    if (!restore(&restore_err)) {
        last        = Attempt{};
        last.failed = true;
        last.why    = "the state before the refused step could not be put back: " + restore_err;
        log(rerun_line(first, last, rows, ranks));
        return Outcome::kFailed;
    }
    const Attempt second = run();
    last                 = second;
    log(rerun_line(first, second, rows, ranks));
    if (second.failed) return Outcome::kFailed;
    if (!second.refused) return Outcome::kStoodOnRerun;
    ++counts.refused_twice;
    return Outcome::kRefusedTwice;
}

}  // namespace banz::core::rerun
