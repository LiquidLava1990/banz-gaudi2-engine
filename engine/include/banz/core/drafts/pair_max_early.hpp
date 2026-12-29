// Early pair bound (common core): the wide walk's PairMax (wide_walk.hpp) built on its own thread while the cards
// load, so the ready path only joins it. Same tables, same build function, so the same floats as the blocking build
// at the drafter's start (the bound of each token does not depend on how the tokens are split over threads).
//   Switch BANZ_CORE_PAIR_BOUND_EARLY: "1" starts the build before the cards open; unset or any other text keeps the
//   blocking build (today's order). The caller prints one line when the early build is started.
#pragma once

#include "banz/core/drafts/wide_walk.hpp"

#include <thread>

namespace banz::core::drafts {

// The switch from its text ("1" only); pair_bound_early_on reads BANZ_CORE_PAIR_BOUND_EARLY.
bool pair_bound_early_from(const char* raw) noexcept;
bool pair_bound_early_on() noexcept;

class PairMaxEarly {
public:
    PairMaxEarly() = default;
    PairMaxEarly(const PairMaxEarly&)            = delete;
    PairMaxEarly& operator=(const PairMaxEarly&) = delete;
    ~PairMaxEarly();  // joins a build that was started and not taken

    // Starts PairMax::build(t, threads) on its own thread. The memory behind t.pred and t.succ must stay put until
    // take() or destruction (moving the vectors that own it is fine). False when already started or t is not ready.
    bool start(const banz::spec::PairTables& t, unsigned threads);
    bool started() const noexcept { return started_; }
    // Joins the build. True with `out` holding the bound when it built; false when never started, already taken or
    // the build failed (the caller then builds as before). wait_ms: how long the join waited.
    bool take(PairMax& out, double& wait_ms);

private:
    std::thread worker_;
    PairMax     pm_;
    bool        started_ = false;
    bool        built_   = false;
    bool        taken_   = false;
};

}  // namespace banz::core::drafts
