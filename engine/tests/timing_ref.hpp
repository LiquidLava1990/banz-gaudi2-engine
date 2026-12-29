// Timing checks that hold under machine load: the job under test is timed beside a reference job of the same run,
// in turns, on the calling thread's own CPU clock (time on a core, not wall time). best_interleaved keeps each job's
// best round; median_interleaved keeps the median of the rounds and their spread, for a ratio of the two jobs.
// Host tests only. BANZ_TEST_PLANT_SLOW (build define, default 1) repeats the job under test that many times a
// call, so a build with it set proves the checks catch a slower job.
#pragma once

#include <algorithm>
#include <limits>
#include <time.h>
#include <vector>

#ifndef BANZ_TEST_PLANT_SLOW
#define BANZ_TEST_PLANT_SLOW 1
#endif

namespace banz_test {

// Best microseconds of thread CPU time a call of the job under test (`test_us`) and of the reference (`ref_us`).
struct TimedPair {
    double test_us = std::numeric_limits<double>::infinity();
    double ref_us  = std::numeric_limits<double>::infinity();
};

inline double thread_cpu_us() {
    timespec ts{};
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
    return static_cast<double>(ts.tv_sec) * 1e6 + static_cast<double>(ts.tv_nsec) * 1e-3;
}

// Thread CPU microseconds a call of `fn`, averaged over `calls` calls in a row.
template <class Fn>
double cpu_us_per_call(int calls, Fn& fn) {
    const double t0 = thread_cpu_us();
    for (int i = 0; i < calls; ++i) fn();
    return (thread_cpu_us() - t0) / static_cast<double>(calls);
}

// The job under test as timed: run BANZ_TEST_PLANT_SLOW times (once in every normal build).
template <class Fn>
void planted(Fn& fn) {
    for (int k = 0; k < BANZ_TEST_PLANT_SLOW; ++k) fn();
}

// `rounds` rounds, each one batch of the job under test then one of the reference; best batch of each.
template <class Test, class Ref>
TimedPair best_interleaved(int rounds, int test_calls, Test&& test, int ref_calls, Ref&& ref) {
    TimedPair best;
    auto      timed_test = [&test]() { planted(test); };
    for (int r = 0; r < rounds; ++r) {
        best.test_us = std::min(best.test_us, cpu_us_per_call(test_calls, timed_test));
        best.ref_us  = std::min(best.ref_us, cpu_us_per_call(ref_calls, ref));
    }
    return best;
}

// Median, lowest and highest of one figure over the rounds.
struct Spread {
    double median = 0.0;
    double low    = 0.0;
    double high   = 0.0;
};

inline Spread spread_of(std::vector<double> v) {
    if (v.empty()) return {};
    std::sort(v.begin(), v.end());
    const size_t half = v.size() / 2u;
    return {v.size() % 2u == 1u ? v[half] : 0.5 * (v[half - 1u] + v[half]), v.front(), v.back()};
}

// The rounds' microseconds a call of both jobs, and their ratio (reference over job under test) round by round.
struct TimedSpread {
    Spread test_us, ref_us, ratio;
    double ratio_of_medians() const { return ref_us.median / test_us.median; }
};

// As best_interleaved, but every round counts.
template <class Test, class Ref>
TimedSpread median_interleaved(int rounds, int test_calls, Test&& test, int ref_calls, Ref&& ref) {
    std::vector<double> a, b, q;
    auto                timed_test = [&test]() { planted(test); };
    for (int r = 0; r < rounds; ++r) {
        a.push_back(cpu_us_per_call(test_calls, timed_test));
        b.push_back(cpu_us_per_call(ref_calls, ref));
        q.push_back(b.back() / a.back());
    }
    return {spread_of(a), spread_of(b), spread_of(q)};
}

}  // namespace banz_test
