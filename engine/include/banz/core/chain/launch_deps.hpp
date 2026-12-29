// Core step chain: which earlier launches a launch waits for, from the memory each one touches. Read after write, write
// after read and write after write conflict; an unknown footprint conflicts with everything. The step list
// (step_list.hpp) and the planned jobs (planned_job.hpp) both order their launches with it. Header only.
#pragma once

#include <cstdint>
#include <vector>

namespace banz::core::chain {

struct StepListRange {
    uint64_t lo = 0ULL;
    uint64_t hi = 0ULL;  // one past the last byte
};

// What one earlier launch or sum of the chain touched, and the slot bit a later one waits on.
struct LaunchTouch {
    std::vector<StepListRange> reads;
    std::vector<StepListRange> writes;
    bool                       known = false;
    uint32_t                   bit   = 0u;
};

inline bool ranges_overlap(const std::vector<StepListRange>& a, const std::vector<StepListRange>& b) noexcept {
    for (const auto& x : a)
        for (const auto& y : b)
            if (x.lo < y.hi && y.lo < x.hi) return true;
    return false;
}

inline bool launch_conflict(const LaunchTouch& a, const std::vector<StepListRange>& r,
                            const std::vector<StepListRange>& w, bool known) noexcept {
    return !a.known || !known || ranges_overlap(a.writes, r) || ranges_overlap(a.reads, w) ||
           ranges_overlap(a.writes, w);
}

// The slot bits of every launch of `before` that a launch reading `r` and writing `w` conflicts with.
inline uint32_t wait_mask(const std::vector<LaunchTouch>& before, const std::vector<StepListRange>& r,
                          const std::vector<StepListRange>& w, bool known) noexcept {
    uint32_t mask = 0u;
    for (const auto& n : before)
        if (launch_conflict(n, r, w, known)) mask |= n.bit;
    return mask;
}

}  // namespace banz::core::chain
