// The memory of the matrix jobs an engine may still be running (core, any model), kept as four flat rows of numbers, so
// that the question "may the next job start beside them?" reads a few lines and not every running job's record.
//
// The rule: yes only when at least one and at most kMost jobs run, every one of them and the next job tell their ranges
// (at least one write, at most four of each), and no write of one side meets a read or a write of the other.
#pragma once

#include <array>
#include <cstdint>

namespace banz::core::chain {

class InflightRanges {
public:
    static constexpr uint32_t kMost   = 8u;  // jobs
    static constexpr uint32_t kRanges = 4u;  // reads, and writes, a job tells at most

    template <class Range>
    struct JobOf {
        const Range* reads;
        const Range* writes;
        uint8_t      n_reads;
        uint8_t      n_writes;
        bool         valid;
        bool told() const noexcept { return valid && n_writes != 0u && n_writes <= kRanges && n_reads <= kRanges; }
    };
    template <class Range>
    JobOf(const Range*, const Range*, uint8_t, uint8_t, bool) -> JobOf<Range>;

    bool empty() const noexcept { return jobs_ == 0u; }
    void clear() noexcept { jobs_ = writes_.n = reads_.n = 0u, untold_ = false; }

    template <class Job>
    void add(const Job& j) noexcept {
        ++jobs_;
        if (jobs_ > kMost || !j.told()) {
            untold_ = true;
            return;
        }
        for (uint8_t i = 0u; i < j.n_writes; ++i) writes_.add(j.writes[i].lo, j.writes[i].hi);
        for (uint8_t i = 0u; i < j.n_reads; ++i) reads_.add(j.reads[i].lo, j.reads[i].hi);
    }

    // Whether `j` may start while every job added since the last clear() still runs.
    template <class Job>
    bool free_of(const Job& j) const noexcept {
        if (jobs_ == 0u || untold_ || !j.told()) return false;
        bool met = false;
        for (uint8_t i = 0u; i < j.n_reads; ++i) met |= writes_.meets(j.reads[i].lo, j.reads[i].hi);
        for (uint8_t i = 0u; i < j.n_writes; ++i) {
            met |= writes_.meets(j.writes[i].lo, j.writes[i].hi) || reads_.meets(j.writes[i].lo, j.writes[i].hi);
        }
        return !met;
    }

private:
    struct Rows {
        alignas(64) std::array<uint64_t, kMost * kRanges> lo;
        alignas(64) std::array<uint64_t, kMost * kRanges> hi;
        uint32_t n = 0u;

        void add(uint64_t l, uint64_t h) noexcept { lo[n] = l, hi[n] = h, ++n; }
        bool meets(uint64_t l, uint64_t h) const noexcept {
            uint64_t met = 0u;
            for (uint32_t i = 0u; i < n; ++i) met |= uint64_t(lo[i] < h) & uint64_t(l < hi[i]);
            return met != 0u;
        }
    };

    Rows     writes_, reads_;
    uint32_t jobs_   = 0u;
    bool     untold_ = false;
};

}  // namespace banz::core::chain
