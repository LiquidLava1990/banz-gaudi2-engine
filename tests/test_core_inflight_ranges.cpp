// CPU unit test: the memory of the matrix jobs still running on an engine (banz/core/chain/inflight_ranges.hpp) answers as
// the pair by pair rule it stands for: a new job may overlap the running ones only when no write of one side meets a read
// or a write of the other, every job tells its ranges, and at most `most` jobs run. 200,000 random questions.
#include "banz/core/chain/inflight_ranges.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

namespace {
struct Range { uint64_t lo = 0u, hi = 0u; };
struct Job {
    std::array<Range, 4> reads{}, writes{};
    uint8_t              n_reads = 0u, n_writes = 0u;
    bool                 valid = false;
};
using Table = banz::core::chain::InflightRanges;
Table::JobOf<Range> view(const Job& j) {
    return {j.reads.data(), j.writes.data(), j.n_reads, j.n_writes, j.valid};
}
bool meets(const Range& a, const Range& b) { return a.lo < b.hi && b.lo < a.hi; }
bool disjoint(const Job& p, const Job& c) {
    if (!p.valid || !c.valid || p.n_writes == 0u || c.n_writes == 0u || p.n_writes > 4u || p.n_reads > 4u ||
        c.n_writes > 4u || c.n_reads > 4u) return false;
    for (int w = 0; w < p.n_writes; ++w) {
        for (int r = 0; r < c.n_reads; ++r) if (meets(p.writes[size_t(w)], c.reads[size_t(r)])) return false;
        for (int x = 0; x < c.n_writes; ++x) if (meets(p.writes[size_t(w)], c.writes[size_t(x)])) return false;
    }
    for (int r = 0; r < p.n_reads; ++r)
        for (int x = 0; x < c.n_writes; ++x) if (meets(p.reads[size_t(r)], c.writes[size_t(x)])) return false;
    return true;
}
Job random_job(std::mt19937& rng) {
    Job j;
    j.valid = rng() % 40u != 0u, j.n_reads = uint8_t(rng() % 4u + (rng() % 90u == 0u ? 2u : 0u)), j.n_writes = uint8_t(rng() % 60u == 0u ? rng() % 6u : 1u);
    const auto range = [&] { const uint64_t at = (0x1001000000000000ULL * (rng() % 2u)) + rng() % 4000u; return Range{at, at + rng() % 60u}; };
    for (auto& r : j.reads) r = range();
    for (auto& w : j.writes) w = range();
    return j;
}
}  // namespace

int main() {
    std::mt19937     rng(3u);
    Table            table;
    std::vector<Job> running;
    int              fails = 0, yes = 0, checks = 0;
    for (int k = 0; k < 200000; ++k) {
        const Job j = random_job(rng);
        bool      want = !running.empty() && running.size() <= Table::kMost;
        for (const Job& p : running) want = want && disjoint(p, j);
        ++checks, yes += want, fails += table.free_of(view(j)) != want;
        if (!want || rng() % 30u == 0u) running.clear(), table.clear();
        running.push_back(j), table.add(view(j));
        fails += table.empty() != running.empty();
    }
    fails += yes < 20000 || yes > 180000;
    std::printf("core_inflight_ranges: %d questions, %d may overlap, %d failures\n", checks, yes, fails);
    return fails == 0 ? 0 : 1;
}
