// MmeAttnCache::BuildThreadPool: every published share is claimed, even when a worker still awake from the job
// before claims a share without waiting (live ds3b hang 12-22 23:17, one rank waiting in run() on cv_done).
// Modes: stress (default): many short uneven runs with fewer threads than the pool, a watchdog fails a run that
// does not finish; bench: mean cost of one run for 2, 3, 4, 8 and 16 threads.
#include "banz/core/attention/mme_attn.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

namespace {

using Pool = banz::core::attention::MmeAttnCache::BuildThreadPool;
using Clock = std::chrono::steady_clock;
constexpr uint32_t kWorkers = banz::core::attention::MmeAttnCache::kMaxBuildWorkers - 1u;
constexpr uint32_t kChunks = 64u;
constexpr uint32_t kStressThreads[5] = {2u, 3u, 4u, 5u, 8u};

std::atomic<uint64_t> g_runs_done{0u};

// Short uneven work: share t spins for a length that depends on t and the run number.
void spin(uint32_t t, uint64_t run) {
    const uint32_t n = static_cast<uint32_t>(((t * 7u) + run) % 5u) * 40u;
    for (uint32_t i = 0u; i < n; ++i) {
        __asm__ __volatile__("" ::: "memory");  // keeps the empty loop
    }
}

// One pool run; returns false if a chunk was missed or done twice.
bool one_run(Pool& pool, uint32_t threads, uint64_t run) {
    std::vector<std::atomic<uint32_t>> hit(kChunks);
    for (auto& h : hit) h.store(0u, std::memory_order_relaxed);
    pool.run(threads, kChunks, [&](uint32_t t, uint32_t b, uint32_t e) {
        spin(t, run);
        for (uint32_t c = b; c < e; ++c) hit[c].fetch_add(1u, std::memory_order_relaxed);
    });
    for (auto& h : hit) {
        if (h.load(std::memory_order_relaxed) != 1u) return false;
    }
    return true;
}

// The task given to run() on the calling thread covers [0, nqc / eff_thr) only; the workers cover the rest.
void stress_loop(uint64_t runs, std::atomic<int>* verdict) {
    Pool pool(kWorkers);
    for (uint64_t r = 0u; r < runs; ++r) {
        const uint32_t threads = kStressThreads[r % 5u];  // need_workers 1..4 and 7 (shard mode), pool 15
        if (!one_run(pool, threads, r)) {
            std::printf("FAIL run %llu threads %u: a chunk was missed or done twice\n",
                        static_cast<unsigned long long>(r), threads);
            verdict->store(2);
            return;
        }
        g_runs_done.store(r + 1u, std::memory_order_release);
    }
    verdict->store(1);
}

// Watchdog: no finished run for 5 s while the loop is busy means a share nobody claims.
int stress(uint64_t runs) {
    std::atomic<int> verdict{0};
    std::thread loop(stress_loop, runs, &verdict);
    uint64_t last = 0u;
    auto last_t = Clock::now();
    while (verdict.load() == 0) {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        const uint64_t now_runs = g_runs_done.load(std::memory_order_acquire);
        if (now_runs != last) {
            last = now_runs;
            last_t = Clock::now();
        } else if (Clock::now() - last_t > std::chrono::seconds(5)) {
            std::printf("FAIL stress: run %llu never finished (hang: a published share stays unclaimed)\n",
                        static_cast<unsigned long long>(now_runs));
            std::fflush(stdout);
            std::_Exit(1);
        }
    }
    loop.join();
    if (verdict.load() != 1) return 1;
    std::printf("PASS stress: %llu runs, %u workers, 2 to 5 and 8 threads, every chunk once\n",
                static_cast<unsigned long long>(runs), kWorkers);
    return 0;
}

// Mean wall time of one run with empty shares, after a warm up of a tenth of the runs.
int bench(uint64_t runs) {
    Pool pool(kWorkers);
    const uint32_t sizes[] = {2u, 3u, 4u, 8u, 16u};
    const uint64_t kRuns = runs;
    std::atomic<uint32_t> sink{0u};
    for (const uint32_t threads : sizes) {
        auto task = [&](uint32_t, uint32_t b, uint32_t e) { sink.fetch_add(e - b, std::memory_order_relaxed); };
        for (uint64_t r = 0u; r < kRuns / 10u; ++r) pool.run(threads, kChunks, task);
        const auto t0 = Clock::now();
        for (uint64_t r = 0u; r < kRuns; ++r) pool.run(threads, kChunks, task);
        const double us = std::chrono::duration<double, std::micro>(Clock::now() - t0).count() / kRuns;
        std::printf("BENCH threads %u: %.3f us a run\n", threads, us);
    }
    return sink.load() == 0u ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "bench") == 0) return bench(argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 200000u);
    const uint64_t runs = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 2000000u;
    return stress(runs);
}
