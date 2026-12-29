// MmeAttnCache::BuildThreadPool on the core WorkerPool (BANZ_CORE_WORKER_POOL=1, merge map row 1, lane L1): the pool
// hands every job to banz::core::WorkerPool and starts no threads of its own; a throwing share is rethrown after the
// whole job (the old run() returned without its wait); every chunk once over many short jobs; unset, the old pool runs.
// Usage: test_dsv41_build_pool_core on|off [runs]
#include "banz/core/attention/mme_attn.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using Pool = banz::core::attention::MmeAttnCache::BuildThreadPool;
constexpr uint32_t kWorkers = banz::core::attention::MmeAttnCache::kMaxBuildWorkers - 1u;
constexpr uint32_t kChunks  = 64u;

int g_checks = 0;
int g_fails  = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_fails;
        std::printf("[FAIL] %s\n", what.c_str());
    }
}

bool one_run(Pool& pool, uint32_t threads) {
    std::vector<std::atomic<uint32_t>> hit(kChunks);
    for (auto& h : hit) h.store(0u);
    pool.run(threads, kChunks, [&](uint32_t, uint32_t b, uint32_t e) {
        for (uint32_t c = b; c < e; ++c) hit[c].fetch_add(1u);
    });
    for (auto& h : hit) {
        if (h.load() != 1u) return false;
    }
    return true;
}

void check_throw_waits(Pool& pool) {
    std::atomic<uint32_t> finished{0u};
    uint32_t              seen = 0u;
    bool                  caught = false;
    try {
        pool.run(4u, kChunks, [&](uint32_t t, uint32_t, uint32_t) {
            if (t == 0u) throw std::runtime_error("planted");
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            finished.fetch_add(1u);
        });
    } catch (const std::runtime_error&) {
        caught = true;
        seen   = finished.load();
    }
    check(caught && seen == 3u, "a throwing share is rethrown after the 3 other shares (" + std::to_string(seen) + ")");
}

}  // namespace

int main(int argc, char** argv) {
    const bool     on   = argc > 1 && std::strcmp(argv[1], "on") == 0;
    const uint64_t runs = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 200000u;
    if (on) ::setenv("BANZ_CORE_WORKER_POOL", "1", 1);
    else ::unsetenv("BANZ_CORE_WORKER_POOL");
    Pool pool(kWorkers);
    check(on == (pool.core != nullptr), on ? "on: the core pool serves the jobs" : "off: no core pool");
    check(pool.workers.size() == (on ? 0u : kWorkers), "own threads: none when on, every one when off");
    if (on) check_throw_waits(pool);
    bool ok = true;
    const uint32_t threads[5] = {2u, 3u, 4u, 5u, 8u};
    for (uint64_t r = 0u; r < runs && ok; ++r) ok = one_run(pool, threads[r % 5u]);
    check(ok, "every chunk once in " + std::to_string(runs) + " jobs of 2 to 5 and 8 threads");
    std::printf("test_dsv41_build_pool_core %s: %d checks, %d failures\n", on ? "on" : "off", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
