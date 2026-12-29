// Core Watchdog (engine/include/banz/core/watchdog.hpp): a wait past its deadline with no progress is a stall, ready()
// is false while a stall is open, each stall is reported once, progress or close clears it; the monitor thread finds a
// planted stuck wait on its own; a WorkerPool wait on a share that does not finish is reported as "worker_pool.run".
#include "banz/core/watchdog.hpp"
#include "banz/core/worker_pool.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

using banz::core::StallReport;
using banz::core::WaitTicket;
using banz::core::Watchdog;
using banz::core::WatchdogConfig;
using namespace std::chrono_literals;

int g_checks = 0;
int g_fails  = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_fails;
        std::printf("[FAIL] %s\n", what.c_str());
    }
}

// Polls `pred` for up to `limit`.
template <typename Pred>
bool eventually(Pred pred, std::chrono::milliseconds limit) {
    const auto end = std::chrono::steady_clock::now() + limit;
    while (std::chrono::steady_clock::now() < end) {
        if (pred()) return true;
        std::this_thread::sleep_for(2ms);
    }
    return pred();
}

void check_scan_rules() {
    Watchdog                 wd;
    std::vector<StallReport> seen;
    wd.on_stall([&](const StallReport& r) { seen.push_back(r); });
    const auto     t0 = Watchdog::Clock::now();
    const uint64_t t  = wd.open("crew.step", 30ms);
    check(wd.scan(t0 + 10ms) == 0u && wd.ready(), "a wait inside its deadline is no stall");
    check(wd.scan(t0 + 1000ms) == 1u && !wd.ready(), "a wait past its deadline is a stall, ready() false");
    check(seen.size() == 1u && seen[0].what == "crew.step" && seen[0].deadline == 30ms, "the stall is reported by name");
    check(wd.scan(t0 + 2000ms) == 0u && seen.size() == 1u && wd.stalls_total() == 1u, "a stall is reported once");
    check(wd.stalled().size() == 1u && wd.stalled()[0].ticket == t, "stalled() lists the open stall");
    wd.progress(t);
    check(wd.ready() && wd.stalled().empty(), "progress clears the stall");
    check(wd.scan(Watchdog::Clock::now() + 1000ms) == 1u && !wd.ready() && wd.stalls_total() == 2u,
          "no more progress: a second stall");
    wd.close(t);
    check(wd.ready() && wd.open_waits() == 0u, "close clears it and drops the wait");
    wd.close(t);
    wd.progress(t);
    check(wd.ready(), "close and progress of a closed ticket do nothing");
}

void check_two_waits() {
    Watchdog       wd;
    const auto     t0 = Watchdog::Clock::now();
    const uint64_t a  = wd.open("a", 10ms);
    const uint64_t b  = wd.open("b", 10000ms);
    check(wd.scan(t0 + 100ms) == 1u && !wd.ready(), "only the overdue one of two waits stalls");
    wd.close(b);
    check(!wd.ready(), "closing the healthy wait keeps ready() false");
    wd.close(a);
    check(wd.ready(), "closing the stalled wait makes it true again");
}

// A thread stuck in a wait that never ends: the monitor thread flags it without any scan() call, and the stall
// clears once the thread is let go.
void check_monitor_finds_stuck_wait(bool dump_stacks) {
    WatchdogConfig cfg;
    cfg.poll        = 5ms;
    cfg.dump_stacks = dump_stacks;
    Watchdog                wd(cfg);
    std::atomic<int>        reports{0};
    wd.on_stall([&](const StallReport&) { reports.fetch_add(1); });
    wd.start();
    std::mutex              mu;
    std::condition_variable cv;
    bool                    go = false;
    std::thread             stuck([&] {
        WaitTicket                   w(&wd, "planted.stuck", 20ms);
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] { return go; });
    });
    const std::string tag = dump_stacks ? " (stack dump on)" : "";
    check(eventually([&] { return !wd.ready(); }, 2000ms), "the monitor flags the stuck wait" + tag);
    // ready() turns false before the report runs (the stack dump comes first): wait for it, then ten more polls.
    check(eventually([&] { return reports.load() >= 1; }, 2000ms), "the stuck wait is reported" + tag);
    std::this_thread::sleep_for(50ms);
    check(reports.load() == 1, "one report for the stuck wait" + tag);
    {
        const std::lock_guard<std::mutex> lk(mu);
        go = true;
    }
    cv.notify_all();
    stuck.join();
    check(wd.ready(), "the stall clears when the wait ends" + tag);
    wd.stop();
    wd.stop();
}

// The caller's share waits until a worker holds the other share, which then runs 300 ms: the caller's wait for the
// share in flight passes its 30 ms deadline, so the watchdog reports worker_pool.run while it lasts.
void check_pool_wait() {
    WatchdogConfig cfg;
    cfg.poll = 5ms;
    Watchdog                  wd(cfg);
    std::atomic<bool>         flagged{false};
    std::mutex                name_mu;
    std::string               name;
    wd.on_stall([&](const StallReport& r) {
        const std::lock_guard<std::mutex> lk(name_mu);
        name = r.what;
        flagged.store(true);
    });
    wd.start();
    banz::core::WorkerPool pool(3u);
    pool.set_watchdog(&wd, 30u);
    const auto           caller = std::this_thread::get_id();
    std::atomic<bool>    worker_in{false};
    pool.run(2u, 2u, [&](uint32_t, uint32_t, uint32_t) {
        if (std::this_thread::get_id() == caller) {
            (void)eventually([&] { return worker_in.load(); }, 2000ms);
            return;
        }
        worker_in.store(true);
        std::this_thread::sleep_for(300ms);
    });
    {
        const std::lock_guard<std::mutex> lk(name_mu);
        check(flagged.load() && name == "worker_pool.run", "a pool wait past its deadline is reported (" + name + ")");
    }
    check(wd.ready() && wd.open_waits() == 0u, "after the job the pool's wait is closed and ready() is true");
    wd.stop();
}

}  // namespace

int main() {
    check_scan_rules();
    check_two_waits();
    check_monitor_finds_stuck_wait(false);
    check_monitor_finds_stuck_wait(true);
    check_pool_wait();
    std::printf("test_core_watchdog: %d checks, %d failures\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
