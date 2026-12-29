// Card waits that sleep (core, BANZ_WAIT_NAP, off by default): the settings, the plan of a nap (never past the
// shortest recent run of the launch's shape minus the guard, nothing before kLearn spun runs, a late wake forgets the
// shape), the real wake cost of one nap on this host (printed: how late a nap wakes and the thread CPU it costs), and
// the hook points in the card wait. No card is touched.
#include "banz/core/wait_nap.hpp"

#include <time.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

namespace wn = banz::core::wait_nap;

int g_checks = 0;
int g_fails  = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_fails;
        std::printf("FAIL: %s\n", what.c_str());
    }
}

constexpr int64_t kUs = 1000;
constexpr int64_t kMs = 1000 * kUs;

void test_settings() {
    const wn::Settings off = wn::settings_from(nullptr, nullptr, nullptr);
    check(!off.on && off.guard_us == wn::kGuardUsDefault && off.min_us == wn::kMinUsDefault, "unset: off, defaults");
    check(!wn::settings_from("0", nullptr, nullptr).on, "0 is off");
    check(!wn::settings_from("11", nullptr, nullptr).on, "11 is off");
    check(!wn::settings_from("", nullptr, nullptr).on, "empty is off");
    const wn::Settings s = wn::settings_from("1", "350", "500");
    check(s.on && s.guard_us == 350u && s.min_us == 500u, "1 is on with its guard and floor");
    check(wn::settings_from("1", "abc", "-4").guard_us == wn::kGuardUsDefault, "bad guard keeps the default");
    check(wn::settings_from("1", "abc", "-4").min_us == wn::kMinUsDefault, "bad floor keeps the default");
    check(wn::settings_from("1", "100001", nullptr).guard_us == wn::kGuardUsDefault, "a guard over the cap is refused");
    check(std::getenv("BANZ_WAIT_NAP") != nullptr || !wn::on(), "the process default is off");
}

// `runs` spun runs of `run_ns` each on targets from `first`, all of `shape`.
uint64_t learn(wn::Book& b, uint64_t first, uint64_t shape, int64_t run_ns, uint32_t runs) {
    int64_t t = 10 * kMs;
    for (uint32_t i = 0; i < runs; ++i) {
        b.note_submit(first + i, shape, t);
        b.note_spun_done(first + i, t + run_ns);
        t += 2 * run_ns;
    }
    return first + runs;
}

void test_plan() {
    const wn::Settings s     = wn::settings_from("1", nullptr, nullptr);
    const uint64_t     shape = wn::shape_of(4096u, 0u);
    wn::Book           b;
    uint64_t           next = learn(b, 1u, shape, 2 * kMs, wn::kLearn - 1u);
    b.note_submit(next, shape, 100 * kMs);
    check(b.wake_at(next, 100 * kMs, s) == 0, "no nap before the shape has kLearn runs");
    next = learn(b, next + 1u, shape, 2 * kMs, 1u);
    check(b.runs_of(shape) == wn::kLearn, "kLearn runs learned");
    b.note_submit(next, shape, 100 * kMs);
    check(b.wake_at(next, 100 * kMs, s) == 100 * kMs + 2 * kMs - 200 * kUs, "wake = submit + shortest run - guard");
    check(b.wake_at(next, 101 * kMs, s) == 100 * kMs + 2 * kMs - 200 * kUs, "a wait that begins later wakes at the same time");
    check(b.wake_at(next, 101 * kMs + 600 * kUs, s) == 0, "a nap under the floor is skipped");
    check(b.wake_at(next + 1u, 100 * kMs, s) == 0, "a target never submitted gets no nap");
    b.note_submit(next + 1u, wn::shape_of(4096u, 1u), 100 * kMs);
    check(b.wake_at(next + 1u, 100 * kMs, s) == 0, "the same bytes with a launch queued ahead is another shape");
    b.note_submit(next + 2u, wn::shape_of(8192u, 0u), 100 * kMs);
    check(b.wake_at(next + 2u, 100 * kMs, s) == 0, "other bytes are another shape");
}

void test_floor_and_cap() {
    const wn::Settings s     = wn::settings_from("1", nullptr, nullptr);
    const uint64_t     shape = wn::shape_of(512u, 0u);
    wn::Book           b;
    uint64_t           next = learn(b, 1u, shape, 3 * kMs, 4u);
    next                    = learn(b, next, shape, 1 * kMs, 1u);
    b.note_submit(next, shape, 200 * kMs);
    check(b.wake_at(next, 200 * kMs, s) == 200 * kMs + kMs - 200 * kUs, "the shortest recent run sets the wake");
    next = learn(b, next + 1u, shape, 3 * kMs, uint32_t(wn::kRuns));
    b.note_submit(next, shape, 300 * kMs);
    check(b.wake_at(next, 300 * kMs, s) == 300 * kMs + 3 * kMs - 200 * kUs, "a short run rolls out after kRuns runs");
    const uint64_t long_shape = wn::shape_of(1024u, 0u);
    next                      = learn(b, next + 1u, long_shape, 900 * kMs, wn::kLearn);
    b.note_submit(next, long_shape, 400 * kMs);
    check(b.wake_at(next, 400 * kMs, s) == 400 * kMs + wn::kNapCapUs * kUs, "one nap is at most kNapCapUs");
}

void test_late_and_unseen() {
    const wn::Settings s     = wn::settings_from("1", nullptr, nullptr);
    const uint64_t     shape = wn::shape_of(2048u, 0u);
    wn::Book           b;
    const uint64_t     next = learn(b, 1u, shape, 2 * kMs, wn::kLearn);
    const uint64_t     late0 = wn::counters().late.load();
    b.note_submit(next, shape, 50 * kMs);
    check(b.wake_at(next, 50 * kMs, s) != 0, "a learned shape naps");
    b.note_late(next);
    check(wn::counters().late.load() == late0 + 1u, "a late wake is counted");
    check(b.runs_of(shape) == 0u, "a late wake forgets the shape");
    b.note_submit(next + 1u, shape, 60 * kMs);
    check(b.wake_at(next + 1u, 60 * kMs, s) == 0, "after a late wake the shape learns again before it naps");
    b.note_spun_done(next + 7u, 70 * kMs);
    check(b.runs_of(shape) == 0u, "a run of a target never submitted does not count");
    b.note_submit(next + 2u, shape, 80 * kMs);
    b.note_spun_done(next + 2u, 79 * kMs);
    check(b.runs_of(shape) == 0u, "a run that ends before its submit does not count");
}

// The real cost of one nap here: how late it wakes after its planned time, and the CPU the thread spends on it.
int64_t thread_cpu_ns() {
    timespec ts{};
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
    return int64_t(ts.tv_sec) * 1000000000 + ts.tv_nsec;
}

void test_wake_cost() {
    constexpr int        kNaps = 2000;
    std::vector<int64_t> late, cpu;
    const uint64_t       naps0 = wn::counters().naps.load();
    for (int i = 0; i < kNaps; ++i) {
        const int64_t wake = wn::now_ns() + 500 * kUs;
        const int64_t c0   = thread_cpu_ns();
        wn::nap_until(wake, 99u);
        const int64_t woke = wn::now_ns();
        cpu.push_back(thread_cpu_ns() - c0);
        late.push_back(woke - wake);
    }
    std::sort(late.begin(), late.end());
    std::sort(cpu.begin(), cpu.end());
    const auto at = [](const std::vector<int64_t>& v, double q) { return double(v[size_t(q * double(v.size() - 1u))]) / 1000.0; };
    std::printf("wake cost of a 500 us nap (%d naps): late p50 %.1f us, p99 %.1f us, max %.1f us; thread cpu p50 %.1f us, "
                "p99 %.1f us\n", kNaps, at(late, 0.5), at(late, 0.99), at(late, 1.0), at(cpu, 0.5), at(cpu, 0.99));
    check(late.front() >= 0, "a nap never wakes before its time");
    check(at(late, 0.5) < double(wn::kGuardUsDefault), "the median late wake is under the default guard");
    check(wn::counters().naps.load() == naps0 + kNaps, "every nap is counted");
}

std::string source(const char* rel) {
    std::ifstream     f(std::string(BANZ_SOURCE_DIR) + "/" + rel);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

void test_hook_point() {
    const std::string scal = source("engine/src/hw_direct_scal.cpp");
    check(scal.find("const bool napped = nap_before_wait(ctx, target);") != std::string::npos,
          "the card wait naps before its spin");
    check(scal.find("note_nap_done(ctx, target, napped, spins);") != std::string::npos,
          "the card wait books the run when it sees the launch done");
    check(scal.find("ctx.nap.note_submit(ctx.cg_target,") != std::string::npos, "the submit books its time and shape");
    check(scal.find("if (!banz::core::wait_nap::on() || !banz::core::wait_nap::g_arm_live.load(std::memory_order_relaxed)) return false;") !=
              std::string::npos,
          "off (or an arm without B): the nap hook returns at once");
    const std::string hdr = source("engine/include/banz/hw_direct_scal.hpp");
    check(hdr.find("banz::core::wait_nap::Book nap;") != std::string::npos, "every card stream has a book");
}

}  // namespace

int main() {
    test_settings();
    test_plan();
    test_floor_and_cap();
    test_late_and_unseen();
    test_wake_cost();
    test_hook_point();
    std::printf("SUMMARY: %d checks, %d failed\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
