// Rank threads on free physical cores (core, BANZ_RANK_PLACE, off by default): cpu lists, /proc/stat ticks and busy
// percent, physical cores from sibling lists, the choice (an unplaced rank takes the coolest free core, a rank whose
// sibling stayed hot kHotReads reads moves to a cool core, never two ranks on one core, no cool core = stay), the hot
// count, a real pin of this test's own thread inside its own cpu set, and the hook points in the four card runner.
// With the argument "helpers" (its own process, the switch on): threads a pinned rank makes run on the whole own set.
#include "banz/core/rank_place.hpp"
#include "banz/core/worker_pool.hpp"

#include <pthread.h>
#include <sched.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <future>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

namespace rp = banz::core::rank_place;

int g_checks = 0;
int g_fails  = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_fails;
        std::printf("FAIL: %s\n", what.c_str());
    }
}

void test_switch() {
    check(!rp::on_from(nullptr) && !rp::on_from("") && !rp::on_from("0") && !rp::on_from("10"), "unset, empty, 0, 10: off");
    check(rp::on_from("1"), "1: on");
    check(std::getenv("BANZ_RANK_PLACE") != nullptr || !rp::on(), "the process default is off");
}

void test_cpu_list() {
    check(rp::parse_cpu_list("0-3,8,10-11\n") == std::vector<int>{0, 1, 2, 3, 8, 10, 11}, "ranges and singles");
    check(rp::parse_cpu_list("5,72") == std::vector<int>{5, 72}, "a sibling pair");
    check(rp::parse_cpu_list("3-1").empty(), "a backwards range is refused");
    check(rp::parse_cpu_list("2,x,4") == std::vector<int>{2}, "a bad part ends the list");
    check(rp::parse_cpu_list("").empty(), "empty");
}

void test_proc_stat() {
    const std::string a = "cpu  9 9 9 9 9 0 0 0 0 0\ncpu0 100 0 50 800 50 0 0 0 0 0\ncpu1 10 0 0 990 0 0 0 0 0 0\nintr 5\n";
    const std::string b = "cpu  9 9 9 9 9 0 0 0 0 0\ncpu0 160 0 70 820 50 0 0 0 0 0\ncpu1 10 0 0 1090 0 0 0 0 0 0\n";
    const auto        ta = rp::parse_proc_stat(a);
    check(ta.size() == 2u && ta.count(0) == 1u && ta.count(1) == 1u, "per cpu lines only (the total line skipped)");
    check(ta.at(0).total == 1000u && ta.at(0).busy == 150u, "busy is total minus idle and iowait");
    const auto pct = rp::busy_pct(ta, rp::parse_proc_stat(b));
    check(pct.at(0) == 80u, "cpu0: 80 of 100 ticks busy");
    check(pct.at(1) == 0u, "cpu1: idle");
    check(rp::busy_pct({}, rp::parse_proc_stat(b)).at(0) == 0u, "no earlier read: 0");
}

// A two socket host like the server: cpu n and n + 72 share a core.
std::vector<int> fake_siblings(int cpu) { return cpu < 72 ? std::vector<int>{cpu, cpu + 72} : std::vector<int>{cpu - 72, cpu}; }

rp::View view_of(const std::vector<int>& allowed, std::vector<int> ranks) {
    rp::View v;
    v.cores    = rp::cores_of(allowed, fake_siblings);
    v.rank_cpu = std::move(ranks);
    v.hot_reads.assign(v.rank_cpu.size(), 0u);
    return v;
}

void test_cores() {
    const auto cores = rp::cores_of(std::vector<int>{48, 49, 50, 120, 121, 122}, fake_siblings);
    check(cores.size() == 3u && cores[0] == std::vector<int>{48, 120} && cores[2] == std::vector<int>{50, 122},
          "three cores of two threads");
    const auto half = rp::cores_of(std::vector<int>{48, 49, 121}, fake_siblings);
    check(half.size() == 2u && half[0] == std::vector<int>{48} && half[1] == std::vector<int>{49, 121},
          "a thread outside the set is not part of the core");
}

bool distinct_cores(const rp::View& v, const std::vector<int>& cpus) {
    std::set<int> seen;
    for (int c : cpus) {
        if (c >= 0 && !seen.insert(rp::core_index(v, c)).second) return false;
    }
    return true;
}

void test_first_place() {
    rp::View v = view_of({48, 49, 50, 51, 120, 121, 122, 123}, {-1, -1, -1});
    v.busy     = {{48, 90}, {120, 5}, {49, 0}, {121, 0}, {50, 20}, {122, 0}, {51, 1}, {123, 2}};
    const auto to = rp::choose(v);
    check(to[0] == 49 && to[1] == 51 && to[2] == 50, "unplaced ranks take the coolest free cores in turn");
    check(distinct_cores(v, to), "no two ranks on one core");
    rp::View small = view_of({48, 120}, {-1, -1});
    const auto two = rp::choose(small);
    check(two[0] == 48 && two[1] == -1, "one core for two ranks: the second stays unpinned");
}

void test_move() {
    rp::View v = view_of({48, 49, 50, 120, 121, 122}, {48, 49});
    v.busy     = {{48, 98}, {120, 95}, {49, 98}, {121, 0}, {50, 3}, {122, 4}};
    rp::count_hot(v);
    check(v.hot_reads[0] == 1u && v.hot_reads[1] == 0u, "rank 0's sibling hot once, rank 1's not");
    check(rp::choose(v)[0] == -1, "one hot read: stays");
    rp::count_hot(v);
    const auto to = rp::choose(v);
    check(to[0] == 50 && to[1] == -1, "two hot reads: rank 0 moves to the cool free core");
    v.busy[50] = 40;
    check(rp::choose(v)[0] == -1, "no cool free core: stays");
    v.busy[120] = 10;
    rp::count_hot(v);
    check(v.hot_reads[0] == 0u, "the sibling cooled: the count starts again");
    rp::View two = view_of({48, 49, 50, 120, 121, 122}, {48, 49});
    two.busy      = {{48, 98}, {120, 95}, {49, 98}, {121, 90}, {50, 0}, {122, 0}};
    rp::count_hot(two);
    rp::count_hot(two);
    const auto both = rp::choose(two);
    check(both[0] == 50 && both[1] == -1, "two hot ranks, one cool core: only the first moves");
    check(distinct_cores(two, {50, 49}), "the moved ranks still own one core each");
}

void test_real_pin() {
    const std::vector<int> own = rp::own_cpus();
    check(!own.empty(), "the own cpu set reads");
    if (own.empty()) return;
    cpu_set_t before;
    CPU_ZERO(&before);
    pthread_getaffinity_np(pthread_self(), sizeof(before), &before);
    const int target = own.back();
    check(rp::pin(pthread_self(), target), "pin the own thread to a cpu of the own set");
    cpu_set_t now;
    CPU_ZERO(&now);
    pthread_getaffinity_np(pthread_self(), sizeof(now), &now);
    check(CPU_COUNT(&now) == 1 && CPU_ISSET(target, &now), "the own thread runs on that cpu only");
    pthread_setaffinity_np(pthread_self(), sizeof(before), &before);
    check(!rp::sibling_list(own.front()).empty(), "the sibling list of an own cpu reads");
    rp::Placer off;
    off.start(4u);
    off.enroll(0u);
    check(off.rank_cpus().empty() && off.moves() == 0u, "off: the placer does nothing");
    std::vector<int> child;
    std::thread([&] {
        rp::pin(pthread_self(), target);
        std::thread([&] { child = rp::own_cpus(); }).join();
    }).join();
    check(child == std::vector<int>{target}, "off: a new thread takes its maker's cpus, as without the placer");
}

void test_arm() {
    const rp::Arm last{true, false};
    const rp::Arm off = rp::parse_arm("off\n", last), a = rp::parse_arm("A", last), b = rp::parse_arm("B\r\n", last);
    const rp::Arm both = rp::parse_arm("both", rp::Arm{false, false});
    check(!off.place && !off.nap, "off: neither cure");
    check(a.place && !a.nap, "A: place only");
    check(!b.place && b.nap, "B: nap only");
    check(both.place && both.nap, "both");
    const rp::Arm kept = rp::parse_arm("", last), junk = rp::parse_arm("Both", last);
    check(kept.place && !kept.nap && junk.place && !junk.nap, "empty or unknown text keeps the last arm");
    check(banz::core::wait_nap::g_arm_live.load(), "no arm file: the naps are live");
}

std::string source(const char* rel) {
    std::ifstream     f(std::string(BANZ_SOURCE_DIR) + "/" + rel);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

void test_hook_point() {
    const std::string run = source("engine/include/banz/core/crew/rank_crew.hpp");
    check(source("engine/include/banz/core/session/chat_crew.hpp").find("/*place=*/true}") != std::string::npos, "the runner's crew asks for places");
    check(run.find("if (form_.place) place_.start(form_.ranks);") < run.find("threads_.emplace_back("),
          "the crew starts the placer before its ranks");
    check(run.find("if (form_.place) place_.enroll(r);\n                rank_main_(r);") != std::string::npos,
          "each rank thread enrolls first");
    check(run.find("place_.stop();\n        for (std::thread& t : threads_) t.join();") != std::string::npos,
          "the crew stops the placer before it joins the ranks");
    const std::string scal = source("engine/src/hw_direct_scal.cpp");
    check(scal.find("!banz::core::wait_nap::g_arm_live.load(std::memory_order_relaxed)) return false;") != std::string::npos,
          "a session arm without B holds the naps");
}

// The cpu sets of the workers of a pool made on the calling thread (one share a thread, held until all have arrived).
std::set<std::vector<int>> pool_sets(uint32_t workers) {
    std::set<std::vector<int>> sets;
    std::mutex                 mu;
    std::atomic<uint32_t>      in{0u};
    banz::core::WorkerPool     pool(workers);
    pool.run(workers + 1u, workers + 1u, [&](uint32_t, uint32_t, uint32_t) {
        ++in;
        for (int i = 0; i < 2000 && in.load() < workers + 1u; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        const std::lock_guard<std::mutex> lock(mu);
        sets.insert(rp::own_cpus());
    });
    return sets;
}

size_t default_stack() {
    pthread_attr_t a;
    size_t         bytes = 0u;
    if (pthread_getattr_default_np(&a) != 0) return 0u;
    pthread_attr_getstacksize(&a, &bytes);
    pthread_attr_destroy(&a);
    return bytes;
}

// What a pinned rank thread sees: itself on one cpu, every helper it makes (plain, async, pool, a helper's helper) on
// the whole set the process had.
void check_rank_helpers(rp::Placer& p, const std::vector<int>& own, const std::string& when) {
    std::thread rank([&] {
        p.enroll(0u);
        const std::vector<int> mine = rp::own_cpus();
        check(mine.size() == 1u && mine == p.rank_cpus(), when + ": the rank thread is on its one cpu");
        std::vector<int> child, grand;
        std::thread([&] {
            child = rp::own_cpus();
            std::thread([&] { grand = rp::own_cpus(); }).join();
        }).join();
        check(child == own && grand == own, when + ": a helper and its helper have the whole own set");
        check(std::async(std::launch::async, rp::own_cpus).get() == own, when + ": an async helper has the whole own set");
        check(pool_sets(3u) == std::set<std::vector<int>>{mine, own}, when + ": every pool worker has the whole own set");
        check(rp::own_cpus() == mine, when + ": the rank thread stays on its cpu");
    });
    rank.join();
}

int test_helpers() {
    setenv("BANZ_RANK_PLACE", "1", 1);
    const std::vector<int> own   = rp::own_cpus();
    const size_t           stack = default_stack();
    check(own.size() > 1u, "this test needs two cpus or more");
    rp::Placer p;
    p.start(1u);
    check(default_stack() == stack, "the default stack size of new threads is kept");
    check_rank_helpers(p, own, "placed");
    p.stop();
    std::vector<int> after;
    std::thread([&] {
        rp::pin(pthread_self(), own.back());
        std::thread([&] { after = rp::own_cpus(); }).join();
    }).join();
    check(after == std::vector<int>{own.back()}, "after stop: a new thread takes its maker's cpus again");
    std::printf("SUMMARY: %d checks, %d failed\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]) == "helpers") return test_helpers();
    test_switch();
    test_cpu_list();
    test_proc_stat();
    test_cores();
    test_first_place();
    test_move();
    test_real_pin();
    test_arm();
    test_hook_point();
    std::printf("SUMMARY: %d checks, %d failed\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
