// The core's rank crew (core/crew/rank_crew.hpp) with made up ranks at 1, 2, 4 and 8 cards, with a thread for every rank
// and with rank 0 on the thread of the orders: order of the work, first failure, abort, refusal, posted orders, end.
#include "banz/core/crew/rank_crew.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace {
namespace cw = banz::core::crew;

int  g_checks = 0, g_fails = 0;
void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) ++g_fails, std::printf("[FAIL] %s\n", what.c_str());
}

struct Job {
    int  id        = 0;
    int  fail_rank = -1;  // this rank fails; the others wait in the made up sum until the abort
    int  refuse    = -1;  // this rank refuses the step
    int  sleep_ms  = 0;
};

// Made up ranks: each writes down the jobs it ran and the thread it ran them on.
struct Rig {
    uint32_t                                        ranks;
    std::atomic<int>                                aborts{0}, ended{0}, closed{0};
    std::vector<std::vector<int>>                   ran;
    std::vector<std::thread::id>                    where;
    std::vector<banz::core::rerun::StepRefusal>     notes;
    std::string                                     open_fail;
    int                                             open_fail_rank = -1;
    std::unique_ptr<cw::RankCrew<Job>>              crew;

    Rig(uint32_t n, bool lead, uint32_t spin, bool stay) : ranks(n), ran(n), where(n), notes(n) {
        cw::RankCrew<Job>::Lead first;
        if (lead) first = [this](const Job& j, std::string& err) { return apply(0u, j, err); };
        crew = std::make_unique<cw::RankCrew<Job>>(cw::CrewForm{n, spin, stay, false}, [this] { ++aborts; }, first);
    }
    ~Rig() { crew->stop(); }

    bool start(std::string* err) {
        return crew->start([this](uint32_t r) {
            const bool ok = int(r) != open_fail_rank;
            crew->serve(r, ok, open_fail, [this, r](const Job& j, std::string& why) { return apply(r, j, why); });
            ++ended;
        }, err);
    }

    bool apply(uint32_t r, const Job& j, std::string& err) {
        if (j.sleep_ms > 0) std::this_thread::sleep_for(std::chrono::milliseconds(j.sleep_ms));
        ran[r].push_back(j.id);
        where[r] = std::this_thread::get_id();
        if (j.refuse == int(r)) notes[r].note("bad value");
        if (j.fail_rank < 0) return true;
        if (j.fail_rank == int(r)) return err = "broke", false;
        while (aborts.load() == 0) std::this_thread::yield();
        return err = "sum aborted", false;
    }
};

std::string form(uint32_t n, bool lead, uint32_t spin) {
    return std::to_string(n) + " ranks, " + (lead ? "lead" : "threads") + ", spin " + std::to_string(spin) + ": ";
}

void test_orders(uint32_t n, bool lead, uint32_t spin) {
    Rig               rig(n, lead, spin, false);
    const std::string at = form(n, lead, spin);
    std::string       err;
    check(rig.start(&err) && err.empty(), at + "starts");
    std::vector<int> want;
    bool             ok = true;
    for (int i = 0; i < 30; ++i) want.push_back(i), ok = ok && rig.crew->run(Job{i}, &err);
    check(ok, at + "every order comes back");
    for (uint32_t r = 0u; r < n; ++r) {
        check(rig.ran[r] == want, at + "rank " + std::to_string(r) + " ran every order once, in order");
        check((rig.where[r] == std::this_thread::get_id()) == (lead && r == 0u), at + "the thread of a rank");
        for (uint32_t o = 0u; o < r; ++o) check(rig.where[o] != rig.where[r], at + "no two ranks share a thread");
    }
    rig.crew->stop();
    check(rig.ended == int(n) - int(lead) && rig.aborts == 0, at + "every thread ended, no abort");
    check(!rig.crew->run(Job{99}, &err) && err == "the crew stopped", at + "an ended crew refuses");
}

void test_failure(uint32_t n, bool lead, bool stay) {
    for (uint32_t bad = 0u; bad < n; ++bad) {
        Rig               rig(n, lead, 50u, stay);
        const std::string at = form(n, lead, 50u) + (stay ? "stay, " : "go, ") + "rank " + std::to_string(bad) + " fails: ";
        std::string       err;
        int               backs = 0;
        rig.crew->on_back([&] { ++backs; });
        check(rig.start(&err) && rig.crew->run(Job{1}, &err), at + "a good order first");
        check(!rig.crew->run(Job{2, int(bad)}, &err) && err == "rank " + std::to_string(bad) + ": broke",
              at + "the cause is told, not the aborted sums: " + err);
        check(rig.aborts == 1 && backs == 1, at + "one abort; nothing follows a failed order");
        err.clear();
        check(!rig.crew->run(Job{3}, &err) && err == "rank " + std::to_string(bad) + ": broke" && !rig.crew->refused(),
              at + "every later order is refused with the first reason");
        check(rig.ran[0].size() == 2u, at + "a refused order reaches no rank");
        if (!stay) {
            const int  threads = int(n) - int(lead);
            const auto until   = std::chrono::steady_clock::now() + std::chrono::seconds(5);
            while (rig.ended != threads && std::chrono::steady_clock::now() < until) std::this_thread::yield();
            check(rig.ended == threads, at + "the failed ranks' threads end by themselves");
            continue;
        }
        rig.aborts = 0;
        rig.crew->forgive();
        check(rig.crew->run(Job{4}, &err) && rig.ran[n - 1u].back() == 4, at + "forgiven, it serves on");
    }
}

void test_opening(uint32_t n) {
    Rig         rig(n, false, 0u, false);
    std::string err;
    rig.open_fail_rank = int(n) - 1, rig.open_fail = "no card";
    check(!rig.start(&err) && err == "rank " + std::to_string(n - 1u) + ": no card", "a card that does not open: " + err);
    check(rig.aborts == 1 && !rig.crew->run(Job{1}, &err), "the crew refuses after it");
}

// all_open: a rank whose card opened hears of the one that did not; none passes before all have opened.
void test_all_open(uint32_t n, bool good) {
    cw::RankCrew<Job>        crew(cw::CrewForm{n, 0u, false, false}, {});
    std::atomic<uint32_t>    opened{0u};
    std::atomic<bool>        early{false};
    std::vector<std::string> errs(n);
    std::string              err;
    const bool ok = crew.start([&](uint32_t r) {
        std::this_thread::sleep_for(std::chrono::milliseconds(3u * r));
        const bool mine = good || r != 0u;
        if (!mine) errs[r] = "busy";
        ++opened;
        const bool all = crew.all_open(r, mine, errs[r]);
        if (all && opened != n) early = true;
        crew.serve(r, all, errs[r], [](const Job&, std::string&) { return true; });
    }, &err);
    crew.stop();
    check(ok == good && !early, "all_open: the crew starts when every card opened, no rank goes on before");
    for (uint32_t r = 1u; r < n && !good; ++r) {
        check(errs[r] == "aborted after open_card failure (rank 0: busy)", "all_open: the reason: " + errs[r]);
    }
}

void test_refusal(uint32_t n, bool lead, bool again_too) {
    Rig         rig(n, lead, 0u, false);
    std::string err;
    int         put_back = 0, backs = 0;
    rig.crew->on_back([&] { ++backs; });
    rig.start(&err);
    const int  who = int(n) - 1;
    const auto put = [&] {
        ++put_back;
        for (auto& note : rig.notes) note.reset();
    };
    const auto note = [&](uint32_t r) -> const banz::core::rerun::StepRefusal& { return rig.notes[r]; };
    const bool ok   = rig.crew->run_step(Job{1, -1, who}, Job{2, -1, again_too ? who : -1}, 6u, note, put, &err);
    check(rig.ran[0] == std::vector<int>{1, 2} && rig.crew->reruns().reruns == 1u, "a refused step runs once more on all");
    check(ok == !again_too && rig.crew->refused() == again_too && put_back == (again_too ? 2 : 1), "it stands or is refused");
    check(!again_too || err == "rank " + std::to_string(who) + ": bad value", "the refusal is told: " + err);
    check(backs == 1 && rig.crew->idle().owns_lock() && rig.crew->step_bad() == again_too, "the rerun is no order of its own");
    check(rig.crew->run(Job{3}, &err) && !rig.crew->refused(), "the crew serves on");
}

void test_posted(uint32_t n) {
    Rig         rig(n, false, 0u, false);
    std::string err;
    int         backs = 0;
    rig.crew->on_back([&] { ++backs; });
    rig.start(&err);
    const auto t0 = std::chrono::steady_clock::now();
    check(rig.crew->post(Job{1, -1, -1, 60}, &err) && backs == 0, "a posted order goes out");
    check(std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(50), "post does not wait");
    check(rig.crew->run(Job{2}, &err) && backs == 2 && rig.ran[0] == std::vector<int>{1, 2}, "the next order waits for it");
    check(rig.crew->post(Job{3}, &err) && rig.crew->post(Job{4}, &err) && rig.crew->finish(&err) && backs == 4, "finish waits");
    check(rig.crew->finish(&err) && backs == 4, "finish with no order out does nothing");
    check(rig.crew->post(Job{5, 0}, &err) && !rig.crew->finish(&err) && err == "rank 0: broke", "a posted order's failure");
    check(!rig.crew->post(Job{6}, &err), "and the crew refuses");
    Rig last(n, false, 0u, false);
    last.start(&err);
    last.crew->post(Job{7, -1, -1, 20}, &err);
    last.crew->stop();
    check(last.ran[n - 1u] == std::vector<int>{7}, "the end waits for the order out");
}

void test_retry() {
    int         opens = 0, shuts = 0;
    std::string err;
    const auto  never = [&](std::string& e) { return ++opens, e = "module 1: busy (errno 16)", false; };
    check(!cw::open_with_retry(1u, never, [&] { ++shuts; }, err) && opens == 1 && shuts == 0, "another fault is not tried again");
    opens = 0;
    const auto second = [&](std::string& e) { return ++opens == 2 || (e = "the driver refused the open (errno 12)", false); };
    check(cw::open_with_retry(1u, second, [&] { ++shuts; }, err) && opens == 2 && shuts == 1, "no host block: once more");
}

}  // namespace

int main() {
    for (uint32_t n : {1u, 2u, 4u, 8u}) {
        for (bool lead : {false, true}) {
            for (uint32_t spin : {0u, 200u, banz::core::kFanoutSpinForever}) test_orders(n, lead, spin);
            for (bool stay : {false, true}) test_failure(n, lead, stay);
            for (bool twice : {false, true}) test_refusal(n, lead, twice);
        }
        test_opening(n);
        for (bool good : {false, true}) test_all_open(n, good);
        test_posted(n);
    }
    test_retry();
    std::printf("SUMMARY: %d checks, %d failed\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
