// SPDX-License-Identifier: Apache-2.0
// EP4 latch gate on 8 ranks with one rank late inside the clear window (engine/include/banz/core/direct/overflow_latch.hpp on the shared
// RankMesh of banz/core/session/rank_mesh.hpp). Every round starts with an abort with no reason on the mesh (a vote
// that timed out), so every rank's gate clears it together (sync_clear_abort) and reruns the step. Seven ranks enter at
// once; the late rank enters once all seven are in their gate, after a random delay. The clear needs every rank, so the
// late rank always arrives while the others wait in it. A stop then comes:
//   A) from the late rank itself (its chain wait failed), while the seven wait in the clear;
//   B) from a random rank on the rerun right after the clear;
//   C) from outside the ranks (another caller on the same mesh) at a random moment around the late arrival;
//   D) as B, while the late rank loses the processor for kStallMs between its first and second gate (a loaded host).
// No rank may lose the stop (every rank's gate ends in kStop, and no gate begun after the stop keeps its step) and none
// may hang (no gate waits out the mesh timeout, kMeshTimeoutMs, the runner's own). Neither is judged by a wall clock of
// the rank's steps, so a loaded host is no failure: a rank gives up on a lost stop after kLostAfterGates gates begun
// after the stop, and a hang is a gate that the mesh timeout ended (its own time at least that timeout).
// Usage: test_dsv41_ep4_latch_late_clear [rounds per case] [seed] (rounds default 200). The delays of the rounds come
// from one seed: a random one, printed at the start and again after a failure, or the one given as the second argument
// or in BANZ_LATE_CLEAR_SEED (the argument wins), to replay a run's delays.

#include "banz/core/session/rank_mesh.hpp"
#include "banz/core/direct/overflow_latch.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace {

namespace dl = banz::core::direct;
using Clock  = std::chrono::steady_clock;

constexpr uint32_t kWorld          = 8u;
constexpr uint32_t kLate           = kWorld - 1u;
constexpr uint64_t kMeshTimeoutMs  = 20000ULL;  // RankMesh's own default: only a hang waits it out
constexpr int      kLostAfterGates = 64;        // gates begun after the stop without stopping: a lost stop
constexpr int      kLateMaxUs      = 400;
constexpr int      kRoundsDefault  = 200;
constexpr int      kStallMs        = 2500;      // D: longer than any wall bound a rank's steps may be judged by
constexpr int      kStallRounds    = 2;         // D: each round lasts kStallMs
constexpr const char* kSeedEnv     = "BANZ_LATE_CLEAR_SEED";

int g_checks = 0;
int g_fails  = 0;

bool check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_fails;
        std::printf("FAIL: %s\n", what.c_str());
    }
    return ok;
}

double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

enum class Case : uint8_t { kLateRankStops, kRerunRankStops, kOutsideStop, kLateRankStalls };

const char* case_name(Case c) {
    switch (c) {
        case Case::kLateRankStops: return "A late rank stops";
        case Case::kRerunRankStops: return "B a rank stops on the rerun";
        case Case::kOutsideStop: return "C a stop from outside the ranks";
        case Case::kLateRankStalls: return "D a rank stops on the rerun, the late rank stalls";
    }
    return "?";
}

struct Round {
    Case     what      = Case::kLateRankStops;
    uint32_t stop_rank = 0u;  // B: the rank whose wait fails on the rerun
    int      late_us   = 0;   // the late rank's delay once the seven are in their gate
    int      stop_us   = 0;   // C: the outside stop's delay once the seven are in their gate
};

struct RankEnd {
    dl::LatchAction last            = dl::LatchAction::kProceed;
    int                kept_after_stop = 0;      // gates begun after the stop was given that kept their step
    bool               hung            = false;  // a gate the mesh timeout ended
};

struct Shared {
    banz::core::session::RankMesh       mesh{kWorld, kMeshTimeoutMs};
    std::atomic<uint32_t> in_gate{0u};
    std::atomic<bool>     stop_given{false};
    std::vector<RankEnd>  ends = std::vector<RankEnd>(kWorld);
};

void pause_us(int us) {
    const auto until = Clock::now() + std::chrono::microseconds(us);
    while (Clock::now() < until) std::this_thread::yield();
}

void wait_for_seven(const Shared& s) {
    while (s.in_gate.load() < kWorld - 1u) std::this_thread::yield();
}

dl::LatchVerdict verdict_for(const Round& r, uint32_t rank, int step) {
    const bool late_stops  = r.what == Case::kLateRankStops && rank == kLate && step == 0;
    const bool rerun       = r.what == Case::kRerunRankStops || r.what == Case::kLateRankStalls;
    const bool rerun_stops = rerun && rank == r.stop_rank && step == 1;
    dl::LatchVerdict v;
    v.state = late_stops || rerun_stops ? dl::LatchState::kWaitFailed : dl::LatchState::kClear;
    if (v.stops()) v.err = "wait_chain timeout after 5000 ms";
    return v;
}

// One rank's steps: its gate on the shared mesh until it stops, or until kLostAfterGates gates begun after the stop
// did not stop it (a lost stop). A gate that lasted the mesh timeout is a hang.
void run_rank(Shared& s, const Round& r, uint32_t rank) {
    RankEnd& end = s.ends[rank];
    for (int step = 0, after = 0; after < kLostAfterGates; ++step) {
        if (step == 0 && rank == kLate) {
            wait_for_seven(s);
            pause_us(r.late_us);
        }
        if (step == 0 && rank != kLate) s.in_gate.fetch_add(1u);
        const dl::LatchVerdict own        = verdict_for(r, rank, step);
        const bool                after_stop = s.stop_given.load();
        std::string               err;
        const auto                g0 = Clock::now();
        end.last = dl::latch_gate(own, rank, &s.mesh, &err);
        end.hung = end.hung || ms_since(g0) >= static_cast<double>(kMeshTimeoutMs);
        if (own.stops()) s.stop_given.store(true);
        if (step == 0 && rank == kLate && r.what == Case::kLateRankStalls) {
            std::this_thread::sleep_for(std::chrono::milliseconds(kStallMs));  // the processor is gone for a while
        }
        if (end.last == dl::LatchAction::kStop) break;
        after += after_stop ? 1 : 0;
        if (end.last == dl::LatchAction::kProceed && after_stop) ++end.kept_after_stop;
    }
}

void stop_from_outside(Shared& s, const Round& r) {
    wait_for_seven(s);
    pause_us(r.stop_us);
    s.mesh.abort("outside the ranks: a poisoned card found");
    s.stop_given.store(true);
}

// One round; true when it passed. `took_ms` gets the time until every rank ended (a hang: the mesh timeout frees it).
bool run_round(const Round& r, double* took_ms) {
    Shared s;
    s.mesh.abort();  // a vote that timed out: an abort with no reason
    const auto               t0 = Clock::now();
    std::vector<std::thread> ranks;
    for (uint32_t k = 0u; k < kWorld; ++k) ranks.emplace_back([&s, &r, k]() { run_rank(s, r, k); });
    std::thread outside;
    if (r.what == Case::kOutsideStop) outside = std::thread([&s, &r]() { stop_from_outside(s, r); });
    for (std::thread& t : ranks) t.join();
    if (outside.joinable()) outside.join();
    *took_ms         = ms_since(t0);
    uint32_t stopped = 0u;
    uint32_t hung    = 0u;
    int      kept    = 0;
    for (const RankEnd& e : s.ends) {
        stopped += e.last == dl::LatchAction::kStop ? 1u : 0u;
        hung += e.hung ? 1u : 0u;
        kept += e.kept_after_stop;
    }
    const std::string at = std::string(case_name(r.what)) + ", late " + std::to_string(r.late_us) + " us";
    bool ok = check(hung == 0u, at + ": no gate waits out the " + std::to_string(kMeshTimeoutMs) + " ms mesh timeout (" +
                                    std::to_string(hung) + " ranks did)");
    ok      = check(stopped == kWorld, at + ": every rank stops (" + std::to_string(stopped) + " of 8)") && ok;
    ok      = check(kept == 0, at + ": no gate begun after the stop keeps its step (" + std::to_string(kept) + ")") && ok;
    return ok;
}

// `rounds` rounds of one case with random delays; stops at the first failing round.
void run_case(Case what, int rounds, std::mt19937& rng) {
    std::uniform_int_distribution<int>      late(0, kLateMaxUs);
    std::uniform_int_distribution<uint32_t> who(0u, kLate - 1u);
    double                                  worst = 0.0;
    int                                     done  = 0;
    for (; done < rounds; ++done) {
        Round r;
        r.what      = what;
        r.late_us   = late(rng);
        r.stop_us   = late(rng);
        r.stop_rank = who(rng);
        double took = 0.0;
        const bool ok = run_round(r, &took);
        worst         = std::max(worst, took);
        if (!ok) break;
    }
    std::printf("%s: %d of %d rounds passed, slowest %.1f ms\n", case_name(what), done, rounds, worst);
}

// The seed of the delays: the second argument, else kSeedEnv, else a random one. False (with the reason said) when the
// one given is no number that fits 32 bits.
bool pick_seed(int argc, char** argv, uint32_t* seed) {
    const char* given = argc > 2 ? argv[2] : std::getenv(kSeedEnv);
    if (given == nullptr || *given == '\0') {
        *seed = std::random_device{}();
        return true;
    }
    char*                    end   = nullptr;
    const unsigned long long value = std::strtoull(given, &end, 10);
    if (*end != '\0' || value > UINT32_MAX) {
        std::printf("bad seed \"%s\": give a whole number up to %u as the second argument or in %s\n", given,
                    UINT32_MAX, kSeedEnv);
        return false;
    }
    *seed = static_cast<uint32_t>(value);
    return true;
}

std::string replay_hint(int rounds, uint32_t seed) {
    return "replay: test_dsv41_ep4_latch_late_clear " + std::to_string(rounds) + " " + std::to_string(seed) + " (or " +
           kSeedEnv + "=" + std::to_string(seed) + ")";
}

}  // namespace

int main(int argc, char** argv) {
    const int rounds = argc > 1 ? std::max(1, std::atoi(argv[1])) : kRoundsDefault;
    uint32_t  seed   = 0u;
    if (!pick_seed(argc, argv, &seed)) return 2;
    std::printf("seed %u (%s)\n", seed, replay_hint(rounds, seed).c_str());
    std::fflush(stdout);  // a crash or a hang later still leaves the seed in the log
    std::mt19937 rng(seed);
    for (const Case c : {Case::kLateRankStops, Case::kRerunRankStops, Case::kOutsideStop}) run_case(c, rounds, rng);
    run_case(Case::kLateRankStalls, std::min(rounds, kStallRounds), rng);
    std::printf("SUMMARY: %d checks, %d failed\n", g_checks, g_fails);
    if (g_fails != 0) std::printf("seed %u (%s)\n", seed, replay_hint(rounds, seed).c_str());
    return g_fails == 0 ? 0 : 1;
}
