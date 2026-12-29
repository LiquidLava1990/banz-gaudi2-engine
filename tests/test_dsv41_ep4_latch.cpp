// SPDX-License-Identifier: Apache-2.0
// EP4 ping pong overflow latch check (engine/include/banz/core/direct/overflow_latch.hpp), the mesh abort it needs (RankMesh in
// engine/include/banz/core/session/rank_mesh.hpp) and its hook in tools/banz_dsv41_session.hpp:
//   1) one rank: a clear word is ok, a set word prints the overflow line tools match, a failed wait or a read on a
//      poisoned card names itself and reads nothing more, a plain failed read names itself
//   2) the mesh abort, 1, 2, 4 and 8 ranks: it wakes a rank already waiting in the barrier at once, every later vote
//      fails, the first reason is kept, a reset clears it
//   3) the gate on real ranks (threads on one RankMesh), 1, 2, 4 and 8 ranks: one rank's chain wait times out while
//      the others already wait in the barrier: every rank stops, none launches again, all end long before the mesh
//      timeout; a poisoned card's failed read stops every rank too; an ordinary overflow or a plain failed read reruns
//      on every rank; all clear keeps the direct step
//   3b) an abort with no reason on the mesh (a prompt read that went wrong, a late rank, a vote that timed out) does
//      not end a healthy runner: the step reruns on every rank, the leftover is cleared, the step after it is clean;
//      a real stop reason still stops every rank, now and later; a rank that never comes ends the others with a reason;
//      the reruns forced by such an abort are bounded (3 in a row with no vote between), then every rank stops
//   4) hook point: the session's latch block calls the gate helper, which asks the module, the card's poison and the
//      mesh; no dropped wait and no plain vote are left

#include "banz/core/session/rank_mesh.hpp"
#include "banz/core/direct/overflow_latch.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

namespace dl = banz::core::direct;
using Clock  = std::chrono::steady_clock;

constexpr uint64_t kMeshTimeoutMs = 3000ULL;  // a wake by abort must come long before this
constexpr double   kWokeByAbortMs = 1500.0;
const uint32_t     kWorlds[]      = {1u, 2u, 4u, 8u};

int g_checks = 0;
int g_fails  = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_fails;
        std::printf("FAIL: %s\n", what.c_str());
    }
}

double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

// One rank's card as the latch check sees it.
struct FakeCard {
    bool    wait_ok  = true;
    bool    read_ok  = true;
    bool    poisoned = false;
    int32_t word     = 0;
    int     waits    = 0;
    int     reads    = 0;
};

// The verdict of one rank; `before_fail` runs inside a failing wait (to hold it until the peers vote).
template <class BeforeFail>
dl::LatchVerdict verdict_of(FakeCard& c, BeforeFail&& before_fail) {
    auto wait = [&c, &before_fail](std::string* err) {
        ++c.waits;
        if (c.wait_ok) return true;
        before_fail();
        *err = "wait_chain timeout after 5000 ms";
        return false;
    };
    auto read = [&c](int32_t* out, std::string* err) {
        ++c.reads;
        if (!c.read_ok) {
            *err = "card get failed";
            return false;
        }
        *out = c.word;
        return true;
    };
    auto poisoned = [&c]() { return c.poisoned; };
    return dl::latch_verdict(true, wait, read, poisoned);
}

dl::LatchVerdict verdict_of(FakeCard& c) {
    return verdict_of(c, []() {});
}

void test_one_rank_states() {
    FakeCard   clear;
    const auto ok = verdict_of(clear);
    check(ok.ok() && clear.waits == 1 && clear.reads == 1, "a clear word after a good wait is ok: one wait, one read");
    check(dl::latch_warn_line(ok, 2u).empty(), "an ok rank prints nothing");
    FakeCard set;
    set.word       = 1;
    const auto ovf = verdict_of(set);
    check(ovf.state == dl::LatchState::kOverflow, "a set word is an overflow");
    check(dl::latch_warn_line(ovf, 3u) ==
              "[WARN] ep4_pingpong overflow on rank=3 (n_active > k_sram); failing closed to fallback\n",
          "the overflow line is the one tools match, byte for byte");
    FakeCard slow;
    slow.wait_ok   = false;
    const auto tmo = verdict_of(slow);
    check(tmo.state == dl::LatchState::kWaitFailed && slow.reads == 0, "a failed wait reads nothing");
    const std::string tline = dl::latch_warn_line(tmo, 1u);
    const bool        named = tline.find("wait_chain timeout after 5000 ms") != std::string::npos;
    check(named && tline.find("rank=1") != std::string::npos, "the wait line carries the wait's reason and the rank");
    FakeCard bad;
    bad.read_ok              = false;
    const auto        plain  = verdict_of(bad);
    const std::string pline  = dl::latch_warn_line(plain, 0u);
    check(plain.state == dl::LatchState::kReadFailed && pline.find("card get failed") != std::string::npos,
          "a plain failed read names itself with the read's reason");
    FakeCard sick;
    sick.read_ok    = false;
    sick.poisoned   = true;
    const auto pois = verdict_of(sick);
    check(pois.state == dl::LatchState::kCardPoisoned, "a failed read on a poisoned card is named as such");
    check(dl::latch_warn_line(pois, 0u).find("no rank reruns") != std::string::npos,
          "a poisoned card's line says no rank reruns");
}

// A rank waiting in the barrier wakes at once on abort; later votes fail; the reason is kept; a reset clears it.
void test_mesh_abort(uint32_t world) {
    const std::string at = " (" + std::to_string(world) + " ranks)";
    banz::core::session::RankMesh   mesh(world, kMeshTimeoutMs);
    double            waited_ms = 0.0;
    bool              voted     = true;
    std::thread       waiter;
    if (world > 1u) {
        waiter = std::thread([&]() {
            const auto t0 = Clock::now();
            voted         = mesh.barrier_all_ok(0u, true);
            waited_ms     = ms_since(t0);
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    mesh.abort("rank " + std::to_string(world - 1u) + ": test abort");
    if (waiter.joinable()) waiter.join();
    check(world == 1u || (!voted && waited_ms < kWokeByAbortMs), "the abort wakes a waiting rank at once" + at);
    check(!mesh.barrier_all_ok(world - 1u, true), "every vote after the abort fails" + at);
    check(mesh.is_aborted() && mesh.abort_reason() == "rank " + std::to_string(world - 1u) + ": test abort",
          "the mesh keeps the first reason" + at);
    mesh.abort("a later reason");
    check(mesh.abort_reason().find("test abort") != std::string::npos, "a later abort keeps the first reason" + at);
    mesh.reset_abort();
    check(!mesh.is_aborted() && mesh.abort_reason().empty(), "a reset clears the abort and its reason" + at);
}

// A stop is final for the process: the clear before a step refuses on every rank while a stop reason is set,
// keeps the reason and leaves the mesh stopped, also for a rank already waiting in the clear when the stop comes.
void test_stop_is_final(uint32_t world) {
    const std::string        at = " (" + std::to_string(world) + " ranks)";
    banz::core::session::RankMesh          mesh(world, kMeshTimeoutMs);
    std::vector<std::string> errs(world);
    std::vector<int>         cleared(world, 1);
    double                   waited_ms = 0.0;
    std::thread              early;
    if (world > 1u) {
        early = std::thread([&]() {
            const auto t0 = Clock::now();
            cleared[0]    = mesh.sync_clear_abort(0u, &errs[0]) ? 1 : 0;
            waited_ms     = ms_since(t0);
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    mesh.abort("rank 0: test stop");
    std::vector<std::thread> rest;
    for (uint32_t k = world > 1u ? 1u : 0u; k < world; ++k) {
        rest.emplace_back([&, k]() { cleared[k] = mesh.sync_clear_abort(k, &errs[k]) ? 1 : 0; });
    }
    for (auto& t : rest) t.join();
    if (early.joinable()) early.join();
    bool none = true, named = true;
    for (uint32_t k = 0u; k < world; ++k) {
        none  = none && cleared[k] == 0;
        named = named && errs[k].find("test stop") != std::string::npos;
    }
    check(none, "no rank's clear lifts a stop" + at);
    check(named, "every refused clear names the stop" + at);
    check(world == 1u || waited_ms < kWokeByAbortMs, "a rank waiting in the clear is let go at once" + at);
    check(mesh.is_aborted() && mesh.abort_reason() == "rank 0: test stop", "the mesh stays stopped with its reason" + at);
    check(!mesh.barrier_all_ok(0u, true), "a vote after a refused clear still fails" + at);
}

static_assert(dl::kLatchMaxClearedAborts == 3u, "the bound tests below count 3 reruns in a row");

// Runs `fn(rank)` for every rank of the mesh on its own thread and waits for all of them.
template <class Fn>
void on_all_ranks(uint32_t world, Fn&& fn) {
    std::vector<std::thread> ranks;
    for (uint32_t k = 0u; k < world; ++k) ranks.emplace_back([&fn, k]() { fn(k); });
    for (auto& t : ranks) t.join();
}

// The mesh counts the aborts its clear lifted since a vote last completed; a clear with nothing aborted does not count.
void test_mesh_cleared_count(uint32_t world) {
    const std::string at = " (" + std::to_string(world) + " ranks)";
    banz::core::session::RankMesh   mesh(world, kMeshTimeoutMs);
    check(mesh.cleared_aborts_in_a_row() == 0u, "a new mesh has lifted no abort" + at);
    for (uint32_t n = 1u; n <= 2u; ++n) {
        mesh.abort();
        on_all_ranks(world, [&](uint32_t k) { (void)mesh.sync_clear_abort(k); });
        check(mesh.cleared_aborts_in_a_row() == n && !mesh.is_aborted(), "a clear that lifts an abort counts" + at);
    }
    on_all_ranks(world, [&](uint32_t k) { (void)mesh.sync_clear_abort(k); });
    check(mesh.cleared_aborts_in_a_row() == 2u, "a clear with nothing aborted does not count" + at);
    on_all_ranks(world, [&](uint32_t k) { (void)mesh.barrier_all_ok(k, true); });
    check(mesh.cleared_aborts_in_a_row() == 0u, "a vote that completes starts the count again" + at);
    mesh.abort();
    on_all_ranks(world, [&](uint32_t k) { (void)mesh.sync_clear_abort(k); });
    mesh.reset_abort();
    check(mesh.cleared_aborts_in_a_row() == 0u, "a reset starts the count again" + at);
}

constexpr uint32_t kNoRank = 0xFFFFFFFFu;

struct GateRun {
    std::vector<dl::LatchAction> actions;
    std::vector<std::string>        errs;
    std::vector<double>             ms;
    std::vector<char>               ran;  // the rank came to the gate (a late rank may never come)
    int                             launches_again = 0;  // ranks that would run the step again (rerun)
};

// One rank that reaches the gate `late_ms` after the others, or never (`late_comes` false).
struct LateRank {
    uint32_t rank      = kNoRank;
    int      late_ms   = 0;
    bool     late_comes = true;
};

// Every rank on its own thread: verdict, then the gate on the given mesh. A failing wait holds until every other
// rank has its verdict and has had time to enter the vote.
GateRun run_gate_on(banz::core::session::RankMesh& mesh, std::vector<FakeCard> cards, const LateRank& late = LateRank{}) {
    const uint32_t        world = static_cast<uint32_t>(cards.size());
    GateRun               out{std::vector<dl::LatchAction>(world), std::vector<std::string>(world),
                std::vector<double>(world), std::vector<char>(world, 0), 0};
    std::atomic<uint32_t> ready{0u};
    std::atomic<int>      again{0};
    std::vector<std::thread> ranks;
    for (uint32_t k = 0u; k < world; ++k) {
        if (k == late.rank && !late.late_comes) continue;
        ranks.emplace_back([&, k]() {
            const auto t0   = Clock::now();
            auto       hold = [&]() {
                while (ready.load() + 1u < world) std::this_thread::yield();
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            };
            if (k == late.rank) std::this_thread::sleep_for(std::chrono::milliseconds(late.late_ms));
            const dl::LatchVerdict v = verdict_of(cards[k], hold);
            ready.fetch_add(1u);
            out.actions[k] = dl::latch_gate(v, k, &mesh, &out.errs[k]);
            out.ran[k]     = 1;
            if (out.actions[k] == dl::LatchAction::kRerun) again.fetch_add(1);
            out.ms[k] = ms_since(t0);
        });
    }
    for (auto& t : ranks) t.join();
    out.launches_again = again.load();
    return out;
}

GateRun run_gate(std::vector<FakeCard> cards) {
    banz::core::session::RankMesh mesh(static_cast<uint32_t>(cards.size()), kMeshTimeoutMs);
    return run_gate_on(mesh, std::move(cards));
}

// Every rank that came to the gate took action `a` (and at least one came).
bool all_are(const GateRun& g, dl::LatchAction a) {
    bool any = false;
    for (size_t k = 0u; k < g.actions.size(); ++k) {
        if (g.ran[k] == 0) continue;
        any = true;
        if (g.actions[k] != a) return false;
    }
    return any;
}

void test_gate_timeout(uint32_t world) {
    const std::string     at = " (" + std::to_string(world) + " ranks)";
    std::vector<FakeCard> cards(world);
    const uint32_t        slow = world - 1u;
    cards[slow].wait_ok        = false;
    const GateRun g            = run_gate(cards);
    check(all_are(g, dl::LatchAction::kStop), "one rank's timed out wait stops every rank" + at);
    check(g.launches_again == 0, "no rank launches the step again after a timeout" + at);
    bool all_said = true;
    bool all_fast = true;
    for (uint32_t k = 0u; k < world; ++k) {
        all_said = all_said && g.errs[k].find("rank " + std::to_string(slow)) != std::string::npos;
        all_fast = all_fast && g.ms[k] < kWokeByAbortMs;
    }
    check(all_said, "every rank's error names the rank whose wait failed" + at);
    check(g.errs[slow].find("wait_chain timeout after 5000 ms") != std::string::npos,
          "the slow rank's error carries its wait's reason" + at);
    check(all_fast, "every rank ends at once, not at the mesh timeout" + at);
}

void test_gate_poisoned_read(uint32_t world) {
    std::vector<FakeCard> cards(world);
    const uint32_t        sick = world > 1u ? 1u : 0u;
    cards[sick].read_ok        = false;
    cards[sick].poisoned       = true;
    const GateRun g            = run_gate(cards);
    check(all_are(g, dl::LatchAction::kStop) && g.launches_again == 0,
          "a failed read on a poisoned card stops every rank (" + std::to_string(world) + " ranks)");
}

void test_gate_reruns_and_proceeds(uint32_t world) {
    const std::string     at = " (" + std::to_string(world) + " ranks)";
    std::vector<FakeCard> overflow(world);
    overflow[0].word = 1;
    const GateRun ovf = run_gate(overflow);
    check(all_are(ovf, dl::LatchAction::kRerun) && ovf.launches_again == static_cast<int>(world),
          "an ordinary overflow reruns on every rank" + at);
    std::vector<FakeCard> plain(world);
    plain[world - 1u].read_ok = false;
    check(all_are(run_gate(plain), dl::LatchAction::kRerun), "a plain failed read reruns on every rank" + at);
    check(all_are(run_gate(std::vector<FakeCard>(world)), dl::LatchAction::kProceed),
          "all clear keeps the direct step" + at);
}

// The step after a rerun is clean: every rank proceeds and the mesh holds no leftover abort.
void check_clean_step_after(banz::core::session::RankMesh& mesh, uint32_t world, const std::string& at) {
    check(!mesh.is_aborted() && mesh.abort_reason().empty(), "the rerun left no abort on the mesh" + at);
    check(all_are(run_gate_on(mesh, std::vector<FakeCard>(world)), dl::LatchAction::kProceed),
          "the step after the rerun is clean: every rank proceeds" + at);
}

// A prompt read that went wrong leaves the shared mesh aborted with no reason. The next decode step then reruns on
// every rank, clears the leftover and is clean after it; it must not end a healthy runner.
void test_gate_leftover_abort(uint32_t world) {
    const std::string at = " (" + std::to_string(world) + " ranks)";
    banz::core::session::RankMesh   mesh(world, kMeshTimeoutMs);
    mesh.abort();  // an abort without a reason (a failed read of a rank)
    const GateRun g = run_gate_on(mesh, std::vector<FakeCard>(world));
    check(all_are(g, dl::LatchAction::kRerun) && g.launches_again == static_cast<int>(world),
          "an abort with no reason reruns the step on every rank, it does not stop them" + at);
    check_clean_step_after(mesh, world, at);
}

// The same leftover as the prompt read makes it: the clear before a step times out because a rank is late.
void test_gate_after_late_prefill_clear(uint32_t world) {
    const std::string at = " (" + std::to_string(world) + " ranks)";
    banz::core::session::RankMesh   mesh(world, 150ULL);
    std::vector<std::thread> early;
    std::atomic<int>         cleared{0};
    for (uint32_t k = 0u; k + 1u < world; ++k) {
        early.emplace_back([&, k]() { cleared.fetch_add(mesh.sync_clear_abort(k) ? 1 : 0); });
    }
    for (auto& t : early) t.join();
    check(cleared.load() == 0 && mesh.is_aborted() && mesh.abort_reason().empty(),
          "a late rank leaves the mesh aborted with no reason after the clear timed out" + at);
    mesh.set_timeout_ms(kMeshTimeoutMs);
    const GateRun g = run_gate_on(mesh, std::vector<FakeCard>(world));
    check(all_are(g, dl::LatchAction::kRerun), "the decode step after a late prefill clear reruns on every rank" + at);
    check_clean_step_after(mesh, world, at);
}

// A real reason is final: every rank stops, now and at every later step, with the reason in its error.
void test_gate_real_reason_stops(uint32_t world) {
    const std::string at = " (" + std::to_string(world) + " ranks)";
    banz::core::session::RankMesh   mesh(world, kMeshTimeoutMs);
    mesh.abort("rank 0: test stop");
    for (int step = 0; step < 2; ++step) {
        const GateRun g = run_gate_on(mesh, std::vector<FakeCard>(world));
        bool named      = true;
        for (const auto& e : g.errs) named = named && e.find("test stop") != std::string::npos;
        check(all_are(g, dl::LatchAction::kStop) && g.launches_again == 0 && named,
              "a stop reason stops every rank and is named, step " + std::to_string(step + 1) + at);
    }
    check(mesh.abort_reason() == "rank 0: test stop", "the stop keeps its reason" + at);
}

// One rank reaches the vote long after the others: the vote times out on them with no reason (no chain is stuck, the
// rank is late). The step reruns on every rank, the late one included, and the step after it is clean.
void test_gate_late_rank_reruns(uint32_t world) {
    const std::string at = " (" + std::to_string(world) + " ranks)";
    banz::core::session::RankMesh   mesh(world, 600ULL);
    const GateRun     g = run_gate_on(mesh, std::vector<FakeCard>(world), LateRank{world - 1u, 900, true});
    check(all_are(g, dl::LatchAction::kRerun) && g.launches_again == static_cast<int>(world),
          "a vote that timed out with no reason reruns the step on every rank, the late one too" + at);
    mesh.set_timeout_ms(kMeshTimeoutMs);
    check_clean_step_after(mesh, world, at);
}

// Reruns forced by an abort with no reason are bounded: 3 in a row with no vote between them, then every rank stops with
// a reason that says so (a rank that is late at every step must not rerun the step for ever).
void test_gate_bounded_reruns(uint32_t world) {
    const std::string at = " (" + std::to_string(world) + " ranks)";
    banz::core::session::RankMesh   mesh(world, kMeshTimeoutMs);
    for (int rerun = 1; rerun <= 3; ++rerun) {
        mesh.abort();
        check(all_are(run_gate_on(mesh, std::vector<FakeCard>(world)), dl::LatchAction::kRerun),
              "an abort with no reason reruns the step, rerun " + std::to_string(rerun) + " of 3" + at);
    }
    mesh.abort();
    const GateRun g = run_gate_on(mesh, std::vector<FakeCard>(world));
    bool          said = true;
    for (const auto& e : g.errs) said = said && e.find("in a row") != std::string::npos;
    check(all_are(g, dl::LatchAction::kStop) && g.launches_again == 0 && said,
          "the 4th abort with no reason in a row stops every rank, and the error says how many in a row" + at);
    check(!mesh.abort_reason().empty(), "the bound's stop sets a reason on the mesh" + at);
    check(all_are(run_gate_on(mesh, std::vector<FakeCard>(world)), dl::LatchAction::kStop),
          "every later step stays stopped" + at);
}

// A vote that completes between the reruns, clean or an overflow, starts the count again: a runner that recovers
// between its aborts is never stopped by the bound, and ordinary overflow reruns never count.
void test_gate_vote_restarts_the_count(uint32_t world) {
    const std::string at = " (" + std::to_string(world) + " ranks)";
    banz::core::session::RankMesh   mesh(world, kMeshTimeoutMs);
    bool              all_rerun = true, all_proceed = true, all_ovf = true;
    for (int round = 0; round < 6; ++round) {
        mesh.abort();
        all_rerun = all_rerun && all_are(run_gate_on(mesh, std::vector<FakeCard>(world)), dl::LatchAction::kRerun);
        std::vector<FakeCard> overflow(world);
        overflow[0].word = 1;
        all_ovf          = all_ovf && all_are(run_gate_on(mesh, overflow), dl::LatchAction::kRerun);
        all_proceed      = all_proceed && all_are(run_gate_on(mesh, std::vector<FakeCard>(world)),
                                                  dl::LatchAction::kProceed);
    }
    check(all_rerun, "6 aborts with no reason, a vote between each, always rerun" + at);
    check(all_ovf && all_proceed, "the overflow reruns and the clean steps between them are never stopped" + at);
    check(mesh.abort_reason().empty(), "no reason was made up" + at);
}

// One rank never comes: the others stop, with a reason on the mesh so that nothing votes or reruns after them.
void test_gate_absent_rank_stops(uint32_t world) {
    const std::string at = " (" + std::to_string(world) + " ranks)";
    banz::core::session::RankMesh   mesh(world, 250ULL);
    const GateRun     g = run_gate_on(mesh, std::vector<FakeCard>(world), LateRank{world - 1u, 0, false});
    bool said           = true;
    for (uint32_t k = 0u; k + 1u < world; ++k) said = said && !g.errs[k].empty();
    check(all_are(g, dl::LatchAction::kStop) && g.launches_again == 0 && said,
          "ranks that find a peer gone stop, each with an error" + at);
    check(!mesh.abort_reason().empty(), "the stop sets a reason on the mesh, so no later vote or rerun starts" + at);
}

std::string text_after(const std::string& s, const std::string& from, size_t len) {
    const size_t at = s.find(from);
    return at == std::string::npos ? std::string() : s.substr(at, len);
}

void test_hook_point() {
    std::ifstream     src(std::string(BANZ_SOURCE_DIR) + "/tools/banz_dsv41_session.hpp");
    std::stringstream text;
    text << src.rdbuf();
    const std::string s = text.str();
    check(!s.empty(), "session source is readable");
    const std::string block = text_after(s, "if (stats.ep4_pp_layers > 0u) {", 300u);  // the read after the step
    check(block.find("dd_ep4_latch_gate(r, R, use_async_hooks, err)") != std::string::npos,
          "the latch block calls the gate helper");
    const std::string gate = text_after(s, "inline bool dd_ep4_latch_gate(", 1800u);
    check(gate.find("dw::latch_verdict(") != std::string::npos, "the helper asks the module for the verdict");
    check(gate.find("return r.card.dev().wait_chain(e, r.direct_decode.config().chain_timeout_ms);") != std::string::npos,
          "the module gets the wait's result, bounded by the engine's normal chain timeout");
    std::ifstream     module_src(std::string(BANZ_SOURCE_DIR) + "/engine/include/banz/core/direct/overflow_latch.hpp");
    std::stringstream module_text;
    module_text << module_src.rdbuf();
    check(module_text.str().find("kEp4LatchWaitMs") == std::string::npos && s.find("kEp4LatchWaitMs") == std::string::npos,
          "no wait bound of its own is left: the latch wait follows the engine's chain timeout");
    check(gate.find("r.card.dev().poisoned()") != std::string::npos, "the module gets the card's poison");
    check(gate.find("dw::latch_gate(latch, r.rank, mesh.get(), &err)") != std::string::npos,
          "the helper votes through the module and the shared mesh");
    check(s.find("(void)r.card.dev().wait_chain(&werr, 5000.0);") == std::string::npos,
          "no dropped wait before the latch read is left");
    check(s.find("barrier_all_ok(r.rank, local_ok, &bwhy)") == std::string::npos, "no plain latch vote is left");
    std::ifstream     mesh_src(std::string(BANZ_SOURCE_DIR) + "/engine/include/banz/core/session/rank_mesh.hpp");
    std::stringstream mesh_text;
    mesh_text << mesh_src.rdbuf();
    const std::string c   = mesh_text.str();
    const size_t      at  = c.find("void reset_abort() noexcept");
    const std::string doc = at == std::string::npos || at < 400u ? std::string() : c.substr(at - 400u, 400u);
    check(doc.find("tests only") != std::string::npos, "reset_abort says it is for tests only");
}

}  // namespace

int main() {
    test_one_rank_states();
    for (const uint32_t world : kWorlds) {
        test_mesh_abort(world);
        test_stop_is_final(world);
        test_gate_timeout(world);
        test_gate_poisoned_read(world);
        test_gate_reruns_and_proceeds(world);
        test_mesh_cleared_count(world);
        test_gate_leftover_abort(world);
        test_gate_real_reason_stops(world);
        test_gate_bounded_reruns(world);
        test_gate_vote_restarts_the_count(world);
        if (world > 1u) {
            test_gate_after_late_prefill_clear(world);
            test_gate_late_rank_reruns(world);
            test_gate_absent_rank_stops(world);
        }
    }
    test_hook_point();
    std::printf("SUMMARY: %d checks, %d failed\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
