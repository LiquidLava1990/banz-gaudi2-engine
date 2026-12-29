// SPDX-License-Identifier: Apache-2.0
#pragma once
// The expert ping pong chain's overflow latch, read by a session after a direct decode step. The pack kernel sets the latch word when a step asks for more local
// experts than k_sram holds; the step then reruns on every rank through the step executor. The word is only worth
// reading once the chain that writes it has finished: with async ordered hooks the session waits for the chain first,
// for as long as the engine waits for any chain of that step (the direct decode's chain_timeout_ms), since a timed out
// wait ends the runner.
// After an overflow or a plain failed read every chain is done, so every rank reruns. After a failed wait, or a read
// that fails on a poisoned card, that rank's chain may still write the cards: the rank aborts the mesh with a reason
// before the vote, so no rank runs again, and every rank returns the error (the crew stops and the server restarts the
// runner). An abort with NO reason on the mesh (a late rank at a prompt read, a vote that timed out) is no stop: the
// ranks clear it together and rerun the step, as they did before this module.

#include <cstdint>
#include <string>
#include <utility>

namespace banz::core::direct {

// Reruns the gate allows when the vote ends on an abort with no stop reason and no vote completes between them; the
// next one stops every rank with a reason that says so.
inline constexpr uint32_t kLatchMaxClearedAborts = 3u;

enum class LatchState : uint8_t { kClear, kOverflow, kWaitFailed, kReadFailed, kCardPoisoned };

struct LatchVerdict {
    LatchState state = LatchState::kReadFailed;
    std::string   err;  // the wait's or the read's own reason; empty for kClear and kOverflow

    bool ok() const { return state == LatchState::kClear; }
    // This rank's chain may still write the cards: no rank may run again.
    bool stops() const { return state == LatchState::kWaitFailed || state == LatchState::kCardPoisoned; }
};

// `wait(std::string* err) -> bool` finishes the step's chain, asked only when `wait_first`; `read(int32_t* word,
// std::string* err) -> bool` reads the latch word; `poisoned() -> bool` says whether the card refuses work after a
// timeout or an abort, asked only when the read failed.
template <class WaitFn, class ReadFn, class PoisonFn>
LatchVerdict latch_verdict(bool wait_first, WaitFn&& wait, ReadFn&& read, PoisonFn&& poisoned) {
    LatchVerdict v;
    if (wait_first && !std::forward<WaitFn>(wait)(&v.err)) {
        v.state = LatchState::kWaitFailed;  // the word may not be written yet: nothing is read
        return v;
    }
    v.err.clear();
    int32_t word = 0;
    if (!std::forward<ReadFn>(read)(&word, &v.err)) {
        v.state = std::forward<PoisonFn>(poisoned)() ? LatchState::kCardPoisoned : LatchState::kReadFailed;
        return v;
    }
    v.err.clear();
    v.state = word == 0 ? LatchState::kClear : LatchState::kOverflow;
    return v;
}

// The line a rank prints for its own state, empty when clear. The overflow text is the one tools match.
inline std::string latch_warn_line(const LatchVerdict& v, uint32_t rank) {
    const std::string who  = " on rank=" + std::to_string(rank);
    const std::string why  = " (" + (v.err.empty() ? std::string("no reason given") : v.err) + ")";
    const std::string stop = "; no rank reruns, the runner stops\n";
    switch (v.state) {
        case LatchState::kClear: return {};
        case LatchState::kOverflow:
            return "[WARN] ep4_pingpong overflow" + who + " (n_active > k_sram); failing closed to fallback\n";
        case LatchState::kReadFailed:
            return "[WARN] ep4_pingpong latch read failed" + who + why + "; failing closed to fallback\n";
        case LatchState::kWaitFailed: return "[ERROR] ep4_pingpong latch wait failed" + who + why + stop;
        case LatchState::kCardPoisoned:
            return "[ERROR] ep4_pingpong latch read failed on a poisoned card" + who + why + stop;
    }
    return {};
}

enum class LatchAction : uint8_t { kProceed, kRerun, kStop };

inline const char* latch_stop_tail() { return "; no rank reruns the step, the runner stops for a restart"; }

inline std::string latch_rank_why(uint32_t rank, const std::string& what, const std::string& why) {
    return "rank " + std::to_string(rank) + ": " + what + " (" + (why.empty() ? std::string("no reason given") : why) +
           ")";
}

// This rank's own chain may still write the cards (its wait failed, or its read failed on a poisoned card): it gives the
// mesh the reason BEFORE any vote, so every vote and every clear fails on every rank and none runs again.
template <class Mesh>
LatchAction latch_stop_own(const LatchVerdict& own, uint32_t rank, Mesh* mesh, std::string* err) {
    const std::string what = own.state == LatchState::kWaitFailed ? "the step's chain wait failed"
                                                                     : "the latch read failed on a poisoned card";
    const std::string why  = latch_rank_why(rank, what, own.err);
    if (mesh != nullptr) mesh->abort(why);
    *err = "EP4 latch, " + why + ": that chain may still write the cards" + latch_stop_tail();
    return LatchAction::kStop;
}

// The stop reason of the mesh (a peer's, or the one this rank gave it) ends this rank too.
inline LatchAction latch_stop_with_mesh(uint32_t rank, const std::string& reason, std::string* err) {
    *err = "EP4 latch, rank " + std::to_string(rank) + " stops with the mesh (" + reason + ")" + latch_stop_tail();
    return LatchAction::kStop;
}

// The vote failed and the mesh holds no stop reason. A peer that declined (an overflow, a failed read) leaves no abort:
// every chain finished, the step reruns. An abort with no reason (a late rank at a prompt read, a vote that timed out)
// is no stop: a rank whose chain is stuck gives its reason first (latch_stop_own). Every rank clears the abort
// together (RankMesh::sync_clear_abort, which also resets the vote), so the next vote works, and reruns the step.
// When the clear fails too (a rank is gone), or the step was rerun kLatchMaxClearedAborts times in a row with no vote
// completing between (a rank late at every step), this rank stops, with a reason on the mesh.
template <class Mesh>
LatchAction latch_after_failed_vote(uint32_t rank, Mesh& mesh, std::string* err) {
    if (!mesh.is_aborted()) return LatchAction::kRerun;
    if (mesh.cleared_aborts_in_a_row() >= kLatchMaxClearedAborts) {
        mesh.abort("rank " + std::to_string(rank) + ": the vote ended on an abort with no stop reason again after " +
                   std::to_string(kLatchMaxClearedAborts) + " reruns in a row (a rank is late at every step or gone)");
        return latch_stop_with_mesh(rank, mesh.abort_reason(), err);
    }
    std::string clear_err;
    if (mesh.sync_clear_abort(rank, &clear_err)) return LatchAction::kRerun;
    if (mesh.abort_reason().empty()) {
        mesh.abort(latch_rank_why(rank, "the abort left on the mesh could not be cleared", clear_err));
    }
    return latch_stop_with_mesh(rank, mesh.abort_reason(), err);
}

// What this rank does with the step, through the mesh all ranks of the step share (RankMesh in the runner: abort,
// barrier_all_ok, is_aborted, abort_reason and sync_clear_abort, any number of ranks; null for a rank alone). A stopping
// rank aborts the mesh with a reason before the vote, so the vote fails on every rank and no rank reruns. Otherwise the
// unanimous vote keeps the direct step or reruns it everywhere; a stop reason on the mesh stops this rank too, an abort
// with no reason does not (latch_after_failed_vote). `err` gets the reason of a stop.
template <class Mesh>
LatchAction latch_gate(const LatchVerdict& own, uint32_t rank, Mesh* mesh, std::string* err) {
    if (own.stops()) return latch_stop_own(own, rank, mesh, err);
    if (mesh == nullptr) return own.ok() ? LatchAction::kProceed : LatchAction::kRerun;
    if (mesh->barrier_all_ok(rank, own.ok())) return LatchAction::kProceed;
    if (const std::string peer = mesh->abort_reason(); !peer.empty()) return latch_stop_with_mesh(rank, peer, err);
    return latch_after_failed_vote(rank, *mesh, err);
}

}  // namespace banz::core::direct
