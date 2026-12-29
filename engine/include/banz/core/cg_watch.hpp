// Core completion watch: what a card's compute stream was given and what came back, kept so that a completion that
// never comes can be named. Every submit notes its completion range (the counter values it moves the stream's
// completion group through), the launch the submitting thread tagged before it (kind, chain or kernel address, op
// count) and the time; every finished wait notes the value it saw. At a timeout, timeout_line() names the submit that
// holds the first missing completion (current + 1), the submits queued behind it and, for every watched card stream,
// its submitted and seen counters, its host fence counter and its last launch.
//
// Model free, no switch of its own: the engine calls it only when its hang report is on. One writer a card stream is
// the design (the card's owner thread), not assumed here: a submit takes its ring slot with one atomic add, so a
// second writer is kept and named, not lost. The line reads other streams' fields with relaxed loads, so a field can
// be one submit newer than its neighbour, never torn.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace banz::core::cg_watch {

inline constexpr uint32_t kStreams = 32u;    // card streams watched in one process (8 cards x 4 streams)
inline constexpr uint32_t kRing    = 64u;    // submits kept a stream
inline constexpr size_t   kLineMax = 1500u;  // characters of one [FAULT] line that timeout_report fills before it starts a second

// The calling thread's next submit: a static kind text, the chain or kernel address and the op count (chains for a
// batch). note_submit takes it once; a submit with no tag before it is named "ccb".
void tag(const char* kind, uint64_t id, uint32_t ops) noexcept;

// Where a submit's bytes went in the stream's command ring: start byte index (the producer index before it, any
// width, wraps mod 2^32), length in bytes and ring size in bytes. ring == 0: not known.
struct Place {
    uint32_t pi   = 0u;
    uint32_t len  = 0u;
    uint32_t ring = 0u;
};

// A submit on card `module`, completion group `cg`: the group moves to `target`, `inc` completions in this submit.
// `fence` is the stream's host fence counter (nullptr when it has none). The calling thread is noted as its writer.
// At a timeout every stream says "writers=W breaks=B": W distinct threads among its kept submits, B kept neighbours
// whose ring places or completion ranges do not follow on (a lost, doubled or reordered submit); the stuck submit says
// "at=<offset> len=<bytes>" and "wraps" when its bytes cross the ring end.
void note_submit(uint32_t module, uint32_t cg, uint64_t target, uint64_t inc, const volatile uint64_t* fence,
                 Place place = {}) noexcept;

// A finished wait on that stream saw the group at `value`.
void note_seen(uint32_t module, uint32_t cg, uint64_t value) noexcept;

// One "[FAULT] cg timeout ..." line (no newline) for a wait on `module`/`cg` that stopped at `current` below `target`;
// `engines` is the engine part of the hang report (newlines become " | "), empty when there is none.
std::string timeout_line(uint32_t module, uint32_t cg, uint64_t target, uint64_t current, const std::string& engines);

// The timeout line and the network part `nic` (core/nic_watch.hpp text, empty when there is none). The network part ends
// the same line as "; nic: <nic>" while the whole stays within kLineMax characters, else it is a second line that also
// starts with [FAULT]: "\n[FAULT] nic mod=M cg=C: <nic>" (no final newline).
std::string timeout_report(uint32_t module, uint32_t cg, uint64_t target, uint64_t current, const std::string& engines,
                           const std::string& nic);

// Forgets every stream (tests only).
void reset_for_test() noexcept;

}  // namespace banz::core::cg_watch
