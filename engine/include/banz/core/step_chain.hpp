#pragma once
// Common core: what a queued chain may write so that throwing it away leaves no trace (owner decision 12-23, sheet
// core/sheets/step_chain.md 6.9). A chain queued on the card runs to its end even when the host throws it away (a chat
// ends, a draft check keeps fewer rows, a join changes the rows), so every state it writes must be one of:
//   ring rows   rows reused modulo their count R and read back over the newest W positions (W <= R). The chain writes
//               only positions at or past the committed length c, and only below c + (R - W) + 1: writing position x
//               reuses the row of x - R, which a later reader at c or past still needs while x - R >= c - W + 1.
//   rows        rows by position without reuse: positions at or past c.
//   parity      two copies; the chain writes only the copy that is not live, and only the next real step makes it live.
//   scratch     declared scratch, read only inside the chain that wrote it.
// Anything else (an accumulator, the live copy, a row below c) is refused. The rule holds for any model and any card
// layout: each card checks its own state the same way.

#include <cstdint>

namespace banz::core::step_chain {

enum class StateKind : uint8_t { kRing = 0u, kRows = 1u, kParity = 2u, kScratch = 3u, kOther = 4u };

struct StateRegion {
    StateKind kind      = StateKind::kOther;
    uint32_t  ring_rows = 0u;  // kRing: R, rows reused modulo this count
    uint32_t  window    = 0u;  // kRing: W, positions a reader reads back, itself included
};

struct QueuedWrite {
    uint64_t position = 0u;  // kRing, kRows: the position written
    uint8_t  copy     = 0u;  // kParity: the copy written (0 or 1)
};

enum class Verdict : uint8_t {
    kAllowed        = 0u,
    kBelowCommitted = 1u,  // a position a real step already kept
    kRingOverrun    = 2u,  // reuses a ring row a later reader still needs
    kLiveCopy       = 3u,  // the parity copy readers use now
    kNotAllowed     = 4u,  // a state outside the rule (an accumulator, any other state)
    kBadRegion      = 5u,  // a ring smaller than its window, or a window of 0
};

// The first position a queued chain may no longer write in a ring of `ring_rows` read over `window` positions with
// `committed` positions kept; 0 for a ring smaller than its window or a window of 0.
inline uint64_t ring_write_end(uint32_t ring_rows, uint32_t window, uint64_t committed) noexcept {
    if (window == 0u || ring_rows < window) return 0u;
    return committed + static_cast<uint64_t>(ring_rows - window) + 1u;
}

inline Verdict check_ring(const StateRegion& r, const QueuedWrite& w, uint64_t committed) noexcept {
    const uint64_t end = ring_write_end(r.ring_rows, r.window, committed);
    if (end == 0u) return Verdict::kBadRegion;
    if (w.position < committed) return Verdict::kBelowCommitted;
    return w.position < end ? Verdict::kAllowed : Verdict::kRingOverrun;
}

// Whether a queued chain may write `w` into region `r`, with `committed` positions kept and parity copy `live_copy`
// in use by readers.
inline Verdict check_write(const StateRegion& r, const QueuedWrite& w, uint64_t committed, uint8_t live_copy) noexcept {
    switch (r.kind) {
        case StateKind::kRing:    return check_ring(r, w, committed);
        case StateKind::kRows:    return w.position < committed ? Verdict::kBelowCommitted : Verdict::kAllowed;
        case StateKind::kParity:  return w.copy == live_copy || w.copy > 1u ? Verdict::kLiveCopy : Verdict::kAllowed;
        case StateKind::kScratch: return Verdict::kAllowed;
        case StateKind::kOther:   break;
    }
    return Verdict::kNotAllowed;
}

inline const char* verdict_name(Verdict v) noexcept {
    switch (v) {
        case Verdict::kAllowed:        return "allowed";
        case Verdict::kBelowCommitted: return "below the committed length";
        case Verdict::kRingOverrun:    return "reuses a ring row a reader still needs";
        case Verdict::kLiveCopy:       return "the live parity copy";
        case Verdict::kNotAllowed:     return "a state outside the discard rule";
        case Verdict::kBadRegion:      return "a ring smaller than its window";
    }
    return "unknown";
}

}  // namespace banz::core::step_chain
