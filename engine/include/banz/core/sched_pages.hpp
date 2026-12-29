#pragma once
// Where a chat's KV pages come from, asked by the core scheduler (banz/core/scheduler.hpp) beside its own page count.
// The scheduler holds a pointer (nullptr: off, nothing is asked). Under BANZ_CORE_SCHED=shadow the scheduler's own
// count still decides; the room is asked for admit, keep and give back and compares. Model free: rows and tokens only.
#include <cstdint>

namespace banz::core::sched {

// Which step (the plans made so far) and which chat a call is about.
struct PageAsk {
    uint64_t step = 0u;
    uint64_t req  = 0u;
    uint32_t slot = 0u;
};

class PageRoom {
public:
    virtual ~PageRoom() = default;
    // A waiting request with a free slot: the scheduler's own count says `fits` for `tokens`.
    virtual void weigh(const PageAsk& at, uint32_t tokens, bool fits) = 0;
    // Seated: `tokens` reserved (prompt, reply and verify room), `kept` prompt rows already on the card (a reuse).
    // `sched_free` is the scheduler's free pages after the seat, -1 when it keeps no page count.
    virtual void admit(const PageAsk& at, uint32_t tokens, uint32_t kept, int64_t sched_free) = 0;
    // A planned span: `rows` rows from row `first`. A room that would refuse it would fail in the middle of a step.
    virtual void covers(const PageAsk& at, uint32_t first, uint32_t rows) = 0;
    // Committed: rows up to `kept` stay, rows up to `fed_end` were written (draft rows included).
    virtual void keep(const PageAsk& at, uint32_t kept, uint32_t fed_end) = 0;
    // Released: the chat's pages go back. `sched_free` as for admit.
    virtual void give_back(const PageAsk& at, int64_t sched_free) = 0;
    // A new scheduler starts from empty slots (a restart, or a rule check's own scheduler).
    virtual void restart() = 0;
    // The scheduler stopped asking because an ask threw (`why`: what it said). Called once; never throws.
    virtual void switched_off(const char* why) noexcept { (void)why; }
};

}  // namespace banz::core::sched
