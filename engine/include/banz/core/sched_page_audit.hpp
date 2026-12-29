#pragma once
// The page audit of the pool shadow (banz/core/sched_pool_room.hpp): a ledger of the pages each chat must hold,
// counted from the scheduler's asks alone (seat, span, written rows, give back), held against what the pool holds as
// read back through a PageBook. It never uses the pool's own arithmetic, so a pool fault shows by name:
//   given back twice       more free pages than the ledger leaves free
//   never given back       a chat given back still holds pages, a chat holds more than it needs, or fewer pages
//                          free than the ledger leaves
//   too few pages          a chat holds fewer pages than its seat or its written rows need
//   two chats on one page  one frame held by two slots
// Cost on the loop thread: an ask checks only the pages it touched and the two at the edge of the ledger; whole
// slots are walked at a seat, a give back, a restart and one slot every kWalkEvery steps, so every fault is named
// at the latest at its give back. Model free.
#include "banz/core/kv_page_pool.hpp"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

namespace banz::core::sched {

enum class RoomDiff : uint8_t {
    kAdmit     = 0,  // the scheduler seated a chat the pool would not admit
    kWeigh     = 1,  // the scheduler and the pool disagree whether a waiting request fits
    kCovers    = 2,  // a planned span the pool would refuse: it would fail in the middle of a step
    kKeep      = 3,  // committed rows the pool refuses
    kCount     = 4,  // free pages differ from the scheduler's own count
    kTwice     = 5,  // the audit: a page given back twice
    kNeverBack = 6,  // the audit: a page never given back
    kShort     = 7,  // the audit: a chat holds too few pages
    kShared    = 8,  // the audit: two chats on one page
    kKinds     = 9,
};

inline const char* room_diff_name(RoomDiff d) noexcept {
    constexpr const char* kNames[] = {"admit",           "weigh",         "covers",
                                      "keep",            "count",         "given back twice",
                                      "never given back", "too few pages", "two chats on one page"};
    const auto i = static_cast<uint8_t>(d);
    return i < static_cast<uint8_t>(RoomDiff::kKinds) ? kNames[i] : "unknown";
}

// What the pool holds, read back for the audit: the frame of a slot's page (kvpool::kInvalidFrame when none) and
// the free page count.
class PageBook {
public:
    virtual ~PageBook()                                      = default;
    virtual int32_t  frame(uint32_t slot, uint32_t page) const = 0;
    virtual uint32_t free_pages() const                        = 0;
};

using AuditNote = std::function<void(RoomDiff, const std::string&)>;

class PageAudit {
public:
    static constexpr uint64_t kWalkEvery = 32u;  // steps between two whole slot walks (one slot, round robin)

    void init(uint32_t slots, uint32_t slot_pages, uint32_t total_pages) {
        need_.assign(slots, 0u);
        seen_.assign(slots, std::vector<int32_t>(slot_pages, kvpool::kInvalidFrame));
        owner_.clear();
        slot_pages_  = slot_pages;
        total_pages_ = total_pages;
    }

    // A new chat in `slot` needs `pages` pages.
    void seat(uint32_t slot, uint32_t pages) {
        if (slot >= need_.size()) return;
        drop(slot);
        need_[slot] = pages;
    }
    // The chat in `slot` needs at least `pages` pages from now on (a span planned, rows written).
    void need(uint32_t slot, uint32_t pages) {
        if (slot < need_.size()) need_[slot] = std::max(need_[slot], pages);
    }

    // Every page of `slot` against the ledger: as many pages as its chat needs, none held by another slot.
    void check_slot(const PageBook& book, uint32_t slot, const AuditNote& note) {
        if (!inside(slot, note)) return;
        uint32_t held = 0u;
        for (uint32_t p = 0u; p < slot_pages_; ++p) held += take(slot, p, book.frame(slot, p), note) ? 1u : 0u;
        const std::string of = "slot " + std::to_string(slot) + " holds " + std::to_string(held) +
                               " pages, the ledger " + std::to_string(need_[slot]);
        if (held < need_[slot]) note(RoomDiff::kShort, of);
        if (held > need_[slot]) note(RoomDiff::kNeverBack, of);
    }

    // Only what one ask touched: the pages of rows [first, end) and the two pages at the edge of the ledger (its
    // last page held, the next one not).
    void check_span(const PageBook& book, uint32_t slot, uint32_t first_page, uint32_t end_page,
                    const AuditNote& note) {
        if (!inside(slot, note)) return;
        for (uint32_t p = first_page; p < std::min(end_page, slot_pages_); ++p) {
            if (!take(slot, p, book.frame(slot, p), note)) {
                note(RoomDiff::kShort, "page " + std::to_string(p) + " not held");
            }
        }
        const uint32_t n = need_[slot];
        if (n > 0u && !take(slot, n - 1u, book.frame(slot, n - 1u), note)) {
            note(RoomDiff::kShort, "the ledger's last page " + std::to_string(n - 1u) + " not held");
        }
        if (n < slot_pages_ && take(slot, n, book.frame(slot, n), note)) {
            note(RoomDiff::kNeverBack, "page " + std::to_string(n) + " held past the ledger's " + std::to_string(n));
        }
    }

    // Once a step: every kWalkEvery steps the next slot is walked whole, so a fault an ask cannot touch shows too.
    void tick(const PageBook& book, uint64_t step, const AuditNote& note) {
        if (step == last_step_ || need_.empty()) return;
        last_step_ = step;
        if (++steps_ % kWalkEvery != 0u) return;
        walk_next_ = (walk_next_ + 1u) % uint32_t(need_.size());
        check_slot(book, walk_next_, note);
    }

    // Pages read and ledger entries summed so far: the audit's cost, counted.
    uint64_t reads() const noexcept { return reads_; }

    void give_back(const PageBook& book, uint32_t slot, const AuditNote& note) {
        seat(slot, 0u);
        check_slot(book, slot, note);
        balance(book, note);
    }

    void restart(const PageBook& book, const AuditNote& note) {
        for (uint32_t s = 0u; s < need_.size(); ++s) {
            seat(s, 0u);
            check_slot(book, s, note);
        }
        balance(book, note);
    }

    // Free pages against the ledger: the pool's total less every page a chat needs.
    void balance(const PageBook& book, const AuditNote& note) {
        reads_ += need_.size();
        uint64_t held = 0u;
        for (const uint32_t n : need_) held += n;
        const int64_t expect = int64_t(total_pages_) - int64_t(held);
        const int64_t free   = int64_t(book.free_pages());
        if (free == expect) return;
        const std::string what = "free pages " + std::to_string(free) + ", the ledger " + std::to_string(expect);
        note(free > expect ? RoomDiff::kTwice : RoomDiff::kNeverBack, what);
    }

private:
    bool inside(uint32_t slot, const AuditNote& note) const {
        if (slot < need_.size()) return true;
        note(RoomDiff::kShort, "slot " + std::to_string(slot) + " outside the pool");
        return false;
    }

    // Records that page `p` of `slot` is held in `frame` (none for kInvalidFrame); true when held. A frame another
    // slot holds is two chats on one page.
    bool take(uint32_t slot, uint32_t p, int32_t frame, const AuditNote& note) {
        ++reads_;
        int32_t& seen = seen_[slot][p];
        if (seen != frame) {
            release(slot, seen);
            seen = frame;
            if (frame != kvpool::kInvalidFrame) claim(slot, frame, note);
        }
        return frame != kvpool::kInvalidFrame;
    }

    void claim(uint32_t slot, int32_t frame, const AuditNote& note) {
        const auto [it, fresh] = owner_.emplace(frame, slot);
        if (!fresh && it->second != slot) {
            note(RoomDiff::kShared, "frame " + std::to_string(frame) + " of slot " + std::to_string(slot) +
                                        " is held by slot " + std::to_string(it->second));
        }
    }

    void release(uint32_t slot, int32_t frame) {
        const auto it = owner_.find(frame);
        if (it != owner_.end() && it->second == slot) owner_.erase(it);
    }

    // Forgets every frame `slot` was seen to hold (a new chat, or one given back).
    void drop(uint32_t slot) {
        for (int32_t& f : seen_[slot]) {
            if (f != kvpool::kInvalidFrame) release(slot, f);
            f = kvpool::kInvalidFrame;
        }
    }

    std::vector<uint32_t>                 need_;   // pages each slot's chat needs, from the asks
    std::vector<std::vector<int32_t>>     seen_;   // the frame each page of each slot was last seen in
    std::unordered_map<int32_t, uint32_t> owner_;  // frame to the slot holding it
    uint32_t                              slot_pages_  = 0u;
    uint32_t                              total_pages_ = 0u;
    uint64_t                              last_step_   = ~uint64_t(0);
    uint64_t                              steps_       = 0u;
    uint32_t                              walk_next_   = 0u;
    uint64_t                              reads_       = 0u;
};

}  // namespace banz::core::sched
