#pragma once
// The core KV slot pool (banz/core/kv_slot_pool.hpp) as the core scheduler's page room (banz/core/sched_pages.hpp),
// in shadow: the scheduler's own count decides; the pool is asked for admit, keep and give back and every answer
// that differs is counted by kind. After every ask the page audit (banz/core/sched_page_audit.hpp) holds the pages
// the pool holds against its own ledger from the asks: a page given back twice, one never given back, too few pages
// for the seat or the rows written (the rejected draft rows of a tree too), two chats on one page. The first
// difference is kept with its step and chat; report() gives the counts beside what was compared. Model free: the
// shape and the card layout come from the caller's spec; the owner's floor of the layout applies (KvSlotPool::init
// refuses a smaller pool, with why).
#include "banz/core/kv_slot_pool.hpp"
#include "banz/core/sched_page_audit.hpp"
#include "banz/core/sched_pages.hpp"
#include "banz/core/scheduler.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <string>

namespace banz::core::sched {

struct RoomStats {
    uint64_t                                       asks     = 0u;
    uint64_t                                       chats    = 0u;  // seats compared
    uint64_t                                       rows     = 0u;  // planned rows compared
    uint64_t                                       restarts = 0u;
    bool                                           off      = false;  // the scheduler stopped asking: an ask threw
    std::array<uint64_t, size_t(RoomDiff::kKinds)> diffs{};
    std::string                                    first;  // "step S chat R slot X: what", empty while none
    uint64_t total() const noexcept {
        uint64_t n = 0u;
        for (const uint64_t d : diffs) n += d;
        return n;
    }
    uint64_t of(RoomDiff d) const noexcept { return diffs[size_t(d)]; }
};

// "asks A, chats C, rows R, differences D (admit a, ...)", and the first difference when there is one.
inline std::string report(const RoomStats& s) {
    std::string out = "asks " + std::to_string(s.asks) + ", chats " + std::to_string(s.chats) + ", rows " +
                      std::to_string(s.rows) + ", restarts " + std::to_string(s.restarts) + ", differences " +
                      std::to_string(s.total()) + " (";
    for (size_t i = 0u; i < s.diffs.size(); ++i) {
        out += std::string(i == 0u ? "" : ", ") + room_diff_name(RoomDiff(i)) + " " + std::to_string(s.diffs[i]);
    }
    return out + ")" + (s.off ? "; OFF, an ask threw (see the [CORE_SCHED] pool copy off line)" : "") +
           (s.first.empty() ? "" : "; first " + s.first);
}

// The pool of the shadow: `pool_tokens` 0 means the scheduler's own page count, or every slot's whole context when
// it keeps none.
struct PoolRoomSpec {
    KvShape   shape{};
    LayoutKey layout{};
    uint64_t  pool_tokens = 0u;
};

class PoolRoom final : public PageRoom {
public:
    PoolRoom() : real_(pool_), note_([this](RoomDiff d, const std::string& what) { note(d, at_, what); }) {}
    PoolRoom(const PoolRoom&)            = delete;
    PoolRoom& operator=(const PoolRoom&) = delete;

    bool init(const SchedConfig& sched, const PoolRoomSpec& spec, std::string& err) {
        if (sched.page_tokens != 0u && sched.page_tokens != spec.shape.page_tokens) {
            return (err = "page room: the scheduler's page_tokens differ from the spec's", false);
        }
        cfg_.shape             = spec.shape;
        cfg_.layout            = spec.layout;
        cfg_.slots             = sched.max_slots;
        cfg_.max_tokens        = sched.max_positions;
        cfg_.guaranteed_tokens = spec.pool_tokens > 0u ? spec.pool_tokens : default_tokens(sched, spec.shape);
        cfg_.max_passes        = 0u;  // the scheduler's queue is in arrival order
        page_tokens_           = std::max(spec.shape.page_tokens, 1u);
        if (!pool_.init(cfg_, &err)) return false;
        audit_.init(cfg_.slots, pages_of(cfg_.max_tokens), pool_.free_pages());
        return true;
    }

    // Every slot given back at once; the audit checks the balance. It cannot fail, a page left out is counted.
    uint64_t audit_reads() const noexcept { return audit_.reads(); }  // the audit's cost, counted

    void restart() override {
        ++stats_.restarts;
        for (uint32_t s = 0u; s < cfg_.slots; ++s) pool_.clear(s);
        audit_.restart(book(), [this](RoomDiff d, const std::string& what) {
            note_where(d, "restart " + std::to_string(stats_.restarts), what);
        });
    }

    void weigh(const PageAsk& at, uint32_t tokens, bool fits) override {
        ++stats_.asks;
        const bool pool_fits = pages_of(tokens) <= pool_.free_pages();
        if (pool_fits != fits) note(RoomDiff::kWeigh, at, "pool fits " + yes(pool_fits) + ", scheduler " + yes(fits));
    }

    void admit(const PageAsk& at, uint32_t tokens, uint32_t kept, int64_t sched_free) override {
        ++stats_.asks;
        ++stats_.chats;
        pool_.clear(at.slot);
        audit_.seat(at.slot, 0u);
        AdmitTicket      ticket = pool_.ticket(at.slot);
        const FeedResult got    = pool_.admit(ticket, tokens, copier_);
        if (!got.ok()) return note(RoomDiff::kAdmit, at, std::to_string(tokens) + " tokens: " + got.reason);
        if (kept > 0u && !pool_.note_restored(at.slot, kept)) {
            note(RoomDiff::kAdmit, at, "the pool takes no " + std::to_string(kept) + " kept rows");
        }
        audit_.seat(at.slot, pages_of(tokens));
        audit_.check_slot(book(), at.slot, noter(at));  // a seat: the whole slot
        audit_.balance(book(), note_);
        count(at, sched_free);
    }

    void covers(const PageAsk& at, uint32_t first, uint32_t rows) override {
        ++stats_.asks;
        stats_.rows += rows;
        const SlotExtent e = pool_.extent(at.slot);
        if (first != e.device_len) {
            return note(RoomDiff::kCovers, at, "span from row " + std::to_string(first) + ", pool rows " +
                                                   std::to_string(e.device_len));
        }
        const FeedResult got = pool_.prepare_feed(at.slot, rows);
        if (!got.ok()) {
            return note(RoomDiff::kCovers, at, std::to_string(rows) + " rows from " + std::to_string(first) + ": " +
                                                   got.reason + " (reserved " + std::to_string(e.reserved) + ")");
        }
        audit_.need(at.slot, pages_of(first + rows));
        span(at, first / page_tokens_, pages_of(first + rows));
    }

    void keep(const PageAsk& at, uint32_t kept, uint32_t fed_end) override {
        ++stats_.asks;
        if (!pool_.note_fed(at.slot, kept, fed_end)) {
            note(RoomDiff::kKeep, at, "kept " + std::to_string(kept) + " fed " + std::to_string(fed_end) +
                                          ", pool rows " + std::to_string(pool_.extent(at.slot).device_len));
        }
        audit_.need(at.slot, pages_of(fed_end));  // every row the step wrote
        span(at, kept > 0u ? (kept - 1u) / page_tokens_ : 0u, pages_of(fed_end));
    }

    // The scheduler stopped asking after an ask threw; the report says so (no allocation here).
    void switched_off(const char*) noexcept override { stats_.off = true; }

    void give_back(const PageAsk& at, int64_t sched_free) override {
        ++stats_.asks;
        pool_.clear(at.slot);
        audit_.give_back(book(), at.slot, noter(at));  // the whole slot and the balance
        count(at, sched_free);
    }

    const RoomStats& stats() const noexcept { return stats_; }
    uint32_t         free_pages() const { return pool_.free_pages(); }
    // What the audit reads: the pool itself unless a test puts a book with planted faults in front of it.
    const PageBook&  pool_book() const noexcept { return real_; }
    void             set_book(const PageBook* book) noexcept { book_ = book; }

private:
    // Frames are bookkeeping only here: nothing is shared, so no row is ever copied.
    struct NoCopy final : FrameCopier {
        bool copy(int32_t, int32_t) override { return true; }
    };

    class PoolBook final : public PageBook {
    public:
        explicit PoolBook(const KvSlotPool& pool) : pool_(pool) {}
        int32_t  frame(uint32_t slot, uint32_t page) const override { return pool_.page_frame(slot, page); }
        uint32_t free_pages() const override { return pool_.free_pages(); }

    private:
        const KvSlotPool& pool_;
    };

    static uint64_t default_tokens(const SchedConfig& sched, const KvShape& shape) noexcept {
        const uint64_t pt = std::max(shape.page_tokens, 1u);
        if (sched.pages_total > 0u) return uint64_t(sched.pages_total) * pt;
        return uint64_t(sched.max_slots) * ((uint64_t(sched.max_positions) + pt - 1u) / pt) * pt;
    }

    uint32_t        pages_of(uint32_t tokens) const noexcept { return (tokens + page_tokens_ - 1u) / page_tokens_; }
    const PageBook& book() const noexcept { return book_ != nullptr ? *book_ : real_; }
    // The note of the audit for the ask `at` (one callable for every ask, no allocation on the loop thread).
    const AuditNote& noter(const PageAsk& at) {
        at_ = at;
        return note_;
    }
    // The pages one ask touched, and once a step the balance and the next slot walk of the audit.
    void span(const PageAsk& at, uint32_t first_page, uint32_t end_page) {
        audit_.check_span(book(), at.slot, first_page, end_page, noter(at));
        if (at.step == last_step_) return;
        last_step_ = at.step;
        audit_.tick(book(), at.step, note_);
        audit_.balance(book(), note_);
    }

    static std::string yes(bool b) { return b ? "yes" : "no"; }

    void count(const PageAsk& at, int64_t sched_free) {
        if (sched_free >= 0 && int64_t(pool_.free_pages()) != sched_free) {
            note(RoomDiff::kCount, at, "free pages: pool " + std::to_string(pool_.free_pages()) + ", scheduler " +
                                           std::to_string(sched_free));
        }
    }

    void note(RoomDiff d, const PageAsk& at, const std::string& what) {
        note_where(d, "step " + std::to_string(at.step) + " chat " + std::to_string(at.req) + " slot " +
                          std::to_string(at.slot), what);
    }

    void note_where(RoomDiff d, const std::string& where, const std::string& what) {
        ++stats_.diffs[size_t(d)];
        if (stats_.first.empty()) stats_.first = where + ": " + room_diff_name(d) + ": " + what;
    }

    KvSlotPoolConfig cfg_{};
    KvSlotPool       pool_;
    PoolBook         real_;
    const PageBook*  book_ = nullptr;
    PageAudit        audit_;
    PageAsk          at_{};  // the ask the audit notes belong to
    AuditNote        note_;
    uint64_t         last_step_ = ~uint64_t(0);
    NoCopy           copier_;
    RoomStats        stats_;
    uint32_t         page_tokens_ = 1u;
};

}  // namespace banz::core::sched
