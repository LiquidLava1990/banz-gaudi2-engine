// SPDX-License-Identifier: Apache-2.0
#pragma once
// BANZ_CORE_KV_POOL=1 (L4 step 4 hook 3): a bookkeeping only copy of the core KV slot pool beside a serve loop.
// The serve tells it of each row event (banz/core/serve/kv_row_events.hpp); it moves the core extents the same way and
// compares them with the serve's own rows, fed mark and cut floor.
//
// - Faults (the core is LESS strict than the serve, or the rows differ): kRows, kFedMark, kFloor, kSave, kPages (a
//   written row, the rejected draft rows of a tree too, outside the chat's core pages).
// - The known difference (kDraftRows): the core floor or save gate is stricter than the serve's, because the core
//   counts the rejected draft rows that overwrote window ring rows. Logged once, never a stop.
// - Each kind is logged once. OnFault::kStop (tests) aborts at the first fault; kLog (the serve) goes on.
// - A cut the core refuses (kDraftRows) leaves that chat out of the compare until the slot starts a new chat.
// Counts of what was compared go to the log every kReportEvery events and at the end. The copy's pool holds every
// slot's whole context, so it never waits; which pages the serve itself holds is hook 2.
#include "banz/core/kv_slot_pool.hpp"
#include "banz/core/serve/kv_row_events.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace banz::core::serve::kv_mirror {

enum class Diff : uint8_t { kRows = 0, kFedMark = 1, kFloor = 2, kSave = 3, kPages = 4, kDraftRows = 5, kCount = 6 };
enum class OnFault : uint8_t { kLog = 0, kStop = 1 };

inline const char* diff_name(Diff d) noexcept {
    constexpr const char* kNames[] = {"rows differ", "serve fed past the core's high mark",
                                      "core floor below the serve's", "core resumable where the serve saves no window",
                                      "a written row outside the chat's core pages",
                                      "known difference: core stricter (rejected draft rows in the window rings)"};
    const auto i = static_cast<uint8_t>(d);
    return i < static_cast<uint8_t>(Diff::kCount) ? kNames[i] : "unknown";
}

struct MirrorStats {
    uint64_t                                   events    = 0u;
    uint64_t                                   suspended = 0u;  // events of a chat the core refused to follow
    uint64_t                                   chats     = 0u;  // new chats followed
    uint64_t                                   rows      = 0u;  // rows compared, summed over the compared events
    uint64_t                                   left      = 0u;  // chats that left the compare (core refused them)
    std::array<uint64_t, size_t(Diff::kCount)> diffs{};
    uint64_t faults() const noexcept {
        uint64_t n = 0u;
        for (size_t i = 0u; i < size_t(Diff::kDraftRows); ++i) n += diffs[i];
        return n;
    }
    uint64_t of(Diff d) const noexcept { return diffs[size_t(d)]; }
};

// "events E, chats C, rows R, chats left L, events not compared S, differences: rows a, ..." for the log.
inline std::string report(const MirrorStats& s) {
    std::string out = "events " + std::to_string(s.events) + ", chats " + std::to_string(s.chats) + ", rows " +
                      std::to_string(s.rows) + ", chats left " + std::to_string(s.left) + ", events not compared " +
                      std::to_string(s.suspended) + ", differences:";
    for (size_t i = 0u; i < s.diffs.size(); ++i) {
        out += std::string(i == 0u ? " " : ", ") + diff_name(Diff(i)) + " " + std::to_string(s.diffs[i]);
    }
    return out;
}

class ExtentMirror final : public ::banz::core::serve::KvRowEvents {
public:
    using View  = ::banz::core::serve::KvSlotView;
    using Event = ::banz::core::serve::KvRowEvent;

    static constexpr uint64_t kReportEvery = 100000u;  // events between two count lines in the log

    ExtentMirror()                               = default;
    ExtentMirror(const ExtentMirror&)            = delete;
    ExtentMirror& operator=(const ExtentMirror&) = delete;
    ~ExtentMirror() override {
        if (stats_.events > 0u) std::fprintf(stderr, "[CORE_KV] end: %s\n", report(stats_).c_str());
    }

    // `shape` is the model's KV shape; `ring_room` is the serve's own room (max_prefix_truncate_room), so both sides go back by the same rows.
    bool init(const banz::core::KvShape& shape, uint32_t slots, uint32_t positions, uint32_t ring_room, OnFault on_fault, std::string& err) {
        banz::core::KvSlotPoolConfig c{};
        c.shape             = shape;
        c.layout            = {banz::core::LayoutKind::kTensor, 1u};
        c.slots             = slots;
        c.max_tokens        = positions;
        c.guaranteed_tokens = uint64_t(slots) * page_ceil(positions, shape.page_tokens);
        c.ring_room         = ring_room;
        page_tokens_        = shape.page_tokens;
        on_fault_           = on_fault;
        lost_.assign(slots, 0u);
        return pool_.init(c, &err);
    }

    void admitted(uint32_t slot, uint32_t keep, uint32_t tokens) override {
        if (slot >= lost_.size()) return note(Diff::kRows, Event::kAdmit, slot, lost_.size(), slot);
        if (keep == 0u) {
            pool_.clear(slot);
            lost_[slot] = 0u;
            ++stats_.chats;
        } else if (lost_[slot] != 0u) {
            return;
        } else if (keep <= pool_.extent(slot).device_len && !cut(slot, keep)) {
            return;
        }
        admit(Event::kAdmit, slot, tokens);
    }

    void cleared(uint32_t slot, const View& v) override {
        pool_.clear(slot);
        if (slot < lost_.size()) lost_[slot] = 0u;
        check(Event::kClear, slot, v);
    }

    void restored(uint32_t slot, uint32_t tokens, const View& v) override {
        if (live(slot) && !pool_.note_restored(slot, tokens)) {
            note(Diff::kRows, Event::kRestore, slot, pool_.extent(slot).reserved, tokens);
        }
        check(Event::kRestore, slot, v);
    }

    void fed(Event ev, uint32_t slot, uint32_t kept, uint32_t fed_end, const View& v) override {
        if (!live(slot)) return check(ev, slot, v);
        if (!pool_.note_fed(slot, kept, fed_end)) {
            note(Diff::kRows, ev, slot, pool_.extent(slot).reserved, fed_end);
        } else if (!holds(slot, fed_end)) {  // every row the step wrote, the rejected draft rows of a tree too
            note(Diff::kPages, ev, slot, pool_.extent(slot).reserved, fed_end);
        }
        check(ev, slot, v);
    }

    void trimmed(uint32_t slot, uint32_t tokens, const View& v) override {
        if (live(slot)) admit(Event::kTrim, slot, tokens);
        check(Event::kTrim, slot, v);
    }

    void laddered(uint32_t slot, uint32_t floor) override {
        if (live(slot) && !pool_.note_ladder(slot, floor)) note(Diff::kRows, Event::kAdmit, slot, 0u, floor);
    }

    void window(uint32_t slot, uint32_t at, bool serve_saves) override {
        ++stats_.events;
        if (!live(slot) || at == 0u) return;
        const bool                   core_saves = pool_.resumable(slot, at);
        const banz::core::SlotExtent e          = pool_.extent(slot);
        if (core_saves && !serve_saves) note(Diff::kSave, Event::kWindowSave, slot, at, e.floor());
        if (!core_saves && serve_saves) note(Diff::kDraftRows, Event::kWindowSave, slot, e.high_mark, at);
    }

    void check(Event ev, uint32_t slot, const View& v) override {
        ++stats_.events;
        if (slot >= lost_.size()) return note(Diff::kRows, ev, slot, lost_.size(), slot);
        if (lost_[slot] != 0u) return (void)++stats_.suspended;
        const banz::core::SlotExtent e = pool_.extent(slot);
        stats_.rows += v.rows;
        if (stats_.events % kReportEvery == 0u) std::fprintf(stderr, "[CORE_KV] %s\n", report(stats_).c_str());
        if (e.device_len != v.rows) note(Diff::kRows, ev, slot, e.device_len, v.rows);
        if (v.fed > e.high_mark) note(Diff::kFedMark, ev, slot, e.high_mark, v.fed);
        if (e.floor() < v.floor) note(Diff::kFloor, ev, slot, e.floor(), v.floor);
        if (e.floor() > v.floor) note(Diff::kDraftRows, ev, slot, e.floor(), v.floor);
    }

    const MirrorStats&     stats() const noexcept { return stats_; }
    banz::core::SlotExtent extent(uint32_t slot) const noexcept { return pool_.extent(slot); }

private:
    // Frames are bookkeeping only here: nothing is shared, so no row is ever copied.
    struct NoCopy final : banz::core::FrameCopier {
        bool copy(int32_t, int32_t) override { return true; }
    };

    static uint64_t page_ceil(uint32_t tokens, uint64_t page) noexcept { return (uint64_t(tokens) + page - 1u) / page * page; }

    bool live(uint32_t slot) const noexcept { return slot < lost_.size() && lost_[slot] == 0u; }

    // The core holds a page for every row before `end` in `slot`.
    bool holds(uint32_t slot, uint32_t end) const noexcept {
        return end == 0u || pool_.page_frame(slot, (end - 1u) / page_tokens_) != banz::kvpool::kInvalidFrame;
    }

    // The core refused to follow the chat in `slot`: it leaves the compare until the slot starts a new chat.
    void leave(uint32_t slot) noexcept {
        stats_.left += lost_[slot] == 0u ? 1u : 0u;
        lost_[slot] = 1u;
    }

    // The serve cut where the core calls it unsafe: the core is stricter; the chat leaves the compare.
    bool cut(uint32_t slot, uint32_t keep) {
        const banz::core::CutResult got = pool_.cut(slot, keep);
        if (got.ok) return true;
        note(Diff::kDraftRows, Event::kCut, slot, pool_.extent(slot).high_mark, keep);
        leave(slot);
        return false;
    }

    // The copy's pool holds every slot's whole context, so a refusal means the serve reserved outside its own rows.
    void admit(Event ev, uint32_t slot, uint32_t tokens) {
        banz::core::AdmitTicket      ticket = pool_.ticket(slot);
        const banz::core::FeedResult got    = pool_.admit(ticket, tokens, copier_);
        if (got.ok()) return;
        note(Diff::kRows, ev, slot, pool_.extent(slot).device_len, tokens);
        leave(slot);
    }

    void note(Diff d, Event ev, uint32_t slot, uint64_t core, uint64_t serve) {
        ++stats_.diffs[size_t(d)];
        const bool fault = d != Diff::kDraftRows;
        if (!logged_[size_t(d)]) {
            logged_[size_t(d)] = true;
            std::fprintf(stderr, "[CORE_KV] %s %s at %s, slot %u: core %llu, serve %llu (logged once)\n",
                         fault ? "FAULT" : "NOTE", diff_name(d), ::banz::core::serve::row_event_name(ev), slot,
                         static_cast<unsigned long long>(core), static_cast<unsigned long long>(serve));
        }
        if (fault && on_fault_ == OnFault::kStop) {
            std::fprintf(stderr, "[CORE_KV] stop: the core pool and the serve disagree (OnFault::kStop)\n");
            std::abort();
        }
    }

    banz::core::KvSlotPool                 pool_;
    NoCopy                                 copier_;
    std::vector<uint8_t>                   lost_;
    MirrorStats                            stats_;
    std::array<bool, size_t(Diff::kCount)> logged_{};
    uint32_t                               page_tokens_ = 0u;
    OnFault                                on_fault_ = OnFault::kLog;
};

// The copy when `sw` (BANZ_CORE_KV_POOL) is exactly "1", else nullptr; nullptr with `err` set when it cannot start.
inline std::unique_ptr<ExtentMirror> make_mirror(const char* sw, const banz::core::KvShape& shape, uint32_t slots,
                                                 uint32_t positions, uint32_t ring_room, OnFault on_fault, std::string& err) {
    if (sw == nullptr || std::strcmp(sw, "1") != 0) return nullptr;
    auto m = std::make_unique<ExtentMirror>();
    if (m->init(shape, slots, positions, ring_room, on_fault, err)) return m;
    err = "BANZ_CORE_KV_POOL=1: the core pool copy of the serve's rows: " + err;
    return nullptr;
}

}  // namespace banz::core::serve::kv_mirror
