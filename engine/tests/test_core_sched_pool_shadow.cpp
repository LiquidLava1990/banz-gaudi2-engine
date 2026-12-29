// The core KV pool as the core scheduler's page room in shadow (banz/core/sched_pool_room.hpp): the scheduler's own
// count decides, the pool is asked for admit, keep and give back, and every answer that differs is counted.
// - Each recorded schedule (engine/tests/data/sched/*.jsonl, both models) replays with the pool asked: every plan
//   equal to its recording and 0 differences.
// - A pool as small as the scheduler's own count agrees on every seat, wait and release.
// - A pool smaller than the scheduler's count shows the first difference with its step and chat.
// - Below the owner's floor of the layout the pool refuses with the reason.
// - Planted pool faults (a page given back twice, one never given back after a cancel, one page too few after a
//   draft tree, two chats on one page) are each found by name: the audit counts pages from the asks, independent of
//   the pool's own arithmetic. A restart out of balance is a counted difference.
// - The audit reads few pages a step at 16 chats of 200,000 tokens, counted, not timed (it checks the pages an
//   ask touches; whole
//   slots at a seat, a give back, a restart and one slot every few steps).
// - A copy that throws (out of memory or its own error) never reaches the loop: the scheduler keeps every decision,
//   counts the fault, switches the copy off and tells it once; commit_piece and release stay noexcept.
#include "banz/core/sched_pool_room.hpp"
#include "banz/core/sched_trace.hpp"

#include <chrono>
#include <new>
#include <stdexcept>
#include <utility>
#include <cstdio>
#include <string>
#include <vector>

namespace {

namespace sc = banz::core::sched;
namespace tr = banz::core::sched::trace;

int g_fails = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        ++g_fails;
        std::printf("[FAIL] %s\n", what.c_str());
    }
}

sc::PoolRoomSpec spec(uint64_t pool_tokens = 0u, banz::core::LayoutKey layout = {banz::core::LayoutKind::kTensor, 1u}) {
    sc::PoolRoomSpec s{};
    s.shape.page_tokens = 128u;
    s.shape.page_bytes  = 128u * 1000u;
    s.shape.kv_heads    = 1u;
    s.layout            = layout;
    s.pool_tokens       = pool_tokens;
    return s;
}

void test_trace(const char* path) {
    std::vector<tr::Record> recs;
    std::string             why;
    check(tr::load(path, recs, why), std::string(path) + ": " + why);
    if (recs.empty()) return;
    const sc::SchedConfig cfg = tr::config_from(recs.front());
    sc::PoolRoom          events, rules;  // the recorded events' scheduler, and each rule check's own
    check(events.init(cfg, spec(), why) && rules.init(cfg, spec(), why), std::string(path) + " pool: " + why);
    why = tr::replay(recs, &events, &rules);
    for (const sc::PoolRoom* room : {&events, &rules}) {
        const sc::RoomStats& s = room->stats();
        std::printf("%s %s: %s\n", path, room == &events ? "events" : "rules", sc::report(s).c_str());
        check(s.total() == 0u, std::string(path) + ": " + s.first);
    }
    check(why.empty(), std::string(path) + ": plans with the pool asked: " + why);
    check(events.stats().rows + rules.stats().rows > 0u, std::string(path) + ": rows compared");
}

// Four slots, 16 pages of 128 tokens; a chat of 500 + 100 + 16 verify rows takes 5 pages, so three fit at once.
sc::SchedConfig tight() {
    sc::SchedConfig c{};
    c.max_slots     = 4u;
    c.max_positions = 1024u;
    c.page_tokens   = 128u;
    c.pages_total   = 16u;
    c.verify_room   = 16u;
    return c;
}

sc::Request chat(uint64_t id) {
    sc::Request q{};
    q.id         = id;
    q.prompt_len = 500u;
    q.max_tokens = 100u;
    return q;
}

// Plans and commits every piece and one token a writer until no chat reads.
void step_all(sc::Scheduler& s) {
    for (int i = 0; i < 4; ++i) {
        const sc::StepPlan p = s.plan_step();
        for (const sc::PlannedPiece& f : p.pieces) s.commit_piece(f.slot, f.len);
        std::string err;
        for (const sc::PlannedRow& d : p.decodes) {
            check(s.commit_decode(d.slot, err), err);
            s.record_token(d.slot, false);
        }
    }
}

void test_pool_as_small_as_the_count() {
    sc::Scheduler s(tight());
    sc::PoolRoom  room;
    std::string   err;
    check(room.init(tight(), spec(), err), "pool of 16 pages: " + err);
    s.set_page_room(&room);
    for (uint64_t id = 1u; id <= 4u; ++id) s.admit(chat(id));
    check(s.active_count() == 3u && s.queued_count() == 1u, "three seated, the fourth waits for pages");
    step_all(s);
    check(s.release(0u), "first chat released");
    step_all(s);
    check(s.active_count() == 3u && s.queued_count() == 0u, "the fourth seated after the release");
    check(room.free_pages() == 1u, "pool free pages 1, as the count");
    check(room.stats().asks > 10u, "asked at every seat, wait, span, commit and release");
    check(room.stats().total() == 0u, "no difference: " + room.stats().first);
}

void test_first_difference_named() {
    sc::Scheduler s(tight());
    sc::PoolRoom  room;
    std::string   err;
    check(room.init(tight(), spec(10u * 128u), err), "pool of 10 pages: " + err);
    s.set_page_room(&room);
    for (uint64_t id = 1u; id <= 3u; ++id) s.admit(chat(id));
    const sc::RoomStats& st = room.stats();
    check(st.of(sc::RoomDiff::kAdmit) == 1u, "the third seat the pool cannot hold");
    check(st.first.find("step 0 chat 1 slot 0: count: free pages: pool 5, scheduler 11") == 0u,
          "first difference with step and chat: " + st.first);
}

// What the pool holds as the audit reads it, with one planted fault switched on by the test before the ask it
// targets. The audit counts pages from the asks (its own ledger), so each fault shows by its name.
enum class Fault { kNone, kTwice, kNeverBack, kShort, kShared };

class FaultBook final : public sc::PageBook {
public:
    explicit FaultBook(const sc::PageBook& real) : real_(real) {}
    Fault fault = Fault::kNone;

    int32_t frame(uint32_t slot, uint32_t page) const override {
        if (fault == Fault::kNeverBack && slot == 1u && page == 0u) return 12345;  // the cancelled chat's page stays
        if (fault == Fault::kShort && slot == 0u && page == 4u) return banz::kvpool::kInvalidFrame;
        if (fault == Fault::kShared && slot == 1u && page == 0u) return real_.frame(0u, 0u);
        return real_.frame(slot, page);
    }
    uint32_t free_pages() const override {
        const uint32_t real = real_.free_pages();
        if (fault == Fault::kTwice) return real + 1u;  // one page came back a second time
        return fault == Fault::kNeverBack ? real - 1u : real;
    }

private:
    const sc::PageBook& real_;
};

sc::PageAsk ask(uint64_t step, uint64_t req, uint32_t slot) { return sc::PageAsk{step, req, slot}; }

// Two chats of 616 tokens (5 pages each), a prompt of 500, a draft tree of 1 + 5 rows that keeps 2, then the second
// chat is cancelled. `planted` is on from the ask `at` (0 admit, 1 draft keep, 2 give back) onwards.
sc::RoomStats run_with(Fault planted, int at) {
    sc::PoolRoom room;
    std::string  err;
    check(room.init(tight(), spec(), err), "pool for the planted faults: " + err);
    FaultBook book(room.pool_book());
    room.set_book(&book);
    const auto plant = [&](int here) { book.fault = here >= at ? planted : Fault::kNone; };
    plant(0);
    room.admit(ask(0u, 1u, 0u), 616u, 0u, -1);
    room.admit(ask(0u, 2u, 1u), 616u, 0u, -1);
    room.covers(ask(1u, 1u, 0u), 0u, 500u);
    room.keep(ask(1u, 1u, 0u), 500u, 500u);
    room.covers(ask(2u, 1u, 0u), 500u, 6u);
    plant(1);
    room.keep(ask(2u, 1u, 0u), 502u, 506u);
    plant(2);
    room.give_back(ask(3u, 2u, 1u), -1);
    room.restart();
    return room.stats();
}

void test_planted_faults_named() {
    const sc::RoomStats clean = run_with(Fault::kNone, 0);
    check(clean.total() == 0u && clean.restarts == 1u, "no fault planted: 0 differences: " + clean.first);
    const struct {
        Fault       fault;
        int         at;
        sc::RoomDiff kind;
        const char* name;
    } kCases[] = {
        {Fault::kTwice, 2, sc::RoomDiff::kTwice, "given back twice"},
        {Fault::kNeverBack, 2, sc::RoomDiff::kNeverBack, "never given back"},
        {Fault::kShort, 1, sc::RoomDiff::kShort, "too few pages"},
        {Fault::kShared, 0, sc::RoomDiff::kShared, "two chats on one page"},
    };
    for (const auto& c : kCases) {
        const sc::RoomStats st = run_with(c.fault, c.at);
        check(st.of(c.kind) > 0u && st.first.find(c.name) != std::string::npos,
              std::string("planted fault found by name: ") + c.name + ", first: " + st.first);
    }
}

// A restart that leaves a page out of the count is a counted difference, never only a note.
void test_restart_counted() {
    sc::PoolRoom room;
    std::string  err;
    check(room.init(tight(), spec(), err), "pool: " + err);
    FaultBook book(room.pool_book());
    room.set_book(&book);
    room.admit(ask(0u, 1u, 0u), 616u, 0u, -1);
    book.fault = Fault::kTwice;
    room.restart();
    check(room.stats().total() > 0u && room.stats().first.find("restart") != std::string::npos,
          "a restart out of balance is counted: " + room.stats().first);
}

// The audit on the loop thread at 16 chats of 200,000 tokens: each step asks covers and keep for every chat (one
// token, a draft tree of 5). Counted, not timed: a step reads at most 4 pages and the ledger of every slot per ask,
// and one whole slot every kWalkEvery steps (a whole walk of every slot each ask would read 51,200), with 0
// differences.
void test_audit_cost_per_step() {
    constexpr uint32_t kChats = 16u, kKept = 190000u, kSteps = 2000u;
    sc::SchedConfig    c{};
    c.max_slots     = kChats;
    c.max_positions = 204800u;
    sc::PoolRoom room;
    std::string  err;
    check(room.init(c, spec(uint64_t(kChats) * c.max_positions), err), "pool of 16 chats of 204,800: " + err);
    for (uint32_t s = 0u; s < kChats; ++s) room.admit(ask(0u, s + 1u, s), 200064u, kKept, -1);
    const auto start = std::chrono::steady_clock::now();
    for (uint32_t step = 1u; step <= kSteps; ++step) {
        for (uint32_t s = 0u; s < kChats; ++s) {
            const uint32_t len = kKept + step - 1u;
            room.covers(ask(step, s + 1u, s), len, 6u);
            room.keep(ask(step, s + 1u, s), len + 1u, len + 6u);
        }
    }
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
    std::printf("audit cost: %.2f us a step at 16 chats of 200,000 tokens (%s)\n", us / kSteps,
                sc::report(room.stats()).c_str());
    check(room.stats().total() == 0u, "16 long chats: 0 differences: " + room.stats().first);
    const uint64_t slot_pages = (c.max_positions + 127u) / 128u;
    const uint64_t bound      = uint64_t(kChats) * 2u * (4u + kChats) + slot_pages / sc::PageAudit::kWalkEvery + 1u;
    const uint64_t per_step   = room.audit_reads() / kSteps;
    check(per_step <= bound, "the audit reads " + std::to_string(per_step) + " pages and ledger entries a step, at "
                                 "most " + std::to_string(bound));
}

// The copy may never reach the running loop: the hooks of a step stay noexcept.
static_assert(noexcept(std::declval<sc::Scheduler&>().commit_piece(0u, 0u)), "commit_piece is noexcept");
static_assert(noexcept(std::declval<sc::Scheduler&>().release(0u)), "release is noexcept");

// A pool copy that throws at its `throw_at`th ask (out of memory, or any error of its own).
class ThrowingRoom final : public sc::PageRoom {
public:
    ThrowingRoom(int throw_at, bool oom) : throw_at_(throw_at), oom_(oom) {}
    int         asks = 0;
    std::string off_why;

    void weigh(const sc::PageAsk&, uint32_t, bool) override { ask(); }
    void admit(const sc::PageAsk&, uint32_t, uint32_t, int64_t) override { ask(); }
    void covers(const sc::PageAsk&, uint32_t, uint32_t) override { ask(); }
    void keep(const sc::PageAsk&, uint32_t, uint32_t) override { ask(); }
    void give_back(const sc::PageAsk&, int64_t) override { ask(); }
    void restart() override { ask(); }
    void switched_off(const char* why) noexcept override { off_why = why; }

private:
    void ask() {
        if (++asks != throw_at_) return;
        if (oom_) throw std::bad_alloc();
        throw std::runtime_error("the copy's own error");
    }
    int  throw_at_;
    bool oom_;
};

// Every plan of a run of four chats (seat, pieces, tokens, a release, the fourth seated).
std::vector<std::string> run_plans(sc::PageRoom* room, sc::Scheduler& s) {
    s.set_page_room(room);
    std::vector<std::string> plans;
    for (uint64_t id = 1u; id <= 4u; ++id) s.admit(chat(id));
    for (int round = 0; round < 2; ++round) {
        for (int i = 0; i < 4; ++i) {
            const sc::StepPlan p = s.plan_step();
            plans.push_back(std::to_string(p.pieces.size()) + "/" + std::to_string(p.decodes.size()));
            for (const sc::PlannedPiece& f : p.pieces) s.commit_piece(f.slot, f.len);
            std::string err;
            for (const sc::PlannedRow& d : p.decodes) {
                s.commit_decode(d.slot, err);
                s.record_token(d.slot, false);
            }
        }
        s.release(uint32_t(round));
    }
    plans.push_back(std::to_string(s.active_count()) + " " + std::to_string(s.queued_count()));
    return plans;
}

// A copy that throws: the scheduler keeps every decision, counts the fault, asks the copy no more and tells it once.
void test_throwing_copy_switched_off() {
    sc::Scheduler                  plain(tight());
    const std::vector<std::string> want = run_plans(nullptr, plain);
    for (const bool oom : {false, true}) {
        for (const int at : {1, 5, 20}) {
            ThrowingRoom  room(at, oom);
            sc::Scheduler s(tight());
            const std::string tag = std::string(oom ? "out of memory" : "an error") + " at ask " + std::to_string(at);
            check(run_plans(&room, s) == want, tag + ": every plan as without a copy");
            check(s.room_faults() == 1u && room.asks == at, tag + ": one fault counted, the copy asked no more");
            check(!room.off_why.empty(), tag + ": the copy reports itself off: " + room.off_why);
        }
    }
}

void test_owner_floor_refused() {
    sc::PoolRoom room;
    std::string  err;
    check(!room.init(tight(), spec(0u, {banz::core::LayoutKind::kTensor, 4u}), err) &&
              err.find("1638400") != std::string::npos,
          "TP4 below the owner's floor refused with the reason: " + err);
}

}  // namespace

int main(int argc, char** argv) {
    test_pool_as_small_as_the_count();
    test_first_difference_named();
    test_owner_floor_refused();
    test_planted_faults_named();
    test_restart_counted();
    test_audit_cost_per_step();
    test_throwing_copy_switched_off();
    for (int i = 1; i < argc; ++i) test_trace(argv[i]);
    check(argc > 1, "recorded schedules given");
    std::printf("test_core_sched_pool_shadow: %d recordings, %d failures\n", argc - 1, g_fails);
    return g_fails == 0 ? 0 : 1;
}
