// CPU tests of DeepSeek's commit behind the check (tools/banz_dsv41_session.hpp draft_behind over core drafts/commit_behind.hpp,
// BANZ_CORE_DRAFT_BEHIND=1): which chats of a check are planned, and the drafter ring's books on the real classes
// (dw::MtpRing, dw::MtpTapLog, mtp_commit_runs, compute_kv_rollback_plan) moved two ways: today (the tap log holds
// the check rows, the next draft's flush commits the kept ones) and behind (no tap row logged, the books loose after
// the check, the kept rows committed at the accept through core Pending). Every draft's lists (MtpRing::draft_lists:
// the ring rows it reads) must be the same both ways, with second turns, ends, joins, cancels, sampled chats, failed
// steps and 1 to 24 chats; a planted books error must differ.
#include "banz/core/ab_turns.hpp"
#include "banz_dsv41_session.hpp"
#include "banz/dsv41_driver.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace db = banz::dsv41::draft_behind;
namespace bh = banz::core::drafts::behind;
namespace dw = banz::dsv41;

namespace {

int g_fail = 0;
int g_pass = 0;

void check(bool ok, const std::string& what) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    (ok ? g_pass : g_fail) += 1;
}

struct Row {  // the fields of serve::BatchRow the plan reads
    uint32_t        slot_id = 0u;
    int32_t         position = 0;
    bool            want_logits = false, want_greedy = true, want_topk = false, want_tap = true;
    int32_t         rope_position = -1;
    uint32_t        tree_meta = 0u;
    const uint16_t* embed = nullptr;
    int32_t         ladder_end = 0;
};

std::vector<Row> verify_rows(uint32_t slot, int32_t p, uint32_t n) {
    std::vector<Row> out;
    for (uint32_t r = 0u; r < n; ++r) out.push_back(Row{slot, p + int32_t(r)});
    return out;
}

void append(std::vector<Row>& to, const std::vector<Row>& from) { to.insert(to.end(), from.begin(), from.end()); }

void test_plan_step() {
    std::vector<Row> rows;
    append(rows, verify_rows(0u, 100, 6));               // a verify: planned
    append(rows, verify_rows(1u, 200, 6));               // ring does not hold 199: a gap, today's path
    std::vector<Row> tree = verify_rows(2u, 300, 6);
    tree[3].tree_meta = 0x0301u;                         // a tree row: today's path
    append(rows, tree);
    std::vector<Row> piece = verify_rows(3u, 0, 40);
    for (Row& w : piece) w.want_greedy = false;
    piece.back().want_greedy = true;                     // a prompt piece (one pick at its end): today's path
    append(rows, piece);
    append(rows, verify_rows(4u, 50, 1));                // one row: no drafts to verify
    append(rows, verify_rows(5u, 0, 6));                 // a verify from position 0: planned
    const auto held = [](uint32_t slot, int32_t pos) { return slot != 1u && pos >= 0; };
    const db::StepPlan sp = db::plan_step(db::kBehind, rows, held);
    check(sp.planned(0u) && sp.planned(5u) && sp.chats.size() == 2u, "plan: the plain verifies of slots 0 and 5");
    check(!sp.planned(1u) && !sp.planned(2u) && !sp.planned(3u) && !sp.planned(4u),
          "plan: a gap, a tree, a prompt piece and a one row step keep today's path");
    check(sp.plan.rows.size() == 12u && sp.plan.chunks.size() == 1u && sp.plan.chunks[0].plan_rows == 16u,
          "plan: 12 rows on the 16 row commit plan");
    std::vector<Row> many;
    for (uint32_t s = 0u; s < 24u; ++s) append(many, verify_rows(s, 1000, 6));
    const db::StepPlan sp24 = db::plan_step(db::kBehind, many, held);
    check(sp24.chats.size() == 23u && sp24.plan.rows.size() == 138u && sp24.plan.chunks.size() == 2u,
          "plan: 24 chats (slot 1 has a gap): 138 rows in a 128 and a 10 row launch");
}

struct Fed {  // the fields of session::TapRow the launch plan reads
    uint32_t row = 0u, slot = 0u;
    int32_t  position = 0;
};

void test_launch_plan() {
    std::vector<Row> rows;
    append(rows, verify_rows(0u, 100, 6));
    append(rows, verify_rows(1u, 200, 6));
    append(rows, verify_rows(2u, 300, 1));  // not planned
    const db::StepPlan sp = db::plan_step(db::kBehind, rows, [](uint32_t, int32_t) { return true; });
    std::vector<Fed> first, second;
    for (uint32_t r = 0u; r < 13u; ++r) {
        const Row& w = rows[r];
        (r < 9u ? first : second).push_back(Fed{r < 9u ? r : r - 9u, w.slot_id, w.position});
    }
    std::vector<bh::LaunchRow> launch;
    bh::CommitPlan             local;
    std::string                err;
    const bool ok1 = db::launch_plan(db::kBehind, first, sp, launch, local, err);
    check(ok1 && local.rows.size() == 9u && launch.size() == 9u && local.chunks.size() == 1u,
          "launch plan: slot 0 whole and slot 1's first 3 rows in the first launch");
    const bool ok2 = db::launch_plan(db::kBehind, second, sp, launch, local, err);
    check(ok2 && local.rows.size() == 3u && launch.size() == 3u && local.rows[0].position == 203u,
          "launch plan: slot 1's last 3 rows in the second launch, from position 203; the unplanned row left out");
    std::vector<bh::CopyRun> runs;
    check(ok2 && bh::copy_runs(launch, local, 0u, runs, &err) && runs.size() == 1u && runs[0].launch_first == 0u &&
              runs[0].count == 3u,
          "launch plan: the second launch's rows copy as one run");
    std::vector<Fed> holey = first;
    holey.erase(holey.begin() + 2);  // slot 0 misses position 102
    check(!db::launch_plan(db::kBehind, holey, sp, launch, local, err) && err.find("slot 0") != std::string::npos,
          "launch plan: a part with a hole is refused with the slot named");
}

constexpr uint32_t kWidth = 4u;  // tap row width of the test log (the real one is 15,360)

struct Slot {
    dw::MtpRing    ring;
    dw::MtpTapLog  taps{kWidth, dw::mtp::kDefaultMtpRingSize};
    bool           on = false;
    int32_t        p = 0;  // the next draft's position (the committed length)
    uint64_t       chat = 0u;
};

using Books = db::Books<Fed, dw::MtpRing>;

struct World {
    std::unique_ptr<Books>        books;  // the crew's books (banz/core/session/behind_books.hpp) in place of the hand kept ones
    std::vector<Slot>             slots;
    bh::Pending                   pending;
    bool                          behind = false;
    bool                          planted = false;  // books that forget the accept (kept rows never committed)
    std::vector<std::vector<int32_t>> lists;
    uint64_t                      lost = 0u;
};

void put_taps(Slot& s, int32_t first, uint32_t n) {
    for (uint32_t r = 0u; r < n; ++r) {
        const uint16_t v = uint16_t((s.chat * 131u + uint64_t(first) + r) & 0xFFFFu);
        const uint16_t row[kWidth] = {v, v, v, v};
        s.taps.put(first + int32_t(r), std::span<const uint16_t>(row, kWidth));
    }
}

// A draft at s.p: the flush commits the logged rows the ring lacks, the lists are recorded, the draft rows written.
void draft(World& w, Slot& s) {
    for (const auto& [first, n] : dw::mtp_commit_runs(s.ring, s.taps, s.p, 128u)) s.ring.committed(first, n);
    std::vector<int32_t> meta, list;
    std::string          err;
    if (!s.ring.draft_lists(s.p, 5u, 160u, meta, list, &err)) check(false, "draft lists: " + err);
    list.insert(list.end(), meta.begin(), meta.end());
    w.lists.push_back(std::move(list));
    s.ring.drafted(s.p, 5u);
}

struct Event {
    uint32_t kept = 1u;
    bool     failed = false, cancelled = false, ends = false, join = false;
    uint32_t prompt = 0u;
};

// The settle of CardDrafter::settle_rows (ring take back of the drafted rows past the kept, tap log cut), then the
// commit behind's books.
void settle(World& w, uint32_t slot, Slot& s, uint32_t kept) {
    const dw::mtp::KvRollbackPlan cut =
        dw::mtp::compute_kv_rollback_plan(uint32_t(s.p), std::min(kept, 5u), 5u, s.ring.window(), s.ring.ring());
    if (cut.valid) s.ring.taken_back(cut);
    s.taps.truncate_from(s.p + int32_t(kept));
    if (w.books) {
        w.books->accept(slot, s.p, kept);
        w.lost = w.books->counters().lost;
    } else if (w.behind) {
        bh::Settled st;
        std::string err;
        if (!w.pending.take(slot, uint64_t(s.p), kept, st, &err)) {
            ++w.lost;
        } else if (!w.planted) {
            db::settled(s.ring, st, uint64_t(s.p));
        }
    }
    s.p += int32_t(kept);
}

void check_step(World& w, uint32_t slot, Slot& s, const Event& e) {
    const uint32_t rows = 6u;
    if (w.books) {
        const std::vector<Row> check_rows = verify_rows(slot, s.p, rows);
        w.books->plan(check_rows, w.behind);
        if (!w.books->unplanned(std::vector<Fed>(rows, Fed{0u, slot, 0})).empty()) put_taps(s, s.p, rows);
        w.books->after(!e.failed);
    } else if (w.behind) {
        const db::StepPlan sp = db::plan_step(db::kBehind, verify_rows(slot, s.p, rows),
                                              [&s](uint32_t, int32_t pos) { return s.ring.holds(pos); });
        if (sp.planned(slot)) {
            db::after_check(s.ring, sp.chats[0]);
            w.pending.wrote(slot, uint64_t(s.p), rows);
        } else {
            put_taps(s, s.p, rows);
        }
    } else {
        put_taps(s, s.p, rows);
    }
    if (e.failed || e.cancelled) {
        s.on = false;  // a failed step ends its chat; a cancel drops it before the accept
        return;
    }
    settle(w, slot, s, e.kept);
    if (e.ends) s.on = false;
}

void join(World& w, uint32_t slot, uint64_t chat, uint32_t prompt) {
    Slot& s = w.slots[slot];
    s.ring.reset();
    s.taps.reset();
    w.pending.drop(slot);
    if (w.books) w.books->drop(slot);
    s.on = true, s.p = int32_t(prompt), s.chat = chat;
    put_taps(s, 0, prompt);  // the prompt's rows are logged by the tap sink as today
}

// `turns`: the commit behind is on in every other pair of cycles (BANZ_CORE_AB, a b b a in blocks of one).
World run(const std::vector<std::vector<Event>>& sc, uint32_t n, bool behind, bool planted, bool turns = false, bool crew_books = false) {
    World w;
    w.behind = behind, w.planted = planted;
    w.slots.resize(n);
    if (crew_books) {
        w.books = std::make_unique<Books>(db::kBehind, [slots = w.slots.data()](uint32_t k) { return &slots[k].ring; });
    }
    uint64_t chat = 1u;
    uint64_t block = 0u;
    for (const auto& cycle : sc) {
        if (turns) w.behind = banz::core::ab::side_of(0u, block++) != 0u;
        for (uint32_t s = 0u; s < n; ++s) {
            if (!w.slots[s].on && cycle[s].join) join(w, s, chat++, cycle[s].prompt);
            if (w.slots[s].on) draft(w, w.slots[s]);
        }
        for (uint32_t s = 0u; s < n; ++s) {
            if (w.slots[s].on) check_step(w, s, w.slots[s], cycle[s]);
        }
    }
    return w;
}

std::vector<std::vector<Event>> scenario(uint64_t seed, uint32_t n, uint32_t cycles) {
    std::mt19937_64                 g(seed);
    std::vector<std::vector<Event>> out(cycles, std::vector<Event>(n));
    for (auto& cycle : out) {
        for (uint32_t s = 0u; s < n; ++s) {
            Event& e    = cycle[s];
            const bool sampled = s % 3u == 2u;
            e.kept      = sampled ? 1u + uint32_t(g() % 2u) : 1u + uint32_t(g() % 6u);
            e.failed    = g() % 29u == 0u;
            e.cancelled = !e.failed && g() % 23u == 0u;
            e.ends      = g() % 19u == 0u;
            e.join      = g() % 3u == 0u;
            e.prompt    = 1u + uint32_t(g() % 400u);
        }
    }
    return out;
}

void test_books_same_lists() {
    for (uint32_t n : {1u, 2u, 4u, 8u, 12u, 16u, 24u}) {
        const auto  sc    = scenario(500u + n, n, 300u);
        const World today = run(sc, n, false, false);
        const World bhd   = run(sc, n, true, false);
        const std::string at = std::to_string(n) + " chats";
        check(!today.lists.empty() && today.lists == bhd.lists, at + ": every draft reads the same ring rows as today");
        check(bhd.lost == 0u, at + ": every accept finds its open check");
    }
    for (uint32_t n : {1u, 4u, 16u}) {
        const auto  sc    = scenario(700u + n, n, 300u);
        const World turns = run(sc, n, true, false, true);
        check(turns.lists == run(sc, n, false, false).lists && turns.lost == 0u,
              std::to_string(n) + " chats: taking turns with today's flush, every draft reads the same ring rows");
    }
    for (uint32_t n : {1u, 8u, 24u}) {
        const auto  sc   = scenario(900u + n, n, 300u);
        const World hand = run(sc, n, true, false);
        const World crew = run(sc, n, true, false, false, true);
        const auto& ct   = crew.books->counters();
        check(crew.lists == hand.lists && crew.lost == 0u && ct.checks > 0u && ct.settled > 0u && ct.settled <= ct.chats && ct.loose == 6u * ct.chats,
              std::to_string(n) + " chats: the crew's books move every ring as the hand kept ones");
        const World off = run(sc, n, false, false, false, true);
        check(off.lists == run(sc, n, false, false).lists && off.books->counters().checks == 0u,
              std::to_string(n) + " chats: the crew's books off are today's flush");
    }
    const auto  sc      = scenario(91u, 8u, 300u);
    const World today   = run(sc, 8u, false, false);
    const World planted = run(sc, 8u, true, true);
    check(planted.lists != today.lists, "control: books that forget the accept read fewer ring rows");
}

// Which tap rows a server still reads during a check: a planned chat's rows stay on the card, everybody else's do not.
void test_books_unplanned() {
    Books b(db::kBehind, [](uint32_t) -> dw::MtpRing* { return nullptr; });
    std::vector<Row> rows = verify_rows(0u, 0, 6);  // from position 0: planned
    append(rows, verify_rows(1u, 200, 6));          // no ring that holds 199: not planned
    std::vector<Fed> fed;
    for (uint32_t i = 0u; i < rows.size(); ++i) fed.push_back(Fed{i, rows[i].slot_id, rows[i].position});
    b.plan(rows, /*drafts=*/true);
    const std::vector<Fed> left = b.unplanned(fed);
    check(b.step().planned(0u) && left.size() == 6u && left.front().slot == 1u && left.back().slot == 1u,
          "books: only the rows of the chat that is not planned are left to the server");
    b.after(true);
    check(b.unplanned(fed).size() == 12u, "books: after the check every row is the server's again");
    b.plan(rows, /*drafts=*/false);
    check(!b.step().any() && b.unplanned(fed).size() == 12u, "books: a step without drafts plans nothing");
}

// After a check the planned rows are loose in the chat's ring, whatever it held there; the accept holds the kept ones.
void test_books_loose_until_accept() {
    dw::MtpRing ring;
    ring.committed(0, 6u);  // an older state of the same rows
    Books b(db::kBehind, [&ring](uint32_t) { return &ring; });
    b.plan(verify_rows(0u, 0, 6), /*drafts=*/true);
    b.after(true);
    check(!ring.holds(0) && !ring.holds(5), "books: no row of a check is held before its accept");
    b.accept(0u, 0, 2u);
    check(ring.holds(0) && ring.holds(1) && !ring.holds(2), "books: the accept holds the kept rows and no other");
}

}  // namespace

int main() {
    setenv(bh::kLever, "1", 1);  // the crew's books ask the switch; read once
    test_plan_step();
    test_launch_plan();
    test_books_same_lists();
    test_books_unplanned();
    test_books_loose_until_accept();
    std::printf("test_dsv41_draft_behind: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
