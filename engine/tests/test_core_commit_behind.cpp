// CPU test of the common core's commit behind the check (banz/core/drafts/commit_behind.hpp, BANZ_CORE_DRAFT_BEHIND
// level 1). A fake drafter on 1, 2, 4 and 8 cards runs the same chats two ways: today (the server commits the kept
// rows at the next draft) and behind (every card commits all check rows before the accept; the server's books mark
// them loose after the check and the kept ones committed at the accept, through core Pending). The server's books
// decide what a draft reads, as the drafter's ring does (a row it does not hold is left out); the card decides what is
// there. Refused rows and failed steps carry poison (NaN and infinity taps): a draft that reads one is a fault. The
// words of every draft must be the same both ways on every card: second turns, chats that end, join, are cancelled
// between check and accept, sampled chats, failed steps, 1 to 24 chats. Planted controls must differ.
#include "banz/core/drafts/commit_behind.hpp"

#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

namespace bh = banz::core::drafts::behind;

static int failures = 0;
static void check(bool ok, const std::string& what) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    failures += !ok;
}

static uint64_t mix(uint64_t a, uint64_t b) {
    uint64_t x = a * 0x9E3779B97F4A7C15ULL ^ (b + 0x7F4A7C15ULL + (a << 6) + (a >> 2));
    x ^= x >> 31;
    return x * 0xBF58476D1CE4E5B9ULL;
}

static constexpr uint64_t kNanTap   = 0x7FC0000000000000ULL;  // a refused row's tap: NaN
static constexpr uint64_t kInfTap   = 0x7F80000000000000ULL;  // a failed step's tap: infinity
static constexpr uint64_t kDraftTap = 0x0D0D0D0D0D0D0D0DULL;  // a draft's own row: never committed
static bool poison(uint64_t tap) { return tap == kNanTap || tap == kInfTap || tap == kDraftTap; }

struct Cell {
    uint64_t chat = 0u, position = 0u, tap = 0u;
};

// One card's drafter rings, one ring per slot.
struct Card {
    std::vector<std::vector<Cell>> rings;
    Card(uint32_t slots, uint32_t ring_rows) : rings(slots, std::vector<Cell>(ring_rows)) {}
    void write(uint32_t slot, uint64_t chat, uint64_t position, uint64_t tap) {
        auto& ring = rings[slot];
        ring[position % ring.size()] = Cell{chat, position, tap};
    }
};

// The server's books of one slot's ring: the position each ring row holds committed, -1 for none.
struct Books {
    std::vector<int64_t> held;
    explicit Books(uint32_t ring_rows = 0u) : held(ring_rows, -1) {}
    void mark(uint64_t first, uint32_t n, bool committed) {
        for (uint64_t x = first; x < first + n; ++x) held[x % held.size()] = committed ? int64_t(x) : -1;
    }
    bool holds(uint64_t x) const { return held[x % held.size()] == int64_t(x); }
};

// The tap a check row leaves for `token` at `position` of `chat` (the state the drafter commits).
static uint64_t tap_of(uint64_t chat, uint64_t position, uint64_t token) { return mix(mix(chat, position), token); }
static uint64_t truth(uint64_t chat, uint64_t position) { return mix(chat ^ 0x5151u, position) % 1000u; }

struct Seat {
    bool     on = false;
    uint64_t chat = 0u, committed = 0u;
};

struct World {
    bh::Ring              ring;
    std::vector<Card>     cards;
    std::vector<Books>    books;
    std::vector<Seat>     seats;
    bh::Pending           pending;
    bool                  behind     = false;
    uint32_t              off_by     = 0u;     // planted: the accept moves the committed length this much too far
    bool                  unchecked  = false;  // planted: commit behind without the plan's refusal
    bool                  shifted    = false;  // planted: the card commit writes each tap one position late
    std::vector<uint64_t> words;               // every draft's words, card 0
    uint64_t              mismatches = 0u;     // a card drafting other words than card 0
    uint64_t              poisoned   = 0u;     // drafts that met a poison row
};

static void card_write(World& w, uint32_t slot, uint64_t first, uint32_t n, const std::vector<uint64_t>& taps) {
    for (Card& card : w.cards) {
        for (uint32_t r = 0u; r < n; ++r) card.write(slot, w.seats[slot].chat, first + r, taps[r]);
    }
}

// The words one card's draft of `slot` makes: it computes position `committed` over a window of `window` positions
// with itself included (the core's ring reader), reading back only rows the books hold; 0 on a foreign row.
static uint64_t draft_words(const World& w, const Card& card, uint32_t slot, bool& poisoned) {
    const Seat& seat = w.seats[slot];
    uint64_t    h    = mix(seat.chat, seat.committed);
    const uint64_t from = seat.committed + 1u > w.ring.window ? seat.committed + 1u - w.ring.window : 0u;
    for (uint64_t x = from; x < seat.committed; ++x) {
        if (!w.books[slot].holds(x)) continue;  // left out of the draft's list
        const Cell& c = card.rings[slot][x % card.rings[slot].size()];
        if (c.chat != seat.chat || c.position != x) return 0u;
        poisoned = poisoned || poison(c.tap);
        h = mix(mix(h, x), c.tap);
    }
    return h;
}

// Every live seat drafts: the words are recorded, then the draft writes its own rows (never committed).
static void draft_all(World& w) {
    for (uint32_t s = 0u; s < w.seats.size(); ++s) {
        if (!w.seats[s].on) continue;
        bool           bad   = false;
        const uint64_t first = draft_words(w, w.cards[0], s, bad);
        for (const Card& card : w.cards) w.mismatches += draft_words(w, card, s, bad) != first;
        w.poisoned += bad;
        w.words.push_back(first);
        const uint64_t c = w.seats[s].committed;
        card_write(w, s, c, 5u, std::vector<uint64_t>(5u, kDraftTap));
        w.books[s].mark(c, 5u, false);
    }
}

static void join(World& w, uint32_t slot, uint64_t chat, uint64_t prompt) {
    w.seats[slot] = Seat{true, chat, 0u};
    w.books[slot] = Books(w.ring.ring_rows);
    w.pending.drop(slot);
    std::vector<uint64_t> taps(prompt);
    for (uint64_t p = 0u; p < prompt; ++p) taps[p] = tap_of(chat, p, truth(chat, p));
    card_write(w, slot, 0u, static_cast<uint32_t>(prompt), taps);
    w.books[slot].mark(0u, static_cast<uint32_t>(prompt), true);
    w.seats[slot].committed = prompt;
}

// What happens to one chat in one cycle; the same for both worlds (drawn once from the scenario's generator).
struct Event {
    uint32_t rows = 6u, kept = 1u;
    bool     failed = false, cancelled = false, ends = false;
    uint64_t join_chat = 0u, join_prompt = 0u;
};

static std::vector<uint64_t> check_taps(const Seat& seat, const Event& e) {
    std::vector<uint64_t> taps(e.rows);
    for (uint32_t r = 0u; r < e.rows; ++r) {
        const uint64_t pos = seat.committed + r;
        taps[r]            = e.failed ? kInfTap : (r < e.kept ? tap_of(seat.chat, pos, truth(seat.chat, pos)) : kNanTap);
    }
    return taps;
}

static void cycle_today(World& w, uint32_t slot, const Event& e, const std::vector<uint64_t>& taps) {
    Seat& seat = w.seats[slot];
    if (e.failed || e.cancelled) return;
    card_write(w, slot, seat.committed, e.kept, taps);
    w.books[slot].mark(seat.committed, e.kept, true);
    seat.committed += e.kept;
}

static void settle_behind(World& w, uint32_t slot, const Event& e) {
    Seat&       seat = w.seats[slot];
    bh::Settled s;
    std::string err;
    if (!w.pending.take(slot, seat.committed, e.kept, s, &err)) return check(false, "pending refused a good accept: " + err);
    w.books[slot].mark(seat.committed, e.kept, true);
    seat.committed = s.committed + w.off_by;
}

static void cycle_behind(World& w, uint32_t slot, const Event& e, const std::vector<uint64_t>& taps) {
    Seat&                seat = w.seats[slot];
    const bh::Chat       chat{slot, seat.committed, seat.committed, e.rows};
    const bh::CommitPlan plan = bh::plan_commit({chat}, w.ring, {8u, 16u, 32u, 64u, 128u});
    if (!plan.fallbacks.empty() && !w.unchecked) return cycle_today(w, slot, e, taps);
    // queued behind the check: runs even if the chat goes away
    card_write(w, slot, seat.committed + (w.shifted ? 1u : 0u), e.rows, taps);
    w.books[slot].mark(seat.committed, e.rows, false);   // after the check: every written row is loose
    w.pending.wrote(slot, seat.committed, e.rows);
    if (e.failed || e.cancelled) return;
    settle_behind(w, slot, e);
}

static void apply(World& w, const std::vector<Event>& events) {
    for (uint32_t s = 0u; s < w.seats.size(); ++s) {
        const Event& e = events[s];
        if (w.seats[s].on) {
            const std::vector<uint64_t> taps = check_taps(w.seats[s], e);
            w.behind ? cycle_behind(w, s, e, taps) : cycle_today(w, s, e, taps);
            if (e.ends || e.cancelled) w.seats[s].on = false;
        }
        if (!w.seats[s].on && e.join_chat != 0u) join(w, s, e.join_chat, e.join_prompt);
    }
}

static Event draw_event(std::mt19937_64& g, uint64_t& next_chat, bool sampled) {
    Event e;
    e.rows      = 2u + static_cast<uint32_t>(g() % 7u);  // 2 to 8 rows (a chain of 6, a tree of 8)
    e.kept      = sampled ? 1u + static_cast<uint32_t>(g() % 2u) : 1u + static_cast<uint32_t>(g() % e.rows);
    e.failed    = g() % 23u == 0u;
    e.cancelled = !e.failed && g() % 19u == 0u;
    e.ends      = g() % 17u == 0u;
    if (g() % 3u == 0u) {
        e.join_chat   = next_chat++;
        e.join_prompt = 1u + g() % 300u;
    }
    return e;
}

static std::vector<std::vector<Event>> scenario(uint64_t seed, uint32_t slots, uint32_t cycles) {
    std::mt19937_64                 g(seed);
    uint64_t                        next_chat = 1u;
    std::vector<std::vector<Event>> out(cycles, std::vector<Event>(slots));
    for (auto& cycle : out) {
        for (uint32_t s = 0u; s < slots; ++s) cycle[s] = draw_event(g, next_chat, s % 3u == 2u);
    }
    return out;
}

struct Arm {
    bool     behind = false, unchecked = false, shifted = false;
    uint32_t off_by = 0u;
};

static World run(const std::vector<std::vector<Event>>& sc, uint32_t cards, uint32_t slots, bh::Ring ring, Arm arm) {
    World w;
    w.ring = ring;
    w.behind = arm.behind;
    w.unchecked = arm.unchecked;
    w.shifted = arm.shifted;
    w.off_by = arm.off_by;
    w.cards.assign(cards, Card(slots, ring.ring_rows));
    w.books.assign(slots, Books(ring.ring_rows));
    w.seats.assign(slots, Seat{});
    for (const auto& events : sc) {
        apply(w, events);
        draft_all(w);
    }
    return w;
}

static uint64_t clean_drafts(const World& w) {
    uint64_t n = 0u;
    for (uint64_t x : w.words) n += x != 0u;
    return n;
}

static void test_same_words() {
    const bh::Ring ring{160u, 128u};
    for (uint32_t cards : {1u, 2u, 4u, 8u}) {
        for (uint32_t slots : {1u, 2u, 4u, 8u, 12u, 16u, 24u}) {
            const auto  sc    = scenario(1000u + cards * 31u + slots, slots, 400u);
            const World today = run(sc, cards, slots, ring, Arm{});
            const World bhd   = run(sc, cards, slots, ring, Arm{true});
            const std::string at = std::to_string(cards) + " cards, " + std::to_string(slots) + " chats";
            check(today.words == bhd.words && !today.words.empty(), at + ": the same words as today in every draft");
            check(bhd.mismatches == 0u && today.mismatches == 0u, at + ": every card drafts the same");
            check(clean_drafts(bhd) == bhd.words.size(), at + ": no draft reads a foreign row");
            check(bhd.poisoned == 0u && today.poisoned == 0u, at + ": no draft reads a NaN, infinity or draft row");
        }
    }
}

static void test_planted() {
    const auto  sc    = scenario(77u, 8u, 300u);
    const World today = run(sc, 2u, 8u, bh::Ring{160u, 128u}, Arm{});
    const World off   = run(sc, 2u, 8u, bh::Ring{160u, 128u}, Arm{true, false, false, 1u});
    check(off.words != today.words, "control: an accept one row too far drafts other words");
    const World held = run(sc, 2u, 8u, bh::Ring{160u, 128u}, Arm{true, false, true});
    check(held.words != today.words && held.poisoned > 0u, "control: taps written one position late read poison");
    const World small_ok    = run(sc, 2u, 8u, bh::Ring{130u, 128u}, Arm{true});
    const World small_today = run(sc, 2u, 8u, bh::Ring{130u, 128u}, Arm{});
    const World small_bad   = run(sc, 2u, 8u, bh::Ring{130u, 128u}, Arm{true, true});
    check(small_ok.words == small_today.words, "a ring of 130 over 128: chats that would overrun fall back, same words");
    check(small_bad.words != small_today.words, "control: committing behind without the plan's refusal breaks words");
}

static void test_plan_shape() {
    const bh::Ring ring{160u, 128u};
    std::vector<bh::Chat> chats;
    for (uint32_t s = 0u; s < 16u; ++s) chats.push_back(bh::Chat{s, 100u + s, 100u + s, 6u});
    chats.push_back(bh::Chat{16u, 50u, 49u, 6u});   // below the committed length
    chats.push_back(bh::Chat{17u, 50u, 52u, 6u});   // a gap of uncommitted rows (a suffix turn)
    chats.push_back(bh::Chat{18u, 50u, 50u, 40u});  // reaches past the ring's free rows
    const bh::CommitPlan p = bh::plan_commit(chats, ring, {8u, 16u, 32u, 64u});
    check(p.rows.size() == 96u, "16 chats of 6 rows: 96 rows planned");
    check(p.chunks.size() == 2u && p.chunks[0].plan_rows == 64u && p.chunks[1].count == 32u &&  // size first
              p.chunks[1].plan_rows == 32u, "96 rows: a 64 row launch and a 32 row launch");
    check(p.fallbacks.size() == 3u, "below committed, a gap and a ring overrun fall back to today's flush");
    check(p.rows.size() > 6u && p.rows[6].slot == 1u && p.rows[6].position == 101u && p.rows[6].check_row == 0u,
          "rows in chat order");
    const bh::CommitPlan one = bh::plan_commit({bh::Chat{0u, 10u, 10u, 6u}}, ring, {8u, 16u});
    check(one.chunks.size() == 1u && one.chunks[0].plan_rows == 8u, "1 chat of 6 rows: the 8 row plan");
}

static void test_copy_runs() {
    const bh::Ring       ring{160u, 128u};
    const bh::CommitPlan plan = bh::plan_commit({bh::Chat{3u, 40u, 40u, 3u}, bh::Chat{5u, 70u, 70u, 2u}}, ring, {4u, 8u});
    // launch: slot 5's rows, a fallback chat (slot 9) between, then slot 3's rows
    const std::vector<bh::LaunchRow> launch = {{0u, 5u, 70u}, {1u, 5u, 71u}, {2u, 9u, 10u}, {3u, 3u, 40u},
                                               {4u, 3u, 41u}, {5u, 3u, 42u}};
    std::vector<bh::CopyRun> runs;
    std::string              err;
    const bool ok = bh::copy_runs(launch, plan, 0u, runs, &err);
    check(ok && runs.size() == 2u && runs[0].launch_first == 3u && runs[0].commit_first == 0u && runs[0].count == 3u &&
              runs[1].launch_first == 0u && runs[1].commit_first == 3u && runs[1].count == 2u,
          "copy runs: slot 3 from launch row 3 into commit rows 0 to 2, slot 5 from row 0 into rows 3 and 4");
    check(!bh::copy_runs({{0u, 5u, 70u}}, plan, 0u, runs, &err) && !err.empty(), "a planned row with no tap: refused");
    check(!bh::copy_runs(launch, plan, 1u, runs, &err), "a chunk past the plan: refused");
}

static void test_pending() {
    bh::Pending pend;
    bh::Settled s;
    std::string err;
    pend.wrote(4u, 100u, 6u);
    check(pend.open(4u) && !pend.open(3u), "pending: open for the slot that wrote");
    check(pend.take(4u, 100u, 2u, s, &err) && s.committed == 102u && s.loose_end == 106u && !pend.open(4u),
          "pending: the accept of the same check keeps 100 and 101, 102 to 105 loose, closed");
    check(!pend.take(4u, 100u, 2u, s, &err), "pending: a second settle finds nothing open");
    pend.wrote(4u, 106u, 6u);
    check(!pend.take(4u, 105u, 2u, s, &err) && !err.empty() && !pend.open(4u), "pending: another check is dropped");
    pend.wrote(7u, 10u, 6u);
    pend.drop(7u);
    check(!pend.open(7u), "pending: a join drops the slot");
}

static void test_settle_and_lever() {
    bh::Settled s;
    std::string err;
    check(bh::settle(bh::Chat{0u, 10u, 10u, 6u}, 3u, s, &err) && s.committed == 13u && s.loose_end == 16u,
          "kept 3 of 6: committed 13, loose 13 to 15");
    check(!bh::settle(bh::Chat{0u, 10u, 10u, 6u}, 7u, s, &err) && !err.empty(), "kept 7 of 6 is refused");
    check(bh::reads_clean(bh::Ring{160u, 128u}, bh::Settled{13u, 13u, 16u}), "loose rows clear of the window");
    check(!bh::reads_clean(bh::Ring{130u, 128u}, bh::Settled{13u, 13u, 19u}), "loose rows inside the window");
    uint32_t level = 9u;
    check(bh::parse_level(nullptr, level, &err) && level == 0u, "unset: off");
    check(bh::parse_level("0", level, &err) && level == 0u, "0: off");
    check(bh::parse_level("1", level, &err) && level == 1u, "1: commit behind the check");
    check(!bh::parse_level("2", level, &err) && level == 0u, "2 (not built) is refused and stays off");
    check(!bh::parse_level("on", level, &err), "a word is refused");
}

int main() {
    test_plan_shape();
    test_copy_runs();
    test_pending();
    test_settle_and_lever();
    test_same_words();
    test_planted();
    std::printf("test_core_commit_behind: %d failures\n", failures);
    return failures == 0 ? 0 : 1;
}
