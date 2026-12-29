// test_core_prefix_stops: the model free rules of stops inside a prompt (banz/core/prefix_stops.hpp): which stops a
// prompt saves, which goes first when room is short, who waits for whom on the state of the read line (a reader
// cancelled, failed or hung leaves no waiter behind, a wait has a bound, a chat faster alone reads itself), a host
// simulation of the read line (the measured mixed case of two beginnings, and one beginning), and when a copy from
// another slot may run.
#include "banz/core/prefix_stops.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace st = banz::core::stops;

int g_failed = 0;

void check(bool ok, const std::string& what) {
    if (!ok) ++g_failed;
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
}

std::string list(const std::vector<size_t>& v) {
    std::string s;
    for (const size_t x : v) s += (s.empty() ? "" : ",") + std::to_string(x);
    return "[" + s + "]";
}

// `n` tokens 0, 1, 2, ... with the token at `diverge` changed (none when past the end).
std::vector<int32_t> prompt(size_t n, size_t diverge = SIZE_MAX) {
    std::vector<int32_t> t(n);
    for (size_t i = 0u; i < n; ++i) t[i] = int32_t(i % 5000u) + (i == diverge ? 100000 : 0);
    return t;
}

// The beginning `n` tokens long of one family `tag` (two tags differ from the first token on).
std::vector<int32_t> beginning(size_t n, int32_t tag) {
    std::vector<int32_t> t = prompt(n);
    for (int32_t& x : t) x += tag * 1000000;
    return t;
}

// A beginning with chat `i`'s own question of 52 tokens after it.
std::vector<int32_t> with_question(std::vector<int32_t> t, uint64_t i) {
    for (int32_t k = 0; k < 52; ++k) t.push_back(int32_t(900000u + i * 100u) + k);
    return t;
}

struct Row {
    uint64_t    seq_len;
    std::string checkpoint_id;
    uint64_t    last_use_tick;
};

// The test line: one prompt at a time, the fewest rows left first, pieces of 4,096 rows at 6 rows a ms, stalled after
// 4 pieces without a move. Numbers of the test, not of a model.
constexpr st::Line kLine{st::Order::kShortestFirst, 4096u, 6.0, 4.0 * 4096.0 / 6.0};

st::Reader reader(uint64_t req, std::vector<int32_t> t, std::vector<size_t> stops, size_t pos, double moved_ms = 0.0) {
    return st::Reader{req, std::move(t), std::move(stops), pos, moved_ms};
}

st::Late late_at(const std::vector<int32_t>& t, double now_ms) {
    return st::Late{t.data(), t.size(), 999999u, 0.0, 0.0, now_ms};
}

// Today's rule (5e79a14), kept as the measure the new one is held against: the wait so far plus the rows left to a
// reader's stop at full speed against the late chat's own rows, as if every reader stood first in line.
size_t today_stop(const st::Board& board, const std::vector<int32_t>& late, double waited_ms) {
    size_t       best   = 0u;
    const double own_ms = double(late.size()) / kLine.rows_per_ms;
    for (const auto& [slot, r] : board.readers()) {
        const size_t shared = st::shared_tokens(r.tokens.data(), r.tokens.size(), late.data(), late.size());
        for (const size_t s : r.stops) {
            const bool   inside  = s > r.pos && s <= shared && s < late.size();
            const double wait_ms = double(inside ? s - r.pos : 0u) / kLine.rows_per_ms;
            if (inside && waited_ms + wait_ms < own_ms && s > best) best = s;
        }
    }
    return best;
}

bool today_waits(const st::Board& board, const std::vector<int32_t>& late, double waited_ms) {
    return today_stop(board, late, waited_ms) != 0u;
}

// The 5e79a14 glue on today's rule: a chat asks once a pass, reads itself for good once the rule says so, and a chat
// let through is seen only once it is seated.
class TodayRule {
public:
    bool waits(uint64_t req, const std::vector<int32_t>& t, const std::vector<size_t>&, double now_ms) {
        const auto it = asks_.try_emplace(req, Ask{now_ms, false}).first;
        if (it->second.reads) return false;
        const size_t stop = today_stop(board_, t, now_ms - it->second.since_ms);
        it->second.reads  = stop == 0u;
        return stop != 0u;
    }
    void       left_queue(uint64_t req) { asks_.erase(req); }
    st::Board& board() { return board_; }

private:
    struct Ask {
        double since_ms;
        bool   reads;
    };
    st::Board               board_;
    std::map<uint64_t, Ask> asks_;
};

class NewRule {
public:
    bool waits(uint64_t req, const std::vector<int32_t>& t, const std::vector<size_t>& stops, double now_ms) {
        return holds_.ask(req, t, stops, kLine, now_ms).stop != 0u;
    }
    void       left_queue(uint64_t req) { holds_.left_queue(req); }
    st::Board& board() { return holds_.board(); }

private:
    st::Holds holds_;
};

struct SimChat {
    uint64_t             id;
    std::vector<int32_t> tokens;
    double               arrive_ms;
};

struct SimRun {
    std::map<uint64_t, double> first_ms;   // first token, from the chat's arrival
    std::map<uint64_t, size_t> start_row;  // the row its own reading began at (0: it read its whole beginning)

    // Of chats from, from + step, ...: how many read from row 0, and the last first token.
    size_t full_reads(const std::vector<SimChat>& c, size_t from, size_t step) const {
        size_t n = 0u;
        for (size_t i = from; i < c.size(); i += step) n += start_row.at(c[i].id) == 0u ? 1u : 0u;
        return n;
    }
    double last_ms(const std::vector<SimChat>& c, size_t from, size_t step) const {
        double m = 0.0;
        for (size_t i = from; i < c.size(); i += step) m = std::max(m, first_ms.at(c[i].id));
        return m;
    }
};

struct SimSeat {
    const SimChat*      chat = nullptr;
    size_t              pos  = 0u;
    std::vector<size_t> stops;
};

// The read line on the host, around the rule as the serve loop runs it: a pass asks every queued chat (once a chat is
// seated) before it seats any, a seated chat starts from the deepest saved stop inside its beginning and plans its
// stops, then one piece of the reader with the fewest rows left is read; landing on a stop saves it; the last piece
// gives the first token and frees the seat. Rows over the line's speed are the clock. `chats` go by arrival.
template <class Rule>
class Sim {
public:
    Sim(Rule& rule, const std::vector<SimChat>& chats, const st::Line& line, uint32_t seats)
        : rule_(rule), chats_(chats), line_(line), seats_(seats) {}

    SimRun run() {
        while (run_.first_ms.size() < chats_.size()) {
            while (next_ < chats_.size() && chats_[next_].arrive_ms <= now_) queue_.push_back(&chats_[next_++]);
            if (reading() == 0u && queue_.empty()) {
                now_ = chats_[next_].arrive_ms;
                continue;
            }
            pass();
            read_piece();
        }
        return run_;
    }

private:
    size_t reading() const {
        return size_t(std::count_if(seats_.begin(), seats_.end(), [](const SimSeat& s) { return s.chat != nullptr; }));
    }
    std::vector<size_t> stops_of(const std::vector<int32_t>& t, size_t from, bool keep) {
        std::vector<uint64_t>     h = st::piece_hashes(t.data(), t.size());
        const std::vector<size_t> s = st::pick(st::candidates(t.size(), from), h, seen_);
        if (keep) seen_.add(std::move(h));
        return s;
    }
    void pass() {
        std::vector<const SimChat*> let;
        size_t                      free = seats_.size() - reading();
        const bool                  busy = reading() > 0u;
        for (auto it = queue_.begin(); it != queue_.end() && free > 0u;) {
            if (busy && rule_.waits((*it)->id, (*it)->tokens, stops_of((*it)->tokens, 0u, false), now_)) {
                ++it;
                continue;
            }
            let.push_back(*it);
            it = queue_.erase(it);
            --free;
        }
        for (const SimChat* c : let) seat(c);
    }
    void seat(const SimChat* c) {
        rule_.left_queue(c->id);
        const size_t slot = size_t(std::find_if(seats_.begin(), seats_.end(), [](const SimSeat& s) {
                                       return s.chat == nullptr;
                                   }) - seats_.begin());
        const size_t from = restore_row(c->tokens);
        seats_[slot]      = SimSeat{c, from, stops_of(c->tokens, from, true)};
        run_.start_row[c->id] = from;
        rule_.board().seat(uint32_t(slot), reader(c->id, c->tokens, seats_[slot].stops, from, now_));
    }
    size_t restore_row(const std::vector<int32_t>& t) const {
        size_t best = 0u;
        for (const auto& [tokens, depth] : saved_) {
            const bool inside = depth < t.size() && st::shared_tokens(tokens->data(), tokens->size(), t.data(),
                                                                      t.size()) >= depth;
            if (inside) best = std::max(best, depth);
        }
        return best;
    }
    void read_piece() {
        size_t slot = seats_.size();
        for (size_t i = 0u; i < seats_.size(); ++i) {
            if (seats_[i].chat != nullptr && (slot == seats_.size() || left(i) < left(slot))) slot = i;
        }
        SimSeat&     s    = seats_[slot];
        const size_t rows = std::min<size_t>(line_.piece, left(slot));
        now_ += double(rows) / line_.rows_per_ms;
        s.pos += rows;
        if (std::find(s.stops.begin(), s.stops.end(), s.pos) != s.stops.end()) saved_.emplace_back(&s.chat->tokens, s.pos);
        rule_.board().moved(uint32_t(slot), s.pos, now_);
        if (left(slot) > 0u) return;
        run_.first_ms[s.chat->id] = now_ - s.chat->arrive_ms;
        rule_.board().gone(uint32_t(slot), now_);
        s = SimSeat{};
    }
    size_t left(size_t slot) const { return seats_[slot].chat->tokens.size() - seats_[slot].pos; }

    Rule&                                                        rule_;
    const std::vector<SimChat>&                                  chats_;
    st::Line                                                     line_;
    std::vector<SimSeat>                                         seats_;
    std::deque<const SimChat*>                                   queue_;
    std::vector<std::pair<const std::vector<int32_t>*, size_t>> saved_;
    st::Seen                                                     seen_;
    SimRun                                                       run_;
    size_t                                                       next_ = 0u;
    double                                                       now_  = 0.0;
};

template <class Rule>
SimRun simulate(Rule& rule, const std::vector<SimChat>& chats, const st::Line& line, uint32_t seats) {
    return Sim<Rule>(rule, chats, line, seats).run();
}

void check_candidates() {
    check(st::candidates(4096u, 0u).empty() && st::candidates(3000u, 0u).empty(),
          "a beginning shorter than a piece has no stop");
    const auto c = st::candidates(39300u, 0u);
    check(c == std::vector<size_t>{4096u, 8192u, 16384u, 32768u, 36864u}, "39,300 tokens: pieces 1, 2, 4, 8, 9 " + list(c));
    check(st::candidates(39300u, 16384u) == std::vector<size_t>{32768u, 36864u}, "only stops past where reading starts");
    check(st::candidates(4097u, 0u) == std::vector<size_t>{4096u}, "one row past a piece: one stop");
}

void check_pick() {
    const auto  t = prompt(39300u);
    const auto  h = st::piece_hashes(t.data(), t.size());
    st::Seen    none;
    const auto  cold = st::pick(st::candidates(t.size(), 0u), h, none);
    check(cold == std::vector<size_t>{32768u, 36864u}, "no history: the two deepest " + list(cold));
    st::Seen seen;
    for (int i = 0; i < 20; ++i) {
        const auto other = prompt(9000u, 4100u);  // shares one whole piece
        seen.add(st::piece_hashes(other.data(), other.size()));
    }
    const auto warm = st::pick(st::candidates(t.size(), 0u), h, seen);
    check(warm == std::vector<size_t>{4096u, 36864u}, "20 prompts began with the same piece: it outweighs depth " + list(warm));
    for (int i = 0; i < 70; ++i) seen.add({});
    check(seen.count(h, 1u) == 0u, "the history keeps only the last 64 prompts");
}

// Diverging one token before, at and after a stop: only a beginning that holds every row of the stop waits for it.
void check_diverge() {
    const size_t stop = 36864u;
    st::Board    board;
    board.seat(0u, st::Reader{1u, prompt(39263u), {32768u, stop}, 20000u});
    const struct {
        size_t      at;
        size_t      want;
        const char* name;
    } cases[] = {{stop - 1u, 32768u, "one token before the stop"}, {stop, stop, "at the stop"},
                 {stop + 1u, stop, "one token after the stop"}};
    for (const auto& c : cases) {
        const auto late = prompt(39290u, c.at);
        const size_t got = st::wait_for(board, late_at(late, 0.0), kLine).stop;
        check(got == c.want, std::string(c.name) + ": waits for " + std::to_string(got));
    }
}

void check_wait_rules() {
    const auto   late_t = prompt(39290u, 39263u);
    const st::Late late = late_at(late_t, 0.0);
    st::Board    board;
    board.seat(3u, reader(7u, prompt(39263u), {32768u, 36864u}, 8192u));
    check(st::wait_for(board, late, kLine).stop == 36864u, "a live reader of the same beginning: wait for its deepest stop");
    board.moved(3u, 36864u, 0.0);
    const st::Decision past = st::wait_for(board, late, kLine);
    check(past.stop == 0u && past.why == st::Why::kStopSaved, "the reader is past every stop: start from the saved one");
    board.moved(3u, 20000u, 0.0);
    board.gone(3u, 0.0);  // killed in the middle
    check(st::wait_for(board, late, kLine).why == st::Why::kNoStop, "the reader is killed in the middle: read itself");
    board.seat(3u, reader(8u, prompt(39263u), {36864u}, 4096u));
    const auto short_t = prompt(5000u);
    check(st::wait_for(board, late_at(short_t, 0.0), kLine).stop == 0u,
          "a late chat shorter than the stop never waits for it");
    st::Board behind;
    behind.seat(1u, reader(9u, prompt(39263u, 30000u), {32768u, 36864u}, 1000u));
    check(st::wait_for(behind, late, kLine).stop == 0u, "the reader's stops lie past the shared part: read");
    const st::Line none{};
    check(st::wait_for(board, late, none).why == st::Why::kNoLine, "no line given (no speed): never wait");
}

// The reader is cancelled or fails (the loop takes it off the board), or hangs (the line stops moving): the waiting
// chat goes at its next ask. A wait past its bound ends whatever the line says.
void check_reader_lost() {
    const auto beginning = prompt(39263u);
    const auto late_t    = prompt(39290u, 39263u);
    for (const char* how : {"cancelled", "fails"}) {
        st::Holds h;
        h.board().seat(1u, reader(5u, beginning, {32768u, 36864u}, 4096u));
        check(h.ask(20u, late_t, {}, kLine, 0.0).stop == 36864u, std::string("the reader that is later ") + how + ": wait");
        h.board().gone(1u, 600.0);
        const st::Decision d = h.ask(20u, late_t, {}, kLine, 700.0);
        check(d.stop == 0u && d.ended && d.why == st::Why::kNoStop, std::string("the reader ") + how + ": go at once");
    }
    st::Holds h;
    h.board().seat(1u, reader(5u, beginning, {32768u, 36864u}, 4096u));
    check(h.ask(21u, late_t, {}, kLine, 0.0).stop == 36864u, "a reader that will hang: wait");
    check(h.ask(21u, late_t, {}, kLine, kLine.stall_ms).stop == 36864u, "no move for the whole stall window: still wait");
    const st::Decision hung = h.ask(21u, late_t, {}, kLine, kLine.stall_ms + 1.0);
    check(hung.stop == 0u && hung.why == st::Why::kStopped, "no move past the stall window: the line hangs, go");
    st::Board b;
    b.seat(1u, reader(5u, beginning, {36864u}, 4096u));
    st::Late  late   = late_at(late_t, 0.0);
    const st::Decision d0 = st::wait_for(b, late, kLine);
    late.bound_ms    = st::wait_bound_ms(d0.self_ms, kLine);
    late.waited_ms   = late.bound_ms;
    late.now_ms      = late.bound_ms;
    b.moved(1u, 8192u, late.now_ms);  // the line moves, only slowly
    const st::Decision over = st::wait_for(b, late, kLine);
    check(d0.stop == 36864u && over.stop == 0u && over.why == st::Why::kBound,
          "the bound is twice its own read time at its first ask plus the stall window: " +
              std::to_string(int(late.bound_ms)) + " ms, then it reads itself");
}

// A late chat with a much shorter prompt than the reader's: at the head of the line the reader's stop is as soon as
// its own read (a tie waits, it saves the card a read); behind another read the shorter chat goes ahead and reads
// itself, where today's rule had it wait.
void check_shorter_late() {
    const auto long_t = prompt(39263u);
    const auto late_t = prompt(5000u, 4500u);  // shares 4,500 tokens: the stop 4,096
    st::Board  head;
    head.seat(1u, reader(5u, long_t, {4096u, 36864u}, 0u, 0.0));
    const st::Decision at_head = st::wait_for(head, late_at(late_t, 0.0), kLine);
    check(at_head.stop == 4096u, "the reader at the head of the line: wait for 4,096 (" +
                                    std::to_string(int(at_head.wait_ms)) + " against " +
                                    std::to_string(int(at_head.self_ms)) + " ms)");
    st::Board behind = head;
    behind.seat(2u, reader(6u, prompt(20000u, 0u), {}, 0u, 0.0));  // a read of 20,000 rows goes before the reader
    const st::Decision d = st::wait_for(behind, late_at(late_t, 0.0), kLine);
    check(d.stop == 0u && d.why == st::Why::kSelfSooner, "the reader behind a longer read: the short chat reads itself");
    check(today_waits(behind, late_t, 0.0), "today's rule waits there (it counts the reader as first in line)");
}

// A late chat that is really faster alone: the reader of its beginning is far from a deep stop behind another read
// the late chat would go ahead of.
void check_faster_alone() {
    st::Board  board;
    board.seat(1u, reader(5u, prompt(39263u), {32768u, 36864u}, 0u, 0.0));
    board.seat(2u, reader(6u, prompt(37000u, 0u), {}, 0u, 0.0));
    const auto late_t = prompt(36900u);  // shares all 36,900 tokens with the reader: the stop 36,864 is inside
    const st::Decision d = st::wait_for(board, late_at(late_t, 0.0), kLine);
    check(d.stop == 0u && d.why == st::Why::kSelfSooner && d.self_ms < d.wait_ms,
          "faster alone: " + std::to_string(int(d.self_ms)) + " ms against " + std::to_string(int(d.wait_ms)) +
              " ms waiting");
    check(today_waits(board, late_t, 0.0), "today's rule waits for 36,864 there");
    st::Line turns = kLine;
    turns.order    = st::Order::kTakeTurns;
    check(st::wait_for(board, late_at(late_t, 0.0), turns).stop != 0u,
          "with every read taking turns the late chat would share the line too: it waits");
}

// Chats let through in one pass stand on the board before any is seated: the second chat of a new beginning waits
// for the first; a chat that leaves the queue takes its entry along; an entry not seated in the stall window holds
// nobody.
void check_coming() {
    const auto p = prompt(15952u);
    st::Holds  h;
    const st::Decision first = h.ask(1u, p, {8192u, 12288u}, kLine, 0.0);
    check(first.stop == 0u && first.first && h.board().coming().size() == 1u, "the first chat is let through");
    const st::Decision second = h.ask(2u, prompt(15960u), {}, kLine, 1.0);
    check(second.stop == 12288u, "the second chat of the same beginning waits for the first one's stop");
    check(h.ask(1u, p, {8192u, 12288u}, kLine, 2.0).stop == 0u, "a chat let through never waits for itself");
    h.left_queue(1u);
    check(h.board().coming().empty() && h.asked() == 1u, "left the queue: its entry is gone");
    st::Holds late;
    (void)late.ask(1u, p, {8192u, 12288u}, kLine, 0.0);
    check(late.ask(2u, prompt(15960u), {}, kLine, kLine.stall_ms + 1.0).stop == 0u,
          "a chat let through but not seated within the stall window holds nobody");
}

// One beginning: 8 chats of a 39K beginning arrive together; the beginning is read once.
void check_sim_one_beginning() {
    std::vector<SimChat> chats;
    for (uint64_t i = 0u; i < 8u; ++i) chats.push_back({i + 1u, with_question(prompt(39220u), i), i == 0u ? 0.0 : 1.0});
    NewRule        rule;
    const SimRun   run = simulate(rule, chats, kLine, 8u);
    check(run.full_reads(chats, 0u, 1u) == 1u, "one beginning, 8 chats: read once, " +
                                                    std::to_string(run.full_reads(chats, 0u, 1u)) + " full reads");
    check(run.last_ms(chats, 0u, 1u) < 2.0 * 39272.0 / kLine.rows_per_ms,
          "last first token " + std::to_string(int(run.last_ms(chats, 0u, 1u))) + " ms, under two reads");
}

// The measured mixed case (card 7, 12-23 11:5x): 4 chats of beginning A, 4 of beginning B (15,952 tokens), the first
// A alone, the other 7 a moment later while it reads. Today's rule reads B four times (B's chats are let through in
// one pass, the later ones give up on a reader in line behind A); the right one reads each beginning once.
void check_sim_mixed() {
    std::vector<SimChat> chats;
    const auto a = beginning(15900u, 1), b = beginning(15900u, 2);
    for (uint64_t i = 0u; i < 4u; ++i) {
        chats.push_back({10u + 2u * i, with_question(a, i), i == 0u ? 0.0 : 1.0});
        chats.push_back({11u + 2u * i, with_question(b, i), 1.0});
    }
    TodayRule      today;
    NewRule        right;
    const SimRun   old = simulate(today, chats, kLine, 8u);
    const SimRun   now = simulate(right, chats, kLine, 8u);
    const size_t   old_b = old.full_reads(chats, 1u, 2u), now_b = now.full_reads(chats, 1u, 2u);
    check(old_b == 4u, "today's rule reads B " + std::to_string(old_b) + " times (the card read it 4 times)");
    check(now_b == 1u && now.full_reads(chats, 0u, 2u) == 1u, "the right rule reads A and B once each (B " +
                                                                  std::to_string(now_b) + ")");
    check(now.last_ms(chats, 0u, 1u) < old.last_ms(chats, 0u, 1u),
          "last first token " + std::to_string(int(now.last_ms(chats, 0u, 1u))) + " ms against today's " +
              std::to_string(int(old.last_ms(chats, 0u, 1u))) + " ms");
}

void check_victims() {
    st::Book book;
    std::vector<Row> rows{{36864u, "a", 1u}, {4096u, "b", 2u}, {32768u, "c", 3u}};
    for (const auto& r : rows) book.saved(r.checkpoint_id);
    check(st::pick_victim(rows, book) == 1u, "the stop saving the least reading goes first");
    book.hit("b", 1u);
    book.hit("b", 2u);
    check(book.shared("b") && st::pick_victim(rows, book) == 2u, "a stop two chats shared is kept");
    book.hit("c", 3u);
    book.hit("c", 3u);
    check(!book.shared("c"), "one chat twice is not shared");
    book.hit("a", 4u);
    book.hit("a", 5u);
    book.hit("c", 6u);
    check(st::pick_victim(rows, book) == 0u, "pool full of shared stops: the oldest goes");
    check(st::pick_victim(std::vector<Row>{}, book) == 0u, "no entries: none");
    book.evicted("a");
    book.lost(2u);
    const std::string line = book.line(2u);
    check(line == "[PREFIX-STOPS] saved 3, hits 7, shared 2, evicted 1, lost with their slot 2, held 2",
          "the log line: " + line);
}

void check_copy() {
    const banz::core::KvTokenBytes kv{10u, 2u, 256u, 8u};
    st::CopyAsk a{0u, 1u, 8u, 131072u, 36864u, 39263u, kv, 256u, 8u};
    check(st::copy_refusal(a).empty(), "two slots, rows inside a slot block, written, the layout's widths: copy");
    check(st::copy_bytes(a) == 36864ull * 2ull * 10ull * (256ull + 8ull), "bytes: rows x K and V of every layer");
    st::CopyAsk b = a;
    b.donor_written = 30000u;
    check(!st::copy_refusal(b).empty(), "the donor has not written every row: " + st::copy_refusal(b));
    b = a;
    b.copy_quant = 128u;  // a copy written for another layout
    check(!st::copy_refusal(b).empty(), "the copy's K width differs from the layout: " + st::copy_refusal(b));
    b = a;
    b.copy_scale = 4u;
    check(!st::copy_refusal(b).empty(), "the copy's scale width differs from the layout: " + st::copy_refusal(b));
    b = a;
    b.kv = banz::core::KvTokenBytes{};
    check(!st::copy_refusal(b).empty(), "no layout: " + st::copy_refusal(b));
    b = a;
    b.rows = 131073u;
    b.donor_written = 140000u;
    check(!st::copy_refusal(b).empty(), "more rows than a slot block: " + st::copy_refusal(b));
    b = a;
    b.dst = 8u;
    check(!st::copy_refusal(b).empty(), "a target past the slots: " + st::copy_refusal(b));
    b = a;
    b.dst = 0u;
    check(!st::copy_refusal(b).empty(), "a slot onto itself: " + st::copy_refusal(b));
}

}  // namespace

// Room beyond the places while a hold rule is on: all the server would send (any number of chats can wait on one
// reader; the server caps it at its max_inflight), none for one place or none; the ready line's field is empty at 0, so
// a runner without holds sends the bytes it sent before.
void check_queue_room() {
    check(st::queue_room(8u) == st::kQueueRoomAll && st::queue_room(16u) == st::kQueueRoomAll, "queue room: all");
    check(st::queue_room(1u) == 0u && st::queue_room(0u) == 0u, "queue room: none for one place or none");
    check(st::queue_room_field(0u).empty(), "queue room: no field at 0");
    check(st::queue_room_field(7u) == ",\"queue_room\":7", "queue room: the field");
}

int main() {
    check_candidates();
    check_pick();
    check_diverge();
    check_wait_rules();
    check_reader_lost();
    check_shorter_late();
    check_faster_alone();
    check_coming();
    check_sim_one_beginning();
    check_sim_mixed();
    check_queue_room();
    check_victims();
    check_copy();
    std::printf("%s: %d failed\n", g_failed == 0 ? "PASS" : "FAIL", g_failed);
    return g_failed == 0 ? 0 : 1;
}
