// Stops inside a prompt (L4 core chat memory, BANZ_PREFIX_STOPS, off by default): chats that share a beginning read it
// once. While a prompt is read, the chat's state is saved at a few whole pieces (4,096 rows); a new chat starts at the
// deepest saved stop that lies fully inside its beginning (the cache compares every token, a hash only weighs
// chances). This module holds the model free rules:
//   which stops a prompt saves   whole pieces, thinned as the prompt grows, weighed by the reading a stop saves times
//                                its chance to be hit (how many recent prompts began the same), at most two new a prompt
//   which stop goes first        the lowest weight, but never one two different chats already shared
//   who waits for whom           a late chat waits for a live reader of the same beginning while the stop, counted
//                                with the read line ahead of that reader, is not later than its own read counted
//                                with its own place in that line; a chat let through the queue counts as a reader
//                                before it is seated; a reader that ends, fails or is cancelled leaves the board, a
//                                line that stops moving and a wait past its bound let the waiters go
//   when a copy may run          two slots, the rows inside a slot block and below the donor's written rows, rows
//                                of the real KV layout's widths
#pragma once

#include "banz/core/kv_token_bytes.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace banz::core::stops {

inline constexpr uint32_t kPiece       = 4096u;  // rows of a whole prompt piece
inline constexpr size_t   kMaxNewStops = 2u;     // new stops a prompt saves
inline constexpr size_t   kSeenWindow  = 64u;    // recent prompts that weigh a stop's chance

// Tokens two prompts share from the start.
inline size_t shared_tokens(const int32_t* a, size_t na, const int32_t* b, size_t nb) noexcept {
    const size_t n = std::min(na, nb);
    size_t       i = 0u;
    while (i < n && a[i] == b[i]) ++i;
    return i;
}

// Whole pieces strictly inside a prompt of `len` tokens past `from`, thinned as it grows: pieces 1 and 2, then every
// power of two, and the deepest.
inline std::vector<size_t> candidates(size_t len, size_t from, uint32_t piece = kPiece) {
    std::vector<size_t> out;
    if (piece == 0u || len <= piece) return out;
    const size_t deepest = (len - 1u) / piece;
    for (size_t k = 1u; k <= deepest; ++k) {
        const bool keep = k <= 2u || (k & (k - 1u)) == 0u || k == deepest;
        if (keep && k * piece > from) out.push_back(k * piece);
    }
    return out;
}

// Hash of the first k pieces of a prompt for every whole piece k (index k - 1).
inline std::vector<uint64_t> piece_hashes(const int32_t* t, size_t len, uint32_t piece = kPiece) {
    std::vector<uint64_t> out;
    uint64_t              h = 1469598103934665603ull;
    for (size_t i = 0u; piece > 0u && i < len; ++i) {
        h = (h ^ uint32_t(t[i])) * 1099511628211ull;
        if ((i + 1u) % piece == 0u) out.push_back(h);
    }
    return out;
}

// The beginnings of recent prompts, by whole piece: how many began like this one. Only weighs chances.
class Seen {
public:
    void add(std::vector<uint64_t> hashes) {
        if (ring_.size() >= kSeenWindow) ring_.erase(ring_.begin());
        ring_.push_back(std::move(hashes));
    }
    uint32_t count(const std::vector<uint64_t>& hashes, size_t pieces) const noexcept {
        if (pieces == 0u || pieces > hashes.size()) return 0u;
        uint32_t n = 0u;
        for (const auto& r : ring_) n += r.size() >= pieces && r[pieces - 1u] == hashes[pieces - 1u] ? 1u : 0u;
        return n;
    }

private:
    std::vector<std::vector<uint64_t>> ring_;
};

// The stops to save for a prompt: of the candidates, the two with the most reading saved times chance (1 plus the
// recent prompts that began the same), deeper first on a tie; ascending.
inline std::vector<size_t> pick(const std::vector<size_t>& cands, const std::vector<uint64_t>& hashes, const Seen& seen,
                                uint32_t piece = kPiece) {
    std::vector<std::pair<uint64_t, size_t>> weighed;
    for (const size_t c : cands) weighed.emplace_back(uint64_t(c) * (1u + seen.count(hashes, c / piece)), c);
    std::sort(weighed.begin(), weighed.end(), [](const auto& a, const auto& b) {
        return a.first != b.first ? a.first > b.first : a.second > b.second;
    });
    std::vector<size_t> out;
    for (size_t i = 0u; i < weighed.size() && i < kMaxNewStops; ++i) out.push_back(weighed[i].second);
    std::sort(out.begin(), out.end());
    return out;
}

// Saved stops and their hits by checkpoint id; a stop two different chats started from is kept.
class Book {
public:
    void saved(const std::string& id) {
        ++saves_;
        uses_[id] = Use{};
    }
    void hit(const std::string& id, uint64_t req) {
        ++hits_;
        Use& u = uses_[id];
        u.chats.insert(req);
        ++u.hits;
    }
    void evicted(const std::string& id) {
        ++evicts_;
        uses_.erase(id);
    }
    // Stops whose rows a new chat on their slot wrote over (they stay in the cache but can no longer be hit).
    void     lost(size_t n) { lost_ += n; }
    bool     shared(const std::string& id) const { return chats(id) >= 2u; }
    uint64_t hits_of(const std::string& id) const {
        const auto it = uses_.find(id);
        return it == uses_.end() ? 0u : it->second.hits;
    }
    size_t chats(const std::string& id) const {
        const auto it = uses_.find(id);
        return it == uses_.end() ? 0u : it->second.chats.size();
    }
    // "[PREFIX-STOPS] saved S, hits H, shared K, evicted E, lost with their slot L, held N"
    std::string line(size_t held) const {
        size_t shared_n = 0u;
        for (const auto& [id, u] : uses_) shared_n += u.chats.size() >= 2u ? 1u : 0u;
        return "[PREFIX-STOPS] saved " + std::to_string(saves_) + ", hits " + std::to_string(hits_) + ", shared " +
               std::to_string(shared_n) + ", evicted " + std::to_string(evicts_) + ", lost with their slot " +
               std::to_string(lost_) + ", held " + std::to_string(held);
    }

private:
    struct Use {
        uint64_t           hits = 0u;
        std::set<uint64_t> chats;
    };
    std::map<std::string, Use> uses_;
    uint64_t                   saves_ = 0u, hits_ = 0u, evicts_ = 0u, lost_ = 0u;
};

// The entry used longest ago, entries.size() for none. `E` has last_use_tick.
template <class E>
size_t pick_oldest(const std::vector<E>& entries) {
    const auto older = [](const E& a, const E& b) { return a.last_use_tick < b.last_use_tick; };
    return size_t(std::min_element(entries.begin(), entries.end(), older) - entries.begin());
}

// Which entry goes first when room is short: the lowest weight (rows saved times 1 plus hits) among stops no two
// chats shared, the older on a tie; the oldest of all when every one is shared. `E` has checkpoint_id, seq_len and
// last_use_tick. entries.size() for none.
template <class E>
size_t pick_victim(const std::vector<E>& entries, const Book& book) {
    size_t   best   = entries.size();
    uint64_t best_w = UINT64_MAX;
    for (size_t i = 0u; i < entries.size(); ++i) {
        const E& e = entries[i];
        if (book.shared(e.checkpoint_id)) continue;
        const uint64_t w     = uint64_t(e.seq_len) * (1u + book.hits_of(e.checkpoint_id));
        const bool     older = best != entries.size() && e.last_use_tick < entries[best].last_use_tick;
        if (w < best_w || (w == best_w && older)) {
            best   = i;
            best_w = w;
        }
    }
    return best != entries.size() ? best : pick_oldest(entries);
}

// A chat reading its prompt now, as the board knows it.
struct Reader {
    uint64_t             req = 0u;
    std::vector<int32_t> tokens;
    std::vector<size_t>  stops;  // stops it will save, ascending
    size_t               pos      = 0u;
    double               moved_ms = 0.0;  // when it was seated or let through, or last moved on
};

inline size_t rows_left(const Reader& r) noexcept { return r.tokens.size() > r.pos ? r.tokens.size() - r.pos : 0u; }

// The chats reading now, by slot: put in at seat, moved on after each piece, taken out when the chat reads no more
// (its last piece, an end, a failure or a cancel), so nobody waits on a chat that is gone. A chat let through the
// queue stands on the board as coming (by its id, from row 0) until it is seated or leaves the queue: the loop asks
// every queued chat of a pass before it seats any, so the second chat of a new beginning must see the first. The
// board keeps when the line last moved (a seat, a piece, a reader leaving), since a reader that finished is gone.
class Board {
public:
    void seat(uint32_t slot, Reader r) {
        coming_.erase(r.req);
        line_moved_ms_ = std::max(line_moved_ms_, r.moved_ms);
        readers_[slot] = std::move(r);
    }
    void moved(uint32_t slot, size_t pos, double now_ms) {
        const auto it = readers_.find(slot);
        if (it == readers_.end()) return;
        it->second.pos      = pos;
        it->second.moved_ms = now_ms;
        line_moved_ms_      = std::max(line_moved_ms_, now_ms);
    }
    void gone(uint32_t slot, double now_ms) {
        if (readers_.erase(slot) != 0u) line_moved_ms_ = std::max(line_moved_ms_, now_ms);
    }
    void let_through(Reader r) { coming_.try_emplace(r.req, std::move(r)); }  // keeps the first time
    void drop(uint64_t req) { coming_.erase(req); }
    const std::map<uint32_t, Reader>& readers() const noexcept { return readers_; }
    const std::map<uint64_t, Reader>& coming() const noexcept { return coming_; }
    double line_moved_ms() const noexcept { return line_moved_ms_; }

private:
    std::map<uint32_t, Reader> readers_;
    std::map<uint64_t, Reader> coming_;
    double                     line_moved_ms_ = 0.0;
};

// The read line as the serve loop runs it, every number an argument: kShortestFirst reads one prompt at a time, the
// fewest rows left first (a shorter new read goes ahead; a tie counts as ahead), kTakeTurns gives every reading chat
// one piece in turn. Rows become time at `rows_per_ms`; the line has stopped when no seated reader moved on for
// `stall_ms`.
enum class Order : uint8_t { kShortestFirst, kTakeTurns };
struct Line {
    Order    order       = Order::kShortestFirst;
    uint32_t piece       = 0u;  // rows of one turn (kTakeTurns)
    double   rows_per_ms = 0.0;
    double   stall_ms    = 0.0;
};

// A late chat: its prompt, its id (an entry of its own on the board is no reader for it), how long it has waited, its
// bound (0 before it first waits) and the clock.
struct Late {
    const int32_t* tokens    = nullptr;
    size_t         len       = 0u;
    uint64_t       req       = 0u;
    double         waited_ms = 0.0;
    double         bound_ms  = 0.0;
    double         now_ms    = 0.0;
};

enum class Why : uint8_t { kWaits, kNoStop, kStopSaved, kSelfSooner, kStopped, kBound, kNoLine, kReadsItself };
inline const char* why_text(Why w) noexcept {
    switch (w) {
        case Why::kWaits: return "it waits";
        case Why::kNoStop: return "no live reader will save a stop inside its beginning";
        case Why::kStopSaved: return "the stop is saved, it starts from it";
        case Why::kSelfSooner: return "reading itself is sooner";
        case Why::kStopped: return "the read line stopped moving";
        case Why::kBound: return "it waited its bound";
        case Why::kNoLine: return "no read line";
        case Why::kReadsItself: return "it already chose to read itself";
    }
    return "?";
}

// What a late chat does now: the stop it waits for (0: it takes a seat), why, and the two times compared.
struct Decision {
    size_t stop      = 0u;
    Why    why       = Why::kNoStop;
    double wait_ms   = 0.0;  // until the stop is there and its own rows past it are read
    double self_ms   = 0.0;  // until it has read its prompt itself (past a stop already saved, if one is)
    double waited_ms = 0.0;
    bool   first     = false;  // its first ask
    bool   ended     = false;  // it waited and goes now
};

// The bound of a wait, set when a chat first waits: twice its own read time as estimated then, plus the stall window.
// Past it the chat reads itself whatever the line says, so no chat waits without end.
inline double wait_bound_ms(double self_ms, const Line& line) noexcept { return 2.0 * self_ms + line.stall_ms; }

namespace detail {

inline bool line_stopped(const Board& b, const Line& line, double now_ms) {
    return !b.readers().empty() && now_ms - b.line_moved_ms() > line.stall_ms;
}

// Everyone in the line: the seated readers and the coming ones, but the late chat itself and any not seated within
// the stall window.
inline std::vector<const Reader*> line_readers(const Board& b, const Late& late, const Line& line) {
    std::vector<const Reader*> out;
    for (const auto& [slot, r] : b.readers()) out.push_back(&r);
    for (const auto& [req, r] : b.coming()) {
        if (req != late.req && late.now_ms - r.moved_ms <= line.stall_ms) out.push_back(&r);
    }
    return out;
}

// Rows the line reads until a read with `left` rows to go has read `rows` of them; `self` is that read on the board
// (none for a read not in the line yet).
inline double rows_until(const std::vector<const Reader*>& all, const Reader* self, size_t left, size_t rows,
                         const Line& line) {
    const size_t turns = line.piece == 0u ? 0u : (rows + line.piece - 1u) / line.piece * size_t(line.piece);
    double       sum   = double(rows);
    for (const Reader* q : all) {
        if (q == self) continue;
        const size_t q_left = rows_left(*q);
        if (line.order == Order::kShortestFirst) sum += q_left <= left ? double(q_left) : 0.0;
        else sum += double(std::min(q_left, turns));
    }
    return sum;
}

// The deepest stop inside the late chat's beginning that a reader has saved already (0: none).
inline size_t saved_stop(const std::vector<const Reader*>& all, const Late& late) {
    size_t best = 0u;
    for (const Reader* r : all) {
        const size_t shared = shared_tokens(r->tokens.data(), r->tokens.size(), late.tokens, late.len);
        for (const size_t s : r->stops) {
            if (s <= r->pos && s <= shared && s < late.len) best = std::max(best, s);
        }
    }
    return best;
}

// The soonest stop past `floor` to wait for: rows until a reader has saved it plus the late chat's own rows past it,
// the deeper on a tie.
struct Pick {
    size_t stop = 0u;
    double rows = 0.0;
};
inline Pick soonest_stop(const std::vector<const Reader*>& all, const Late& late, const Line& line, size_t floor) {
    Pick best;
    for (const Reader* r : all) {
        const size_t shared = shared_tokens(r->tokens.data(), r->tokens.size(), late.tokens, late.len);
        for (const size_t s : r->stops) {
            if (s <= r->pos || s <= floor || s > shared || s >= late.len) continue;
            const double rows   = rows_until(all, r, rows_left(*r), s - r->pos, line) + double(late.len - s);
            const bool   better = best.stop == 0u || rows < best.rows || (rows == best.rows && s > best.stop);
            if (better) best = Pick{s, rows};
        }
    }
    return best;
}

}  // namespace detail

// The stop a late chat waits for, on the state of the line now, not on its wait so far: the time until a live (or
// coming) reader of its beginning has saved the stop (the line's work ahead of that reader plus the reader's own rows
// to it) and its own rows past it, against the time until it has read its prompt itself (its own place in the line
// plus its own rows, past a stop already saved if one is). It waits while the stop is not later (a tie saves the card
// the second read); it goes when reading itself is sooner, the stop is saved, no live reader will save one, the line
// stopped moving or its wait reached its bound.
inline Decision wait_for(const Board& board, const Late& late, const Line& line) {
    Decision d;
    d.waited_ms        = late.waited_ms;
    const bool no_line = line.rows_per_ms <= 0.0 || (line.order == Order::kTakeTurns && line.piece == 0u);
    if (late.tokens == nullptr || no_line) {
        d.why = Why::kNoLine;
        return d;
    }
    if (late.bound_ms > 0.0 && late.waited_ms >= late.bound_ms) {
        d.why = Why::kBound;
        return d;
    }
    if (detail::line_stopped(board, line, late.now_ms)) {
        d.why = Why::kStopped;
        return d;
    }
    const auto         all   = detail::line_readers(board, late, line);
    const size_t       saved = detail::saved_stop(all, late);
    const size_t       own   = late.len - saved;
    const detail::Pick p     = detail::soonest_stop(all, late, line, saved);
    d.self_ms                = detail::rows_until(all, nullptr, own, own, line) / line.rows_per_ms;
    d.why                    = saved > 0u ? Why::kStopSaved : Why::kNoStop;
    if (p.stop == 0u) return d;
    d.wait_ms = p.rows / line.rows_per_ms;
    d.why     = d.wait_ms > d.self_ms ? Why::kSelfSooner : Why::kWaits;
    d.stop    = d.why == Why::kWaits ? p.stop : 0u;
    return d;
}

// The queue side of the rule: each queued chat's first ask, its bound and whether it chose to read itself (then it
// never waits again until it leaves the queue). A chat let through stands on the board as coming, with the stops it
// is expected to save, until it is seated or leaves the queue.
class Holds {
public:
    Decision ask(uint64_t req, const std::vector<int32_t>& tokens, std::vector<size_t> stops, const Line& line,
                 double now_ms) {
        const auto [it, fresh] = asks_.try_emplace(req, Ask{now_ms, 0.0, false});
        Ask&       a           = it->second;
        Decision   d;
        d.why = Why::kReadsItself;
        if (!a.reads) {
            d = wait_for(board_, Late{tokens.data(), tokens.size(), req, now_ms - a.since_ms, a.bound_ms, now_ms}, line);
        }
        d.first     = fresh;
        d.waited_ms = now_ms - a.since_ms;
        d.ended     = !fresh && !a.reads && d.stop == 0u;
        if (d.stop != 0u) {
            if (fresh) a.bound_ms = wait_bound_ms(d.self_ms, line);
            return d;
        }
        a.reads = true;
        board_.let_through(Reader{req, tokens, std::move(stops), 0u, now_ms});
        return d;
    }
    void left_queue(uint64_t req) {
        asks_.erase(req);
        board_.drop(req);
    }
    Board&       board() noexcept { return board_; }
    const Board& board() const noexcept { return board_; }
    size_t       asked() const noexcept { return asks_.size(); }

private:
    struct Ask {
        double since_ms = 0.0;
        double bound_ms = 0.0;
        bool   reads    = false;
    };
    Board                   board_;
    std::map<uint64_t, Ask> asks_;
};

// A donor's first `rows` rows may be copied into `dst` (slot major buffers of `max_rows` rows a slot) when they are two
// slots, the rows fit a slot block, the donor has written them all (it only writes past them), and the copy moves
// rows of the real KV layout's widths. No launch check: a runner copies in the seat of the target's new chat, on the
// serve loop's thread between steps, with a launch that waits for every earlier launch of the queue and for itself.
struct CopyAsk {
    uint32_t     donor = 0u, dst = 0u, slots = 0u;
    uint64_t     max_rows = 0u, rows = 0u;
    uint64_t     donor_written = 0u;  // rows the donor holds
    KvTokenBytes kv{};                // the runner's KV layout a token
    uint64_t     copy_quant = 0u;     // K (or V) bytes a row the copy moves in one layer
    uint64_t     copy_scale = 0u;     // their scale bytes a row
};
inline std::string copy_refusal(const CopyAsk& a) {
    if (a.donor == a.dst || a.donor >= a.slots || a.dst >= a.slots) return "donor and target are not two slots";
    if (a.rows == 0u || a.rows > a.max_rows) return "rows outside a slot block";
    if (a.donor_written < a.rows) return "the donor has not written every row";
    if (a.kv.layers == 0u || a.kv.quant == 0u) return "no KV layout";
    if (a.copy_quant != a.kv.quant || a.copy_scale != a.kv.scale) return "the copy's row widths differ from the KV layout";
    return {};
}
// KV bytes the copy moves: every row's K and V with their scales in every layer.
inline uint64_t copy_bytes(const CopyAsk& a) noexcept { return a.rows * a.kv.per_token(); }

// Chats a server may send beyond the runner's places while a hold rule is on. A held chat waits in the runner queue
// and still counts as sent, and any number of queued chats can wait on one seated reader, so any fixed room leaves a
// late unrelated chat waiting in the server while places stand free (many helpers of one beginning at once). The room
// is all the server would send: it caps it at its own max_inflight, the runner queue orders every waiting chat (an
// unrelated chat passes held ones), and the server's wait limit still covers a chat the runner reports queued.
inline constexpr uint32_t kQueueRoomAll = 1u << 20;
inline uint32_t queue_room(uint32_t places) noexcept { return places > 1u ? kQueueRoomAll : 0u; }
// The ready line's field for it: empty at 0, so a runner without a hold rule sends the bytes it sent before.
inline std::string queue_room_field(uint32_t room) {
    return room == 0u ? std::string() : ",\"queue_room\":" + std::to_string(room);
}

}  // namespace banz::core::stops
