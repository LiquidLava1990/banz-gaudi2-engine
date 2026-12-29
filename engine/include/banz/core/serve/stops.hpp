// SPDX-License-Identifier: Apache-2.0
// Prefix stops in the serve loop (BatchLoop, banz/core/serve/batch_loop.hpp; off unless the runner hands the loop a
// Stops): chats that arrive together with the same beginning read it once (stops inside a prompt by the core rules of
// banz/core/prefix_stops.hpp). Card free; the runner's switch, its reading speed and its own reasons to keep the stops
// off come from the model's side, the ranks copy rows through the stepper's prefix_stop order.
//   save     a reader that crosses a stop has the window there (the ring rows of the `window` positions before it,
//             every sink layer) copied to host, one snapshot a rank; its compressed rows and index keys stay in its slot
//   restore   a new chat whose beginning holds a live stop (every token compared, never a hash) takes a free slot:
//             reset as a fresh slot (the compressor tails too: a stop distance every ratio divides leaves no open
//             group, distance_refusal), the donor's compressed rows and index keys copied on each card into the
//             target's slice, the window copied back from host; the loop then resumes it at the stop (n-gram state
//             from its tokens, the drafter state empty as after a reset)
//   lifetime  a stop dies when its donor slot is reset or cut below it; at most kMaxStops snapshots are kept
//   waiting   a late chat waits for a live reader of its beginning while the stop, counted with the loop's read line
//             (every seated chat is on the board), is not later than reading itself (the core Holds, asked in
//             Stops::waits alone); a reader that ends, fails or is cancelled leaves the board
#pragma once

#include "banz/core/prefix_stops.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace banz::core::serve::prefix_stops {

namespace st = banz::core::stops;

inline constexpr size_t   kMaxStops    = 64u;   // host snapshots kept (about 5 MiB a stop a card on a 4 card model)
inline constexpr uint32_t kHeldBeatMs  = 500u;  // a held chat's queued heartbeat: the server trusts one 1.5 s
inline constexpr double   kStallPieces = 4.0;   // the line stopped when no reader moved on for 4 pieces' time

// The queue room the ready line names beside `places` (the server sends that many chats more, so a late unrelated
// chat reaches a free place while chats wait for a stop): the core's room with the stops on, none with them off, so
// the ready line stays byte for byte as before.
inline uint32_t queue_room_for(bool stops_on, uint32_t places) noexcept {
    return stops_on ? st::queue_room(places) : 0u;
}

// Copies `count` pieces: `submit(i, target, err)` queues piece i and moves `target` on, `wait(target, err)` waits until
// the card reaches it, every 32 pieces and at the end. A refused submit still waits for the pieces queued since the
// last wait, so no copy runs on after the order fails; the submit's error stays first in `err`.
template <class Submit, class Wait>
bool copy_batched(size_t count, const Submit& submit, const Wait& wait, std::string& err) {
    constexpr size_t kBatch = 32u;
    uint64_t         target = 0u, waited = 0u;
    for (size_t i = 0u; i < count; ++i) {
        if (!submit(i, target, err)) {
            std::string drain;
            if (target != waited && !wait(target, drain)) err += "; the copies already queued did not end: " + drain;
            return false;
        }
        if (i + 1u != count && (i + 1u) % kBatch != 0u) continue;
        if (!wait(target, err)) return false;
        waited = target;
    }
    return true;
}

// Empty when every compress ratio divides the stop distance `piece` (no group is open at a stop, so the compressor
// tails hold nothing a later step reads and a fresh slot's tails equal a cold read's); else what to change.
inline std::string distance_refusal(uint32_t piece, std::span<const uint32_t> ratios) {
    if (piece == 0u) return "a stop distance of 0 rows";
    for (const uint32_t r : ratios) {
        if (r > 0u && piece % r != 0u) {
            return "compress ratio " + std::to_string(r) + " leaves an open group at every stop of " +
                   std::to_string(piece) + " rows; pick a stop distance every ratio divides";
        }
    }
    return {};
}

// What the stops depend on, as the runner found it at start (the model's own reasons to keep them off stay with the
// runner, checked between distance_refusal and ring_refusal).
struct Setup {
    uint32_t              piece = st::kPiece;
    std::vector<uint32_t> ratios;             // the model's compress ratios, one a layer (0: no compressor)
    uint32_t              ring = 0u, window = 0u;  // window ring rows a slot and the attention window
    double                rows_per_ms    = 0.0;   // the card's reading speed a wait is weighed by (the runner's)
    bool                  shortest_first = true;  // the loop reads the fewest rows left first
    uint32_t              line_piece     = 2048u;  // rows of one prefill piece
};

// The serve loop's read line as the core rule weighs it: its order, piece, the card's speed and the stall window.
inline st::Line line_of(const Setup& s) noexcept {
    const double stall = kStallPieces * double(s.line_piece) / s.rows_per_ms;
    return {s.shortest_first ? st::Order::kShortestFirst : st::Order::kTakeTurns, s.line_piece, s.rows_per_ms, stall};
}

// Empty when the window ring holds a stop's window and the read line has a speed; else the one reason the stops
// stay off.
inline std::string ring_refusal(const Setup& s) {
    if (s.window == 0u || s.ring < s.window) {
        return "a window ring of " + std::to_string(s.ring) + " rows for a window of " + std::to_string(s.window);
    }
    if (s.rows_per_ms <= 0.0) return "a reading speed of " + std::to_string(s.rows_per_ms) + " rows a ms";
    return {};
}

// The window that ends at `stop` is still in a ring of `ring` rows after a step that read positions [from, to): the step
// crossed the stop and wrote at most ring - window positions past it.
inline bool window_in_ring(uint32_t stop, uint32_t from, uint32_t to, uint32_t ring, uint32_t window) noexcept {
    return from < stop && stop <= to && stop >= window && to - stop + window <= ring;
}

// A run of rows: `first` and `rows`.
struct Run {
    uint64_t first = 0u, rows = 0u;
    bool     operator==(const Run&) const = default;
};

// The ring rows of the `window` positions before `end` in position order (row q % ring): one run, two where it wraps.
inline std::vector<Run> ring_runs(uint32_t end, uint32_t window, uint32_t ring) {
    if (ring == 0u || window == 0u || end < window || window > ring) return {};
    const uint64_t first = (end - window) % ring, head = std::min<uint64_t>(window, ring - first);
    std::vector<Run> out{{first, head}};
    if (head < window) out.push_back({0u, window - head});
    return out;
}

// The slot relative pool rows of the first `rows` rows a write table lists (blocks of `block_rows` rows, -1 none),
// neighbouring blocks merged; empty when the table holds fewer blocks than the rows need.
inline std::vector<Run> table_runs(std::span<const int32_t> table, uint32_t block_rows, uint64_t rows) {
    std::vector<Run> out;
    if (block_rows == 0u) return out;
    const uint64_t blocks = (rows + block_rows - 1u) / block_rows;
    if (blocks > table.size()) return out;
    for (uint64_t b = 0u; b < blocks; ++b) {
        if (table[b] < 0) return {};
        const uint64_t first = uint64_t(table[b]) * block_rows;
        const uint64_t n     = std::min<uint64_t>(block_rows, rows - b * block_rows);
        if (!out.empty() && out.back().first + out.back().rows == first) {
            out.back().rows += n;
        } else {
            out.push_back({first, n});
        }
    }
    return out;
}

// Each rank's window at a stop, in its session's sink layer order (filled by the rank's own thread).
struct Snapshot {
    std::vector<std::vector<uint8_t>> ranks;
    uint64_t bytes() const noexcept {
        uint64_t n = 0u;
        for (const auto& r : ranks) n += r.size();
        return n;
    }
};

// One order of the crew, the same on every rank. Save: slot `donor`'s window at `depth` into `window`. Copy: the donor's
// rows below `depth` into slot `target`, the window from `window`.
struct Order {
    enum class Kind : uint8_t { Save, Copy };
    Kind      kind   = Kind::Save;
    uint32_t  donor  = 0u, target = 0u, depth = 0u;
    Snapshot* window = nullptr;
};

// A saved stop. The names checkpoint_id, seq_len and last_use_tick are the ones st::pick_victim reads.
struct Stop {
    std::string          checkpoint_id;
    uint32_t             donor = 0u, seq_len = 0u;
    std::vector<int32_t> tokens;
    Snapshot             window;
    uint64_t             last_use_tick = 0u;
};

// The stops of one runner: the saved ones, the readers that will save more, the late chats that wait for them.
class Stops {
public:
    explicit Stops(Setup s) : setup_(std::move(s)) {}

    const Setup& setup() const noexcept { return setup_; }

    // A chat seated on `slot` reads `ids` from `from`: it joins the board (the read line counts every seated chat),
    // with the stops it saves. The slot's own rows past `from` are written again, so its stops deeper die (cut).
    void seat(uint32_t slot, uint64_t req, const std::vector<int32_t>& ids, size_t from) {
        cut(slot, from);
        std::vector<uint64_t> hashes = st::piece_hashes(ids.data(), ids.size(), setup_.piece);
        std::vector<size_t>   picked =
            st::pick(st::candidates(ids.size(), from, setup_.piece), hashes, seen_, setup_.piece);
        seen_.add(std::move(hashes));
        board().seat(slot, st::Reader{req, ids, std::move(picked), from, now_ms()});
    }
    void moved(uint32_t slot, size_t pos) { board().moved(slot, pos, now_ms()); }
    // Every stop the reader on `slot` saves (picked at its seat): the prompt ladder keeps them right.
    std::vector<uint32_t> planned(uint32_t slot) const { return due(slot, 0u, UINT32_MAX); }
    void gone(uint32_t slot) { board().gone(slot, now_ms()); }

    // The stops the reader on `slot` crossed in a step that read [from, to).
    std::vector<uint32_t> due(uint32_t slot, uint32_t from, uint32_t to) const {
        std::vector<uint32_t> out;
        const auto            it = holds_.board().readers().find(slot);
        if (it == holds_.board().readers().end()) return out;
        for (const size_t s : it->second.stops) {
            if (s > from && s <= to) out.push_back(static_cast<uint32_t>(s));
        }
        return out;
    }

    // A stop of `slot` at `depth` over the first `depth` of `ids`, not kept yet: the loop has a crew order fill its
    // window, then keeps it.
    Stop make(uint32_t slot, uint32_t depth, const std::vector<int32_t>& ids) const {
        Stop s;
        s.donor   = slot;
        s.seq_len = std::min<uint32_t>(depth, static_cast<uint32_t>(ids.size()));
        s.tokens.assign(ids.begin(), ids.begin() + std::ptrdiff_t(s.seq_len));
        return s;
    }
    // Keeps `s`, the lowest weighted stop given up first when kMaxStops are kept.
    void keep(Stop s) {
        while (stops_.size() >= kMaxStops) drop(st::pick_victim(stops_, book_), false);
        s.checkpoint_id = "s" + std::to_string(++made_);
        s.last_use_tick = ++tick_;
        book_.saved(s.checkpoint_id);
        std::fprintf(stderr, "[PREFIX-STOPS] slot %u saved stop %u (%.1f MiB on the host)\n", s.donor, s.seq_len,
                     double(s.window.bytes()) / double(1u << 20u));
        stops_.push_back(std::move(s));
        say();
    }
    // The stop of `slot` at `depth` cannot be saved (`why`): no chat waits for it any more.
    void missed(uint32_t slot, uint32_t depth, const std::string& why) {
        std::fprintf(stderr, "[PREFIX-STOPS] stop %u of slot %u not saved: %s\n", depth, slot, why.c_str());
        drop_reader_stop(slot, depth);
    }

    // Slot `slot` keeps its first `keep` rows: its stops deeper than that die.
    void cut(uint32_t slot, size_t keep) {
        for (size_t i = stops_.size(); i-- > 0u;) {
            if (stops_[i].donor == slot && stops_[i].seq_len > keep) drop(i, true);
        }
    }

    // The deepest live stop that lies inside `ids` and below `limit`, its tokens equal to the prompt's, every one.
    Stop* find(std::span<const int32_t> ids, size_t limit) {
        Stop* best = nullptr;
        for (Stop& s : stops_) {
            const bool deeper = best == nullptr || s.seq_len > best->seq_len;
            const bool fits   = s.seq_len <= limit && s.seq_len <= ids.size() && deeper;
            if (fits && std::equal(s.tokens.begin(), s.tokens.end(), ids.begin())) best = &s;
        }
        if (best != nullptr) best->last_use_tick = ++tick_;
        return best;
    }
    // Chat `req` started from stop `id`.
    void restored(const std::string& id, uint64_t req) {
        book_.hit(id, req);
        say();
    }

    // True while chat `req` waits for a reader's stop (the core rule on the loop's read line). Once it reads itself
    // it never waits again and stands on the board as coming until seated; forget when it leaves the queue.
    bool waits(uint64_t req, const std::vector<int32_t>& ids) {
        std::vector<uint64_t> hashes = st::piece_hashes(ids.data(), ids.size(), setup_.piece);
        std::vector<size_t>   picked = st::pick(st::candidates(ids.size(), 0u, setup_.piece), hashes, seen_, setup_.piece);
        const st::Decision    d      = holds_.ask(req, ids, std::move(picked), line_of(setup_), now_ms());
        const auto            id     = static_cast<unsigned long long>(req);
        if (d.first && d.stop != 0u) {
            std::fprintf(stderr, "[PREFIX-STOPS] chat %llu waits for stop %zu (about %.0f ms, alone %.0f ms)\n", id,
                         d.stop, d.wait_ms, d.self_ms);
        }
        if (d.ended) {
            std::fprintf(stderr, "[PREFIX-STOPS] chat %llu stops waiting after %.0f ms: %s\n", id, d.waited_ms,
                         st::why_text(d.why));
        }
        return d.stop != 0u;
    }
    void   forget(uint64_t req) { holds_.left_queue(req); }
    // The clock the rule reads, in ms: the steady clock; a test runs the rule on its own (fake card steps).
    using Clock = double (*)();
    void set_clock(Clock clock) noexcept { clock_ = clock != nullptr ? clock : &steady_ms; }
    size_t asked() const noexcept { return holds_.asked(); }
    // Queued chats that wait: every ask but those let through to read themselves (they stand on the board as coming).
    size_t held() const noexcept { return asked() - std::min(asked(), holds_.board().coming().size()); }

    size_t                   size() const noexcept { return stops_.size(); }
    const std::vector<Stop>& stops() const noexcept { return stops_; }
    std::string              line() const { return book_.line(held()); }
    void                     say() const { std::fprintf(stderr, "%s\n", line().c_str()); }

private:
    static double steady_ms() noexcept {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }
    double now_ms() const noexcept { return clock_(); }
    st::Board& board() noexcept { return holds_.board(); }

    void drop(size_t i, bool lost) {
        if (i >= stops_.size()) return;
        if (lost) book_.lost(1u);
        if (!lost) book_.evicted(stops_[i].checkpoint_id);
        stops_.erase(stops_.begin() + std::ptrdiff_t(i));
    }
    void drop_reader_stop(uint32_t slot, size_t depth) {
        const auto it = board().readers().find(slot);
        if (it == board().readers().end()) return;
        st::Reader r = it->second;
        r.stops.erase(std::remove(r.stops.begin(), r.stops.end(), depth), r.stops.end());
        board().seat(slot, std::move(r));
    }

    Setup             setup_;
    st::Seen          seen_;
    st::Book          book_;
    st::Holds         holds_;
    std::vector<Stop> stops_;
    uint64_t          made_ = 0u, tick_ = 0u;
    Clock             clock_ = &steady_ms;
};

}  // namespace banz::core::serve::prefix_stops
