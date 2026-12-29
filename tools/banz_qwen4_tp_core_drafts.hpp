// SPDX-License-Identifier: Apache-2.0
// Qwen4's drafts on the TP runner's core serve loop (the core's rows by chat count, BANZ_CORE_DRAFT_ROWS, or without it
// the lone rule at the end of this comment): the cluster's check (forward_verify_block with the drafter's taps), drafter (df2_draft_block)
// and settle (commit_verify_rollback) as the core loop's verify call and Df2Ops. The core loop plans the steps, picks
// the block per chat count, accepts and ends the chats (banz_qwen4_core_drafts.hpp, SpecDecoder, PieceCard); this card
// only turns its calls into the cluster's. Every call runs on all ranks with one host decision (the accept is the
// core's, made once; the kept counts go to every rank alike), so no rank decides alone.
// The cluster indexes a seat's state by its row in the batch, so a check, a block and a settle take seats 0..B-1 with
// B at most the drafter's seats (max_spec_batch): Df2Ops::takes says so, any other set writes plain. The drafter ring
// of a seat follows its chat: a prompt piece captures taps and the ring reads them, a check's rows are read after it,
// a settle cuts the ring back to the kept rows. A plain write has no taps; writers that hold rings on seats 0..B-1
// therefore write as a check of one row (taps, ring read, settle of 1) so they keep their drafter beside a prompt
// piece; writers above a seat still reading its prompt write each row as a one row piece with taps; other writers
// (above a seat whose chat ended) write plain and lose it for their chat. No filler rows for such holes: a check's row
// commits into the seat's GDN state, which a kept prefix may still need. No full rows (a chat that draws on the host
// does not draft here) and no joined cycle on this card.
// The lone rule (TpCalls::lone): only seat 0 drafts, while it writes alone. Its plain writes beside other chats leave
// holes in the ring and the chat keeps its drafter (older rows still help it; the check decides every token).
// A drafter without a ring (TpCalls::rings false: the core's suffix index, native MTP) takes the same check and settle.
#pragma once

#include "banz/core/serve/piece_card.hpp"
#include "banz_qwen4_core_drafts.hpp"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <vector>

namespace banz_qwen4_core_serve {

// The cluster's calls, each on every rank (seats are 0..B-1 in order; B = pos.size()).
struct TpCalls {
    // df2_draft_block: `blk` gets 8 rows a seat (the anchor, then 7 drafts).
    std::function<bool(std::span<const int32_t> anchors, std::span<const int32_t> pos, std::vector<int32_t>& blk)> draft;
    // forward_verify_block with taps: `rows` rows a seat from pos[b]; `next` every row's greedy token.
    std::function<bool(std::span<const int32_t> toks, std::span<const uint32_t> pos, uint32_t rows,
                       std::vector<int32_t>& next)>
        verify;
    // df2_ingest_ctx of the last call's taps: row i at position pos[i] of seat seq[i]; `one` the rows are seat 0's alone.
    std::function<bool(std::span<const int32_t> pos, std::span<const int32_t> seq, bool one)> ingest;
    // commit_verify_rollback: seat b keeps kept[b] of its `rows` rows `toks`.
    std::function<bool(std::span<const uint32_t> pos, std::span<const uint32_t> kept, std::span<const int32_t> toks,
                       uint32_t rows)>
        commit;
    // Drafts of a drafter without a block call: up to `depth` after seat 0's anchor (Df2Ops::propose).
    std::function<bool(int32_t anchor, uint32_t pos, uint32_t depth, std::vector<int32_t>& drafts)> propose;
    // A check of `rows` rows a seat reads them into the ring itself, no ingest after it (empty: never).
    std::function<bool(uint32_t rows)> reads_ring;
    bool     lone        = false;  // the lone rule
    bool     rings       = true;   // the drafter reads a ring
    uint32_t max_pos     = 0u;     // positions the drafter has (0: no bound of its own)
    uint32_t seats       = 0u;  // the drafter's seats (max_spec_batch): rings 0..seats-1
    uint32_t block       = 8u;  // rows a block the drafter gives a seat
    uint32_t max_rows    = 0u;  // most rows a check takes (max_m)
    // Writers keep their rings at this count (the core's rows by chat count draft there); false: they write plain, as
    // a ring costs a read and a settle every step. Empty: always.
    std::function<bool(size_t writers)> keep_rings_at;
};

// TpCalls::keep_rings_at by the core's rows by chat count: rings are kept where the table drafts a block.
inline std::function<bool(size_t)> keep_rings_by(const banz::core::serve::draft_rows::Table& table) {
    return [table](size_t n) { return table.rows(uint32_t(std::min<size_t>(n, UINT32_MAX))) > 1u; };
}

class TpDraftCard {
public:
    explicit TpDraftCard(TpCalls calls) : calls_(std::move(calls)) {
        ring_.assign(calls_.seats, 0u);
        at_.assign(calls_.seats, 0u);
        rows_.assign(calls_.seats, {});
        checked_at_.assign(calls_.seats, 0u);
        reading_.assign(calls_.seats, 0u);
        wants_.assign(calls_.seats, 1u);
    }
    bool     rings() const noexcept { return calls_.rings; }
    uint32_t block() const noexcept { return calls_.block; }

    // Seats 0..B-1, each once, B at most the drafter's seats.
    bool takes(std::span<const uint32_t> seats) const {
        if (seats.empty() || seats.size() > calls_.seats) return false;
        std::vector<uint8_t> seen(seats.size(), 0u);
        for (const uint32_t s : seats) {
            if (s >= seats.size() || seen[s] != 0u) return false;
            seen[s] = 1u;
        }
        return true;
    }
    bool has_ring(uint32_t seat) const { return seat < ring_.size() && ring_[seat] != 0u; }
    bool ring_at(uint32_t seat, uint32_t pos) const { return has_ring(seat) && at_[seat] == pos; }
    uint64_t lost() const noexcept { return lost_; }
    uint64_t pieces() const noexcept { return pieces_; }  // writer rows written as one row pieces (holes)

    // A new chat on the seat: a fresh ring when the seat has one; it reads its prompt next.
    void reset(uint32_t seat) {
        if (seat >= ring_.size()) return;
        restored(seat, 0u);
    }
    // The seat's next chat drafts from the ring (default) or never will: then nothing is read for it.
    void seat_chat(uint32_t seat, bool ring) {
        if (seat < wants_.size()) wants_[seat] = ring ? 1u : 0u;
    }
    // The seat holds the first `n` rows of its chat, the ring too; it reads its prompt from there.
    void restored(uint32_t seat, uint32_t n) {
        ring_[seat]    = calls_.rings ? wants_[seat] : 0u;
        at_[seat]      = n;
        reading_[seat] = 1u;
        rows_[seat].clear();
    }
    // After a prompt piece that captured taps (has_ring): the ring reads rows [pos, pos + n).
    void after_read(uint32_t seat, uint32_t pos, uint32_t n) {
        if (!ring_at(seat, pos)) return lose(seat);
        std::vector<int32_t> p(n), q(n, int32_t(seat));
        for (uint32_t i = 0u; i < n; ++i) p[i] = int32_t(pos + i);
        if (calls_.ingest(p, q, seat == 0u)) at_[seat] = pos + n;
        else lose(seat);
    }
    void lose(uint32_t seat) {
        if (!has_ring(seat)) return;
        ring_[seat] = 0u;
        ++lost_;
    }

    // The piece being read now captures the drafter's taps (the cluster's read asks this inside its call).
    bool taps() const noexcept { return taps_; }

    // The card's calls for the core loop over the cluster's own read, write and reset: a piece captures taps when the
    // seat's ring is at its row and the ring reads them; a reset gives a fresh ring; writes keep rings where they can;
    // the check is the cluster's.
    void add_to(cs::PieceCardOps& ops) {
        read_     = std::move(ops.read);
        plain_    = std::move(ops.write);
        reset_    = std::move(ops.reset);
        ops.read  = [this](uint32_t seat, uint32_t pos, std::span<const int32_t> toks, bool last, int32_t& next,
                          std::vector<float>* lg, std::string& err) {
            taps_         = ring_at(seat, pos);
            const bool ok = read_(seat, pos, toks, last, next, lg, err);
            taps_         = false;
            if (ok) after_read(seat, pos, uint32_t(toks.size()));
            if (ok && last && seat < reading_.size()) reading_[seat] = 0u;
            return ok;
        };
        ops.reset = [this](uint32_t seat, std::string& err) {
            if (reset_ && !reset_(seat, err)) return false;
            reset(seat);
            return true;
        };
        ops.write = [this](std::span<const int32_t> t, std::span<const uint32_t> p, std::span<const uint32_t> s,
                           std::vector<int32_t>& n, std::string& err) { return write(t, p, s, n, err); };
        ops.verify = [this](std::span<const int32_t> t, std::span<const uint32_t> p, std::span<const uint32_t> s,
                            uint32_t rows, std::vector<int32_t>& n, cs::VerifyLogits* lg, std::string& err) {
            if (lg != nullptr) return (err = "the TP card checks greedy rows only (no full rows)", false);
            return verify(t, p, s, rows, n, err);
        };
    }
    Df2Ops df2_ops() {
        Df2Ops o;
        o.settle = [this](std::span<const uint32_t> s, std::span<const uint32_t> p, std::span<const uint32_t> k,
                          uint32_t rows, std::string& err) { return settle(s, p, k, rows, err); };
        o.takes = [this](std::span<const uint32_t> seats) { return takes(seats); };
        if (!calls_.rings) {
            if (calls_.propose) {
                o.propose = [this](uint32_t, int32_t a, uint32_t p, uint32_t depth, std::vector<int32_t>& d) {
                    return calls_.propose(a, p, depth, d);
                };
            }
            return o;
        }
        o.draft = [this](std::span<const int32_t> a, std::span<const uint32_t> p, std::span<const uint32_t> s,
                         uint32_t rows, std::vector<int32_t>& d, std::string& err) { return draft(a, p, s, rows, d, err); };
        o.ready = [this](uint32_t seat, int32_t pos) {
            const bool room = calls_.max_pos == 0u || uint64_t(pos) + calls_.block <= calls_.max_pos;
            return pos >= 0 && room && ring_at(seat, uint32_t(pos));
        };
        return o;
    }

private:
    // Batch row b of seat seats[k]: order[b] = k.
    std::vector<size_t> order_of(std::span<const uint32_t> seats) const {
        std::vector<size_t> order(seats.size());
        for (size_t k = 0u; k < seats.size(); ++k) order[seats[k]] = k;
        return order;
    }

    // Writers on seats 0..B-1 that all hold rings at their rows write as a one row check (they keep their drafter).
    // Writers with a hole below them that a chat still reading its prompt leaves (the hole closes once it is read)
    // write their row each as a one row piece with taps (the cluster writes such seats one by one anyway) and keep
    // their drafter. Otherwise, or at a count where no block is drafted (keep_rings_at), the cluster's plain write,
    // and the writers lose their rings.
    bool write(std::span<const int32_t> toks, std::span<const uint32_t> pos, std::span<const uint32_t> seats,
               std::vector<int32_t>& next, std::string& err) {
        if (calls_.lone) return write_lone(toks, pos, seats, next, err);
        const bool worth = !calls_.keep_rings_at || calls_.keep_rings_at(seats.size());
        bool       keep  = worth && takes(seats) && seats.size() <= calls_.max_rows;
        for (size_t k = 0u; keep && k < seats.size(); ++k) keep = ring_at(seats[k], pos[k]);
        if (keep) {
            if (!verify(toks, pos, seats, 1u, next, err)) return false;
            const std::vector<uint32_t> one(seats.size(), 1u);
            return settle(seats, pos, one, 1u, err);
        }
        if (worth && holes_read(seats)) return write_pieces(toks, pos, seats, next, err);
        for (const uint32_t s : seats) lose(s);
        return plain_(toks, pos, seats, next, err);
    }

    // The lone rule's plain write: the ring stays with its chat, the row is a hole in it.
    bool write_lone(std::span<const int32_t> toks, std::span<const uint32_t> pos, std::span<const uint32_t> seats,
                    std::vector<int32_t>& next, std::string& err) {
        if (!plain_(toks, pos, seats, next, err)) return false;
        for (size_t k = 0u; k < seats.size(); ++k) {
            if (ring_at(seats[k], pos[k])) ++at_[seats[k]];
        }
        return true;
    }

    // Every seat below the top writer that does not write is reading its prompt (a hole that closes).
    bool holes_read(std::span<const uint32_t> seats) const {
        uint32_t top = 0u;
        for (const uint32_t s : seats) top = std::max(top, s + 1u);
        if (top > reading_.size()) return false;
        std::vector<uint8_t> writes(top, 0u);
        for (const uint32_t s : seats) writes[s] = 1u;
        for (uint32_t b = 0u; b < top; ++b) {
            if (writes[b] == 0u && reading_[b] == 0u) return false;
        }
        return true;
    }

    // Each writer's row as a one row piece through the cluster's read (taps captured and read into the ring when the
    // ring is at the row; a writer without one loses nothing more).
    bool write_pieces(std::span<const int32_t> toks, std::span<const uint32_t> pos, std::span<const uint32_t> seats,
                      std::vector<int32_t>& next, std::string& err) {
        next.assign(seats.size(), -1);
        for (size_t k = 0u; k < seats.size(); ++k) {
            const uint32_t s = seats[k];
            taps_            = ring_at(s, pos[k]);
            const bool ok    = read_(s, pos[k], toks.subspan(k, 1u), true, next[k], nullptr, err);
            taps_            = false;
            if (!ok) return false;
            after_read(s, pos[k], 1u);
            ++pieces_;
        }
        return true;
    }

    bool verify(std::span<const int32_t> toks, std::span<const uint32_t> pos, std::span<const uint32_t> seats,
                uint32_t rows, std::vector<int32_t>& next, std::string& err) {
        if (!takes(seats) || size_t(rows) * seats.size() > calls_.max_rows) {
            return (err = "the TP card checks seats 0..B-1 (B up to " + std::to_string(calls_.seats) + ") of at most " +
                          std::to_string(calls_.max_rows) + " rows; got " + std::to_string(seats.size()) + " seats of " +
                          std::to_string(rows) + " rows", false);
        }
        const size_t          B     = seats.size();
        const auto            order = order_of(seats);
        std::vector<int32_t>  t(B * rows), got;
        std::vector<uint32_t> p(B);
        for (size_t b = 0u; b < B; ++b) {
            p[b] = pos[order[b]];
            std::copy_n(toks.begin() + std::ptrdiff_t(order[b] * rows), rows, t.begin() + std::ptrdiff_t(b * rows));
        }
        if (!calls_.verify(t, p, rows, got) || got.size() != t.size()) {
            return (err = "forward_verify_block of " + std::to_string(B) + " seats x " + std::to_string(rows) +
                          " rows failed", false);
        }
        next.assign(t.size(), -1);
        for (size_t b = 0u; b < B; ++b) {
            std::copy_n(got.begin() + std::ptrdiff_t(b * rows), rows, next.begin() + std::ptrdiff_t(order[b] * rows));
            rows_[b].assign(t.begin() + std::ptrdiff_t(b * rows), t.begin() + std::ptrdiff_t((b + 1u) * rows));
            checked_at_[b] = p[b];
        }
        read_rows(p, rows);
        return true;
    }
    // The drafter reads every checked row (rows past the kept ones are written over later); a failed read takes the
    // rings of the batch.
    void read_rows(const std::vector<uint32_t>& p, uint32_t rows) {
        if (!calls_.rings || (calls_.reads_ring && calls_.reads_ring(rows))) return;
        std::vector<int32_t> pos, seq;
        for (size_t b = 0u; b < p.size(); ++b) {
            for (uint32_t r = 0u; r < rows; ++r) {
                pos.push_back(int32_t(p[b] + r));
                seq.push_back(int32_t(b));
            }
        }
        bool rings = true;
        for (size_t b = 0u; b < p.size(); ++b) rings = rings && ring_at(uint32_t(b), p[b]);
        if (rings && calls_.ingest(pos, seq, p.size() == 1u)) return;
        for (size_t b = 0u; b < p.size(); ++b) lose(uint32_t(b));
    }

    bool draft(std::span<const int32_t> anchors, std::span<const uint32_t> pos, std::span<const uint32_t> seats,
               uint32_t rows, std::vector<int32_t>& drafts, std::string& err) {
        if (!takes(seats) || rows < 2u || rows > calls_.block) {
            return (err = "the TP drafter drafts seats 0..B-1, blocks of 2 to " + std::to_string(calls_.block), false);
        }
        const size_t         B     = seats.size();
        const auto           order = order_of(seats);
        std::vector<int32_t> a(B), p(B), blk;
        for (size_t b = 0u; b < B; ++b) {
            a[b] = anchors[order[b]];
            p[b] = int32_t(pos[order[b]]);
        }
        if (!calls_.draft(a, p, blk) || blk.size() != B * calls_.block) {
            for (const uint32_t s : seats) lose(s);
            return (err = "df2_draft_block of " + std::to_string(B) + " seats failed", false);
        }
        drafts.assign(B * (rows - 1u), 0);
        for (size_t b = 0u; b < B; ++b) {
            std::copy_n(blk.begin() + std::ptrdiff_t(b * calls_.block + 1u), rows - 1u,
                        drafts.begin() + std::ptrdiff_t(order[b] * (rows - 1u)));
        }
        return true;
    }

    // Seats 0..top-1 settle in one call; a seat of the batch the loop does not settle (its chat ended inside the
    // check) keeps its anchor row only: its seat is reset before it reads again.
    bool settle(std::span<const uint32_t> seats, std::span<const uint32_t> pos, std::span<const uint32_t> kept,
                uint32_t rows, std::string& err) {
        uint32_t top = 0u;
        for (const uint32_t s : seats) top = std::max(top, s + 1u);
        if (seats.empty() || top > rows_.size()) return (err = "settle of seats past the drafter's seats", false);
        if (rows == 0u) rows = uint32_t(rows_[seats[0]].size());
        std::vector<uint32_t> p(top, 0u), k(top, 1u);
        std::vector<int32_t>  t;
        for (uint32_t b = 0u; b < top; ++b) {
            if (rows_[b].size() != rows) return (err = "settle of seat " + std::to_string(b) + " with no check", false);
            t.insert(t.end(), rows_[b].begin(), rows_[b].end());
        }
        std::vector<uint8_t> mine(top, 0u);
        for (size_t i = 0u; i < seats.size(); ++i) {
            p[seats[i]]    = pos[i];
            k[seats[i]]    = kept[i];
            mine[seats[i]] = 1u;
        }
        for (uint32_t b = 0u; b < top; ++b) {
            if (mine[b] == 0u) p[b] = checked_at_[b];  // the ended chat's check started there
        }
        if (!calls_.commit(p, k, t, rows)) return (err = "commit_verify_rollback failed", false);
        for (uint32_t b = 0u; b < top; ++b) {
            rows_[b].clear();
            if (mine[b] != 0u && has_ring(b)) at_[b] = p[b] + k[b];
        }
        return true;
    }

    TpCalls                                                  calls_;
    decltype(cs::PieceCardOps::read)                         read_;
    decltype(cs::PieceCardOps::write)                        plain_;
    decltype(cs::PieceCardOps::reset)                        reset_;
    bool                                                     taps_ = false;
    std::vector<uint8_t>              ring_;  // the seat's drafter ring follows its chat
    std::vector<uint32_t>             at_;    // rows the ring holds (positions 0..at-1)
    std::vector<std::vector<int32_t>> rows_;        // each seat's last check rows, for its settle
    std::vector<uint32_t>             checked_at_;  // and the position they start at
    std::vector<uint8_t>              reading_;     // the seat's chat is reading its prompt
    std::vector<uint8_t>              wants_;       // the seat's chat drafts from the ring
    uint64_t                          lost_ = 0u, pieces_ = 0u;
};

}  // namespace banz_qwen4_core_serve
