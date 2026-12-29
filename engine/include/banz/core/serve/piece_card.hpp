// SPDX-License-Identifier: Apache-2.0
// The rows of one serve loop step on a card that offers two calls: read prompt rows of one seat (a piece; on the
// prompt's last row the card picks the greedy next token, or hands its logits) and write one row for each of several
// seats (greedy next tokens; one row alone may ask for its logits instead). A seat reads after reset() until a piece
// that wants an output on its last row; its rows after that are writes. The model gives the calls; the row split, the
// order (writes first, then pieces seat by seat, each cut to the card's row cap) and the checks are here. A card with
// a verify call also takes several write rows of one seat (a draft verify: the anchor, then its drafts, greedy rows
// only), seats with as many rows in one call. A card with a mixed call runs a step of pieces and single writes as ONE
// call (its fused step; the loop's mixed setting asks its fit first, banz/core/read_write_order.hpp). A card with a
// joined call runs one writer's draft, verify and accept in one call (banz/core/serve/joined_cycle.hpp). A row the card
// cannot run (several write rows of one seat without the verify call, or with logits; rows of a seat out of order)
// refuses the step. A card with a batched read call takes whole pieces of several seats in one call (its seat and row
// caps and its fit say which); without it, or with fewer than two such pieces, the pieces read seat by seat.
#pragma once

#include "banz/core/serve/joined_cycle.hpp"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace banz::core::serve {

// A step of prompt pieces and writers as the card sees it before it runs: its fit keeps a piece, cuts it (fewer rows,
// then not its prompt's end) or drops it (rows 0); writers are not cut.
struct MixedStep {
    struct Piece {
        uint32_t seat  = 0u;
        uint32_t start = 0u;     // the piece's first prompt position
        uint32_t rows  = 0u;
        bool     last  = false;  // its prompt ends with this piece
    };
    std::vector<uint32_t> seats;  // the writers, one row each, at `pos`
    std::vector<uint32_t> pos;
    std::vector<Piece>    pieces;
};

// One run of a mixed call: a writer's one row (`write`) or a prompt piece (`last`: its prompt ends there).
struct MixedRun {
    uint32_t                 seat   = 0u;
    uint32_t                 pos    = 0u;
    std::span<const int32_t> toks{};
    bool                     write  = false;
    bool                     last   = false;
    bool                     logits = false;  // the run's output row's logits are wanted too
    RowAsk*                  ask    = nullptr;  // logits wanted for a draw the card may make itself
};

// A verify's full rows, wanted when a seat's rows are drawn on the host: `rows[i]` the logits of verify row i (the
// order of `next`), `scales[i]` its logit scale (1 without one). `greedy` false: no seat of the call wants greedy
// tokens, the card may skip them. `asks[i]` (null: none) is row i's draw: a row the card draws itself needs no logits.
struct VerifyLogits {
    bool                            greedy = true;
    std::vector<std::vector<float>> rows;
    std::vector<float>              scales;
    std::vector<RowAsk*>            asks;
    std::vector<uint8_t>            want;  // 1: row i goes to the host (its seat draws there), 0: a greedy seat's row
};

struct PieceCardOps {
    // Prompt rows `toks` at positions [pos, pos + toks.size()) of `seat`. `last`: the prompt ends here; then `next`
    // gets the greedy token and, when `logits` is not null, the last row's logits are written there.
    std::function<bool(uint32_t seat, uint32_t pos, std::span<const int32_t> toks, bool last, int32_t& next,
                       std::vector<float>* logits, std::string& err)>
        read;
    // One row a seat: `toks[i]` at `pos[i]` of `seats[i]`; `next[i]` gets the greedy token.
    std::function<bool(std::span<const int32_t> toks, std::span<const uint32_t> pos, std::span<const uint32_t> seats,
                       std::vector<int32_t>& next, std::string& err)>
        write;
    // One row alone with its full logits (a chat that samples on the host): the row as the card made it (an FP8 head's
    // BF16 row, not yet scaled) and `scale` its logit scale (1 without one); the draw applies the scale, one rounding.
    std::function<bool(int32_t tok, uint32_t pos, uint32_t seat, std::vector<float>& logits, float& scale,
                       std::string& err)>
        write_logits;
    // The step's single write rows in ONE call when one of them wants its logits (greedy and drawn chats together):
    // `next[i]` run i's greedy token, `rows` the logits and scale of each run with `logits` (or its ask drawn). Empty:
    // write_logits, a row at a time.
    std::function<bool(std::span<const MixedRun> runs, std::vector<int32_t>& next, VerifyLogits& rows, std::string& err)>
        write_runs;
    // The piece that ends a prompt whose first token is drawn (run.ask): drawn by the card or its logits. Empty: read.
    std::function<bool(const MixedRun& run, std::vector<float>& logits, std::string& err)> read_run;
    // A draft verify of `rows` rows a seat: seat `seats[b]` gets `toks[b * rows + j]` at `pos[b] + j`; `next` gets
    // every row's greedy token in the same order, `logits` (when not null) every row's full row. Empty: the card
    // verifies no drafts.
    std::function<bool(std::span<const int32_t> toks, std::span<const uint32_t> pos, std::span<const uint32_t> seats,
                       uint32_t rows, std::vector<int32_t>& next, VerifyLogits* logits, std::string& err)>
        verify;
    // The writers (first) and the prompt pieces of one step in one call: `next[i]` gets run i's greedy token (a writer,
    // a piece that ends its prompt), `logits[i]` its output row when runs[i].logits. Empty: no step mixes on this card.
    std::function<bool(std::span<const MixedRun> runs, std::vector<int32_t>& next,
                       std::vector<std::vector<float>>& logits, std::string& err)>
        mixed;
    // The card's cut of a mixed step, false when it does not take it whole (empty: it takes every one).
    std::function<bool(MixedStep& step)> fit;
    // The joined cycle of one writer (banz/core/serve/joined_cycle.hpp). Empty: the card has none.
    std::function<bool(const JoinedAsk& ask, JoinedOut& out, std::string& err)> joined;
    bool joined_draws = false;  // the joined cycle also takes a chat whose settings draw its tokens (JoinedAsk::req)
    // A mixed step that left a prompt piece out owes it: the next step is not mixed, so the pieces read by themselves.
    bool fair_mixed = false;
    // The seat's state is dead; a new chat reads from position 0.
    std::function<bool(uint32_t seat, std::string& err)> reset;
    uint32_t max_read_rows = 0u;  // most rows a read call takes (0: no cap)
    // A batched read: whole pieces of several seats in one call, every run a read in step order; `next[i]` gets run
    // i's greedy token when it ends its prompt, `logits[i]` its output row when runs[i].logits. Empty: seat by seat.
    std::function<bool(std::span<const MixedRun> runs, std::vector<int32_t>& next,
                       std::vector<std::vector<float>>& logits, std::string& err)>
        read_batch;
    // The card's pick for a batched read (`step.seats`: the step's writers, for its budget): a piece it leaves out
    // gets rows 0 and reads alone; a piece is never cut. Empty: it takes every piece offered.
    std::function<bool(MixedStep& step)> read_fit;
    uint32_t max_read_seats = 0u;  // most pieces in one batched read (0 or 1: no batched read)
    uint32_t max_batch_rows = 0u;  // most rows in one batched read (0: no cap)
};

class PieceCard {
public:
    PieceCard(PieceCardOps ops, uint32_t seats) : ops_(std::move(ops)), reading_(seats, true) {}

    bool reset(uint32_t seat, std::string& err) {
        if (seat >= reading_.size()) return (err = "seat " + std::to_string(seat) + " past the card's seats", false);
        if (ops_.reset && !ops_.reset(seat, err)) return false;
        reading_[seat] = true;
        return true;
    }

    // `rows[i]` has slot_id, position, token, want_logits, want_greedy. `logits[i]` is filled for want_logits rows,
    // `greedy[i]` for want_greedy rows (-1 elsewhere).
    template <class Row>
    bool step(const std::vector<Row>& rows, std::vector<std::vector<float>>& logits, std::vector<int32_t>& greedy,
              std::string& err) {
        logits.assign(rows.size(), {});
        greedy.assign(rows.size(), -1);
        scales_.assign(rows.size(), 1.0f);
        std::vector<Group> groups;
        if (!split(rows, groups, err)) return false;
        if (ops_.mixed && mixable(groups)) return run_mixed(rows, groups, logits, greedy, err);
        if (!run_writes(rows, groups, logits, greedy, err)) return false;
        if (!run_verifies(rows, groups, logits, greedy, err)) return false;
        std::vector<bool> batched(groups.size(), false);
        if (!run_read_batch(rows, groups, batched, logits, greedy, err)) return false;
        for (size_t i = 0u; i < groups.size(); ++i) {
            if (groups[i].read && !batched[i] && !run_read(rows, groups[i], logits, greedy, err)) return false;
        }
        return true;
    }
    // The card reads several seats' pieces in one call.
    bool batches_reads() const noexcept { return static_cast<bool>(ops_.read_batch) && ops_.max_read_seats > 1u; }

    bool reading(uint32_t seat) const noexcept { return seat < reading_.size() && reading_[seat]; }
    // The logit scale of row `row`'s logits in the last step (1: the row is final as it is).
    float scale(size_t row) const noexcept { return row < scales_.size() ? scales_[row] : 1.0f; }
    // The card takes a step of pieces and writers whole, cut as its fit says: it has the mixed call and the fit agrees.
    bool fit(MixedStep& step) {
        if (!mixes() || std::exchange(owed_, false)) return false;
        if (ops_.fit && !ops_.fit(step)) return false;
        owed_ = ops_.fair_mixed && std::any_of(step.pieces.begin(), step.pieces.end(),
                                               [](const MixedStep::Piece& p) { return p.rows == 0u; });
        return true;
    }
    // The card has the mixed call (else a step of pieces and writes runs as its separate calls).
    bool mixes() const noexcept { return static_cast<bool>(ops_.mixed); }
    bool joins() const noexcept { return static_cast<bool>(ops_.joined); }
    // The joined cycle of a writing seat; an answer that does not fit the ask is a failed call.
    bool joined(const JoinedAsk& ask, JoinedOut& out, std::string& err) {
        out = JoinedOut{};
        if (!joins() || ask.seat >= reading_.size() || reading_[ask.seat]) return true;
        if (ask.req != nullptr && !ops_.joined_draws) return true;
        if (!ops_.joined(ask, out, err)) return false;
        const bool picks = ask.req == nullptr || out.picks.size() == size_t(out.accepted) + 1u;
        if (out.declined || (out.drafts.size() + 1u == ask.rows && out.accepted <= out.drafts.size() && picks)) return true;
        return (err = "seat " + std::to_string(ask.seat) + ": the joined cycle kept " + std::to_string(out.accepted) +
                      " of " + std::to_string(out.drafts.size()) + " drafts for a block of " + std::to_string(ask.rows),
                false);
    }
    // The seat holds a saved prefix (put there by the model's prefix store): it reads on from there, no reset.
    bool resume(uint32_t seat, std::string& err) {
        if (seat >= reading_.size()) return (err = "seat " + std::to_string(seat) + " past the card's seats", false);
        reading_[seat] = true;
        return true;
    }

private:
    struct Group {
        uint32_t seat  = 0u;
        size_t   first = 0u;
        size_t   count = 0u;
        bool     read  = false;
    };

    // The row's draw ask, for rows that carry one.
    template <class Row>
    static RowAsk* ask_of(const Row& r) noexcept {
        if constexpr (requires { r.ask; }) return r.ask;
        else return nullptr;
    }
    template <class Row>
    static bool wants(const Row& r) noexcept {
        return r.want_logits || r.want_greedy;
    }

    template <class Row>
    bool split(const std::vector<Row>& rows, std::vector<Group>& groups, std::string& err) const {
        std::vector<bool> seen(reading_.size(), false);
        for (size_t i = 0u; i < rows.size();) {
            const uint32_t seat = rows[i].slot_id;
            if (seat >= reading_.size()) return (err = "row of seat " + std::to_string(seat) + " past the seats", false);
            if (seen[seat]) return (err = "rows of seat " + std::to_string(seat) + " apart in one step", false);
            seen[seat] = true;
            Group g{seat, i, 1u, reading_[seat]};
            while (i + g.count < rows.size() && rows[i + g.count].slot_id == seat) {
                if (rows[i + g.count].position != rows[i + g.count - 1u].position + 1) {
                    return (err = "rows of seat " + std::to_string(seat) + " out of order", false);
                }
                ++g.count;
            }
            if (!g.read && g.count != 1u && !verifiable(rows, g, err)) return false;
            groups.push_back(g);
            i += g.count;
        }
        return true;
    }

    template <class Row>
    bool run_writes(const std::vector<Row>& rows, const std::vector<Group>& groups,
                    std::vector<std::vector<float>>& logits, std::vector<int32_t>& greedy, std::string& err) {
        if (ops_.write_runs && any_full_write(rows, groups)) return run_write_runs(rows, groups, logits, greedy, err);
        std::vector<int32_t>  toks;
        std::vector<uint32_t> pos;
        std::vector<uint32_t> seats;
        std::vector<size_t>   at;
        for (const Group& g : groups) {
            if (g.read || g.count != 1u) continue;
            const Row& r = rows[g.first];
            if (r.want_logits) {
                if (!ops_.write_logits(r.token, uint32_t(r.position), g.seat, logits[g.first], scales_[g.first], err)) {
                    return false;
                }
                if (r.want_greedy) greedy[g.first] = best(logits[g.first]);
                continue;
            }
            toks.push_back(r.token);
            pos.push_back(uint32_t(r.position));
            seats.push_back(g.seat);
            at.push_back(g.first);
        }
        if (toks.empty()) return true;
        std::vector<int32_t> next;
        if (!ops_.write(toks, pos, seats, next, err)) return false;
        if (next.size() != toks.size()) return (err = "the card wrote " + std::to_string(next.size()) + " of " +
                                                       std::to_string(toks.size()) + " rows", false);
        for (size_t k = 0u; k < at.size(); ++k) greedy[at[k]] = rows[at[k]].want_greedy ? next[k] : -1;
        return true;
    }

    template <class Row>
    static bool any_full_write(const std::vector<Row>& rows, const std::vector<Group>& groups) noexcept {
        return std::any_of(groups.begin(), groups.end(), [&rows](const Group& g) {
            return !g.read && g.count == 1u && rows[g.first].want_logits;
        });
    }
    // The card drew the row or gave its logits.
    static bool answered(const RowAsk* ask, const std::vector<float>& row) noexcept {
        return !row.empty() || (ask != nullptr && ask->drawn.has_value());
    }

    // Every single write row in one call, the drawn ones among them.
    template <class Row>
    bool run_write_runs(const std::vector<Row>& rows, const std::vector<Group>& groups,
                        std::vector<std::vector<float>>& logits, std::vector<int32_t>& greedy, std::string& err) {
        std::vector<MixedRun> runs;
        std::vector<size_t>   at;
        VerifyLogits          full;
        full.greedy = false;
        for (const Group& g : groups) {
            if (g.read || g.count != 1u) continue;
            const Row& r = rows[g.first];
            runs.push_back({g.seat, uint32_t(r.position), std::span<const int32_t>(&r.token, 1u), true, false,
                            r.want_logits, ask_of(r)});
            at.push_back(g.first);
            full.greedy = full.greedy || r.want_greedy;
        }
        std::vector<int32_t> next;
        full.rows.resize(runs.size());
        full.scales.assign(runs.size(), 1.0f);
        if (!ops_.write_runs(runs, next, full, err)) return false;
        for (size_t k = 0u; k < runs.size(); ++k) {
            if (next.size() != runs.size() || (runs[k].logits && !answered(runs[k].ask, full.rows[k]))) {
                return (err = "the card answered not every one of " + std::to_string(runs.size()) + " write rows", false);
            }
            if (rows[at[k]].want_greedy) greedy[at[k]] = next[k];
            logits[at[k]]  = std::move(full.rows[k]);
            scales_[at[k]] = full.scales[k];
        }
        return true;
    }

    // Several write rows of one seat: a draft verify, greedy rows only, on a card with the verify call.
    template <class Row>
    bool verifiable(const std::vector<Row>& rows, const Group& g, std::string& err) const {
        const std::string seat = std::to_string(g.seat);
        if (!ops_.verify) {
            return (err = "seat " + seat + " writes " + std::to_string(g.count) +
                          " rows: this card takes one write row a seat (no draft verify)", false);
        }
        // Every row greedy, or every row drawn on the host from its full row.
        const bool full = rows[g.first].want_logits;
        for (size_t k = g.first; k < g.first + g.count; ++k) {
            if (rows[k].want_logits != full || rows[k].want_greedy == full) {
                return (err = "seat " + seat + " verifies rows of mixed kinds: every row greedy or every row full",
                        false);
            }
        }
        return true;
    }

    // The verify groups, one card call for the seats with as many rows.
    template <class Row>
    bool run_verifies(const std::vector<Row>& rows, const std::vector<Group>& groups,
                      std::vector<std::vector<float>>& logits, std::vector<int32_t>& greedy, std::string& err) {
        std::vector<const Group*> left;
        for (const Group& g : groups) {
            if (!g.read && g.count > 1u) left.push_back(&g);
        }
        while (!left.empty()) {
            const size_t              n = left.front()->count;
            std::vector<const Group*> same;
            std::vector<const Group*> rest;
            for (const Group* g : left) (g->count == n ? same : rest).push_back(g);
            left.swap(rest);
            if (!run_verify(rows, same, uint32_t(n), logits, greedy, err)) return false;
        }
        return true;
    }

    template <class Row>
    bool run_verify(const std::vector<Row>& rows, const std::vector<const Group*>& same, uint32_t n,
                    std::vector<std::vector<float>>& logits, std::vector<int32_t>& greedy, std::string& err) {
        std::vector<int32_t>  toks;
        std::vector<uint32_t> pos;
        std::vector<uint32_t> seats;
        VerifyLogits          full;
        bool                  any_full = false;
        full.greedy                    = false;
        for (const Group* g : same) {
            for (size_t k = g->first; k < g->first + n; ++k) {
                toks.push_back(rows[k].token);
                full.asks.push_back(ask_of(rows[k]));
                full.want.push_back(rows[k].want_logits ? 1u : 0u);
            }
            pos.push_back(uint32_t(rows[g->first].position));
            seats.push_back(g->seat);
            (rows[g->first].want_logits ? any_full : full.greedy) = true;
        }
        std::vector<int32_t> next;
        if (!ops_.verify(toks, pos, seats, n, next, any_full ? &full : nullptr, err)) return false;
        const bool rows_ok = next.size() == toks.size() &&
                             (!any_full || (full.rows.size() == toks.size() && full.scales.size() == toks.size()));
        if (!rows_ok) return (err = "the card verified " + std::to_string(next.size()) + " of " +
                                    std::to_string(toks.size()) + " rows", false);
        for (size_t b = 0u; b < same.size(); ++b) {
            const size_t first = same[b]->first;
            for (uint32_t j = 0u; j < n; ++j) {
                if (!rows[first].want_logits) {
                    greedy[first + j] = next[b * n + j];
                    continue;
                }
                logits[first + j]  = std::move(full.rows[b * n + j]);
                scales_[first + j] = full.scales[b * n + j];
            }
        }
        return true;
    }

    // Pieces and single writes, no verify: one mixed call.
    static bool mixable(const std::vector<Group>& groups) noexcept {
        bool reads = false, writes = false;
        for (const Group& g : groups) {
            if (!g.read && g.count > 1u) return false;
            (g.read ? reads : writes) = true;
        }
        return reads && writes;
    }

    // The writers' rows first, then the pieces seat by seat, in one call; the outputs go where the rows want them.
    template <class Row>
    bool run_mixed(const std::vector<Row>& rows, const std::vector<Group>& groups,
                   std::vector<std::vector<float>>& logits, std::vector<int32_t>& greedy, std::string& err) {
        std::vector<int32_t> toks;
        for (const Row& r : rows) toks.push_back(r.token);
        std::vector<MixedRun> runs;
        std::vector<size_t>   out;  // each run's last row
        for (const bool write : {true, false}) {
            for (const Group& g : groups) {
                if (g.read == write) continue;
                const size_t end = g.first + g.count - 1u;
                runs.push_back({g.seat, uint32_t(rows[g.first].position),
                                std::span<const int32_t>(toks).subspan(g.first, g.count), write,
                                !write && wants(rows[end]), rows[end].want_logits, ask_of(rows[end])});
                out.push_back(end);
            }
        }
        std::vector<int32_t>            next;
        std::vector<std::vector<float>> lg;
        if (!ops_.mixed(runs, next, lg, err)) return false;
        if (next.size() != runs.size() || lg.size() != runs.size()) {
            return (err = "the card's mixed call answered " + std::to_string(next.size()) + " of " +
                          std::to_string(runs.size()) + " runs", false);
        }
        for (size_t i = 0u; i < runs.size(); ++i) {
            if (!runs[i].write && !runs[i].last) continue;
            if (rows[out[i]].want_greedy) greedy[out[i]] = next[i];
            if (rows[out[i]].want_logits) logits[out[i]] = std::move(lg[i]);
            if (!runs[i].write) reading_[runs[i].seat] = false;
        }
        return true;
    }

    template <class Row>
    bool run_read(const std::vector<Row>& rows, const Group& g, std::vector<std::vector<float>>& logits,
                  std::vector<int32_t>& greedy, std::string& err) {
        const size_t end  = g.first + g.count;
        const bool   last = wants(rows[end - 1u]);
        const size_t cap  = ops_.max_read_rows > 0u ? ops_.max_read_rows : g.count;
        std::vector<int32_t> toks;
        for (size_t at = g.first; at < end; at += cap) {
            const size_t n = std::min(cap, end - at);
            toks.clear();
            for (size_t k = at; k < at + n; ++k) toks.push_back(rows[k].token);
            const bool piece_last = last && at + n == end;
            const size_t out = end - 1u;
            if (piece_last && ask_of(rows[out]) != nullptr && ops_.read_run) {
                const MixedRun run{g.seat, uint32_t(rows[at].position), toks, false, true, true, ask_of(rows[out])};
                if (!ops_.read_run(run, logits[out], err)) return false;
                continue;
            }
            int32_t next = -1;
            std::vector<float>* lg = (piece_last && rows[out].want_logits) ? &logits[out] : nullptr;
            if (!ops_.read(g.seat, uint32_t(rows[at].position), toks, piece_last, next, lg, err)) return false;
            if (piece_last && rows[out].want_greedy) greedy[out] = next;
        }
        if (last) reading_[g.seat] = false;
        return true;
    }

    // The pieces a batched read may take, in step order: whole pieces (no cut), within the seat and row caps.
    template <class Row>
    MixedStep batch_offer(const std::vector<Row>& rows, const std::vector<Group>& groups,
                          std::vector<size_t>& at) const {
        MixedStep m;
        size_t    sum = 0u;
        for (size_t i = 0u; i < groups.size(); ++i) {
            const Group& g = groups[i];
            if (!g.read) {
                m.seats.push_back(g.seat);
                m.pos.push_back(uint32_t(rows[g.first].position));
                continue;
            }
            const bool whole = ops_.max_read_rows == 0u || g.count <= ops_.max_read_rows;
            const bool room  = ops_.max_batch_rows == 0u || sum + g.count <= ops_.max_batch_rows;
            if (!whole || !room || m.pieces.size() >= ops_.max_read_seats) continue;
            sum += g.count;
            m.pieces.push_back({g.seat, uint32_t(rows[g.first].position), uint32_t(g.count),
                                wants(rows[g.first + g.count - 1u])});
            at.push_back(i);
        }
        return m;
    }

    // Several seats' pieces in one call when the card batches reads and its fit keeps two or more of them whole;
    // `batched[i]` marks the groups it read.
    template <class Row>
    bool run_read_batch(const std::vector<Row>& rows, const std::vector<Group>& groups, std::vector<bool>& batched,
                        std::vector<std::vector<float>>& logits, std::vector<int32_t>& greedy, std::string& err) {
        if (!batches_reads()) return true;
        std::vector<size_t> at;
        MixedStep           m = batch_offer(rows, groups, at);
        if (m.pieces.size() < 2u || (ops_.read_fit && !ops_.read_fit(m))) return true;
        std::vector<int32_t>  toks;
        for (const Row& r : rows) toks.push_back(r.token);
        std::vector<MixedRun> runs;
        std::vector<size_t>   kept;
        for (size_t k = 0u; k < m.pieces.size(); ++k) {
            const Group& g = groups[at[k]];
            if (m.pieces[k].rows != g.count) continue;  // left out (or cut): it reads alone
            const size_t end = g.first + g.count - 1u;
            runs.push_back({g.seat, uint32_t(rows[g.first].position),
                            std::span<const int32_t>(toks).subspan(g.first, g.count), false, wants(rows[end]),
                            rows[end].want_logits, ask_of(rows[end])});
            kept.push_back(at[k]);
        }
        if (runs.size() < 2u) return true;
        std::vector<int32_t>            next;
        std::vector<std::vector<float>> lg;
        if (!ops_.read_batch(runs, next, lg, err)) return false;
        if (next.size() != runs.size() || lg.size() != runs.size()) {
            return (err = "the card's batched read answered " + std::to_string(next.size()) + " of " +
                          std::to_string(runs.size()) + " pieces", false);
        }
        for (size_t i = 0u; i < runs.size(); ++i) {
            const Group& g   = groups[kept[i]];
            const size_t end = g.first + g.count - 1u;
            batched[kept[i]] = true;
            if (!runs[i].last) continue;
            if (rows[end].want_greedy) greedy[end] = next[i];
            if (rows[end].want_logits) logits[end] = std::move(lg[i]);
            reading_[g.seat] = false;
        }
        return true;
    }

    static int32_t best(const std::vector<float>& row) noexcept {
        int32_t at = -1;
        for (size_t i = 0u; i < row.size(); ++i) {
            if (at < 0 || row[i] > row[size_t(at)]) at = int32_t(i);
        }
        return at;
    }

    PieceCardOps       ops_;
    std::vector<bool>  reading_;
    std::vector<float> scales_;  // the last step's logit scale a row
    bool               owed_ = false;  // the last mixed step left a piece out (PieceCardOps::fair_mixed)
};

}  // namespace banz::core::serve
