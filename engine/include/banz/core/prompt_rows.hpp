// SPDX-License-Identifier: Apache-2.0
// The rows of one prompt step, 1 to N chats packed chat after chat, and the rules every model's step follows around
// them: which chat a row belongs to, the row a chat's next word comes from, how far a chat's kept copy is right after
// the piece, and launches that need not wait for each other. No model: sizes, kernels and names are the caller's.
#pragma once

#include <algorithm>
#include <cstdint>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace banz::core {

// One chat's rows in the step: `rows` prompt rows from position `pos` on, in the step's rows from `first` on.
struct PromptPiece {
    uint32_t seat  = 0u;
    uint32_t pos   = 0u;
    uint32_t rows  = 0u;
    uint32_t first = 0u;

    constexpr bool     fresh() const noexcept { return pos == 0u; }
    constexpr uint32_t end() const noexcept { return pos + rows; }          // the position after its last row
    constexpr uint32_t last_row() const noexcept { return first + rows - 1u; }
};

// What a step holds at most: seats there are, positions a chat has, rows a step runs.
struct PromptRoom {
    uint32_t seats     = 0u;
    uint32_t positions = 0u;
    uint32_t rows      = 0u;
};

class PromptRows {
  public:
    // Packs the pieces in the order given (their `first` is set here). Nothing when there is no piece, a piece is
    // empty or past the room, or a seat comes twice.
    static std::optional<PromptRows> pack(std::vector<PromptPiece> pieces, const PromptRoom& room) {
        if (pieces.empty() || pieces.size() > room.seats) return std::nullopt;
        std::vector<bool> seen(room.seats, false);
        uint64_t          rows = 0u;
        for (PromptPiece& p : pieces) {
            if (p.seat >= room.seats || seen[p.seat] || p.rows == 0u) return std::nullopt;
            if (uint64_t(p.pos) + p.rows > room.positions || rows + p.rows > room.rows) return std::nullopt;
            seen[p.seat] = true;
            p.first      = uint32_t(rows);
            rows += p.rows;
        }
        return PromptRows(std::move(pieces), uint32_t(rows));
    }

    const std::vector<PromptPiece>& pieces() const noexcept { return pieces_; }
    uint32_t                        rows() const noexcept { return rows_; }
    uint32_t                        chats() const noexcept { return uint32_t(pieces_.size()); }
    bool                            one() const noexcept { return pieces_.size() == 1u; }

    // The piece row `row` (below rows()) belongs to.
    const PromptPiece& piece_of(uint32_t row) const noexcept {
        const auto after = std::upper_bound(pieces_.begin(), pieces_.end(), row,
                                            [](uint32_t r, const PromptPiece& p) { return r < p.first; });
        return *(after - 1);
    }

    // Every row's position in its chat.
    std::vector<int32_t> positions() const {
        std::vector<int32_t> out(rows_);
        for (const PromptPiece& p : pieces_) {
            for (uint32_t t = 0u; t < p.rows; ++t) out[p.first + t] = int32_t(p.pos + t);
        }
        return out;
    }

  private:
    PromptRows(std::vector<PromptPiece> pieces, uint32_t rows) : pieces_(std::move(pieces)), rows_(rows) {}

    std::vector<PromptPiece> pieces_;
    uint32_t                 rows_ = 0u;
};

// A copy of a chat's rows right up to position `kept` can take the piece: it begins afresh or where the copy reaches.
constexpr bool kept_reaches(uint32_t kept, const PromptPiece& p) noexcept { return p.fresh() || kept >= p.pos; }
// How far the copy is right after the piece; `written`: the piece's rows went into it too. 0: it is lost.
constexpr uint32_t kept_after(uint32_t kept, const PromptPiece& p, bool written) noexcept {
    return written && kept_reaches(kept, p) ? std::max(kept, p.end()) : 0u;
}

// Adds the piece's tokens (`step`: the whole step's) to its chat's log; false: the log does not end where it begins.
inline bool log_piece(std::vector<int32_t>& log, const PromptPiece& p, std::span<const int32_t> step) {
    if (log.size() != p.pos) return false;
    const auto own = step.subspan(p.first, p.rows);
    log.insert(log.end(), own.begin(), own.end());
    return true;
}

// Launches that do not need each other: as one group (`group(ops)`), or one after another (`one(op)`), the first that
// fails ends it. No launch is no group.
template <class Op, class Group, class One>
bool run_side_by_side(const std::vector<Op>& ops, bool grouped, Group&& group, One&& one) {
    if (ops.empty()) return true;
    return grouped ? group(ops) : std::all_of(ops.begin(), ops.end(), one);
}

}  // namespace banz::core
