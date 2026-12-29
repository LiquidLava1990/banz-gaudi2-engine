// List need: a key index layer makes only the lists, and only the rows of them, that this launch reads.
//
// A key index layer turns its score sum into lists: a block list that later index layers search in (the candidate
// source layer) and the key list that attention builds its tiles from. Two parts of that work are read by nobody:
//   1. A prompt launch that ends below the first layer that searches in the block list (a prompt read that runs only
//      the lower layers, core/prompt_pass.hpp) still selects and emits the block list. At 40K tokens that is 17 of 20
//      launches; recording rec1 shows 16 to 29 ms a launch between the score sum and the key list (M).
//   2. When attention builds its tiles in shards over the cards, each card reads the rows of its own shard from its
//      own list (core/key_search/rows_split_chain.hpp shard_plan), yet selects and emits all rows.
//
// BANZ_CORE_LIST_NEED (off by default): 1 leaves the unread block list out, 2 also cuts select and emit of the key
// list to the rows this card reads. Scores, sums and queries stay as they are, on every row.
// Why nothing that is read can change: the lists are made new in each launch, a list left out has no reader inside the
// launch's op range, and select and emit take one member a row, each row from its own scores only, so a launch over a
// part of the rows writes the same words into them. The rows come from the same shard_plan call the builder makes, and
// the builder refuses to read a row that was not made.
#pragma once

#include "early_shard.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>

namespace banz::core::key_search {

inline constexpr const char* kListNeedEnv = "BANZ_CORE_LIST_NEED";

// 0 off, 1 unread block lists, 2 also the rows; anything else is 0 with `bad` set.
constexpr uint32_t list_need_parse(const char* v, bool* bad = nullptr) noexcept {
    const bool unset = v == nullptr || v[0] == '\0';
    const bool known = unset || (v[0] >= '0' && v[0] <= '2' && v[1] == '\0');
    if (bad != nullptr) *bad = !known;
    return unset || !known ? 0u : static_cast<uint32_t>(v[0] - '0');
}

// The switch, read once; a bad value is said on stderr and is off.
inline uint32_t list_need_mode() noexcept {
    static const uint32_t mode = [] {
        bool           bad = false;
        const uint32_t m   = list_need_parse(std::getenv(kListNeedEnv), &bad);
        if (bad) std::fprintf(stderr, "[WARN] %s is not 0, 1 or 2: off\n", kListNeedEnv);
        return m;
    }();
    return mode;
}

// The ops of a step's plan that read one list, by position; only the first one matters.
class ListReaders {
public:
    void add(size_t op_pos) noexcept { first_ = std::min(first_, op_pos); }
    // Whether a launch of the ops [0, end) has a reader; end 0 is the whole step.
    bool read_in(size_t end) const noexcept { return first_ != kNone && (end == 0u || first_ < end); }

private:
    static constexpr size_t kNone = std::numeric_limits<size_t>::max();
    size_t                  first_ = kNone;
};

// The rows a launch over `grid_rows` rows is cut to; empty: it stays whole (no rows named, all of them, or rows past
// the grid).
constexpr RowSpan cut_rows(RowSpan need, uint32_t grid_rows) noexcept {
    return need.empty() || need.r1 > grid_rows || need.rows() == grid_rows ? RowSpan{} : need;
}

// The rows of each list (by its card address) that this step makes; a list without a note is made whole. A step has a
// handful of lists, so the notes are a short array; a list past it stays whole.
class ListRowsNotes {
public:
    void begin(uint64_t gen) noexcept {
        gen_   = gen;
        count_ = 0u;
    }
    void note(uint64_t list, RowSpan rows) noexcept {
        if (rows.empty() || count_ == notes_.size()) return;
        notes_[count_++] = Note{list, rows};
    }
    bool get(uint64_t gen, uint64_t list, RowSpan& out) const noexcept {
        if (gen == 0u || gen != gen_) return false;
        for (size_t i = 0u; i < count_; ++i) {
            if (notes_[i].list != list) continue;
            out = notes_[i].rows;
            return true;
        }
        return false;
    }
    // Whether the rows `want` of `list` are made in this step.
    bool holds(uint64_t gen, uint64_t list, RowSpan want) const noexcept {
        RowSpan made;
        return want.empty() || !get(gen, list, made) || covers(made, want);
    }

private:
    struct Note {
        uint64_t list = 0u;
        RowSpan  rows{};
    };
    std::array<Note, 32> notes_{};
    size_t               count_ = 0u;
    uint64_t             gen_   = 0u;
};

// Whether one tile build serves every layer that reads layer `lid`'s list: all layers in the plan (`on`) with the same
// list (`same_list(layer)`) are in the layer's own tile group (0: none). Else a later layer builds from the list again,
// with rows of its own.
template <class On, class Group, class SameList>
bool one_build(const On& on, const Group& group, size_t lid, SameList same_list) {
    if (lid >= on.size() || on[lid] == 0u || group[lid] == 0u) return false;
    for (size_t l = 0u; l < on.size(); ++l) {
        if (on[l] != 0u && same_list(l) && group[l] != group[lid]) return false;
    }
    return true;
}

// Lists left out and launches cut on one rank; note_*() says when to print the proof line: the first of each kind,
// then every 256th.
class NeedTally {
public:
    bool     note_unread() noexcept { return ++unread_ == 1u || every(); }
    bool     note_cut() noexcept { return ++cut_ == 1u || every(); }
    uint64_t unread() const noexcept { return unread_; }
    uint64_t cut() const noexcept { return cut_; }

private:
    bool     every() const noexcept { return (unread_ + cut_) % 256u == 0u; }
    uint64_t unread_ = 0u;
    uint64_t cut_    = 0u;
};

}  // namespace banz::core::key_search
