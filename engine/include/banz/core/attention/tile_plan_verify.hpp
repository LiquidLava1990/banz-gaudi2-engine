// Tile plan check: a plan built on many threads gives the card the words one thread gives.
//
// Why a check: tile_plan_threads.hpp lets several threads build one attention tile plan, each chunk whole on the
// thread that claimed it. The words the card reads must depend neither on which thread built which chunk nor on
// where that thread's slab kept the tile. BANZ_TILE_PLAN_VERIFY=1 (off by default; a check run, never a speed run:
// every pooled plan is built twice) builds each pooled plan again on the calling thread and compares both in card
// order; the card gets the second.
//
// What counts: per tile its fields (chunk, kind, key block) and the words the card reads, tile after tile. A tile is
// a key word per slot, then a slot word per slot (negative: empty), then mask rows. The gather reads a key word only
// where its slot word is not negative, so an empty slot's key word, left as the slab held it on one thread as on
// many, counts as zero. The card's mask tensors cover the chunk's rows only, so mask rows past them, which a tile may
// have room for and which no build clears, never count (tile_card_words; v1 on four cards, 12-23: 2,299 of 6,912
// pooled plans first differed there, at row 16 of a 64 row tile holding a chunk of 16 rows).
//
// Proof, not chance: the rebuild's slab is filled with a poison word first (plan_poison_word), so a card word the
// builder leaves unwritten differs instead of matching the pooled words slab 0 already held, and every differing
// word is counted (plan_words_differing), not only the first.
#pragma once

#include "banz/core/switch_text.hpp"
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace banz::core::attention {

// Where a tile keeps the words the card reads: `slots` key words, then `slots` slot words, then mask words up to
// `words`.
struct TileWords {
    uint32_t slots = 0u;
    uint32_t words = 0u;
};

// The words of a tile the card reads: `slots` key and slot words, then the chunk's `rows` mask rows of `row_words`
// each, not the rows the tile has room for. Words 0 (refused by add_tile) when they pass the tile's `room`.
constexpr TileWords tile_card_words(uint32_t slots, uint32_t rows, uint32_t row_words, uint32_t room) noexcept {
    const uint64_t words = 2ull * slots + static_cast<uint64_t>(rows) * row_words;
    return {slots, words <= room ? static_cast<uint32_t>(words) : 0u};
}

// One plan in card order.
class PlanCardWords {
public:
    void clear() noexcept {
        words_.clear();
        tiles_ = 0u;
        refused_ = 0u;
    }

    // One tile in plan order; false, nothing added and the refusal counted, when there is no tile or the layout does
    // not fit.
    bool add_tile(uint32_t chunk, uint32_t kind, uint32_t key_block, const uint32_t* tile, TileWords lay) {
        if (tile == nullptr || lay.slots == 0u || lay.words < 2u * lay.slots) {
            ++refused_;
            return false;
        }
        words_.insert(words_.end(), {chunk, kind, key_block});
        const uint32_t* const slot = tile + lay.slots;
        for (uint32_t s = 0u; s < lay.slots; ++s) {
            words_.push_back(static_cast<int32_t>(slot[s]) < 0 ? 0u : tile[s]);
        }
        words_.insert(words_.end(), slot, tile + lay.words);
        ++tiles_;
        return true;
    }

    // A word of the plan beside its tiles (its longest union).
    void add_word(uint32_t word) { words_.push_back(word); }

    size_t tiles() const noexcept { return tiles_; }
    size_t refused() const noexcept { return refused_; }
    const std::vector<uint32_t>& words() const noexcept { return words_; }

private:
    std::vector<uint32_t> words_;
    size_t tiles_ = 0u;
    size_t refused_ = 0u;
};

inline constexpr size_t kPlanSame = static_cast<size_t>(-1);

// The first word where two plans differ (a shorter plan differs at its end; a plan that refused a tile was not read
// whole and differs at word 0), or kPlanSame.
inline size_t plan_first_difference(const PlanCardWords& a, const PlanCardWords& b) noexcept {
    if (a.refused() != 0u || b.refused() != 0u) return 0u;
    const std::vector<uint32_t>& x = a.words();
    const std::vector<uint32_t>& y = b.words();
    const size_t n = x.size() < y.size() ? x.size() : y.size();
    for (size_t i = 0u; i < n; ++i) {
        if (x[i] != y[i]) return i;
    }
    return x.size() == y.size() ? kPlanSame : n;
}

// Every word where two plans differ: the differing words they share plus every word past the shorter one; a plan
// that refused a tile was not read whole and differs in every word of the longer plan, at least 1.
inline size_t plan_words_differing(const PlanCardWords& a, const PlanCardWords& b) noexcept {
    const std::vector<uint32_t>& x = a.words();
    const std::vector<uint32_t>& y = b.words();
    const size_t longer = x.size() > y.size() ? x.size() : y.size();
    if (a.refused() != 0u || b.refused() != 0u) return longer > 0u ? longer : 1u;
    const size_t n = x.size() < y.size() ? x.size() : y.size();
    size_t differ = longer - n;
    for (size_t i = 0u; i < n; ++i) differ += x[i] != y[i] ? 1u : 0u;
    return differ;
}

// The word the one thread rebuild's slab is filled with before that build, so a card word the builder does not
// write differs from the pooled plan instead of showing what the slab held (slab 0 holds the pooled chunk 0 words
// and the last check's poison). Check `n` and n + 1 poison with other words; never 0, -1 or negative (an empty slot).
inline uint32_t plan_poison_word(uint64_t n) noexcept {
    return 0x5A000000u | static_cast<uint32_t>(n & 0x00FFFFFFull);
}

// Plans one attention cache compared; a report line is due on the first, every 256th and the first 16 that differ.
class PlanVerifyTally {
public:
    static constexpr uint64_t kEvery = 256u;
    static constexpr uint64_t kDifferLines = 16u;

    bool record(bool same, size_t words, size_t differing = 0u) noexcept {
        ++compared_;
        words_ += words;
        differing_words_ += differing;
        if (!same) ++differed_;
        return compared_ == 1u || compared_ % kEvery == 0u || (!same && differed_ <= kDifferLines);
    }

    uint64_t compared() const noexcept { return compared_; }
    uint64_t differed() const noexcept { return differed_; }
    uint64_t words() const noexcept { return words_; }
    uint64_t differing_words() const noexcept { return differing_words_; }

private:
    uint64_t compared_ = 0u;
    uint64_t differed_ = 0u;
    uint64_t words_ = 0u;
    uint64_t differing_words_ = 0u;
};

// Reads the switch now; only "1" turns the check on.
inline bool plan_verify_from_env() noexcept { return ::banz::core::sw::is_one("BANZ_TILE_PLAN_VERIFY"); }

// The switch of this process, read once.
inline bool plan_verify_on() noexcept {
    static const bool on = plan_verify_from_env();
    return on;
}

}  // namespace banz::core::attention
