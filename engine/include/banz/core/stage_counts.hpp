// SPDX-License-Identifier: Apache-2.0
#pragma once
// Core stage counts a router launch writes on the card: one u32 per list section, the number of stages the firmware
// list starts (core sheet lanes/speed4-20261222/core/sheets/stage_counts.md; no model part in here). A model binding
// names its sections, its router launches (one slot each, one per expert layer on a card), where the config block
// sits in the launch's own config words and where the rows sit in the card region the launch writes.
//
// Rows: each slot is a count row (lane s = section s, the words the lists read) and a log row (the same counts, lane
// 63 = the active value; never reset, for checks). Every launch writes its own two rows and sets every other slot's
// count row back to full (the jobs), and the host fills every count row with full before the first step. A slot so
// holds counts only from its own launch until the next launch of another layer, and a list that reads before its
// launch wrote sees full and runs every stage: a late word never skips a stage.

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace banz::core {

inline constexpr uint32_t kCountLanes       = 64u;               // one TPC vector row of u32 words
inline constexpr uint32_t kCountMaxSections = kCountLanes - 1u;  // lane 63 of the log row holds the active value
inline constexpr uint32_t kCountMaxSlots    = 255u;              // 8 bits of block word 1
inline constexpr uint32_t kCountSlotWords   = 2u * kCountLanes;  // count row, then log row
inline constexpr uint32_t kCountMagic       = 0x53544731u;       // block word 0: a launch writes rows only with it
inline constexpr uint32_t kCountBlockHead   = 3u;                // magic, slot word, row base

struct StageSection {
    uint32_t first_stage = 0u;  // first stage of its ring this section holds
    uint32_t batch       = 1u;  // routed items one stage takes (a power of two)
    uint32_t jobs        = 0u;  // stages the section holds
};

struct CountLayout {
    uint32_t slots    = 0u;              // router launches with their own rows, at least 2
    uint32_t row_base = 0u;              // region word of slot 0's count row (a multiple of 64)
    std::vector<StageSection> sections;  // the same sections in every launch
};

using CountRow = std::array<uint32_t, kCountLanes>;

// clamp(ceil(active / batch) - first_stage, 0, jobs): the stages of the section whose first item is routed.
constexpr uint32_t stage_count(uint32_t active, const StageSection& s) noexcept {
    if (s.batch == 0u) return 0u;
    const uint64_t need = (uint64_t(active) + s.batch - 1u) / s.batch;
    const uint64_t past = need > s.first_stage ? need - s.first_stage : 0u;
    return past < s.jobs ? uint32_t(past) : s.jobs;
}

constexpr uint32_t count_row_word(const CountLayout& l, uint32_t slot) noexcept {
    return l.row_base + slot * kCountSlotWords;
}
constexpr uint32_t log_row_word(const CountLayout& l, uint32_t slot) noexcept {
    return count_row_word(l, slot) + kCountLanes;
}
// Region words up to the end of the last slot (row_base included).
constexpr uint32_t region_words(const CountLayout& l) noexcept { return count_row_word(l, l.slots); }
inline uint32_t block_words(const CountLayout& l) noexcept {
    return kCountBlockHead + 3u * uint32_t(l.sections.size());
}

// The run count a list takes from its word (the rule for the firmware list): the word when the route wait ended in
// time and the word is at most the jobs, else every stage. A fault never runs fewer stages than were routed.
constexpr uint32_t list_run_count(uint32_t word, uint32_t jobs, bool waited) noexcept {
    return (!waited || word > jobs) ? jobs : word;
}

namespace detail_counts {

inline bool refuse(std::string* err, const std::string& why) {
    if (err != nullptr) *err = "stage counts: " + why;
    return false;
}

constexpr bool pow2(uint32_t v) noexcept { return v != 0u && (v & (v - 1u)) == 0u; }

constexpr uint32_t shift_of(uint32_t pow2_value) noexcept {
    uint32_t s = 0u;
    while ((1u << s) < pow2_value) ++s;
    return s;
}

inline bool section_ok(const StageSection& s, size_t i, std::string* err) {
    const std::string at = "section " + std::to_string(i);
    if (!pow2(s.batch) || s.batch > 0x8000u) return refuse(err, at + ": batch " + std::to_string(s.batch) +
                                                                    " is not a power of two up to 32,768");
    if (s.jobs == 0u) return refuse(err, at + " holds no stages");
    if (s.first_stage > 0xFFFFu || s.jobs > 0xFFFFu) return refuse(err, at + ": stages past 65,535");
    return true;
}

}  // namespace detail_counts

inline bool count_layout_ok(const CountLayout& l, std::string* err) {
    using detail_counts::refuse;
    if (l.slots < 2u) return refuse(err, "fewer than 2 slots: no other launch would reset a slot");
    if (l.slots > kCountMaxSlots) return refuse(err, std::to_string(l.slots) + " slots, at most 255");
    if (l.sections.empty() || l.sections.size() > kCountMaxSections) {
        return refuse(err, std::to_string(l.sections.size()) + " sections, 1 to 63 (lane 63 holds the active value)");
    }
    if (l.row_base % kCountLanes != 0u) return refuse(err, "row base " + std::to_string(l.row_base) +
                                                               " is not on a 64 word line");
    for (size_t i = 0u; i < l.sections.size(); ++i) {
        if (!detail_counts::section_ok(l.sections[i], i, err)) return false;
    }
    return true;
}

inline CountRow count_row(const CountLayout& l, uint32_t active) {
    CountRow row{};
    for (size_t s = 0u; s < l.sections.size() && s < kCountMaxSections; ++s) row[s] = stage_count(active, l.sections[s]);
    return row;
}

inline CountRow full_row(const CountLayout& l) {
    CountRow row{};
    for (size_t s = 0u; s < l.sections.size() && s < kCountMaxSections; ++s) row[s] = l.sections[s].jobs;
    return row;
}

inline CountRow log_row(const CountLayout& l, uint32_t active) {
    CountRow row = count_row(l, active);
    row[kCountMaxSections] = active;
    return row;
}

// The block in a launch's config words [base, base + block_words): magic; own slot | slots << 8 | sections << 16;
// row base; first stages; batch shifts; jobs (one word per section each).
inline bool write_count_block(const CountLayout& l, uint32_t own_slot, uint32_t* words, size_t n_words, size_t base,
                              std::string* err) {
    if (!count_layout_ok(l, err)) return false;
    if (own_slot >= l.slots) return detail_counts::refuse(err, "own slot " + std::to_string(own_slot) + " of " +
                                                                    std::to_string(l.slots));
    if (words == nullptr || base + block_words(l) > n_words) {
        return detail_counts::refuse(err, "the block needs words " + std::to_string(base) + " to " +
                                              std::to_string(base + block_words(l)) + " of " +
                                              std::to_string(n_words));
    }
    const size_t n = l.sections.size();
    words[base]      = kCountMagic;
    words[base + 1u] = own_slot | (l.slots << 8) | (uint32_t(n) << 16);
    words[base + 2u] = l.row_base;
    for (size_t s = 0u; s < n; ++s) {
        words[base + kCountBlockHead + s]          = l.sections[s].first_stage;
        words[base + kCountBlockHead + n + s]      = detail_counts::shift_of(l.sections[s].batch);
        words[base + kCountBlockHead + 2u * n + s] = l.sections[s].jobs;
    }
    return true;
}

// Host fill before the first step: every count row full, every log row 0.
inline void fill_full(const CountLayout& l, uint32_t* region) {
    const CountRow full = full_row(l);
    for (uint32_t m = 0u; m < l.slots; ++m) {
        for (uint32_t k = 0u; k < kCountLanes; ++k) {
            region[count_row_word(l, m) + k] = full[k];
            region[log_row_word(l, m) + k]   = 0u;
        }
    }
}

// What the region holds after the launch of `slot` saw `active` routed items (the kernel's writes).
inline void apply_launch(const CountLayout& l, uint32_t slot, uint32_t active, uint32_t* region) {
    const CountRow full = full_row(l), own = count_row(l, active), logr = log_row(l, active);
    for (uint32_t m = 0u; m < l.slots; ++m) {
        const CountRow& row = (m == slot) ? own : full;
        for (uint32_t k = 0u; k < kCountLanes; ++k) region[count_row_word(l, m) + k] = row[k];
    }
    for (uint32_t k = 0u; k < kCountLanes; ++k) region[log_row_word(l, slot) + k] = logr[k];
}

// Active routed items as the host sees them: the leading run of slots with a hit count above 0 (slot k's count at
// hits[k * stride]; the router fills slots in order and writes 0 past the last one).
inline uint32_t active_from_hits(const int32_t* hits, uint32_t slots, uint32_t stride) noexcept {
    uint32_t n = 0u;
    while (hits != nullptr && n < slots && hits[size_t(n) * stride] > 0) ++n;
    return n;
}

namespace detail_counts {

inline bool row_is(const uint32_t* got, const CountRow& want, const std::string& what, std::string* why) {
    for (uint32_t k = 0u; k < kCountLanes; ++k) {
        if (got[k] == want[k]) continue;
        return refuse(why, what + " lane " + std::to_string(k) + " holds " + std::to_string(got[k]) + ", want " +
                               std::to_string(want[k]));
    }
    return true;
}

}  // namespace detail_counts

// Card check after a step: the last launch's count and log rows hold the host's counts for `last_active`; every other
// slot's count row is full and its log row holds the counts of its own active value (lane 63).
inline bool check_rows(const CountLayout& l, const uint32_t* region, uint32_t last_slot, uint32_t last_active,
                       std::string* why) {
    if (!count_layout_ok(l, why)) return false;
    if (region == nullptr || last_slot >= l.slots) return detail_counts::refuse(why, "no region or no such slot");
    const CountRow full = full_row(l);
    for (uint32_t m = 0u; m < l.slots; ++m) {
        const std::string at = "slot " + std::to_string(m);
        const uint32_t own_active = (m == last_slot) ? last_active : region[log_row_word(l, m) + kCountMaxSections];
        const CountRow& cnt = (m == last_slot) ? count_row(l, last_active) : full;
        if (!detail_counts::row_is(region + count_row_word(l, m), cnt, at + " count row", why) ||
            !detail_counts::row_is(region + log_row_word(l, m), log_row(l, own_active), at + " log row", why)) {
            return false;
        }
    }
    return true;
}

}  // namespace banz::core
