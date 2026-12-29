// SPDX-License-Identifier: Apache-2.0
#pragma once
// Writing step attention wholly on the card (core/sheets/card_attention.md, switch BANZ_CORE_CARD_ATTN, off by
// default): the decisions of the card form, free of any model. Which layers make the key lists (the first layer of a
// run of layers whose list inputs are the same; the rest read its lists), which steps may take the card form (the
// rest keep the host planned path), and which row counts its chains try. The model side binds its layers' tensors
// and its attention chain builder to these decisions.

#include "banz/core/switch_text.hpp"
#include <array>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace banz::core {

inline constexpr const char* kEnvCardAttn = "BANZ_CORE_CARD_ATTN";

// "1" turns the card form on; anything else (or unset) keeps the host planned attention.
inline bool card_attn_on() noexcept { return ::banz::core::sw::is_one(kEnvCardAttn); }

// What one layer's key list is made from. Two layers with equal inputs get byte equal lists, so the second reads the
// first one's lists instead of making its own.
struct CardAttnListKey {
    uint64_t list_va          = 0ULL; // the layer's pick list (window slots first, then the picks)
    uint64_t seq_meta_va      = 0ULL; // rows' lengths, positions and list counts
    uint64_t block_table_va   = 0ULL;
    uint64_t row_slots_va     = 0ULL; // rows' window ring slots
    uint32_t window           = 0u;
    uint32_t ring_rows        = 0u;
    uint32_t ring_slots       = 0u;
    uint32_t block_tokens     = 0u;
    uint32_t num_cache_blocks = 0u;
    uint32_t list_width       = 0u;

    bool same_list(const CardAttnListKey& o) const noexcept {
        return list_va == o.list_va && seq_meta_va == o.seq_meta_va && block_table_va == o.block_table_va &&
               row_slots_va == o.row_slots_va && window == o.window && ring_rows == o.ring_rows &&
               ring_slots == o.ring_slots && block_tokens == o.block_tokens &&
               num_cache_blocks == o.num_cache_blocks && list_width == o.list_width;
    }
};

// For each layer in chain order, the index of the layer whose lists it reads: the first layer of its run of equal
// keys (itself when it starts a run). A key that comes back after another one starts a new run, so a list is always
// read in the same step it was made, before any other list takes its place.
inline std::vector<uint32_t> card_attn_list_sources(const std::vector<CardAttnListKey>& keys) {
    std::vector<uint32_t> src(keys.size(), 0u);
    for (size_t i = 0u; i < keys.size(); ++i) {
        const bool joins = i > 0u && keys[i].same_list(keys[i - 1u]);
        src[i]           = joins ? src[i - 1u] : static_cast<uint32_t>(i);
    }
    return src;
}

// Number of distinct list makers (runs) in `sources`.
inline uint32_t card_attn_source_count(const std::vector<uint32_t>& sources) noexcept {
    uint32_t n = 0u;
    for (size_t i = 0u; i < sources.size(); ++i) n += (sources[i] == i) ? 1u : 0u;
    return n;
}

enum class CardAttnRefusal : uint8_t {
    kNone = 0u,
    kOff,         // switch off
    kTree,        // a tree step (rows see other rows' guesses); the card form takes plain rows only
    kLadder,      // per layer row counts (prompt ladder)
    kRows,        // no active row, or more rows than the step's bucket or the form's top
    kShortWindow, // an active row sits before the end of its first window: the key list kernel's window loop would
                  // lose keys there (attnfloor-kvlist red test), so the host path serves the step
    kNoPlan,      // no row split fits the free SRAM, or a kernel, template or binding is missing
    kCount
};

inline const char* card_attn_refusal_name(CardAttnRefusal r) noexcept {
    static constexpr std::array<const char*, static_cast<size_t>(CardAttnRefusal::kCount)> kNames = {
        "none", "off", "tree", "ladder", "rows", "short_window", "no_plan"};
    const size_t i = static_cast<size_t>(r);
    return i < kNames.size() ? kNames[i] : "unknown";
}

// What the host knows about a step before any card work: no card read is needed to decide.
struct CardAttnStepFacts {
    bool     on          = false;
    bool     tree        = false;
    bool     ladder      = false;
    uint32_t active_rows = 0u;  // rows up to the last row with a position
    uint32_t bucket_rows = 0u;  // rows the step's graph runs
    uint32_t max_rows    = 0u;  // the form's top (0: the bucket)
    uint32_t window      = 0u;  // the widest sliding window of the covered layers
    int32_t  min_q_pos   = -1;  // smallest position of an active row (-1: none)
};

inline CardAttnRefusal card_attn_admit(const CardAttnStepFacts& f) noexcept {
    if (!f.on) return CardAttnRefusal::kOff;
    if (f.tree) return CardAttnRefusal::kTree;
    if (f.ladder) return CardAttnRefusal::kLadder;
    const uint32_t top = (f.max_rows == 0u || f.max_rows > f.bucket_rows) ? f.bucket_rows : f.max_rows;
    if (f.active_rows == 0u || f.active_rows > top || f.min_q_pos < 0) return CardAttnRefusal::kRows;
    if (f.window > 0u && static_cast<uint64_t>(f.min_q_pos) + 1ULL < f.window) return CardAttnRefusal::kShortWindow;
    return CardAttnRefusal::kNone;
}

// Row counts to try for a step's chains, best first: the active rows rounded up to 6, 12 and 24 (a split must put a
// box of every launch on all TPC cores, which some counts cannot), none past the bucket; duplicates dropped.
inline std::vector<uint32_t> card_attn_row_tries(uint32_t active_rows, uint32_t bucket_rows) {
    std::vector<uint32_t> tries;
    for (uint32_t unit : {6u, 12u, 24u}) {
        const uint32_t rows = ((active_rows + unit - 1u) / unit) * unit;
        bool           seen = false;
        for (uint32_t t : tries) seen = seen || (t == rows);
        if (active_rows > 0u && rows <= bucket_rows && !seen) tries.push_back(rows);
    }
    return tries;
}

// Smallest position among rows that hold one (a position below 0 marks a free row); -1 when no row does.
inline int32_t card_attn_min_position(const int32_t* positions, size_t n) noexcept {
    int32_t lo = -1;
    for (size_t i = 0u; positions != nullptr && i < n; ++i) {
        if (positions[i] >= 0 && (lo < 0 || positions[i] < lo)) lo = positions[i];
    }
    return lo;
}

// The facts the serve step gathers before any card work: the position scan only when the switch is on (an off step
// pays nothing for the card form).
inline CardAttnStepFacts card_attn_step_facts(bool on, bool ladder, uint32_t active_rows, const int32_t* positions,
                                              size_t n) noexcept {
    CardAttnStepFacts f{};
    f.on          = on;
    f.ladder      = ladder;
    f.active_rows = active_rows;
    if (on) f.min_q_pos = card_attn_min_position(positions, n);
    return f;
}

// Whether the step's row meta (lengths, positions, list counts) goes to the card. The host planned attention reads
// its host copy, so a step it covers wholly skips the upload; the card form's key list kernel reads the card's copy.
inline bool card_attn_meta_upload(bool host_attn_covers_all, bool card_form) noexcept {
    return !host_attn_covers_all || card_form;
}

// Steps taken and refused, by reason (proof lines and the card arm's check).
struct CardAttnCounts {
    std::array<uint64_t, static_cast<size_t>(CardAttnRefusal::kCount)> by_reason{};

    void add(CardAttnRefusal r) noexcept {
        const size_t i = static_cast<size_t>(r);
        if (i < by_reason.size()) ++by_reason[i];
    }
    uint64_t taken() const noexcept { return by_reason[0]; }
};

} // namespace banz::core
