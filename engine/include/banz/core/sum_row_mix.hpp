// Core: the row mix of a sum, for any model and 1, 2, 4 or 8 cards.
// A tensor split layer ends in a sum over the cards; when the step after the sum is a per row update of a stream every
// card holds whole (the 4 stream hyper connection post and the next pre mix of a prompt piece: on 4 cards about 42 ms
// of a 2,048 row piece, the same work on every card), that update can run inside the sum: the sum reduces each card's
// own shard between its reduce-scatter half and its all-gather half, so a card mixes the rows of its shard right after
// its reduce and the gather then carries mixed rows. Every card mixes 1/W of the rows; no exchange is added. The stream
// itself then lives row split (each card holds only its rows up to date) until the next whole stream reader.
// This header holds the model free parts: the switch, the rows of a shard, the plan check that every shard of a sum
// falls on whole rows (on the sum's own cut, which the caller passes in), and the check after the sum that the cards
// mixed every row (a card whose hook never ran fails closed). Off by default: BANZ_CORE_SUM_ROW_MIX=1 or on, read once.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace banz::core {

inline constexpr uint32_t kRowMixMaxWorld = 8u;

// Rows [first, first + rows) of a shard; whole is false when the shard starts or ends inside a row.
struct RowSpan {
    uint32_t first = 0u;
    uint32_t rows  = 0u;
    bool     whole = false;
};

// One card's shard of a sum, in elements of the summed tensor.
struct ShardCut {
    size_t elem_offset = 0u;
    size_t elem_count  = 0u;
};

struct RowMixPlan {
    bool        ok     = false;
    const char* reason = "not planned";
    uint32_t    world  = 0u;
    RowSpan     spans[kRowMixMaxWorld]{};
};

inline bool parse_sum_row_mix(const char* v) noexcept {
    return v != nullptr && (std::strcmp(v, "1") == 0 || std::strcmp(v, "on") == 0);
}

inline bool sum_row_mix_on() noexcept {
    static const bool on = parse_sum_row_mix(std::getenv("BANZ_CORE_SUM_ROW_MIX"));
    return on;
}

constexpr RowSpan shard_rows(size_t elem_offset, size_t elem_count, size_t row_elems) noexcept {
    if (row_elems == 0u || elem_offset % row_elems != 0u || elem_count % row_elems != 0u) return {};
    return {static_cast<uint32_t>(elem_offset / row_elems), static_cast<uint32_t>(elem_count / row_elems), true};
}

constexpr uint32_t rows_a_card(uint32_t rows, uint32_t world) noexcept {
    return world == 0u ? 0u : rows / world;
}

namespace detail {
inline RowMixPlan refuse(RowMixPlan p, const char* why) noexcept {
    p.ok = false;
    p.reason = why;
    return p;
}
}  // namespace detail

// The rows every card mixes in one sum of rows x row_elems elements cut as `cuts` (card r's shard is cuts[r]); ok only
// when there is more than one card, every shard is whole rows, the shards follow each other in card order from row 0
// and cover every row, and each card gets at least min_rows_per_card rows.
inline RowMixPlan plan_row_mix(uint32_t world, uint32_t rows, size_t row_elems, const ShardCut* cuts, uint32_t n_cuts,
                               uint32_t min_rows_per_card) noexcept {
    RowMixPlan p{};
    p.world = world;
    if (world <= 1u) return detail::refuse(p, "one card: nothing to split");
    if (world > kRowMixMaxWorld) return detail::refuse(p, "more than 8 cards");
    if (cuts == nullptr || n_cuts < world) return detail::refuse(p, "fewer shard cuts than cards");
    uint32_t next = 0u;
    for (uint32_t r = 0u; r < world; ++r) {
        const RowSpan s = shard_rows(cuts[r].elem_offset, cuts[r].elem_count, row_elems);
        if (!s.whole) return detail::refuse(p, "the sum cuts a shard inside a row (not whole rows)");
        if (s.first != next) return detail::refuse(p, "the shards leave a gap or overlap");
        if (s.rows < min_rows_per_card) return detail::refuse(p, "fewer rows a card than the floor");
        p.spans[r] = s;
        next += s.rows;
    }
    if (next != rows) return detail::refuse(p, "the shards do not cover every row");
    p.ok = true;
    p.reason = "";
    return p;
}

// After the sum: mixed[r] = rows card r mixed. True when the shards covered every row once (sum == rows, every card
// mixed) or every card mixed every row (a full mesh sum reduces the whole tensor on each card).
inline bool row_mix_covered(const uint32_t* mixed, uint32_t world, uint32_t rows) noexcept {
    if (mixed == nullptr || world == 0u || world > kRowMixMaxWorld) return false;
    uint64_t sum = 0u;
    bool all_full = true, none_empty = true;
    for (uint32_t r = 0u; r < world; ++r) {
        sum += mixed[r];
        all_full = all_full && mixed[r] == rows;
        none_empty = none_empty && (mixed[r] > 0u || rows < world);
    }
    return all_full || (sum == rows && none_empty);
}

}  // namespace banz::core
