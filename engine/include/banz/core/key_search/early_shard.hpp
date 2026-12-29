// Early shard list read: the start of attention in a key index layer without the host round trip on the idle path.
//
// Today (any model whose attention tile plan follows a key list): the card emits a layer's whole list, the host
// waits for that launch, reads its rows back, builds the plan (in live TP4 in shards: each rank its own rows, then a
// shared wait for the slowest rank), uploads it and launches, while every card is idle: 1.06 to 1.97 ms a key index
// layer at 40K (recording rec1, M), about 150 ms a 40K prompt.
//
// BANZ_CORE_EARLY_SHARD_LIST=1 (off by default): the emit runs as part launches of the same kernel, the rank's own
// rows first in their own chain, then the other rows. The builder waits only for the own rows' chain, so the read, the
// build and the shared wait run while the card still emits the other rows (three quarters of a 5.6 to 9.3 ms emit at
// 40K against a 1.2 ms host path, M), and the attention chain is queued before the card gets to it.
// Why the list cannot change: the emit kernel takes one member a row (index space {1, rows}, rows apart, each row
// written from its own selection only), so part launches over disjoint rows write the same words as one launch.
// Why the rows are known before the build: the builder notes the rows of its shard in the step's first key index
// layer; later layers of the same step cut their emit at those rows, and the builder takes the early target only
// when its rows lie inside them (a step whose cut moved waits for the whole list as today).
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <type_traits>

namespace banz::core::key_search {

// Rows [r0, r1) of a launch.
struct RowSpan {
    uint32_t r0 = 0u;
    uint32_t r1 = 0u;
    constexpr bool empty() const noexcept { return r1 <= r0; }
    constexpr uint32_t rows() const noexcept { return empty() ? 0u : r1 - r0; }
};

// Whether `outer` holds every row of a non-empty `inner`.
constexpr bool covers(RowSpan outer, RowSpan inner) noexcept {
    return !inner.empty() && outer.r0 <= inner.r0 && inner.r1 <= outer.r1;
}

// The part launches of a launch over rows [0, rows): own rows first, then the rows before them, then after them.
// count 0: no split (own rows empty, past the rows, or all of them).
struct RowParts {
    std::array<RowSpan, 3> part{};
    uint32_t count = 0u;
};

constexpr RowParts own_first_parts(uint32_t rows, RowSpan own) noexcept {
    RowParts p;
    if (own.empty() || own.r1 > rows || own.rows() == rows) return p;
    p.part[p.count++] = own;
    if (own.r0 > 0u) p.part[p.count++] = RowSpan{0u, own.r0};
    if (own.r1 < rows) p.part[p.count++] = RowSpan{own.r1, rows};
    return p;
}

// Rows a member takes in a part of `n` rows over `members` members, as the binder's row box (at least 1).
constexpr uint32_t part_box(uint32_t n, uint32_t members) noexcept {
    return members == 0u ? 1u : std::max(1u, (n + members - 1u) / members);
}

// `out` = `base` over rows `part` only. `base` must be one member a row over rows [0, rows) from row 0 (index space
// {1, rows, 1, 1, 1}); anything else is refused and `out` is left as it was. P: the engine's TPC launch parameters
// (base_cord, grid_size and box_size of 5 dimensions).
template <class P>
bool row_part_launch(const P& base, uint32_t rows, RowSpan part, uint32_t members, P& out) {
    if (part.empty() || part.r1 > rows || members == 0u) return false;
    if (base.grid_size[0] != 1u || base.grid_size[1] != rows) return false;
    for (uint32_t d = 0u; d < 5u; ++d) {
        if (base.base_cord[d] != 0u || (d >= 2u && base.grid_size[d] != 1u)) return false;
    }
    out = base;
    out.base_cord[1] = part.r0;
    out.grid_size[1] = part.rows();
    out.box_size[1] = part_box(part.rows(), members);
    return true;
}

// The rows a rank's builder read in one step (step 0 is no step), for the later key index layers' emit.
class ShardRowsNote {
public:
    void note(uint64_t gen, RowSpan rows) noexcept {
        gen_ = rows.empty() ? 0u : gen;
        rows_ = rows;
    }
    bool get(uint64_t gen, RowSpan& out) const noexcept {
        if (gen == 0u || gen != gen_) return false;
        out = rows_;
        return true;
    }

private:
    uint64_t gen_ = 0u;
    RowSpan rows_{};
};

// A layer's early target: the completion target of the chain that wrote rows `rows` of its list.
struct EarlyTarget {
    uint64_t target = 0u;
    RowSpan rows{};
};

// The target the builder waits for before it reads rows `want`: the early one when set, not after the full one and
// covering `want`; else the full one (0: no list target, the builder waits for the whole chain as today).
constexpr uint64_t wait_target(uint64_t full, EarlyTarget early, RowSpan want) noexcept {
    const bool use = full != 0u && early.target != 0u && early.target <= full && covers(early.rows, want);
    return use ? early.target : full;
}

// Only "1" turns it on.
constexpr bool early_shard_parse(const char* v) noexcept {
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

// Overlap (lane rowgroup, not in this tree): row groups permute a source layer's list rows after the emit; the early
// target stands only for the natural list rows the shard read takes from the layer's own list.
inline bool early_shard_list_on() noexcept {
    static const bool on = early_shard_parse(std::getenv("BANZ_CORE_EARLY_SHARD_LIST"));
    return on;
}

// The trace form (live: the matrix key index off, idx_emit is a trace op inside the chain that ends at q_rope): a
// covered layer's emit leaves that chain and runs as its own part launches, so the list has a target at the emit's
// end (not at the drain after q_b and rope) and the own rows have one before it. Only prompt steps of at least
// kTraceEmitMinRows rows take it; a decode step keeps its chain as it is.
inline constexpr uint32_t kTraceEmitMinRows = 512u;

constexpr bool trace_emit_split(bool on, uint32_t step_rows) noexcept {
    return on && step_rows >= kTraceEmitMinRows;
}

// The launches of a whole emit `whole` (rows [0, grid_size[1])): the own rows first, then the others (2 or 3) when
// `own` cuts it and every part is a row part; else `whole` alone (1).
template <class P>
uint32_t trace_emit_parts(const P& whole, RowSpan own, uint32_t members, std::array<P, 3>& out) {
    const uint32_t rows = whole.grid_size[1];
    const RowParts parts = own_first_parts(rows, own);
    bool cut = parts.count >= 2u;
    for (uint32_t i = 0u; cut && i < parts.count; ++i) cut = row_part_launch(whole, rows, parts.part[i], members, out[i]);
    if (cut) return parts.count;
    out[0] = whole;
    return 1u;
}

// A chain cache key of one launch: kernel, scalars, tensors and index space (a launch with other words gets another).
inline uint64_t key_mix(uint64_t h, uint64_t v) noexcept {
    for (uint32_t b = 0u; b < 8u; ++b) {
        h ^= (v >> (8u * b)) & 0xFFu;
        h *= 1099511628211ULL;
    }
    return h;
}

template <class P>
uint64_t launch_key(const P& p, uint64_t salt) noexcept {
    uint64_t h = key_mix(14695981039346656037ULL, salt);
    h = key_mix(key_mix(h, p.kernel_text_hbm_va), p.code_hash);
    h = key_mix(h, p.small_vlm ? 1u : 0u);
    for (const uint32_t s : p.srfs) h = key_mix(h, s);
    for (const auto& t : p.tensors) {
        static_assert(std::is_trivially_copyable_v<std::decay_t<decltype(t)>>, "tensor words");
        std::array<unsigned char, sizeof(t)> w{};
        std::memcpy(w.data(), &t, sizeof(t));
        for (const unsigned char c : w) h = key_mix(h, c);
    }
    for (uint32_t d = 0u; d < 5u; ++d) {
        h = key_mix(key_mix(key_mix(h, p.base_cord[d]), p.grid_size[d]), p.box_size[d]);
    }
    return h;
}

// Trace emits of one rank; note() says when to print the proof line: the first cut emit, the first whole one, then
// every 256th emit.
class EmitTally {
public:
    bool note(uint32_t parts) noexcept {
        const bool first = parts >= 2u ? cut_++ == 0u : whole_++ == 0u;
        return first || (cut_ + whole_) % kEvery == 0u;
    }
    uint64_t cut() const noexcept { return cut_; }
    uint64_t whole() const noexcept { return whole_; }

private:
    static constexpr uint64_t kEvery = 256u;
    uint64_t cut_ = 0u;
    uint64_t whole_ = 0u;
};

// Early and full waits of one builder; note() says when to print the proof line (the first early wait, then every
// 64th wait while early waits happen: a few lines a round per rank).
class EarlyTally {
public:
    bool note(bool early) noexcept {
        if (early) {
            ++early_;
        } else {
            ++full_;
        }
        return early && (early_ == 1u || (early_ + full_) % kEvery == 0u);
    }
    uint64_t early() const noexcept { return early_; }
    uint64_t full() const noexcept { return full_; }

private:
    static constexpr uint64_t kEvery = 64u;
    uint64_t early_ = 0u;
    uint64_t full_ = 0u;
};

}  // namespace banz::core::key_search
