// BANZ_DSV41_IDX_REAL_ROWS=1 (default off; any card layout, the rows are each card's own launch rows): the TPC index
// ops of a step that launch_active_idx_op runs (idx_score fallback, candidate select, select) put their row grid on
// the step's real rows instead of the bucket's. The kernels skip rows without a position (idx_score_bf16.c and
// idx_select_bf16.c `pos < 0`), so a short last prompt piece of a 2,048 row bucket ran its real rows on the first
// few of 24 TPCs and left the rest idle: 785 rows took the time of 2,048. Tensors keep the bucket's rows, so every
// address and every row's work stays; only which TPC runs a row changes. The MME index paths already take the real
// rows (mme_indexer.hpp r_real, mme_idx.hpp active rows).
#pragma once

#include "banz/core/switch_text.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace banz::core::key_search::idx_rows {

inline constexpr uint32_t kTpcs = 24u;
// Buckets under 256 rows carry decode steps (chats times their draft rows): kept whole, since a decode step's
// select gains nothing below 24 rows and each new row count would add launches to the 512 entry launch cache.
inline constexpr uint32_t kMinPromptBucket = 256u;
inline constexpr uint32_t kMinGridRows     = 32u;

// The switch, read once: "1" on; unset, empty or anything else off.
inline bool on() noexcept {
    static const bool v = [] {
        return ::banz::core::sw::is_one("BANZ_DSV41_IDX_REAL_ROWS");
    }();
    return v;
}

// Rows up to the last one with a position (>= 0) in an I32 positions input of `bytes` bytes, at most `cap`;
// 0 when the input is missing or malformed (the caller keeps the bucket's rows).
inline uint32_t rows_of_positions(const uint8_t* data, size_t bytes, uint32_t cap) noexcept {
    if (data == nullptr || bytes == 0u || bytes % sizeof(int32_t) != 0u) return 0u;
    const size_t n    = bytes / sizeof(int32_t);
    size_t       last = 0u;
    for (size_t j = 0u; j < n; ++j) {
        int32_t p = -1;
        std::memcpy(&p, data + j * sizeof(int32_t), sizeof(int32_t));
        if (p >= 0) last = j + 1u;
    }
    return static_cast<uint32_t>(std::min<size_t>(last, cap));
}

// The grid step for `rows` real rows: the smallest of 32 x 2^k and 48 x 2^k that holds them, so a bucket launches on
// a few row counts (13 for 2,048) and at most 1.5 times its real rows.
inline uint32_t grid_step(uint32_t rows) noexcept {
    for (uint32_t g = kMinGridRows; g < (1u << 30u); g <<= 1u) {
        if (rows <= g) return g;
        if (rows <= g + g / 2u) return g + g / 2u;
    }
    return rows;
}

// The rows a TPC index op's grid covers: with the switch on, in a prompt bucket (256 rows and up) and with known real
// rows, their grid step when it is below the bucket's rows; else the bucket's (off: today's launch, unchanged).
inline uint32_t launch_rows(uint32_t bucket_rows, uint32_t real_rows, bool switch_on) noexcept {
    if (!switch_on || bucket_rows < kMinPromptBucket || real_rows == 0u) return bucket_rows;
    return std::min(bucket_rows, grid_step(real_rows));
}

// Index space of one op over `rows` rows: kind 0 (score) {s_act / 128, rows} split over 24 TPCs by rows first, then
// by slot tiles; kinds 1 and 2 (selects) {1, rows}, rows split over 24 TPCs.
struct Space {
    std::array<uint32_t, 3> grid{1u, 1u, 1u};
    std::array<uint32_t, 3> box{1u, 1u, 1u};
};

inline uint32_t ceil_div(uint32_t a, uint32_t b) noexcept { return (a + b - 1u) / b; }

// One stderr line the first time a launch is cut: the proof in a runner log that the cut path ran.
inline void note_first_cut(uint32_t kind, uint32_t rows, uint32_t bucket_rows) noexcept {
    static std::atomic<bool> said{false};
    if (said.exchange(true)) return;
    std::fprintf(stderr, "[INFO] BANZ_DSV41_IDX_REAL_ROWS: index op kind %u launched on %u of %u rows (first cut)\n",
                 kind, rows, bucket_rows);
}

// Evictions of the active index launch cache (each one drains the queue), summed over the process's ranks: a stderr
// line at the first and at every 64th, switch on or off, so a runner log shows how often a run evicts.
inline void note_evict() noexcept {
    static std::atomic<uint64_t> n{0u};
    const uint64_t k = n.fetch_add(1u) + 1u;
    if (k == 1u || k % 64u == 0u) {
        std::fprintf(stderr, "[INFO] active_idx launch cache: %llu evictions\n", static_cast<unsigned long long>(k));
    }
}

inline Space space(uint32_t kind, uint32_t s_act, uint32_t rows) noexcept {
    Space sp;
    if (rows == 0u) return sp;
    if (kind == 0u) {
        const uint32_t st = s_act / 128u;
        const uint32_t d1 = std::min(rows, kTpcs);
        const uint32_t d0 = std::max(1u, kTpcs / d1);
        sp.grid = {st, rows, 1u};
        sp.box  = {std::max(1u, ceil_div(st, d0)), std::max(1u, ceil_div(rows, d1)), 1u};
        return sp;
    }
    sp.grid = {1u, rows, 1u};
    sp.box  = {1u, std::max(1u, ceil_div(rows, kTpcs)), 1u};
    return sp;
}

}  // namespace banz::core::key_search::idx_rows
