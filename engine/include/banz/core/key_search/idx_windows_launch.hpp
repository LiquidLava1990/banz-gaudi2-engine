#pragma once
// Launch parts for the key index of a step with rows of several chat slots (run_windows.hpp plans the rows): the
// per-row tensors of one launch moved to a row range, for the matrix index (a layer plan moved to one window) and for
// the slow score (the index score op's tensors moved to one slow range), and the bound of what a step can launch.
//
// A row range [r0, r0 + rows) of a launch whose tensors hold `plan_rows` rows: every per-row tensor starts r0 rows
// later (its own row stride times its element size) and holds `rows` rows; tensors shared by all rows (a block table
// or candidate table of one row, the key pool) stay. The kernels address rows by tensor coordinates, so a moved launch
// reads and writes only its range. Pure host code: nothing here touches a card. Any card count: the index heads are
// split over the cards, the rows are not, so every card moves the same ranges.

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "../../scal_packets.hpp"
#include "run_windows.hpp"

namespace banz::core::key_search {

// Bytes of one element of a TPC tensor (data type in tensor_config bits 3:0); 0 for a type this code does not move.
inline uint32_t tpc_elem_bytes(uint32_t tensor_config) noexcept {
    switch (tensor_config & 0xFu) {
        case ::ge::kTpcDtInt8: case ::ge::kTpcDtUint8: case ::ge::kTpcDtFp8_152: case ::ge::kTpcDtFp8_143: return 1u;
        case ::ge::kTpcDtInt16: case ::ge::kTpcDtUint16: case ::ge::kTpcDtBf16: case ::ge::kTpcDtFp16: return 2u;
        case ::ge::kTpcDtInt32: case ::ge::kTpcDtUint32: case ::ge::kTpcDtFp32: return 4u;
        default: return 0u;
    }
}

inline uint32_t* dim_size(::ge::BlockTpcTensor& t, uint32_t dim) noexcept {
    std::array<uint32_t*, 5> s = {&t.dim_0_size, &t.dim_1_size, &t.dim_2_size, &t.dim_3_size, &t.dim_4_size};
    return dim < 5u ? s[dim] : nullptr;
}

inline uint32_t dim_stride(const ::ge::BlockTpcTensor& t, uint32_t dim) noexcept {
    const std::array<uint32_t, 5> s = {t.dim_0_stride, t.dim_1_stride, t.dim_2_stride, t.dim_3_stride, t.dim_4_stride};
    return dim < 5u ? s[dim] : 0u;
}

inline bool wide_strides(const ::ge::BlockTpcTensor& t) noexcept {
    return (t.dim_0_size_stride_high | t.dim_1_size_stride_high | t.dim_2_size_stride_high |
            t.dim_3_size_stride_high | t.dim_4_size_stride_high) != 0u;
}

// Moves tensor `t` to rows [r0, r0 + rows) of its row dimension `dim`. A tensor whose row dimension holds one row is
// shared by all rows and stays; any other size than `plan_rows` or one, a range past the plan, wide strides or an
// unknown element type: false, `t` unchanged.
inline bool move_rows(::ge::BlockTpcTensor& t, uint32_t dim, uint32_t plan_rows, uint32_t r0, uint32_t rows) noexcept {
    uint32_t* size = dim_size(t, dim);
    if (size == nullptr || rows == 0u || uint64_t(r0) + rows > plan_rows) return false;
    if (*size == 1u && plan_rows != 1u) return true;
    const uint32_t elem = tpc_elem_bytes(t.tensor_config);
    if (*size != plan_rows || elem == 0u || wide_strides(t)) return false;
    const uint64_t va = (uint64_t(t.base_addr_high) << 32u) | t.base_addr_low;
    const uint64_t at = va + uint64_t(r0) * dim_stride(t, dim) * elem;
    t.base_addr_low   = static_cast<uint32_t>(at & 0xFFFFFFFFULL);
    t.base_addr_high  = static_cast<uint32_t>(at >> 32u);
    *size             = rows;
    return true;
}

// The index score op's tensors (kernel contract): q [128, H, R], w [H, R], positions [R], block tables [MB, R],
// keys [128, B, 1, N] (shared), candidates [MC, R], scores [S, R]. Row dimension of each, -1 for shared.
inline constexpr std::array<int8_t, 7> kScoreRowDim = {2, 1, 0, 1, -1, 1, 1};

// The slow score op of rows [r0, r0 + rows) of a step of `plan_rows` rows; false (tensors unchanged) when a tensor
// cannot move.
inline bool move_score_rows(std::vector<::ge::BlockTpcTensor>& ts, uint32_t plan_rows, uint32_t r0, uint32_t rows) {
    if (ts.size() < kScoreRowDim.size()) return false;
    std::vector<::ge::BlockTpcTensor> moved(ts);
    for (size_t i = 0u; i < kScoreRowDim.size(); ++i) {
        if (kScoreRowDim[i] < 0) continue;
        if (!move_rows(moved[i], static_cast<uint32_t>(kScoreRowDim[i]), plan_rows, r0, rows)) return false;
    }
    ts.swap(moved);
    return true;
}

// Slow ranges that could not move on this thread (a card's rank): the caller then scored the whole step the slow way
// and launches no further range of that op.
inline uint64_t& range_fallbacks() noexcept {
    thread_local uint64_t n = 0u;
    return n;
}

// Counts a range that could not move; the first one of the process says so on stderr.
inline void say_range_fallback(const std::string& op, uint32_t r0, uint32_t rows) {
    ++range_fallbacks();
    static std::atomic<bool> said{false};
    if (said.exchange(true)) return;
    std::fprintf(stderr, "[WARN] key index windows: rows %u to %u of %s cannot move; the whole step takes today's "
                         "slow score\n", r0, r0 + rows, op.c_str());
}

// A layer plan of the matrix index moved to one window (q and scores by raw address: q [128, heads, R] BF16, scores
// [s_act, R] BF16 as the select ops read them); false when a per-row tensor cannot move.
template <class LayerPlan>
bool window_layer(const LayerPlan& lp, uint32_t s_act, uint32_t r0, uint32_t rows, LayerPlan& out) {
    out = lp;
    if (rows == 0u || uint64_t(r0) + rows > lp.rows) return false;
    const bool moved = move_rows(out.w_t, 1u, lp.rows, r0, rows) && move_rows(out.positions_t, 0u, lp.rows, r0, rows) &&
                       move_rows(out.bt_t, 1u, lp.rows, r0, rows) && move_rows(out.cand_t, 1u, lp.rows, r0, rows);
    if (!moved) return false;
    out.q_va      = lp.q_va + uint64_t(r0) * lp.heads_local * 128u * sizeof(uint16_t);
    out.scores_va = lp.scores_va + uint64_t(r0) * s_act * sizeof(uint16_t);
    out.rows      = rows;
    return true;
}

// What one layer of a step can launch at most, known before boot from the plan rows, the row tile and the chat count:
// matrix windows (two a run of at least a tile), row tiles they read (the step's tiles plus one a run), chain ops,
// slow ranges (groups of short runs between long ones) and card memory beyond today's (none: windows write the
// layer's own scores in place; the dense candidate scratch stays at the step's rows).
struct WindowBound {
    uint32_t windows = 0u, tiles = 0u, today_tiles = 0u, slow_ranges = 0u;
    uint64_t extra_hbm_bytes = 0u;
    // Chain ops of one layer at `s_tiles` key tiles: a key gather a chain and key tile, a matrix op and a reduce a
    // row tile and key tile (today: one chain over the step's row tiles).
    uint64_t chain_ops(uint32_t s_tiles) const noexcept { return uint64_t(s_tiles) * (2u * uint64_t(tiles) + windows); }
    uint64_t today_ops(uint32_t s_tiles) const noexcept { return uint64_t(s_tiles) * (2u * uint64_t(today_tiles) + 1u); }
};

inline WindowBound window_bound(uint32_t plan_rows, uint32_t tile, uint32_t chats) noexcept {
    WindowBound b;
    if (tile == 0u || plan_rows < tile || chats == 0u) return b;
    const uint32_t long_runs = std::min(chats, plan_rows / tile);
    b.today_tiles            = plan_rows / tile;
    b.windows                = 2u * long_runs;
    b.tiles                  = b.today_tiles + long_runs;
    b.slow_ranges            = std::min(chats, long_runs + 1u);
    return b;
}

}  // namespace banz::core::key_search
