#pragma once
// Candidate layers (L24, L28, L32, L36) on the matrix engine indexer when the rows' candidate lists differ
// (BANZ_DSV41_IDX_CAND_DENSE=1, default off). Today, from 16,384 positions on, L20 keeps a different 2,048-block
// candidate list per row, mme_indexer.hpp's prefix test refuses, and the layer falls back to the TPC
// idx_score_bf16 (about 89 ms a layer). The union of a piece's lists is almost the whole history (2,304 of 2,304
// blocks at 18,432 positions with random scores, 2,059 with one shared score row), so the plan scores the whole
// history once, densely (the use_cand = 0 MME path), and then gathers each row's candidate slots from it.
//
// This header holds the flag and the gather rule as a host reference. The gather reproduces idx_score_bf16's
// candidate tile rule exactly (`mme_indexer.hpp` idx_score_bf16_cpu_ref): in 128-slot tile t of row r, group g
// (slots 8 g .. 8 g + 7) is valid when cand[16 t + g] = cb >= 0, 8 cb < C and 8 cb / B < MB; nv adds min(8, C - 8 cb)
// per valid group; slot s_loc < nv takes the dense score at position 8 cand[16 t + s_loc / 8] + s_loc % 8, every
// other slot is BF16 -inf. Valid groups are a prefix of each tile because L20's emit writes kept blocks first and
// -1 after.
#include "banz/core/switch_text.hpp"
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>

namespace banz::core::key_search::cand_dense {


inline bool on() noexcept {
    static const bool v = [] {
        return ::banz::core::sw::is_one("BANZ_DSV41_IDX_CAND_DENSE");
    }();
    return v;
}

// How often each card had no block for the dense scratch, so that a layer kept the TPC score: the step goes on without an
// error and its one-time line comes from rank 0 alone, so the runner says these counts beside its statistics.
class NoRoom {
public:
    void add(uint32_t rank) noexcept { count_[rank % count_.size()].fetch_add(1u, std::memory_order_relaxed); }

    // One line when a count moved since the last call, else empty.
    std::string line() {
        std::string cards;
        uint64_t    sum = 0u;
        for (size_t r = 0u; r < count_.size(); ++r) {
            const uint64_t n = count_[r].load(std::memory_order_relaxed);
            if (n > 0u) cards += (cards.empty() ? "card " : ", card ") + std::to_string(r) + " " + std::to_string(n);
            sum += n;
        }
        if (sum == said_) return "";
        said_ = sum;
        return "[STATS] key search: no room for the dense scratch, layers on the slow score since the start: " + cards;
    }

private:
    std::array<std::atomic<uint64_t>, 16> count_{};
    uint64_t                              said_ = 0u;
};

inline NoRoom& no_room() noexcept {
    static NoRoom n;
    return n;
}

struct GatherShape {
    uint32_t R = 0, S = 0, Sd = 0, MC = 0, B = 0, MB = 0, ratio = 1;
};

// Valid slot count nv of tile t of one row (idx_score_bf16's idx_tile_groups rule).
inline uint32_t tile_valid(const int32_t* cand_row, uint32_t t, uint32_t C, const GatherShape& sh) noexcept {
    uint32_t nv = 0u;
    for (uint32_t g = 0u; g < 16u; ++g) {
        const uint32_t cg = 16u * t + g;
        const int32_t  cb = cg < sh.MC ? cand_row[cg] : -1;
        if (cb < 0) continue;
        const uint32_t ci = 8u * static_cast<uint32_t>(cb);
        if (ci < C && ci / sh.B < sh.MB) nv += (C - ci < 8u) ? (C - ci) : 8u;
    }
    return nv;
}

// out[r * S + s] from dense[r * Sd + p] (both row-major as the host refs store them), per the rule above.
inline void gather_ref(const uint16_t* dense, const int32_t* positions, const int32_t* cand, uint16_t* out,
                       const GatherShape& sh) noexcept {
    constexpr uint16_t kNegInfBf16 = 0xFF80u;
    for (uint32_t r = 0u; r < sh.R; ++r) {
        if (positions[r] < 0) continue;
        const uint32_t C = static_cast<uint32_t>(positions[r] + 1) / sh.ratio;
        const int32_t* cand_row = cand + static_cast<size_t>(r) * sh.MC;
        for (uint32_t t = 0u; t < sh.S / 128u; ++t) {
            const uint32_t nv = tile_valid(cand_row, t, C, sh);
            for (uint32_t s_loc = 0u; s_loc < 128u; ++s_loc) {
                uint16_t v = kNegInfBf16;
                if (s_loc < nv) {
                    const uint32_t p = 8u * static_cast<uint32_t>(cand_row[16u * t + s_loc / 8u]) + s_loc % 8u;
                    v = p < sh.Sd ? dense[static_cast<size_t>(r) * sh.Sd + p] : kNegInfBf16;
                }
                out[static_cast<size_t>(r) * sh.S + 128u * t + s_loc] = v;
            }
        }
    }
}

} // namespace banz::core::key_search::cand_dense
