// SPDX-License-Identifier: Apache-2.0
#pragma once
// Host planning only. No descriptors, device addresses or kernel dispatch.
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace banz::dsv41::exact_tile {

inline constexpr double w13_single_us = 7.91;    // One gate or up set.
inline constexpr double w13_pair_us   = 12.66;   // Gate and up for ONE expert.
inline constexpr double w2_single_us  = 8.5763;  // One expert.
inline constexpr double w2_pair_us    = 13.9437; // Two experts.
inline constexpr double sram_bytes_per_us = 2625000.0; // Wave 23 assumption.

struct Tile {
    uint32_t k, full_n, first_n, width;
    // W13 uses logical [gate | up]. Never treat a crossing as one packed source.
    constexpr uint32_t gate_cols() const noexcept {
        return full_n != 4608u || first_n >= 2304u ? 0u : (first_n + width <= 2304u ? width : 2304u - first_n);
    }
};
inline constexpr std::array<Tile, 3> w13{{
    {5120, 4608, 0, 1536}, {5120, 4608, 1536, 1536}, {5120, 4608, 3072, 1536}
}};
inline constexpr std::array<Tile, 5> w2{{
    {2304, 5120, 0, 1024}, {2304, 5120, 1024, 1024}, {2304, 5120, 2048, 1024},
    {2304, 5120, 3072, 1024}, {2304, 5120, 4096, 1024}
}};

struct Plan {
    uint32_t w13_banks{}, w2_banks{}, last_w2_mask{}, extra_issues{};
    double unpack_us{}, whole_us{}, tiled_us{};
    // Bit 0 is the first expert. No access to a masked lane, even for address calculation.
    constexpr uint32_t w2_mask(uint32_t bank) const noexcept {
        return bank >= w2_banks ? 0u : (bank + 1u == w2_banks ? last_w2_mask : 3u);
    }
};

namespace detail {
struct Wave {
    double writer{}, reader{}, free_at[2]{};
    uint32_t seq{};
    void bank(double service, uint32_t bytes, uint32_t slices, double extra_us) noexcept {
        for (uint32_t i = 0; i < slices; ++i) {
            double& ready = free_at[seq++ % 2u];
            writer = std::fmax(writer, ready) + service / slices + (i ? extra_us : 0.0);
            reader = std::fmax(reader, writer) + bytes / (sram_bytes_per_us * slices);
            ready = reader;
        }
    }
};
} // namespace detail

// Supply the measured extra cost per additional writer issue, or zero for an ideal split.
// Two alternating slice buffers per wave. Reuse waits for the corresponding MME reader.
// Both schedules start from the same whole-bank probes. They exclude SwiGLU and reductions.
inline bool make_plan(uint32_t hidden, uint32_t inter, uint32_t rows, uint32_t slots,
                      uint32_t active, double extra_us, Plan& out) noexcept {
    out = {};
    const char* flag = std::getenv("BANZ_DSV41_EXACT_TILE_PLAN");
    if (!flag || std::strcmp(flag, "1") != 0 || hidden != 5120 || inter != 2304 ||
        !rows || rows > 6 || slots < 8 || slots > 36 || slots % 2 ||
        active > slots || active > rows * 6 || !std::isfinite(extra_us) || extra_us < 0) return false;

    Plan p{};
    p.w13_banks = active;
    p.w2_banks = (active + 1u) / 2u;
    p.last_w2_mask = active == 0 ? 0u : (active % 2u ? 1u : 3u);
    p.extra_issues = 2u * active + 4u * p.w2_banks;
    p.unpack_us = active * w13_pair_us + (active / 2u) * w2_pair_us + (active % 2u) * w2_single_us;
    detail::Wave up{}, down{}, up_tiles{}, down_tiles{};
    for (uint32_t i = 0; i < active; ++i) {
        up.bank(w13_pair_us, 2u * hidden * inter, 1, 0);
        up_tiles.bank(w13_pair_us, 2u * hidden * inter, 3, extra_us);
    }
    for (uint32_t i = 0; i < p.w2_banks; ++i) {
        const bool pair = p.w2_mask(i) == 3u;
        const double us = pair ? w2_pair_us : w2_single_us;
        const uint32_t bytes = (pair ? 2u : 1u) * hidden * inter;
        down.bank(us, bytes, 1, 0);
        down_tiles.bank(us, bytes, 5, extra_us);
    }
    p.whole_us = up.reader + down.reader;
    p.tiled_us = up_tiles.reader + down_tiles.reader;
    if (!std::isfinite(p.tiled_us)) return false;
    out = p;
    return true;
}
} // namespace banz::dsv41::exact_tile
