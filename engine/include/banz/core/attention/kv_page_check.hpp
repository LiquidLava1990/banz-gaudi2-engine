// SPDX-License-Identifier: Apache-2.0
#pragma once
// The start check of 4 bit pages (kv_page_fp4.hpp), any model: random rows a graph's own FP4 rounding could have left go
// through a page write and the gather, for every kv source, and every BF16 bit must come back. The rows, their order and
// the comparison are here once; the card, the TPC simulator (kernels/tests/fp4_pages) and the host test each bring only
// their round trip, so a page fault shows before any card start.
#include "banz/core/attention/kv_page_fp4.hpp"
#include "banz/core/scalar.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

namespace banz::core::attention::page_check {

inline constexpr uint32_t kTokens = 128u;  // one page
inline constexpr uint32_t kSeed   = 1214u; // rank r draws from kSeed + r

struct Source {
    int32_t  layer = -1;
    uint32_t ratio = 1u;  // tokens a stored row
};

// One write and one read: a kv source's latents (512 wide, blocks of 16) or index keys (128 wide, blocks of 32).
struct Part {
    Source source;
    bool   keys = false;

    uint32_t width() const noexcept { return keys ? 128u : 512u; }
    uint32_t block() const noexcept { return keys ? 32u : 16u; }
    uint32_t rows() const noexcept { return kTokens / source.ratio; }
    uint32_t lines() const noexcept { return keys ? kvq_key_lines(rows()) : kvq_latent_lines(rows()); }
};

struct Tally {
    size_t                   wrong = 0u, total = 0u;
    std::vector<std::string> parts;  // one line for each part with wrong values
};

// One of the 126 scales a latent block can have, the E4M3 numbers from 2^-9 to 448: below 2^-6 their step stays 2^-9, so
// a free 3 bit mantissa there is no scale of the graph's and its block would not survive the page (card run fq1).
inline float latent_scale(std::mt19937& rng) {
    const uint32_t code = 1u + rng() % 126u, exponent = code >> 3u, mantissa = code & 7u;
    return exponent == 0u ? std::ldexp(float(mantissa), -9) : std::ldexp(float(8u + mantissa), int(exponent) - 10);
}

// kTokens rows as the FP4 rounding leaves them: every block has a 6, the code its scale came from.
inline std::vector<uint16_t> grid_rows(const Part& part, std::mt19937& rng) {
    constexpr std::array<float, 8> kCode{0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const uint32_t                 block = part.block();
    std::vector<uint16_t>          out(size_t(part.width()) * kTokens);
    for (size_t b = 0u; b < out.size(); b += block) {
        const float s = part.keys ? std::ldexp(1.0f, int(rng() % 15u) - 7) : latent_scale(rng);
        for (uint32_t i = 0u; i < block; ++i) {
            const float m = kCode[rng() % 8u] * s;
            out[b + i]    = scalar::f32_to_bf16_rne(m > 0.0f && rng() % 2u == 0u ? -m : m);
        }
        out[b + rng() % block] = scalar::f32_to_bf16_rne(6.0f * s);
    }
    return out;
}

// The first wrong value of a part: where it is, its block's largest value and scale, and which bits differ.
inline std::string first_wrong(const Part& part, uint32_t row, uint32_t i, const uint16_t* want, const uint16_t* got) {
    uint16_t peak = 0u;
    for (uint32_t k = i / part.block() * part.block(), e = k + part.block(); k < e; ++k) {
        peak = std::max<uint16_t>(peak, want[k] & 0x7FFFu);
    }
    const uint16_t x = want[i] ^ got[i];
    char           line[256];
    std::snprintf(line, sizeof(line),
                  "first at row %u value %u: want 0x%04X (%g) got 0x%04X (%g), block peak %g, scale %g, wrong%s%s%s", row,
                  i, want[i], scalar::bf16_to_f32(want[i]), got[i], scalar::bf16_to_f32(got[i]), scalar::bf16_to_f32(peak),
                  scalar::bf16_to_f32(peak) / 6.0f, x & 0x8000u ? " sign" : "", x & 0x7F80u ? " exponent" : "",
                  x & 0x007Fu ? " mantissa" : "");
    return line;
}

// Row r of `back` must be the last of the `ratio` token rows it stands for.
inline void compare(const Part& part, const std::vector<uint16_t>& in, const std::vector<uint16_t>& back, Tally& t) {
    const uint32_t width = part.width(), ratio = part.source.ratio;
    size_t         wrong = 0u, blocks = 0u, last = ~size_t{0u};
    std::string    first;
    for (uint32_t row = 0u; row < part.rows(); ++row) {
        const uint16_t* want = in.data() + size_t(width) * (row * ratio + ratio - 1u);
        const uint16_t* got  = back.data() + size_t(width) * row;
        for (uint32_t i = 0u; i < width; ++i) {
            if (want[i] == got[i]) continue;
            if (wrong++ == 0u) first = first_wrong(part, row, i, want, got);
            const size_t block = (size_t(width) * row + i) / part.block();
            blocks += block != last ? 1u : 0u;
            last = block;
        }
    }
    const size_t total = size_t(width) * part.rows();
    t.wrong += wrong;
    t.total += total;
    if (wrong == 0u) return;
    t.parts.push_back("layer " + std::to_string(part.source.layer) + (part.keys ? " keys: " : " latents: ") +
                      std::to_string(wrong) + " of " + std::to_string(total) + " values in " + std::to_string(blocks) +
                      " blocks, " + first);
}

// Every source's latents, then its keys. round_trip(part, in, back) writes the kTokens rows `in` into a page and gathers
// part.rows() rows into `back` (sized for them); false stops the check.
template <typename RoundTrip>
bool run(uint32_t rank, const std::vector<Source>& sources, RoundTrip&& round_trip, Tally& t) {
    std::mt19937 rng(kSeed + rank);
    for (const Source& s : sources) {
        for (const bool keys : {false, true}) {
            const Part                  part{s, keys};
            const std::vector<uint16_t> in = grid_rows(part, rng);
            std::vector<uint16_t>       back(size_t(part.width()) * part.rows());
            if (!round_trip(part, in, back)) return false;
            compare(part, in, back, t);
        }
    }
    return true;
}

} // namespace banz::core::attention::page_check
