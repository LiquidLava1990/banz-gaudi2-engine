// Host side helpers around packed rows: the 256 byte row weave of FP8 packs, the FP8 (OCP E4M3FN) tables, raw float
// files, one tensor's place in a safetensors header, and the compare against a reference dump.
#pragma once

#include "banz/core/scalar.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#if defined(__SSE2__)
#include <emmintrin.h>
#endif

namespace banz::core::host_rows {

using scalar::bf16_to_f32;
using scalar::f32_to_bf16_rne;

// Weaves the two halves of every 256 byte tile, as the card's FP8 to BF16 load wants them: tile[2j] = src[j],
// tile[2j + 1] = src[j + 128]. A plain copy when not asked for, or when the row is no multiple of 256 bytes.
inline void copy_row_swz256(const uint8_t* __restrict__ src,
                            uint8_t* __restrict__ dst,
                            uint32_t nbytes,
                            bool swz256) noexcept {
    if (!swz256 || (nbytes & 255u) != 0u) {
        std::memcpy(dst, src, nbytes);
        return;
    }
    for (uint32_t t = 0; t < nbytes; t += 256u) {
        const uint8_t* sp = src + t;
        uint8_t* dp = dst + t;
#if defined(__SSE2__)
        for (uint32_t j = 0; j < 128u; j += 16u) {
            const __m128i lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + j));
            const __m128i hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + 128u + j));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dp + 2u * j),       _mm_unpacklo_epi8(lo, hi));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dp + 2u * j + 16u), _mm_unpackhi_epi8(lo, hi));
        }
#else
        for (uint32_t j = 0; j < 128u; ++j) {
            dp[2u * j]      = sp[j];
            dp[2u * j + 1u] = sp[128u + j];
        }
#endif
    }
}

// The value of each OCP E4M3FN byte (0x7F and 0xFF are NaN).
inline std::array<float, 256> build_ocp_e4m3fn_lut() noexcept {
    std::array<float, 256> lut{};
    for (int i = 0; i < 256; ++i) {
        const float sign = (i & 0x80) ? -1.0f : 1.0f;
        const int e = (i >> 3) & 0x0F;
        const int m = i & 0x07;
        if (e == 15 && m == 7) lut[i] = std::nanf("");
        else if (e == 0) lut[i] = sign * float(m) * std::ldexp(1.0f, -9);
        else lut[i] = sign * (1.0f + float(m) / 8.0f) * std::ldexp(1.0f, e - 7);
    }
    return lut;
}

// Each OCP E4M3FN byte times `scale_bf16`, as BF16.
inline std::array<uint16_t, 256> e4m3fn_to_bf16_lut(uint16_t scale_bf16) noexcept {
    const float               scale  = bf16_to_f32(scale_bf16);
    const auto                f8_lut = build_ocp_e4m3fn_lut();
    std::array<uint16_t, 256> out{};
    for (int i = 0; i < 256; ++i) out[size_t(i)] = f32_to_bf16_rne(f8_lut[size_t(i)] * scale);
    return out;
}

inline std::vector<int32_t> parse_csv_i32(const std::string& s) {
    std::vector<int32_t> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back(std::stoi(tok));
    }
    return out;
}

// A file that is nothing but FP32 values.
inline bool load_f32_file(const std::string& path, std::vector<float>& out) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) return false;
    const auto sz = ifs.tellg();
    if (sz <= 0 || (sz % 4) != 0) return false;
    out.resize(static_cast<size_t>(sz) / 4u);
    ifs.seekg(0);
    ifs.read(reinterpret_cast<char*>(out.data()), sz);
    return ifs.good();
}

// Where tensor `name` lies in the data part, from the header text. False when it is not there or empty.
inline bool parse_safetensors_offset(const std::string& hdr, const std::string& name,
                              uint64_t& out_start, uint64_t& out_end) {
    const std::string key = "\"" + name + "\"";
    const size_t kp = hdr.find(key);
    if (kp == std::string::npos) return false;
    const size_t dp = hdr.find("\"data_offsets\"", kp);
    if (dp == std::string::npos) return false;
    const size_t lb = hdr.find('[', dp);
    const size_t cm = hdr.find(',', lb);
    const size_t rb = hdr.find(']', cm);
    if (lb == std::string::npos || cm == std::string::npos || rb == std::string::npos) return false;
    out_start = std::stoull(hdr.substr(lb + 1u, cm - lb - 1u));
    out_end   = std::stoull(hdr.substr(cm + 1u, rb - cm - 1u));
    return out_end > out_start;
}

// How far a BF16 result is from its FP32 reference: cosines over all rows and the last one, greatest distance.
struct ParityMetric {
    std::string name;
    double cos_all  = 0.0;
    double cos_last = 0.0;
    float  max_abs  = 0.0f;
    double l2_got   = 0.0;
    double l2_ref   = 0.0;
    size_t n_nan    = 0;
};

inline ParityMetric compare_bf16_vs_f32(const std::string& name,
                                 const uint16_t* got_bf16,
                                 const std::vector<float>& ref_f32,
                                 size_t rows, size_t cols) {
    ParityMetric m{};
    m.name = name;
    const size_t n = rows * cols;
    double dot = 0.0, ng = 0.0, nr = 0.0;
    double dot_l = 0.0, ng_l = 0.0, nr_l = 0.0;
    const size_t last_off = (rows > 0) ? (rows - 1u) * cols : 0u;
    for (size_t i = 0; i < n; ++i) {
        const float g = bf16_to_f32(got_bf16[i]);
        const float r = ref_f32[i];
        if (!std::isfinite(g)) { ++m.n_nan; continue; }
        dot += double(g) * double(r);
        ng  += double(g) * double(g);
        nr  += double(r) * double(r);
        const float d = std::fabs(g - r);
        if (d > m.max_abs) m.max_abs = d;
        if (i >= last_off) {
            dot_l += double(g) * double(r);
            ng_l  += double(g) * double(g);
            nr_l  += double(r) * double(r);
        }
    }
    m.l2_got   = std::sqrt(ng);
    m.l2_ref   = std::sqrt(nr);
    m.cos_all  = (ng > 0.0 && nr > 0.0) ? (dot / (std::sqrt(ng) * std::sqrt(nr))) : 0.0;
    m.cos_last = (ng_l > 0.0 && nr_l > 0.0) ? (dot_l / (std::sqrt(ng_l) * std::sqrt(nr_l))) : 0.0;
    return m;
}

}  // namespace banz::core::host_rows
