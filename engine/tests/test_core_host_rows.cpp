// The host row and file helpers (core/host_rows.hpp) against the two runners' copies, word for word from ed2572d.
#include "banz/core/host_rows.hpp"

#include <cstdio>
#include <cstdlib>
#include <random>
#include <unistd.h>

namespace old {
using banz::core::scalar::bf16_to_f32;
using banz::core::scalar::f32_to_bf16_rne;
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

std::array<float, 256> build_ocp_e4m3fn_lut() noexcept {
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

std::array<uint16_t, 256> scaled_lut(uint16_t scale_bf16) noexcept {
    const float               scale  = bf16_to_f32(scale_bf16);
    const auto                f8_lut = build_ocp_e4m3fn_lut();
    std::array<uint16_t, 256> out{};
    for (int i = 0; i < 256; ++i) out[size_t(i)] = f32_to_bf16_rne(f8_lut[size_t(i)] * scale);
    return out;
}

struct ParityMetric {
    std::string name;
    double cos_all  = 0.0;
    double cos_last = 0.0;
    float  max_abs  = 0.0f;
    double l2_got   = 0.0;
    double l2_ref   = 0.0;
    size_t n_nan    = 0;
};

ParityMetric compare_bf16_vs_f32(const std::string& name,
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

static bool parse_safetensors_offset(const std::string& hdr, const std::string& name,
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
}  // namespace old

namespace {

namespace hr = banz::core::host_rows;
int g_checks = 0, g_failures = 0;
void check(bool ok, const char* what) {
    ++g_checks;
    if (!ok && ++g_failures < 20) std::fprintf(stderr, "[FAIL] %s\n", what);
}

void test_rows(std::mt19937& r) {
    for (const uint32_t n : {1u, 100u, 256u, 512u, 768u, 1024u, 1100u, 2048u}) {
        std::vector<uint8_t> src(n), a(n, 1u), b(n, 1u);
        for (auto& v : src) v = static_cast<uint8_t>(r());
        for (const bool weave : {false, true}) {
            old::copy_row_swz256(src.data(), a.data(), n, weave);
            hr::copy_row_swz256(src.data(), b.data(), n, weave);
            check(a == b, "row copy");
            check((a == src) == !(weave && n % 256u == 0u), "woven only when asked and whole");
        }
    }
}

void test_tables() {
    const auto a = old::build_ocp_e4m3fn_lut(), b = hr::build_ocp_e4m3fn_lut();
    check(std::memcmp(a.data(), b.data(), sizeof(a)) == 0, "e4m3fn values");
    for (uint32_t s = 0u; s < 65536u; s += 7u) {
        const uint16_t scale = static_cast<uint16_t>(s);
        check(old::scaled_lut(scale) == hr::e4m3fn_to_bf16_lut(scale), "scaled e4m3fn");
    }
}

void test_compare(std::mt19937& r) {
    for (size_t rows = 0u; rows < 6u; ++rows) {
        const size_t          cols = 33u;
        std::vector<uint16_t> got(rows * cols);
        std::vector<float>    ref(rows * cols);
        for (size_t i = 0u; i < got.size(); ++i) {
            ref[i] = float(int(r() % 2001u) - 1000) * 0.01f;
            got[i] = i % 29u == 28u ? 0x7FC0u : banz::core::scalar::f32_to_bf16_rne(ref[i] + 0.001f * float(r() % 9u));
        }
        const auto a = old::compare_bf16_vs_f32("x", got.data(), ref, rows, cols);
        const auto b = hr::compare_bf16_vs_f32("x", got.data(), ref, rows, cols);
        check(a.name == b.name && a.cos_all == b.cos_all && a.cos_last == b.cos_last && a.max_abs == b.max_abs &&
                  a.l2_got == b.l2_got && a.l2_ref == b.l2_ref && a.n_nan == b.n_nan,
              "compare");
    }
}

void test_text_and_files(std::mt19937& r) {
    const std::string h = R"({"a.w":{"dtype":"F8","data_offsets":[0,16]},"b":{"data_offsets":[16,16]},"c":{"x":1}})";
    for (const char* n : {"a.w", "b", "c", "none"}) {
        uint64_t   s0 = 9u, e0 = 9u, s1 = 9u, e1 = 9u;
        const bool x = old::parse_safetensors_offset(h, n, s0, e0), y = hr::parse_safetensors_offset(h, n, s1, e1);
        check(x == y && s0 == s1 && e0 == e1, "safetensors offsets");
    }
    check(hr::parse_csv_i32("3,,-4,5") == std::vector<int32_t>({3, -4, 5}) && hr::parse_csv_i32("").empty(), "csv");
    char       path[] = "/tmp/host_rows_XXXXXX";
    const int  fd     = mkstemp(path);
    const auto put    = [&](size_t n) { return ftruncate(fd, 0) == 0 && pwrite(fd, "abcdefgh", n, 0) == ssize_t(n); };
    std::vector<float> v(1u, float(r() % 5u));
    check(fd >= 0 && put(8u) && hr::load_f32_file(path, v) && v.size() == 2u && std::memcmp(v.data(), "abcdefgh", 8u) == 0,
          "whole float file");
    check(put(6u) && !hr::load_f32_file(path, v), "a cut float file is refused");
    check(put(0u) && !hr::load_f32_file(path, v), "an empty file is refused");
    close(fd);
    unlink(path);
    check(!hr::load_f32_file(path, v), "no file");
}

}  // namespace

int main() {
    std::mt19937 r(19u);
    test_rows(r);
    test_tables();
    test_compare(r);
    test_text_and_files(r);
    std::printf("core_host_rows: %d checks, %d failed\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
