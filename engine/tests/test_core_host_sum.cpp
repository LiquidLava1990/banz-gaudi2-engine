// CTest core_host_sum: the core host sum (banz/core/exchange_host_sum.hpp) against
//   1. the card kernel's arithmetic written out from its source (banz_roce_reduce_bf16.c: FP32 left to right in card
//      order, one round to BF16 nearest even; subnormals read and written as zero of their sign as the TPC FP32 add
//      does, web GW_TPC_FP32_ADD_FLUSHES_SUBNORMALS; a NaN out of an add is 0x7FFFFFFF and rounds to 0x7FC0, as the
//      simulator check kernels/tests/host_sum shows), for 1 to 8 cards, sizes with and without a SIMD tail, in place;
//   2. the two model copies it replaces, word for word (Qwen4 TP sum_bf16_canonical scalar body, DeepSeek
//      fast_ar_sum4_{bf16,fp32}_rank_order scalar bodies): Qwen4 BF16 and DeepSeek FP32 equal on inputs without
//      subnormals; DeepSeek BF16 (one round after every add) differs, the ruling of 12-24 (round once);
//   3. the SIMD and scalar forms equal; refusals (0 cards, 9 cards, null pointers) write nothing.
#include "banz/core/exchange_host_sum.hpp"

#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

namespace core = banz::core;
namespace hd   = banz::core::host_sum_detail;

int g_checks   = 0;
int g_failures = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

uint32_t bits(float f) { return hd::f32_bits(f); }

// ---- 1. the kernel's arithmetic, written out ----
float tpc_flush(float f) { return std::fpclassify(f) == FP_SUBNORMAL ? std::copysign(0.0f, f) : f; }

float tpc_add(float a, float b) {
    const float s = a + b;
    return std::isnan(s) ? hd::bits_f32(0x7FFFFFFFu) : tpc_flush(s);
}

uint16_t tpc_rhne(float f) {
    uint32_t u = bits(f);
    if (std::isnan(f)) return 0x7FC0u;
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

uint16_t kernel_sum_bf16(const std::vector<std::vector<uint16_t>>& in, size_t i) {
    volatile float acc = tpc_flush(hd::bits_f32(uint32_t(in[0][i]) << 16));
    for (size_t r = 1; r < in.size(); ++r) acc = tpc_add(acc, tpc_flush(hd::bits_f32(uint32_t(in[r][i]) << 16)));
    return tpc_rhne(acc);
}

float kernel_sum_fp32(const std::vector<std::vector<float>>& in, size_t i) {
    volatile float acc = tpc_flush(in[0][i]);
    for (size_t r = 1; r < in.size(); ++r) acc = tpc_add(acc, tpc_flush(in[r][i]));
    return acc;
}

// ---- 2. the old model copies, word for word (scalar bodies) ----
inline uint16_t q4_f32_to_bf16_rne(float f) noexcept {  // banz_qwen4_tp_runner.cpp:237
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u;
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}
inline float q4_bf16_to_f32(uint16_t b) noexcept { return hd::bits_f32(uint32_t(b) << 16); }

void old_qwen4_sum(const uint16_t* const* rank_ptrs, uint32_t world_size, size_t count, uint16_t* out) {
    for (size_t i = 0; i < count; ++i) {
        float acc = q4_bf16_to_f32(rank_ptrs[0][i]);
        for (uint32_t r = 1u; r < world_size; ++r) acc += q4_bf16_to_f32(rank_ptrs[r][i]);
        out[i] = q4_f32_to_bf16_rne(acc);
    }
}

inline uint16_t ds_rtne(float x) noexcept {  // banz_dsv41_session.hpp:934
    uint32_t u = bits(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16u) | 0x0040u);
    u += 0x7FFFu + ((u >> 16u) & 1u);
    return static_cast<uint16_t>(u >> 16u);
}

void old_ds_sum4_bf16(const uint16_t* r0, const uint16_t* r1, const uint16_t* r2, const uint16_t* r3, uint16_t* dst,
                      size_t n) {
    for (size_t i = 0u; i < n; ++i) {
        uint16_t a = ds_rtne(q4_bf16_to_f32(r0[i]) + q4_bf16_to_f32(r1[i]));
        a          = ds_rtne(q4_bf16_to_f32(a) + q4_bf16_to_f32(r2[i]));
        dst[i]     = ds_rtne(q4_bf16_to_f32(a) + q4_bf16_to_f32(r3[i]));
    }
}

void old_ds_sum4_fp32(const float* r0, const float* r1, const float* r2, const float* r3, float* dst, size_t n) {
    for (size_t i = 0u; i < n; ++i) dst[i] = ((r0[i] + r1[i]) + r2[i]) + r3[i];
}

// ---- inputs ----
constexpr float kInf = std::numeric_limits<float>::infinity();

float wild_value(std::mt19937& g, uint32_t r, size_t i, bool edges) {
    if (edges) {
        if (i % 97u == 3u) return (i + r) & 1u ? -0.0f : 0.0f;
        if (i % 211u == 11u) return hd::bits_f32(0x00010000u * uint32_t(1u + i % 127u)) * ((r & 1u) ? -1.0f : 1.0f);
        if (i % 401u == 17u && r == 2u) return kInf;
        if (i % 503u == 19u) return r == 1u ? -kInf : kInf;
        if (i % 601u == 23u && r == 3u) return hd::bits_f32(0x7FC10000u | uint32_t((i % 63u) << 16));
        if (i % 701u == 29u && r == 0u) return hd::bits_f32(0xFF810000u + uint32_t((i % 63u) << 16));
        if (i % 307u == 5u) return std::ldexp(1.0f, -126) * ((r == 0u) ? 1.0f : -0.5f);  // lands subnormal
    }
    const int e = std::uniform_int_distribution<int>(-30, 30)(g);
    return std::ldexp(std::uniform_real_distribution<float>(-1.0f, 1.0f)(g), e);
}

std::vector<std::vector<float>> make_f32(uint32_t cards, size_t n, uint32_t seed, bool edges) {
    std::mt19937 g(7001u + seed * 104729u + cards * 131u + uint32_t(n));
    std::vector<std::vector<float>> in(cards, std::vector<float>(n));
    for (size_t i = 0; i < n; ++i) {
        for (uint32_t r = 0; r < cards; ++r) in[r][i] = wild_value(g, r, i, edges);
    }
    return in;
}

std::vector<std::vector<uint16_t>> to_bf16(const std::vector<std::vector<float>>& f) {
    std::vector<std::vector<uint16_t>> b(f.size(), std::vector<uint16_t>(f.empty() ? 0 : f[0].size()));
    for (size_t r = 0; r < f.size(); ++r) {
        for (size_t i = 0; i < f[r].size(); ++i) b[r][i] = static_cast<uint16_t>(bits(f[r][i]) >> 16);
    }
    return b;
}

template <typename T>
std::vector<const T*> ptrs(const std::vector<std::vector<T>>& in) {
    std::vector<const T*> p;
    for (const auto& v : in) p.push_back(v.data());
    return p;
}

bool has_subnormal_bf16(const std::vector<std::vector<uint16_t>>& in, size_t i) {
    for (const auto& v : in) {
        if ((v[i] & 0x7F80u) == 0u && (v[i] & 0x7Fu) != 0u) return true;
    }
    return false;
}

const size_t kSizes[] = {0u, 1u, 15u, 16u, 17u, 63u, 4113u};

void check_kernel_bf16(uint32_t cards, size_t n, uint32_t seed, bool in_place) {
    const auto in  = to_bf16(make_f32(cards, n, seed, true));
    auto       buf = in;
    std::vector<uint16_t> out(n, 0x5A5Au);
    uint16_t* dst = (in_place && cards > 1u) ? buf[1].data() : out.data();
    const auto p  = ptrs(buf);
    check(core::host_sum_bf16(p.data(), cards, n, dst), "bf16 accepted");
    size_t bad = 0;
    for (size_t i = 0; i < n; ++i) {
        const uint16_t want = cards == 1u ? in[0][i] : kernel_sum_bf16(in, i);
        bad += dst[i] != want ? 1u : 0u;
    }
    check(bad == 0u, "bf16 kernel arithmetic cards " + std::to_string(cards) + " n " + std::to_string(n) +
                         (in_place ? " in place" : "") + ": " + std::to_string(bad) + " differ");
}

void check_kernel_fp32(uint32_t cards, size_t n, uint32_t seed, bool in_place) {
    const auto in  = make_f32(cards, n, seed, true);
    auto       buf = in;
    std::vector<float> out(n, 1234.5f);
    float*     dst = (in_place && cards > 1u) ? buf[1].data() : out.data();
    const auto p   = ptrs(buf);
    check(core::host_sum_fp32(p.data(), cards, n, dst), "fp32 accepted");
    size_t bad = 0;
    for (size_t i = 0; i < n; ++i) {
        const float want = cards == 1u ? in[0][i] : kernel_sum_fp32(in, i);
        bad += bits(dst[i]) != bits(want) ? 1u : 0u;
    }
    check(bad == 0u, "fp32 kernel arithmetic cards " + std::to_string(cards) + " n " + std::to_string(n) +
                         (in_place ? " in place" : "") + ": " + std::to_string(bad) + " differ");
}

void check_old_qwen4(uint32_t cards, uint32_t seed) {
    const auto in = to_bf16(make_f32(cards, 4113u, seed, true));
    const auto p  = ptrs(in);
    std::vector<uint16_t> core_out(4113u), old_out(4113u);
    core::host_sum_bf16(p.data(), cards, 4113u, core_out.data());
    old_qwen4_sum(p.data(), cards, 4113u, old_out.data());
    size_t bad = 0, sub = 0;
    for (size_t i = 0; i < 4113u; ++i) {
        if (has_subnormal_bf16(in, i)) {
            ++sub;
            continue;
        }
        bad += core_out[i] != old_out[i] ? 1u : 0u;  // NaN too: the old scalar body gives 0x7FC0, as the card
    }
    check(bad == 0u, "old Qwen4 body equal without subnormals, cards " + std::to_string(cards) + ": " +
                         std::to_string(bad) + " differ (" + std::to_string(sub) + " subnormal rows skipped)");
}

void check_old_deepseek(uint32_t seed) {
    const auto f  = make_f32(4u, 4113u, seed, false);
    const auto in = to_bf16(f);
    const auto p  = ptrs(in);
    std::vector<uint16_t> core_out(4113u), old_out(4113u);
    core::host_sum_bf16(p.data(), 4u, 4113u, core_out.data());
    old_ds_sum4_bf16(p[0], p[1], p[2], p[3], old_out.data(), 4113u);
    size_t differ = 0;
    for (size_t i = 0; i < 4113u; ++i) differ += core_out[i] != old_out[i] ? 1u : 0u;
    check(differ > 0u, "old DeepSeek BF16 body (round after every add) differs from round once: " +
                           std::to_string(differ) + " of 4113");
    const auto fp = ptrs(f);
    std::vector<float> c32(4113u), o32(4113u);
    core::host_sum_fp32(fp.data(), 4u, 4113u, c32.data());
    old_ds_sum4_fp32(fp[0], fp[1], fp[2], fp[3], o32.data(), 4113u);
    size_t bad = 0;
    for (size_t i = 0; i < 4113u; ++i) bad += bits(c32[i]) != bits(o32[i]) ? 1u : 0u;
    check(bad == 0u, "old DeepSeek FP32 body equal without subnormals: " + std::to_string(bad) + " differ");
}

void check_simd_equals_scalar(uint32_t cards) {
    const auto in = to_bf16(make_f32(cards, 4113u, 3u, true));
    const auto p  = ptrs(in);
    std::vector<uint16_t> a(4113u), b(4113u);
    core::host_sum_bf16(p.data(), cards, 4113u, a.data());
    hd::sum_bf16_scalar(p.data(), cards, 0u, 4113u, b.data());
    check(a == b, "bf16 public form equals scalar, cards " + std::to_string(cards));
    const auto f  = make_f32(cards, 4113u, 4u, true);
    const auto fp = ptrs(f);
    std::vector<float> c(4113u), d(4113u);
    core::host_sum_fp32(fp.data(), cards, 4113u, c.data());
    hd::sum_fp32_scalar(fp.data(), cards, 0u, 4113u, d.data());
    check(std::memcmp(c.data(), d.data(), c.size() * 4u) == 0, "fp32 public form equals scalar, cards " +
                                                                    std::to_string(cards));
}

void check_refusals() {
    std::vector<uint16_t> a(16u, 1u), out(16u, 7u);
    const uint16_t* p[9] = {a.data(), a.data(), a.data(), a.data(), a.data(), a.data(), a.data(), a.data(), a.data()};
    check(!core::host_sum_bf16(p, 0u, 16u, out.data()), "0 cards refused");
    check(!core::host_sum_bf16(p, 9u, 16u, out.data()), "9 cards refused");
    check(!core::host_sum_bf16(nullptr, 2u, 16u, out.data()), "null parts refused");
    check(!core::host_sum_bf16(p, 2u, 16u, nullptr), "null out refused");
    const uint16_t* hole[2] = {a.data(), nullptr};
    check(!core::host_sum_bf16(hole, 2u, 16u, out.data()), "null part refused");
    bool untouched = true;
    for (uint16_t v : out) untouched = untouched && v == 7u;
    check(untouched, "a refusal writes nothing");
    std::vector<float> f(4u, 1.0f), fo(4u, 0.0f);
    const float* fp[1] = {f.data()};
    check(!core::host_sum_fp32(fp, 0u, 4u, fo.data()), "fp32 0 cards refused");
}

}  // namespace

int main() {
    for (uint32_t cards = 1u; cards <= core::kHostSumMaxCards; ++cards) {
        for (size_t n : kSizes) {
            for (uint32_t seed = 0u; seed < 2u; ++seed) {
                check_kernel_bf16(cards, n, seed, false);
                check_kernel_fp32(cards, n, seed, false);
            }
        }
        check_kernel_bf16(cards, 4113u, 5u, true);
        check_kernel_fp32(cards, 4113u, 5u, true);
        if (cards >= 2u) check_simd_equals_scalar(cards);  // one card is a plain copy, not the flushing sum
        if (cards >= 2u) check_old_qwen4(cards, 1u);
    }
    check_old_deepseek(0u);
    check_old_deepseek(1u);
    check_refusals();
    std::printf("core_host_sum: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
