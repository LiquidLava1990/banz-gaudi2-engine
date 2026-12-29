// Simulator check of the core host sum (engine/include/banz/core/exchange_host_sum.hpp) against the card's own sums:
//   bf16_*  banz_roce_reduce_bf16 (reduce mode, flags 0) at W = 2 to 8 against core::host_sum_bf16, byte for byte;
//   fp32_*  banz_fp32_sumw_ordered at W = 2 to 8 against core::host_sum_fp32, byte for byte;
// inputs with NaN payloads, signed zeros, opposite infinities, subnormal inputs and partial sums that land subnormal;
// in place (out is rank 1's buffer) and fresh output, n with a partial last tile and n below one tile.
// With HOST_SUM_NEG_CONTROL the BF16 host side rounds after every add (the DeepSeek copy before 12-24): must differ.
// usage: test_host_sum <libtpcsim.so> <roce_reduce.o> <sumw.o> <case> <seed>   (no arguments: list the case names)
#include <cmath>
#include <cstdlib>
#include <limits>
#include <random>

#include "../sim_ab.hpp"
#include "banz/core/exchange_host_sum.hpp"

namespace {

namespace hd = banz::core::host_sum_detail;

struct Case {
    const char* name;
    bool fp32;
    uint32_t w, n;
    bool in_place;
};

const Case kCases[] = {
    {"bf16_w2_n4113", false, 2u, 4113u, false}, {"bf16_w3_n4113", false, 3u, 4113u, false},
    {"bf16_w4_n4113", false, 4u, 4113u, false}, {"bf16_w5_n4113", false, 5u, 4113u, false},
    {"bf16_w6_n4113", false, 6u, 4113u, false}, {"bf16_w7_n4113", false, 7u, 4113u, false},
    {"bf16_w8_n4113", false, 8u, 4113u, false}, {"bf16_w4_inplace_n4113", false, 4u, 4113u, true},
    {"bf16_w8_inplace_n4113", false, 8u, 4113u, true}, {"bf16_w4_n128", false, 4u, 128u, false},
    {"bf16_w2_n5", false, 2u, 5u, false},       {"fp32_w2_n4113", true, 2u, 4113u, false},
    {"fp32_w4_n4113", true, 4u, 4113u, false},  {"fp32_w5_n4113", true, 5u, 4113u, false},
    {"fp32_w8_n4113", true, 8u, 4113u, false},  {"fp32_w8_inplace_n4113", true, 8u, 4113u, true},
    {"fp32_w3_n63", true, 3u, 63u, false}};

constexpr float kInf = std::numeric_limits<float>::infinity();

float value(std::mt19937& g, uint32_t r, size_t i) {
    if (i % 97u == 3u) return (i + r) & 1u ? -0.0f : 0.0f;
    if (i % 211u == 11u) return hd::bits_f32(0x00010000u * uint32_t(1u + i % 127u)) * ((r & 1u) ? -1.0f : 1.0f);
    if (i % 307u == 5u) return r == 0u ? std::ldexp(1.5f, -126) : (r == 1u ? -std::ldexp(1.0f, -126) : 0.0f);
    if (i % 401u == 17u && r == 2u) return kInf;
    if (i % 503u == 19u) return r == 1u ? -kInf : kInf;
    if (i % 601u == 23u && r == 3u) return hd::bits_f32(0x7FC10000u | uint32_t((i % 63u) << 16));
    if (i % 701u == 29u && r == 0u) return hd::bits_f32(0xFF810000u + uint32_t((i % 63u) << 16));
    const int e = std::uniform_int_distribution<int>(-30, 30)(g);
    return std::ldexp(std::uniform_real_distribution<float>(-1.0f, 1.0f)(g), e);
}

std::vector<std::vector<float>> make_f32(const Case& c, uint32_t seed) {
    std::mt19937 g(5003u + seed * 7919u + c.w * 131u + c.n + (c.fp32 ? 17u : 0u));
    std::vector<std::vector<float>> in(c.w, std::vector<float>(c.n));
    for (size_t i = 0; i < c.n; ++i) {
        for (uint32_t r = 0; r < c.w; ++r) in[r][i] = value(g, r, i);
    }
    return in;
}

std::vector<std::vector<uint16_t>> to_bf16(const std::vector<std::vector<float>>& f) {
    std::vector<std::vector<uint16_t>> b(f.size(), std::vector<uint16_t>(f[0].size()));
    for (size_t r = 0; r < f.size(); ++r) {
        for (size_t i = 0; i < f[r].size(); ++i) b[r][i] = uint16_t(hd::f32_bits(f[r][i]) >> 16);
    }
    return b;
}

// The host side: the core sum, or with the control the old round after every add.
std::vector<uint16_t> host_bf16(const std::vector<std::vector<uint16_t>>& in) {
    std::vector<const uint16_t*> p;
    for (const auto& v : in) p.push_back(v.data());
    std::vector<uint16_t> out(in[0].size());
#if defined(HOST_SUM_NEG_CONTROL)
    for (size_t i = 0; i < out.size(); ++i) {
        uint16_t a = in[0][i];
        for (size_t r = 1; r < in.size(); ++r) a = hd::round_bf16(hd::widen_bf16(a) + hd::widen_bf16(in[r][i]));
        out[i] = a;
    }
#else
    banz::core::host_sum_bf16(p.data(), uint32_t(in.size()), out.size(), out.data());
#endif
    return out;
}

std::vector<float> host_fp32(const std::vector<std::vector<float>>& in) {
    std::vector<const float*> p;
    for (const auto& v : in) p.push_back(v.data());
    std::vector<float> out(in[0].size());
    banz::core::host_sum_fp32(p.data(), uint32_t(in.size()), out.size(), out.data());
    return out;
}

// Launch of banz_roce_reduce_bf16 (reduce, flags 0) or banz_fp32_sumw_ordered; returns the output region.
template <typename T>
int build(const Case& c, const std::vector<std::vector<T>>& in, simab::Bench& b) {
    const tsim::Dt dt = c.fp32 ? tsim::Dt::F32 : tsim::Dt::BF16;
    std::vector<int> reg;
    for (uint32_t r = 0; r < c.w; ++r) reg.push_back(simab::add_vec(b, in[r], c.in_place && r == 1u));
    const int out = c.in_place ? reg[1] : simab::add_out(b, size_t(c.n) * sizeof(T));
    const int dummy = simab::add_vec(b, std::vector<T>{T(0)}, false);
    std::vector<tsim::Tensor> t;
    for (uint32_t r = 0; r < 8u; ++r) t.push_back(r < c.w ? simab::ten(reg[r], dt, {c.n}) : simab::ten(dummy, dt, {1u}));
    t.push_back(simab::ten(out, dt, {c.n}));
    if (!c.fp32) t.push_back(simab::ten(dummy, dt, {1u}));  // residual, unread with flags 0
    b.launch.tensors = t;
    b.launch.srfs = c.fp32 ? std::vector<uint32_t>{c.n, c.w} : std::vector<uint32_t>{c.w, c.n, 0u};
    b.launch.grid = {c.fp32 ? (c.n + 63u) / 64u : (c.n + 127u) / 128u, 1u, 1u, 1u, 1u};
    return out;
}

template <typename T>
size_t diff_region(const simab::Bench& b, int out, const std::vector<T>& want, size_t* at) {
    const auto& rg = b.mem.regions[size_t(out)];
    size_t n = 0;
    *at = SIZE_MAX;
    for (size_t i = 0; i < want.size(); ++i) {
        if (std::memcmp(rg.data() + i * sizeof(T), &want[i], sizeof(T)) == 0) continue;
        if (*at == SIZE_MAX) *at = i;
        if (n < 4u) {
            uint32_t got = 0u, exp = 0u;
            std::memcpy(&got, rg.data() + i * sizeof(T), sizeof(T));
            std::memcpy(&exp, &want[i], sizeof(T));
            std::printf("    at %zu card 0x%08x host 0x%08x\n", i, got, exp);
        }
        ++n;
    }
    return n;
}

bool run_case(const tsim::Api& api, const std::vector<uint8_t>& t_bf16, const std::vector<uint8_t>& t_fp32,
              const Case& c, uint32_t seed) {
    const auto f = make_f32(c, seed);
    simab::Bench b;
    size_t n = 0, at = SIZE_MAX;
    uint64_t cyc = 0;
    if (c.fp32) {
        const int out = build(c, f, b);
        cyc = simab::run_box(api, b, t_fp32, 0u, b.launch.grid[0]);
        n = diff_region(b, out, host_fp32(f), &at);
    } else {
        const auto in = to_bf16(f);
        const int out = build(c, in, b);
        cyc = simab::run_box(api, b, t_bf16, 0u, b.launch.grid[0]);
        n = diff_region(b, out, host_bf16(in), &at);
    }
    const bool ok = n == 0u && simab::clean(b);
    std::printf("case %s seed %u cycles=%llu diff=%zu first=%zx %s\n", c.name, seed, (unsigned long long)cyc, n, at,
                ok ? "EQUAL" : "DIFF");
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 1) {
        for (const Case& c : kCases) std::printf("%s\n", c.name);
        return 0;
    }
    if (argc != 6) {
        std::fprintf(stderr, "usage: test_host_sum <libtpcsim.so> <roce_reduce.o> <sumw.o> <case> <seed>\n");
        return 2;
    }
    const Case* c = nullptr;
    for (const Case& k : kCases) c = std::strcmp(k.name, argv[4]) == 0 ? &k : c;
    if (c == nullptr) {
        std::fprintf(stderr, "unknown case %s\n", argv[4]);
        return 2;
    }
    tsim::Api api;
    api.load(argv[1]);
    const auto tb = tsim::elf_text(argv[2]), tf = tsim::elf_text(argv[3]);
    return run_case(api, tb, tf, *c, uint32_t(std::atoi(argv[5]))) ? 0 : 1;
}
