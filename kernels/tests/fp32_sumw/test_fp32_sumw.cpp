// Simulator check of banz_fp32_sumw_ordered (B): the rank order FP32 sum over W = 2 to 8 ranks.
//   ab_*   at W = 4 against banz_fp32_sum4_ordered (A, live) byte for byte, inputs with NaN payloads, signed zeros,
//          opposite infinities and subnormals;
//   host_* at W = 2 to 8 against a host left to right loop (r0 + r1, then + r2, ...), finite values over many
//          magnitudes so a sum in another order rounds differently, signed zeros, one sided infinities, subnormals;
//   in place (out is rank 1's buffer) and fresh output, n with a partial last tile and n < 64.
// Launch: tensors r0..r7 F32 [n] (r[W..7] a one element dummy), out F32 [n]; SRFs n, w; space {ceil(n / 64)}, the
// whole space as one box and as a box of the last 3 tiles.
// usage: test_fp32_sumw <libtpcsim.so> <B.o> <A.o> <case> <seed>   (no arguments: list the case names)
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <random>

#include "../sim_ab.hpp"

namespace {

constexpr float kInf = std::numeric_limits<float>::infinity();

struct Case {
    const char* name;
    uint32_t w, n;
    bool ab, in_place;
};

const Case kCases[] = {
    {"ab_w4_n4113", 4u, 4113u, true, false},     {"ab_w4_n64", 4u, 64u, true, false},
    {"ab_w4_inplace_n4113", 4u, 4113u, true, true}, {"ab_w4_n5", 4u, 5u, true, false},
    {"host_w2_n4113", 2u, 4113u, false, false},  {"host_w3_n4113", 3u, 4113u, false, false},
    {"host_w4_n4113", 4u, 4113u, false, false},  {"host_w5_n4113", 5u, 4113u, false, false},
    {"host_w6_n4113", 6u, 4113u, false, false},  {"host_w7_n4113", 7u, 4113u, false, false},
    {"host_w8_n4113", 8u, 4113u, false, false},  {"host_w8_inplace_n4113", 8u, 4113u, false, true},
    {"host_w8_n63", 8u, 63u, false, false},      {"host_w2_n1", 2u, 1u, false, false}};

uint32_t bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

float from_bits(uint32_t u) {
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// One value of rank r at i; `wild` adds NaN payloads and opposite infinities (A/B cases only).
float value(std::mt19937& g, uint32_t r, size_t i, bool wild) {
    if (i % 97u == 3u) return (i + r) & 1u ? -0.0f : 0.0f;
    if (i % 211u == 11u) return from_bits(0x00000001u + uint32_t(i % 977u)) * ((r & 1u) ? -1.0f : 1.0f);
    if (i % 401u == 17u && r == 2u) return kInf;
    if (wild && i % 503u == 19u) return r == 1u ? -kInf : kInf;
    if (wild && i % 601u == 23u && r == 3u) return from_bits(0x7FC00000u | uint32_t(i % 4093u));
    if (wild && i % 701u == 29u && r == 0u) return from_bits(0xFF800001u + uint32_t(i % 4093u));
    const int e = std::uniform_int_distribution<int>(-30, 30)(g);
    return std::ldexp(std::uniform_real_distribution<float>(-1.0f, 1.0f)(g), e);
}

std::vector<std::vector<float>> make_inputs(const Case& c, uint32_t seed) {
    std::mt19937 g(9001u + seed * 7919u + c.w * 131u + c.n);
    std::vector<std::vector<float>> in(c.w, std::vector<float>(c.n));
    for (size_t i = 0; i < c.n; ++i) {
        for (uint32_t r = 0; r < c.w; ++r) in[r][i] = value(g, r, i, c.ab);
    }
    return in;
}

// A subnormal as a zero of its sign: the TPC's FP32 add reads and writes subnormals as zero (found by this check at
// odd W, where the planted subnormals do not cancel), so the host does the same.
float flush(float f) {
    return std::fpclassify(f) == FP_SUBNORMAL ? std::copysign(0.0f, f) : f;
}

// The host's rank order sum, left to right, with the TPC's subnormal flush on every input and every partial sum.
std::vector<float> host_sum(const std::vector<std::vector<float>>& in) {
    std::vector<float> out(in[0].size());
    for (size_t i = 0; i < out.size(); ++i) {
        volatile float s = flush(in[0][i]);
        for (size_t r = 1; r < in.size(); ++r) s = flush(s + flush(in[r][i]));
        out[i] = s;
    }
    return out;
}

// sumw (B) when `sumw`, else sum4 (A); out is rank 1's region when in place.
int build(const Case& c, const std::vector<std::vector<float>>& in, bool sumw, simab::Bench& b) {
    using tsim::Dt;
    std::vector<int> reg;
    for (uint32_t r = 0; r < c.w; ++r) reg.push_back(simab::add_vec(b, in[r], c.in_place && r == 1u));
    const int out = c.in_place ? reg[1] : simab::add_out(b, size_t(c.n) * 4u);
    std::vector<tsim::Tensor> t;
    for (uint32_t r = 0; r < c.w; ++r) t.push_back(simab::ten(reg[r], Dt::F32, {c.n}));
    if (sumw) {
        const int dummy = simab::add_vec(b, std::vector<float>{0.0f}, false);
        for (uint32_t r = c.w; r < 8u; ++r) t.push_back(simab::ten(dummy, Dt::F32, {1u}));
    }
    t.push_back(simab::ten(out, Dt::F32, {c.n}));
    b.launch.tensors = t;
    b.launch.srfs = sumw ? std::vector<uint32_t>{c.n, c.w} : std::vector<uint32_t>{c.n};
    b.launch.grid = {(c.n + 63u) / 64u, 1u, 1u, 1u, 1u};
    return out;
}

// Bytes of region `out` that differ from `want`; the first index goes to `at`.
size_t diff_host(const simab::Bench& b, int out, const std::vector<float>& want, size_t* at) {
    const auto& rg = b.mem.regions[size_t(out)];
    size_t n = 0;
    *at = SIZE_MAX;
    for (size_t i = 0; i < want.size(); ++i) {
        uint32_t got;
        std::memcpy(&got, rg.data() + i * 4u, 4);
        if (got == bits(want[i])) continue;
        if (*at == SIZE_MAX) *at = i;
        ++n;
    }
    return n;
}

bool run_case(const tsim::Api& api, const std::vector<uint8_t>& tb, const std::vector<uint8_t>& ta, const Case& c,
              uint32_t seed, uint32_t first, uint32_t count) {
    const auto in = make_inputs(c, seed);
    simab::Bench b;
    const int out = build(c, in, true, b);
    const uint64_t nb = simab::run_box(api, b, tb, first, count);
    size_t n = 0, at = SIZE_MAX;
    const uint32_t lo = first * 64u, hi = std::min(c.n, (first + count) * 64u);
    if (c.ab) {
        simab::Bench a;
        build(c, in, false, a);
        simab::run_box(api, a, ta, first, count);
        n = simab::diff_bytes(a, b, &at);
    } else {
        std::vector<float> want = host_sum(in);
        const auto& rg = b.mem.regions[size_t(out)];
        for (uint32_t i = 0; i < c.n; ++i) {  // outside the box the output keeps its start bytes
            if (i >= lo && i < hi) continue;
            std::memcpy(&want[i], c.in_place ? reinterpret_cast<const uint8_t*>(&in[1][i]) : rg.data() + i * 4u, 4);
        }
        n = diff_host(b, out, want, &at);
    }
    const bool ok = n == 0u && simab::clean(b);
    std::printf("case %s seed %u box %u+%u cycles B=%llu diff=%zu first=%zx %s\n", c.name, seed, first, count,
                (unsigned long long)nb, n, at, ok ? "EQUAL" : "DIFF");
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 1) {
        for (const Case& c : kCases) std::printf("%s\n", c.name);
        return 0;
    }
    if (argc != 6) {
        std::fprintf(stderr, "usage: test_fp32_sumw <libtpcsim.so> <B.o> <A.o> <case> <seed>\n");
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
    const auto tb = tsim::elf_text(argv[2]), ta = tsim::elf_text(argv[3]);
    const uint32_t seed = uint32_t(std::atoi(argv[5]));
    const uint32_t tiles = (c->n + 63u) / 64u, last = tiles > 3u ? tiles - 3u : 0u;
    bool ok = run_case(api, tb, ta, *c, seed, 0u, tiles);
    ok = run_case(api, tb, ta, *c, seed, last, tiles - last) && ok;
    return ok ? 0 : 1;
}
