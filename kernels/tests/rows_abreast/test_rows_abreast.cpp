// A/B in the vendor TPC simulator of two kernels that keep several independent chains in flight, each against the live
// build of the same source on the same inputs, launched as the engine launches them (one member a row, box
// ceil(rows / 24)): the router with four rows abreast (banz_route_rows4_f32) and the shared expert's act with two
// chunks abreast (banz_shared_act_pair_f8). Every output byte must be equal, no access outside a region.
//   test_rows_abreast                                  prints the case names
//   test_rows_abreast <sim .so> <live.o> <new.o> <case> <seed>
// route_n<rows>_e<experts>_k<top_k>_v<image rows>_r<renorm>_<data>; data norm, tie (few distinct logits), spec (NaN,
// infinities, equal keys). comb_n<rows>_d<hidden>_m<mode>_<data> is the expert combine with four chunks of the four
// card sum in flight (banz_moe_combine_rx4_f32), every mode.
// act_n<rows>_i<inter>_l<clip>_f<flags>_<data>; data norm, spec, zero (whole rows of zero).
// Bundles: the slowest core of each build, a simulator count, guidance only.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "../sim_ab.hpp"

namespace {

constexpr uint32_t kTpcs = 24u;

struct Case {
    char     kind = 'a';  // r route, a act, c combine
    // route: experts, k, v, renorm; act: inter, clip, flags; combine: hidden, mode
    uint32_t n = 0u, width = 0u, a = 0u, b = 0u, c = 0u;
    char     data[8] = {0};
};

void comb_names(std::vector<std::string>& out) {
    const auto comb = [&](uint32_t n, uint32_t d, uint32_t m, const char* data) {
        out.push_back("comb_n" + std::to_string(n) + "_d" + std::to_string(d) + "_m" + std::to_string(m) + "_" + data);
    };
    for (const char* d : {"norm", "spec"}) {
        for (uint32_t n : {1u, 6u, 12u, 24u, 48u, 96u, 265u, 811u, 2048u}) comb(n, 5120u, 113u, d);
        for (uint32_t w : {64u, 128u, 384u, 512u, 1088u, 1152u, 4096u}) comb(50u, w, 113u, d);
        for (uint32_t m : {0u, 1u, 17u, 33u, 49u, 81u}) comb(50u, 5120u, m, d);
        for (uint32_t m : {0u, 1u, 17u, 33u, 49u, 81u}) comb(7u, 1088u, m, d);
    }
}

std::vector<std::string> names() {
    std::vector<std::string> out;
    const auto route = [&](uint32_t n, uint32_t e, uint32_t k, uint32_t v, uint32_t r, const char* d) {
        out.push_back("route_n" + std::to_string(n) + "_e" + std::to_string(e) + "_k" + std::to_string(k) + "_v" +
                      std::to_string(v) + "_r" + std::to_string(r) + "_" + d);
    };
    const auto act = [&](uint32_t n, uint32_t i, uint32_t l, uint32_t f, const char* d) {
        out.push_back("act_n" + std::to_string(n) + "_i" + std::to_string(i) + "_l" + std::to_string(l) + "_f" +
                      std::to_string(f) + "_" + d);
    };
    for (const char* d : {"norm", "tie", "spec"}) {
        for (uint32_t n : {1u, 6u, 24u, 48u, 96u, 264u, 265u, 300u, 310u, 350u, 811u, 2048u}) route(n, 384u, 6u, 1u, 1u, d);
        for (uint32_t e : {13u, 64u, 100u, 128u, 256u, 512u}) route(320u, e, 6u, 1u, 1u, d);
        for (uint32_t k : {1u, 2u, 8u, 16u}) route(320u, 384u, k, 0u, 1u, d);
        route(320u, 384u, 6u, 0u, 0u, d);
    }
    for (const char* d : {"norm", "spec", "zero"}) {
        for (uint32_t n : {1u, 6u, 24u, 48u, 96u, 264u, 265u, 811u, 2048u}) act(n, 2304u, 10u, 0u, d);
        for (uint32_t i : {128u, 256u, 300u, 576u, 1152u, 2300u, 6144u, 6400u}) act(290u, i, 10u, 0u, d);
        act(290u, 2304u, 0u, 0u, d);
        act(290u, 2304u, 10u, 1u, d);
    }
    comb_names(out);
    return out;
}

bool parse(const char* name, Case& c) {
    c.kind = name[0];
    int got = 0;
    if (c.kind == 'r') got = std::sscanf(name, "route_n%u_e%u_k%u_v%u_r%u_%7s", &c.n, &c.width, &c.a, &c.b, &c.c, c.data);
    if (c.kind == 'a') got = std::sscanf(name, "act_n%u_i%u_l%u_f%u_%7s", &c.n, &c.width, &c.a, &c.b, c.data) + 1;
    if (c.kind == 'c') got = std::sscanf(name, "comb_n%u_d%u_m%u_%7s", &c.n, &c.width, &c.a, c.data) + 2;
    return got == 6 && c.n > 0u && c.width > 0u;
}

uint32_t f32_bits(float f) {
    uint32_t u = 0u;
    std::memcpy(&u, &f, 4u);
    return u;
}

float special(std::mt19937& g) {
    const float inf = std::numeric_limits<float>::infinity(), nan = std::numeric_limits<float>::quiet_NaN();
    const float v[] = {inf, -inf, nan, -nan, 0.0f, -0.0f, 1e-40f, 3e38f, -3e38f, 88.0f, -88.0f, 20.0f};
    return v[g() % (sizeof(v) / sizeof(v[0]))];
}

float draw(const Case& c, std::mt19937& g, float spread, uint32_t rare) {
    std::normal_distribution<float> normal(0.0f, spread);
    if (std::strcmp(c.data, "spec") == 0 && g() % rare == 0u) return special(g);
    if (std::strcmp(c.data, "tie") == 0) return float(int(g() % 5u)) - 2.0f;
    return normal(g);
}

std::vector<float> floats(size_t n, const Case& c, std::mt19937& g, float spread, uint32_t rare) {
    std::vector<float> v(n);
    for (float& x : v) x = draw(c, g, spread, rare);
    return v;
}

void route_bench(const Case& c, std::mt19937& g, simab::Bench& b) {
    // Only a row in three holds special logits, so plain rows stand beside them in a group.
    std::vector<float> logits = floats(size_t(c.width) * c.n, Case{'r', c.n, c.width, c.a, c.b, c.c, "norm"}, g, 2.0f, 1u);
    for (uint32_t r = 0u; r < c.n; ++r) {
        if (std::strcmp(c.data, "norm") == 0 || (std::strcmp(c.data, "spec") == 0 && r % 3u != 0u)) continue;
        for (uint32_t e = 0u; e < c.width; ++e) logits[size_t(r) * c.width + e] = draw(c, g, 2.0f, 60u);
    }
    const uint32_t padded = (c.width + 63u) / 64u * 64u;  // the biases are read in whole vectors
    std::vector<float> bias(padded), bias_vl(padded);
    for (float& x : bias) x = std::strcmp(c.data, "tie") == 0 ? 0.0f : float(int(g() % 9u) - 4) * 0.125f;
    for (float& x : bias_vl) x = float(int(g() % 9u) - 4) * 0.25f;
    std::vector<int32_t> image(c.n);
    for (int32_t& x : image) x = int32_t(g() & 1u);
    const uint32_t k = std::min(c.a, std::min(16u, c.width));
    const int rl = simab::add_vec(b, logits, false), rb = simab::add_vec(b, bias, false);
    const int rv = simab::add_vec(b, bias_vl, false), ri = simab::add_vec(b, image, false);
    const int ro = simab::add_out(b, size_t(k) * c.n * 4u), rw = simab::add_out(b, size_t(k) * c.n * 4u);
    b.launch.tensors = {simab::ten(rl, tsim::Dt::F32, {c.width, c.n}), simab::ten(rb, tsim::Dt::F32, {c.width}),
                        simab::ten(rv, tsim::Dt::F32, {c.width}),      simab::ten(ri, tsim::Dt::I32, {c.n}),
                        simab::ten(ro, tsim::Dt::I32, {k, c.n}),       simab::ten(rw, tsim::Dt::F32, {k, c.n})};
    b.launch.srfs = {c.a, f32_bits(1.0f), f32_bits(1.5f), c.b, c.c};
}

void act_bench(const Case& c, std::mt19937& g, simab::Bench& b) {
    const std::vector<float> raw = floats(size_t(2u) * c.width * c.n, c, g, 90.0f, 200u);
    std::vector<uint16_t> gate_up(raw.size());
    for (size_t i = 0u; i < raw.size(); ++i) gate_up[i] = simab::to_bf16(raw[i]);
    if (std::strcmp(c.data, "zero") == 0) {
        for (uint32_t r = 0u; r < c.n; r += 2u) std::fill_n(gate_up.begin() + size_t(r) * 2u * c.width, 2u * c.width, uint16_t(0));
    }
    std::vector<float> row(c.n), col(size_t(2u) * c.width);
    for (float& x : row) x = 0.01f * (1.0f + float(g() % 100u) / 64.0f);
    for (float& x : col) x = std::ldexp(1.0f, int(g() % 7u) - 3);
    const int rg = simab::add_vec(b, gate_up, false), rr = simab::add_vec(b, row, false), rc = simab::add_vec(b, col, false);
    const int rf = simab::add_out(b, size_t(c.width) * c.n), rs = simab::add_out(b, size_t(c.n) * 4u);
    b.launch.tensors = {simab::ten(rg, tsim::Dt::BF16, {2u * c.width, c.n}), simab::ten(rr, tsim::Dt::F32, {c.n}),
                        simab::ten(rc, tsim::Dt::F32, {2u * c.width}),       simab::ten(rf, tsim::Dt::F8_143, {c.width, c.n}),
                        simab::ten(rs, tsim::Dt::F32, {c.n})};
    b.launch.srfs = {f32_bits(float(c.a)), c.n, c.width, c.b};
}

int comb_half(const Case& c, std::mt19937& g, simab::Bench& b, uint32_t rows) {
    const std::vector<float> raw = floats(size_t(c.width) * rows, c, g, 2.0f, 300u);
    std::vector<uint16_t>    v(raw.size());
    for (size_t i = 0u; i < raw.size(); ++i) v[i] = simab::to_bf16(raw[i]);
    return simab::add_vec(b, v, false);
}

// The routed sum: k slots a token, a third of them on other cards (row < 0), expert ids in any order.
void comb_routed(const Case& c, std::mt19937& g, simab::Bench& b, uint32_t k) {
    std::vector<int32_t> row(size_t(k) * c.n), eid(row.size());
    for (size_t i = 0u; i < row.size(); ++i) {
        row[i] = g() % 3u == 0u ? -1 : int32_t(g() % (2u * c.n));
        eid[i] = int32_t(g() % 384u);
    }
    const int rr = comb_half(c, g, b, 2u * c.n), rs = simab::add_vec(b, row, false), re = simab::add_vec(b, eid, false);
    const int ry = simab::add_out(b, size_t(c.width) * c.n * 4u), rh = comb_half(c, g, b, c.n);
    const int ro = b.mem.add(size_t(c.width) * c.n * 2u, true, 0x5A);
    b.launch.tensors = {simab::ten(rr, tsim::Dt::BF16, {c.width, 2u * c.n}), simab::ten(rs, tsim::Dt::I32, {k, c.n}),
                        simab::ten(re, tsim::Dt::I32, {k, c.n}),             simab::ten(ry, tsim::Dt::F32, {c.width, c.n}),
                        simab::ten(rh, tsim::Dt::BF16, {c.width, c.n}),      simab::ten(ro, tsim::Dt::BF16, {c.width, c.n})};
}

void comb_bench(const Case& c, std::mt19937& g, simab::Bench& b) {
    constexpr uint32_t k = 6u;
    b.launch.srfs = {c.a, k};
    if ((c.a & 15u) == 0u) return comb_routed(c, g, b, k);
    std::vector<float> scale(std::max(c.n, c.width));
    for (float& x : scale) x = std::ldexp(1.0f + float(g() % 128u) / 128.0f, int(g() % 5u) - 8);
    const int       rs = simab::add_vec(b, scale, false), rc = simab::add_vec(b, scale, false), rh = comb_half(c, g, b, c.n);
    const int       ro = simab::add_out(b, size_t(c.width) * c.n * 2u);
    const bool      half = (c.a & 64u) != 0u;
    const tsim::Dt  dt = half ? tsim::Dt::BF16 : tsim::Dt::F32;
    const auto      part = [&] {
        const int r = half ? comb_half(c, g, b, c.n) : simab::add_vec(b, floats(size_t(c.width) * c.n, c, g, 2.0f, 300u), false);
        return simab::ten(r, dt, {c.width, c.n});
    };
    b.launch.tensors = {simab::ten(rs, tsim::Dt::F32, {c.n}), simab::ten(rc, tsim::Dt::F32, {c.width}),
                        simab::ten(rs, tsim::Dt::I32, {c.n}), part(),
                        simab::ten(rh, tsim::Dt::BF16, {c.width, c.n}), simab::ten(ro, tsim::Dt::BF16, {c.width, c.n})};
    for (uint32_t i = 0u; i < 3u && (c.a & 16u) != 0u; ++i) b.launch.tensors.push_back(part());
}

// The combine's launch as the engine cuts it (rule_dsv4_moe_combine): whole rows a core from 24 rows on, else its
// 128 column chunks in 24 / rows parts too. Over 96 rows the first two and the last two row boxes run.
uint64_t run_comb(const tsim::Api& api, const Case& c, const std::vector<uint8_t>& text, simab::Bench& b) {
    const uint32_t chunks = (c.width + 127u) / 128u, d1 = std::min(c.n, kTpcs), d0 = std::max(1u, kTpcs / d1);
    const uint32_t b0 = (chunks + d0 - 1u) / d0, b1 = (c.n + d1 - 1u) / d1;
    b.launch.grid = {chunks, c.n, 1u, 1u, 1u};
    b.mem.text    = &text;
    uint64_t slow = 0u;
    for (uint32_t r = 0u; r < c.n; r += b1) {
        if (c.n > 96u && r >= 2u * b1 && r + 2u * b1 < c.n) continue;
        for (uint32_t x = 0u; x < chunks; x += b0) {
            const std::array<int, 5> off{int(x), int(r), 0, 0, 0};
            const std::array<int, 5> size{int(std::min(b0, chunks - x)), int(std::min(b1, c.n - r)), 1, 1, 1};
            slow = std::max(slow, tsim::run_box(api, b.mem, text, b.launch, off, size, nullptr));
        }
    }
    b.mem.text = nullptr;
    return slow;
}

// One launch; returns the bundles of the slowest core. Rows are independent, so of a launch with more than 96 rows only
// the first two and the last two cores run: the full box, and the short one at the end.
uint64_t run(const tsim::Api& api, const Case& c, uint32_t seed, const std::string& elf, simab::Bench& b) {
    std::mt19937 g(seed * 7919u + c.n * 131u + c.width);
    const std::vector<uint8_t> text = tsim::elf_text(elf);
    if (c.kind == 'c') {
        comb_bench(c, g, b);
        return run_comb(api, c, text, b);
    }
    if (c.kind == 'r') route_bench(c, g, b); else act_bench(c, g, b);
    b.launch.grid = {c.n, 1u, 1u, 1u, 1u};
    const uint32_t box  = (c.n + kTpcs - 1u) / kTpcs;
    uint64_t       slow = 0u;
    for (uint32_t first = 0u; first < c.n; first += box) {
        if (c.n > 96u && first >= 2u * box && first + 2u * box < c.n) continue;
        slow = std::max(slow, simab::run_box(api, b, text, first, std::min(box, c.n - first)));
    }
    return slow;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 1) {
        for (const auto& n : names()) std::printf("%s\n", n.c_str());
        return 0;
    }
    Case c;
    if (argc != 6 || !parse(argv[4], c)) {
        std::fprintf(stderr, "usage: test_rows_abreast <sim> <live.o> <new.o> <case> <seed>\n");
        return 2;
    }
    tsim::Api api;
    api.load(argv[1]);
    const uint32_t seed = uint32_t(std::atoi(argv[5]));
    simab::Bench   a, b;
    const uint64_t na = run(api, c, seed, argv[2], a), nb = run(api, c, seed, argv[3], b);
    size_t       first = 0u;
    const size_t diff = simab::diff_bytes(a, b, &first), written = simab::written_bytes(a);
    const bool   ok   = simab::clean(a) && simab::clean(b) && diff == 0u && written > 0u;
    std::printf("case %s seed %u live %llu new %llu written %zu diff %zu %s\n", argv[4], seed, (unsigned long long)na,
                (unsigned long long)nb, written, diff, ok ? "EQUAL" : "DIFF");
    return ok ? 0 : 1;
}
