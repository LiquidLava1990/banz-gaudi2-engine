// Simulator byte check of the steered stage kernel (banz_hc_stage_steer_q32_bf16): one launch that scatters a block's
// output, steers the updated rows and norms them, against the same work in launches of their own on the same inputs:
// the plain stage kernel for its scatter (its other outputs are written again below), the steer kernel
// (banz_steer_project_bf16) on the scattered rows, and the plain stage with an identity scatter on the steered ones.
// Streams, mean squares, normed rows, act_quant rows, FP8 codes and row scales: every byte equal.
// Family off: every gate 0 (or not finite) against the plain stage kernel, so a chat that is off keeps its bytes.
// Each case prints the longest box of each side in simulator cycles (guidance only, never a result).
//
// usage: test_steer_stage                                                             (list the cases)
//        test_steer_stage <libtpcsim.so> <fused.o> <stage.o> <steer.o> <case> <seed>
// STEER_HOST_PLANT=1 moves one bit of the direction the three launches read (the control: the case must then differ).
#include <algorithm>
#include <cstdlib>
#include <random>

#include "../sim_ab.hpp"
#include "banz/core/steer/steer_ref.hpp"

namespace {

namespace st = banz::core::steer;
using tsim::Dt;

constexpr uint32_t kCores = 24u, kHc = 4u;
constexpr uint32_t kPostBcast = 32u, kRx3p = 128u, kRankShift = 8u, kOutQ32 = 8u;
constexpr float    kEps = 1e-6f;

struct Case {
    const char* name;
    uint32_t    H, rows, steer_flags;
    float       strength;
    bool        q32, rx, off;
};

constexpr uint32_t kKeep = st::kFlagPreserveNorm, kAdd = st::kFlagAdd;
const Case kCases[] = {
    {"project_6", 4096u, 6u, 0u, 1.0f, false, false, false},
    {"project_keep_8", 4096u, 8u, kKeep, 1.0f, true, false, false},
    {"add_12", 4096u, 12u, kAdd, 0.75f, false, false, false},
    {"add_keep_16", 4096u, 16u, kAdd | kKeep, 3.0f, true, false, false},
    {"rx_6", 4096u, 6u, kKeep, 1.0f, false, true, false},
    {"rx_24", 4096u, 24u, kAdd | kKeep, 0.5f, true, true, false},
    {"keep_32", 4096u, 32u, kKeep, 0.5f, false, false, false},
    {"keep_48", 4096u, 48u, kKeep, -1.0f, true, false, false},
    {"add_64", 4096u, 64u, kAdd, 0.25f, false, false, false},
    {"keep_96", 4096u, 96u, kAdd | kKeep, 1.0f, false, false, false},
    {"wide_24", 5120u, 24u, kKeep, 1.0f, true, false, false},
    {"off_6", 4096u, 6u, kKeep, 1.0f, false, false, true},
    {"off_rx_6", 4096u, 6u, kKeep, 1.0f, true, true, true},
    {"off_48", 4096u, 48u, kAdd, 1.0f, true, false, true},
};

uint32_t plane_stride(const Case& c) { return (c.H * c.rows + 255u) / 256u * 256u; }

struct Inputs {
    std::vector<uint16_t> x, sub, peers, w, v;
    std::vector<float>    post, comb, pre, gate;
};

std::vector<float> uniform(std::mt19937& g, size_t n, float lo, float hi) {
    std::vector<float> v(n);
    for (float& f : v) f = std::uniform_real_distribution<float>(lo, hi)(g);
    return v;
}

std::vector<uint16_t> normal(std::mt19937& g, size_t n, float sigma) {
    std::normal_distribution<float> d(0.0f, sigma);
    std::vector<uint16_t> v(n);
    for (uint16_t& x : v) x = simab::to_bf16(d(g));
    return v;
}

Inputs make_inputs(const Case& c, uint32_t seed) {
    std::mt19937 g(9176u + seed * 7919u + c.rows * 31u + c.H + c.steer_flags);
    Inputs in;
    const size_t row = size_t(c.H);
    in.x = normal(g, row * kHc * c.rows, 1.5f);
    in.sub = normal(g, row * c.rows, 0.8f);
    in.peers = normal(g, row * c.rows * 3u, 0.8f);
    in.w.resize(c.H);
    for (uint16_t& v : in.w) v = simab::to_bf16(std::uniform_real_distribution<float>(0.5f, 1.5f)(g));
    in.v = normal(g, c.H, 1.0f / std::sqrt(float(c.H)));  // about unit length
    in.post = uniform(g, size_t(c.rows) * kHc, -1.5f, 1.5f);
    in.comb = uniform(g, size_t(c.rows) * kHc * kHc, -0.2f, 0.6f);
    in.pre = uniform(g, size_t(c.rows) * kHc, 0.05f, 0.6f);
    const float on[] = {1.0f, 0.0f, 0.25f, -1.0f, NAN, 2.0f}, none[] = {0.0f, NAN, INFINITY, -0.0f};
    in.gate.resize(c.rows);
    for (float& x : in.gate) x = c.off ? none[g() % 4u] : on[g() % 6u];
    if (!c.off) in.gate[0] = 1.0f;
    return in;
}

struct Regions {
    int x, sub, peers, w, v, post, comb, pre, gate, zero, ms, norm, q32, fp8, latch;
};

Regions add_regions(simab::Bench& b, const Case& c, const Inputs& in) {
    Regions r{};
    r.x = simab::add_vec(b, in.x, true);
    r.sub = simab::add_vec(b, in.sub, false);
    r.peers = simab::add_vec(b, in.peers, false);
    r.w = simab::add_vec(b, in.w, false);
    r.v = simab::add_vec(b, in.v, false);
    r.post = simab::add_vec(b, in.post, false);
    r.comb = simab::add_vec(b, in.comb, false);
    r.pre = simab::add_vec(b, in.pre, false);
    r.gate = simab::add_vec(b, in.gate, false);
    r.zero = simab::add_vec(b, std::vector<float>(size_t(c.rows) * kHc, 0.0f), false);
    r.ms = simab::add_out(b, size_t(c.rows) * 4u);
    r.norm = simab::add_out(b, size_t(c.H) * c.rows * 2u);
    r.q32 = simab::add_out(b, size_t(c.H) * c.rows * 2u);
    r.fp8 = simab::add_out(b, size_t(plane_stride(c)) + c.rows * 4u);
    r.latch = b.mem.add(size_t(c.rows) * 4u, true, 0);
    return r;
}

std::vector<tsim::Tensor> stage_tensors(const Case& c, const Regions& r, bool identity) {
    using simab::ten;
    tsim::Tensor f8 = ten(r.fp8, Dt::F8_143, {c.H, c.rows, 2u});
    f8.stride[2] = plane_stride(c);
    std::vector<tsim::Tensor> t = {
        ten(r.x, Dt::BF16, {c.H, kHc, c.rows}), ten(identity ? r.x : r.sub, Dt::BF16, {c.H, c.rows}),
        ten(identity ? r.zero : r.post, Dt::F32, {c.rows, kHc}), ten(r.comb, Dt::F32, {c.rows, kHc * kHc}),
        ten(r.pre, Dt::F32, {c.rows, kHc}), ten(r.w, Dt::BF16, {c.H}), ten(r.ms, Dt::F32, {c.rows}),
        ten(r.norm, Dt::BF16, {c.H, c.rows}), ten(c.q32 ? r.q32 : r.norm, Dt::BF16, {c.H, c.rows}), f8,
        ten(c.rx ? r.peers : r.sub, Dt::BF16, {c.H, c.rows, c.rx ? 3u : 1u})};
    return t;
}

uint32_t rx_bits(const Case& c) { return c.rx ? (kRx3p | (2u << kRankShift)) : 0u; }

tsim::Launch stage_launch(const Case& c, const Regions& r, bool identity, bool steered) {
    tsim::Launch l;
    l.tensors = stage_tensors(c, r, identity);
    const uint32_t flags = (c.q32 ? kOutQ32 : 0u) | (identity ? kPostBcast : rx_bits(c));
    l.srfs = {flags, st::f32_bits(kEps), c.rows};
    if (steered) {
        l.tensors.push_back(simab::ten(r.v, Dt::BF16, {c.H}));
        l.tensors.push_back(simab::ten(r.gate, Dt::F32, {c.rows}));
        l.srfs.push_back(c.steer_flags);
        l.srfs.push_back(st::f32_bits(c.strength));
    }
    l.grid = {c.rows, 1u, 1u, 1u, 1u};
    return l;
}

tsim::Launch steer_launch(const Case& c, const Regions& r) {
    tsim::Launch l;
    l.tensors = {simab::ten(r.x, Dt::BF16, {c.H, c.rows * kHc}), simab::ten(r.v, Dt::BF16, {c.H}),
                 simab::ten(r.v, Dt::BF16, {c.H}), simab::ten(r.gate, Dt::F32, {c.rows}),
                 simab::ten(r.latch, Dt::I32, {c.rows})};
    const uint32_t zero = st::f32_bits(0.0f);
    l.srfs = {c.H, c.rows * kHc, kHc, c.steer_flags, st::f32_bits(c.strength), zero, zero, zero, zero};
    l.grid = {c.rows * kHc, 1u, 1u, 1u, 1u};
    return l;
}

// Every member of the launch, `per` a box; the longest box in cycles.
uint64_t run_all(const tsim::Api& api, simab::Bench& b, const std::vector<uint8_t>& text, const tsim::Launch& l,
                 uint32_t per) {
    uint64_t longest = 0;
    b.launch = l;
    for (uint32_t first = 0; first < l.grid[0]; first += per)
        longest = std::max(longest, simab::run_box(api, b, text, first, std::min(per, l.grid[0] - first)));
    return longest;
}

struct Kernels {
    std::vector<uint8_t> fused, stage, steer;
};

bool check(const tsim::Api& api, const Kernels& k, const Case& c, uint32_t seed, bool plant) {
    const Inputs in = make_inputs(c, seed);
    Inputs ref = in;
    if (plant) ref.v[c.H / 2u] ^= 0x40u;
    simab::Bench a, b;
    const Regions ra = add_regions(a, c, in), rb = add_regions(b, c, ref);
    const uint32_t per = (c.rows + kCores - 1u) / kCores;
    const uint64_t fused = run_all(api, a, k.fused, stage_launch(c, ra, false, true), per);
    uint64_t scatter = 0, steer = 0;
    if (!c.off) {
        scatter = run_all(api, b, k.stage, stage_launch(c, rb, false, false), per);
        steer = run_all(api, b, k.steer, steer_launch(c, rb), per * kHc);
    }
    const uint64_t stage = run_all(api, b, k.stage, stage_launch(c, rb, !c.off, false), per);
    size_t first = 0;
    const size_t d = simab::diff_bytes(a, b, &first);
    if (d != 0u) std::printf("    first difference: region %zu byte %zu\n", first >> 32, first & 0xFFFFFFFFu);
    const bool ok = d == 0u && simab::clean(a) && simab::clean(b) && simab::written_bytes(a) > 0u;
    std::printf("case %s seed %u diff=%zu cycles fused=%llu scatter=%llu steer=%llu stage=%llu %s\n", c.name, seed, d,
                static_cast<unsigned long long>(fused), static_cast<unsigned long long>(scatter),
                static_cast<unsigned long long>(steer), static_cast<unsigned long long>(stage), ok ? "EQUAL" : "DIFF");
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 1) {
        for (const Case& c : kCases) std::printf("%s\n", c.name);
        return 0;
    }
    if (argc != 7) {
        std::fprintf(stderr, "usage: test_steer_stage <libtpcsim.so> <fused.o> <stage.o> <steer.o> <case> <seed>\n");
        return 2;
    }
    const Case* c = nullptr;
    for (const Case& k : kCases) c = std::strcmp(k.name, argv[5]) == 0 ? &k : c;
    if (c == nullptr) {
        std::fprintf(stderr, "unknown case %s\n", argv[5]);
        return 2;
    }
    tsim::Api api;
    api.load(argv[1]);
    const Kernels k{tsim::elf_text(argv[2]), tsim::elf_text(argv[3]), tsim::elf_text(argv[4])};
    return check(api, k, *c, uint32_t(std::atoi(argv[6])), std::getenv("STEER_HOST_PLANT") != nullptr) ? 0 : 1;
}
