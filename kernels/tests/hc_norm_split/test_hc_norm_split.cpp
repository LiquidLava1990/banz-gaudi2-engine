// Simulator byte check of the late Sinkhorn (BANZ_CORE_LATE_MIX): the norm kernel with the Sinkhorn prologue fused in
// (flags bit 4, what a step runs today) against the norm without it followed by the standalone Sinkhorn kernel on the
// same mixes and mean squares. Every byte of every output must match: the normed rows (BF16, BF16 act_quant or FP8
// codes with the FP32 row scale plane) and the Sinkhorn's pre, post and residual weights. Control: the Sinkhorn with
// one round fewer must differ, so the check sees the weights.
// Each case also prints the longest box of each launch in simulator cycles (guidance only, never a result).
//
// usage: test_hc_norm_split <libtpcsim.so> <norm.o> <sinkhorn.o> <case> <seed> [control]   (no arguments: case names)
#include <algorithm>
#include <cstdlib>
#include <random>

#include "../sim_ab.hpp"

namespace {

constexpr uint32_t kCores = 24u, kD = 5120u, kMix = 24u, kIters = 20u;
constexpr uint32_t kSink = 16u;
constexpr float kEps = 1e-20f, kRmsEps = 1e-5f, kPreEps = 1e-6f, kSinkEps = 1e-6f, kPostMult = 2.0f;

struct Case {
    const char* name;
    uint32_t rows, flags;  // flags: 1 four streams, 2 BF16 out, 4 BF16 act_quant, 8 FP8 codes and row scale
};

const Case kCases[] = {{"f8_8", 8u, 9u},      {"f8_16", 16u, 9u},      {"f8_24", 24u, 9u},   {"f8_32", 32u, 9u},
                       {"f8_48", 48u, 9u},    {"f8_72", 72u, 9u},      {"f8_96", 96u, 9u},   {"f8_128", 128u, 9u},
                       {"f8out_16", 16u, 11u}, {"f8out_48", 48u, 11u}, {"q32_8", 8u, 7u},    {"q32_16", 16u, 7u},
                       {"q32_24", 24u, 7u},   {"q32_48", 48u, 7u},     {"q32_64", 64u, 7u},  {"q32_96", 96u, 7u},
                       {"q32_128", 128u, 7u}};

uint32_t bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

uint32_t plane_stride(uint32_t rows) { return (kD * rows + 255u) / 256u * 256u; }

struct Inputs {
    std::vector<uint16_t> x, w;
    std::vector<float> pre, mixes, ms, scale, base;
};

std::vector<float> uniform(std::mt19937& g, size_t n, float lo, float hi) {
    std::vector<float> v(n);
    for (float& f : v) f = std::uniform_real_distribution<float>(lo, hi)(g);
    return v;
}

// Rows of zeros, tiny and large values among normal ones; mixes from flat to saturated.
Inputs make_inputs(const Case& c, uint32_t seed) {
    std::mt19937 g(4241u + seed * 7919u + c.rows * 13u + c.flags);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    Inputs in;
    const size_t row_len = size_t(kD) * 4u;
    in.x.resize(row_len * c.rows);
    for (uint32_t r = 0; r < c.rows; ++r) {
        const float scale = r % 7u == 3u ? 0.0f : (r % 7u == 4u ? 1e-6f : (r % 7u == 5u ? 3e4f : 1.0f));
        for (size_t i = 0; i < row_len; ++i) in.x[size_t(r) * row_len + i] = simab::to_bf16(nd(g) * scale);
    }
    in.w.resize(kD);
    for (uint16_t& v : in.w) v = simab::to_bf16(std::uniform_real_distribution<float>(0.5f, 1.5f)(g));
    in.pre = uniform(g, size_t(c.rows) * 4u, 0.05f, 0.6f);
    in.mixes = uniform(g, size_t(c.rows) * kMix, -3.0f, 3.0f);
    for (size_t i = 0; i < in.mixes.size(); i += 11u) in.mixes[i] *= (seed % 2u) ? 40.0f : 0.0f;
    in.ms = uniform(g, c.rows, 0.25f, 4.0f);
    in.ms[0] = 0.0f;
    in.scale = uniform(g, 3u, 0.2f, 1.0f);
    in.base = uniform(g, kMix, -1.0f, 1.0f);
    return in;
}

struct Regions {
    int x, pre, w, out, out_q, mixes, ms, scale, base, pre_o, post_o, comb_o;
};

Regions add_regions(simab::Bench& b, const Case& c, const Inputs& in) {
    Regions r{};
    r.x = simab::add_vec(b, in.x, false);
    r.pre = simab::add_vec(b, in.pre, false);
    r.w = simab::add_vec(b, in.w, false);
    r.out = simab::add_out(b, size_t(kD) * c.rows * 2u);
    r.out_q = simab::add_out(b, (c.flags & 8u) ? size_t(plane_stride(c.rows)) + c.rows * 4u : size_t(kD) * c.rows * 2u);
    r.mixes = simab::add_vec(b, in.mixes, false);
    r.ms = simab::add_vec(b, in.ms, false);
    r.scale = simab::add_vec(b, in.scale, false);
    r.base = simab::add_vec(b, in.base, false);
    r.pre_o = simab::add_out(b, size_t(c.rows) * 4u * 4u);
    r.post_o = simab::add_out(b, size_t(c.rows) * 4u * 4u);
    r.comb_o = simab::add_out(b, size_t(c.rows) * 16u * 4u);
    return r;
}

std::vector<tsim::Tensor> sink_tensors(const Case& c, const Regions& r) {
    using tsim::Dt;
    return {simab::ten(r.mixes, Dt::F32, {c.rows, kMix}), simab::ten(r.ms, Dt::F32, {c.rows}),
            simab::ten(r.scale, Dt::F32, {3u}),           simab::ten(r.base, Dt::F32, {kMix}),
            simab::ten(r.pre_o, Dt::F32, {c.rows, 4u}),   simab::ten(r.post_o, Dt::F32, {c.rows, 4u}),
            simab::ten(r.comb_o, Dt::F32, {c.rows, 16u})};
}

std::vector<uint32_t> sink_scalars(uint32_t rounds) {
    return {bits(kRmsEps), bits(kPreEps), bits(kSinkEps), bits(kPostMult), rounds};
}

tsim::Launch norm_launch(const Case& c, const Regions& r, bool fused) {
    using tsim::Dt;
    tsim::Launch l;
    tsim::Tensor q = simab::ten(r.out_q, Dt::BF16, {kD, c.rows});
    if (c.flags & 8u) {
        q = simab::ten(r.out_q, Dt::F8_143, {kD, c.rows, 2u});
        q.stride[2] = plane_stride(c.rows);
    }
    l.tensors = {simab::ten(r.x, Dt::BF16, {kD, 4u, c.rows}), simab::ten(r.pre, Dt::F32, {c.rows, 4u}),
                 simab::ten(r.w, Dt::BF16, {kD}), simab::ten(r.out, Dt::BF16, {kD, c.rows}), q};
    l.srfs = {bits(kEps), c.flags | (fused ? kSink : 0u)};
    if (fused) {
        for (const tsim::Tensor& t : sink_tensors(c, r)) l.tensors.push_back(t);
        for (uint32_t v : sink_scalars(kIters)) l.srfs.push_back(v);
    }
    l.grid = {c.rows, 1u, 1u, 1u, 1u};
    return l;
}

// Every member of the launch, `per` a box; the longest box in cycles.
uint64_t run_all(const tsim::Api& api, simab::Bench& b, const std::vector<uint8_t>& text, const tsim::Launch& l,
                 uint32_t members, uint32_t per) {
    uint64_t longest = 0;
    b.launch = l;
    for (uint32_t first = 0; first < members; first += per) {
        longest = std::max(longest, simab::run_box(api, b, text, first, std::min(per, members - first)));
    }
    return longest;
}

bool check(const tsim::Api& api, const std::vector<uint8_t>& norm, const std::vector<uint8_t>& sink, const Case& c,
           uint32_t seed, bool control) {
    const Inputs in = make_inputs(c, seed);
    simab::Bench a, b;
    const Regions ra = add_regions(a, c, in), rb = add_regions(b, c, in);
    const uint32_t per = (c.rows + kCores - 1u) / kCores, tiles = (c.rows + 63u) / 64u;
    const uint64_t fused = run_all(api, a, norm, norm_launch(c, ra, true), c.rows, per);
    const uint64_t alone = run_all(api, b, norm, norm_launch(c, rb, false), c.rows, per);
    tsim::Launch s;
    s.tensors = sink_tensors(c, rb);
    s.srfs = sink_scalars(control ? kIters - 1u : kIters);
    s.grid = {tiles, 1u, 1u, 1u, 1u};
    const uint64_t late = run_all(api, b, sink, s, tiles, 1u);
    size_t first = 0;
    const size_t d = simab::diff_bytes(a, b, &first);
    const bool ok = d == 0u && simab::clean(a) && simab::clean(b) && simab::written_bytes(a) > 0u;
    std::printf("case %s seed %u%s diff=%zu cycles fused=%llu norm=%llu sinkhorn=%llu %s\n", c.name, seed,
                control ? " control" : "", d, static_cast<unsigned long long>(fused),
                static_cast<unsigned long long>(alone), static_cast<unsigned long long>(late), ok ? "EQUAL" : "DIFF");
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 1) {
        for (const Case& c : kCases) std::printf("%s\n", c.name);
        return 0;
    }
    if (argc != 6 && argc != 7) {
        std::fprintf(stderr, "usage: test_hc_norm_split <libtpcsim.so> <norm.o> <sinkhorn.o> <case> <seed> [control]\n");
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
    const bool control = argc == 7 && std::strcmp(argv[6], "control") == 0;
    return check(api, tsim::elf_text(argv[2]), tsim::elf_text(argv[3]), *c, uint32_t(std::atoi(argv[5])), control) ? 0 : 1;
}
