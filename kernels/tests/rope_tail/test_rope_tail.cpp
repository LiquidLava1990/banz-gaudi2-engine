// Simulator A/B of rope_tail_bf16 (A, live) and rope_tail_bf16_v2 (B, BANZ_ROPE_TAIL_SKIP_PREFIX) at the binder's
// launch (tpc_arg_bind_mixer.cpp rule_rope_tail): input BF16 {D, H, G, R}, positions I32 [R], table F32 {128, max_pos},
// output, row_scale F32 [R], col_scale F32 [D * H * G]; SRFs inverse, grouped, rope_dim; space {H, R, G}, box
// {H, ceil(R / 24), G} (the first box, the last partial one and a 3 row box). Cases: the prompt query RoPE in place
// with the binder's in-place mark (grouped 4) at 2,048 and 48 rows, inverse, rope_dim 32, 3 heads; the live forms out
// of place, swapped output layout, fused rescale in place, in place without the mark. Inputs hold signed zeros,
// infinities, NaN and large values; positions hold -1 and max_pos (rows the kernel skips). Every byte of the output
// (the input when in place) must match, and A must have changed it.
//
// usage: test_rope_tail <libtpcsim.so> <A.o> <B.o> <case> <seed>   (no arguments: list the case names)
#include <cmath>
#include <cstdlib>
#include <limits>
#include <random>

#include "../sim_ab.hpp"

namespace {

constexpr uint32_t kCores = 24u, kMaxPos = 4096u, kTable = 128u;
constexpr float kInf = std::numeric_limits<float>::infinity(), kNaN = std::numeric_limits<float>::quiet_NaN();

struct Case {
    const char* name;
    uint32_t d, h, g, rows;
    int32_t inverse, grouped, rope_dim;
    bool in_place;
};

const Case kCases[] = {
    {"q_inplace_2048", 512u, 16u, 1u, 2048u, 0, 4, 64, true},  {"q_inplace_48", 512u, 16u, 1u, 48u, 0, 4, 64, true},
    {"q_inplace_inv_48", 512u, 16u, 1u, 48u, 1, 4, 64, true}, {"q_inplace_rd32_48", 512u, 16u, 1u, 48u, 0, 4, 32, true},
    {"q_inplace_h3_48", 512u, 3u, 1u, 48u, 0, 4, 64, true},   {"live_outplace_48", 512u, 16u, 1u, 48u, 0, 0, 64, false},
    {"live_swapped_48", 512u, 4u, 2u, 48u, 0, 1, 64, false},  {"live_rescale_48", 512u, 16u, 1u, 48u, 0, 2, 64, true},
    {"live_inplace0_48", 512u, 16u, 1u, 48u, 0, 0, 64, true}};

struct Inputs {
    std::vector<uint16_t> x;
    std::vector<int32_t> pos;
    std::vector<float> table, row_scale, col_scale;
};

float x_val(std::mt19937& g, size_t i) {
    if (i % 97u == 3u) return (i & 2u) ? -0.0f : 0.0f;
    if (i % 20011u == 5u) return (i & 4u) ? -kInf : kInf;
    if (i % 30011u == 7u) return kNaN;
    if (i % 1009u == 9u) return std::ldexp(1.0f, 60);
    return std::normal_distribution<float>(0.0f, 2.0f)(g);
}

std::vector<float> uniform(std::mt19937& g, size_t n, float lo, float hi) {
    std::vector<float> v(n);
    for (float& f : v) f = std::uniform_real_distribution<float>(lo, hi)(g);
    return v;
}

Inputs make_inputs(const Case& c, uint32_t seed) {
    std::mt19937 g(4111u + seed * 7919u + c.rows + c.h * 31u + uint32_t(c.grouped) * 7u + uint32_t(c.rope_dim));
    Inputs in;
    in.x.resize(size_t(c.d) * c.h * c.g * c.rows);
    for (size_t i = 0; i < in.x.size(); ++i) in.x[i] = simab::to_bf16(x_val(g, i));
    in.pos.resize(c.rows);
    for (uint32_t r = 0; r < c.rows; ++r) {
        in.pos[r] = r % 13u == 5u ? -1 : (r % 17u == 6u ? int32_t(kMaxPos) : int32_t(r * 7u % kMaxPos));
    }
    in.table = uniform(g, size_t(kTable) * kMaxPos, -1.0f, 1.0f);
    in.row_scale = uniform(g, c.rows, 0.01f, 4.0f);
    in.col_scale = uniform(g, size_t(c.d) * c.h * c.g, 0.01f, 4.0f);
    return in;
}

void build(const Case& c, const Inputs& in, simab::Bench& b) {
    using tsim::Dt;
    const int rx = simab::add_vec(b, in.x, c.in_place);
    const int ro = c.in_place ? rx : simab::add_out(b, in.x.size() * 2u);
    const int rp = simab::add_vec(b, in.pos, false), rt = simab::add_vec(b, in.table, false);
    const int rr = simab::add_vec(b, in.row_scale, false), rc = simab::add_vec(b, in.col_scale, false);
    const bool swapped = (c.grouped & 1) != 0;
    b.launch.tensors = {simab::ten(rx, Dt::BF16, {c.d, c.h, c.g, c.rows}), simab::ten(rp, Dt::I32, {c.rows}),
                        simab::ten(rt, Dt::F32, {kTable, kMaxPos}),
                        simab::ten(ro, Dt::BF16, swapped ? std::initializer_list<uint32_t>{c.d, c.h, c.rows, c.g}
                                                         : std::initializer_list<uint32_t>{c.d, c.h, c.g, c.rows}),
                        simab::ten(rr, Dt::F32, {c.rows}), simab::ten(rc, Dt::F32, {c.d * c.h * c.g})};
    b.launch.srfs = {uint32_t(c.inverse), uint32_t(c.grouped), uint32_t(c.rope_dim)};
    b.launch.grid = {c.h, c.rows, c.g, 1u, 1u};
}

uint64_t run(const tsim::Api& api, const std::vector<uint8_t>& text, const Case& c, int first, int count,
             simab::Bench& b) {
    b.mem.text = &text;
    const uint64_t n =
        tsim::run_box(api, b.mem, text, b.launch, {0, first, 0, 0, 0}, {int(c.h), count, int(c.g), 1, 1}, nullptr);
    b.mem.text = nullptr;
    return n;
}

// Bytes of the compared region that differ from the input (in place) or from the 0x5A fill (a fresh output).
size_t changed(const simab::Bench& b, const Inputs& in, bool in_place) {
    if (!in_place) return simab::written_bytes(b);
    const auto& rg = b.mem.regions[size_t(b.outs[0])];
    const auto* x = reinterpret_cast<const uint8_t*>(in.x.data());
    size_t n = 0;
    for (size_t i = 0; i < rg.bytes; ++i) n += rg.data()[i] != x[i] ? 1u : 0u;
    return n;
}

bool compare_box(const tsim::Api& api, const std::vector<uint8_t>& ta, const std::vector<uint8_t>& tb, const Case& c,
                 uint32_t seed, int first, int count) {
    const Inputs in = make_inputs(c, seed);
    simab::Bench a, b;
    build(c, in, a);
    build(c, in, b);
    const uint64_t na = run(api, ta, c, first, count, a), nb = run(api, tb, c, first, count, b);
    size_t at = 0;
    const size_t n = simab::diff_bytes(a, b, &at);
    const bool ok = n == 0u && simab::clean(a) && simab::clean(b) && changed(a, in, c.in_place) > 0u;
    std::printf("case %s seed %u box %d+%d cycles A=%llu B=%llu ratio=%.3f diff_bytes=%zu %s\n", c.name, seed, first,
                count, (unsigned long long)na, (unsigned long long)nb, double(nb) / double(na), n,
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
        std::fprintf(stderr, "usage: test_rope_tail <libtpcsim.so> <A.o> <B.o> <case> <seed>\n");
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
    const auto ta = tsim::elf_text(argv[2]), tb = tsim::elf_text(argv[3]);
    const uint32_t seed = uint32_t(std::atoi(argv[5]));
    const int per = int((c->rows + kCores - 1u) / kCores);
    bool ok = compare_box(api, ta, tb, *c, seed, 0, per);
    ok = compare_box(api, ta, tb, *c, seed, int(c->rows) - per + 1, per - 1) && ok;
    ok = compare_box(api, ta, tb, *c, seed, 9, 3) && ok;
    return ok ? 0 : 1;
}
