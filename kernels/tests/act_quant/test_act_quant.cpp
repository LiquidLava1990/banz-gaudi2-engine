// Simulator byte check of fp8_fake_quant_b32_bf16_v2 (B, BF16 block grid) against fp8_fake_quant_b32_bf16 (A, live) at
// the binder's and the FP8 fusion's launches: BF16 in place and out of place, FP8 rows with their FP32 row scale, both.
// Every byte of every output, the guards around them and the bytes nobody may write must match.
//
// usage: test_act_quant <libtpcsim.so> <A.o> <B.o> <case> <seed>   (no arguments: the case names)
// Data by seed: 0 normal rows of mixed size, 1 grid values (every mantissa of row max and value over 24 powers of
// two), 2 special values (infinity, signed zero, subnormal, the largest finite), 3 every BF16 bit pattern but NaN.
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <random>

#include "../sim_ab.hpp"

namespace {

constexpr uint32_t kCores = 24u;

struct Case {
    const char* name;
    uint32_t width, d1, rows, fmt;  // fmt: 0 BF16, 8 BF16 and FP8, 24 FP8
    bool in_place;
};

const Case kCases[] = {
    {"kv_2048", 512u, 1u, 2048u, 0u, true},       {"kv_4096", 512u, 1u, 4096u, 0u, true},
    {"kv_48", 512u, 1u, 48u, 0u, true},           {"kv_flat", 512u, 48u, 1u, 0u, true},
    {"o_2048", 4096u, 2u, 2048u, 0u, true},       {"o_4096", 4096u, 2u, 4096u, 0u, true},
    {"o_tp1_1024", 4096u, 8u, 1024u, 0u, true},   {"o_48", 4096u, 2u, 48u, 0u, true},
    {"oa_2048", 2048u, 1u, 2048u, 24u, false},    {"oa_4096", 2048u, 1u, 4096u, 24u, false},
    {"oa_tp2_2048", 4096u, 1u, 2048u, 24u, false}, {"oa_tp1_1024", 8192u, 1u, 1024u, 24u, false},
    {"oa_48", 2048u, 1u, 48u, 24u, false},        {"oa_bf_2048", 2048u, 1u, 2048u, 0u, false},
    {"tail32_24", 1184u, 1u, 200u, 24u, false},   {"tail96_24", 2272u, 1u, 200u, 24u, false},
    {"tail160_24", 1696u, 1u, 200u, 24u, false},  {"tail_0", 1504u, 1u, 200u, 0u, true},
    {"tail_small", 32u, 3u, 200u, 0u, false},     {"tail_wide_24", 6304u, 1u, 96u, 24u, false},
    {"both_1024", 2048u, 1u, 1024u, 8u, true},    {"both_tail", 1184u, 3u, 96u, 8u, false},
    {"both_wide", 6304u, 1u, 96u, 8u, true},      {"mid_tail_24", 3104u, 1u, 96u, 24u, false},
    {"mid_tail_8", 4640u, 1u, 200u, 8u, true},    {"mid_full_8", 6144u, 1u, 96u, 8u, false},
    {"bad_fmt", 512u, 1u, 48u, 3u, false}};

uint16_t special(std::mt19937& g) {
    const uint16_t v[] = {0x7F80u, 0x7F7Eu, 0x0000u, 0x8000u, 0x0001u, 0x807Fu,
                          0x7F7Fu, 0x7F60u, 0x7F61u, 0x3860u, 0x38D1u};
    return uint16_t(v[g() % 11u] ^ ((g() & 1u) << 15));
}

// Row max mantissa 8 .. 15 by row, the other blocks up to 24 powers of two smaller.
uint16_t grid_value(std::mt19937& g, uint32_t row, uint32_t col) {
    const int top = int(row / 8u % 20u) - 10, block = int(col / 32u);
    if (block == 0 && col % 32u == 5u) return simab::to_bf16(std::ldexp(float(8u + row % 8u), top));
    const int down = block == 0 ? 1 + int(g() % 9u) : 1 + int(uint32_t(block) % 24u);
    const float v = std::ldexp(float(8u + g() % 8u), top - down - (block == 0 ? 0 : int(g() % 2u)));
    return simab::to_bf16((g() & 1u) ? -v : v);
}

std::vector<uint16_t> make_input(const Case& c, uint32_t seed, uint32_t rows) {
    std::mt19937 g(977u + seed * 7919u + c.width + rows);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint16_t> x(size_t(c.width) * c.d1 * rows);
    for (size_t i = 0; i < x.size(); ++i) {
        const uint32_t col = uint32_t(i % c.width), row = uint32_t(i / c.width);
        const float size = std::ldexp(1.0f, int(row % 41u) - 24 - int(col / 32u % 5u));
        x[i] = simab::to_bf16(nd(g) * size);
        if (seed == 1u) x[i] = grid_value(g, row, col);
        if (seed == 2u && g() % ((row % 3u) * 60u + 7u) == 0u) x[i] = special(g);
        if (seed == 3u) x[i] = uint16_t((i % 32u) < 16u ? (i * 40503u) >> 5 : (row * 8u + col / 32u));
        if (seed == 3u && (x[i] & 0x7FFFu) > 0x7F80u) x[i] = uint16_t(x[i] & 0xFF80u);
        if (row % 11u == 10u) x[i] = uint16_t((g() & 1u) << 15);
    }
    return x;
}

struct Box {
    uint32_t first, count;
};

// A launch of just a box's rows and the rows around it.
void build(const Case& c, const std::vector<uint16_t>& x, uint32_t rows, simab::Bench& b) {
    using tsim::Dt;
    const uint32_t flat = c.d1 * rows;
    const int in = simab::add_vec(b, x, c.in_place);
    const int out = c.in_place ? in : simab::add_out(b, x.size() * 2u);
    const int f8 = simab::add_out(b, size_t(c.width) * flat), sc = simab::add_out(b, size_t(flat) * 4u);
    b.launch.tensors = {simab::ten(in, Dt::BF16, {c.width, c.d1, rows}),
                        simab::ten(out, Dt::BF16, {c.width, c.d1, rows}),
                        simab::ten(f8, Dt::F8_143, {c.width, flat}), simab::ten(sc, Dt::F32, {flat})};
    b.launch.srfs = {c.fmt};
    b.launch.grid = {(c.width + 127u) / 128u, c.d1, rows, 1u, 1u};
}

uint64_t run(const tsim::Api& api, const std::vector<uint8_t>& text, simab::Bench& b, const Case& c, const Box& box) {
    b.mem.text = &text;
    const int chunks = int((c.width + 127u) / 128u);
    // d2 deals the rows; with one row of d2 the d1 lines are dealt (the binder's box rule).
    const std::array<int, 5> off = c.rows == 1u ? std::array<int, 5>{0, int(box.first), 0, 0, 0}
                                                : std::array<int, 5>{0, 0, int(box.first), 0, 0};
    const std::array<int, 5> size = c.rows == 1u ? std::array<int, 5>{chunks, int(box.count), 1, 1, 1}
                                                 : std::array<int, 5>{chunks, int(c.d1), int(box.count), 1, 1};
    const uint64_t n = tsim::run_box(api, b.mem, text, b.launch, off, size, nullptr);
    b.mem.text = nullptr;
    return n;
}

bool check(const tsim::Api& api, const std::vector<uint8_t>& ta, const std::vector<uint8_t>& tb, const Case& c,
           uint32_t seed) {
    // A core's share of the launch (its box) between one row before and one after that stay untouched.
    const uint32_t dealt = c.rows == 1u ? c.d1 : c.rows, share = (dealt + kCores - 1u) / kCores;
    const uint32_t rows = c.rows == 1u ? 1u : share + 2u;
    const std::vector<uint16_t> x = make_input(c, seed, rows);
    simab::Bench a, b;
    build(c, x, rows, a);
    build(c, x, rows, b);
    const Box box{1u, share};
    const uint64_t na = run(api, ta, a, c, box), nb = run(api, tb, b, c, box);
    size_t at = 0;
    const size_t n = simab::diff_bytes(a, b, &at);
    const auto& r0 = a.mem.regions[0];
    // Values of seed 1 lie on their grid already: in place they stay as they are.
    const bool moved = c.in_place && (seed == 1u || std::memcmp(r0.data(), x.data(), r0.bytes) != 0);
    const size_t wrote = simab::written_bytes(a) + size_t(moved);
    const bool ok = n == 0u && simab::clean(a) && simab::clean(b) && (wrote > 0u) == (c.fmt != 3u);
    std::printf("case %s seed %u share %u cycles A=%llu B=%llu ratio=%.3f diff_bytes=%zu", c.name, seed, share,
                (unsigned long long)na, (unsigned long long)nb, double(nb) / double(na), n);
    if (n != 0u) {
        const size_t reg = at >> 32, off = at & 0xFFFFFFFFu;
        std::printf(" first region %zu byte %zu A=%02x B=%02x", reg, off, a.mem.regions[reg].data()[off],
                    b.mem.regions[reg].data()[off]);
    }
    std::printf(" %s\n", ok ? "EQUAL" : "DIFF");
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 1) {
        for (const Case& c : kCases) std::printf("%s\n", c.name);
        return 0;
    }
    if (argc != 6) {
        std::fprintf(stderr, "usage: test_act_quant <libtpcsim.so> <A.o> <B.o> <case> <seed>\n");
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
    return check(api, tsim::elf_text(argv[2]), tsim::elf_text(argv[3]), *c, uint32_t(std::atoi(argv[5]))) ? 0 : 1;
}
