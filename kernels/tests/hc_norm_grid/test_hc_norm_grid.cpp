// Simulator byte check of banz_hc_norm_grid_bf16 (B, BF16 block grid) against banz_dsv4_hc_norm_q32_bf16_v2 (A)
// on every launch form: four streams or one, BF16 rows, BF16 act_quant, FP8 rows with their FP32 row scale, both, and
// with the fused Sinkhorn. One core's share of the launch between two rows that must stay untouched.
//
// usage: test_hc_norm_grid <libtpcsim.so> <A.o> <B.o> <case> <seed>   (no arguments: the case names)
// Data by seed: 0 rows of mixed size, 1 blocks up to 24 powers of two apart, 2 signed zeros, subnormals and values
// whose squares overflow (1 / rms is 0 there), 3 every finite BF16 pattern. No row holds an infinity or a NaN, also not
// after the four streams are summed (that is why the largest value is 0x7E80): such a row norms to NaN, where the block
// maximum of the live kernel depends on the order of its operands.
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <random>

#include "../sim_ab.hpp"

namespace {

constexpr uint32_t kCores = 24u, kMix = 24u, kSink = 16u;

struct Case {
    const char* name;
    uint32_t dim, rows, flags;  // flags: 1 four streams, 2 BF16 out, 4 BF16 act_quant, 8 FP8, 16 Sinkhorn, 32 FP8 copy
};

const Case kCases[] = {
    {"q32_48", 4096u, 48u, 7u},      {"f8_48", 4096u, 48u, 9u},       {"f8out_48", 4096u, 48u, 11u},
    {"q32_1024", 4096u, 1024u, 7u},  {"f8_1024", 4096u, 1024u, 9u},   {"f8out_1024", 4096u, 1024u, 11u},
    {"q32_2048", 4096u, 2048u, 7u},  {"f8_2048", 4096u, 2048u, 9u},   {"f8out_2048", 4096u, 2048u, 11u},
    {"q32_4096", 4096u, 4096u, 7u},  {"f8_4096", 4096u, 4096u, 9u},   {"f8out_4096", 4096u, 4096u, 11u},
    {"one_row", 4096u, 8u, 9u},      {"one_row_q32", 4096u, 8u, 7u},  {"qnorm_48", 1024u, 48u, 8u},
    {"qnorm_2048", 1024u, 2048u, 8u}, {"kvnorm_2048", 512u, 2048u, 4u}, {"plain_2048", 512u, 2048u, 2u},
    {"both_96", 1024u, 96u, 12u},    {"copy_96", 4096u, 96u, 39u},    {"copy_only_96", 2048u, 96u, 34u},
    {"copy_f8_96", 1024u, 96u, 40u}, {"odd1_96", 128u, 96u, 14u},     {"odd1_q32", 128u, 96u, 6u},
    {"odd5_96", 640u, 96u, 10u},     {"odd6_96", 768u, 96u, 39u},     {"odd7_96", 896u, 96u, 7u},
    {"odd31_96", 3968u, 96u, 11u},   {"full_96", 8192u, 96u, 11u},    {"wide_q32", 8320u, 96u, 7u},
    {"wide_f8", 8320u, 96u, 11u},    {"sink_96", 1024u, 96u, 23u},    {"nothing", 512u, 96u, 0u}};

uint32_t bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

uint16_t special(std::mt19937& g, uint32_t row) {
    const uint16_t v[] = {0x0000u, 0x0001u, 0x007Fu, 0x0080u, 0x3860u, 0x5F80u, 0x7E80u};
    return uint16_t(v[g() % (row % 4u == 3u ? 7u : 5u)] ^ ((g() & 1u) << 15));
}

std::vector<uint16_t> make_x(const Case& c, uint32_t seed, uint32_t rows) {
    std::mt19937 g(6151u + seed * 7919u + c.dim + rows * 13u + c.flags);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const uint32_t streams = (c.flags & 1u) ? 4u : 1u;
    std::vector<uint16_t> x(size_t(c.dim) * streams * rows);
    for (size_t i = 0; i < x.size(); ++i) {
        const uint32_t col = uint32_t(i % c.dim), row = uint32_t(i / c.dim / streams);
        const int down = seed == 1u ? int((col / 32u + row) % 25u) : 0;
        x[i] = simab::to_bf16(nd(g) * std::ldexp(1.0f, int(row % 23u) - 12 - down));
        if (seed == 2u && (row % 3u == 2u || g() % 9u == 0u)) x[i] = special(g, row);
        if (seed == 3u) x[i] = uint16_t((col + row * 977u + uint32_t(i / c.dim) * 31u) * 40503u);
        if (seed == 3u && (x[i] & 0x7F80u) >= 0x5E80u) x[i] = uint16_t(x[i] & 0xBFFFu);  // squares stay finite
        if (row % 11u == 10u) x[i] = uint16_t((g() & 1u) << 15);
    }
    return x;
}

std::vector<float> uniform(uint32_t seed, size_t n, float lo, float hi) {
    std::mt19937 g(seed);
    std::vector<float> v(n);
    for (float& f : v) f = std::uniform_real_distribution<float>(lo, hi)(g);
    return v;
}

std::vector<uint16_t> make_weight(uint32_t dim, uint32_t seed) {
    std::vector<uint16_t> w;
    for (float f : uniform(77u + seed, dim, -0.25f, 1.75f)) w.push_back(simab::to_bf16(f));
    return w;
}

tsim::Tensor fp8_rows(simab::Bench& b, uint32_t dim, uint32_t rows) {
    const uint32_t plane = (dim * rows + 255u) / 256u * 256u;
    tsim::Tensor t = simab::ten(simab::add_out(b, size_t(plane) + rows * 4u), tsim::Dt::F8_143, {dim, rows, 2u});
    t.stride[2] = plane;
    return t;
}

void add_sinkhorn(simab::Bench& b, uint32_t rows, uint32_t seed) {
    using tsim::Dt;
    auto& t = b.launch.tensors;
    const auto input = [&](uint32_t salt, size_t n, float lo, float hi, std::initializer_list<uint32_t> dims) {
        t.push_back(simab::ten(simab::add_vec(b, uniform(seed + salt, n, lo, hi), false), Dt::F32, dims));
    };
    input(1u, size_t(rows) * kMix, -3.0f, 3.0f, {rows, kMix});
    input(2u, rows, 0.25f, 4.0f, {rows});
    input(3u, 3u, 0.2f, 1.0f, {3u});
    input(4u, kMix, -1.0f, 1.0f, {kMix});
    for (uint32_t n : {4u, 4u, 16u}) {
        t.push_back(simab::ten(simab::add_out(b, size_t(rows) * n * 4u), Dt::F32, {rows, n}));
    }
}

void build(const Case& c, const std::vector<uint16_t>& x, uint32_t rows, uint32_t seed, simab::Bench& b) {
    using tsim::Dt;
    const int in = simab::add_vec(b, x, false);
    const int pre = simab::add_vec(b, uniform(seed + 9u, size_t(rows) * 4u, 0.05f, 0.6f), false);
    const int w = simab::add_vec(b, make_weight(c.dim, seed), false);
    const size_t bytes = size_t(c.dim) * rows * 2u;
    const std::initializer_list<uint32_t> one = {c.dim, rows}, four = {c.dim, 4u, rows};
    b.launch.tensors = {simab::ten(in, Dt::BF16, (c.flags & 1u) ? four : one), simab::ten(pre, Dt::F32, {rows, 4u}),
                        simab::ten(w, Dt::BF16, {c.dim}), simab::ten(simab::add_out(b, bytes), Dt::BF16, one)};
    b.launch.tensors.push_back((c.flags & 8u) ? fp8_rows(b, c.dim, rows)
                                              : simab::ten(simab::add_out(b, bytes), Dt::BF16, one));
    b.launch.srfs = {bits(1e-20f), c.flags};
    if (c.flags & (kSink | 32u)) {
        add_sinkhorn(b, rows, seed);
        for (uint32_t v : {bits(1e-5f), bits(1e-6f), bits(1e-6f), bits(2.0f), 20u}) b.launch.srfs.push_back(v);
    }
    if (c.flags & 32u) b.launch.tensors.push_back(fp8_rows(b, c.dim, rows));
    b.launch.grid = {rows, 1u, 1u, 1u, 1u};
}

bool check(const tsim::Api& api, const std::vector<uint8_t>& ta, const std::vector<uint8_t>& tb, const Case& c,
           uint32_t seed) {
    const uint32_t share = (c.rows + kCores - 1u) / kCores, rows = share + 2u;
    const std::vector<uint16_t> x = make_x(c, seed, rows);
    simab::Bench a, b;
    build(c, x, rows, seed, a);
    build(c, x, rows, seed, b);
    // The Sinkhorn of a row count that is no multiple of 64 belongs to the first member's core.
    const uint32_t first = (c.flags & kSink) ? 0u : 1u;
    const uint64_t na = simab::run_box(api, a, ta, first, share), nb = simab::run_box(api, b, tb, first, share);
    size_t at = 0;
    const size_t n = simab::diff_bytes(a, b, &at);
    const bool ok = n == 0u && simab::clean(a) && simab::clean(b) && (simab::written_bytes(a) > 0u) == (c.flags != 0u);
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
        std::fprintf(stderr, "usage: test_hc_norm_grid <libtpcsim.so> <A.o> <B.o> <case> <seed>\n");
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
