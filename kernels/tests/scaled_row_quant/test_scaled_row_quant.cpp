// Holds the one launch of banz_scaled_swiglu_f8quant_f32 against the three it stands for (banz_block_scale_bf16, then both
// passes of banz_row_quant_cut_bf16) on the same FP32 matrix results in the TPC simulator: every code and every scale byte
// for byte.
//
// usage: test_scaled_row_quant <libtpcsim.so> <scale .o> <cut .o> <joined .o> <part 0 to 3>
//   a line a case: case <name> <slowest core, three launches> <slowest core, one launch> EQUAL or DIFF
#include <algorithm>
#include <array>
#include <cmath>
#include <random>

#include "../sim_ab.hpp"

namespace {

using simab::ten;
using tsim::Dt;

constexpr uint32_t kChunk = 1024u;

struct Case {
    uint32_t width, rows, kind;  // kind 0: plain values; 1: wide spread; 2: zero rows, infinities and NaN
};

struct Values {
    std::vector<float> in, weight, row;
};

Values values_of(const Case& c) {
    std::mt19937                    rng(c.width * 7u + c.rows * 3u + c.kind);
    std::normal_distribution<float> value(0.0f, 1.5f), logs(0.0f, c.kind == 1u ? 4.0f : 0.3f);
    Values                          v;
    for (size_t i = 0u; i < size_t(2u) * c.width * c.rows; ++i) v.in.push_back(value(rng) * std::exp(logs(rng)) * 1.0e4f);
    for (uint32_t i = 0u; i < c.width / 64u; ++i) v.weight.push_back(std::exp(logs(rng)) * 1.0e-2f);
    for (uint32_t i = 0u; i < c.rows; ++i) v.row.push_back(std::exp(logs(rng)) * 1.0e-2f);
    if (c.kind != 2u) return v;
    std::fill_n(v.in.begin(), 2u * c.width, 0.0f);
    const std::array<float, 4> odd{INFINITY, -INFINITY, NAN, -0.0f};
    for (size_t i = 2u * c.width; i < v.in.size(); i += 401u) v.in[i] = odd[i % 4u];
    return v;
}

struct Bench {
    simab::Bench b;
    int          in = 0, weight = 0, row = 0, scaled = 0, peaks = 0, codes = 0, scales = 0;
    Bench(const Case& c, const Values& v) {
        in     = simab::add_vec(b, v.in, false);
        weight = simab::add_vec(b, v.weight, false);
        row    = simab::add_vec(b, v.row, false);
        codes  = simab::add_out(b, size_t(c.width) * c.rows);
        scales = simab::add_out(b, size_t(c.rows) * 4u);
        scaled = b.mem.add(size_t(4u) * c.width * c.rows, true, 0xFF);  // the BF16 rows between, no result
        peaks  = b.mem.add(size_t(64u) * c.rows * 4u, true, 0xFF);
    }
};

// The boxes of a grid dealt over 24 cores in turn: the slowest core's cycles.
uint64_t launch(const tsim::Api& api, const std::vector<uint8_t>& text, simab::Bench& b, uint32_t x, uint32_t y) {
    std::array<uint64_t, 24> core{};
    size_t                   box = 0u;
    b.mem.text = &text;
    for (uint32_t r = 0u; r < y; ++r)
        for (uint32_t c = 0u; c < x; ++c, ++box)
            core[box % 24u] += tsim::run_box(api, b.mem, text, b.launch, {int(c), int(r), 0, 0, 0}, {1, 1, 1, 1, 1}, nullptr);
    b.mem.text = nullptr;
    return *std::max_element(core.begin(), core.end());
}

uint64_t three(const tsim::Api& api, const std::vector<uint8_t>& scale, const std::vector<uint8_t>& cut, const Case& c, Bench& a) {
    const uint32_t chunks = (c.width + kChunk - 1u) / kChunk, wide = 2u * c.width;
    a.b.launch.tensors = {ten(a.in, Dt::F32, {wide, c.rows}), ten(a.weight, Dt::F32, {wide / 128u}), ten(a.row, Dt::F32, {c.rows}),
                          ten(a.scaled, Dt::BF16, {wide, c.rows})};
    a.b.launch.srfs    = {0u};
    uint64_t cycles    = launch(api, scale, a.b, wide / 128u, c.rows);
    a.b.launch.tensors = {ten(a.scaled, Dt::BF16, {wide, c.rows}), ten(a.peaks, Dt::F32, {chunks, c.rows}),
                          ten(a.codes, Dt::U8, {c.width, c.rows}), ten(a.scales, Dt::F32, {c.rows})};
    for (const uint32_t pass : {0u, 1u}) {
        a.b.launch.srfs = {0u, pass, kChunk};
        cycles += launch(api, cut, a.b, chunks, c.rows);
    }
    return cycles;
}

bool run(const tsim::Api& api, const std::vector<std::vector<uint8_t>>& elf, const Case& c) {
    const Values   v = values_of(c);
    Bench          a(c, v), b(c, v);
    const uint64_t was = three(api, elf[0], elf[1], c, a);
    b.b.launch.tensors = {ten(b.in, Dt::F32, {2u * c.width, c.rows}), ten(b.weight, Dt::F32, {c.width / 64u}),
                          ten(b.row, Dt::F32, {c.rows}), ten(b.codes, Dt::U8, {c.width, c.rows}), ten(b.scales, Dt::F32, {c.rows})};
    b.b.launch.srfs    = {};
    const uint64_t now = launch(api, elf[2], b.b, c.rows, 1u);
    size_t         first = 0u;
    const size_t   bad   = simab::diff_bytes(a.b, b.b, &first);
    const bool     ran   = simab::written_bytes(b.b) > 0u && simab::clean(a.b) && simab::clean(b.b);
    std::printf("case scaled_%ux%u.%u %llu %llu cycles, %zu bytes differ %s\n", c.width, c.rows, c.kind,
                (unsigned long long)was, (unsigned long long)now, bad, bad == 0u && ran ? "EQUAL" : "DIFF");
    return bad == 0u && ran;
}

// Parts 0 to 2: a kind of values each. Part 3: more rows than cores.
std::vector<Case> cases_of(uint32_t part) {
    if (part == 3u) return {{19968u, 25u, 0u}};
    return {{19968u, 2u, part}, {4992u, 3u, part}, {1024u, 4u, part}, {128u, 2u, part}, {896u, 3u, part}};
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 6) return 2;
    tsim::Api api;
    api.load(argv[1]);
    const std::vector<std::vector<uint8_t>> elf{tsim::elf_text(argv[2]), tsim::elf_text(argv[3]), tsim::elf_text(argv[4])};
    bool                                    ok = true;
    for (const Case& c : cases_of(static_cast<uint32_t>(std::stoul(argv[5])))) ok = run(api, elf, c) && ok;
    return ok ? 0 : 1;
}
