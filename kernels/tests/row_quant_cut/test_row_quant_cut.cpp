// Holds the two launches of banz_row_quant_cut_bf16, and for rows without SwiGLU the one of banz_row_quant_plain_bf16, against the one launch of banz_swiglu_f8quant_bf16 on the same rows in
// the TPC simulator: every code and every scale byte for byte.
//
// usage: test_row_quant_cut <libtpcsim.so> <one launch .o> <cut .o> <plain .o> <part 0 to 4>
//   a line a case: case <name> <slowest core, one launch> <slowest core, both cut launches> EQUAL or DIFF
#include <algorithm>
#include <array>
#include <cmath>
#include <random>

#include "../sim_ab.hpp"

namespace {

using simab::ten;
using tsim::Dt;

struct Case {
    uint32_t width, rows, chunk, form, kind;  // kind 0: plain values; 1: wide spread; 2: zero rows, infinities and NaN
};

std::vector<uint16_t> rows_of(const Case& c) {
    std::mt19937                    rng(c.width * 7u + c.rows * 3u + c.form + c.kind);
    std::normal_distribution<float> value(0.0f, 1.5f), logs(0.0f, c.kind == 1u ? 4.0f : 0.3f);
    const uint32_t                  in = c.form == 0u ? 2u * c.width : c.width;
    std::vector<uint16_t>           v(size_t(in) * c.rows);
    for (auto& x : v) x = simab::to_bf16(value(rng) * std::exp(logs(rng)));
    if (c.kind != 2u) return v;
    std::fill_n(v.begin(), in, uint16_t(0u));
    for (size_t i = in; i < v.size(); i += 401u) v[i] = std::array<uint16_t, 4>{0x7F80u, 0xFF80u, 0x7FC0u, 0x8000u}[i % 4u];
    return v;
}

struct Bench {
    simab::Bench b;
    int          in = 0, peaks = 0, codes = 0, scales = 0;
    Bench(const Case& c, const std::vector<uint16_t>& v, uint32_t chunks) {
        in     = simab::add_vec(b, v, false);
        codes  = simab::add_out(b, size_t(c.width) * c.rows);
        scales = simab::add_out(b, size_t(c.rows) * 4u);
        peaks  = b.mem.add(size_t(chunks) * c.rows * 4u, true, 0xFF);
    }
};

// The boxes of a grid dealt over 24 cores in turn: the slowest core's cycles.
uint64_t launch(const tsim::Api& api, const std::vector<uint8_t>& text, simab::Bench& b, uint32_t x, uint32_t y, uint32_t box_x) {
    std::array<uint64_t, 24> core{};
    size_t                   box = 0u;
    b.mem.text = &text;
    for (uint32_t r = 0u; r < y; ++r)
        for (uint32_t c = 0u; c < x; c += box_x, ++box)
            core[box % 24u] += tsim::run_box(api, b.mem, text, b.launch, {int(c), int(r), 0, 0, 0}, {int(box_x), 1, 1, 1, 1}, nullptr);
    b.mem.text = nullptr;
    return *std::max_element(core.begin(), core.end());
}

bool run(const tsim::Api& api, const std::vector<uint8_t>& one, const std::vector<uint8_t>& cut, const Case& c) {
    const uint32_t chunks = (c.width + c.chunk - 1u) / c.chunk, wide = c.form == 0u ? 2u * c.width : c.width;
    const auto     v      = rows_of(c);
    Bench          a(c, v, chunks), b(c, v, chunks);
    a.b.launch.tensors = {ten(a.in, Dt::BF16, {wide, c.rows}), ten(a.in, Dt::BF16, {1u}), ten(a.codes, Dt::U8, {c.width, c.rows}),
                          ten(a.scales, Dt::F32, {c.rows})};
    a.b.launch.srfs    = {c.form, 0u, 0x3F800000u, 0u, c.rows};
    const uint64_t was = launch(api, one, a.b, c.rows, 1u, 1u);
    b.b.launch.tensors = {ten(b.in, Dt::BF16, {wide, c.rows}), ten(b.peaks, Dt::F32, {chunks, c.rows}),
                          ten(b.codes, Dt::U8, {c.width, c.rows}), ten(b.scales, Dt::F32, {c.rows})};
    uint64_t now = 0u;
    for (const uint32_t pass : {0u, 1u}) {
        b.b.launch.srfs = {c.form, pass, c.chunk};
        now += launch(api, cut, b.b, chunks, c.rows, 1u);
    }
    size_t       first = 0u;
    const size_t bad   = simab::diff_bytes(a.b, b.b, &first);
    const bool   ran   = simab::written_bytes(b.b) > 0u && simab::clean(a.b) && simab::clean(b.b);
    std::printf("case %s_%ux%u.%u %llu %llu cycles, %zu bytes differ %s\n", c.form == 0u ? "swiglu" : "plain", c.width, c.rows,
                c.kind, (unsigned long long)was, (unsigned long long)now, bad, bad == 0u && ran ? "EQUAL" : "DIFF");
    return bad == 0u && ran;
}

// The whole row pass of rows without SwiGLU.
bool run_plain(const tsim::Api& api, const std::vector<uint8_t>& one, const std::vector<uint8_t>& plain, const Case& c) {
    const auto v = rows_of(c);
    Bench      a(c, v, 1u), b(c, v, 1u);
    a.b.launch.tensors = {ten(a.in, Dt::BF16, {c.width, c.rows}), ten(a.in, Dt::BF16, {1u}), ten(a.codes, Dt::U8, {c.width, c.rows}),
                          ten(a.scales, Dt::F32, {c.rows})};
    a.b.launch.srfs    = {c.form, 0u, 0x3F800000u, 0u, c.rows};
    const uint64_t was = launch(api, one, a.b, c.rows, 1u, 1u);
    b.b.launch.tensors = {ten(b.in, Dt::BF16, {c.width, c.rows}), ten(b.codes, Dt::U8, {c.width, c.rows}), ten(b.scales, Dt::F32, {c.rows})};
    b.b.launch.srfs    = {};
    const uint64_t now = launch(api, plain, b.b, c.rows, 1u, 1u);
    size_t         first = 0u;
    const size_t   bad   = simab::diff_bytes(a.b, b.b, &first);
    const bool     ran   = simab::written_bytes(b.b) > 0u && simab::clean(a.b) && simab::clean(b.b);
    std::printf("case whole_%ux%u.%u %llu %llu cycles, %zu bytes differ %s\n", c.width, c.rows, c.kind, (unsigned long long)was,
                (unsigned long long)now, bad, bad == 0u && ran ? "EQUAL" : "DIFF");
    return bad == 0u && ran;
}

// The cases of part 0, 1 or 2 (a kind of values each), 3 (one row, as a single chat has it) or 4 (more rows than cores).
std::vector<Case> cases_of(uint32_t part) {
    if (part == 3u) return {{19968u, 1u, 1024u, 0u, 0u}};
    if (part == 4u) return {{19968u, 26u, 1024u, 0u, 1u}};
    std::vector<Case> v{{19968u, 2u, 1024u, 0u, 0u}, {4992u, 3u, 1024u, 0u, 0u}, {1024u, 4u, 256u, 0u, 0u}, {128u, 2u, 256u, 0u, 0u},
                        {6656u, 2u, 512u, 2u, 0u}, {4096u, 3u, 256u, 2u, 0u}, {896u, 2u, 512u, 2u, 0u}};
    for (Case& c : v) c.kind = part;
    return v;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 6) return 2;
    tsim::Api api;
    api.load(argv[1]);
    const auto one = tsim::elf_text(argv[2]), cut = tsim::elf_text(argv[3]), plain = tsim::elf_text(argv[4]);
    bool       ok  = true;
    for (const Case& c : cases_of(static_cast<uint32_t>(std::stoul(argv[5])))) {
        ok = run(api, one, cut, c) && ok;
        if (c.form == 2u) ok = run_plain(api, one, plain, c) && ok;
    }
    return ok ? 0 : 1;
}
