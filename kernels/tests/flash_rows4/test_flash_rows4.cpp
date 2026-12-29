// Vendor simulator test of the Qwen4 prompt attention kernel, its softmax (row by row or four rows at a time) and its
// question staging; its merge is the core's (kernels/tests/attn_merge_q4). Kernel A is the live kernel, kernel B the new one, on the
// same tensors, scalars and boxes. Every byte of every output must match. No card.
// usage: test_flash_rows4 <libtpcsim.so> <A.o> <B.o> [max bundles ratio] [seed]
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <limits>
#include <random>

#include "tpcsim.hpp"

namespace {

constexpr uint32_t kRows = 1024, kBox = 43, kDim = 256;
constexpr int32_t kUnmasked = 1 << 13, kCausal = 1 << 6;
constexpr float kLog2e = 1.4426950408889634f;

struct Case { const char* name; int mode; int32_t flags; uint32_t keys; uint32_t first_row; float gain; int odd_rows; bool must_gain; };
struct Bench { tsim::Memory mem; tsim::Launch l; std::vector<int> outs; };
struct Run { std::vector<std::vector<uint8_t>> out; uint64_t bundles = 0; bool clean = true; };

uint32_t bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }

int add_f32(tsim::Memory& m, size_t n, bool writable, const std::function<float(size_t)>& value) {
    const int r = m.add(n * 4, writable, 0);
    auto* p = reinterpret_cast<float*>(m.regions[size_t(r)].data());
    for (size_t i = 0; i < n; ++i) p[i] = value(i);
    return r;
}
tsim::Tensor ten(int region, tsim::Dt dt, std::initializer_list<uint32_t> dims) {
    tsim::Tensor t;
    t.region = region; t.dt = dt; t.rank = uint32_t(dims.size());
    std::copy(dims.begin(), dims.end(), t.size.begin());
    return t;
}
std::vector<uint32_t> srfs(const Case& c) {
    const int32_t q_offset = c.flags & kUnmasked ? 40960 : 0;
    return {uint32_t(c.mode), uint32_t(c.flags), bits(c.mode == 2 ? 0.0625f * kLog2e : 0.f), c.keys,
            8u, 0u, 0u, 4096u, uint32_t(q_offset) + 4096u, uint32_t(q_offset), 0u, 0u, bits(0.f)};
}

void build_softmax(const Case& c, Bench& b, std::mt19937& g) {
    std::normal_distribution<float> d(0.f, c.gain);
    const int s = add_f32(b.mem, size_t(c.keys) * kRows, false, [&](size_t i) {
        const size_t row = i / c.keys;
        if (c.odd_rows && row % 7 == 3) return row % 2 ? 5.f : -1.0e33f;                        // flat row, far below the clamp
        if (c.odd_rows && row % 97 == 11 && i % c.keys == 77) return std::numeric_limits<float>::quiet_NaN();
        return d(g) * 16.f;
    });
    const int p = b.mem.add(size_t(c.keys) * kRows * 2, true, 0xEE), ml = b.mem.add(size_t(4) * kRows * 4, true, 0xEE);
    const auto none = ten(add_f32(b.mem, 256, false, [](size_t) { return 1.f; }), tsim::Dt::F32, {256, 1});
    b.outs = {p, ml};
    b.l.tensors = {ten(s, tsim::Dt::F32, {c.keys, kRows}), none, none, ten(p, tsim::Dt::BF16, {c.keys, kRows}),
                   ten(ml, tsim::Dt::F32, {4, kRows}), none, none, none};
}

// Question rows (mode 0) laid out for the tiles. The 4 bit keys and values (mode 1) are not here: the simulator does not
// model the unpacking load they are read with.
void build_questions(Bench& b, std::mt19937& g) {
    constexpr uint32_t kHeads = 16u, kToks = 2048u;
    const size_t n = size_t(kDim) * kHeads * kToks;
    const int src = b.mem.add(n * 2, false, 0), out = b.mem.add(size_t(kDim) * kRows * 2, true, 0xEE);
    auto* p = b.mem.regions[size_t(src)].data();
    std::normal_distribution<float> d(0.f, 1.f);
    for (size_t i = 0; i < n; ++i) {
        const uint16_t v = uint16_t(bits(d(g)) >> 16);
        std::memcpy(p + 2 * i, &v, 2);
    }
    const auto none = ten(add_f32(b.mem, 256, false, [](size_t) { return 1.f; }), tsim::Dt::F32, {256, 1});
    b.outs = {out};
    b.l.tensors = {ten(src, tsim::Dt::BF16, {kDim, kHeads, kToks}), ten(out, tsim::Dt::BF16, {kDim, kRows}),
                   none, none, none, none, none, none};
}

Run run(const tsim::Api& api, const char* elf, const Case& c, uint32_t rows, uint32_t seed) {
    Bench b;
    std::mt19937 g(11u + c.keys + c.first_row + 7919u * seed);
    if (c.mode == 2) build_softmax(c, b, g); else build_questions(b, g);
    b.l.srfs = srfs(c);
    b.l.grid = {kRows, 1, 1, 1, 1};
    const auto text = tsim::elf_text(elf);
    b.mem.text = &text;
    Run r;
    std::vector<uint32_t> raw;
    r.bundles = tsim::run_box(api, b.mem, text, b.l, {int(c.first_row), 0, 0, 0, 0}, {int(rows), 1, 1, 1, 1}, &raw);
    b.mem.text = nullptr;
    r.clean = b.mem.violations.empty();
    for (const auto& s : b.mem.violations) std::printf("    %s\n", s.c_str());
    for (const auto& x : b.mem.regions) r.clean = r.clean && x.guards_ok();
    for (int o : b.outs) {
        auto& reg = b.mem.regions[size_t(o)];
        r.out.emplace_back(reg.data(), reg.data() + reg.bytes);
    }
    return r;
}

void show_first_difference(const Run& a, const Run& b) {
    for (size_t o = 0; o < a.out.size(); ++o) for (size_t i = 0; i + 4 <= a.out[o].size(); i += 4) {
        uint32_t x, y;
        std::memcpy(&x, &a.out[o][i], 4);
        std::memcpy(&y, &b.out[o][i], 4);
        if (x == y) continue;
        std::printf("    output %zu, word %zu: live %08x new %08x\n", o, i / 4, x, y);
        return;
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) return 2;
    tsim::Api api;
    api.load(argv[1]);
    const double need = argc > 4 ? std::atof(argv[4]) : 0.0;
    const uint32_t seed = argc > 5 ? uint32_t(std::atoi(argv[5])) : 0u;
    const int32_t sm = kCausal | kUnmasked;
    const Case cases[] = {{"softmax 2048 keys", 2, sm, 2048, 43, 1.f, 0, true},     {"softmax 4096 keys", 2, sm, 4096, 0, 3.f, 0, false},
                          {"softmax 1024 keys", 2, sm, 1024, 86, 8.f, 0, true},     {"softmax 256 keys", 2, sm, 256, 43, 1.f, 0, true},
                          {"softmax odd rows", 2, sm, 2048, 129, 2.f, 1, false},    {"softmax 128 keys", 2, sm, 128, 43, 1.f, 0, false},
                          {"softmax causal edge", 2, kCausal, 2048, 43, 1.f, 0, false},
                          {"stage questions", 0, 0, 0, 43, 1.f, 0, false}};
    int bad = 0;
    for (const Case& c : cases) for (uint32_t rows : {kBox, 42u, 3u}) {
        const Run a = run(api, argv[2], c, rows, seed), b = run(api, argv[3], c, rows, seed);
        const bool same = a.clean && b.clean && a.out == b.out;
        if (a.out != b.out) show_first_difference(a, b);
        const double ratio = double(b.bundles) / double(a.bundles);
        const bool fast = need <= 0.0 || !c.must_gain || rows < 42u || ratio <= need;
        bad += same && fast ? 0 : 1;
        std::printf("%-22s rows %2u  live %7llu  new %7llu bundles  %.2f  %s%s\n", c.name, rows, (unsigned long long)a.bundles,
                    (unsigned long long)b.bundles, ratio, same ? "same bytes" : "DIFFERENT", fast ? "" : "  TOO SLOW");
    }
    std::printf(bad ? "test_flash_rows4: %d failure(s)\n" : "test_flash_rows4: all passed\n", bad);
    return bad ? 1 : 0;
}
