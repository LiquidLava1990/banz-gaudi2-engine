// Bit-exact simulator test of the two stream kernels of the common folder against the one vector kernels they replace:
// the gated mean of four streams and the stream add with its RMS norm. Both run on the same inputs in the vendor TPC
// functional simulator, box by box, and every byte of the output tensors is compared, guards included.
// CASES=<text> runs only the cases with that text in the name.
// usage: test_stream_mix <libtpcsim.so> <reference.o> <candidate.o> gated_mean|add_norm   (exit 0: all equal)
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <random>
#include <string>

#include "tpcsim.hpp"

namespace {
using tsim::Dt;
constexpr uint32_t kAll = 65536;  // every BF16 value

uint32_t bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
uint16_t to_bf16(double v) {
    const uint32_t u = bits(float(v));
    return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
float from_bf16(uint16_t h) { const uint32_t u = uint32_t(h) << 16; float f; std::memcpy(&f, &u, 4); return f; }

struct Case {
    std::string name;
    uint32_t width, rows;
    std::array<int, 5> box;
    std::function<uint16_t(size_t tensor, uint32_t row, uint32_t col, std::mt19937&)> value;
    uint32_t seed = 1;
};

struct Bench {
    tsim::Memory mem;
    tsim::Launch launch;
    std::vector<int> outs;
};

int add(Bench& b, const Case& c, size_t tensor, uint32_t width, uint32_t rows, bool out, std::mt19937& gen) {
    tsim::Tensor t;
    t.dt = Dt::BF16;
    t.rank = 2;
    t.size[0] = width, t.size[1] = rows;
    t.region = b.mem.add(std::max<size_t>(size_t(width) * rows * 2, 256), out, 0x5A);
    auto* p = reinterpret_cast<uint16_t*>(b.mem.regions[size_t(t.region)].data());
    if (tensor != SIZE_MAX)
        for (uint32_t r = 0; r < rows; ++r)
            for (uint32_t k = 0; k < width; ++k) p[size_t(r) * width + k] = c.value(tensor, r, k, gen);
    b.launch.tensors.push_back(t);
    if (out) b.outs.push_back(t.region);
    return t.region;
}

void build_gated_mean(Bench& b, const Case& c) {
    std::mt19937 gen(c.seed);
    add(b, c, 0, 4 * c.width, c.rows, false, gen);
    add(b, c, 1, 4 * c.width, c.rows, false, gen);
    add(b, c, SIZE_MAX, 16, 1, false, gen);
    add(b, c, SIZE_MAX, c.width, c.rows, true, gen);
    b.launch.srfs = {1, c.width, bits(0.25f)};
    b.launch.grid = {c.width / 128, c.rows, 1, 1, 1};
}

void build_add_norm(Bench& b, const Case& c) {
    std::mt19937 gen(c.seed);
    add(b, c, 0, 4 * c.width, c.rows, true, gen);
    add(b, c, 1, c.width, c.rows, false, gen);
    add(b, c, 2, 4, c.rows, false, gen);
    add(b, c, 3, 4 * c.width, 1, false, gen);
    b.launch.tensors.push_back(b.launch.tensors[0]);  // the runner writes the streams in place
    add(b, c, SIZE_MAX, 4 * c.width, c.rows, true, gen);
    b.launch.srfs = {c.width, bits(0.25f), bits(1e-6f), bits(1.0f)};
    b.launch.grid = {4, c.rows, 1, 1, 1};
}

uint64_t run(const tsim::Api& api, Bench& b, const std::vector<uint8_t>& text, const std::array<int, 5>& box) {
    uint64_t most = 0;
    b.mem.text = &text;
    for (uint32_t r = 0; r < b.launch.grid[1]; r += uint32_t(box[1])) {
        for (uint32_t x = 0; x < b.launch.grid[0]; x += uint32_t(box[0])) {
            const std::array<int, 5> off{int(x), int(r), 0, 0, 0};
            const std::array<int, 5> size{std::min(box[0], int(b.launch.grid[0] - x)), std::min(box[1], int(b.launch.grid[1] - r)), 1, 1, 1};
            most = std::max(most, tsim::run_box(api, b.mem, text, b.launch, off, size, nullptr));
        }
    }
    b.mem.text = nullptr;
    return most;
}

bool clean(const Bench& b) {
    bool ok = b.mem.violations.empty();
    for (const auto& r : b.mem.regions) ok = ok && r.guards_ok();
    return ok;
}

// Values that differ as BF16; NaNs of any payload count as equal, and are counted.
size_t differing(const Bench& a, const Bench& b, size_t* first, size_t* nans) {
    size_t n = 0;
    for (size_t o = 0; o < a.outs.size(); ++o) {
        const auto& ra = a.mem.regions[size_t(a.outs[o])];
        const auto& rb = b.mem.regions[size_t(b.outs[o])];
        const auto* pa = reinterpret_cast<const uint16_t*>(ra.data());
        const auto* pb = reinterpret_cast<const uint16_t*>(rb.data());
        for (size_t i = 0; i < ra.bytes / 2; ++i) {
            const bool both_nan = std::isnan(from_bf16(pa[i])) && std::isnan(from_bf16(pb[i]));
            *nans += both_nan ? 1 : 0;
            if (pa[i] == pb[i] || both_nan) continue;
            if (n++ == 0) *first = i, std::printf("  output %zu value %zu: %04x %04x\n", o, i, pa[i], pb[i]);
        }
    }
    return n;
}

double sigmoid(double x) { return x >= 0 ? 1.0 / (1.0 + std::exp(-x)) : std::exp(x) / (1.0 + std::exp(x)); }

// Every BF16 value through the sigmoid of stream `s`. The other streams have a gate of 1 and take away the sigmoid's
// leading digits in two steps, so the output shows its last FP32 bits.
Case every_value(uint32_t s) {
    return {"every_value_stream" + std::to_string(s), 2048, kAll / 2048, {16, 8, 1, 1, 1},
            [s](size_t tensor, uint32_t row, uint32_t col, std::mt19937&) -> uint16_t {
                const uint32_t stream = col / 2048;
                const uint16_t x = uint16_t(row * 2048 + col % 2048);
                if (tensor == 0) return stream == s ? x : to_bf16(100.0);
                if (stream == s) return to_bf16(1.0);
                const double g = std::isnan(from_bf16(x)) ? 0.0 : sigmoid(from_bf16(x));
                const uint16_t lead = to_bf16(-g);
                const uint32_t place = (stream + 4 - s) % 4;
                return place == 1 ? lead : (place == 2 ? to_bf16(-(g + from_bf16(lead))) : uint16_t(0));
            }};
}

Case random_values(const char* name, uint32_t width, uint32_t rows, std::array<int, 5> box, uint32_t seed, double scale) {
    return {name, width, rows, box,
            [scale](size_t, uint32_t row, uint32_t col, std::mt19937& gen) -> uint16_t {
                std::normal_distribution<double> nd(0.0, 1.0);
                const double v = nd(gen) * scale;
                return (row % 5 == 4 && col % 97 == 0) ? uint16_t((col & 1) << 15) : to_bf16(v);
            },
            seed};
}

std::vector<Case> cases(bool gated_mean) {
    std::vector<Case> cs;
    if (gated_mean)
        for (uint32_t s = 0; s < 4; ++s) cs.push_back(every_value(s));
    cs.push_back(random_values("random_seed11", 2048, 45, {gated_mean ? 16 : 4, 11, 1, 1, 1}, 11, 1.0));
    cs.push_back(random_values("random_seed12_large", 2048, 45, {gated_mean ? 16 : 4, 45, 1, 1, 1}, 12, 30.0));
    cs.push_back(random_values("random_seed13_small", 2048, 7, {gated_mean ? 16 : 4, 7, 1, 1, 1}, 13, 1e-3));
    cs.push_back(random_values("one_index_boxes", 2048, 3, {1, 1, 1, 1, 1}, 14, 2.0));
    cs.push_back(random_values("half_width", 1024, 9, {gated_mean ? 8 : 4, 2, 1, 1, 1}, 15, 2.0));
    cs.push_back(random_values("one_tile", 128, 9, {gated_mean ? 1 : 4, 9, 1, 1, 1}, 16, 2.0));
    return cs;
}

bool compare(const tsim::Api& api, const Case& c, bool gated_mean, const std::vector<uint8_t>& ref, const std::vector<uint8_t>& cand) {
    Bench a, b;
    (gated_mean ? build_gated_mean : build_add_norm)(a, c);
    (gated_mean ? build_gated_mean : build_add_norm)(b, c);
    const uint64_t na = run(api, a, ref, c.box), nb = run(api, b, cand, c.box);
    size_t first = 0, nans = 0;
    const size_t n = differing(a, b, &first, &nans);
    const bool ok = n == 0 && clean(a) && clean(b);
    std::printf("%-22s %s differing %zu first %zu NaN %zu clean %d%d bundles a box %llu -> %llu\n", c.name.c_str(),
                ok ? "EQUAL" : "DIFFERENT", n, first, nans, int(clean(a)), int(clean(b)), (unsigned long long)na, (unsigned long long)nb);
    return ok;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc != 5) {
        std::fprintf(stderr, "usage: test_stream_mix <libtpcsim.so> <reference.o> <candidate.o> gated_mean|add_norm\n");
        return 2;
    }
    tsim::Api api;
    api.load(argv[1]);
    const auto ref = tsim::elf_text(argv[2]), cand = tsim::elf_text(argv[3]);
    const bool gated_mean = std::string(argv[4]) == "gated_mean";
    int bad = 0;
    const char* only = std::getenv("CASES");
    for (const Case& c : cases(gated_mean))
        if (only == nullptr || c.name.find(only) != std::string::npos) bad += compare(api, c, gated_mean, ref, cand) ? 0 : 1;
    std::printf("%s: %s\n", argv[4], bad == 0 ? "all cases equal" : "NOT EQUAL");
    return bad == 0 ? 0 : 1;
}
