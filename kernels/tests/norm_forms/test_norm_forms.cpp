// The norm and gate forms of a dense gated model on their kernels, in the simulator, against a plain FP64 reference:
//   unit      rms_norm_bf16, 128 wide head rows, a vector of ones, offset 0:  y = x / sqrt(mean(x^2) + eps)
//   embed     the same over whole token rows
//   post      rms_norm_bf16, offset 1, eps 1e-8:                              y = x / sqrt(mean(x^2) + eps) * (1 + w)
//   pre_add   residual_add_rms_norm_bf16, offset 1:                           s = r + x, y = rms(s) * (1 + w)
//   final_add the same kernel with offset 0:                                  y = rms(s) * w
//   gate      sigmoid_mul_bf16, gate_mode 0:                                  y = a * sigmoid(g)
// Row 1 is tiny (about 1e-4), so a wrong eps shows; row 2 is all zeros and must stay zero. Every value may be one BF16
// step off. `fault` plants the mix up each form invites (offset 0 for 1 and back, eps 1e-5 for 1e-8, the plain gate).
//
// usage: test_norm_forms <libtpcsim.so> <folder of the .o files> <case> <seed> [fault]   (no arguments: list the cases)
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <random>

#include "../sim_ab.hpp"

namespace {

using Row = std::vector<uint16_t>;

struct Case {
    const char* name;
    const char* kernel;
    uint32_t    width, rows;
    float       eps, offset;
    bool        add, weight, gate;
};

const Case kCases[] = {{"unit", "rms_norm_bf16", 128u, 34u, 1e-5f, 0.0f, false, false, false},
                       {"embed", "rms_norm_bf16", 6656u, 4u, 1e-5f, 0.0f, false, false, false},
                       {"post", "rms_norm_bf16", 6656u, 4u, 1e-8f, 1.0f, false, true, false},
                       {"pre_add", "residual_add_rms_norm_bf16", 6656u, 4u, 1e-5f, 1.0f, true, true, false},
                       {"final_add", "residual_add_rms_norm_bf16", 6656u, 4u, 1e-5f, 0.0f, true, true, false},
                       {"gate", "sigmoid_mul_bf16", 4096u, 4u, 0.0f, 0.0f, false, false, true}};

float from_bf16(uint16_t b) {
    const uint32_t u = uint32_t(b) << 16;
    float          f;
    std::memcpy(&f, &u, 4);
    return f;
}

Row random_rows(std::mt19937& g, const Case& c, float sd) {
    Row v(size_t(c.width) * c.rows);
    for (size_t i = 0; i < v.size(); ++i) {
        const size_t row = i / c.width;
        const float  k   = row == 1u ? 1e-4f : (row == 2u ? 0.0f : 1.0f);
        v[i]             = simab::to_bf16(k * std::normal_distribution<float>(0.0f, sd)(g));
    }
    return v;
}

struct Inputs {
    Row x, other, weight;  // other: the residual, or the gate
};

Inputs make_inputs(const Case& c, uint32_t seed) {
    std::mt19937 g(977u + seed * 7919u + c.width + c.rows * 31u);
    Inputs       in;
    in.x     = random_rows(g, c, 2.0f);
    in.other = random_rows(g, c, c.gate ? 3.0f : 1.5f);
    in.weight.assign(c.width, simab::to_bf16(1.0f));
    if (c.weight) {
        for (auto& w : in.weight) w = simab::to_bf16(std::normal_distribution<float>(c.offset == 0.0f ? 1.0f : 0.0f, 0.2f)(g));
    }
    return in;
}

// The formula itself, in FP64; the add is rounded to BF16 first, as the stream it is stored in.
Row reference(const Case& c, const Inputs& in, Row& stream) {
    Row y(in.x.size());
    stream = in.x;
    for (size_t r = 0; r < c.rows; ++r) {
        double sum = 0.0;
        for (size_t i = r * c.width; i < (r + 1u) * c.width; ++i) {
            if (c.add) stream[i] = simab::to_bf16(from_bf16(in.x[i]) + from_bf16(in.other[i]));
            sum += double(from_bf16(stream[i])) * from_bf16(stream[i]);
        }
        const double inv = 1.0 / std::sqrt(sum / c.width + double(c.eps));
        for (size_t i = 0; i < c.width; ++i) {
            const size_t at = r * c.width + i;
            const double v  = from_bf16(stream[at]);
            const double k  = c.gate ? 1.0 / (1.0 + std::exp(-double(from_bf16(in.other[at]))))
                                     : inv * (double(from_bf16(in.weight[i])) + c.offset);
            y[at] = simab::to_bf16(float(v * k));
        }
    }
    return y;
}

struct Launch {
    simab::Bench b;
    int          out = 0, stream = -1;
};

void build(const Case& c, const Inputs& in, bool fault, Launch& l) {
    using tsim::Dt;
    const auto rows = [&](int r) { return simab::ten(r, Dt::BF16, {c.width, c.rows}); };
    const int  x    = simab::add_vec(l.b, in.x, false);
    const int  o    = simab::add_vec(l.b, in.other, c.add);
    const int  w    = simab::add_vec(l.b, in.weight, false);
    l.out           = simab::add_out(l.b, in.x.size() * 2u);
    if (c.gate) {
        l.b.launch.tensors = {rows(fault ? o : x), rows(fault ? x : o), rows(l.out)};
        l.b.launch.srfs    = {0u, 0u};
        l.b.launch.grid    = {(c.width + 127u) / 128u, c.rows, 1u, 1u, 1u};
        return;
    }
    l.stream           = c.add ? o : -1;  // the sum is kept in place
    const auto weight  = simab::ten(w, Dt::BF16, {c.width});
    const auto bits    = [](float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; };
    const float eps    = fault && c.eps < 1e-6f ? 1e-5f : (fault && !c.weight ? 1e-8f : c.eps);
    const float offset = fault && c.add ? 1.0f - c.offset : c.offset;
    if (c.add) l.b.launch.tensors = {rows(x), rows(o), weight, rows(o), rows(l.out)};
    else       l.b.launch.tensors = {rows(x), weight, rows(l.out)};
    l.b.launch.srfs = {bits(eps), bits(offset)};
    l.b.launch.grid = {c.rows, 1u, 1u, 1u, 1u};
}

// Values more than one BF16 step from the reference.
size_t wrong(const simab::Bench& b, int region, const Row& want) {
    const auto* got = reinterpret_cast<const uint16_t*>(b.mem.regions[size_t(region)].data());
    size_t      n   = 0;
    for (size_t i = 0; i < want.size(); ++i) {
        const int g = got[i] & 0x7fff, w = want[i] & 0x7fff;
        const bool sign = (got[i] ^ want[i]) >> 15 != 0;
        n += std::abs(g - w) > 1 || (sign && g + w > 1) ? 1u : 0u;
    }
    return n;
}

bool run_case(const tsim::Api& api, const std::string& dir, const Case& c, uint32_t seed, bool fault) {
    const auto   text = tsim::elf_text(dir + "/" + c.kernel + ".o");
    const Inputs in   = make_inputs(c, seed);
    Row          stream;
    const Row    want = reference(c, in, stream);
    Launch       l;
    build(c, in, fault, l);
    l.b.mem.text = &text;
    const auto& grid = l.b.launch.grid;
    tsim::run_box(api, l.b.mem, text, l.b.launch, {0, 0, 0, 0, 0}, {int(grid[0]), int(grid[1]), 1, 1, 1}, nullptr);
    l.b.mem.text = nullptr;
    const size_t bad = wrong(l.b, l.out, want) + (l.stream >= 0 ? wrong(l.b, l.stream, stream) : 0u);
    const bool   ok  = bad == 0u && simab::clean(l.b) && simab::written_bytes(l.b) > 0u;
    std::printf("case %s seed %u values %zu wrong %zu %s\n", c.name, seed, want.size(), bad, ok ? "EQUAL" : "DIFF");
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 1) {
        for (const Case& c : kCases) std::printf("%s\n", c.name);
        return 0;
    }
    if (argc < 5) return 2;
    tsim::Api api;
    api.load(argv[1]);
    for (const Case& c : kCases) {
        if (std::strcmp(c.name, argv[3]) == 0) {
            return run_case(api, argv[2], c, uint32_t(std::atoi(argv[4])), argc > 5) ? 0 : 1;
        }
    }
    return 2;
}
