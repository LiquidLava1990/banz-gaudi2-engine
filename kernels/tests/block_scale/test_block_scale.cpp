// Runs banz_block_scale_bf16 in the TPC simulator on random FP32 products and scales and holds every result bit.
//
// usage: test_block_scale <libtpcsim.so> <kernel.o>      a line a case: case <name> <cycles> EQUAL or DIFF
#include <cmath>
#include <random>

#include "../sim_ab.hpp"

namespace {

using simab::ten;
using tsim::Dt;

struct Case {
    uint32_t outputs, rows, box_blocks, box_rows;
    bool     fp32;
};

template <typename T>
size_t differing(const simab::Bench& b, int region, const std::vector<T>& want) {
    const T* got = reinterpret_cast<const T*>(b.mem.regions[size_t(region)].data());
    size_t   n   = 0u;
    for (size_t i = 0u; i < want.size(); ++i) n += std::memcmp(got + i, &want[i], sizeof(T)) != 0 ? 1u : 0u;
    return n;
}

bool run(const tsim::Api& api, const std::vector<uint8_t>& text, const Case& c) {
    std::mt19937                    rng(c.outputs * 31u + c.rows);
    std::normal_distribution<float> value(0.0f, 4096.0f), logs(-6.0f, 2.0f);
    std::vector<float>              in(size_t(c.outputs) * c.rows), ws(c.outputs / 128u), rs(c.rows), want(in.size());
    std::vector<uint16_t>           want16(in.size());
    for (float& x : in) x = value(rng);
    for (float& s : ws) s = std::exp(logs(rng));
    for (float& s : rs) s = std::exp(logs(rng));
    for (size_t i = 0u; i < in.size(); ++i) {
        const float s = ws[i % c.outputs / 128u] * rs[i / c.outputs];
        want[i]       = in[i] * s;
        want16[i]     = simab::to_bf16(want[i]);
    }
    simab::Bench b;
    const int    x = simab::add_vec(b, in, false), w = simab::add_vec(b, ws, false), r = simab::add_vec(b, rs, false);
    const int    out = simab::add_out(b, in.size() * (c.fp32 ? 4u : 2u));
    b.launch.tensors = {ten(x, Dt::F32, {c.outputs, c.rows}), ten(w, Dt::F32, {c.outputs / 128u}), ten(r, Dt::F32, {c.rows}),
                        ten(out, c.fp32 ? Dt::F32 : Dt::BF16, {c.outputs, c.rows})};
    b.launch.srfs    = {c.fp32 ? 1u : 0u};
    b.mem.text       = &text;
    uint64_t cycles  = 0u;
    for (uint32_t m = 0u; m < c.rows; m += c.box_rows)
        for (uint32_t n = 0u; n < c.outputs / 128u; n += c.box_blocks)
            cycles += tsim::run_box(api, b.mem, text, b.launch, {int(n), int(m), 0, 0, 0},
                                    {int(c.box_blocks), int(c.box_rows), 1, 1, 1}, nullptr);
    b.mem.text = nullptr;
    const size_t bad = c.fp32 ? differing(b, out, want) : differing(b, out, want16);
    std::printf("case %ux%u.%s %llu cycles, %zu values differ %s\n", c.outputs, c.rows, c.fp32 ? "f32" : "bf16",
                (unsigned long long)cycles, bad, bad == 0u ? "EQUAL" : "DIFF");
    return simab::clean(b) && bad == 0u;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    tsim::Api api;
    api.load(argv[1]);
    const auto text = tsim::elf_text(argv[2]);
    bool       ok   = true;
    // The last boxes of 1024 x 5 and 896 x 7 reach past the rows and the outputs.
    for (const Case& c : {Case{128u, 1u, 1u, 1u, false}, {1024u, 5u, 4u, 2u, false}, {896u, 7u, 4u, 4u, false},
                          {6656u, 32u, 13u, 8u, false}, {4096u, 16u, 32u, 1u, false}, {1024u, 5u, 4u, 2u, true},
                          {6656u, 8u, 52u, 1u, true}}) {
        ok = run(api, text, c) && ok;
    }
    return ok ? 0 : 1;
}
