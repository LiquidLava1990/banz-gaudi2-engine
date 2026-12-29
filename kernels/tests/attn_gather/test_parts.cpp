// Checks the parts of the block form (block_parts.c) in the vendor TPC simulator: transpose, Q layout, logits.
// usage: test_parts <libtpcsim.so> <block_parts.o>
#include <cmath>
#include <random>

#include "tpcsim.hpp"

namespace {
uint16_t bf16_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return uint16_t(u >> 16);
}
float bf16_value(uint16_t v) {
    const uint32_t u = uint32_t(v) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
int nibble(uint8_t raw, bool high) {
    const int n = high ? raw >> 4 : raw & 15;
    return n < 8 ? n : n - 16;
}

struct Parts {
    tsim::Memory mem;
    tsim::Launch launch;
    int out = 0;
};

Parts run(const tsim::Api& api, const std::vector<uint8_t>& text, uint32_t part) {
    using tsim::Dt;
    Parts p;
    std::mt19937 g(5);
    const int q = p.mem.add(256 * 8 * 2, false, 0), k = p.mem.add(128 * 128, false, 0);
    for (int i = 0; i < 256 * 8; ++i) reinterpret_cast<uint16_t*>(p.mem.regions[size_t(q)].data())[i] = bf16_bits(float(int(g() % 255) - 127));
    for (int i = 0; i < 128 * 128; ++i) p.mem.regions[size_t(k)].data()[i] = uint8_t(g());
    p.out = p.mem.add(128 * 64 * 4, true, 0);
    const auto ten = [](int region, Dt dt, std::initializer_list<uint32_t> dims) {
        tsim::Tensor t;
        t.region = region, t.dt = dt, t.rank = uint32_t(dims.size());
        size_t i = 0;
        for (uint32_t d : dims) t.size[i++] = d;
        return t;
    };
    p.launch.tensors = {ten(q, Dt::BF16, {256, 8, 1}), ten(k, Dt::U8, {128, 1, 128}), ten(p.out, Dt::F32, {64, 128})};
    p.launch.srfs = {part};
    p.launch.grid = {1, 1, 1, 1, 1};
    p.mem.text = &text;
    tsim::run_box(api, p.mem, text, p.launch, {0, 0, 0, 0, 0}, {1, 1, 1, 1, 1}, nullptr);
    p.mem.text = nullptr;
    return p;
}

int check_transpose(const Parts& p) {
    const uint8_t* k = p.mem.regions[1].data();
    const uint8_t* got = p.mem.regions[size_t(p.out)].data();
    int bad = 0;
    for (int t = 0; t < 64; ++t)
        for (int lane = 0; lane < 256; ++lane) {
            const uint8_t want = k[(lane >> 1) * 128 + 2 * t + (lane & 1)], have = got[t * 256 + lane];
            if (want == have) continue;
            if (bad < 6) std::printf("  vector %d lane %d: want %d got %d\n", t, lane, want, have);
            ++bad;
        }
    return bad;
}

int check_q(const Parts& p) {
    const uint16_t* q = reinterpret_cast<const uint16_t*>(p.mem.regions[0].data());
    const uint16_t* got = reinterpret_cast<const uint16_t*>(p.mem.regions[size_t(p.out)].data());
    int bad = 0;
    for (int v = 0; v < 128; ++v)
        for (int lane = 0; lane < 128; ++lane) {
            const int d = (v % 16) * 16 + lane % 16;
            if (q[(v / 16) * 256 + d] != got[v * 128 + lane] && bad++ < 6) std::printf("  q vector %d lane %d wrong\n", v, lane);
        }
    return bad;
}

int check_logits(const Parts& p) {
    const uint16_t* q = reinterpret_cast<const uint16_t*>(p.mem.regions[0].data());
    const uint8_t* k = p.mem.regions[1].data();
    const float* got = reinterpret_cast<const float*>(p.mem.regions[size_t(p.out)].data());
    int bad = 0;
    for (int h = 0; h < 8; ++h)
        for (int s = 0; s < 128; ++s) {
            double want = 0;
            for (int d = 0; d < 256; ++d) want += double(bf16_value(q[h * 256 + d])) * nibble(k[s * 128 + d % 128], d >= 128);
            const float have = got[(h * 2 + (s & 1)) * 64 + (s >> 1)];
            if (std::fabs(want - have) > 0.5 && bad++ < 6) std::printf("  head %d slot %d: want %.1f got %.1f\n", h, s, want, have);
        }
    return bad;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    tsim::Api api;
    api.load(argv[1]);
    const auto text = tsim::elf_text(argv[2]);
    const int bad[3] = {check_transpose(run(api, text, 0)), check_q(run(api, text, 1)), check_logits(run(api, text, 2))};
    std::printf("transpose %d wrong, q layout %d wrong, logits %d wrong: %s\n", bad[0], bad[1], bad[2],
                bad[0] + bad[1] + bad[2] == 0 ? "PASS" : "FAIL");
    return bad[0] + bad[1] + bad[2] == 0 ? 0 : 1;
}
