// Bit equal simulator test of the CompactMoE unpack BANZ_DSV41_CM_UNPACK_CCV loads: the scaled-LUT unpack with the
// vector c_code path (banz_dsv4_mxfp4_unpack_sram_f8_slut_ccv, B) against the live scaled-LUT unpack
// (banz_dsv4_mxfp4_unpack_sram_f8_slut, A), same ABI, in the vendor TPC functional simulator with the engine's launch
// geometry (grid {K/256, cols}, 24 boxes along the columns). Every byte of every writable region, guards included,
// must be equal and no access may leave its region.
//   codes cases: every c_code 0..255 meets every raw scale byte 0..255 and every FP4 nibble 0..15 (both nibble
//   places of a byte), in single, dual and pair launches at both weight shapes.
//   edge cases: 1, 53 and 77 columns, the 0x101 / 0x103 mode bits, the linear mode, the 512 and 576 K fallbacks,
//   full width, and random data weighted to the edges (c_code 254, 255 and 0 to 12, raw 255 and raw above c_code).
// usage: test_ccv_slut <libtpcsim.so> <A.o> <B.o> [case]   (no case: list the case names, one a line)
#include <cstdlib>
#include <random>

#include "tpcsim.hpp"

namespace {

enum class Fill { kCodes, kRandom };

struct Case {
    std::string name;
    uint32_t    k    = 0u, n = 0u;  // K and columns per weight set
    uint32_t    mode = 1u;          // 1 / 0x101 single, 3 / 0x103 dual or pair, 2 linear
    Fill        fill = Fill::kCodes;
    uint32_t    seed = 1u;
};

std::vector<Case> all_cases() {
    return {
        {"codes_w13_single", 5120u, 512u, 1u, Fill::kCodes, 1u},
        {"codes_w13_dual", 5120u, 512u, 3u, Fill::kCodes, 2u},
        {"codes_w13_dual_0x103", 5120u, 512u, 0x103u, Fill::kCodes, 3u},
        {"codes_w2_single_0x101", 2304u, 1024u, 0x101u, Fill::kCodes, 4u},
        {"codes_w2_pair", 2304u, 1024u, 3u, Fill::kCodes, 5u},
        {"edge_w13_single_n77", 5120u, 77u, 1u, Fill::kRandom, 13u},
        {"edge_w13_pair_n480", 5120u, 480u, 3u, Fill::kRandom, 14u},
        {"edge_w2_single_0x101_n53", 2304u, 53u, 0x101u, Fill::kRandom, 22u},
        {"edge_w2_dual_n1", 2304u, 1u, 3u, Fill::kRandom, 23u},
        {"edge_w13_dual_full_n2304", 5120u, 2304u, 3u, Fill::kRandom, 31u},
        {"edge_w2_pair_full_n5120", 2304u, 5120u, 3u, Fill::kRandom, 32u},
        {"edge_linear_k5120", 5120u, 64u, 2u, Fill::kRandom, 41u},
        {"edge_k512_n64", 512u, 64u, 3u, Fill::kRandom, 42u},
        {"edge_tail_k576_n48", 576u, 48u, 1u, Fill::kRandom, 43u},
    };
}

uint8_t pick_cc(std::mt19937& g) {
    const uint32_t r = g() % 100u;
    if (r < 70u) return uint8_t(120u + g() % 21u);
    if (r < 80u) return 254u;
    if (r < 85u) return 255u;
    if (r < 90u) return uint8_t(g() % 13u);
    return uint8_t(g() & 0xffu);
}

uint8_t pick_raw(std::mt19937& g, uint8_t cc) {
    const uint32_t r = g() % 100u;
    if (r < 60u) return uint8_t(std::max(0, int(cc) - int(g() % 21u)));
    if (r < 70u) return 255u;
    if (r < 80u) return uint8_t(std::min(255, int(cc) + 1 + int(g() % 5u)));
    return uint8_t(g() & 0xffu);
}

// Column `col` of a codes set: c_code col % 256; its blocks walk the raw bytes from a start that the column's group
// (col / 256) moves on by the blocks a column has, so the groups together meet every raw byte; `shift` moves the
// second set of a dual launch to other pairs.
void fill_codes(uint8_t* pk, uint8_t* sc, uint8_t* cc, const Case& c, uint32_t shift) {
    const uint32_t blocks = c.k / 32u;
    for (uint32_t col = 0u; col < c.n; ++col) {
        cc[col]              = uint8_t((col + shift) & 0xffu);
        const uint32_t start = (col / 256u) * blocks + shift;
        for (uint32_t b = 0u; b < blocks; ++b) sc[size_t(col) * blocks + b] = uint8_t((start + b) & 0xffu);
        for (uint32_t i = 0u; i < c.k / 2u; ++i) {
            const uint32_t j            = (i + shift) & 15u;  // 16 bytes a block: every nibble twice
            pk[size_t(col) * (c.k / 2u) + i] = uint8_t(j | ((15u - j) << 4u));
        }
    }
}

void fill_random(uint8_t* pk, uint8_t* sc, uint8_t* cc, const Case& c, std::mt19937& g) {
    for (size_t i = 0u; i < size_t(c.k / 2u) * c.n; ++i) pk[i] = uint8_t(g() & 0xffu);
    for (uint32_t col = 0u; col < c.n; ++col) {
        cc[col] = pick_cc(g);
        for (uint32_t b = 0u; b < c.k / 32u; ++b) sc[size_t(col) * (c.k / 32u) + b] = pick_raw(g, cc[col]);
    }
}

tsim::Tensor t2(int region, tsim::Dt dt, uint32_t d0, uint32_t d1) {
    tsim::Tensor t;
    t.region = region;
    t.dt     = dt;
    t.rank   = 2;
    t.size   = {d0, d1, 1, 1, 1};
    return t;
}

// One weight set: packed [K/2, N], scales [K/32, N], output [K, N], c_code [N] (and the c_scale output).
void add_set(tsim::Memory& mem, std::vector<tsim::Tensor>& ts, const Case& c, std::mt19937& g, uint32_t set) {
    const int r_pk  = mem.add(size_t(c.k / 2u) * c.n, false, 0);
    const int r_sc  = mem.add(size_t(c.k / 32u) * c.n, false, 0);
    const int r_out = mem.add(size_t(c.k) * c.n, true, 0x5A);
    const int r_cc  = mem.add(size_t(c.n) + 64u, false, 0);  // u8 scalar loads fetch 4 bytes
    uint8_t*  pk    = mem.regions[size_t(r_pk)].data();
    uint8_t*  sc    = mem.regions[size_t(r_sc)].data();
    uint8_t*  cc    = mem.regions[size_t(r_cc)].data();
    if (c.fill == Fill::kCodes) {
        fill_codes(pk, sc, cc, c, set * 97u);
    } else {
        fill_random(pk, sc, cc, c, g);
    }
    ts.push_back(t2(r_pk, tsim::Dt::U8, c.k / 2u, c.n));
    ts.push_back(t2(r_sc, tsim::Dt::U8, c.k / 32u, c.n));
    ts.push_back(t2(r_out, tsim::Dt::F8_143, c.k, c.n));
    ts.push_back(t2(r_cc, tsim::Dt::U8, c.n, 1u));
    if (set == 0u) ts.push_back(t2(mem.add(size_t(c.n) * 4u, true, 0), tsim::Dt::F32, c.n, 1u));
}

struct Arm {
    uint64_t                          max_instr = 0u;
    std::vector<std::vector<uint8_t>> outs;  // every writable region, guards included
    bool                              clean = true;
};

Arm run_arm(const tsim::Api& api, const std::vector<uint8_t>& text, const Case& c) {
    tsim::Memory mem;
    tsim::Launch l;
    std::mt19937 g(c.seed);
    const bool   dual = (c.mode == 3u || c.mode == 0x103u);
    add_set(mem, l.tensors, c, g, 0u);
    if (dual) add_set(mem, l.tensors, c, g, 1u);
    const uint32_t tiles = c.k / 256u, cols = dual ? 2u * c.n : c.n, box = (cols + 23u) / 24u;
    l.srfs = {tiles, c.n, c.mode};
    l.grid = {tiles, cols, 1, 1, 1};
    Arm a;
    mem.text = &text;
    for (uint32_t t = 0u; t < 24u && t * box < cols; ++t) {
        const int      size1 = int(std::min(box, cols - t * box));
        const uint64_t n = tsim::run_box(api, mem, text, l, {0, int(t * box), 0, 0, 0}, {int(tiles), size1, 1, 1, 1},
                                         nullptr);
        a.max_instr = std::max(a.max_instr, n);
    }
    mem.text = nullptr;
    for (const auto& v : mem.violations) {
        std::printf("    VIOLATION %s\n", v.c_str());
        a.clean = false;
    }
    for (const auto& reg : mem.regions) {
        a.clean = a.clean && reg.guards_ok();
        if (reg.writable) a.outs.push_back(reg.raw);
    }
    return a;
}

size_t diff_bytes(const Arm& a, const Arm& b) {
    size_t diff = a.outs.size() == b.outs.size() ? 0u : 1u;
    for (size_t r = 0u; r < a.outs.size() && r < b.outs.size(); ++r) {
        for (size_t i = 0u; i < a.outs[r].size(); ++i) diff += a.outs[r][i] != b.outs[r][i] ? 1u : 0u;
    }
    return diff;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 1) {
        for (const Case& c : all_cases()) std::printf("%s\n", c.name.c_str());
        return 0;
    }
    if (argc < 4) {
        std::fprintf(stderr, "usage: test_ccv_slut <libtpcsim.so> <A.o> <B.o> [case]\n");
        return 2;
    }
    tsim::Api api;
    api.load(argv[1]);
    const auto        text_a = tsim::elf_text(argv[2]);
    const auto        text_b = tsim::elf_text(argv[3]);
    const std::string only   = argc > 4 ? argv[4] : "";
    int               fails = 0, ran = 0;
    for (const Case& c : all_cases()) {
        if (!only.empty() && c.name != only) continue;
        ++ran;
        const Arm    a    = run_arm(api, text_a, c);
        const Arm    b    = run_arm(api, text_b, c);
        const size_t diff = diff_bytes(a, b);
        const bool   ok   = diff == 0u && a.clean && b.clean;
        std::printf("case %-26s K=%u N=%u mode=0x%x  A max/tpc=%llu  B max/tpc=%llu  diff_bytes=%zu clean=%d/%d  %s\n",
                    c.name.c_str(), c.k, c.n, c.mode, (unsigned long long)a.max_instr,
                    (unsigned long long)b.max_instr, diff, int(a.clean), int(b.clean), ok ? "EQUAL" : "FAIL");
        fails += ok ? 0 : 1;
    }
    if (ran == 0) fails = 1;
    std::printf("RESULT %s cases=%d failures=%d\n", fails == 0 ? "PASS" : "FAIL", ran, fails);
    return fails == 0 ? 0 : 1;
}
