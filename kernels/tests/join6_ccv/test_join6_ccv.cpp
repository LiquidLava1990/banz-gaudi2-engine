// Bit equal simulator test of the join6 variant BANZ_TPC_VARIANTS loads for the 6 row expert loop:
// banz_dsv4_ep4_join6_ccv_f8 (B: join6 built with SLUT_CC_AHEAD=1 and SLUT_CC_VEC=1, the column code read one trip
// early by one vector load) against the live banz_dsv4_ep4_join6_f8 (A), same text ABI, same SRFs {mode, live SRFs},
// at the engine's launches (ep4_pingpong.hpp push_deq_w13 / push_deq_w2: grid 24, box 1; push_swiglu: grid k_chunk,
// box 1; direct_decode.hpp append_shared_tail_ops: grid rows, box ceil(rows / 24)). Every byte of every writable
// region must match, no access may leave its region, and A must write where the case expects writes.
//   mode 0 codes cases: every column code 0..255 meets every raw scale byte 0..255 and every FP4 nibble 0..15 in both
//   nibble places, W13 (one expert a bank, two parts) and W2 (two experts a bank) shapes.
//   mode 0 edge cases: random codes weighted to the edges, holes, the last slot, K 576 and 64, batch 2.
//   modes 1 and 2 (SwiGLU, shared mid): untouched by the flags; compared all the same.
// usage: test_join6_ccv <libtpcsim.so> <A.o> <B.o> [case] [seed]   (no args: list the case names, one a line)
#include <cstdint>
#include <cstdlib>

#include "../join6_cases.hpp"

namespace {

using namespace join6;

bool compare(const tsim::Api& api, const std::vector<uint8_t>& ta, const std::vector<uint8_t>& tb, const Case& c,
             uint32_t seed) {
    Arm a, b;
    run_arm(api, ta, c, seed, a);
    run_arm(api, tb, c, seed, b);
    size_t       first = 0u;
    const size_t n     = simab::diff_bytes(a.b, b.b, &first);
    const size_t wrote = simab::written_bytes(a.b);
    const bool   clean = simab::clean(a.b) && simab::clean(b.b);
    const bool   w_ok  = c.write ? wrote > 0u : wrote == 0u;
    const bool   ok    = n == 0u && clean && w_ok;
    std::printf("case %-24s mode %u seed %u diff_bytes=%zu written=%zu clean=%d cycles A=%llu B=%llu  %s\n",
                c.name.c_str(), c.mode, seed, n, wrote, int(clean), (unsigned long long)a.cycles_max,
                (unsigned long long)b.cycles_max, ok ? "EQUAL" : "FAIL");
    if (n != 0u) std::printf("    first diff region %zu byte %zu\n", first >> 32u, first & 0xFFFFFFFFu);
    if (!w_ok) std::printf("    A wrote %zu bytes, case expects %s\n", wrote, c.write ? "writes" : "none");
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 1) {
        for (const Case& c : all_cases()) std::printf("%s\n", c.name.c_str());
        return 0;
    }
    if (argc < 4) {
        std::fprintf(stderr, "usage: test_join6_ccv <libtpcsim.so> <A.o> <B.o> [case] [seed]\n");
        return 2;
    }
    tsim::Api api;
    api.load(argv[1]);
    const auto        ta   = tsim::elf_text(argv[2]);
    const auto        tb   = tsim::elf_text(argv[3]);
    const std::string only = argc > 4 ? argv[4] : "";
    const uint32_t    seed = argc > 5 ? uint32_t(std::atoi(argv[5])) : 1u;
    int               fails = 0, ran = 0;
    for (const Case& c : all_cases()) {
        if (!only.empty() && c.name != only) continue;
        ++ran;
        fails += compare(api, ta, tb, c, seed * 1000u + uint32_t(ran)) ? 0 : 1;
    }
    if (ran == 0) fails = 1;
    std::printf("RESULT %s cases=%d failures=%d\n", fails == 0 ? "PASS" : "FAIL", ran, fails);
    return fails == 0 ? 0 : 1;
}
