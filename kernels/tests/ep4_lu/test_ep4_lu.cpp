// Simulator test of the K-permuted pair of the 6 row expert loop (BANZ_DSV41_EP4_JOIN6_LU=1):
//   join6: banz_dsv4_ep4_join6_lu_f8 (B) against banz_dsv4_ep4_join6_f8 (A), the launches of ../join6_cases.hpp;
//   pack:  banz_dsv4_ep4_sram_pack_qman_kperm (B) against banz_dsv4_ep4_sram_pack_qman (A), real step shapes.
// What the expert matrix jobs read (weights in SRAM, routed rows, SwiGLU rows) must hold A's bytes with lane 2j = k j
// and lane 2j + 1 = k j + 128 inside every 256 tile; every other region (scales, job words, counts, the shared
// expert's rows) must hold A's bytes in place. An unpack width without whole tiles must come out as FP8 NaN.
// usage: test_ep4_lu <libtpcsim.so> <join6 A.o> <join6 B.o> <pack A.o> <pack B.o> <case> <seed>   (no args: the cases)
#include <algorithm>
#include <cstdint>
#include <cstdlib>

#include "../join6_cases.hpp"
#include "../pack_case.hpp"

namespace {

using join6::Arm;
using join6::Case;
using tsim::Dt;

constexpr uint32_t kPackMode = 100u;  // not a join6 mode: the pack kernel, no mode word

std::vector<Case> cases() {
    std::vector<Case> v = join6::all_cases();
    auto pack = [&v](const char* nm, packcase::PackShape s) {
        v.push_back({std::string("pack_") + nm, kPackMode, true, 1u, [s](simab::Bench& b, std::mt19937& g) {
                         packcase::build_pack(b, g, s);
                     }});
    };
    pack("r6", {6u, 18u, 0u, 1u});
    pack("r6_same", {6u, 18u, 80u, 0u});
    pack("r1", {1u, 18u, 50u, 3u});
    pack("r6_k36", {6u, 36u, 30u, 2u});
    return v;
}

// ---- the expected bytes ----

// Physical lane of byte `at` of a K-permuted buffer: tiles of 256 along dim 0, which every caller has whole.
size_t lane_of(size_t at) {
    const size_t j = at & 255u;
    return (at & ~size_t(255u)) | (j < 128u ? 2u * j : 2u * (j - 128u) + 1u);
}

// Turns A's outputs into the bytes B must hold. The shared expert's rows (mode 2) stay in natural order.
void expect_kperm(Arm& a, uint32_t mode) {
    if (mode == 2u) return;
    for (const tsim::Tensor& t : a.b.launch.tensors) {
        if (t.dt != Dt::F8_143) continue;
        auto&                region = a.b.mem.regions[size_t(t.region)];
        std::vector<uint8_t> was(region.data(), region.data() + region.bytes);
        const bool           whole = t.size[0] % 256u == 0u;
        for (size_t i = 0u; i < was.size(); ++i) {
            if (whole) region.data()[lane_of(i)] = was[i];
            else if (was[i] != 0x5Au) region.data()[i] = 0x7Fu;
        }
    }
}

struct Texts {
    std::vector<uint8_t> join_a, join_b, pack_a, pack_b;
};

void run(const tsim::Api& api, const Texts& t, bool second, const Case& c, uint32_t seed, Arm& out) {
    if (c.mode != kPackMode) return join6::run_arm(api, second ? t.join_b : t.join_a, c, seed, out);
    std::mt19937 g(seed);
    c.build(out.b, g);
    for (uint32_t x = 0u; x < 24u; ++x) {
        out.cycles_max = std::max(out.cycles_max, simab::run_box(api, out.b, second ? t.pack_b : t.pack_a, x, 1u));
    }
}

bool check(const tsim::Api& api, const Texts& t, const Case& c, uint32_t seed) {
    Arm a, b;
    run(api, t, false, c, seed, a);
    run(api, t, true, c, seed, b);
    const size_t wrote = simab::written_bytes(a.b);
    expect_kperm(a, c.mode);
    size_t       first = 0u;
    const size_t n     = simab::diff_bytes(a.b, b.b, &first);
    const bool   clean = simab::clean(a.b) && simab::clean(b.b);
    const bool   ok    = n == 0u && clean && (c.write ? wrote > 0u : wrote == 0u);
    std::printf("case %-24s seed %u diff_bytes=%zu written=%zu clean=%d cycles A=%llu B=%llu  %s\n", c.name.c_str(),
                seed, n, wrote, int(clean), (unsigned long long)a.cycles_max, (unsigned long long)b.cycles_max,
                ok ? "EQUAL" : "FAIL");
    if (n != 0u) std::printf("    first diff region %zu byte %zu\n", first >> 32u, first & 0xFFFFFFFFu);
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 1) {
        for (const Case& c : cases()) std::printf("%s\n", c.name.c_str());
        return 0;
    }
    if (argc != 8) return 2;
    tsim::Api api;
    api.load(argv[1]);
    const Texts t{tsim::elf_text(argv[2]), tsim::elf_text(argv[3]), tsim::elf_text(argv[4]), tsim::elf_text(argv[5])};
    for (const Case& c : cases()) {
        if (c.name == argv[6]) return check(api, t, c, uint32_t(std::atoi(argv[7]))) ? 0 : 1;
    }
    return 2;
}
