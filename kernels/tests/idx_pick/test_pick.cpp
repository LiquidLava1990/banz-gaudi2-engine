// A/B of the indexer pick in the vendor TPC simulator: banz_idx_pick_bf16 (P parts a row, phases 0 to 9) against
// banz_dsv41_idx_select_bf16 then banz_dsv41_idx_emit_i32 (one member a row) on the same score rows. The list
// [L, R] must be equal byte for byte, rows with position -1 untouched. Bundles per row: live select + emit, the pick's
// longest part summed over its phases.
//   test_pick                                      prints the case names
//   test_pick <sim .so> <select.o> <emit.o> <pick.o> <case> <seed>
// Cases and the live run (select then emit) come from pick_cases.hpp.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "pick_cases.hpp"

namespace {

using namespace pickcases;

constexpr uint32_t kStateWords = 36u;

std::vector<uint32_t> srfs_pick(const Case& c, uint32_t phase) {
    return {c.mode, c.ratio, c.use_cand, kTopk, kMc, c.entry0, kWindow, phase};
}

// The pick: phases 0 to 9, one launch a phase over every (part, row) box.
uint64_t run_pick(const tsim::Api& api, const Case& c, const std::vector<uint8_t>& pick, std::vector<uint8_t>& list) {
    using tsim::Dt;
    simab::Bench b;
    const uint32_t R = c.rows, P = c.parts, W = 64u * ((c.S + 1023u) / 1024u);
    const int rs = simab::add_vec(b, c.scores, false), rp = simab::add_vec(b, c.pos, false);
    const int rc = simab::add_vec(b, c.cand, false);
    const int rw = b.mem.add(size_t(64u * kStateWords) * P * R * 4u, true, 0), rl = b.mem.add(size_t(c.L) * R * 4u, true, 0x5A);
    const int rb = b.mem.add(size_t(W) * R * 4u, true, 0), rm = b.mem.add(size_t(W) * R * 4u, true, 0);
    const tsim::Tensor sc = simab::ten(rs, Dt::BF16, {c.S, R}), po = simab::ten(rp, Dt::I32, {R});
    const tsim::Tensor ca = simab::ten(rc, Dt::I32, {kMc, R}), st = simab::ten(rw, Dt::F32, {64u, kStateWords, P, R});
    const tsim::Tensor li = simab::ten(rl, Dt::I32, {c.L, R}), bi = simab::ten(rb, Dt::I32, {W, R});
    const tsim::Tensor su = simab::ten(rm, Dt::I32, {W, R});
    std::vector<uint64_t> row(R, 0u);
    b.mem.text = &pick;
    for (uint32_t ph = 0u; ph < 10u; ++ph) {
        b.launch = {{sc, po, ca, st, bi, su, li}, srfs_pick(c, ph), {P, R, 1u, 1u, 1u}};
        for (uint32_t r = 0u; r < R; ++r) {
            uint64_t longest = 0u;
            for (uint32_t p = 0u; p < P; ++p) {
                longest = std::max(longest, tsim::run_box(api, b.mem, pick, b.launch, {int(p), int(r), 0, 0, 0},
                                                          {1, 1, 1, 1, 1}, nullptr));
            }
            row[r] += longest;
        }
    }
    b.mem.text = nullptr;
    const auto& reg = b.mem.regions[size_t(rl)];
    list.assign(reg.data(), reg.data() + reg.bytes);
    return simab::clean(b) ? *std::max_element(row.begin(), row.end()) : UINT64_MAX;
}

std::vector<std::string> names() {
    std::vector<std::string> out;
    for (const char* layer : {"r2", "r1", "cs", "cl"}) {
        for (uint32_t tokens : {300u, 4096u, 55329u, 131072u, 262144u}) {
            for (uint32_t rows : {1u, 2u, 6u, 12u, 18u, 24u, 48u}) {
                if (tokens >= 131072u && rows > 6u) continue;
                for (const char* data : {"norm", "ties", "edge", "cut", "pad"}) {
                    out.push_back(std::string(layer) + "_" + std::to_string(tokens) + "_" + std::to_string(rows) + "_" + data);
                }
            }
        }
    }
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 1) {
        for (const auto& n : names()) std::printf("%s\n", n.c_str());
        return 0;
    }
    Case c;
    if (argc != 7 || !parse(argv[5], uint32_t(std::atoi(argv[6])), c)) {
        std::fprintf(stderr, "usage: test_pick <sim> <select.o> <emit.o> <pick.o> <case> <seed>\n");
        return 2;
    }
    tsim::Api api;
    api.load(argv[1]);
    const auto sel = tsim::elf_text(argv[2]), emit = tsim::elf_text(argv[3]), pick = tsim::elf_text(argv[4]);
    std::vector<uint8_t> la, lb;
    const uint64_t na = run_live(api, c, sel, emit, la), nb = run_pick(api, c, pick, lb);
    size_t diff = 0u, first = SIZE_MAX;
    for (size_t i = 0u; i < la.size(); ++i) {
        if (la[i] != lb[i] && first == SIZE_MAX) first = i;
        diff += la[i] != lb[i] ? 1u : 0u;
    }
    const bool ok = diff == 0u && na != UINT64_MAX && nb != UINT64_MAX && pick.size() < 65536u;  // text under 64 KiB
    std::printf("case %s seed %s parts %u S %u live %llu pick %llu text %zu diff %zu first %lld %s\n", argv[5], argv[6],
                c.parts, c.S, (unsigned long long)na, (unsigned long long)nb, pick.size(), diff,
                first == SIZE_MAX ? -1LL : (long long)first, ok ? "EQUAL" : "DIFF");
    return ok ? 0 : 1;
}
