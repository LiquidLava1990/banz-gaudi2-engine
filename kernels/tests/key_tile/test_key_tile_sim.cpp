// One wide key tile against today's launches of 1,024 keys, in the vendor TPC simulator. Each side is a row of launches on
// one memory, as the chain runs them; every byte the kernels may write is compared, no access may leave its region.
//   test_key_tile_sim                      prints the case names
//   test_key_tile_sim <sim .so> <case>     runs one (kernels: <first word of the case>.o, reduce4_wide.o for its wide side)
// Case <kernel>_<keys>_at<first key>_<dense|cand>_<norm|spec|pad>: spec puts NaN, infinity and subnormals into dots and weights,
// pad leaves rows without a position. The dense norm case at key 4,096 has the prompt's 256 rows a launch, the others 64.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "../sim_ab.hpp"

namespace {

constexpr uint32_t kHeads = 8u, kRowsAll = 512u, kDim = 128u, kToday = 1024u, kSlots = 8192u;
constexpr uint32_t kPages = 40u, kPageRows = 128u, kFp4Lines = 34u, kTable = 80u, kCandMax = 1024u;

struct Case {
    std::string name, kernel, data;
    uint32_t    keys = 0u, at = 0u, cand = 0u;
    uint32_t    row_tile() const { return at != 0u && cand == 0u && data == "norm" ? 256u : 64u; }
};

std::vector<Case> cases() {
    std::vector<Case> out;
    for (const char* k : {"reduce", "reduce4", "gather", "gatherfp4"}) {
        for (uint32_t keys : {2048u, 4096u}) for (uint32_t at : {0u, 4096u}) for (uint32_t cand : {0u, 1u}) {
            for (const char* d : {"norm", "spec", "pad"}) {
                if (k[0] == 'g' && d[0] != 'n') continue;  // the gather reads no row of the step
                out.push_back({std::string(k) + "_" + std::to_string(keys) + "_at" + std::to_string(at) +
                                   (cand != 0u ? "_cand_" : "_dense_") + d, k, d, keys, at, cand});
            }
        }
    }
    return out;
}

uint16_t word(std::mt19937& g, bool spec) {
    static const uint16_t kS[] = {0x7FC0u, 0xFFC1u, 0x7F80u, 0xFF80u, 0x0000u, 0x8000u, 0x0001u, 0x807Fu, 0x7F7Fu, 0x0080u};
    if (spec && g() % 19u == 0u) return kS[g() % 10u];
    const float x = float(g() % 13u) * 0.375f;
    return simab::to_bf16((g() & 1u) != 0u ? -x : x);
}

std::vector<uint16_t> words(std::mt19937& g, size_t n, bool spec) {
    std::vector<uint16_t> v(n);
    for (auto& x : v) x = word(g, spec);
    return v;
}

// Ascending blocks of 8 keys a row, a few left out, -1 behind the last one.
std::vector<int32_t> candidates(std::mt19937& g, uint32_t rows) {
    std::vector<int32_t> v(size_t(kCandMax) * rows, -1);
    for (uint32_t r = 0u; r < rows; ++r) {
        int32_t b = 0;
        for (uint32_t i = 0u; i < kCandMax - g() % 200u; ++i) v[size_t(r) * kCandMax + i] = (b += 1 + int32_t(g() % 16u == 0u));
    }
    return v;
}

// All 24 boxes of the launch in `b`; its grid is set as the chain builder does.
uint64_t launch(const tsim::Api& api, simab::Bench& b, const std::vector<uint8_t>& text, uint32_t items) {
    const uint32_t box = (items + 23u) / 24u;
    b.launch.grid      = {items, 1u, 1u, 1u, 1u};
    uint64_t slow      = 0u;
    for (uint32_t i = 0u; i < items; i += box) slow = std::max(slow, simab::run_box(api, b, text, i, std::min(box, items - i)));
    return slow;
}

// Dots of keys [from, from + n) of a wide tile: the matrix job of a narrower tile writes the same numbers packed.
std::vector<uint16_t> columns(const std::vector<uint16_t>& wide, uint32_t keys, uint32_t from, uint32_t n) {
    std::vector<uint16_t> out;
    for (size_t row = 0u; row < wide.size() / keys; ++row) {
        out.insert(out.end(), wide.begin() + long(row * keys + from), wide.begin() + long(row * keys + from + n));
    }
    return out;
}

uint64_t run_reduce(const tsim::Api& api, const Case& c, uint32_t step, simab::Bench& b) {
    const uint32_t row_tile = c.row_tile();
    std::mt19937   g(c.keys + c.at + c.cand * 7u + uint32_t(c.data[0]));
    const bool     spec = c.data == "spec";
    const auto     dots = words(g, size_t(c.keys) * kHeads * row_tile, spec);
    const int      rw = simab::add_vec(b, words(g, size_t(kHeads) * kRowsAll + 2u, spec), false);
    std::vector<int32_t> pos(kRowsAll);
    for (uint32_t r = 0u; r < kRowsAll; ++r) pos[r] = c.data == "pad" && r % 7u == 1u ? -1 : int32_t(2u * c.at + r * c.keys / 200u);
    const int      rp = simab::add_vec(b, pos, false), rc = simab::add_vec(b, candidates(g, kRowsAll), false);
    const int      ro = simab::add_out(b, size_t(kSlots) * kRowsAll * 2u);
    const auto     text = tsim::elf_text((c.kernel + (step == c.keys && c.kernel == "reduce4" ? "_wide.o" : ".o")).c_str());
    const float    scale = 0.0110485f;
    uint32_t       bits = 0u;
    std::memcpy(&bits, &scale, 4u);
    uint64_t sum = 0u;
    for (uint32_t s = 0u; s < c.keys; s += step) {
        const int rd = simab::add_vec(b, columns(dots, c.keys, s, step), false);
        b.launch.tensors = {simab::ten(rd, tsim::Dt::BF16, {step, kHeads * row_tile}), simab::ten(rw, tsim::Dt::BF16, {kHeads, kRowsAll}),
                            simab::ten(rp, tsim::Dt::I32, {kRowsAll}), simab::ten(rc, tsim::Dt::I32, {kCandMax, kRowsAll}),
                            simab::ten(ro, tsim::Dt::BF16, {kSlots, kRowsAll})};
        b.launch.srfs = {kHeads, row_tile, row_tile, kRowsAll, c.at + s, step, 2u, c.cand, bits, 0u};
        sum += launch(api, b, text, row_tile * (step / 128u));
    }
    return sum;
}

// The keys of one tile: `step` keys a launch into the place the matrix job reads them from.
uint64_t run_gather(const tsim::Api& api, const Case& c, uint32_t step, simab::Bench& b) {
    std::mt19937 g(c.keys + c.at + c.cand);
    const bool   fp4 = c.kernel == "gatherfp4";
    std::vector<uint8_t> pool(size_t(kPages) * kPageRows * 256u);
    for (size_t i = 0u; i < pool.size(); i += 2u) {
        const uint16_t w = fp4 ? uint16_t(g()) : word(g, false);
        std::memcpy(&pool[i], &w, 2u);
    }
    std::vector<int32_t> table(kTable);
    for (auto& p : table) p = int32_t(g() % kPages);
    table[c.at / kPageRows + 5u] = -1;  // a page that is not there reads as zeros
    const int rk = simab::add_vec(b, pool, false), rt = simab::add_vec(b, table, false), rc = simab::add_vec(b, candidates(g, 1u), false);
    const int ro = simab::add_out(b, size_t(c.keys) * kDim * 2u);
    const auto text = tsim::elf_text((c.kernel + ".o").c_str());
    uint64_t sum = 0u;
    for (uint32_t s = 0u; s < c.keys; s += step) {
        tsim::Tensor out = simab::ten(ro, tsim::Dt::BF16, {kDim, step});
        out.offset       = uint64_t(s) * kDim * 2u;
        b.launch.tensors = {fp4 ? simab::ten(rk, tsim::Dt::U8, {256u, kFp4Lines, 1u, kPages})
                                : simab::ten(rk, tsim::Dt::BF16, {kDim, kPageRows, 1u, kPages}),
                            simab::ten(rt, tsim::Dt::I32, {kTable, 1u}), simab::ten(rc, tsim::Dt::I32, {kCandMax, 1u}), out};
        b.launch.srfs = {0u, c.at + s, step, c.at + c.keys - 300u, 0u, c.cand};
        sum += launch(api, b, text, step);
    }
    return sum;
}

std::vector<uint8_t> bytes_of(const simab::Bench& b) {
    const auto& r = b.mem.regions[size_t(b.outs.at(0))];
    return {r.data(), r.data() + r.bytes};
}

}  // namespace

int main(int argc, char** argv) {
    const auto all = cases();
    if (argc == 1) {
        for (const Case& c : all) std::printf("%s\n", c.name.c_str());
        return 0;
    }
    const auto it = std::find_if(all.begin(), all.end(), [&](const Case& c) { return argc == 3 && c.name == argv[2]; });
    if (it == all.end()) return 2;
    tsim::Api api;
    api.load(argv[1]);
    const auto     run = it->kernel[0] == 'g' ? run_gather : run_reduce;
    simab::Bench   today, wide;
    const uint64_t nt = run(api, *it, kToday, today), nw = run(api, *it, it->keys, wide);
    const auto     a = bytes_of(today), b = bytes_of(wide);
    size_t         diff = 0u, written = simab::written_bytes(wide);
    for (size_t i = 0u; i < a.size(); ++i) diff += a[i] != b[i] ? 1u : 0u;
    const bool ok = diff == 0u && written > 0u && simab::clean(today) && simab::clean(wide);
    std::printf("case %s today %llu wide %llu written %zu diff %zu %s\n", it->name.c_str(), (unsigned long long)nt,
                (unsigned long long)nw, written, diff, ok ? "EQUAL" : "DIFF");
    return ok ? 0 : 1;
}
