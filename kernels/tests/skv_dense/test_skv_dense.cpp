// Simulator check of the paged 4-bit key and value attention with its 8 key path taken (banz_splitkv_int4_attn_dense_bf16)
// at the step's launch shapes: 4 query heads of 256 on one key head, blocks of 128 positions behind a block table, one
// scale a row. A = the kernel launched today (one key at a time), B = the dense build. Both are held against a plain FP64
// softmax over the same keys: B's largest error may be at most A's plus one BF16 step of the largest output, and B may take at most
// CYCLES_MAX of A's cycles where a box has 512 keys or more. Boxes: whole chat in one split, splits 0 and last of S with
// the fold (mode 2), chat ends off the 8 and 128 grid, a short chat, an empty one, a table with a hole.
//
// usage: test_skv_dense <libtpcsim.so> <A.o> <B.o> <case> <seed>   (no arguments: list the case names)
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <random>

#include "../sim_ab.hpp"

namespace {

using simab::ten;
using tsim::Dt;

constexpr uint32_t kDim = 256u, kBlock = 128u, kHeads = 8u, kBox = 4u, kRows = 2u;
constexpr float kScale = 0.0625f;
constexpr double kCyclesMax = 0.5;

struct Case {
    const char* name;
    uint32_t keys, splits;
    bool hole;
};
const Case kCases[] = {{"all_1024", 1024u, 1u, false}, {"all_4251", 4251u, 1u, false}, {"cut3_4251", 4251u, 3u, false},
                       {"cut6_4304", 4304u, 6u, false}, {"cut12_1023", 1023u, 12u, false}, {"all_137", 137u, 1u, false},
                       {"all_7", 7u, 1u, false}, {"all_0", 0u, 1u, false}, {"hole_900", 900u, 1u, true}};

struct Data {
    std::vector<uint16_t> q;
    std::vector<uint8_t> k, v;
    std::vector<float> ks, vs;
    std::vector<int32_t> table, lens;
    uint32_t blocks = 0;
};

float bf(uint16_t x) {
    const uint32_t u = uint32_t(x) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

int nibble(const std::vector<uint8_t>& p, size_t row, uint32_t j) {  // swizzled: byte j holds columns j and j + 128
    const uint8_t b = p[row * 128u + (j & 127u)];
    const int n = j < 128u ? (b & 15) : (b >> 4);
    return n >= 8 ? n - 16 : n;
}

Data make(const Case& c, uint32_t seed) {
    std::mt19937 g(977u * (seed + 1u) + c.keys * 31u + c.splits);
    std::normal_distribution<float> n(0.0f, 1.0f);
    std::uniform_int_distribution<int> byte(0, 255);
    Data d;
    const uint32_t per = c.keys / kBlock + 2u;
    d.blocks = per * kRows;
    d.table.resize(size_t(per) * kRows);
    for (size_t i = 0; i < d.table.size(); ++i) d.table[i] = int32_t(i);
    std::shuffle(d.table.begin(), d.table.end(), g);
    if (c.hole) d.table[per + 2u] = -1;
    d.lens = {int32_t(c.keys), int32_t(c.keys)};
    d.q.resize(size_t(kDim) * kHeads * kRows);
    for (auto& x : d.q) x = simab::to_bf16(n(g));
    const size_t rows = size_t(d.blocks) * kBlock;
    d.k.resize(rows * 128u), d.v.resize(rows * 128u), d.ks.resize(rows), d.vs.resize(rows);
    for (auto& x : d.k) x = uint8_t(byte(g));
    for (auto& x : d.v) x = uint8_t(byte(g));
    for (auto& x : d.ks) x = 0.05f + 0.1f * std::fabs(n(g));
    for (auto& x : d.vs) x = 0.05f + 0.1f * std::fabs(n(g));
    return d;
}

// The plain answer of query head h of row b: softmax over every key the table holds, in FP64.
std::vector<double> plain(const Case& c, const Data& d, uint32_t h, uint32_t b) {
    std::vector<double> out(kDim, 0.0), score;
    std::vector<size_t> at;
    const uint32_t per = c.keys / kBlock + 2u;
    double top = -1e300, sum = 0.0;
    for (uint32_t p = 0; p < c.keys; ++p) {
        const int32_t blk = d.table[size_t(b) * per + p / kBlock];
        if (blk < 0) continue;
        const size_t row = size_t(blk) * kBlock + p % kBlock;
        double s = 0.0;
        for (uint32_t j = 0; j < kDim; ++j) s += double(bf(d.q[(size_t(b) * kHeads + h) * kDim + j])) * nibble(d.k, row, j);
        score.push_back(s * d.ks[row] * kScale), at.push_back(row);
        top = std::max(top, score.back());
    }
    for (double s : score) sum += std::exp(s - top);
    for (size_t i = 0; i < at.size(); ++i) {
        const double w = std::exp(score[i] - top) / sum * d.vs[at[i]];
        for (uint32_t j = 0; j < kDim; ++j) out[j] += w * nibble(d.v, at[i], j);
    }
    return out;
}

struct Regions {
    int out = -1, part = -1, m = -1, l = -1;
};

Regions build(const Case& c, const Data& d, uint32_t mode, simab::Bench& b) {
    Regions r;
    const uint32_t per = c.keys / kBlock + 2u, s = c.splits;
    const int q = simab::add_vec(b, d.q, false), k = simab::add_vec(b, d.k, false), ks = simab::add_vec(b, d.ks, false);
    const int v = simab::add_vec(b, d.v, false), vs = simab::add_vec(b, d.vs, false);
    const int t = simab::add_vec(b, d.table, false), n = simab::add_vec(b, d.lens, false), none = b.mem.add(64u, false, 0);
    r.out = b.mem.add(size_t(kDim) * kHeads * kRows * 2u, true, 0x5A);
    r.part = b.mem.add(size_t(kDim) * s * kHeads * kRows * 4u, true, 0x5A);
    r.m = b.mem.add(size_t(s) * kHeads * kRows * 4u, true, 0x5A), r.l = b.mem.add(size_t(s) * kHeads * kRows * 4u, true, 0x5A);
    const auto pack = [&](int reg) { return ten(reg, Dt::U8, {128u, kBlock, 1u, d.blocks}); };
    const auto scale = [&](int reg) { return ten(reg, Dt::F32, {1u, kBlock, 1u, d.blocks}); };
    b.launch.tensors = {ten(q, Dt::BF16, {kDim, kHeads, kRows}), pack(k), scale(ks), pack(v), scale(vs),
                        ten(t, Dt::I32, {per, kRows}), ten(n, Dt::I32, {kRows}), ten(none, Dt::I32, {1u, kRows}),
                        ten(r.out, Dt::BF16, {kDim, kHeads, kRows}), ten(r.part, Dt::F32, {kDim, s, kHeads, kRows}),
                        ten(r.m, Dt::F32, {s, kHeads, kRows}), ten(r.l, Dt::F32, {s, kHeads, kRows})};
    uint32_t f;
    std::memcpy(&f, &kScale, 4);
    b.launch.srfs = {f, mode, s, 1u, 0u, 1u, 256u, 0u};
    b.launch.grid = {kHeads, mode == 0u ? s : 1u, kRows, 1u, 1u};
    return r;
}

struct Run {
    std::vector<float> out;
    uint64_t cycles = 0;  // the longest box of the key pass
    bool clean = true;
};

// The whole launch pair (keys in splits, then the fold), box by box as the cards deal them.
Run run(const tsim::Api& api, const std::vector<uint8_t>& text, const Case& c, const Data& d) {
    simab::Bench b;
    const Regions r = build(c, d, 0u, b);
    Run res;
    b.mem.text = &text;
    for (int row = 0; row < int(kRows); ++row) {
        for (int s = 0; s < int(c.splits); ++s) {
            for (int h = 0; h < int(kHeads); h += int(kBox)) {
                const uint64_t n = tsim::run_box(api, b.mem, text, b.launch, {h, s, row, 0, 0}, {int(kBox), 1, 1, 1, 1}, nullptr);
                res.cycles = std::max(res.cycles, n);
            }
        }
    }
    if (c.splits > 1u) {
        b.launch.srfs[1] = 2u;
        for (int h = 0; h < int(kHeads); ++h) (void)tsim::run_box(api, b.mem, text, b.launch, {h, 0, 0, 0, 0}, {1, 1, int(kRows), 1, 1}, nullptr);
    }
    b.mem.text = nullptr;
    res.clean = simab::clean(b);
    const auto* p = reinterpret_cast<const uint16_t*>(b.mem.regions[size_t(r.out)].data());
    for (size_t i = 0; i < size_t(kDim) * kHeads * kRows; ++i) res.out.push_back(bf(p[i]));
    return res;
}

double worst(const Case& c, const Data& d, const std::vector<float>& out, double* top) {
    double e = 0.0;
    *top = 0.0;
    for (uint32_t b = 0; b < kRows; ++b) {
        for (uint32_t h = 0; h < kHeads; ++h) {
            const auto want = plain(c, d, h, b);
            for (uint32_t j = 0; j < kDim; ++j) {
                const double got = double(out[(size_t(b) * kHeads + h) * kDim + j]);
                e = std::isfinite(got) ? std::max(e, std::fabs(got - want[j])) : 1e30;
                *top = std::max(*top, std::fabs(want[j]));
            }
        }
    }
    return e;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 1) {
        for (const Case& c : kCases) std::printf("%s\n", c.name);
        return 0;
    }
    if (argc != 6) return 2;
    const Case* c = nullptr;
    for (const Case& k : kCases) c = std::strcmp(k.name, argv[4]) == 0 ? &k : c;
    if (c == nullptr) return 2;
    tsim::Api api;
    api.load(argv[1]);
    const auto ta = tsim::elf_text(argv[2]), tb = tsim::elf_text(argv[3]);
    const Data d = make(*c, uint32_t(std::atoi(argv[5])));
    const Run a = run(api, ta, *c, d), b = run(api, tb, *c, d);
    double top = 0.0;
    const double ea = worst(*c, d, a.out, &top), eb = worst(*c, d, b.out, &top);
    const double ratio = double(b.cycles) / double(std::max<uint64_t>(a.cycles, 1u));
    const bool fast = c->keys / c->splits < 512u || ratio <= kCyclesMax;
    const bool ok = a.clean && b.clean && eb <= ea + top / 256.0 && fast;
    std::printf("case %s seed %s text A=%zu B=%zu cycles A=%llu B=%llu ratio=%.3f error A=%.5f B=%.5f of %.3f %s\n", c->name,
                argv[5], ta.size(), tb.size(), (unsigned long long)a.cycles, (unsigned long long)b.cycles, ratio, ea, eb, top,
                ok ? "EQUAL" : "DIFF");
    return ok ? 0 : 1;
}
