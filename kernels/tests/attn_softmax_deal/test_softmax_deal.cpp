// Simulator A/B of the dealt bitmask softmax (BANZ_CORE_ATTN_DEAL): A is the 4 heads a pass build on the launch of today
// (rows in 24 boxes of consecutive rows), B the dealt build (24 members, member i takes the groups of 8 rows i, i + 24,
// i + 48, ...). The WHOLE launch runs on both, so every byte of P and ml of every row must match, guards and regions
// included. The case line carries the slowest member's cycles of both builds, the time a launch takes on a card.
//
// The masks have the shape of a block union: ids go out in insertion order, so a key column starts at the query row
// that first picked it and earlier rows never pick it.
//
// Built with SOFTMAX_VMASK, B is the dealt build that reads its mask as vectors: a fifth tensor holds the step kinds.
//
// usage: test_softmax_deal <libtpcsim.so> <A.o> <B.o> <case | mask file> <seed>   (no arguments: list the case names)
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <random>

#include "../sim_ab.hpp"
#include "banz/core/attention/softmax_step_kinds.hpp"

namespace {

#ifdef SOFTMAX_VMASK
constexpr bool kVmask = true;
#else
constexpr bool kVmask = false;
#endif
constexpr uint32_t kTpcs = 24u, kMaskWords = 32u, kDealRows = 8u, kDealShift = 8u;

enum class Edge { kPlain, kInf, kMaskedTokens, kStaleBits, kEqual };

struct Case {
    const char* name;
    uint32_t heads, tq, bk;
    uint32_t keep_pm;     // per mille of the keys at or after their first row that a row picks (1000 = all)
    uint32_t row0, row1;  // query rows that insert the tile's first and last key
    Edge edge;
};

const Case kCases[] = {
    {"first_1024", 16u, 128u, 1024u, 60u, 0u, 2u, Edge::kPlain},
    {"mid_1024", 16u, 128u, 1024u, 40u, 30u, 50u, Edge::kPlain},
    {"late_1024", 16u, 128u, 1024u, 30u, 80u, 110u, Edge::kPlain},
    {"last_384", 16u, 128u, 384u, 30u, 115u, 127u, Edge::kPlain},
    {"last_128", 16u, 128u, 128u, 30u, 122u, 127u, Edge::kPlain},
    {"dense_2k_768", 16u, 128u, 768u, 430u, 10u, 60u, Edge::kPlain},
    {"all_1024", 16u, 128u, 1024u, 1000u, 0u, 0u, Edge::kPlain},
    {"all_128", 16u, 128u, 128u, 1000u, 0u, 0u, Edge::kPlain},
    {"inf_1024", 16u, 128u, 1024u, 60u, 20u, 40u, Edge::kInf},
    {"equal_512", 16u, 128u, 512u, 60u, 0u, 30u, Edge::kEqual},
    {"masked_tokens_1024", 16u, 128u, 1024u, 60u, 0u, 30u, Edge::kMaskedTokens},
    {"stale_bits_256", 16u, 128u, 256u, 60u, 0u, 30u, Edge::kStaleBits},
    {"rows64_1024", 16u, 64u, 1024u, 60u, 10u, 40u, Edge::kPlain},
    {"rows16_512", 16u, 16u, 512u, 200u, 0u, 9u, Edge::kPlain},
    {"heads8_1024", 8u, 128u, 1024u, 60u, 30u, 60u, Edge::kPlain},
    {"heads64_512", 64u, 32u, 512u, 60u, 5u, 20u, Edge::kPlain},
};

uint32_t scale_bits() {
    const float s = 1.4426950408889634f / std::sqrt(512.0f);
    uint32_t u;
    std::memcpy(&u, &s, 4);
    return u;
}

float score(Edge e, std::mt19937& g, size_t i) {
    const float inf = std::numeric_limits<float>::infinity();
    if (e == Edge::kEqual) return 2.5f;
    if (e == Edge::kInf && i % 1499u == 7u) return (i & 1u) ? 3.0e38f : -inf;
    if (i % 89u == 3u) return -0.0f;
    if (i % 131u == 5u) return 0.0f;
    return std::normal_distribution<float>(0.0f, 12.0f)(g);
}

std::vector<uint32_t> union_mask(const Case& c, std::mt19937& g) {
    std::vector<uint32_t> m(size_t(kMaskWords) * c.tq, 0u);
    for (uint32_t k = 0; k < kMaskWords * 32u; ++k) {
        const bool     past  = k >= c.bk;
        const uint32_t first = c.row0 + (c.row1 - c.row0) * std::min(k, c.bk - 1u) / c.bk;
        for (uint32_t t = 0; t < c.tq; ++t) {
            const bool pick = t == first || (t > first && g() % 1000u < c.keep_pm);
            const bool set  = past ? (c.edge == Edge::kStaleBits && (g() & 1u) != 0u)
                                   : (pick && !(c.edge == Edge::kMaskedTokens && t % 3u == 1u));
            if (set) m[size_t(t) * kMaskWords + k / 32u] |= 1u << (k & 31u);
        }
    }
    return m;
}

// A recorded mask: 128 query rows of 32 words, its key tile from the highest picked key.
bool file_mask(const char* path, std::vector<uint32_t>& m, uint32_t& bk) {
    std::ifstream f(path, std::ios::binary);
    m.assign(size_t(kMaskWords) * 128u, 0u);
    if (!f.read(reinterpret_cast<char*>(m.data()), std::streamsize(m.size() * 4u))) return false;
    bk = 0u;
    for (size_t i = 0; i < m.size(); ++i)
        if (m[i] != 0u) bk = std::max(bk, uint32_t((i % kMaskWords + 1u) * 32u));
    for (uint32_t t : {128u, 256u, 384u, 512u, 768u, 1024u}) {
        if (bk > t) continue;
        bk = t;
        break;
    }
    return true;
}

void build(const Case& c, const std::vector<uint32_t>& mask, uint32_t seed, simab::Bench& b) {
    using tsim::Dt;
    const uint32_t rows = c.tq * c.heads;
    std::mt19937 g(77u + seed * 7919u + c.bk + c.keep_pm + c.heads + c.tq);
    std::vector<float> s(size_t(c.bk) * rows);
    for (size_t i = 0; i < s.size(); ++i) s[i] = score(c.edge, g, i);
    const int r0 = simab::add_vec(b, s, false), r1 = simab::add_vec(b, mask, false);
    const int r2 = simab::add_out(b, size_t(c.bk) * rows * 2u), r3 = simab::add_out(b, size_t(4) * rows * 4u);
    b.launch.tensors = {simab::ten(r0, Dt::F32, {c.bk, rows}), simab::ten(r1, Dt::I32, {kMaskWords, c.tq}),
                        simab::ten(r2, Dt::BF16, {c.bk, rows}), simab::ten(r3, Dt::F32, {4u, rows})};
    b.launch.srfs = {c.bk, 0u, 0u, c.tq, c.bk, 0u, c.heads, 0u, scale_bits()};
    b.launch.grid = {rows, 1u, 1u, 1u, 1u};
}

struct Cycles {
    uint64_t slowest = 0u, sum = 0u;
    void add(uint64_t n) {
        slowest = std::max(slowest, n);
        sum += n;
    }
};

Cycles run_boxes(const tsim::Api& api, simab::Bench& b, const std::vector<uint8_t>& text) {
    const uint32_t rows = b.launch.grid[0], box = (rows + kTpcs - 1u) / kTpcs;
    Cycles c;
    for (uint32_t f = 0u; f < rows; f += box) c.add(simab::run_box(api, b, text, f, std::min(box, rows - f)));
    return c;
}

Cycles run_dealt(const tsim::Api& api, simab::Bench& b, const std::vector<uint8_t>& text) {
    const uint32_t members = std::min(kTpcs, b.launch.grid[0] / kDealRows);
    b.launch.srfs[7] |= members << kDealShift;
    b.launch.grid[0] = members;
    Cycles c;
    for (uint32_t i = 0u; i < members; ++i) c.add(simab::run_box(api, b, text, i, 1u));
    return c;
}

int compare(const tsim::Api& api, const char* a_o, const char* b_o, const Case& c, const std::vector<uint32_t>& mask,
            uint32_t seed) {
    const auto ta = tsim::elf_text(a_o), tb = tsim::elf_text(b_o);
    simab::Bench a, b;
    build(c, mask, seed, a);
    build(c, mask, seed, b);
    if (kVmask) {
        const int kinds = simab::add_vec(b, banz::core::softmax_step_kinds(mask, kMaskWords, c.bk), false);
        b.launch.tensors.push_back(simab::ten(kinds, tsim::Dt::I32, {c.tq}));
    }
    const Cycles ca = run_boxes(api, a, ta), cb = run_dealt(api, b, tb);
    size_t at = 0;
    const size_t n = simab::diff_bytes(a, b, &at);
    const bool ok = n == 0u && simab::clean(a) && simab::clean(b) && simab::written_bytes(a) > 0u;
    std::printf("case %s seed %u bk %u slowest A=%llu B=%llu ratio=%.3f mean A=%llu B=%llu diff_bytes=%zu %s\n", c.name,
                seed, c.bk, (unsigned long long)ca.slowest, (unsigned long long)cb.slowest,
                double(cb.slowest) / double(ca.slowest), (unsigned long long)ca.sum / kTpcs,
                (unsigned long long)cb.sum / kTpcs, n, ok ? "EQUAL" : "DIFF");
    if (n != 0u) std::printf("    first diff region %zu byte %zu\n", at >> 32, at & 0xFFFFFFFFu);
    return ok ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 1) {
        for (const Case& c : kCases) std::printf("%s\n", c.name);
        return 0;
    }
    if (argc != 6) {
        std::fprintf(stderr, "usage: test_softmax_deal <libtpcsim.so> <A.o> <B.o> <case | mask file> <seed>\n");
        return 2;
    }
    const uint32_t seed = uint32_t(std::atoi(argv[5]));
    Case c{argv[4], 16u, 128u, 1024u, 0u, 0u, 0u, Edge::kPlain};
    std::vector<uint32_t> mask;
    const auto* known = std::find_if(std::begin(kCases), std::end(kCases),
                                     [&](const Case& k) { return std::strcmp(k.name, argv[4]) == 0; });
    if (known != std::end(kCases)) {
        c = *known;
        std::mt19937 g(seed * 131u + c.bk + c.row0);
        mask = union_mask(c, g);
    } else if (!file_mask(argv[4], mask, c.bk)) {
        std::fprintf(stderr, "unknown case %s\n", argv[4]);
        return 2;
    }
    tsim::Api api;
    api.load(argv[1]);
    return compare(api, argv[2], argv[3], c, mask, seed);
}
