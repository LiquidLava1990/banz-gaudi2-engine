// Simulator A/B of the attention merge (mode 3 of banz_mme_prefill_flash_sink_bf16): A is the live build, B a
// faster build of the same kernel (BANZ_TPC_VARIANTS=banz_mme_prefill_flash_sink_bf16:<B>), on the tensors and scalars
// the DeepSeek hosts set (engine/include/banz/core/attention/mme_attn.hpp emit_merge*: o {512, m}, ml {4, m}, o_acc {512, m}, ml_acc
// {2, m}, out BF16 {512, 16, rows}, sink {16}; srfs {3, flags, 0, 0, 16, q_start, 0, rows, 0...}; m = bq x 16 rows in
// boxes of ceil(m / 24)). Shapes from the [PROF_MA] lines of the core 14b long run: prompt pieces bq 128 (2,048 rows,
// boxes of 86, last 70, q chunks 0 to 1,920), wide steps bq 16 (256 rows, boxes of 11, last 3, rows 128), and the
// direct decode's merge (engine/include/banz/core/attention/dd_mme_attn.hpp make_merge_op: reset, finalize and sink in one, 6 rows).
// Kinds first (reset), middle, last (finalize and sink), only (all three). Inputs hold tokens with no key in the tile
// (most tokens at long history), tokens with no old output, NaN, infinities, signed zeros, equal tops, the largest
// and smallest values. Every byte of every writable region must match, guards and regions included.
//
// usage: test_merge <libtpcsim.so> <A.o> <B.o> <case> <seed>   (no arguments: list the case names)
#include <cmath>
#include <cstdlib>
#include <limits>
#include <random>

#include "../sim_ab.hpp"

namespace {

constexpr uint32_t kDim = 512u, kHeads = 16u, kTpcs = 24u;
constexpr uint32_t kReset = 1u << 10, kFinal = 1u << 11, kSink = 1u << 16;
constexpr float kInf = std::numeric_limits<float>::infinity();
constexpr float kNan = std::numeric_limits<float>::quiet_NaN();

struct Shape {
    uint32_t bq, rows, q_start;  // tokens a chunk, srf rows (t_q, the out tensor's tokens), the chunk's first token
};

constexpr Shape kPiece0{128u, 2048u, 0u}, kPieceMid{128u, 2048u, 640u}, kPieceEnd{128u, 2048u, 1920u};
constexpr Shape kWide0{16u, 128u, 0u}, kWideEnd{16u, 128u, 112u}, kDecode{6u, 6u, 0u};

enum class Edge { kPlain, kFar, kSparse, kOdd, kExtreme, kEqualTops };

struct Case {
    const char* name;
    Shape sh;
    uint32_t flags;
    Edge edge;
};

const Case kCases[] = {
    {"piece_first", kPiece0, kReset, Edge::kPlain},
    {"piece_middle", kPieceMid, 0u, Edge::kPlain},
    {"piece_middle_far", kPieceMid, 0u, Edge::kFar},
    {"piece_middle_sparse", kPieceMid, 0u, Edge::kSparse},
    {"piece_last", kPieceEnd, kFinal | kSink, Edge::kPlain},
    {"piece_last_sparse", kPieceEnd, kFinal | kSink, Edge::kSparse},
    {"piece_only", kPiece0, kReset | kFinal | kSink, Edge::kPlain},
    {"piece_first_odd", kPieceMid, kReset, Edge::kOdd},
    {"piece_middle_odd", kPieceMid, 0u, Edge::kOdd},
    {"piece_last_odd", kPieceEnd, kFinal | kSink, Edge::kOdd},
    {"piece_only_odd", kPiece0, kReset | kFinal | kSink, Edge::kOdd},
    {"piece_middle_extreme", kPieceMid, 0u, Edge::kExtreme},
    {"piece_last_extreme", kPieceEnd, kFinal | kSink, Edge::kExtreme},
    {"piece_middle_equal_tops", kPieceMid, 0u, Edge::kEqualTops},
    {"piece_last_equal_tops", kPieceEnd, kFinal | kSink, Edge::kEqualTops},
    {"wide_first", kWide0, kReset, Edge::kPlain},
    {"wide_middle_sparse", kWide0, 0u, Edge::kSparse},
    {"wide_last", kWideEnd, kFinal | kSink, Edge::kPlain},
    {"wide_last_odd", kWideEnd, kFinal | kSink, Edge::kOdd},
    {"wide_only_extreme", kWideEnd, kReset | kFinal | kSink, Edge::kExtreme},
    {"decode_only", kDecode, kReset | kFinal | kSink, Edge::kPlain},
    {"decode_only_odd", kDecode, kReset | kFinal | kSink, Edge::kOdd},
};

uint32_t m_of(const Case& c) { return c.sh.bq * kHeads; }

struct Rng {
    std::mt19937 g;
    float n() { return std::normal_distribution<float>(0.0f, 1.0f)(g); }
    float uni(float lo, float hi) { return std::uniform_real_distribution<float>(lo, hi)(g); }
};

float bits_f(uint32_t u) {
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// Row r = token * 16 + head. A sparse tile leaves 2 of 3 tokens without a key (long history: a token picks about 28
// keys of a 1,024 key union tile); every other tile leaves every 7th token without one.
bool empty_tile(const Case& c, uint32_t r) {
    const uint32_t t = r / kHeads;
    return c.edge == Edge::kSparse ? t % 3u != 0u : t % 7u == 3u;
}
bool empty_old(uint32_t r) { return (r / kHeads) % 11u == 5u; }

float out_val(const Case& c, Rng& rg, size_t i, uint32_t salt) {
    if (i % (97u + salt) == 3u) return -0.0f;
    if (c.edge == Edge::kOdd && i % 4099u == 17u + salt) return (salt & 1u) ? -kInf : kInf;
    if (c.edge == Edge::kExtreme && i % 211u == 9u + salt) return (i & 1u) ? 3.0e38f : -bits_f(0x00000003u);
    return rg.n();
}

float gain(const Case& c) { return c.edge == Edge::kFar ? 400.0f : 6.0f; }

void ml_tile(const Case& c, Rng& rg, std::vector<float>& v, uint32_t r) {
    float* m = &v[size_t(r) * 4u];
    const bool none = empty_tile(c, r) || (c.edge == Edge::kOdd && r % 37u == 4u);
    m[0] = none ? -1.0e30f : rg.uni(-gain(c), gain(c));
    m[1] = none ? 0.0f : rg.uni(0.5f, 40.0f);
    m[2] = 1.0f;
    m[3] = none ? 0.0f : 1.0f;
    if (c.edge == Edge::kOdd && r % 53u == 9u) m[1] = kNan;
    if (c.edge == Edge::kOdd && r % 106u == 9u) m[0] = -kNan;  // two NaNs in one row
    if (c.edge == Edge::kOdd && r % 61u == 2u) m[1] = -0.0f;
    if (c.edge == Edge::kExtreme && r % 5u == 1u) m[1] = r % 2u ? 3.0e38f : bits_f(0x00000001u);
    if (c.edge == Edge::kExtreme && r % 7u == 2u && !none) m[0] = r % 2u ? 120.0f : -120.0f;
}

void ml_old(const Case& c, Rng& rg, std::vector<float>& v, const std::vector<float>& t, uint32_t r) {
    float* m = &v[size_t(r) * 2u];
    const bool none = empty_old(r) || (c.edge == Edge::kOdd && r % 41u == 7u);
    m[0] = none ? -1.0e30f : rg.uni(-gain(c), gain(c));
    m[1] = none ? 0.0f : rg.uni(0.5f, 60.0f);
    if ((c.edge == Edge::kOdd && r % 29u == 3u) || c.edge == Edge::kEqualTops) m[0] = t[size_t(r) * 4u];
    if (c.edge == Edge::kOdd && r % 67u == 5u) m[0] = kInf;
    if (c.edge == Edge::kExtreme && r % 3u == 0u) m[1] = r % 2u ? 3.0e38f : bits_f(0x00000002u);
}

void build(const Case& c, uint32_t seed, simab::Bench& b) {
    using tsim::Dt;
    const uint32_t m = m_of(c);
    Rng rg{std::mt19937(101u + seed * 7919u + c.flags + uint32_t(c.edge) * 131u + m + c.sh.q_start)};
    std::vector<float> o(size_t(kDim) * m), oa(size_t(kDim) * m), t(size_t(4) * m), a(size_t(2) * m), sink(kHeads);
    for (size_t i = 0; i < o.size(); ++i) o[i] = out_val(c, rg, i, 0u);
    for (size_t i = 0; i < oa.size(); ++i) oa[i] = out_val(c, rg, i, 1u);
    for (uint32_t r = 0; r < m; ++r) ml_tile(c, rg, t, r);
    for (uint32_t r = 0; r < m; ++r) ml_old(c, rg, a, t, r);
    for (auto& s : sink) s = 3.0f * rg.n();
    if (c.edge == Edge::kOdd) sink[5] = -0.0f;
    const int r0 = simab::add_vec(b, o, false), r1 = simab::add_vec(b, t, false);
    const int r2 = simab::add_vec(b, oa, true), r3 = simab::add_vec(b, a, true), r6 = simab::add_vec(b, sink, false);
    const int r4 = simab::add_out(b, size_t(kDim) * kHeads * c.sh.rows * 2u);
    const int rd = b.mem.add(64u, false, 0);
    b.launch.tensors = {simab::ten(r0, Dt::F32, {kDim, m}), simab::ten(r1, Dt::F32, {4u, m}),
                        simab::ten(r2, Dt::F32, {kDim, m}), simab::ten(r3, Dt::F32, {2u, m}),
                        simab::ten(r4, Dt::BF16, {kDim, kHeads, c.sh.rows}), simab::ten(rd, Dt::F32, {1u, 1u}),
                        simab::ten(r6, Dt::F32, {kHeads}), simab::ten(rd, Dt::F32, {1u, 1u})};
    b.launch.srfs = {3u, c.flags, 0u, 0u, kHeads, c.sh.q_start, 0u, c.sh.rows, 0u, 0u, 0u, 0u, 0u};
    b.launch.grid = {m, 1u, 1u, 1u, 1u};
}

// One box of the launch on both builds; prints the case line the verdict counts. A finalize writes out; the other
// kinds write only the running o_acc and ml_acc.
bool compare_box(const tsim::Api& api, const std::vector<uint8_t>& ta, const std::vector<uint8_t>& tb, const Case& c,
                 uint32_t seed, uint32_t first, uint32_t count) {
    simab::Bench a, b;
    build(c, seed, a);
    build(c, seed, b);
    const uint64_t na = simab::run_box(api, a, ta, first, count), nb = simab::run_box(api, b, tb, first, count);
    size_t at = 0;
    const size_t n = simab::diff_bytes(a, b, &at);
    const bool wrote = (simab::written_bytes(a) > 0u) == ((c.flags & kFinal) != 0u);
    const bool ok = n == 0u && simab::clean(a) && simab::clean(b) && wrote;
    std::printf("case %s seed %u box %u+%u cycles A=%llu B=%llu ratio=%.3f diff_bytes=%zu %s\n", c.name, seed, first,
                count, (unsigned long long)na, (unsigned long long)nb, double(nb) / double(na), n,
                ok ? "EQUAL" : "DIFF");
    if (n != 0u) std::printf("    first diff region %zu byte %zu\n", at >> 32, at & 0xFFFFFFFFu);
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 1) {
        for (const Case& c : kCases) std::printf("%s\n", c.name);
        return 0;
    }
    if (argc != 6) {
        std::fprintf(stderr, "usage: test_merge <libtpcsim.so> <A.o> <B.o> <case> <seed>\n");
        return 2;
    }
    const Case* c = nullptr;
    for (const Case& k : kCases) c = std::strcmp(k.name, argv[4]) == 0 ? &k : c;
    if (c == nullptr) {
        std::fprintf(stderr, "unknown case %s\n", argv[4]);
        return 2;
    }
    tsim::Api api;
    api.load(argv[1]);
    const auto ta = tsim::elf_text(argv[2]), tb = tsim::elf_text(argv[3]);
    const uint32_t seed = uint32_t(std::atoi(argv[5])), m = m_of(*c), box = (m + kTpcs - 1u) / kTpcs;
    const uint32_t boxes = (m + box - 1u) / box;
    const uint32_t firsts[] = {0u, (boxes / 4u) * box, (boxes - 1u) * box};
    bool ok = true;
    for (uint32_t f : firsts) ok = compare_box(api, ta, tb, *c, seed, f, std::min(box, m - f)) && ok;
    return ok ? 0 : 1;
}
