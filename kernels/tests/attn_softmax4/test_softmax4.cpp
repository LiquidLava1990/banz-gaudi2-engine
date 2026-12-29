// Simulator A/B of the bitmask softmax (BANZ_ATTN_SOFTMAX4): A is the live build (banz_mme_dsa_softmax_bf16), B the
// 4 heads a pass build (banz_mme_dsa_softmax_quad_bf16), on the same S tile, key mask and scalars as the DeepSeek MME
// attention sets them (engine/include/banz/core/attention/mme_attn.hpp emit_softmax*: srfs {bk, 0, 0, bq, bk, 0, 16, 0, scale}, mask
// {32 words, bq}, grid m_tile = bq x 16 rows in boxes of ceil(m_tile / 24)). Shapes come from the [PROF_MA] lines of
// the core 14b long run (longconc/session/core14b): prompt pieces bq 128 (2,048 rows, boxes of 86, last 70), wide
// steps bq 16 (256 rows, boxes of 11, last 3); key tiles 128 to 1,024; a row picks 640 keys of a block union of about
// 1,500 keys at 2K history (43 percent of a tile), 15,000 to 24,000 at 32K (2.7 to 4.2 percent), 2,200 to 3,700 on
// wide steps (21 percent), every key on short steps. One Qwen4 sparse shape (8 query heads a KV head, causal) for the
// shared prefill dispatch. Every byte of P and ml must match, guards and regions included.
//
// usage: test_softmax4 <libtpcsim.so> <A.o> <B.o> <case> <seed>   (no arguments: list the case names)
#include <cmath>
#include <cstdlib>
#include <limits>
#include <random>

#include "../sim_ab.hpp"

namespace {

constexpr uint32_t kTpcs = 24u, kMaskWords = 32u;

struct Shape {
    uint32_t heads, tq, k_start, q_offset, t_kv, flags;  // t_kv 0: the tile length, as the DeepSeek host sets it
};

constexpr Shape kPiece{16u, 128u, 0u, 0u, 0u, 0u};       // prompt piece, bq 128
constexpr Shape kWide{16u, 16u, 0u, 0u, 0u, 0u};         // wide step, bq 16
constexpr Shape kQwen4{8u, 128u, 2560u, 3000u, 4096u, 1u};  // causal: the clip falls inside the tile

enum class Edge { kPlain, kOdd, kMaskedTokens, kTailFree, kExtreme, kEqual, kStaleBits };

struct Case {
    const char* name;
    Shape sh;
    uint32_t bk;       // keys in the tile
    uint32_t keep_pm;  // per mille of keys a token picks (1000 = all)
    Edge edge;
};

const Case kCases[] = {
    {"piece_2k_1024_43", kPiece, 1024u, 430u, Edge::kPlain},
    {"piece_2k_512_43", kPiece, 512u, 430u, Edge::kPlain},
    {"piece_16k_1024_4.2", kPiece, 1024u, 42u, Edge::kPlain},
    {"piece_32k_1024_2.7", kPiece, 1024u, 27u, Edge::kPlain},
    {"piece_32k_768_2.7", kPiece, 768u, 27u, Edge::kPlain},
    {"piece_32k_384_2.7", kPiece, 384u, 27u, Edge::kPlain},
    {"piece_32k_256_4.2", kPiece, 256u, 42u, Edge::kPlain},
    {"piece_32k_128_2.7", kPiece, 128u, 27u, Edge::kPlain},
    {"piece_all_1024", kPiece, 1024u, 1000u, Edge::kPlain},
    {"piece_all_128", kPiece, 128u, 1000u, Edge::kPlain},
    {"piece_odd_1024_43", kPiece, 1024u, 430u, Edge::kOdd},
    {"piece_masked_tokens_1024_2.7", kPiece, 1024u, 27u, Edge::kMaskedTokens},
    {"piece_tail_free_768_4.2", kPiece, 768u, 42u, Edge::kTailFree},
    {"piece_extreme_1024_43", kPiece, 1024u, 430u, Edge::kExtreme},
    {"piece_equal_1024_43", kPiece, 1024u, 430u, Edge::kEqual},
    {"piece_equal_all_512", kPiece, 512u, 1000u, Edge::kEqual},
    {"piece_stale_bits_512_43", kPiece, 512u, 430u, Edge::kStaleBits},
    {"wide_1024_21", kWide, 1024u, 210u, Edge::kPlain},
    {"wide_512_21", kWide, 512u, 210u, Edge::kPlain},
    {"wide_all_256", kWide, 256u, 1000u, Edge::kPlain},
    {"wide_odd_768_21", kWide, 768u, 210u, Edge::kOdd},
    {"wide_masked_tokens_1024_21", kWide, 1024u, 210u, Edge::kMaskedTokens},
    {"wide_extreme_384_21", kWide, 384u, 210u, Edge::kExtreme},
    {"qwen4_1024_25", kQwen4, 1024u, 250u, Edge::kPlain},
    {"qwen4_odd_512_25", kQwen4, 512u, 250u, Edge::kOdd},
};

uint32_t rows_of(const Case& c) { return c.sh.tq * c.sh.heads; }
uint32_t mask_words(const Case& c) { return c.sh.k_start == 0u ? kMaskWords : (c.sh.k_start + c.bk) / 32u; }

uint32_t scale_bits() {
    const float s = 1.4426950408889634f / std::sqrt(512.0f);
    uint32_t u;
    std::memcpy(&u, &s, 4);
    return u;
}

float bits_f(uint32_t u) {
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// Very large, very small (subnormal) and infinite values in a normal spread.
float extreme(std::mt19937& g, size_t i) {
    static const float kVals[] = {std::numeric_limits<float>::max(), -std::numeric_limits<float>::max(),
                                  bits_f(0x00000001u), -bits_f(0x007FFFFFu), 3.0e38f, -3.0e38f,
                                  std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity()};
    if (i % 23u == 4u) return kVals[(i / 23u) % 8u];
    return std::normal_distribution<float>(0.0f, 12.0f)(g);
}

float score(const Case& c, std::mt19937& g, size_t i) {
    const float inf = std::numeric_limits<float>::infinity();
    if (c.edge == Edge::kExtreme) return extreme(g, i);
    if (c.edge == Edge::kEqual) return 2.5f;
    if (c.edge == Edge::kOdd && i % 997u == 11u) return std::numeric_limits<float>::quiet_NaN();
    if (c.edge == Edge::kOdd && i % 1499u == 7u) return (i & 1u) ? inf : -inf;
    if (i % 89u == 3u) return -0.0f;
    if (i % 131u == 5u) return 0.0f;
    return std::normal_distribution<float>(0.0f, 12.0f)(g);
}

bool token_empty(const Case& c, uint32_t t) {
    if (c.edge == Edge::kOdd) return t == 7u;
    return c.edge == Edge::kMaskedTokens && t % 3u == 1u;
}

// Bit k of word (k >> 5) of token t: key k picked by token t. Bits past the tile stay 0 unless the case plants stale
// ones; a not full last tile leaves its last 68 keys unpicked by every token.
std::vector<uint32_t> mask(const Case& c, std::mt19937& g) {
    const uint32_t w = mask_words(c), tq = c.sh.tq, keys = c.sh.k_start + c.bk;
    const uint32_t pickable = c.edge == Edge::kTailFree ? keys - 68u : keys;
    std::vector<uint32_t> m(size_t(w) * tq, 0u);
    for (uint32_t t = 0; t < tq; ++t)
        for (uint32_t k = 0; k < w * 32u; ++k) {
            const bool stale = k >= keys && c.edge == Edge::kStaleBits && (g() & 1u) != 0u;
            const bool pick = k < pickable && (c.keep_pm >= 1000u || (g() % 1000u) < c.keep_pm);
            if (stale || (pick && !token_empty(c, t))) m[size_t(t) * w + k / 32u] |= 1u << (k & 31u);
        }
    return m;
}

void build(const Case& c, uint32_t seed, simab::Bench& b) {
    using tsim::Dt;
    const uint32_t rows = rows_of(c), t_kv = c.sh.t_kv ? c.sh.t_kv : c.bk;
    std::mt19937 g(77u + seed * 7919u + c.bk + c.keep_pm + c.sh.heads + uint32_t(c.edge) * 131u + c.sh.tq);
    std::vector<float> s(size_t(c.bk) * rows);
    for (size_t i = 0; i < s.size(); ++i) s[i] = score(c, g, i);
    const int r0 = simab::add_vec(b, s, false), r1 = simab::add_vec(b, mask(c, g), false);
    const int r2 = simab::add_out(b, size_t(c.bk) * rows * 2u), r3 = simab::add_out(b, size_t(4) * rows * 4u);
    b.launch.tensors = {simab::ten(r0, Dt::F32, {c.bk, rows}), simab::ten(r1, Dt::I32, {mask_words(c), c.sh.tq}),
                        simab::ten(r2, Dt::BF16, {c.bk, rows}), simab::ten(r3, Dt::F32, {4u, rows})};
    b.launch.srfs = {c.bk, c.sh.k_start, 0u, c.sh.tq, t_kv, c.sh.q_offset, c.sh.heads, c.sh.flags, scale_bits()};
    b.launch.grid = {rows, 1u, 1u, 1u, 1u};
}

// One box of the launch on both builds; prints the case line the verdict counts.
bool compare_box(const tsim::Api& api, const std::vector<uint8_t>& ta, const std::vector<uint8_t>& tb, const Case& c,
                 uint32_t seed, uint32_t first, uint32_t count) {
    simab::Bench a, b;
    build(c, seed, a);
    build(c, seed, b);
    const uint64_t na = simab::run_box(api, a, ta, first, count), nb = simab::run_box(api, b, tb, first, count);
    size_t at = 0;
    const size_t n = simab::diff_bytes(a, b, &at);
    const bool ok = n == 0u && simab::clean(a) && simab::clean(b) && simab::written_bytes(a) > 0u;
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
        std::fprintf(stderr, "usage: test_softmax4 <libtpcsim.so> <A.o> <B.o> <case> <seed>\n");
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
    const uint32_t seed = uint32_t(std::atoi(argv[5])), rows = rows_of(*c), box = (rows + kTpcs - 1u) / kTpcs;
    const uint32_t firsts[] = {0u, 5u * box, (kTpcs - 1u) * box};
    bool ok = true;
    for (uint32_t f : firsts) ok = compare_box(api, ta, tb, *c, seed, f, std::min(box, rows - f)) && ok;
    return ok ? 0 : 1;
}
