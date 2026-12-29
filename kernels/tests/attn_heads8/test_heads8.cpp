// Simulator bit check of the matrix attention's softmax and merge kernels at 8 heads a card (TP8). The reference is the
// same kernel at 16 heads, the launch TP4 runs on cards: every 8-head row (token t, head h) has a 16-head twin row
// (t, h) with the same inputs and the same sink of head h, and rows of heads 8 to 15 hold other values. The kernels
// find a row's token as row / heads and its head as row % heads, so every output byte of a twin pair must match: P and
// ml of the softmax (banz_mme_dsa_softmax_bf16 and its 4 heads a pass build), o_acc, ml_acc and the finalized BF16
// out [512, heads, rows] of the merge (banz_mme_prefill_flash_sink_bf16 mode 3). Shapes as the core attention sets
// them (core/attention/mme_attn.hpp emit_softmax* and emit_merge*): prompt pieces bq 128, wide steps bq 16, the
// decode merge of 6 rows. Correctness only: the cycles of a simulator are no speed claim. The merge's bytes also
// change with the box split at 16 heads alone (geom), so its cases are a diagnosis (sim_check.sh merge), not a check.
//
// usage: test_heads8 <libtpcsim.so> <softmax.o> <softmax4.o> <merge.o> <case> <seed> [control|geom]
//   control: the 8-head softmax launch passes 16 heads (the old constant); some byte must differ (merge cases stay
//   as they are, so their out stays inside its tensor).
//   geom: both launches at 16 heads, only the box split differs.
//   no arguments: list the case names
#include <cmath>
#include <cstdlib>
#include <limits>
#include <random>

#include "../sim_ab.hpp"

namespace {

constexpr uint32_t kTpcs = 24u, kDim = 512u, kHeads = 8u, kRefHeads = 16u, kMaskWords = 32u;
// Heads of the launch under test: 8, or 16 in the geom mode (both launches at 16 heads, only the box split differs).
uint32_t g_heads_x = kHeads;
constexpr uint32_t kReset = 1u << 10, kFinal = 1u << 11, kSink = 1u << 16;

enum class Kernel { kSoftmax, kSoftmax4, kMerge };

struct Case {
    const char* name;
    Kernel      kernel;
    uint32_t    tq;       // tokens a chunk (bq)
    uint32_t    bk;       // softmax: keys in the tile
    uint32_t    keep_pm;  // softmax: per mille of keys a token picks
    uint32_t    flags;    // merge: reset, finalize, sink
    uint32_t    q_start;  // merge: the chunk's first token
    uint32_t    rows;     // merge: tokens of the out tensor
    bool        odd;      // NaN, infinities, signed zeros, empty tokens
};

const Case kCases[] = {
    {"softmax_piece_1024_43", Kernel::kSoftmax, 128u, 1024u, 430u, 0u, 0u, 0u, false},
    {"softmax_piece_512_all", Kernel::kSoftmax, 128u, 512u, 1000u, 0u, 0u, 0u, false},
    {"softmax_wide_1024_21", Kernel::kSoftmax, 16u, 1024u, 210u, 0u, 0u, 0u, false},
    {"softmax_piece_odd_768_43", Kernel::kSoftmax, 128u, 768u, 430u, 0u, 0u, 0u, true},
    {"softmax4_piece_1024_43", Kernel::kSoftmax4, 128u, 1024u, 430u, 0u, 0u, 0u, false},
    {"softmax4_wide_512_21", Kernel::kSoftmax4, 16u, 512u, 210u, 0u, 0u, 0u, false},
    {"softmax4_piece_odd_1024_27", Kernel::kSoftmax4, 128u, 1024u, 27u, 0u, 0u, 0u, true},
    {"merge_piece_first", Kernel::kMerge, 128u, 0u, 0u, kReset, 0u, 2048u, false},
    {"merge_piece_middle", Kernel::kMerge, 128u, 0u, 0u, 0u, 640u, 2048u, false},
    {"merge_piece_last", Kernel::kMerge, 128u, 0u, 0u, kFinal | kSink, 1920u, 2048u, false},
    {"merge_piece_only_odd", Kernel::kMerge, 128u, 0u, 0u, kReset | kFinal | kSink, 0u, 2048u, true},
    {"merge_wide_last", Kernel::kMerge, 16u, 0u, 0u, kFinal | kSink, 112u, 128u, false},
    {"merge_decode_only", Kernel::kMerge, 6u, 0u, 0u, kReset | kFinal | kSink, 0u, 6u, false},
};

// The values of one row (token t, head h, input `what`) depend on nothing else, so both launches build a twin alike.
std::mt19937 row_rng(uint32_t seed, uint32_t t, uint32_t h, uint32_t what) {
    return std::mt19937(seed * 7919u + t * 131071u + h * 8191u + what * 524287u + 17u);
}

float value(std::mt19937& g, bool odd, size_t i, float sd) {
    const float inf = std::numeric_limits<float>::infinity();
    if (odd && i % 997u == 11u) return std::numeric_limits<float>::quiet_NaN();
    if (odd && i % 1499u == 7u) return (i & 1u) ? inf : -inf;
    if (i % 89u == 3u) return -0.0f;
    return std::normal_distribution<float>(0.0f, sd)(g);
}

uint32_t scale_bits() {
    const float s = 1.4426950408889634f / std::sqrt(512.0f);
    uint32_t u;
    std::memcpy(&u, &s, 4);
    return u;
}

// Output regions a launch writes, and the heads of its layout.
struct Outs {
    uint32_t heads = 0u;
    int      a = -1, b = -1, out = -1;  // softmax: P, ml. merge: o_acc, ml_acc, out
};

Outs build_softmax(const Case& c, uint32_t seed, uint32_t heads, uint32_t heads_srf, simab::Bench& b) {
    using tsim::Dt;
    const uint32_t rows = c.tq * heads;
    std::vector<float> s(size_t(c.bk) * rows);
    for (uint32_t r = 0; r < rows; ++r) {
        const uint32_t t = r / heads, h = r % heads;
        std::mt19937   g = row_rng(seed, t, h, 0u);
        const size_t   at = (size_t(t) * kRefHeads + h) * c.bk;  // the same edge values in both twins
        for (uint32_t k = 0; k < c.bk; ++k) s[size_t(r) * c.bk + k] = value(g, c.odd, at + k, 12.0f);
    }
    std::vector<uint32_t> m(size_t(kMaskWords) * c.tq, 0u);
    for (uint32_t t = 0; t < c.tq; ++t) {
        std::mt19937 g = row_rng(seed, t, 99u, 1u);
        const bool empty = c.odd && t == 7u;
        for (uint32_t k = 0; k < c.bk && !empty; ++k) {
            if (c.keep_pm >= 1000u || g() % 1000u < c.keep_pm) m[size_t(t) * kMaskWords + k / 32u] |= 1u << (k & 31u);
        }
    }
    Outs o{heads};
    const int r0 = simab::add_vec(b, s, false), r1 = simab::add_vec(b, m, false);
    o.a = simab::add_out(b, size_t(c.bk) * rows * 2u);
    o.b = simab::add_out(b, size_t(4) * rows * 4u);
    b.launch.tensors = {simab::ten(r0, Dt::F32, {c.bk, rows}), simab::ten(r1, Dt::I32, {kMaskWords, c.tq}),
                        simab::ten(o.a, Dt::BF16, {c.bk, rows}), simab::ten(o.b, Dt::F32, {4u, rows})};
    b.launch.srfs = {c.bk, 0u, 0u, c.tq, c.bk, 0u, heads_srf, 0u, scale_bits()};
    b.launch.grid = {rows, 1u, 1u, 1u, 1u};
    return o;
}

// One merge input row of `width` floats per row of the layout; ml rows mark a token with no key (or no old output).
std::vector<float> merge_rows(const Case& c, uint32_t seed, uint32_t heads, uint32_t what, uint32_t width) {
    const uint32_t m = c.tq * heads;
    std::vector<float> v(size_t(width) * m);
    for (uint32_t r = 0; r < m; ++r) {
        const uint32_t t = r / heads;
        std::mt19937   g = row_rng(seed, t, r % heads, what);
        float*         p = &v[size_t(r) * width];
        for (uint32_t i = 0; i < width; ++i) p[i] = value(g, c.odd, i + what, 1.0f);
        const bool none = (what == 3u && t % 7u == 3u) || (what == 5u && t % 11u == 5u);
        if (width == 4u) { p[0] = none ? -1.0e30f : 6.0f * p[0]; p[1] = none ? 0.0f : 20.0f + std::fabs(p[1]);
                           p[2] = 1.0f; p[3] = none ? 0.0f : 1.0f; }
        if (width == 2u) { p[0] = none ? -1.0e30f : 6.0f * p[0]; p[1] = none ? 0.0f : 30.0f + std::fabs(p[1]); }
    }
    return v;
}

Outs build_merge(const Case& c, uint32_t seed, uint32_t heads, simab::Bench& b) {
    using tsim::Dt;
    const uint32_t m = c.tq * heads;
    std::vector<float> sink(heads);
    for (uint32_t h = 0; h < heads; ++h) {
        std::mt19937 g = row_rng(seed, 0u, h, 6u);
        sink[h] = (c.odd && h == 5u) ? -0.0f : 3.0f * std::normal_distribution<float>(0.0f, 1.0f)(g);
    }
    Outs o{heads};
    const int r0 = simab::add_vec(b, merge_rows(c, seed, heads, 2u, kDim), false);
    const int r1 = simab::add_vec(b, merge_rows(c, seed, heads, 3u, 4u), false);
    o.a = simab::add_vec(b, merge_rows(c, seed, heads, 4u, kDim), true);
    o.b = simab::add_vec(b, merge_rows(c, seed, heads, 5u, 2u), true);
    const int r6 = simab::add_vec(b, sink, false);
    o.out = simab::add_out(b, size_t(kDim) * heads * c.rows * 2u);
    const int rd = b.mem.add(64u, false, 0);
    b.launch.tensors = {simab::ten(r0, Dt::F32, {kDim, m}), simab::ten(r1, Dt::F32, {4u, m}),
                        simab::ten(o.a, Dt::F32, {kDim, m}), simab::ten(o.b, Dt::F32, {2u, m}),
                        simab::ten(o.out, Dt::BF16, {kDim, heads, c.rows}), simab::ten(rd, Dt::F32, {1u, 1u}),
                        simab::ten(r6, Dt::F32, {heads}), simab::ten(rd, Dt::F32, {1u, 1u})};
    b.launch.srfs = {3u, c.flags, 0u, 0u, heads, c.q_start, 0u, c.rows, 0u, 0u, 0u, 0u, 0u};
    b.launch.grid = {m, 1u, 1u, 1u, 1u};
    return o;
}

Outs build(const Case& c, uint32_t seed, uint32_t heads, bool control, simab::Bench& b) {
    if (c.kernel == Kernel::kMerge) return build_merge(c, seed, heads, b);
    return build_softmax(c, seed, heads, (control && heads == kHeads) ? kRefHeads : heads, b);
}

// Bytes of `len` at row offsets that differ between the 8-head launch x and the reference y.
size_t diff_at(const simab::Bench& x, const simab::Bench& y, int rx, int ry, size_t ox, size_t oy, size_t len) {
    const uint8_t* a = x.mem.regions[size_t(rx)].data() + ox;
    const uint8_t* b = y.mem.regions[size_t(ry)].data() + oy;
    size_t n = 0;
    for (size_t i = 0; i < len; ++i) n += a[i] != b[i] ? 1u : 0u;
    return n;
}

// Every output byte of the twin rows [first, first + count) of the 8-head launch against the reference.
// The first differing part is printed (row, token, head, part).
size_t diff_twins(const Case& c, const simab::Bench& x, const Outs& ox, const simab::Bench& y, const Outs& oy,
                  uint32_t first, uint32_t count) {
    size_t n = 0;
    bool   told = false;
    auto part = [&](const char* name, int rx, int ry, size_t ofx, size_t ofy, size_t len, uint32_t r) {
        const size_t d = diff_at(x, y, rx, ry, ofx, ofy, len);
        if (d != 0u && !told) {
            std::printf("    first diff row %u token %u head %u part %s bytes %zu\n", r, r / g_heads_x, r % g_heads_x, name, d);
            told = true;
        }
        n += d;
    };
    for (uint32_t r = first; r < first + count; ++r) {
        const uint32_t t = r / g_heads_x, h = r % g_heads_x, ry = t * kRefHeads + h;
        if (c.kernel != Kernel::kMerge) {
            part("P", ox.a, oy.a, size_t(r) * c.bk * 2u, size_t(ry) * c.bk * 2u, size_t(c.bk) * 2u, r);
            part("ml", ox.b, oy.b, size_t(r) * 16u, size_t(ry) * 16u, 16u, r);
            continue;
        }
        part("o_acc", ox.a, oy.a, size_t(r) * kDim * 4u, size_t(ry) * kDim * 4u, size_t(kDim) * 4u, r);
        part("ml_acc", ox.b, oy.b, size_t(r) * 8u, size_t(ry) * 8u, 8u, r);
        const size_t tok = size_t(c.q_start) + t;
        part("out", ox.out, oy.out, (tok * g_heads_x + h) * kDim * 2u, (tok * kRefHeads + h) * kDim * 2u,
             size_t(kDim) * 2u, r);
    }
    return n;
}

// One box of the 8-head launch and the reference rows of the same tokens; prints the case line the verdict counts.
bool check_box(const tsim::Api& api, const std::vector<uint8_t>& text, const Case& c, uint32_t seed, bool control,
               uint32_t first, uint32_t count) {
    simab::Bench x, y;
    const Outs ox = build(c, seed, g_heads_x, control, x), oy = build(c, seed, kRefHeads, control, y);
    const uint32_t t0 = first / g_heads_x, t1 = (first + count - 1u) / g_heads_x;
    simab::run_box(api, x, text, first, count);
    simab::run_box(api, y, text, t0 * kRefHeads, (t1 - t0 + 1u) * kRefHeads);
    const size_t n = diff_twins(c, x, ox, y, oy, first, count);
    const bool wants_out = c.kernel != Kernel::kMerge || (c.flags & kFinal) != 0u;
    const bool wrote = (simab::written_bytes(x) > 0u) == wants_out;
    const bool ok = n == 0u && simab::clean(x) && simab::clean(y) && wrote;
    std::printf("case %s seed %u box %u+%u heads %u against %u diff_bytes=%zu %s\n", c.name, seed, first, count,
                g_heads_x, kRefHeads, n, ok ? "EQUAL" : "DIFF");
    return ok;
}

const Case* find_case(const char* name) {
    for (const Case& k : kCases) {
        if (std::strcmp(k.name, name) == 0) return &k;
    }
    return nullptr;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 1) {
        for (const Case& c : kCases) std::printf("%s\n", c.name);
        return 0;
    }
    const Case* c = (argc == 7 || argc == 8) ? find_case(argv[5]) : nullptr;
    if (c == nullptr) {
        std::fprintf(stderr, "usage: test_heads8 <libtpcsim.so> <softmax.o> <softmax4.o> <merge.o> <case> <seed> "
                             "[control]\n");
        return 2;
    }
    const bool control = argc == 8 && std::strcmp(argv[7], "control") == 0;
    if (argc == 8 && std::strcmp(argv[7], "geom") == 0) g_heads_x = kRefHeads;
    tsim::Api api;
    api.load(argv[1]);
    const char* elf = c->kernel == Kernel::kSoftmax ? argv[2] : (c->kernel == Kernel::kSoftmax4 ? argv[3] : argv[4]);
    const auto     text = tsim::elf_text(elf);
    const uint32_t seed = uint32_t(std::atoi(argv[6])), rows = c->tq * g_heads_x, box = (rows + kTpcs - 1u) / kTpcs;
    const uint32_t boxes = (rows + box - 1u) / box;
    const uint32_t firsts[] = {0u, (boxes / 4u) * box, (boxes - 1u) * box};
    bool ok = true;
    for (uint32_t f : firsts) ok = check_box(api, text, *c, seed, control, f, std::min(box, rows - f)) && ok;
    return ok ? 0 : 1;
}
