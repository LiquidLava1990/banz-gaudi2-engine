// Simulator A/B of the prompt attention merge (mode 3) at Qwen4's launch shapes: A is the core's row by row merge
// (banz_mme_prefill_flash_sink_bf16), B its four row build (banz_mme_prefill_flash_sink_r4_bf16), sink flag off. Tensors and scalars as the core prompt flash dispatch
// sets them for a merge (engine/include/banz/core/attention/prefill_flash_dispatch.hpp emit_merge): o tile {256, m},
// ml tile {4, m}, o_acc {256, m}, ml_acc {2, m}, out BF16 {256, Hq, Tq} token major, srfs {3, flags, 0, 0, q_per_kv,
// q_start, 0, t_q, t_kv, q_offset, kv_head, 0, 0}; m = bq x q_per_kv rows (row r = token r / q_per_kv, head
// kv_head * q_per_kv + r % q_per_kv) in boxes of ceil(m / 24). Shapes: one card (16 query heads, 2 key heads, 8 a
// group, both groups), its pictures (16 heads, each with keys of its own) and four cards (4 query heads, 1 key head), query blocks of 128 and 64 tokens, a last block past
// the prompt end. Kinds first (reset), middle, last (finalize), only (reset and finalize). Every byte of every writable
// region must match, guards included. The control gives B the sink flag with sinks set on finalize kinds: it must differ.
//
// usage: test_merge_q4 <libtpcsim.so> <A.o> <B.o> <case> <seed> [control]   (no arguments: list the case names)
#include <cmath>
#include <cstdlib>
#include <limits>
#include <random>

#include "../sim_ab.hpp"

namespace {

constexpr uint32_t kDim = 256u, kTpcs = 24u;
constexpr uint32_t kReset = 1u << 10, kFinal = 1u << 11, kSink = 1u << 16;
constexpr float kInf = std::numeric_limits<float>::infinity();
constexpr float kNan = std::numeric_limits<float>::quiet_NaN();

struct Shape {
    uint32_t hq, qpk, kv_head, bq, t_q, q_start;  // query heads, heads a key head, key head, block, prompt, block start
};

constexpr Shape kOne0{16u, 8u, 0u, 128u, 2048u, 0u}, kOne1{16u, 8u, 1u, 128u, 2048u, 896u};
constexpr Shape kOneEnd{16u, 8u, 1u, 128u, 1000u, 896u}, kOne64{16u, 8u, 0u, 64u, 2048u, 1984u};
constexpr Shape kFour0{4u, 4u, 0u, 128u, 2048u, 0u}, kFourEnd{4u, 4u, 0u, 128u, 1000u, 896u};

constexpr Shape kEye{16u, 1u, 5u, 128u, 1024u, 256u}, kEyeEnd{16u, 1u, 15u, 128u, 1000u, 896u};

enum class Edge { kPlain, kFar, kMasked, kOdd, kEqualTops };

struct Case {
    const char* name;
    Shape sh;
    uint32_t flags;
    Edge edge;
};

const Case kCases[] = {
    {"one_first", kOne0, kReset, Edge::kPlain},
    {"one_middle", kOne1, 0u, Edge::kPlain},
    {"one_middle_far", kOne1, 0u, Edge::kFar},
    {"one_middle_masked", kOne1, 0u, Edge::kMasked},
    {"one_last", kOne1, kFinal, Edge::kPlain},
    {"one_last_masked", kOne1, kFinal, Edge::kMasked},
    {"one_only", kOne0, kReset | kFinal, Edge::kPlain},
    {"one_last_past_end", kOneEnd, kFinal, Edge::kPlain},
    {"one_only_past_end", kOneEnd, kReset | kFinal, Edge::kMasked},
    {"one_last_odd", kOne1, kFinal, Edge::kOdd},
    {"one_middle_odd", kOne1, 0u, Edge::kOdd},
    {"one_last_equal_tops", kOne1, kFinal, Edge::kEqualTops},
    {"one_bq64_last", kOne64, kFinal, Edge::kPlain},
    {"one_bq64_middle", kOne64, 0u, Edge::kMasked},
    {"eye_first", kEye, kReset, Edge::kPlain},
    {"eye_middle", kEye, 0u, Edge::kPlain},
    {"eye_last", kEye, kFinal, Edge::kPlain},
    {"eye_only_past_end", kEyeEnd, kReset | kFinal, Edge::kPlain},
    {"four_first", kFour0, kReset, Edge::kPlain},
    {"four_last", kFour0, kFinal, Edge::kPlain},
    {"four_only_past_end", kFourEnd, kReset | kFinal, Edge::kPlain},
    {"four_last_odd", kFourEnd, kFinal, Edge::kOdd},
};

uint32_t m_of(const Case& c) { return c.sh.bq * c.sh.qpk; }

struct Rng {
    std::mt19937 g;
    float n() { return std::normal_distribution<float>(0.0f, 1.0f)(g); }
    float uni(float lo, float hi) { return std::uniform_real_distribution<float>(lo, hi)(g); }
};

// A masked tile leaves the tokens past the causal edge without a key (the diagonal tile of a block); else every 7th.
bool empty_tile(const Case& c, uint32_t r) {
    const uint32_t t = r / c.sh.qpk;
    return c.edge == Edge::kMasked ? t < c.sh.bq / 3u : t % 7u == 3u;
}
bool empty_old(const Case& c, uint32_t r) { return (r / c.sh.qpk) % 11u == 5u; }

float out_val(const Case& c, Rng& rg, size_t i, uint32_t salt) {
    if (i % (97u + salt) == 3u) return -0.0f;
    if (c.edge == Edge::kOdd && i % 4099u == 17u + salt) return (salt & 1u) ? -kInf : kInf;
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
    if (c.edge == Edge::kOdd && r % 61u == 2u) m[1] = -0.0f;
}

void ml_old(const Case& c, Rng& rg, std::vector<float>& v, const std::vector<float>& t, uint32_t r) {
    float* m = &v[size_t(r) * 2u];
    const bool none = empty_old(c, r) || (c.edge == Edge::kOdd && r % 41u == 7u);
    m[0] = none ? -1.0e30f : rg.uni(-gain(c), gain(c));
    m[1] = none ? 0.0f : rg.uni(0.5f, 60.0f);
    if ((c.edge == Edge::kOdd && r % 29u == 3u) || c.edge == Edge::kEqualTops) m[0] = t[size_t(r) * 4u];
    if (c.edge == Edge::kOdd && r % 67u == 5u) m[0] = kInf;
}

void build(const Case& c, uint32_t seed, bool sink_on, simab::Bench& b) {
    using tsim::Dt;
    const uint32_t m = m_of(c);
    Rng rg{std::mt19937(211u + seed * 7919u + c.flags + uint32_t(c.edge) * 131u + m + c.sh.q_start + c.sh.kv_head)};
    std::vector<float> o(size_t(kDim) * m), oa(size_t(kDim) * m), t(size_t(4) * m), a(size_t(2) * m);
    std::vector<float> sink(c.sh.hq);
    for (size_t i = 0; i < o.size(); ++i) o[i] = out_val(c, rg, i, 0u);
    for (size_t i = 0; i < oa.size(); ++i) oa[i] = out_val(c, rg, i, 1u);
    for (uint32_t r = 0; r < m; ++r) ml_tile(c, rg, t, r);
    for (uint32_t r = 0; r < m; ++r) ml_old(c, rg, a, t, r);
    for (auto& s : sink) s = 3.0f * rg.n();
    const int r0 = simab::add_vec(b, o, false), r1 = simab::add_vec(b, t, false);
    const int r2 = simab::add_vec(b, oa, true), r3 = simab::add_vec(b, a, true);
    const int r4 = simab::add_out(b, size_t(kDim) * c.sh.hq * c.sh.t_q * 2u);
    const int rd = b.mem.add(64u, false, 0);
    const int r6 = sink_on ? simab::add_vec(b, sink, false) : rd;
    const bool fin = (c.flags & kFinal) != 0u;
    const tsim::Tensor dum = simab::ten(rd, Dt::F32, {1u, 1u});
    b.launch.tensors = {simab::ten(r0, Dt::F32, {kDim, m}), simab::ten(r1, Dt::F32, {4u, m}),
                        simab::ten(r2, Dt::F32, {kDim, m}), simab::ten(r3, Dt::F32, {2u, m}),
                        fin ? simab::ten(r4, Dt::BF16, {kDim, c.sh.hq, c.sh.t_q}) : dum, dum,
                        sink_on ? simab::ten(r6, Dt::F32, {c.sh.hq}) : dum, dum};
    const uint32_t flags = c.flags | ((sink_on && fin) ? kSink : 0u);
    b.launch.srfs = {3u, flags, 0u, 0u, c.sh.qpk, c.sh.q_start, 0u, c.sh.t_q, c.sh.t_q, 0u, c.sh.kv_head, 0u, 0u};
    b.launch.grid = {m, 1u, 1u, 1u, 1u};
}

// One box of the launch on both builds; prints the case line the verdict counts. A finalize writes out; the other
// kinds write only the running o_acc and ml_acc.
bool compare_box(const tsim::Api& api, const std::vector<uint8_t>& ta, const std::vector<uint8_t>& tb, const Case& c,
                 uint32_t seed, bool control, uint32_t first, uint32_t count) {
    simab::Bench a, b;
    build(c, seed, false, a);
    build(c, seed, control, b);
    const uint64_t na = simab::run_box(api, a, ta, first, count), nb = simab::run_box(api, b, tb, first, count);
    size_t at = 0;
    const size_t n = simab::diff_bytes(a, b, &at);
    // A finalize box holding a token inside the prompt writes out; a box past the prompt end writes nothing.
    const bool inside = c.sh.q_start + first / c.sh.qpk < c.sh.t_q;
    const bool must_write = (c.flags & kFinal) != 0u && inside;
    const bool wrote = (simab::written_bytes(a) > 0u) == must_write;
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
    if (argc != 6 && argc != 7) {
        std::fprintf(stderr, "usage: test_merge_q4 <libtpcsim.so> <A.o> <B.o> <case> <seed> [control]\n");
        return 2;
    }
    const Case* c = nullptr;
    for (const Case& k : kCases) c = std::strcmp(k.name, argv[4]) == 0 ? &k : c;
    if (c == nullptr) {
        std::fprintf(stderr, "unknown case %s\n", argv[4]);
        return 2;
    }
    const bool control = argc == 7 && std::strcmp(argv[6], "control") == 0;
    tsim::Api api;
    api.load(argv[1]);
    const auto ta = tsim::elf_text(argv[2]), tb = tsim::elf_text(argv[3]);
    const uint32_t seed = uint32_t(std::atoi(argv[5])), m = m_of(*c), box = (m + kTpcs - 1u) / kTpcs;
    const uint32_t boxes = (m + box - 1u) / box;
    const uint32_t firsts[] = {0u, (boxes / 4u) * box, (boxes - 1u) * box};
    bool ok = true;
    for (uint32_t f : firsts) ok = compare_box(api, ta, tb, *c, seed, control, f, std::min(box, m - f)) && ok;
    return ok ? 0 : 1;
}
