// The fused launches of a layer with norms before and after each block, in the simulator. Each case runs the chain of
// live kernels (A) and the fused kernel (B) on the same inputs and wants the same bytes, every guard whole, and every
// value within one BF16 step of a plain FP64 reference:
//   norm   rms_norm_bf16, residual_add_rms_norm_bf16                                     = banz_norm_add_norm_bf16
//   heads  rms_norm_bf16 and rope_tail_bf16 for q and for k, the K and V ring writes     = banz_head_norm_rope_bf16
//   gate   mla_dsa_attn_decode_bf16, sigmoid_mul_bf16                                    = mla_dsa_attn_decode_gated_bf16
// It prints the cycles of the slowest member of every launch, the numbers the price is made from. `fault` 1 to 3 plants
// a wrong operand into B (see the three build functions); none may pass.
//
// usage: test_norm_fuse <libtpcsim.so> <folder of the .o files> <case> <seed> [fault]   (no arguments: list the cases)
#include <cstdlib>

#include "fuse_bench.hpp"

namespace {

using namespace fuse;
using simab::add_out;
using simab::add_vec;
using simab::ten;
using tsim::Dt;
using Ints = std::vector<int32_t>;

struct NormCase {
    const char* name;
    uint32_t    width, rows, box;
    float       post_offset, offset;
};
const NormCase kNorm[] = {{"norm_6656_r1", 6656u, 1u, 1u, 1.0f, 1.0f},     {"norm_6656_r4", 6656u, 4u, 4u, 1.0f, 1.0f},
                          {"norm_6656_r7", 6656u, 7u, 7u, 1.0f, 0.0f},     {"norm_1664_r1", 1664u, 1u, 1u, 1.0f, 1.0f},
                          {"norm_1664_r8", 1664u, 8u, 1u, 0.0f, 1.0f},     {"norm_1664_r512", 1664u, 512u, 22u, 1.0f, 1.0f},
                          {"norm_1000_r5", 1000u, 5u, 5u, 1.0f, 1.0f},     {"norm_7680_r4", 7680u, 4u, 4u, 0.0f, 0.0f},
                          {"norm_130_r3", 130u, 3u, 3u, 0.0f, 0.0f},       {"norm_64_r9", 64u, 9u, 9u, 1.0f, 1.0f}};

struct HeadCase {
    const char* name;
    uint32_t    q_heads, k_heads, rows;
    bool        turn, ring, in_place;
};
constexpr uint32_t kTable = 700u, kRing = 40u, kSlots = 3u;
const HeadCase     kHeads[] = {
    {"heads_32_2_r1", 32u, 2u, 1u, true, false, false},   {"heads_32_2_r5", 32u, 2u, 5u, true, false, false},
    {"heads_8_1_r4", 8u, 1u, 4u, true, false, true},      {"heads_8_1_still", 8u, 1u, 3u, false, false, false},
    {"heads_7_3_r2", 7u, 3u, 2u, true, false, true},      {"heads_ring_r1", 32u, 2u, 1u, true, true, false},
    {"heads_ring_wrap", 32u, 2u, 50u, true, true, false}, {"heads_ring_still", 8u, 1u, 6u, false, true, false},
    {"heads_8_1_r512", 8u, 1u, 512u, true, false, false}};

// The heads one member takes, as the binder splits a launch: whole groups of four, at most 24 boxes while rows allow it.
uint32_t head_box(uint32_t heads, uint32_t rows) {
    const uint32_t parts = std::max(1u, kMembers / rows);
    return std::min(heads, ((heads + parts - 1u) / parts + 3u) / 4u * 4u);
}

struct GateCase {
    const char* name;
    uint32_t    q_heads, k_heads, rows, value, keys, box;
    int         mode, window;
};
const GateCase kGate[] = {{"gate_32_2_r1", 32u, 2u, 1u, 128u, 300u, 1u, 0, 0},
                          {"gate_32_2_quad", 32u, 2u, 3u, 128u, 257u, 4u, 0, 64},
                          {"gate_8_1_r2", 8u, 1u, 2u, 128u, 130u, 4u, 0, 0},
                          {"gate_tail_200", 8u, 2u, 2u, 200u, 90u, 3u, 0, 0}};

// What one case hands to the shared run: both chains and the count of values off the reference in chain B.
struct Built {
    Chain                                      a, b;
    std::function<size_t(const Chain&, const Chain&)> wrong;
};

// ---- norm ----
struct NormInputs {
    Values x, residual, post, gamma;
};

constexpr float kPostEps = 1e-8f, kEps = 1e-5f;

tsim::Tensor rows_view(int r, uint32_t width, uint32_t rows) { return ten(r, Dt::BF16, {width, rows}); }

void norm_chain(const NormCase& c, const NormInputs& in, Chain& a) {
    const int x = add_vec(a.b, in.x, false), s = add_vec(a.b, in.residual, true);
    const int post = add_vec(a.b, in.post, false), gamma = add_vec(a.b, in.gamma, false);
    const int y = add_out(a.b, in.x.size() * 2u), out = add_out(a.b, in.x.size() * 2u);
    const auto v = [&](int r) { return rows_view(r, c.width, c.rows); };
    Step       norm{"rms_norm_bf16", {}, {c.box, 1u}}, add{"residual_add_rms_norm_bf16", {}, {c.box, 1u}};
    norm.launch.tensors = {v(x), ten(post, Dt::BF16, {c.width}), v(y)};
    norm.launch.srfs    = {bits(kPostEps), bits(c.post_offset)};
    add.launch.tensors  = {v(y), v(s), ten(gamma, Dt::BF16, {c.width}), v(s), v(out)};
    add.launch.srfs     = {bits(kEps), bits(c.offset)};
    norm.launch.grid = add.launch.grid = {c.rows, 1u, 1u, 1u, 1u};
    a.steps    = {norm, add};
    a.compared = {s, out};
}

// Faults: 1 the two weights swapped, 2 the two epsilons swapped, 3 the post norm's offset flipped.
void norm_fused(const NormCase& c, const NormInputs& in, int fault, Chain& b) {
    const int x = add_vec(b.b, in.x, false), s = add_vec(b.b, in.residual, true);
    const int post = add_vec(b.b, fault == 1 ? in.gamma : in.post, false);
    const int gamma = add_vec(b.b, fault == 1 ? in.post : in.gamma, false), out = add_out(b.b, in.x.size() * 2u);
    const auto v = [&](int r) { return rows_view(r, c.width, c.rows); };
    Step       one{"banz_norm_add_norm_bf16", {}, {c.box, 1u}};
    one.launch.tensors = {v(x), v(s), ten(post, Dt::BF16, {c.width}), ten(gamma, Dt::BF16, {c.width}), v(s), v(out)};
    one.launch.srfs    = {bits(fault == 2 ? kEps : kPostEps), bits(fault == 3 ? 1.0f - c.post_offset : c.post_offset),
                          bits(fault == 2 ? kPostEps : kEps), bits(c.offset)};
    one.launch.grid    = {c.rows, 1u, 1u, 1u, 1u};
    b.steps    = {one};
    b.compared = {s, out};
}

// value * inv * (weight + offset) in FP64; without an offset the live norms round before the weight.
double scaled(double value, double inv, uint16_t weight, float offset) {
    const double unit = value * inv;
    return (offset == 0.0f ? rounded(unit) : unit) * (double(from_bf16(weight)) + offset);
}

size_t norm_wrong(const NormCase& c, const NormInputs& in, const Chain& b) {
    const Values stream = values_of(b, b.compared[0]), out = values_of(b, b.compared[1]);
    size_t       n      = 0u;
    for (uint32_t r = 0u; r < c.rows; ++r) {
        const size_t at    = size_t(r) * c.width;
        const double first = inverse_rms(&in.x[at], c.width, kPostEps), second = inverse_rms(&stream[at], c.width, kEps);
        for (uint32_t i = 0u; i < c.width; ++i) {
            const double y   = rounded(scaled(from_bf16(in.x[at + i]), first, in.post[i], c.post_offset));
            const double sum = y + from_bf16(in.residual[at + i]);
            const double z   = scaled(from_bf16(stream[at + i]), second, in.gamma[i], c.offset);
            n += near(stream[at + i], sum, y) ? 0u : 1u;
            n += near(out[at + i], z, 0.0) ? 0u : 1u;
        }
    }
    return n;
}

void build_norm(const NormCase& c, std::mt19937& g, int fault, Built& t) {
    NormInputs in;
    in.x        = rows_of(g, c.width, c.rows, 2.0f);
    in.residual = rows_of(g, c.width, c.rows, 1.5f);
    in.post     = normal(g, c.width, 1.0f - c.post_offset, 0.2f);
    in.gamma    = normal(g, c.width, 1.0f - c.offset, 0.3f);
    norm_chain(c, in, t.a);
    norm_fused(c, in, fault, t.b);
    t.wrong = [c, in](const Chain&, const Chain& b) { return norm_wrong(c, in, b); };
}

// ---- heads ----
struct HeadInputs {
    Values             q, k, v;       // dense {128, heads, rows}
    Ints               positions, slots;
    std::vector<float> table;         // {128, kTable}: 64 cosines, 64 sines
};

HeadInputs head_inputs(const HeadCase& c, std::mt19937& g) {
    HeadInputs in;
    in.q = rows_of(g, 128u, c.q_heads * c.rows, 2.0f);
    in.k = rows_of(g, 128u, c.k_heads * c.rows, 2.0f);
    in.v = normal(g, size_t(128u) * c.k_heads * c.rows, 0.0f, 1.0f);
    const bool gaps = c.turn && !c.in_place && c.rows > 2u;  // padding rows, which a turn leaves unwritten
    for (uint32_t r = 0u; r < c.rows; ++r) {
        in.positions.push_back(gaps && r % 7u == 2u ? -1 : int32_t(131u + r));
        in.slots.push_back(c.rows > 40u ? 1 : int32_t(r % kSlots));
    }
    for (uint32_t p = 0u; p < kTable; ++p) {
        for (uint32_t i = 0u; i < 128u; ++i) {
            const double angle = p * std::pow(10000.0, -double(i % 64u) / 64.0);
            in.table.push_back(float(i < 64u ? std::cos(angle) : std::sin(angle)));
        }
    }
    return in;
}

// The live launches of one side (q or k): norm with a weight of ones, then the turn. Returns the ready rows' region.
int ready_side(const HeadCase& c, const Values& from, uint32_t heads, int ones, int positions, int table, Chain& a) {
    const int x = add_vec(a.b, from, false), y = add_out(a.b, from.size() * 2u);
    Step      norm{"rms_norm_bf16", {}, {8u, 1u}};
    norm.launch.tensors = {rows_view(x, 128u, heads * c.rows), ten(ones, Dt::BF16, {128u}), rows_view(y, 128u, heads * c.rows)};
    norm.launch.srfs    = {bits(kEps), bits(0.0f)};
    norm.launch.grid    = {heads * c.rows, 1u, 1u, 1u, 1u};
    a.steps.push_back(norm);
    if (!c.turn) return y;
    const int  z = add_out(a.b, from.size() * 2u);
    const auto v = [&](int r) { return ten(r, Dt::BF16, {128u, heads, 1u, c.rows}); };
    Step       rope{"rope_tail_bf16", {}, {4u, 1u}};
    rope.launch.tensors = {v(y), ten(positions, Dt::I32, {c.rows}), ten(table, Dt::F32, {128u, kTable}), v(z), v(z), v(z)};
    rope.launch.srfs    = {0u, 0u, 128u};
    rope.launch.grid    = {heads, c.rows, 1u, 1u, 1u};
    a.steps.push_back(rope);
    return z;
}

int ring_write(const HeadCase& c, int src, int positions, int slots, Chain& a) {
    const uint32_t width = 128u * c.k_heads;
    const int      ring  = add_out(a.b, size_t(width) * kRing * kSlots * 2u);
    Step           w{"banz_dsv41_kv_write_bf16", {}, {c.k_heads, 1u}};
    w.launch.tensors = {rows_view(src, width, c.rows), ten(positions, Dt::I32, {c.rows}), ten(slots, Dt::I32, {c.rows}),
                        ten(slots, Dt::I32, {1u, c.rows}), ten(ring, Dt::BF16, {width, kRing, 1u, kSlots})};
    w.launch.srfs    = {0u, 1u};
    w.launch.grid    = {c.k_heads, c.rows, 1u, 1u, 1u};
    a.steps.push_back(w);
    return ring;
}

void head_chain(const HeadCase& c, const HeadInputs& in, Chain& a) {
    const int ones = add_vec(a.b, Values(128u, simab::to_bf16(1.0f)), false), pos = add_vec(a.b, in.positions, false);
    const int table = add_vec(a.b, in.table, false), slots = add_vec(a.b, in.slots, false);
    const int q = ready_side(c, in.q, c.q_heads, ones, pos, table, a);
    const int k = ready_side(c, in.k, c.k_heads, ones, pos, table, a);
    a.compared = {q, k};
    if (!c.ring) return;
    const int v = add_vec(a.b, in.v, false);
    a.compared  = {q, ring_write(c, k, pos, slots, a), ring_write(c, v, pos, slots, a)};
}

// The rows of one projection {q, k, v, spare}: B reads them where the matrix engine leaves them, at a stride a row.
struct Projection {
    Values   rows;
    uint32_t width = 0u, k_at = 0u, v_at = 0u;
};

Projection projection(const HeadCase& c, const HeadInputs& in) {
    Projection p;
    p.k_at  = 128u * c.q_heads;
    p.v_at  = p.k_at + 128u * c.k_heads;
    p.width = p.v_at + 128u * c.k_heads + 256u;
    p.rows.assign(size_t(p.width) * c.rows, simab::to_bf16(9.0f));
    const auto put = [&](const Values& from, uint32_t width, uint32_t at) {
        for (uint32_t r = 0u; r < c.rows; ++r) std::copy_n(&from[size_t(r) * width], width, &p.rows[size_t(r) * p.width + at]);
    };
    put(in.q, p.k_at, 0u);
    put(in.k, 128u * c.k_heads, p.k_at);
    put(in.v, 128u * c.k_heads, p.v_at);
    return p;
}

tsim::Tensor heads_view(int region, uint32_t heads, uint32_t rows, uint32_t at, uint32_t row_stride) {
    tsim::Tensor t = ten(region, Dt::BF16, {128u, heads, rows});
    t.offset       = uint64_t(at) * 2u;
    t.stride       = {1u, 128u, row_stride, 0u, 0u};
    return t;
}

// Faults: 1 the turn flipped, 2 the epsilon of the post norm, 3 the keys read one head early.
void head_fused(const HeadCase& c, const HeadInputs& in, int fault, Chain& b) {
    const Projection p   = projection(c, in);
    const int        pos = add_vec(b.b, in.positions, false), table = add_vec(b.b, in.table, false);
    const int        slots = add_vec(b.b, in.slots, false), all = add_vec(b.b, p.rows, false);
    const uint32_t   k_at = p.k_at - (fault == 3 ? 128u : 0u);
    const uint32_t   ring_width = 128u * c.k_heads;
    const auto       dense = [&](int r, uint32_t heads) { return heads_view(r, heads, c.rows, 0u, 128u * heads); };
    const int        q_out = c.in_place ? add_vec(b.b, in.q, true) : add_out(b.b, in.q.size() * 2u);
    const int        k_out = c.ring ? add_out(b.b, size_t(ring_width) * kRing * kSlots * 2u)
                                    : (c.in_place ? add_vec(b.b, in.k, true) : add_out(b.b, in.k.size() * 2u));
    const int        v_out = c.ring ? add_out(b.b, size_t(ring_width) * kRing * kSlots * 2u) : k_out;
    const auto       ring  = [&](int r) { return ten(r, Dt::BF16, {ring_width, kRing, 1u, kSlots}); };
    const auto       k_from = heads_view(all, c.k_heads, c.rows, k_at, p.width);
    Step             one{"banz_head_norm_rope_bf16", {}, {head_box(c.q_heads + c.k_heads, c.rows), (c.rows + 23u) / 24u}};
    one.launch.tensors = {c.in_place ? dense(q_out, c.q_heads) : heads_view(all, c.q_heads, c.rows, 0u, p.width),
                          c.in_place && fault != 3 ? dense(k_out, c.k_heads) : k_from,
                          ten(pos, Dt::I32, {c.rows}), ten(table, Dt::F32, {128u, kTable}), dense(q_out, c.q_heads),
                          c.ring ? k_from : dense(k_out, c.k_heads), heads_view(all, c.k_heads, c.rows, p.v_at, p.width),
                          ten(slots, Dt::I32, {c.rows}), c.ring ? ring(k_out) : k_from, c.ring ? ring(v_out) : k_from};
    one.launch.srfs = {bits(fault == 2 ? kPostEps : kEps), uint32_t(c.turn != (fault == 1)), uint32_t(c.ring)};
    one.launch.grid = {c.q_heads + c.k_heads, c.rows, 1u, 1u, 1u};
    b.steps    = {one};
    b.compared = c.ring ? std::vector<int>{q_out, k_out, v_out} : std::vector<int>{q_out, k_out};
}

// Values of one head row off the FP64 norm and turn at position p.
size_t head_wrong(const HeadCase& c, const HeadInputs& in, const uint16_t* from, const uint16_t* got, int32_t p) {
    const double inv = inverse_rms(from, 128u, kEps);
    const auto   y   = [&](uint32_t i) { return rounded(from_bf16(from[i]) * inv); };
    size_t       n   = 0u;
    for (uint32_t i = 0u; i < 64u; ++i) {  // a pair is two neighbours of the head row
        const double re = y(2u * i), im = y(2u * i + 1u), top = c.turn ? std::max(std::fabs(re), std::fabs(im)) : 0.0;
        const float* at     = &in.table[size_t(p) * 128u];
        const double cosine = c.turn ? at[i] : 1.0, sine = c.turn ? at[64u + i] : 0.0;
        n += near(got[2u * i], re * cosine - im * sine, top) ? 0u : 1u;
        n += near(got[2u * i + 1u], im * cosine + re * sine, top) ? 0u : 1u;
    }
    return n;
}

size_t heads_wrong(const HeadCase& c, const HeadInputs& in, const Chain& b) {
    const Values q = values_of(b, b.compared[0]), k = values_of(b, b.compared[1]);
    size_t       n = 0u;
    for (uint32_t r = 0u; r < c.rows; ++r) {
        const int32_t p = in.positions[r];
        if (p < 0) continue;
        for (uint32_t h = 0u; h < c.q_heads; ++h) {
            const size_t at = (size_t(r) * c.q_heads + h) * 128u;
            n += head_wrong(c, in, &in.q[at], &q[at], p);
        }
        if (c.ring && r + kRing < c.rows && in.positions[r + kRing] >= 0) continue;  // a newer token took the ring row
        const size_t row = c.ring ? size_t(in.slots[r]) * kRing + uint32_t(p) % kRing : r;
        for (uint32_t h = 0u; h < c.k_heads; ++h) {
            n += head_wrong(c, in, &in.k[(size_t(r) * c.k_heads + h) * 128u], &k[(row * c.k_heads + h) * 128u], p);
        }
    }
    return n;
}

void build_heads(const HeadCase& c, std::mt19937& g, int fault, Built& t) {
    const HeadInputs in = head_inputs(c, g);
    head_chain(c, in, t.a);
    head_fused(c, in, fault, t.b);
    t.wrong = [c, in](const Chain&, const Chain& b) { return heads_wrong(c, in, b); };
}

// ---- gate ----
struct GateInputs {
    Values q, k, v, gate;
    Ints   blocks, meta;
    uint32_t pages = 0u;
};

GateInputs gate_inputs(const GateCase& c, std::mt19937& g) {
    GateInputs in;
    in.pages = (c.keys + 127u) / 128u;
    in.q     = normal(g, size_t(128u) * c.q_heads * c.rows, 0.0f, 1.0f);
    in.k     = normal(g, size_t(128u) * 128u * c.k_heads * in.pages, 0.0f, 1.0f);
    in.v     = normal(g, size_t(c.value) * 128u * c.k_heads * in.pages, 0.0f, 1.0f);
    in.gate  = normal(g, size_t(c.value) * c.q_heads * c.rows, 0.0f, 3.0f);
    for (uint32_t r = 0u; r < c.rows; ++r) {
        for (uint32_t b = 0u; b < in.pages; ++b) in.blocks.push_back(int32_t(in.pages - 1u - b));
        in.meta.insert(in.meta.end(), {int32_t(c.keys), int32_t(c.keys - c.rows + r), 0, 0});
    }
    return in;
}

// The decode launch both chains share; returns the output's region.
int decode_step(const GateCase& c, const GateInputs& in, const char* kernel, Chain& t) {
    const int q = add_vec(t.b, in.q, false), k = add_vec(t.b, in.k, false), v = add_vec(t.b, in.v, false);
    const int blocks = add_vec(t.b, in.blocks, false), meta = add_vec(t.b, in.meta, false);
    const int out = add_out(t.b, in.gate.size() * 2u), lse = add_out(t.b, size_t(c.q_heads) * c.rows * 4u);
    Step      s{kernel, {}, {c.box, 1u}};
    s.launch.tensors = {ten(q, Dt::BF16, {128u, c.q_heads, c.rows}), ten(k, Dt::BF16, {128u, 128u, c.k_heads, in.pages}),
                        ten(v, Dt::BF16, {c.value, 128u, c.k_heads, in.pages}), ten(blocks, Dt::I32, {in.pages, c.rows}),
                        ten(meta, Dt::I32, {4u, c.rows}), ten(meta, Dt::I32, {4u, c.rows}),
                        ten(out, Dt::BF16, {c.value, c.q_heads, c.rows}), ten(lse, Dt::F32, {c.q_heads, c.rows})};
    s.launch.srfs = {bits(1.0f / std::sqrt(128.0f)), uint32_t(c.mode), uint32_t(c.window), 1u, c.k_heads, 0u, 0u, 0u};
    s.launch.grid = {c.q_heads, c.rows, 1u, 1u, 1u};
    t.steps.push_back(s);
    t.compared = {out, lse};
    return out;
}

void gate_chain(const GateCase& c, const GateInputs& in, Chain& a) {
    const int  plain = decode_step(c, in, "mla_dsa_attn_decode_bf16", a), gate = add_vec(a.b, in.gate, false);
    const int  out = add_out(a.b, in.gate.size() * 2u);
    const auto v   = [&](int r) { return ten(r, Dt::BF16, {c.value, c.q_heads, c.rows}); };
    Step       s{"sigmoid_mul_bf16", {}, {1u, 4u}};
    s.launch.tensors = {v(plain), v(gate), v(out)};
    s.launch.srfs    = {0u, 0u};
    s.launch.grid    = {(c.value + 127u) / 128u, c.q_heads, c.rows, 1u, 1u};
    a.steps.push_back(s);
    a.compared = {out, a.compared[1], plain};  // the plain output last: the reference reads it, B has none
}

// B reads the gate at the end of a wider projection row. Faults: 1 the query as the gate, 2 the gate one head early,
// 3 the unnormalized form asked for, which the kernel must refuse.
void gate_fused(const GateCase& c, const GateInputs& in, int fault, Chain& b) {
    constexpr uint32_t kBefore = 512u;
    const uint32_t     width = c.value * c.q_heads, stride = width + kBefore;
    Values             rows(size_t(stride) * c.rows, simab::to_bf16(1.0f));
    for (uint32_t r = 0u; r < c.rows; ++r) std::copy_n(&in.gate[size_t(r) * width], width, &rows[size_t(r) * stride + kBefore]);
    decode_step(c, in, "mla_dsa_attn_decode_gated_bf16", b);
    tsim::Tensor gate = ten(add_vec(b.b, rows, false), Dt::BF16, {c.value, c.q_heads, c.rows});
    gate.offset       = uint64_t(kBefore - (fault == 2 ? c.value : 0u)) * 2u;
    gate.stride       = {1u, c.value, stride, 0u, 0u};
    auto& launch      = b.steps[0].launch;
    if (fault == 1) gate = launch.tensors[2];
    launch.tensors.push_back(gate);
    launch.srfs[5] = fault == 3 ? 1u : 0u;
}

size_t gate_wrong(const GateInputs& in, const Chain& a, const Chain& b) {
    const Values plain = values_of(a, a.compared.back()), out = values_of(b, b.compared[0]);
    size_t       n     = 0u;
    for (size_t i = 0u; i < in.gate.size(); ++i) {
        const double want = from_bf16(plain[i]) / (1.0 + std::exp(-double(from_bf16(in.gate[i]))));
        n += near(out[i], want, 0.0) ? 0u : 1u;
    }
    return n;
}

void build_gate(const GateCase& c, std::mt19937& g, int fault, Built& t) {
    const GateInputs in = gate_inputs(c, g);
    gate_chain(c, in, t.a);
    gate_fused(c, in, fault, t.b);
    t.wrong = [in](const Chain& a, const Chain& b) { return gate_wrong(in, a, b); };
}

bool run_case(const tsim::Api& api, const std::string& dir, const std::string& name, uint32_t seed, int fault, Built& t) {
    const std::string before = run_chain(api, dir, t.a), after = run_chain(api, dir, t.b);
    const size_t      wrong  = t.wrong(t.a, t.b);
    t.a.compared.resize(std::min(t.a.compared.size(), t.b.compared.size()));
    const size_t diff = differing(t.a, t.b);
    const bool   ok   = diff == 0u && wrong == 0u && simab::clean(t.a.b) && simab::clean(t.b.b) &&
                    simab::written_bytes(t.a.b) > 0u;
    std::printf("case %s seed %u fault %d cycles %s -> %s diff_bytes %zu off_reference %zu %s\n", name.c_str(), seed, fault,
                before.c_str(), after.c_str(), diff, wrong, ok ? "EQUAL" : "DIFF");
    return ok;
}

// Builds the case of that name; false when there is none.
bool build(const std::string& name, uint32_t seed, int fault, Built& t) {
    std::mt19937 g(4099u + seed * 7919u);
    for (const auto& c : kNorm) if (name == c.name) return build_norm(c, g, fault, t), true;
    for (const auto& c : kHeads) if (name == c.name) return build_heads(c, g, fault, t), true;
    for (const auto& c : kGate) if (name == c.name) return build_gate(c, g, fault, t), true;
    return false;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 1) {
        for (const auto& c : kNorm) std::printf("%s\n", c.name);
        for (const auto& c : kHeads) std::printf("%s\n", c.name);
        for (const auto& c : kGate) std::printf("%s\n", c.name);
        return 0;
    }
    if (argc < 5) return 2;
    const uint32_t seed  = uint32_t(std::atoi(argv[4]));
    const int      fault = argc > 5 ? std::atoi(argv[5]) : 0;
    Built          t;
    if (!build(argv[3], seed, fault, t)) return 2;
    tsim::Api api;
    api.load(argv[1]);
    return run_case(api, argv[2], argv[3], seed, fault, t) ? 0 : 1;
}
