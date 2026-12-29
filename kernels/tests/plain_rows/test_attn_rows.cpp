// The rows around the attention of a small step, against plain_ref.hpp, launched as the engine does:
//   glue_kv_*  banz_dsv4_dec_attn_glue_bf16 mode 0: the first projection's output, rescaled; its first 1,280 values to
//              norm, block quant and FP8 codes; its last 512 to norm, rotary tail, block quant and the chat's key ring
//   glue_q_*   mode 1: the query projection's output, rescaled and its heads' tails turned
//   prep_*     banz_dsv4_kv_prep_fused_bf16: attention output, tails turned back, block quant (mode 1 in place; mode 3 as
//              FP8 codes with a scale a row and group)
#include "plain_rig.hpp"

namespace {

using namespace plain;
using simab::ten;
using tsim::Dt;

constexpr uint32_t kQ = 1280u, kKv = 512u, kHead = 512u, kHeads = 16u, kRope = 64u, kPositions = 4096u, kChats = 24u;
constexpr uint32_t kSplit = 4u, kLinear = 16u;

std::vector<float> angle_table() {
    std::vector<float> t(size_t(128u) * kPositions);
    for (size_t pos = 0; pos < kPositions; ++pos) {
        for (size_t p = 0; p < 64u; ++p) {
            const double a = double(pos) * std::pow(10000.0, -double(p) / 64.0);
            t[pos * 128u + p] = float(std::cos(a)), t[pos * 128u + 64u + p] = float(std::sin(a));
        }
    }
    return t;
}

// Checks a block quantized row whose inputs may be open: every block must be what one of its possible inputs gives.
template <typename Get> void check_blocks(Rig& rig, const char* what, size_t r, const std::vector<Spread>& in, Get&& fits) {
    for (size_t b = 0; b < in.size(); b += 32u) {
        const bool ok = any_block(&in[b], [&](const uint16_t* q) { return fits(b, q); });
        rig.check(ok, what, r, b, 0.0, from_bf16(in[b].mid));
    }
}
void check_quant(Rig& rig, const char* what, size_t r, const std::vector<Spread>& in, const uint16_t* got) {
    check_blocks(rig, what, r, in, [&](size_t b, const uint16_t* q) { return std::memcmp(q, got + b, 64u) == 0; });
}
void check_coded(Rig& rig, size_t r, const std::vector<Spread>& in, const uint8_t* code, float scale) {
    Row mid(in.size()), lo(in.size()), hi(in.size());
    for (size_t k = 0; k < in.size(); ++k) mid[k] = in[k].mid, lo[k] = in[k].lo, hi[k] = in[k].hi;
    const double want = row_amax(quant_row(mid)) / 240.0, rel = 4.0 * kStep;
    rig.check(near(scale, want, rel) || near(scale, row_amax(quant_row(lo)) / 240.0, rel) || near(scale, row_amax(quant_row(hi)) / 240.0, rel),
              "row scale", r, 0, scale, want);
    check_blocks(rig, "codes", r, in, [&](size_t b, const uint16_t* q) {
        bool ok = true;
        for (size_t i = 0; i < 32u; ++i) ok = ok && code_ok(code[b + i], from_bf16(q[i]), scale);
        return ok;
    });
}

struct Step {
    uint32_t             rows, ring;
    std::vector<int32_t> pos, slot;
};
Step make_step(std::mt19937& g, uint32_t rows, uint32_t ring) {
    Step           s{rows, ring, {}, {}};
    const uint32_t run = std::max(3u, ceil_div(rows, kChats));  // rows of one chat, one after another: no two rows share a ring slot
    uint32_t       first = 0;
    for (uint32_t r = 0; r < rows; ++r) {
        if (r % run == 0u) first = uint32_t(g() % (kPositions - run));
        const bool none = r % 7u == 5u;  // a row without a chat has slot and position -1
        s.slot.push_back(none ? -1 : int32_t(r / run));
        s.pos.push_back(none ? -1 : int32_t(first + r % run));
    }
    return s;
}

void glue_kv(Rig& rig, uint32_t seed, uint32_t rows, uint32_t ring, bool linear) {
    std::mt19937   g(211u + seed * 7919u + rows * 3u + ring);
    const Step     s = make_step(g, rows, ring);
    const uint32_t W = kQ + kKv, items = rows <= 12u ? 2u * rows : rows;
    const Row      raw = random_row(g, size_t(W) * rows, 40.0f), qw = random_row(g, kQ, 0.6f), kw = random_row(g, kKv, 0.6f);
    const auto     rs = uniform(g, rows, 0.001f, 0.1f), cs = uniform(g, W, 0.001f, 0.02f), table = angle_table();
    const int      codes = rig.out(size_t(kQ) * rows), scale = rig.out(rows * 4u), keys = rig.out(size_t(kKv) * ring * kChats * 2u);
    const int      line = rig.out(size_t(kKv) * rows * 2u), pos = rig.in(s.pos);
    rig.run({ten(rig.in(raw), Dt::BF16, {W, rows}), ten(rig.in(rs), Dt::F32, {rows}), ten(rig.in(cs), Dt::F32, {W}),
             ten(rig.in(qw), Dt::BF16, {kQ}), ten(rig.in(kw), Dt::BF16, {kKv}), ten(codes, Dt::F8_143, {kQ, rows}),
             ten(scale, Dt::F32, {rows}), ten(keys, Dt::BF16, {kKv, ring, 1u, kChats}), ten(pos, Dt::I32, {rows}),
             ten(pos, Dt::I32, {rows}), ten(rig.in(s.slot), Dt::I32, {rows}), ten(rig.in(table), Dt::F32, {128u, kPositions}),
             ten(line, Dt::BF16, {kKv, rows})},
            {0u, bits(1e-6f), kRope, 1u | (items > rows ? kSplit : 0u) | (linear ? kLinear : 0u)}, {items, 1u, 1u},
            {ceil_div(items, kCores), 1u, 1u}, kCores);
    for (uint32_t r = 0; r < rows; ++r) {
        Row x(W);
        for (uint32_t k = 0; k < W; ++k) x[k] = rescale(raw[size_t(r) * W + k], cs[k], rs[r]);
        check_coded(rig, r, rms_norm(exact_row(part(x, 0, kQ)), qw, 1e-6f), rig.claim<uint8_t>(codes, size_t(r) * kQ, kQ),
                    *rig.claim<float>(scale, r, 1u));
        auto kv = rms_norm(exact_row(part(x, kQ, kKv)), kw, 1e-6f);
        if (s.pos[r] >= 0) turn_tail(kv, &table[size_t(s.pos[r]) * 128u], kRope, 1.0);
        if (linear) check_quant(rig, "linear keys", r, kv, rig.claim<uint16_t>(line, size_t(r) * kKv, kKv));
        if (s.slot[r] < 0) continue;
        const size_t at = (size_t(s.slot[r]) * ring + size_t(s.pos[r]) % ring) * kKv;
        check_quant(rig, "key ring", r, kv, rig.claim<uint16_t>(keys, at, kKv));
    }
}

void glue_q(Rig& rig, uint32_t seed, uint32_t rows) {
    std::mt19937   g(307u + seed * 7919u + rows * 3u);
    const Step     s = make_step(g, rows, 128u);
    const uint32_t W = kHeads * kHead, items = rows * kHeads;
    const Row      raw = random_row(g, size_t(W) * rows, 40.0f);
    const auto     rs = uniform(g, rows, 0.001f, 0.1f), cs = uniform(g, W, 0.001f, 0.02f), table = angle_table();
    const int      out = rig.out(size_t(W) * rows * 2u), pos = rig.in(s.pos), unread = rig.in(Row(W, 0));
    const auto     q = ten(out, Dt::BF16, {kHead, kHeads, rows});
    rig.run({ten(rig.in(raw), Dt::BF16, {W, rows}), ten(rig.in(rs), Dt::F32, {rows}), ten(rig.in(cs), Dt::F32, {W}),
             ten(unread, Dt::BF16, {kQ}), ten(unread, Dt::BF16, {kKv}), q, ten(unread, Dt::F32, {rows}), q, ten(pos, Dt::I32, {rows}),
             ten(pos, Dt::I32, {rows}), ten(rig.in(s.slot), Dt::I32, {rows}), ten(rig.in(table), Dt::F32, {128u, kPositions}),
             ten(unread, Dt::BF16, {kKv, 1u})},
            {1u, bits(1e-6f), kRope, 0u}, {items, 1u, 1u}, {ceil_div(items, kCores), 1u, 1u}, kCores);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t h = 0; h < kHeads; ++h) {
            Row x(kHead);
            for (uint32_t k = 0; k < kHead; ++k) x[k] = rescale(raw[size_t(r) * W + h * kHead + k], cs[h * kHead + k], rs[r]);
            auto want = exact_row(x);
            if (s.pos[r] >= 0) turn_tail(want, &table[size_t(s.pos[r]) * 128u], kRope, 1.0);
            const uint16_t* got = rig.claim<uint16_t>(out, (size_t(r) * kHeads + h) * kHead, kHead);
            for (uint32_t k = 0; k < kHead; ++k) rig.take("query", r, h * kHead + k, got[k], want[k]);
        }
    }
}

Grid prep_box(uint32_t per, uint32_t rows, uint32_t groups, bool coded) {  // addons/dsv41/runner/banz_dsv41_direct_decode.hpp out_prep_row
    const uint32_t pairs = rows * groups;
    Grid           box{per, 1u, 1u};
    if (pairs > kCores) box[1] = ceil_div(rows, kCores / groups);
    else if (!coded && pairs < kCores) box[0] = ceil_div(per, std::min(per, kCores / pairs));
    return box;
}

void prep(Rig& rig, uint32_t seed, uint32_t rows, bool coded) {
    constexpr uint32_t groups = 2u, per = kHeads / groups;
    std::mt19937       g(401u + seed * 7919u + rows * 3u);
    const Step         s = make_step(g, rows, 128u);
    const Row          x = mixed_rows(g, kHead * per, size_t(groups) * rows, 1.2f);
    const auto         table = angle_table();
    const uint32_t     stride = (rows + 63u) / 64u * 64u;
    const int          in = coded ? rig.in(x) : rig.io(x), scale = rig.out(size_t(stride) * groups * 4u);
    const int          codes = rig.out(x.size());
    const auto         rows_of = [&](int region, Dt dt) { return ten(region, dt, {kHead, per, groups, rows}); };
    tsim::Tensor       rs = ten(scale, Dt::F32, {rows, groups});
    rs.stride[1]          = stride;
    rig.run({rows_of(in, Dt::BF16), coded ? rs : ten(in, Dt::BF16, {kHead, 1u}), ten(rig.in(s.pos), Dt::I32, {rows}),
             ten(rig.in(table), Dt::F32, {128u, kPositions}), coded ? rows_of(codes, Dt::F8_143) : rows_of(in, Dt::BF16)},
            {coded ? 3u : 1u, 0u, 1u, kRope}, {per, rows, groups}, prep_box(per, rows, groups, coded), kCores);
    for (uint32_t i = 0; i < rows * groups; ++i) {
        const uint32_t      r = i / groups;
        std::vector<Spread> all;
        for (uint32_t h = 0; h < per; ++h) {
            auto one = exact_row(part(x, (size_t(i) * per + h) * kHead, kHead));
            if (s.pos[r] >= 0) turn_tail(one, &table[size_t(s.pos[r]) * 128u], kRope, -1.0);
            all.insert(all.end(), one.begin(), one.end());
        }
        const size_t at = size_t(i) * per * kHead;
        if (coded) check_coded(rig, i, all, rig.claim<uint8_t>(codes, at, all.size()), *rig.claim<float>(scale, size_t(i % groups) * stride + r, 1u));
        else check_quant(rig, "output", i, all, rig.claim<uint16_t>(in, at, all.size()));
    }
}

std::vector<Case> cases() {
    std::vector<Case> out;
    const auto name = [](const char* what, uint32_t rows) { return std::string(what) + "_" + std::to_string(rows); };
    for (uint32_t rows : {1u, 5u, 6u, 12u, 13u, 24u, 48u, 96u}) {
        out.push_back({name("glue_kv", rows), [=](Rig& r, uint32_t s) { glue_kv(r, s, rows, 128u, false); }});
        out.push_back({name("glue_kv_line", rows), [=](Rig& r, uint32_t s) { glue_kv(r, s, rows, 128u, true); }});
        out.push_back({name("glue_kv_ring144", rows), [=](Rig& r, uint32_t s) { glue_kv(r, s, rows, 144u, false); }});
        out.push_back({name("glue_q", rows), [=](Rig& r, uint32_t s) { glue_q(r, s, rows); }});
        out.push_back({name("prep", rows), [=](Rig& r, uint32_t s) { prep(r, s, rows, false); }});
        out.push_back({name("prep_codes", rows), [=](Rig& r, uint32_t s) { prep(r, s, rows, true); }});
    }
    return out;
}

}  // namespace

int main(int argc, char** argv) { return main_of(cases(), argc, argv); }
