// banz_dsv4_bf16_to_f8_row and its two other builds (v2, the K permuted one) against plain_ref.hpp, launched as the
// engine does (addons/dsv41/runner/banz_dsv41_dense_fp8.hpp, banz_dsv41_direct_decode.hpp). Case names: <build>_<mode>_<width>_<rows>:
//   codes    mode 0: BF16 rows to FP8 codes and a row scale (NaN and infinity count as 0)
//   quant    mode 3: the same behind the block quant
//   rescale  mode 1: matrix output times column and row scale, in place
//   group    mode 1 on two interleaved groups; out: mode 4, the grouped rescale and the block quant and codes in one
#include "plain_rig.hpp"

namespace {

using namespace plain;
using simab::ten;
using tsim::Dt;

constexpr uint32_t kMostBoxes = 5u;

void quant_case(Rig& rig, uint32_t seed, uint32_t width, uint32_t rows, bool block, bool k_permuted) {
    std::mt19937 g(31u + seed * 7919u + width + rows * 3u);
    Row          x = mixed_rows(g, width, rows, 2.0f);
    if (!block) x[width / 3u] = 0x7FC0u, x[width / 2u] = 0xFF80u;
    const int in = rig.in(x), codes = rig.out(size_t(width) * rows), scale = rig.out(rows * 4u);
    rig.run({ten(in, Dt::BF16, {width, rows}), ten(codes, Dt::F8_143, {width, rows}), ten(scale, Dt::F32, {rows}),
             ten(scale, Dt::F32, {1u})},
            {block ? 3u : 0u, rows, width}, {rows, 1u, 1u}, {ceil_div(rows, kCores), 1u, 1u}, kMostBoxes);
    for (uint32_t r = 0; r < rows; ++r) {
        if (!rig.ran(r)) continue;
        const Row one = part(x, size_t(r) * width, width);
        check_codes(rig, r, rig.claim<uint8_t>(codes, size_t(r) * width, width), *rig.claim<float>(scale, r, 1u),
                    block ? quant_row(one) : one, k_permuted);
    }
}

void rescale_case(Rig& rig, uint32_t seed, uint32_t width, uint32_t rows) {
    std::mt19937   g(57u + seed * 7919u + width + rows * 3u);
    const Row      x = mixed_rows(g, width, rows, 60.0f);
    const auto     rs = uniform(g, rows, 0.001f, 0.1f), cs = uniform(g, width, 0.001f, 0.02f);
    const int      io = rig.io(x), row = rig.in(rs), col = rig.in(cs);
    const uint32_t chunks = ceil_div(width, 128u), across = std::max(1u, kCores / std::min(rows, kCores));
    rig.run({ten(io, Dt::BF16, {width, rows}), ten(io, Dt::BF16, {width, rows}), ten(row, Dt::F32, {rows}),
             ten(col, Dt::F32, {width})},
            {1u, rows, width}, {chunks, rows, 1u}, {ceil_div(chunks, across), ceil_div(rows, kCores), 1u}, kMostBoxes);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t c = 0; c < chunks; ++c) {
            if (!rig.ran(c, r)) continue;
            const size_t    at = size_t(r) * width + c * 128u, n = std::min(128u, width - c * 128u);
            const uint16_t* y  = rig.claim<uint16_t>(io, at, n);
            for (size_t k = 0; k < n; ++k) {
                rig.take("rescaled", r, c * 128u + k, y[k], exact(rescale(x[at + k], cs[c * 128u + k], rs[r])));
            }
        }
    }
}

struct Groups {
    Row                x;
    std::vector<float> rs, cs;
    uint32_t           stride;
};
Groups make_groups(uint32_t seed, uint32_t width, uint32_t rows) {  // two groups of `width` a row
    std::mt19937   g(83u + seed * 7919u + width + rows * 3u);
    const uint32_t stride = (rows + 63u) / 64u * 64u;
    return {mixed_rows(g, 2u * width, rows, 60.0f), uniform(g, 2u * stride, 0.001f, 0.1f), uniform(g, 2u * width, 0.001f, 0.02f), stride};
}
Row rescaled_groups(const Groups& in, uint32_t width, uint32_t r) {
    Row y(2u * width);
    for (uint32_t k = 0; k < 2u * width; ++k) y[k] = rescale(in.x[size_t(r) * 2u * width + k], in.cs[k], in.rs[k / width * in.stride + r]);
    return y;
}

void group_case(Rig& rig, uint32_t seed, uint32_t width, uint32_t rows) {
    const Groups   in = make_groups(seed, width, rows);
    const int      io = rig.io(in.x), row = rig.in(in.rs), col = rig.in(in.cs);
    tsim::Tensor   x = ten(io, Dt::BF16, {width, rows, 2u}), rs = ten(row, Dt::F32, {rows, 2u});
    x.stride[1] = 2u * width, x.stride[2] = width, rs.stride[1] = in.stride;
    const uint32_t chunks = width / 128u;
    const bool     many = rows * 2u >= kCores;
    const Grid     box  = many ? Grid{chunks, ceil_div(rows, kCores / 2u), 1u} : Grid{ceil_div(chunks, kCores / (rows * 2u)), 1u, 1u};
    rig.run({x, x, rs, ten(col, Dt::F32, {width, 2u})}, {1u, rows, width}, {chunks, rows, 2u}, box, kCores);
    for (uint32_t r = 0; r < rows; ++r) {
        const Row       want = rescaled_groups(in, width, r);
        const uint16_t* y    = rig.claim<uint16_t>(io, size_t(r) * 2u * width, 2u * width);
        for (uint32_t k = 0; k < 2u * width; ++k) rig.take("grouped", r, k, y[k], exact(want[k]));
    }
}

void out_case(Rig& rig, uint32_t seed, uint32_t width, uint32_t rows) {
    const Groups in = make_groups(seed, width, rows);
    const int    x = rig.in(in.x), row = rig.in(in.rs), col = rig.in(in.cs);
    const int    codes = rig.out(size_t(rows) * 2u * width), scale = rig.out(rows * 4u);
    tsim::Tensor rs = ten(row, Dt::F32, {rows, 2u});
    rs.stride[1]    = in.stride;
    rig.run({ten(x, Dt::BF16, {2u * width, rows}), ten(codes, Dt::F8_143, {2u * width, rows}), ten(scale, Dt::F32, {rows}),
             ten(col, Dt::F32, {2u * width}), rs},
            {4u, rows, 2u * width}, {rows, 1u, 1u}, {ceil_div(rows, kCores), 1u, 1u}, kCores);
    for (uint32_t r = 0; r < rows; ++r) {
        check_codes(rig, r, rig.claim<uint8_t>(codes, size_t(r) * 2u * width, 2u * width), *rig.claim<float>(scale, r, 1u),
                    quant_row(rescaled_groups(in, width, r)));
    }
}

using Run = void (*)(Rig&, uint32_t, uint32_t, uint32_t);
void add(std::vector<Case>& out, const std::string& mode, uint32_t width, uint32_t rows, Run run) {
    out.push_back({mode + "_" + std::to_string(width) + "_" + std::to_string(rows),
                   [=](Rig& rig, uint32_t seed) { run(rig, seed, width, rows); }});
}

std::vector<Case> cases() {
    std::vector<Case> out;
    const auto codes = [](Rig& r, uint32_t s, uint32_t w, uint32_t n) { quant_case(r, s, w, n, false, false); };
    const auto quant = [](Rig& r, uint32_t s, uint32_t w, uint32_t n) { quant_case(r, s, w, n, true, false); };
    const auto perm = [](Rig& r, uint32_t s, uint32_t w, uint32_t n) { quant_case(r, s, w, n, false, true); };
    for (uint32_t rows : {1u, 6u, 48u, 49u, 128u, 2048u}) {
        for (uint32_t width : {1280u, 2304u, 5120u}) {
            add(out, "codes", width, rows, codes);
            add(out, "quant", width, rows, quant);
            add(out, "perm", width, rows, perm);
        }
        for (uint32_t width : {1792u, 2304u, 5120u, 8192u}) add(out, "rescale", width, rows, rescale_case);
    }
    add(out, "codes", 8192u, 24u, codes);  // wider than the row cache
    add(out, "quant", 8192u, 24u, quant);
    for (uint32_t rows : {1u, 6u, 11u, 12u, 24u}) {
        add(out, "group", 1024u, rows, group_case);
        add(out, "out", 1024u, rows, out_case);
    }
    return out;
}

}  // namespace

int main(int argc, char** argv) { return main_of(cases(), argc, argv); }
