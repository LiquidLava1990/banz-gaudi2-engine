// The kernels at the seams of a layer with four residual streams, against plain_ref.hpp, launched as the engine does:
//   fused_*  banz_dsv4_dec_hc_fused_fp8 (mode 0 scatter, 1 collapse and norm, 2 both)
//   fast_*   banz_hc_stage_q32_fast_pf_bf16 (scatter, mean square, collapse, norm, block quant, codes)
//   post_*   mhc_ms_post_bf16 (mode 0 scatter; 3 with the mean square; +0x30: the block's output is still four parts)
// The step:  y[i] = sum_j mix[j][i] * x[j] + post[i] * out        (post_bcast: x[i] + post[i] * out)
//            ms = mean over streams and values of y^2,  h = sum_i pre[i] * y[i],  n = RMSNorm(h), codes of n
#include "plain_rig.hpp"
#include "sim_fclass.hpp"

namespace {

using namespace plain;
using simab::ten;
using tsim::Dt;

constexpr uint32_t kStreams = 4u, kMostBoxes = 4u;
constexpr uint32_t kWriteNorm = 2u, kOutQ32 = 8u, kSkipMs = 16u, kBcast = 32u;

struct Form {
    uint32_t H, rows;
    float    eps;
    bool     scatter, bcast, ms, norm, parts;
};

struct Data {
    Row                x, sub, peers, w;
    std::vector<float> post, mix, pre;
};

Data make(const Form& f, uint32_t seed) {
    std::mt19937 g(1009u + seed * 7919u + f.H + f.rows * 31u);
    Data         d;
    const size_t row = f.H;
    d.x     = random_row(g, row * kStreams * f.rows, 1.5f);
    d.sub   = mixed_rows(g, row, f.rows, 0.8f);
    d.peers = random_row(g, row * f.rows * 3u, 0.8f);
    d.w     = random_row(g, f.H, 0.4f);
    d.post  = uniform(g, size_t(f.rows) * kStreams, -1.5f, 1.5f);
    d.mix   = uniform(g, size_t(f.rows) * kStreams * kStreams, -0.2f, 0.6f);
    d.pre   = uniform(g, size_t(f.rows) * kStreams, 0.05f, 0.6f);
    if (f.rows > 2u) std::fill_n(d.x.begin() + std::ptrdiff_t(row * kStreams * 2u), row * kStreams, uint16_t(0));  // row 2: all zero
    return d;
}

float block_output(const Form& f, const Data& d, size_t r, size_t k) {
    const size_t at  = r * f.H + k;
    float        sum = from_bf16(d.sub[at]);
    if (!f.parts) return sum;
    for (size_t p = 0; p < 3u; ++p) sum += from_bf16(d.peers[p * f.H * f.rows + at]);  // in card order, FP32
    return from_bf16(simab::to_bf16(sum));
}

// Stream i of row r after the scatter.
Spread scattered(const Form& f, const Data& d, size_t r, size_t i, size_t k) {
    double v = 0.0, size = 0.0;
    const auto add = [&](double t) { v += t, size += std::fabs(t); };
    for (size_t j = 0; j < kStreams; ++j) {
        const double x = from_bf16(d.x[(r * kStreams + j) * f.H + k]);
        if (f.bcast) add(i == j ? x : 0.0);
        else add(double(d.mix[(j * kStreams + i) * f.rows + r]) * x);
    }
    add(double(d.post[i * f.rows + r]) * block_output(f, d, r, k));
    return spread(v, 5.0 * kStep * size);
}

struct Outputs {
    int x = -1, ms = -1, norm = -1, q32 = -1, codes = -1, scale = -1;
    size_t scale_at = 0;
    bool   coded_q32 = false;
};

// The collapsed row of the streams as they are now, and its norm.
std::vector<Spread> normed(const Form& f, const Data& d, const Row& y, size_t r) {
    std::vector<Spread> h(f.H);
    for (size_t k = 0; k < f.H; ++k) {
        double v = 0.0, size = 0.0;
        for (size_t i = 0; i < kStreams; ++i) {
            const double t = double(d.pre[i * f.rows + r]) * from_bf16(y[i * f.H + k]);
            v += t, size += std::fabs(t);
        }
        h[k] = spread(v, 5.0 * kStep * size);
    }
    return rms_norm(h, d.w, f.eps);
}

void check_norm(Rig& rig, const Form& f, const Data& d, const Outputs& o, const Row& y, size_t r) {
    const Row  n    = rig.row<uint16_t>(o.norm, r * f.H, f.H);
    const auto want = normed(f, d, y, r);
    for (size_t k = 0; k < f.H; ++k) rig.take("norm", r, k, n[k], want[k]);
    const Row q = quant_row(n);
    if (o.q32 >= 0) {
        const uint16_t* got = rig.claim<uint16_t>(o.q32, r * f.H, f.H);
        for (size_t k = 0; k < f.H; ++k) rig.take("block quant", r, k, got[k], exact(q[k]));
    }
    const uint8_t* code  = rig.claim<uint8_t>(o.codes, r * f.H, f.H);
    const float    scale = *rig.claim<float>(o.scale, o.scale_at + r, 1u);
    if (o.coded_q32) return check_codes(rig, r, code, scale, q);
    rig.check(near(scale, row_amax(n) / 240.0, 1.0 / 200.0), "row scale", r, 0, scale, row_amax(n) / 240.0);  // of the unrounded norm
    for (size_t k = 0; k < f.H; ++k) rig.check(code_ok(code[k], from_bf16(n[k]), scale), "code", r, k, f8_value(code[k]) * scale, from_bf16(n[k]));
}

void check_row(Rig& rig, const Form& f, const Data& d, const Outputs& o, size_t r) {
    const size_t at = r * kStreams * f.H, n = kStreams * f.H;
    Row          y = f.scatter ? rig.row<uint16_t>(o.x, at, n) : part(d.x, at, n);
    double       sum = 0.0;
    for (size_t i = 0; f.scatter && i < n; ++i) {
        rig.take("stream", r, i, y[i], scattered(f, d, r, i / f.H, i % f.H));
        sum += double(from_bf16(y[i])) * from_bf16(y[i]);
    }
    if (f.ms) {
        const float ms = *rig.claim<float>(o.ms, r, 1u);
        rig.check(near(ms, sum / double(n), 2e-6), "mean square", r, 0, ms, sum / double(n));
    }
    if (f.norm) check_norm(rig, f, d, o, y, r);
}

std::vector<tsim::Tensor> state_tensors(Rig& rig, const Form& f, const Data& d, Outputs& o) {
    o.x    = rig.io(d.x);
    o.ms   = rig.out(f.rows * 4u);
    o.norm = rig.out(size_t(f.H) * f.rows * 2u);
    return {ten(o.x, Dt::BF16, {f.H, kStreams, f.rows}), ten(rig.in(d.sub), Dt::BF16, {f.H, f.rows}),
            ten(rig.in(d.post), Dt::F32, {f.rows, kStreams}), ten(rig.in(d.mix), Dt::F32, {f.rows, kStreams * kStreams}),
            ten(rig.in(d.pre), Dt::F32, {f.rows, kStreams}), ten(rig.in(d.w), Dt::BF16, {f.H}),
            ten(o.ms, Dt::F32, {f.rows}), ten(o.norm, Dt::BF16, {f.H, f.rows})};
}

void run_rows(Rig& rig, const Form& f, const Data& d, const Outputs& o, std::vector<tsim::Tensor> t, std::vector<uint32_t> srfs) {
    rig.run(std::move(t), std::move(srfs), {f.rows, 1u, 1u}, {ceil_div(f.rows, kCores), 1u, 1u}, kMostBoxes);
    for (uint32_t r = 0; r < f.rows; ++r) {
        if (rig.ran(r)) check_row(rig, f, d, o, r);
    }
}

void fused(Rig& rig, uint32_t seed, const Form& f) {
    const Data d = make(f, seed);
    Outputs    o;
    auto       t = state_tensors(rig, f, d, o);
    o.codes = rig.out(size_t(f.H) * f.rows), o.scale = rig.out(f.rows * 4u);
    t.push_back(ten(o.codes, Dt::F8_143, {f.H, f.rows}));
    t.push_back(ten(o.scale, Dt::F32, {f.rows}));
    const uint32_t mode = f.scatter ? (f.norm ? 2u : 0u) : 1u;
    const uint32_t flags = (f.norm ? kWriteNorm : 0u) | (f.ms ? 0u : kSkipMs) | (f.bcast ? kBcast : 0u);
    run_rows(rig, f, d, o, std::move(t), {mode, flags, bits(1e-20f), bits(f.eps), f.rows});
}

void fast(Rig& rig, uint32_t seed, const Form& f, bool q32) {
    const Data d = make(f, seed);
    Outputs    o;
    auto       t = state_tensors(rig, f, d, o);
    const uint32_t plane = (f.H * f.rows + 255u) / 256u * 256u;
    if (q32) o.q32 = rig.out(size_t(f.H) * f.rows * 2u);
    o.codes = o.scale = rig.out(size_t(plane) + f.rows * 4u);
    o.scale_at = plane / 4u, o.coded_q32 = true;
    tsim::Tensor codes = ten(o.codes, Dt::F8_143, {f.H, f.rows, 2u});
    codes.stride[2]    = plane;
    t.push_back(ten(q32 ? o.q32 : o.norm, Dt::BF16, {f.H, f.rows}));
    t.push_back(codes);
    t.push_back(t[1]);  // the peers' rows, not read
    run_rows(rig, f, d, o, std::move(t), {(q32 ? kOutQ32 : 0u) | (f.bcast ? kBcast : 0u), bits(f.eps), f.rows});
}

void post(Rig& rig, uint32_t seed, const Form& f) {
    const Data d = make(f, seed);
    Outputs    o;
    o.x  = rig.io(d.x);
    o.ms = rig.out(f.rows * 4u);
    const auto x = ten(o.x, Dt::BF16, {f.H, kStreams, f.rows});
    std::vector<tsim::Tensor> t = {x, ten(rig.in(d.sub), Dt::BF16, {f.H, f.rows}), ten(rig.in(d.mix), Dt::F32, {f.rows, kStreams * kStreams}),
                                   ten(rig.in(d.post), Dt::F32, {f.rows, kStreams}), x, ten(o.ms, Dt::F32, {f.ms ? f.rows : 1u})};
    const int peers = rig.in(d.peers);
    for (uint32_t p = 0; f.parts && p < 3u; ++p) {
        t.push_back(ten(peers, Dt::BF16, {f.H, f.rows}));
        t.back().offset = size_t(p) * f.H * f.rows * 2u;
    }
    const uint32_t chunks = f.H / 128u, across = std::max(1u, kCores / f.rows);
    const Grid     grid = {f.ms ? 1u : chunks, f.rows, 1u};
    const Grid     box  = f.ms || f.rows > 8u ? Grid{grid[0], ceil_div(f.rows, kCores), 1u} : Grid{ceil_div(chunks, across), 1u, 1u};
    rig.run(std::move(t), {(f.ms ? 3u : 0u) | (f.parts ? 0x30u : 0u), 0u}, grid, box, f.rows <= 8u ? kCores : kMostBoxes);
    for (uint32_t r = 0; r < f.rows; ++r) {
        if (rig.ran(0u, r)) check_row(rig, f, d, o, r);
    }
}

std::string sized(const char* what, uint32_t rows) { return std::string(what) + "_" + std::to_string(rows); }

std::vector<Case> cases() {
    std::vector<Case> out;
    const uint32_t    H = 5120u;
    const auto add = [&](std::string name, const Form& f, auto run) { out.push_back({name, [=](Rig& r, uint32_t s) { run(r, s, f); }}); };
    for (uint32_t rows : {1u, 6u, 24u, 25u, 48u, 96u}) {
        add(sized("fused_scatter", rows), {H, rows, 1e-6f, true, false, false, false, false}, fused);
        add(sized("fused_scatter_ms", rows), {H, rows, 1e-6f, true, false, true, false, false}, fused);
        add(sized("fused_collapse", rows), {H, rows, 1e-6f, false, false, false, true, false}, fused);
        add(sized("fused_both", rows), {H, rows, 1e-20f, true, false, true, true, false}, fused);
        add(sized("fused_both_bcast", rows), {H, rows, 1e-6f, true, true, false, true, false}, fused);
        const Form f{H, rows, 1e-6f, true, false, true, true, false}, one{H, rows, 1e-20f, true, true, true, true, false};
        add(sized("fast", rows), f, [](Rig& r, uint32_t s, const Form& g) { fast(r, s, g, false); });
        add(sized("fast_q32", rows), f, [](Rig& r, uint32_t s, const Form& g) { fast(r, s, g, true); });
        add(sized("fast_bcast", rows), one, [](Rig& r, uint32_t s, const Form& g) { fast(r, s, g, false); });
    }
    for (uint32_t rows : {1u, 5u, 8u, 16u, 24u, 33u, 72u, 2048u}) {
        add(sized("post", rows), {H, rows, 1e-6f, true, false, false, false, false}, post);
        add(sized("post_ms", rows), {H, rows, 1e-6f, true, false, true, false, false}, post);
        if (rows > 24u) continue;
        add(sized("post_parts", rows), {H, rows, 1e-6f, true, false, false, false, true}, post);
        add(sized("post_parts_ms", rows), {H, rows, 1e-6f, true, false, true, false, true}, post);
    }
    return out;
}

}  // namespace

int main(int argc, char** argv) { return main_of(cases(), argc, argv); }
