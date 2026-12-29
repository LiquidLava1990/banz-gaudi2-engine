// The Qwen4 step's rows without a check of their own, against plain host formulas, launched as the engine does
// (tools/banz_qwen4_direct_decode.hpp):
//   hc_*    qwen4_hc_ops_bf16: mode 3 one row to four streams, 7 the norm of each stream, 6 the routed experts' sum
//   post_*  banz_qwen4_mega_post_f8_bf16: the block's output (with the gated shared expert) into the four streams, then
//           their norms: mode 0 and mode 1 as the two launches of a chain
//   gdn_*   banz_qwen4_gdn_tile4_cow_w2: convolution, gated delta rule and output norm of a checked draft, every token's
//           state kept in a slot of its own
#include "plain_rig.hpp"

namespace {

using namespace plain;
using simab::ten;
using tsim::Dt;

constexpr uint32_t kH = 2048u, kStreams = 4u, kWide = kH * kStreams, kParts = 24u, kExperts = 8u;
constexpr double   kGateSlack = 3e-6;  // sigmoid or exponential by polynomial in FP32, relative

double sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }
double silu(double x) { return x * sigmoid(x); }

// weight stored as weight - 1
std::vector<Spread> norm_plus_one(const Row& x, const uint16_t* w, double eps) {
    double sum = 0.0;
    for (uint16_t v : x) sum += double(from_bf16(v)) * from_bf16(v);
    const double        k = 1.0 / std::sqrt(sum / double(x.size()) + eps);
    std::vector<Spread> y(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        const double v = k * from_bf16(x[i]) * (1.0 + from_bf16(w[i]));
        y[i]           = spread(v, std::fabs(v) * kNormSlack);
    }
    return y;
}
void check_norms(Rig& rig, const char* what, size_t r, const Row& x, const Row& gamma, int out) {
    const uint16_t* got = rig.claim<uint16_t>(out, r * kWide, kWide);
    for (size_t s = 0; s < kStreams; ++s) {
        const auto want = norm_plus_one(part(x, s * kH, kH), &gamma[s * kH], 1e-6);
        for (size_t k = 0; k < kH; ++k) rig.take(what, r, s * kH + k, got[s * kH + k], want[k]);
    }
}

void repeat4(Rig& rig, uint32_t seed, uint32_t rows, uint32_t copies) {
    std::mt19937 g(503u + seed * 7919u + rows);
    const Row    x = random_row(g, size_t(kH) * rows, 1.0f);
    const int    out = rig.out(size_t(kH) * copies * rows * 2u), none = rig.in(Row(16, 0));
    const uint32_t units = kH / 128u;
    rig.run({ten(rig.in(x), Dt::BF16, {kH, rows}), ten(none, Dt::BF16, {16u}), ten(none, Dt::BF16, {16u}), ten(out, Dt::BF16, {kH * copies, rows})},
            {3u, copies, bits(1.0f)}, {units, rows, 1u}, {ceil_div(units * rows, kCores), 1u, 1u}, ~0u);
    for (size_t r = 0; r < rows; ++r) {
        const uint16_t* got = rig.claim<uint16_t>(out, r * kH * copies, size_t(kH) * copies);
        for (size_t k = 0; k < size_t(kH) * copies; ++k) rig.take("copy", r, k, got[k], exact(x[r * kH + k % kH]));
    }
}

void norms(Rig& rig, uint32_t seed, uint32_t rows) {
    std::mt19937 g(601u + seed * 7919u + rows);
    const Row    x = mixed_rows(g, kH, size_t(kStreams) * rows, 1.3f), gamma = random_row(g, kWide, 0.3f);
    const int    out = rig.out(size_t(kWide) * rows * 2u), none = rig.in(Row(16, 0));
    rig.run({ten(rig.in(x), Dt::BF16, {kWide, rows}), ten(rig.in(gamma), Dt::BF16, {kWide}), ten(none, Dt::BF16, {16u}), ten(out, Dt::BF16, {kWide, rows})},
            {7u, kH, bits(1e-6f)}, {kStreams, rows, 1u}, {1u, ceil_div(rows, 6u), 1u}, ~0u);
    for (size_t r = 0; r < rows; ++r) check_norms(rig, "stream norm", r, part(x, r * kWide, kWide), gamma, out);
}

void expert_sum(Rig& rig, uint32_t seed, uint32_t rows) {
    std::mt19937   g(701u + seed * 7919u + rows);
    const Row      x = random_row(g, size_t(kH) * kExperts * rows, 1.1f);
    const auto     w = uniform(g, size_t(kExperts) * rows, 0.0f, 0.5f);
    const int      out = rig.out(size_t(kH) * rows * 2u), none = rig.in(Row(16, 0));
    const uint32_t units = kH / 128u;
    rig.run({ten(rig.in(x), Dt::BF16, {kH, kExperts, rows}), ten(rig.in(w), Dt::F32, {kExperts, rows}), ten(none, Dt::BF16, {16u}), ten(out, Dt::BF16, {kH, rows})},
            {6u, kExperts, bits(1.0f)}, {units, rows, 1u}, {ceil_div(units * rows, kCores), 1u, 1u}, ~0u);
    for (size_t r = 0; r < rows; ++r) {
        const uint16_t* got = rig.claim<uint16_t>(out, r * kH, kH);
        for (size_t k = 0; k < kH; ++k) {
            double v = 0.0, size = 0.0;
            for (size_t e = 0; e < kExperts; ++e) {
                const double t = double(w[r * kExperts + e]) * from_bf16(x[(r * kExperts + e) * kH + k]);
                v += t, size += std::fabs(t);
            }
            rig.take("expert sum", r, k, got[k], spread(v, 9.0 * kStep * size));
        }
    }
}

struct PostData {
    Row h, sub, shared, mixed, gate, inj, gamma;
};
// The block's output of row r: y = bf16(sub + sigmoid(mixed . gate) * shared), or sub alone.
std::vector<Spread> block_row(const PostData& d, size_t r, bool shared) {
    std::vector<Spread> y(kH);
    double              dot = 0.0, size = 0.0;
    for (size_t k = 0; k < kH && shared; ++k) {
        const double t = double(from_bf16(d.mixed[r * kH + k])) * from_bf16(d.gate[k]);
        dot += t, size += std::fabs(t);
    }
    const double g = sigmoid(dot), room = 40.0 * kStep * size + kGateSlack;
    for (size_t k = 0; k < kH; ++k) {
        const double s = from_bf16(d.sub[r * kH + k]), t = shared ? g * from_bf16(d.shared[r * kH + k]) : 0.0;
        y[k] = shared ? spread(s + t, std::fabs(t) * room + 2.0 * kStep * (std::fabs(s) + std::fabs(t))) : exact(d.sub[r * kH + k]);
    }
    return y;
}

// The logits have a spare pair at the end: the simulator loads a scalar BF16 as 4 bytes.
// `behind`: the injection logits lie behind 320 low rank values of the same row, as the combined product leaves them.
void post(Rig& rig, uint32_t seed, uint32_t rows, bool shared, bool norm, bool behind) {
    std::mt19937   g(809u + seed * 7919u + rows * 5u + (shared ? 1u : 0u));
    const uint32_t lead = behind ? 320u : 0u, wide = lead + kStreams;
    const PostData d = {random_row(g, size_t(kWide) * rows, 1.5f), mixed_rows(g, kH, rows, 0.8f), random_row(g, size_t(kH) * rows, 0.7f),
                        random_row(g, size_t(kH) * rows, 1.0f),    random_row(g, kH, 0.03f),      random_row(g, size_t(wide) * rows + 2u, 6.0f),
                        random_row(g, kWide, 0.3f)};
    const int      h = rig.io(d.h), out = rig.out(size_t(kWide) * rows * 2u), none = rig.in(Row(256, 0));
    const int      ss = rig.out(size_t(kParts) * rows * 4u), top = rig.out(size_t(kParts) * rows * 4u);
    tsim::Tensor   inj = ten(rig.in(d.inj), Dt::BF16, {kStreams, rows});
    inj.stride[1] = wide, inj.offset = size_t(lead) * 2u;
    const std::vector<tsim::Tensor> t = {
        ten(h, Dt::BF16, {kWide, rows}), ten(rig.in(d.sub), Dt::BF16, {kH, rows}),
        ten(shared ? rig.in(d.shared) : rig.in(Row(size_t(kH) * rows, 0)), Dt::BF16, {kH, rows}),
        ten(shared ? rig.in(d.mixed) : rig.in(Row(size_t(kH) * rows, 0)), Dt::BF16, {kH, rows}), ten(rig.in(d.gate), Dt::BF16, {kH, 1u}), inj,
        ten(rig.in(d.gamma), Dt::BF16, {kWide}), ten(h, Dt::BF16, {kWide, rows}), ten(out, Dt::BF16, {kWide, rows}), ten(none, Dt::U8, {16u}),
        ten(none, Dt::F32, {16u}), ten(ss, Dt::F32, {kParts, rows}), ten(top, Dt::F32, {kParts, rows})};
    const auto pass = [&](uint32_t mode, uint32_t flags) {
        rig.run(t, {mode, kH, kParts, flags, bits(0.25f), bits(1e-6f), bits(1.0f)}, {kParts, rows, 1u}, {1u, rows, 1u}, ~0u);
    };
    pass(0u, (shared ? 1u : 0u) | (norm ? 0u : 32u));
    if (norm) pass(1u, (shared ? 1u : 0u) | 4u), rig.claim<float>(ss, 0, size_t(kParts) * rows), rig.claim<float>(top, 0, size_t(kParts) * rows);
    for (size_t r = 0; r < rows; ++r) {
        const auto y   = block_row(d, r, shared);
        const Row  now = rig.row<uint16_t>(h, r * kWide, kWide);
        for (size_t i = 0; i < kWide; ++i) {
            const double w = 2.0 * sigmoid(0.25 * from_bf16(d.inj[r * wide + lead + i / kH])), x = from_bf16(d.h[r * kWide + i]);
            const Spread& b = y[i % kH];
            const double  a = x + w * from_bf16(b.lo), z = x + w * from_bf16(b.hi), v = x + w * from_bf16(b.mid);
            const double  room = std::fabs(w * from_bf16(b.mid)) * kGateSlack + 2.0 * kStep * (std::fabs(x) + std::fabs(v));
            rig.take("stream", r, i, now[i], {bf16_of(v), bf16_of(std::min(a, z) - room), bf16_of(std::max(a, z) + room)});
        }
        if (norm) check_norms(rig, "stream norm", r, now, d.gamma, out);
    }
}

// ---- gated delta rule ----

constexpr uint32_t kKeyHeads = 16u, kHeads = 32u, kDim = 128u, kQkv = (2u * kKeyHeads + kHeads) * kDim, kQkvz = kQkv + kHeads * kDim;
constexpr double   kStateSlack = 2e-5;  // products over 128 values, decay and gates in FP32, relative to the terms' size

struct Gdn {
    uint32_t             chats, tokens, slots;
    int                  init;  // 0 no state yet, 1 a state this kernel stored, 2 a state in plain order
    Row                  x, conv, past, ab, weight;
    std::vector<float>   decay, bias, state;
    std::vector<int32_t> first, slot, has, conv_to, state_to;
};

// Where the kernel stores key value `k` of value row `v` (banz_recurrent_tile4.h): in every group of four rows, row and
// 16 value slice are swapped inside each half of the row.
size_t tiled(size_t v, size_t k) {
    const size_t slice = (k % 64u) / 16u;
    return ((v & ~size_t(3)) + slice) * kDim + (k / 64u) * 64u + (v % 4u) * 16u + k % 16u;
}

Gdn make_gdn(uint32_t seed, uint32_t chats, uint32_t tokens, int init) {
    std::mt19937 g(907u + seed * 7919u + chats * 31u + tokens);
    Gdn          d{chats, tokens, chats * (tokens + 1u) + 1u, init, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}};
    const size_t rows = size_t(chats) * tokens;
    d.x      = random_row(g, kQkvz * rows, 1.4f);
    d.conv   = random_row(g, kQkv * 4u, 0.6f);
    d.past   = random_row(g, size_t(kQkv) * 3u * chats, 1.4f);
    d.ab     = random_row(g, 2u * kHeads * rows + 2u, 1.5f);  // a spare pair, as for the logits of post_*
    d.weight = random_row(g, kDim, 0.4f);
    d.decay  = uniform(g, kHeads, -2.0f, 1.5f);
    d.bias   = uniform(g, kHeads, -5.0f, -1.0f);
    d.state  = uniform(g, size_t(kDim) * kDim * kHeads * d.slots, -0.6f, 0.6f);
    for (uint32_t c = 0; c <= chats; ++c) d.first.push_back(int32_t(c * tokens));
    for (uint32_t c = 0; c < chats; ++c) {
        d.slot.push_back(int32_t(chats - 1u - c)), d.has.push_back(init);
        for (uint32_t t = 0; t < tokens; ++t) d.state_to.push_back(int32_t(chats + c * tokens + t)), d.conv_to.push_back(int32_t(c * tokens + t));
    }
    return d;
}

// One value head of one chat: state and outputs token by token in FP64.
class Head {
  public:
    Head(const Gdn& d, size_t chat, size_t head) : d_(d), chat_(chat), head_(head), s_(size_t(kDim) * kDim, 0.0), size_(kDim, 0.0) {
        const float* from = &d.state[size_t(d.slot[chat]) * kHeads * kDim * kDim + head * kDim * kDim];
        for (size_t v = 0; v < kDim && d.init != 0; ++v) {
            for (size_t k = 0; k < kDim; ++k) s_[v * kDim + k] = from[d.init == 1 ? tiled(v, k) : v * kDim + k];
        }
    }
    // Moves to token t; `open` stays set once an input of the rule may have rounded either way.
    void step(size_t t) {
        const size_t row = chat_ * d_.tokens + t, kh = head_ / (kHeads / kKeyHeads);
        const auto   q = unit(row, t, kh * kDim, 1.0 / std::sqrt(128.0)), k = unit(row, t, (kKeyHeads + kh) * kDim, 1.0);
        const auto   v = conv(row, t, (2u * kKeyHeads + head_) * kDim);
        const double a = from_bf16(d_.ab[row * 2u * kHeads + head_]), b = from_bf16(d_.ab[row * 2u * kHeads + kHeads + head_]);
        const double keep = std::exp(-std::exp(double(d_.decay[head_])) * std::log1p(std::exp(a + double(d_.bias[head_])))), gate = sigmoid(b);
        out.assign(kDim, 0.0), out_size.assign(kDim, 0.0);
        for (size_t r = 0; r < kDim; ++r) {
            double* s = &s_[r * kDim];
            double  sum = 0.0;
            for (size_t i = 0; i < kDim; ++i) s[i] *= keep, sum += s[i] * k[i];
            const double add = (from_bf16(v[r].mid) - sum) * gate;
            size_[r]         = std::max(size_[r], std::fabs(add) + 0.6);
            for (size_t i = 0; i < kDim; ++i) s[i] += add * k[i], out[r] += s[i] * q[i], out_size[r] += std::fabs(s[i] * q[i]);
        }
    }
    const std::vector<double>& state() const { return s_; }
    double                     room(size_t v) const { return size_[v] * (open ? 1.0 / 64.0 : kStateSlack); }
    std::vector<double>        out, out_size;
    bool                       open = false;

  private:
    // y = bf16(silu(sum of the last four inputs by their weights)), 128 columns from `at`.
    std::vector<Spread> conv(size_t row, size_t t, size_t at) {
        std::vector<Spread> y(kDim);
        for (size_t i = 0; i < kDim; ++i) {
            double v = 0.0, size = 0.0;
            for (size_t j = 0; j < 4u; ++j) {  // j = 3: this token
                const size_t   back = 3u - j;
                const uint16_t x    = back <= t ? d_.x[(row - back) * kQkvz + at + i]
                                                : (d_.init != 0 ? d_.past[(chat_ * 3u + (3u + t - back)) * kQkv + at + i] : uint16_t(0));
                const double   p    = double(from_bf16(x)) * from_bf16(d_.conv[j * kQkv + at + i]);
                v += p, size += std::fabs(p);
            }
            y[i] = spread(silu(v), size * 6.0 * kStep + std::fabs(silu(v)) * kGateSlack);
            open = open || y[i].open();
        }
        return y;
    }
    std::vector<double> unit(size_t row, size_t t, size_t at, double scale) {
        const auto y = conv(row, t, at);
        double     sum = 1e-6;
        for (const Spread& v : y) sum += double(from_bf16(v.mid)) * from_bf16(v.mid);
        std::vector<double> u(kDim);
        for (size_t i = 0; i < kDim; ++i) u[i] = from_bf16(y[i].mid) / std::sqrt(sum) * scale;
        return u;
    }

    const Gdn&          d_;
    size_t              chat_, head_;
    std::vector<double> s_, size_;
};

// Output of one head: o = bf16(rule), n = bf16(w * bf16(o / rms)), bf16(n * silu's gate of z). Head open: a wider room.
void check_out(Rig& rig, const Gdn& d, const Head& h, size_t row, size_t head, int out) {
    const uint16_t* got = rig.claim<uint16_t>(out, (row * kHeads + head) * kDim, kDim);
    std::vector<Spread> o(kDim);
    double              sum = 0.0, wide = 0.0;
    for (size_t i = 0; i < kDim; ++i) {
        o[i] = spread(h.out[i], h.out_size[i] * (h.open ? 1.0 / 64.0 : kStateSlack));
        const double m = from_bf16(o[i].mid), e = std::max(std::fabs(from_bf16(o[i].hi) - m), std::fabs(m - from_bf16(o[i].lo)));
        sum += m * m, wide += 2.0 * std::fabs(m) * e;
    }
    const double k = 1.0 / std::sqrt(sum / kDim + 1e-6), room = kNormSlack + (sum > 0.0 ? 0.5 * wide / sum : 0.0);
    for (size_t i = 0; i < kDim; ++i) {
        const double g = from_bf16(d.weight[i]), z = from_bf16(d.x[row * kQkvz + kQkv + head * kDim + i]);
        const auto   end = [&](double v, double side) {
            v += side * std::fabs(v) * room;
            const double n = from_bf16(bf16_of(from_bf16(bf16_of(v * k)) * g));
            return n * sigmoid(z);
        };
        const double lo = end(from_bf16(o[i].lo), -1.0), hi = end(from_bf16(o[i].hi), 1.0), mid = end(from_bf16(o[i].mid), 0.0);
        const double a = std::min({lo, hi, mid}), b = std::max({lo, hi, mid});
        rig.take("output", row, head * kDim + i, got[i], {bf16_of(mid), bf16_of(a - std::fabs(a) * kGateSlack), bf16_of(b + std::fabs(b) * kGateSlack)});
    }
}

void check_kept(Rig& rig, const Gdn& d, const Head& h, size_t chat, size_t t, size_t head, int state) {
    const size_t to  = size_t(d.state_to[chat * d.tokens + t]);
    const float* got = rig.claim<float>(state, (to * kHeads + head) * kDim * kDim, size_t(kDim) * kDim);
    for (size_t v = 0; v < kDim; ++v) {
        for (size_t k = 0; k < kDim; ++k) {
            const double want = h.state()[v * kDim + k], have = got[tiled(v, k)];
            rig.check(std::fabs(have - want) <= h.room(v), "kept state", head * kDim + v, k, have, want);
        }
    }
}

void gdn(Rig& rig, uint32_t seed, uint32_t chats, uint32_t tokens, int init) {
    const Gdn      d = make_gdn(seed, chats, tokens, init);
    const uint32_t rows = chats * tokens;
    const int      state = rig.io(d.state), out = rig.out(size_t(kHeads) * kDim * rows * 2u), kept = rig.out(size_t(kQkv) * 3u * rows * 2u);
    rig.run({ten(rig.in(d.x), Dt::BF16, {kQkvz, rows}), ten(rig.in(d.conv), Dt::BF16, {kQkv, 4u}), ten(rig.in(d.past), Dt::BF16, {kQkv, 3u, chats}),
             ten(kept, Dt::BF16, {kQkv, 3u, rows}), ten(rig.in(d.conv_to), Dt::I32, {tokens, chats}), ten(rig.in(d.ab), Dt::BF16, {2u * kHeads, rows}),
             ten(rig.in(d.decay), Dt::F32, {kHeads}), ten(rig.in(d.bias), Dt::F32, {kHeads}), ten(state, Dt::F32, {kDim, kDim, kHeads, d.slots}),
             ten(rig.in(d.state_to), Dt::I32, {tokens, chats}), ten(rig.in(d.weight), Dt::BF16, {kDim}), ten(out, Dt::BF16, {kHeads * kDim, rows}),
             ten(rig.in(d.first), Dt::I32, {chats + 1u}), ten(rig.in(d.slot), Dt::I32, {chats}), ten(rig.in(d.has), Dt::I32, {chats})},
            {chats, kKeyHeads, kHeads, ~0u, bits(0.08838834764831845f), chats, 1u, ~0u, bits(1e-6f), 0u, 15u}, {1u, kHeads, chats}, {1u, 1u, 1u}, 6u);
    for (size_t c = 0; c < chats; ++c) {
        for (size_t head = 0; head < kHeads; ++head) {
            if (!rig.ran(0u, uint32_t(head), uint32_t(c))) continue;
            Head h(d, c, head);
            for (size_t t = 0; t < tokens; ++t) {
                h.step(t);
                check_out(rig, d, h, c * tokens + t, head, out);
                check_kept(rig, d, h, c, t, head, state);
                for (size_t col : {head / 2u, kKeyHeads + head / 2u, 2u * kKeyHeads + head}) {  // a pair's first head keeps the pair's q and k
                    if (col < 2u * kKeyHeads && head % 2u != 0u) continue;
                    for (size_t back = 0; back < 3u; ++back) {
                        const uint16_t* got = rig.claim<uint16_t>(kept, ((c * tokens + t) * 3u + 2u - back) * kQkv + col * kDim, kDim);
                        for (size_t i = 0; i < kDim; ++i) {
                            const size_t   at   = col * kDim + i;
                            const uint16_t want = back <= t ? d.x[(c * tokens + t - back) * kQkvz + at]
                                                            : (init != 0 ? d.past[(c * 3u + 3u + t - back) * kQkv + at] : uint16_t(0));
                            rig.take("kept input", c * tokens + t, at, got[i], exact(want));
                        }
                    }
                }
            }
        }
    }
}

std::vector<Case> cases() {
    std::vector<Case> out;
    const auto name = [](const char* what, uint32_t rows) { return std::string(what) + "_" + std::to_string(rows); };
    for (uint32_t rows : {1u, 4u, 7u, 8u, 25u, 32u}) {
        out.push_back({name("hc_repeat", rows), [=](Rig& r, uint32_t s) { repeat4(r, s, rows, 4u); }});
        out.push_back({name("hc_tap", rows), [=](Rig& r, uint32_t s) { repeat4(r, s, rows, 1u); }});
        out.push_back({name("hc_norm", rows), [=](Rig& r, uint32_t s) { norms(r, s, rows); }});
        out.push_back({name("hc_experts", rows), [=](Rig& r, uint32_t s) { expert_sum(r, s, rows); }});
        out.push_back({name("post_shared", rows), [=](Rig& r, uint32_t s) { post(r, s, rows, true, true, rows > 1u); }});
        out.push_back({name("post_plain", rows), [=](Rig& r, uint32_t s) { post(r, s, rows, false, true, false); }});
        out.push_back({name("post_streams", rows), [=](Rig& r, uint32_t s) { post(r, s, rows, true, false, rows > 1u); }});
    }
    for (int init : {0, 1, 2}) {
        const std::string end = init == 0 ? "_fresh" : (init == 1 ? "_kept" : "_plain");
        for (uint32_t tokens : {1u, 4u, 8u}) out.push_back({"gdn_1x" + std::to_string(tokens) + end, [=](Rig& r, uint32_t s) { gdn(r, s, 1u, tokens, init); }});
        for (uint32_t chats : {2u, 8u}) out.push_back({"gdn_" + std::to_string(chats) + "x4" + end, [=](Rig& r, uint32_t s) { gdn(r, s, chats, 4u, init); }});
    }
    return out;
}

}  // namespace

int main(int argc, char** argv) { return main_of(cases(), argc, argv); }
