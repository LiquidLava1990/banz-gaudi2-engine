// banz_key_score_exact_bf16 (slots on the lanes, dots in dim order) against the lane tree score kernel it replaces, in
// the vendor TPC simulator, on 4 bit data with one power of two scale per 32 dims (what the engine stores). The launch
// split is the engine's (idx_rows::space kind 0). Each case runs LAUNCHES launches in a row over the same scores, the
// positions moving on between them, so a later launch meets the earlier one's bytes. Scores must be byte equal.
//   test_key_score_exact                                     lists the cases
//   test_key_score_exact <sim.so> <live.o> <new.o> <case> <seed>
// case: <chats>x<rows a chat>_c<keys>_r<ratio>_h<heads>_<dense|cand>_<norm|edge|wide|far|spec|pad>
//   norm: block scales as recorded (q spread to 4, key spread to 5); edge: spreads up to 10 with aligned largest blocks;
//   wide: some keys and one q past the limit; far: scales near the ends of the range; spec: zero blocks, zero keys, NaN and
//   infinite keys; cancel: in some keys two large products of blocks 0 and 2 cancel and block 1 lies between them, so a
//   sum in dim order loses what the lane tree keeps (the guard must see these keys); pad: rows without a position between the others
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <random>

#include "../sim_ab.hpp"
#include "banz/core/key_search/idx_real_rows.hpp"

namespace {
namespace ir = banz::core::key_search::idx_rows;
constexpr uint32_t kBlock = 64u, kMc = 256u, kLaunches = 2u;

struct Case {
    uint32_t chats = 1, per = 6, c0 = 300, ratio = 1, h = 8;
    bool cand = false;
    std::string kind = "norm";
    uint32_t rows() const { return chats * per; }
};

const char* const kCases[] = {
    "1x6_c300_r1_h8_dense_norm",   "1x6_c1500_r2_h8_dense_norm", "2x6_c900_r2_h8_dense_norm",
    "4x6_c700_r2_h8_dense_norm",   "8x6_c1300_r2_h8_dense_norm", "8x6_c1300_r1_h8_dense_norm",
    "12x6_c500_r2_h8_dense_norm",  "16x6_c400_r2_h8_dense_norm", "8x6_c1300_r1_h8_cand_norm",
    "2x6_c2900_r1_h8_cand_norm",   "1x6_c700_r1_h32_dense_norm", "2x3_c700_r2_h16_cand_norm",
    "3x5_c500_r4_h12_dense_norm",  "3x2_c640_r1_h5_dense_norm",  "8x6_c600_r2_h8_dense_edge",
    "2x6_c600_r1_h8_cand_edge",    "8x6_c600_r2_h8_dense_wide",  "2x6_c600_r1_h8_cand_wide",
    "4x6_c500_r1_h8_dense_far",    "4x6_c500_r1_h8_dense_spec",  "8x6_c500_r2_h8_dense_pad",
    "4x6_c127_r1_h8_dense_norm",   "4x6_c5_r1_h8_dense_norm",    "8x6_c1300_r2_h8_cand_pad",
    "4x6_c700_r2_h8_dense_cancel", "2x6_c600_r1_h8_cand_cancel"};

Case parse(const std::string& s) {
    Case c;
    char mode[16] = {0}, kind[16] = {0};
    if (std::sscanf(s.c_str(), "%ux%u_c%u_r%u_h%u_%15[a-z]_%15[a-z]", &c.chats, &c.per, &c.c0, &c.ratio, &c.h, mode, kind) != 7)
        throw std::runtime_error("bad case " + s);
    c.cand = std::strcmp(mode, "cand") == 0;
    c.kind = kind;
    return c;
}

// One 128 value vector: 4 bit magnitudes times 2^e a block of 32; exponents base + 0 .. spread.
void fp4_vec(std::mt19937& g, uint16_t* out, int base, int spread, bool aligned) {
    static const float mag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const uint32_t low = g() % 4u;
    for (uint32_t b = 0; b < 4u; ++b) {
        int e = base + int(g() % uint32_t(spread + 1));
        if (aligned) e = base + (b == low ? 0 : spread);
        for (uint32_t d = 0; d < 32u; ++d) {
            const float m = aligned ? mag[7u - g() % 2u] : mag[g() % 8u];
            out[32u * b + d] = simab::to_bf16(std::ldexp((g() & 1u) && !aligned ? -m : m, e));
        }
        if (g() % 32u) out[32u * b] = simab::to_bf16(std::ldexp(6.0f, e));  // else a block of whatever came out
    }
}

// Blocks 0 and 2 become one value each, 2^e and sign2 * 2^e: with a q and a key like that the two products cancel.
void cancel_blocks(uint16_t* v, int e, float sign2) {
    for (const uint32_t b : {0u, 2u}) std::fill_n(v + 32u * b, 32u, uint16_t(0));
    v[0] = simab::to_bf16(std::ldexp(1.0f, e));
    v[64] = simab::to_bf16(std::ldexp(sign2, e));
}

struct Data {
    std::vector<uint16_t> q, w, keys;
    std::vector<int32_t> bt;
    uint32_t mb = 0, st = 0;
};

uint32_t reach(const Case& c, uint32_t chat, uint32_t launch) { return c.ratio * (c.c0 + 37u * chat) + 3u * launch; }

int32_t position(const Case& c, uint32_t row, uint32_t launch) {
    if (c.kind == "pad" && (row % 5u == 3u || row + 2u >= c.rows())) return -1;
    return int32_t(reach(c, row / c.per, launch) + row % c.per);
}

Data make(const Case& c, std::mt19937& g) {
    Data d;
    const uint32_t cmax = reach(c, c.chats - 1u, kLaunches) / c.ratio + c.per + 1u;
    d.mb = cmax / kBlock + 2u;
    const uint32_t n = c.cand ? 8u * std::min((cmax + 7u) / 8u, kMc) : cmax;
    d.st = (n + 127u) / 128u;
    d.q.resize(size_t(128u) * c.h * c.rows());
    d.keys.resize(size_t(128u) * kBlock * c.chats * d.mb);
    const bool edge = c.kind == "edge", wide = c.kind == "wide";
    const bool cancel = c.kind == "cancel";  // q spread 8 and key spread 2 pass, key spread 20 must not
    const int base = c.kind == "far" ? (g() % 2u ? -57 : 36) : -4;
    for (size_t i = 0; i < d.q.size(); i += 128u) {
        fp4_vec(g, &d.q[i], base, cancel ? 0 : (wide && g() % 60u == 0u ? 11 : (edge ? 5 : 4)), edge);
        if (cancel) cancel_blocks(&d.q[i], base + 8, 1.0f);
    }
    for (size_t i = 0; i < d.keys.size(); i += 128u) {
        fp4_vec(g, &d.keys[i], base, cancel ? 0 : (wide && g() % 900u == 0u ? 9 : 5), edge);
        if (cancel && g() % 300u == 0u) cancel_blocks(&d.keys[i], base + 20, -1.0f);
        if (c.kind != "spec") continue;
        const uint32_t x = g() % 512u;
        if (x < 64u) std::fill_n(&d.keys[i + 32u * (x % 4u)], 32u, uint16_t(0));
        if (x >= 64u && x < 80u) std::fill_n(&d.keys[i], 128u, uint16_t(x % 2u ? 0x8000 : 0));
        if (x == 80u) d.keys[i + g() % 128u] = 0x7FC0;
        if (x == 81u) d.keys[i + g() % 128u] = 0xFF80;
    }
    for (uint32_t i = 0; i < c.h * c.rows(); ++i) d.w.push_back(simab::to_bf16(std::normal_distribution<float>(0.0f, 30.0f)(g)));
    for (uint32_t r = 0; r < c.rows(); ++r)
        for (uint32_t i = 0; i < d.mb; ++i) d.bt.push_back(int32_t((r / c.per) * d.mb + (i * 7u + 3u) % d.mb));
    return d;
}

// Candidate blocks of each row: ascending, each row its own, -1 after the last.
std::vector<int32_t> candidates(const Case& c, const std::vector<int32_t>& pos) {
    std::vector<int32_t> v(size_t(kMc) * c.rows(), -1);
    for (uint32_t r = 0; r < c.rows(); ++r) {
        const int32_t nb = ((pos[r] + 1) / int32_t(c.ratio) + 7) / 8;
        const uint32_t step = nb > int32_t(kMc) ? 1u : 0u;
        uint32_t k = 0;
        for (int32_t i = 0; i < nb && k < kMc; i += 1 + int32_t(step * ((uint32_t(i) + r % c.per) % 3u == 0u)))
            v[size_t(r) * kMc + k++] = i;
    }
    return v;
}

struct Regions { int pos, cand; };

Regions bind(const Case& c, const Data& d, simab::Bench& b) {
    using tsim::Dt;
    const uint32_t R = c.rows();
    const int rq = simab::add_vec(b, d.q, false), rw = simab::add_vec(b, d.w, false);
    const int rp = simab::add_vec(b, std::vector<int32_t>(R, -1), false), rb = simab::add_vec(b, d.bt, false);
    const int rk = simab::add_vec(b, d.keys, false);
    const int rc = simab::add_vec(b, std::vector<int32_t>(size_t(kMc) * R, -1), false);
    const int rs = simab::add_out(b, size_t(d.st) * 128u * R * 2u);
    b.launch.tensors = {simab::ten(rq, Dt::BF16, {128u, c.h, R}), simab::ten(rw, Dt::BF16, {c.h, R}),
                        simab::ten(rp, Dt::I32, {R}), simab::ten(rb, Dt::I32, {d.mb, R}),
                        simab::ten(rk, Dt::BF16, {128u, kBlock, 1u, c.chats * d.mb}), simab::ten(rc, Dt::I32, {kMc, R}),
                        simab::ten(rs, Dt::BF16, {d.st * 128u, R})};
    const float scale = 0.0883883f;
    uint32_t ws = 0u;
    std::memcpy(&ws, &scale, 4u);
    b.launch.srfs = {c.ratio, c.cand ? 1u : 0u, ws};
    return {rp, rc};
}

struct Cost { uint64_t sum = 0, busiest = 0; };

void launch(const tsim::Api& api, const std::vector<uint8_t>& text, const Case& c, const Data& d, uint32_t n,
            const Regions& at, simab::Bench& b, Cost& cost) {
    std::vector<int32_t> pos;
    for (uint32_t r = 0; r < c.rows(); ++r) pos.push_back(position(c, r, n));
    const std::vector<int32_t> cand = candidates(c, pos);
    std::memcpy(b.mem.regions[size_t(at.pos)].data(), pos.data(), pos.size() * 4u);
    if (c.cand) std::memcpy(b.mem.regions[size_t(at.cand)].data(), cand.data(), cand.size() * 4u);
    const ir::Space sp = ir::space(0u, d.st * 128u, c.rows());
    b.mem.text = &text;
    for (uint32_t r = 0; r < c.rows(); r += sp.box[1])
        for (uint32_t t = 0; t < d.st; t += sp.box[0]) {
            const std::array<int, 5> off{int(t), int(r), 0, 0, 0};
            const std::array<int, 5> size{int(std::min(sp.box[0], d.st - t)), int(std::min(sp.box[1], c.rows() - r)), 1, 1, 1};
            const uint64_t cyc = tsim::run_box(api, b.mem, text, b.launch, off, size, nullptr);
            cost.sum += cyc;
            cost.busiest = std::max(cost.busiest, cyc);
        }
    b.mem.text = nullptr;
}

int run(char** a) {
    tsim::Api api;
    api.load(a[1]);
    const auto live = tsim::elf_text(a[2]), fresh = tsim::elf_text(a[3]);
    const Case c = parse(a[4]);
    std::mt19937 g(977u + 7919u * uint32_t(std::atoi(a[5])) + c.chats * 31u + c.c0);
    const Data d = make(c, g);
    simab::Bench x, y;
    const Regions rx = bind(c, d, x), ry = bind(c, d, y);
    size_t diff = 0, first = SIZE_MAX;
    Cost cx, cy;
    for (uint32_t n = 0; n < kLaunches; ++n) {
        launch(api, live, c, d, n, rx, x, cx);
        launch(api, fresh, c, d, n, ry, y, cy);
        size_t at = SIZE_MAX;
        diff += simab::diff_bytes(x, y, &at);
        first = std::min(first, at);
    }
    const bool ok = diff == 0u && simab::clean(x) && simab::clean(y) && simab::written_bytes(x) > 0u;
    std::printf("case %s seed %s cycles live %llu new %llu busiest %llu %llu ratio %.3f diff_bytes %zu first %zx %s\n", a[4], a[5],
                (unsigned long long)cx.sum, (unsigned long long)cy.sum, (unsigned long long)cx.busiest,
                (unsigned long long)cy.busiest, double(cy.busiest) / double(cx.busiest), diff, first, ok ? "EQUAL" : "DIFF");
    return ok ? 0 : 1;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc == 1) {
        for (const char* c : kCases) std::puts(c);
        return 0;
    }
    if (argc != 6) return 2;
    return run(argv);
}
