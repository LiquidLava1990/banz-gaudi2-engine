// Simulator test of the early fetch stages of the dynamic HBM QMAN code (banz/core/dyn_qman_fetch.hpp): the matrix
// queue can fetch W13 stages 0 and 1 before the pack kernel patches them, so those stages run whatever code the
// previous layer left. The cure writes them active at every launch: here the real pack kernel (EP4 pack, EP4 router
// pack, TP4 pack) runs one layer each with 0, 1, 2 and 5 active experts on this rank, and the windows of stages below
// kDynQmanEarlyFetchStages must hold the same active bytes in every layer (equal to the host image the session loads
// before the first launch), stages from the count on must follow the layer's experts, and no access leaves its region.
// Control: the same kernel with the count 0 in its config (the build before the cure) must differ.
// usage: test_dyn_qman_early <libtpcsim.so> <pack.o> <ep4|router|tp4> <fixed|control>
// Simulator time is not a speed result.
#include <cstdlib>

#include "banz/core/dyn_qman_fetch.hpp"
#include "tpcsim.hpp"

namespace {

namespace core = banz::core;

constexpr uint32_t kH = 5120u, kM = 8u, kJ = 6u, kR = 1u, kE = 384u;
constexpr int      kCases[] = {0, 1, 2, 5};

enum class Kind { Ep4, Router, Tp4 };

struct Geo {  // one kernel's config geometry
    uint32_t cfg_words = 256u, k_sram = 18u, n_w13 = 18u, n_w2 = 9u, q_u32 = 84u * 64u;
    uint32_t early_idx = 197u, slots_per_w13 = 1u;
};

Geo geo_of(Kind k) {
    Geo g;
    if (k == Kind::Tp4) {
        g.cfg_words = 64u, g.k_sram = 36u, g.n_w13 = 9u, g.n_w2 = 5u, g.q_u32 = 18u * 64u + 10u * 128u;
        g.early_idx = 61u, g.slots_per_w13 = 4u;
    }
    return g;
}

// Base addresses written into the code (numbers only); x starts near a 4 GiB edge so the high word carries.
constexpr uint64_t kX = 0x00001000FFFFF000ULL, kY13 = 0x0000200000000100ULL, kAct = 0x0000300000000200ULL;
constexpr uint64_t kY2 = 0x0000400000000300ULL, kB0 = 0x0000000001000000ULL, kB1 = 0x0000000002680000ULL;

void put64(std::vector<uint32_t>& c, uint32_t i, uint64_t v) {
    c[i] = uint32_t(v), c[i + 1u] = uint32_t(v >> 32u);
}

std::vector<uint32_t> make_cfg(Kind k, const Geo& g, uint32_t early) {
    std::vector<uint32_t> c(g.cfg_words, 0u);
    if (k == Kind::Tp4) {
        for (uint32_t b = 0; b < g.n_w13; ++b) c[b] = (2u * b) * 64u, c[12u + b] = (2u * b + 1u) * 64u;
        for (uint32_t p = 0; p < g.n_w2; ++p) c[24u + p] = 18u * 64u + (2u * p) * 128u, c[30u + p] = c[24u + p] + 128u;
        put64(c, 36u, kX), c[38] = kH * kM, put64(c, 39u, kY13), c[41] = 1152u * kM * 2u;
        put64(c, 42u, kAct), c[44] = 576u * kM, put64(c, 45u, kY2), c[47] = kH * kM * 2u;
        put64(c, 48u, kB0), c[50] = kH * 1152u, put64(c, 51u, kB1), c[53] = g.n_w13;
        put64(c, 54u, kB0), c[56] = 576u * kH, put64(c, 57u, kB1), c[59] = g.n_w2, c[60] = g.k_sram;
        c[g.early_idx] = early;
        return c;
    }
    for (uint32_t i = 0; i < 108u; ++i) c[i] = uint32_t(-1);
    for (uint32_t s = 0; s < g.n_w13; ++s) c[s] = (2u * s) * 64u, c[36u + s] = (2u * s + 1u) * 64u;
    for (uint32_t p = 0; p < g.n_w2; ++p) c[72u + p] = (36u + 2u * p) * 64u, c[90u + p] = (37u + 2u * p) * 64u;
    for (uint32_t i = 140u; i <= 195u; ++i) c[i] = uint32_t(-1);
    for (uint32_t s = 0; s < g.n_w13; ++s) c[140u + s] = (54u + s) * 64u;
    for (uint32_t p = 0; p < g.n_w2; ++p) c[176u + p] = (72u + p) * 64u;
    c[194] = 81u * 64u, c[195] = 82u * 64u, c[196] = 12u;
    put64(c, 108u, kX), c[110] = kH * kM, put64(c, 111u, kY13), c[113] = 4608u * kM * 2u;
    put64(c, 114u, kAct), c[116] = 2304u * kM, put64(c, 117u, kY2), c[119] = kH * kM * 2u;
    put64(c, 120u, kB0), c[122] = kH * 4608u, put64(c, 123u, kB1), c[125] = g.n_w13;
    put64(c, 126u, kB0), c[128] = 2304u * kH, put64(c, 129u, kB1), c[131] = g.n_w2;
    c[132] = g.k_sram, c[133] = 96u, c[134] = 0u, c[135] = 4u, c[136] = 1u, c[137] = 1u;
    c[g.early_idx] = early;
    return c;
}

// The active window of W13 stage b as the session's first image holds it (the host side of the cure).
std::array<uint32_t, 64> active_window(Kind k, const std::vector<uint32_t>& c, uint32_t b) {
    std::array<uint32_t, 64> w{};
    core::dyn_qman_fill_nop(w.data(), 64u);
    const bool tp4 = k == Kind::Tp4;
    auto rd = [&](uint32_t i) { return uint64_t(c[i]) | (uint64_t(c[i + 1u]) << 32u); };
    const uint64_t x = rd(tp4 ? 36u : 108u), y = rd(tp4 ? 39u : 111u), bank = rd((b & 1u) ? (tp4 ? 51u : 123u) : (tp4 ? 48u : 120u));
    const uint64_t xs = c[tp4 ? 38u : 110u], ys = c[tp4 ? 41u : 113u], ws = tp4 ? c[50u] : 0u;
    const uint32_t slots = tp4 ? 4u : 1u;
    for (uint32_t s = 0; s < slots; ++s) {
        const uint64_t kk = uint64_t(b) * slots + s;
        core::dyn_qman_put_mme_exec(w.data() + 16u * s, y + kk * ys, x + kk * xs, bank + uint64_t(s) * ws);
    }
    return w;
}

struct Bench {
    tsim::Memory mem;
    int x = -1, idx = -1, tw = -1, sx = -1, act = -1, xe = -1, cnt = -1, etw = -1, esx = -1, em = -1, meta = -1;
    int code = -1, cfg = -1, ovf = -1, logits = -1, bias = -1, bias_vl = -1, img = -1;
};

tsim::Tensor ten(int region, tsim::Dt dt, std::initializer_list<uint32_t> dims) {
    tsim::Tensor t;
    t.region = region, t.dt = dt, t.rank = uint32_t(dims.size());
    size_t i = 0u;
    for (const uint32_t d : dims) t.size[i++] = d;
    return t;
}

template <typename T>
void put(tsim::Memory& m, int region, const std::vector<T>& v) {
    std::memcpy(m.regions[size_t(region)].data(), v.data(), v.size() * sizeof(T));
}

// Picks of the one row: n local experts of rank 0 (EP4: gid % 4 == 0; TP4: any id), the rest remote or empty.
std::vector<int32_t> picks(Kind k, int n) {
    std::vector<int32_t> v(kJ);
    for (int j = 0; j < int(kJ); ++j) {
        if (k == Kind::Tp4) v[size_t(j)] = j < n ? 10 + j : -1;
        else v[size_t(j)] = j < n ? 4 * (10 + j) : 4 * (20 + j) + 1;
    }
    return v;
}

void build(Bench& b, Kind k, const Geo& g, const std::vector<uint32_t>& cfg, int n) {
    tsim::Memory& m = b.mem;
    b.x    = m.add(kH * kR, false, 0x11);
    b.sx   = m.add(kR * 4u, false, 0);
    b.act  = m.add(kR * 4u, false, 0);
    b.xe   = m.add(size_t(kH) * kM * g.k_sram, true, 0);
    b.cnt  = m.add(64u * 4u * g.k_sram, true, 0);
    b.etw  = m.add(64u * 4u * g.k_sram, true, 0);
    b.esx  = m.add(64u * 4u * g.k_sram, true, 0);
    b.em   = m.add(64u * 4u * kJ * kR, true, 0);
    b.meta = m.add(64u * 4u * 2u, true, 0);
    b.code = m.add(size_t(g.q_u32) * 4u, true, 0xEE);
    b.cfg  = m.add(size_t(g.cfg_words) * 4u, false, 0);
    b.ovf  = m.add(64u * 4u, true, 0);
    put(m, b.cfg, cfg);
    put(m, b.sx, std::vector<float>(kR, 1.0f));
    if (k == Kind::Router) {
        std::vector<float> lg(kE, -6.0f);
        for (const int32_t gid : picks(k, n)) lg[size_t(gid)] = 6.0f;
        b.logits  = m.add(kE * 4u * kR, false, 0);
        b.bias    = m.add(kE * 4u, false, 0);
        b.bias_vl = m.add(kE * 4u, false, 0);
        b.img     = m.add(kR * 4u, false, 0);
        put(m, b.logits, lg);
        return;
    }
    b.idx = m.add(kJ * 4u * kR, false, 0);
    b.tw  = m.add(kJ * 4u * kR, false, 0);
    put(m, b.idx, picks(k, n));
    put(m, b.tw, std::vector<float>(kJ * kR, 0.2f));
}

void launch(const tsim::Api& api, Bench& b, Kind k, const Geo& g, const std::vector<uint8_t>& text) {
    using tsim::Dt;
    const uint32_t K = g.k_sram;
    tsim::Launch l;
    const std::vector<tsim::Tensor> tail = {
        ten(b.xe, Dt::U8, {kH, kM, K}), ten(b.cnt, Dt::I32, {64u, K}), ten(b.etw, Dt::F32, {64u, K}),
        ten(b.esx, Dt::F32, {64u, K}), ten(b.em, Dt::I32, {64u, kJ, kR}), ten(b.meta, Dt::I32, {64u, 2u}),
        ten(b.code, Dt::I32, {g.q_u32}), ten(b.cfg, Dt::I32, {g.cfg_words})};
    if (k == Kind::Router) {
        l.tensors = {ten(b.x, Dt::U8, {kH, kR}),    ten(b.logits, Dt::F32, {kE, kR}), ten(b.bias, Dt::F32, {kE}),
                     ten(b.bias_vl, Dt::F32, {kE}), ten(b.img, Dt::I32, {kR}),        ten(b.sx, Dt::F32, {kR}),
                     ten(b.act, Dt::I32, {kR})};
        const float one = 1.0f;
        uint32_t    one_bits = 0u;
        std::memcpy(&one_bits, &one, 4u);
        l.srfs = {0u, 0u, kJ, one_bits, one_bits, 0u, 1u};
    } else {
        l.tensors = {ten(b.x, Dt::U8, {kH, kR}), ten(b.idx, Dt::I32, {kJ, kR}), ten(b.tw, Dt::F32, {kJ, kR}),
                     ten(b.sx, Dt::F32, {kR}),   ten(b.act, Dt::I32, {kR})};
        l.srfs = {0u, 0u};
    }
    l.tensors.insert(l.tensors.end(), tail.begin(), tail.end());
    if (k != Kind::Tp4) l.tensors.push_back(ten(b.ovf, Dt::I32, {64u}));
    l.grid = {24u, 1, 1, 1, 1};
    (void)tsim::run_grid(api, b.mem, text, l, 24u);
}

const uint32_t* code_at(const Bench& b, uint32_t u32_off) {
    return reinterpret_cast<const uint32_t*>(b.mem.regions[size_t(b.code)].data()) + u32_off;
}

int active_experts(const Bench& b) {
    const auto* meta = reinterpret_cast<const int32_t*>(b.mem.regions[size_t(b.meta)].data());
    int n = 0;
    for (int i = 0; i < 64; ++i) n += meta[i] >= 0 ? 1 : 0;
    return n;
}

bool clean(const Bench& b) {
    bool ok = b.mem.violations.empty();
    for (const auto& r : b.mem.regions) ok = ok && r.guards_ok();
    for (const auto& v : b.mem.violations) std::printf("    VIOLATION %s\n", v.c_str());
    if (!ok) std::printf("    VIOLATION guard bytes or region access\n");
    return ok;
}

// Counts the windows that break the rule in one layer: stages below the count equal the first image, later stages
// active exactly when the layer has an expert in their first slot; the EP4 TPC triggers the same way.
int rule_breaks(const Bench& b, Kind k, const Geo& g, const std::vector<uint32_t>& cfg, int n, uint32_t early) {
    int bad = 0;
    const bool tp4 = k == Kind::Tp4;
    for (uint32_t s = 0; s < g.n_w13; ++s) {
        const bool want_active = s < early || int(s * g.slots_per_w13) < n;
        for (uint32_t e = 0; e < 2u; ++e) {
            const uint32_t* w = code_at(b, cfg[(tp4 ? 12u : 36u) * e + s]);
            if (s < early) {
                const auto ref = active_window(k, cfg, s);
                bad += std::memcmp(w, ref.data(), 256u) != 0 ? 1 : 0;
            } else {
                bad += ((w[0] == core::kDynQmanBulkW0 && w[1] == core::kDynQmanBulkW1) != want_active) ? 1 : 0;
            }
        }
        if (tp4) continue;
        std::array<uint32_t, 64> trig{};
        if (want_active) core::dyn_qman_put_tpc_exec(trig.data()); else core::dyn_qman_fill_nop(trig.data(), 64u);
        bad += std::memcmp(code_at(b, cfg[140u + s]), trig.data(), 256u) != 0 ? 1 : 0;
    }
    return bad;
}

bool parse_kind(const std::string& s, Kind& k) {
    if (s == "ep4") return k = Kind::Ep4, true;
    if (s == "router") return k = Kind::Router, true;
    if (s == "tp4") return k = Kind::Tp4, true;
    return false;
}

}  // namespace

int main(int argc, char** argv) {
    Kind k = Kind::Ep4;
    if (argc != 5 || !parse_kind(argv[3], k) || (std::string(argv[4]) != "fixed" && std::string(argv[4]) != "control")) {
        std::fprintf(stderr, "usage: test_dyn_qman_early <libtpcsim.so> <pack.o> <ep4|router|tp4> <fixed|control>\n");
        return 2;
    }
    const bool     control = std::string(argv[4]) == "control";
    const uint32_t early   = control ? 0u : core::kDynQmanEarlyFetchStages;
    tsim::Api      api;
    api.load(argv[1]);
    const auto text = tsim::elf_text(argv[2]);
    const Geo  g    = geo_of(k);
    const auto cfg  = make_cfg(k, g, early);
    int        fails = 0;
    for (const int n : kCases) {
        Bench b;
        build(b, k, g, cfg, n);
        launch(api, b, k, g, text);
        const int  got   = active_experts(b);
        // Control: the build before the cure; its stages 0 and 1 must be judged against the always active image.
        const int  bad   = rule_breaks(b, k, g, cfg, got, control ? core::kDynQmanEarlyFetchStages : early);
        const bool ok    = clean(b) && got == n && bad == 0;
        fails += ok ? 0 : 1;
        std::printf("case %s_%s_n%d experts=%d windows_off_rule=%d %s\n", argv[3], argv[4], n, got, bad,
                    ok ? "EQUAL" : "DIFFER");
    }
    return fails == 0 ? 0 : 1;
}
