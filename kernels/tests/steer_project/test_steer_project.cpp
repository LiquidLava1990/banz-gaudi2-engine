// Vendor TPC simulator check of the steer kernel (tpc_kernels/banz_steer_project_bf16.c) against the core's CPU form
// (engine/include/banz/core/steer/steer_ref.hpp): every byte of the hidden rows and of the latch, the bytes the
// kernel must not write included, over a family of launches, each run as the core binds it (boxes of whole chats over
// 1, 3 or 24 TPCs, one after the other). Prints one "case" line a family and seed (EQUAL when every launch matched and
// no access left its region) and the simulator cycles of the largest launch.
//
// usage: test_steer_project                                               (list the families)
//        test_steer_project <libtpcsim.so> <kernel.o> <family> <seed> <launches>
// STEER_HOST_PLANT=1 moves one bit of the direction the CPU form reads (the control: some launch must then differ).
#include <cstdlib>
#include <random>

#include "../sim_ab.hpp"
#include "banz/core/steer/steer_ref.hpp"

namespace {

namespace st = banz::core::steer;

const char* const kFamilies[] = {"project_norm", "add", "add_norm", "latch", "ramp", "streams4", "gates", "nonfinite", "wide",
                                 "tail"};

struct Launch {
    st::Scalars             k;
    std::vector<uint16_t>   hidden, v, p;
    std::vector<float>      gate;
    std::vector<int32_t>    latch;
    uint32_t                tpcs = 1u;
};

uint16_t bf(float f) { return st::f32_bf16_rhne(f); }

std::vector<uint16_t> normal_rows(std::mt19937& g, size_t n, float sigma) {
    std::normal_distribution<float> d(0.0f, sigma);
    std::vector<uint16_t> out(n);
    for (uint16_t& x : out) x = bf(d(g));
    return out;
}

// A unit direction in BF16 (project out reads it as given).
std::vector<uint16_t> unit_dir(std::mt19937& g, int H) {
    std::normal_distribution<float> d(0.0f, 1.0f);
    std::vector<float> f(static_cast<size_t>(H));
    double n = 0.0;
    for (float& x : f) { x = d(g); n += double(x) * x; }
    std::vector<uint16_t> out(static_cast<size_t>(H));
    for (int i = 0; i < H; ++i) out[size_t(i)] = bf(float(f[size_t(i)] / std::sqrt(n)));
    return out;
}

Launch make(std::mt19937& g, const std::string& fam) {
    static const int kHs[] = {300, 1024, 4096, 7168};
    Launch l;
    const bool wide = fam == "wide";
    const int  H = wide ? 7168 : fam == "tail" ? ((g() & 1u) ? 300 : 1000) : kHs[g() % 4];  // tails of 44 and 104
    const int  hc = fam == "streams4" ? 4 : 1;
    const int  chats = wide ? 24 : 1 + int(g() % 12);
    l.k.H = H;
    l.k.hc_streams = hc;
    l.k.rows = chats * hc;
    l.k.strength = 1.0f;
    l.tpcs = std::array<uint32_t, 3>{1u, 3u, 24u}[g() % 3];
    l.hidden = normal_rows(g, size_t(l.k.rows) * size_t(H), wide ? 6.0f : 1.0f);
    l.v = unit_dir(g, H);
    l.p = unit_dir(g, H);
    l.gate.assign(size_t(chats), 1.0f);
    l.latch.assign(size_t(chats), 0);
    if (fam == "project_norm" || fam == "wide" || fam == "tail") l.k.flags = st::kFlagPreserveNorm;
    if (fam == "add") { l.k.flags = st::kFlagAdd; l.k.strength = 0.75f; }
    if (fam == "add_norm") { l.k.flags = st::kFlagAdd | st::kFlagPreserveNorm; l.k.strength = 3.0f; l.v = normal_rows(g, size_t(H), 0.3f); }
    if (fam == "latch" || fam == "streams4") {
        l.k.flags = st::kFlagProbe | st::kFlagPreserveNorm;
        l.k.thr_on = 0.5f;
        l.k.thr_off = 0.1f;
        l.k.probe_bias = -0.2f;
        for (int32_t& x : l.latch) x = int32_t(g() & 1u);
    }
    if (fam == "ramp") {
        l.k.flags = st::kFlagProbe | st::kFlagRamp;
        l.k.thr_on = 0.8f;
        l.k.thr_off = -0.4f;
        l.k.inv_span = 1.0f / 1.2f;
    }
    if (fam == "gates") {
        l.k.flags = st::kFlagPreserveNorm;
        const float specials[] = {0.0f, 0.25f, -1.0f, INFINITY, NAN, 2.0f};
        for (float& x : l.gate) x = specials[g() % 6];
    }
    if (fam == "nonfinite") {
        l.k.flags = st::kFlagPreserveNorm | st::kFlagProbe;
        l.k.thr_on = 0.0f;
        l.k.thr_off = -0.5f;
        for (int i = 0; i < 6; ++i) l.hidden[g() % l.hidden.size()] = (i & 1) ? 0x7F80u : 0x7FC1u;
        l.v[g() % l.v.size()] = 0xFF80u;
    }
    if (g() % 7 == 0) l.gate[g() % l.gate.size()] = 0.0f;  // a chat that is off
    return l;
}

struct Regions {
    int hidden, v, p, gate, latch;
};

Regions build(simab::Bench& b, const Launch& l) {
    using tsim::Dt;
    using simab::ten;
    Regions r{};
    r.hidden = simab::add_vec(b, l.hidden, true);
    r.v = simab::add_vec(b, l.v, false);
    r.p = simab::add_vec(b, l.p, false);
    r.gate = simab::add_vec(b, l.gate, false);
    r.latch = simab::add_vec(b, l.latch, true);
    const uint32_t H = uint32_t(l.k.H), rows = uint32_t(l.k.rows), chats = uint32_t(l.gate.size());
    b.launch.tensors = {ten(r.hidden, Dt::BF16, {H, rows}), ten(r.v, Dt::BF16, {H}), ten(r.p, Dt::BF16, {H}),
                        ten(r.gate, Dt::F32, {chats}), ten(r.latch, Dt::I32, {chats})};
    b.launch.srfs = {H, rows, uint32_t(l.k.hc_streams), l.k.flags, st::f32_bits(l.k.strength), st::f32_bits(l.k.probe_bias),
                     st::f32_bits(l.k.thr_on), st::f32_bits(l.k.thr_off), st::f32_bits(l.k.inv_span)};
    b.launch.grid = {rows, 1, 1, 1, 1};
    return r;
}

template <typename T>
size_t diff(const simab::Bench& b, int region, const std::vector<T>& want, bool print, const char* what) {
    const auto& rg = b.mem.regions[size_t(region)];
    const auto* got = rg.data();
    const auto* w = reinterpret_cast<const uint8_t*>(want.data());
    size_t n = 0;
    for (size_t i = 0; i < want.size() * sizeof(T); ++i) {
        if (got[i] == w[i]) continue;
        if (n++ == 0 && print) std::printf("    first difference: %s byte %zu got 0x%02x want 0x%02x\n", what, i, got[i], w[i]);
    }
    return n;
}

// One launch (three steps for the latch families: the latch carries) through the simulator and the CPU form, boxes
// of whole chats as the core binds them; true when every byte matched and no access strayed.
bool run_one(const tsim::Api& api, const std::vector<uint8_t>& text, Launch l, bool plant, bool print, uint64_t* cycles) {
    const int steps = (l.k.flags & st::kFlagProbe) != 0u ? 3 : 1;
    std::vector<uint16_t> ref_v = l.v;
    if (plant) ref_v[size_t(l.k.H) / 2u] ^= 1u;
    std::vector<uint16_t> ref_h = l.hidden;
    std::vector<int32_t>  ref_latch = l.latch;
    bool ok = true;
    std::mt19937 g(uint32_t(l.k.H * 31 + l.k.rows));
    for (int s = 0; s < steps && ok; ++s) {
        simab::Bench b;
        const Regions r = build(b, l);
        const uint32_t chats = uint32_t(l.gate.size()), hc = uint32_t(l.k.hc_streams);
        const uint32_t box = ((chats + l.tpcs - 1u) / l.tpcs) * hc;
        for (uint32_t first = 0; first < uint32_t(l.k.rows); first += box) {
            const uint32_t count = std::min(box, uint32_t(l.k.rows) - first);
            *cycles = std::max<uint64_t>(*cycles, simab::run_box(api, b, text, first, count));
            st::apply_range(l.k, ref_h, ref_v, l.p, l.gate, ref_latch, int(first), int(first + count));
        }
        ok = diff(b, r.hidden, ref_h, print, "hidden") == 0 && diff(b, r.latch, ref_latch, print, "latch") == 0 && simab::clean(b);
        // the next step: the card's own latch, fresh rows with new scores
        const auto& lr = b.mem.regions[size_t(r.latch)];
        std::memcpy(l.latch.data(), lr.data(), l.latch.size() * 4u);
        std::vector<uint16_t> fresh = normal_rows(g, l.hidden.size(), 1.0f);
        l.hidden = fresh;
        ref_h = fresh;
    }
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 1) {
        for (const char* f : kFamilies) std::printf("%s\n", f);
        return 0;
    }
    if (argc < 6) {
        std::fprintf(stderr, "usage: test_steer_project <libtpcsim.so> <kernel.o> <family> <seed> <launches>\n");
        return 2;
    }
    const std::string fam = argv[3];
    const uint32_t seed = uint32_t(std::strtoul(argv[4], nullptr, 10)), n = uint32_t(std::strtoul(argv[5], nullptr, 10));
    const bool plant = std::getenv("STEER_HOST_PLANT") != nullptr;
    tsim::Api api;
    api.load(argv[1]);
    const std::vector<uint8_t> text = tsim::elf_text(argv[2]);
    uint32_t equal = 0;
    uint64_t cyc_max = 0;
    int printed = 0;
    for (uint32_t i = 0; i < n; ++i) {
        std::mt19937 g(seed * 1000003u + i * 7919u + 17u);
        const Launch l = make(g, fam);
        uint64_t cycles = 0;
        const bool ok = run_one(api, text, l, plant, printed < 3, &cycles);
        cyc_max = std::max(cyc_max, cycles);
        if (ok) ++equal;
        else if (printed++ < 3)
            std::printf("    DIFFERENT launch %u H %d rows %d hc %d flags %u tpcs %u\n", i, l.k.H, l.k.rows, l.k.hc_streams, l.k.flags, l.tpcs);
    }
    std::printf("cycles %s s%u max %llu\n", fam.c_str(), seed, static_cast<unsigned long long>(cyc_max));
    std::printf("case %s s%u launches %u equal %u %s\n", fam.c_str(), seed, n, equal, equal == n ? "EQUAL" : "DIFFERENT");
    return equal == n ? 0 : 1;
}
