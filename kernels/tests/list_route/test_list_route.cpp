// Vendor TPC simulator check of the list route kernel (kernels/src/banz_list_route_i32.c) against its CPU reference
// (list_route_ref.hpp) and, for the host families, against the host's own tight M plan carried into the superset
// places (list_route_host.hpp): every byte of the four output regions, the bytes the kernel must not write included,
// over a family of routings (list_route_gen.hpp, list_route_faults.hpp, list_route_host.hpp). One TPC, index space
// {1}. Prints one "case" line a layout (EQUAL when every routing of it matched and no access left its region) and
// the simulator cycles.
//
// usage: test_list_route                                                                   (list the families)
//        test_list_route <libtpcsim.so> <kernel.o> <family> <seed> <routings> [real_ds.bin [real_q4.bin]]
// LR_HOST_PLANT=1|2 moves one byte of the host side expectation (the control: host families must then differ).
#include <cstdlib>
#include <map>

#include "../sim_ab.hpp"
#include "list_route_faults.hpp"
#include "list_route_host.hpp"

namespace {

using lrcase::Rng;
using lrcase::Routing;

struct Regions {
    int ids, w, variants, list, tok, tw, sr, live;
};

template <typename T>
int add_input(simab::Bench& b, const std::vector<T>& v, size_t dims_elems) {
    std::vector<T> data(v);
    data.resize(std::max(v.size(), dims_elems));
    return simab::add_vec(b, data, false);
}

Regions build(simab::Bench& b, const lrref::Launch& l) {
    using tsim::Dt;
    using simab::ten;
    const lrref::Dims& d = l.d;
    Regions r{};
    r.ids = add_input(b, l.ids, size_t(d.ids0) * d.ids1);
    r.w = add_input(b, l.w, size_t(d.w0) * d.w1);
    r.variants = add_input(b, l.variants, size_t(d.var0) * d.var1);
    r.list = simab::add_out(b, size_t(d.list0) * 4);
    r.tok = simab::add_out(b, size_t(d.tok0) * d.tok1 * 4);
    r.tw = simab::add_out(b, size_t(d.tw0) * d.tw1 * 4);
    r.sr = simab::add_out(b, size_t(d.sr0) * d.sr1 * 4);
    r.live = add_input(b, std::vector<int32_t>(std::max<size_t>(d.live0, 1), l.step_rows), d.live0);
    b.launch.tensors = {ten(r.ids, Dt::I32, {d.ids0, d.ids1}), ten(r.w, Dt::F32, {d.w0, d.w1}),
                        ten(r.variants, Dt::I32, {d.var0, d.var1}), ten(r.list, Dt::I32, {d.list0}),
                        ten(r.tok, Dt::I32, {d.tok0, d.tok1}), ten(r.tw, Dt::F32, {d.tw0, d.tw1}),
                        ten(r.sr, Dt::I32, {d.sr0, d.sr1}), ten(r.live, Dt::I32, {d.live0})};
    b.launch.srfs = {uint32_t(l.rows), uint32_t(l.top_k), uint32_t(l.n_experts), uint32_t(l.n_local),
                     uint32_t(l.base), uint32_t(l.stride)};
    b.launch.grid = {1, 1, 1, 1, 1};
    return r;
}

const std::vector<uint8_t>& bytes_of(const simab::Bench& b, int region) {
    static std::vector<uint8_t> out;
    const auto& rg = b.mem.regions[size_t(region)];
    out.assign(rg.data(), rg.data() + rg.bytes);
    return out;
}

// Byte differences of the four outputs against `x`; prints the first one under `who`.
size_t compare(const simab::Bench& b, const Regions& r, const lrref::Expected& x, bool print, const char* who) {
    const std::pair<int, const std::vector<uint8_t>*> outs[] = {{r.list, &x.list}, {r.tok, &x.tok}, {r.tw, &x.w},
                                                                {r.sr, &x.slot_row}};
    const char* names[] = {"list", "tok", "w", "slot_row"};
    size_t n = 0;
    for (size_t o = 0; o < 4; ++o) {
        const std::vector<uint8_t>& got = bytes_of(b, outs[o].first);
        for (size_t i = 0; i < got.size(); ++i) {
            if (got[i] == (*outs[o].second)[i]) continue;
            if (n++ == 0 && print)
                std::printf("    first difference (%s): %s byte %zu got 0x%02x want 0x%02x\n", who, names[o], i, got[i],
                            (*outs[o].second)[i]);
        }
    }
    return n;
}

lrref::Expected fresh(const simab::Bench& b, const Regions& r) {
    lrref::Expected x;
    x.list.assign(b.mem.regions[size_t(r.list)].bytes, 0x5A);
    x.tok.assign(b.mem.regions[size_t(r.tok)].bytes, 0x5A);
    x.w.assign(b.mem.regions[size_t(r.tw)].bytes, 0x5A);
    x.slot_row.assign(b.mem.regions[size_t(r.sr)].bytes, 0x5A);
    return x;
}

struct Tally {
    std::map<std::string, std::array<uint64_t, 2>> layouts;  // routings, equal
    std::map<std::string, std::array<uint64_t, 3>> cyc;      // n, sum, max a layout (host families)
    std::map<std::string, uint64_t> faults_seen;
    uint64_t not_planted = 0, cyc_max = 0, live_n = 0, live_sum = 0, live_max = 0, errors = 0;
    uint64_t over_cap = 0, off_menu = 0, ref_vs_host = 0;
};

Routing make(Rng& g, const std::string& fam, const lrcase::RealPicks& rp, std::string& fault) {
    using namespace lrcase;
    if (fam == "faults") return fault_routing(g, pick(g, kFaultKinds), fault);
    const bool real = fam.rfind("real", 0) == 0;
    const Model m = real ? Model{int32_t(rp.n_experts), int32_t(rp.top_k)} : kModels[pick(g, 8)];
    Routing rt = fam == "real_live" ? live_frame(g, m)
                                    : frame(g, m, fam == "empty", fam == "random_variants", fam == "short_step");
    if (real) real_picks(g, rt.l, rp, fam == "real_window");
    else if (fam == "skewed" || (fam == "random_variants" && (g() & 1u) != 0)) skewed_picks(g, rt.l);
    else if (fam == "one_expert") one_expert_picks(g, rt.l);
    else if (fam == "empty") empty_picks(g, rt.l);
    else fill_rows(g, rt.l, [&](uint32_t, uint32_t) { return int32_t(pick(g, uint32_t(rt.l.n_experts))); });
    if (fam == "holes") punch_holes(g, rt.l);
    poison_tail(rt.l);
    return rt;
}

// One routing through the simulator; true when every output byte equals the reference and no access strayed.
bool run_one(const tsim::Api& api, const std::vector<uint8_t>& text, const Routing& rt, bool print, Tally& t,
             uint64_t* cycles) {
    simab::Bench b;
    const Regions r = build(b, rt.l);
    lrref::Expected x = fresh(b, r);
    lrref::route(rt.l, x);
    *cycles = simab::run_box(api, b, text, 0, 1);
    const size_t diff = compare(b, r, x, print, "reference");
    t.errors += (x.count_word & 0x80000000u) != 0 ? 1 : 0;
    return diff == 0 && simab::clean(b);
}

// One host family routing: the kernel must equal the host plan's bytes (and the reference must too). A step whose
// host plan passes its cap (the live step's overflow path) is checked against the reference alone and counted.
bool run_host(const tsim::Api& api, const std::vector<uint8_t>& text, Rng& g, const lrcase::RealPicks& rp, bool q4,
              uint32_t plant, bool print, Tally& t, std::string& layout) {
    lrhost::Shape shape;
    uint32_t rank = 0, world = 1;
    const Routing rt = lrhost::host_routing(g, rp, q4, shape, rank, world);
    layout = rt.layout;
    simab::Bench b;
    const Regions r = build(b, rt.l);
    lrref::Expected ref = fresh(b, r), host = fresh(b, r);
    lrref::route(rt.l, ref);
    const lrhost::HostOut ho = lrhost::host_expected(rt.l, shape, rank, world, host, plant);
    const uint64_t cycles = simab::run_box(api, b, text, 0, 1);
    auto& c = t.cyc[layout];
    ++c[0], c[1] += cycles, c[2] = std::max(c[2], cycles);
    t.cyc_max = std::max(t.cyc_max, cycles);
    t.errors += (ref.count_word & 0x80000000u) != 0 ? 1 : 0;
    t.off_menu += ho.in_menu ? 0 : 1;
    const bool clean = simab::clean(b);
    if (!ho.fits) {
        ++t.over_cap;
        return compare(b, r, ref, print, "reference") == 0 && clean;
    }
    const size_t d_host = compare(b, r, host, print, "host plan");
    const size_t d_ref = compare(b, r, ref, print && d_host == 0, "reference");
    t.ref_vs_host += (ref.list != host.list || ref.tok != host.tok || ref.w != host.w || ref.slot_row != host.slot_row);
    return d_host == 0 && d_ref == 0 && ho.in_menu && clean;
}

void count_cycles(const Routing& rt, uint64_t cycles, Tally& t) {
    t.cyc_max = std::max(t.cyc_max, cycles);
    if (rt.l.rows == 48 && rt.layout == "EP4s" && rt.l.n_experts == 384 && rt.l.top_k == 6) {
        ++t.live_n, t.live_sum += cycles, t.live_max = std::max(t.live_max, cycles);
    }
}

void report(const std::string& fam, uint32_t seed, const Tally& t) {
    for (const auto& [layout, n] : t.layouts)
        std::printf("case %s s%u layout %s routings %llu equal %llu %s\n", fam.c_str(), seed, layout.c_str(),
                    (unsigned long long)n[0], (unsigned long long)n[1], n[0] == n[1] ? "EQUAL" : "DIFFERENT");
    std::printf("cycles %s s%u max %llu live_shape_n %llu live_shape_mean %llu live_shape_max %llu\n", fam.c_str(),
                seed, (unsigned long long)t.cyc_max, (unsigned long long)t.live_n,
                (unsigned long long)(t.live_n ? t.live_sum / t.live_n : 0), (unsigned long long)t.live_max);
    for (const auto& [layout, c] : t.cyc)
        std::printf("cycles_host %s s%u layout %s n %llu mean %llu max %llu\n", fam.c_str(), seed, layout.c_str(),
                    (unsigned long long)c[0], (unsigned long long)(c[0] ? c[1] / c[0] : 0), (unsigned long long)c[2]);
    std::printf("errors %s s%u error_counts %llu not_planted %llu over_cap %llu off_menu %llu ref_vs_host %llu\n",
                fam.c_str(), seed, (unsigned long long)t.errors, (unsigned long long)t.not_planted,
                (unsigned long long)t.over_cap, (unsigned long long)t.off_menu, (unsigned long long)t.ref_vs_host);
    if (fam == "faults")  // every planted fault must end in the error count
        std::printf("case %s s%u layout planted routings %llu equal %llu %s\n", fam.c_str(), seed,
                    (unsigned long long)t.errors + t.not_planted, (unsigned long long)t.errors,
                    t.not_planted == 0 ? "EQUAL" : "DIFFERENT");
    for (const auto& [f, n] : t.faults_seen) std::printf("fault %s %llu\n", f.c_str(), (unsigned long long)n);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 1) {
        for (const char* f : lrcase::kFamilies) std::printf("%s\n", f);
        return 0;
    }
    if (argc < 6) {
        std::fprintf(stderr, "usage: test_list_route <libtpcsim.so> <kernel.o> <family> <seed> <routings> [ds [q4]]\n");
        return 2;
    }
    const std::string fam = argv[3];
    const uint32_t seed = uint32_t(std::strtoul(argv[4], nullptr, 10)), n = uint32_t(std::strtoul(argv[5], nullptr, 10));
    const bool host = fam.rfind("host", 0) == 0, q4 = fam == "host_q4";
    const char* plant_env = std::getenv("LR_HOST_PLANT");
    const uint32_t plant = plant_env != nullptr ? uint32_t(std::strtoul(plant_env, nullptr, 10)) : 0u;
    lrcase::RealPicks rp;
    const int real_arg = q4 ? 7 : 6;
    if ((fam.rfind("real", 0) == 0 || host) && (argc <= real_arg || !lrcase::load_real(argv[real_arg], rp))) {
        std::printf("case %s s%u layout none routings 0 equal 0 NO_REAL_PICKS\n", fam.c_str(), seed);
        return 1;
    }
    tsim::Api api;
    api.load(argv[1]);
    const std::vector<uint8_t> text = tsim::elf_text(argv[2]);
    Tally t;
    int printed = 0;
    for (uint32_t i = 0; i < n; ++i) {
        Rng g(seed * 1000003u + i * 7919u + 17u);
        std::string fault, layout;
        bool ok = false;
        if (host) {
            ok = run_host(api, text, g, rp, q4, plant, printed < 3, t, layout);
        } else {
            const Routing rt = make(g, fam, rp, fault);
            uint64_t cycles = 0;
            ok = run_one(api, text, rt, printed < 3, t, &cycles);
            layout = rt.layout;
            count_cycles(rt, cycles, t);
        }
        if (!ok && printed++ < 3) std::printf("    DIFFERENT routing %u layout %s %s\n", i, layout.c_str(), fault.c_str());
        if (!fault.empty()) ++t.faults_seen[fault];
        auto& slot = t.layouts[layout];
        ++slot[0], slot[1] += ok ? 1 : 0;
    }
    if (fam == "faults") t.not_planted = n - t.errors;
    report(fam, seed, t);
    return 0;
}
