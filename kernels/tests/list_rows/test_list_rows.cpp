// BANZ_CORE_LIST_NEED=2 in the TPC simulator: banz_dsv41_idx_select_bf16 and the key list emit (live or v2) of a prompt
// piece run once on all rows and once on the rows [r0, r1) that one card reads, cut by the engine's own row_part_launch
// (engine/include/banz/core/key_search/early_shard.hpp). The key list's rows [r0, r1) must be equal byte for byte, and
// every byte of the list outside them must keep its fill (nothing else is written). Before the cut run the bitmaps
// hold garbage, as on a card where an earlier layer used them. Control: the emit runs one row more to the left than the
// select did, so a row without its bitmap is written and the check must see it.
// usage: test_list_rows <libtpcsim.so> <select.o> <emit.o> <case> <seed> [control]   (no arguments: list the case names)
#include <cstdlib>
#include <random>

#include "../sim_ab.hpp"
#include "banz/core/key_search/early_shard.hpp"

namespace {

namespace ks = banz::core::key_search;

constexpr uint32_t kRows = 512u, kWindow = 128u, kTopk = 512u, kWidth = kWindow + kTopk, kTpcs = 24u;

struct Case {
    const char* name;
    uint32_t slots, ratio, real, r0, r1, use_cand;
    int32_t pos0;
};

const Case kCases[] = {{"mid", 1024u, 2u, 512u, 128u, 256u, 0u, 900},
                       {"first", 1024u, 2u, 512u, 0u, 224u, 0u, 0},
                       {"last_short", 1536u, 2u, 422u, 288u, 422u, 0u, 2600},
                       {"odd", 2048u, 1u, 512u, 225u, 321u, 0u, 1500},
                       {"cand", 1024u, 2u, 512u, 384u, 512u, 1u, 1500},
                       {"one_row", 1024u, 2u, 512u, 77u, 78u, 0u, 1200}};

// The index space words of a launch as row_part_launch reads and writes them.
struct Space {
    uint32_t base_cord[5] = {0u, 0u, 0u, 0u, 0u};
    uint32_t grid_size[5] = {1u, kRows, 1u, 1u, 1u};
    uint32_t box_size[5]  = {1u, (kRows + kTpcs - 1u) / kTpcs, 1u, 1u, 1u};
};

struct Regions {
    int scores, pos, bits, summ, meta, cand, list;
};

Regions build(const Case& c, uint32_t seed, simab::Bench& b) {
    std::mt19937 g(2027u + seed * 7919u + c.slots + c.r0);
    std::vector<uint16_t> s(size_t(c.slots) * kRows);
    for (uint16_t& x : s) x = simab::to_bf16(std::normal_distribution<float>(0.0f, 3.0f)(g));
    for (size_t i = 3u; i < s.size(); i += 37u) s[i] = s[i - 1u];
    std::vector<int32_t> p(kRows, -1), cd(size_t(128u) * kRows, -1);
    for (uint32_t r = 0u; r < c.real; ++r) p[r] = std::min(c.pos0 + int32_t(r), int32_t(c.slots * c.ratio) - 1);
    for (uint32_t r = 0u; r < c.real; ++r) {
        const int32_t nb = ((p[r] + 1) / int32_t(c.ratio) + 7) / 8;
        for (int32_t i = 0; i < 128 && i < nb; ++i) cd[size_t(r) * 128u + size_t(i)] = i;
    }
    const auto garbage = [&](size_t n) {
        std::vector<uint32_t> v(n);
        for (uint32_t& x : v) x = uint32_t(g());
        return b.mem.add(n * 4u, true, int(g() & 0xFFu));
    };
    Regions r;
    r.scores = simab::add_vec(b, s, false);
    r.pos    = simab::add_vec(b, p, false);
    r.bits   = garbage(size_t(64u) * ((c.slots + 1023u) / 1024u) * kRows);
    r.summ   = garbage(size_t(64u) * kRows);
    r.meta   = garbage(size_t(64u) * kRows);
    r.cand   = simab::add_vec(b, cd, false);
    r.list   = simab::add_out(b, size_t(kWidth) * kRows * 4u);
    return r;
}

void run(const tsim::Api& api, simab::Bench& b, const std::vector<uint8_t>& text, const Space& s) {
    b.mem.text = &text;
    for (uint32_t at = 0u; at < s.grid_size[1]; at += s.box_size[1]) {
        const std::array<int, 5> off{0, int(s.base_cord[1] + at), 0, 0, 0};
        const std::array<int, 5> size{1, int(std::min(s.box_size[1], s.grid_size[1] - at)), 1, 1, 1};
        tsim::run_box(api, b.mem, text, b.launch, off, size, nullptr);
    }
    b.mem.text = nullptr;
}

void select_then_emit(const tsim::Api& api, const Case& c, const std::vector<uint8_t>& sel, const std::vector<uint8_t>& emit,
                      const Space& ss, const Space& es, const Regions& r, simab::Bench& b) {
    using tsim::Dt;
    const auto bits = simab::ten(r.bits, Dt::I32, {64u * ((c.slots + 1023u) / 1024u), kRows});
    const auto summ = simab::ten(r.summ, Dt::I32, {64u, kRows}), meta = simab::ten(r.meta, Dt::I32, {64u, kRows});
    const auto pos  = simab::ten(r.pos, Dt::I32, {kRows});
    b.launch.tensors = {simab::ten(r.scores, Dt::BF16, {c.slots, kRows}), pos, bits, summ, meta};
    b.launch.srfs    = {0u, c.ratio, c.use_cand, kTopk, 128u};
    run(api, b, sel, ss);
    b.launch.tensors = {pos, meta, bits, summ, simab::ten(r.cand, Dt::I32, {128u, kRows}), simab::ten(r.list, Dt::I32, {kWidth, kRows})};
    b.launch.srfs    = {0u, c.ratio, c.use_cand, kWindow, kWindow};
    run(api, b, emit, es);
}

bool compare(const tsim::Api& api, const std::vector<uint8_t>& sel, const std::vector<uint8_t>& emit, const Case& c,
             uint32_t seed, bool control) {
    simab::Bench a, b;
    const Regions ra = build(c, seed, a), rb = build(c, seed, b);
    const Space whole;
    Space part, wide;
    if (!ks::row_part_launch(whole, kRows, {c.r0, c.r1}, kTpcs, part)) return false;
    if (!ks::row_part_launch(whole, kRows, {c.r0 - (control && c.r0 > 0u ? 1u : 0u), c.r1}, kTpcs, wide)) return false;
    select_then_emit(api, c, sel, emit, whole, whole, ra, a);
    select_then_emit(api, c, sel, emit, part, wide, rb, b);
    const uint8_t *x = a.mem.regions[size_t(ra.list)].data(), *y = b.mem.regions[size_t(rb.list)].data();
    size_t diff = 0u, stray = 0u, wrote = 0u;
    for (size_t i = 0u; i < size_t(kWidth) * kRows * 4u; ++i) {
        const uint32_t row = uint32_t(i / (size_t(kWidth) * 4u));
        const bool     in  = row >= c.r0 && row < c.r1;
        diff += in && x[i] != y[i] ? 1u : 0u;
        wrote += in && y[i] != 0x5A ? 1u : 0u;
        stray += !in && y[i] != 0x5A ? 1u : 0u;
    }
    const bool ok = diff == 0u && stray == 0u && wrote > 0u && simab::clean(a) && simab::clean(b);
    std::printf("case %s seed %u rows %u..%u of %u diff_bytes=%zu stray_bytes=%zu written=%zu %s\n", c.name, seed, c.r0, c.r1,
                kRows, diff, stray, wrote, ok ? "EQUAL" : "DIFF");
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 1) {
        for (const Case& c : kCases) std::printf("%s\n", c.name);
        return 0;
    }
    if (argc != 6 && argc != 7) return 2;
    const Case* c = nullptr;
    for (const Case& k : kCases) c = std::strcmp(k.name, argv[4]) == 0 ? &k : c;
    if (c == nullptr) return 2;
    tsim::Api api;
    api.load(argv[1]);
    const auto sel = tsim::elf_text(argv[2]), emit = tsim::elf_text(argv[3]);
    const bool control = argc == 7 && std::strcmp(argv[6], "control") == 0;
    return compare(api, sel, emit, *c, uint32_t(std::atoi(argv[5])), control) ? 0 : 1;
}
