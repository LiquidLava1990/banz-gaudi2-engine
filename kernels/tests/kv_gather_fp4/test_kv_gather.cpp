// The latent gather over 4 bit pages against the BF16 gather on the same rows (sim_check.sh). Pages hold random codes and
// scales; the BF16 pool holds each code times its scale, written here from the page layout in
// engine/include/banz/core/attention/kv_page_fp4.hpp, not from the kernel. Both builds run one launch of 24 members on
// the same key list; the tiles must be equal in every byte. The case line gives the slowest member's cycles of both.
// usage: test_kv_gather <libtpcsim.so> <bf16.o> <fp4.o> <case> <all|control>   (no arguments: list the case names)
#include <algorithm>
#include <functional>
#include <random>

#include "../sim_ab.hpp"

namespace {

constexpr uint32_t kD = 512u, kLine = 256u, kPages = 48u, kSlots = 4u, kRing = 128u, kMembers = 24u;

struct Entry {
    int32_t pb, sl;
};

struct Case {
    std::string        name;
    uint32_t           rows;  // rows of a page, 128 or 64
    std::vector<Entry> list;
};

Entry page_entry(std::mt19937& g, uint32_t rows) { return {int32_t(g() % kPages), int32_t(g() % rows)}; }

// A writing step's list: per query row the 128 ring rows oldest first, then 512 picks, the last `holes` of them empty.
std::vector<Entry> step_list(std::mt19937& g, uint32_t queries, uint32_t rows, uint32_t holes) {
    std::vector<Entry> v;
    for (uint32_t q = 0u; q < queries; ++q) {
        for (uint32_t i = 0u; i < kRing; ++i) v.push_back({~int32_t(q % kSlots), int32_t((q + 1u + i) % kRing)});
        for (uint32_t i = 0u; i < 512u; ++i) v.push_back(i < 512u - holes ? page_entry(g, rows) : Entry{-1, -1});
    }
    return v;
}

// A prompt tile's list: the pieces' ring rows, then the pages' rows in order.
std::vector<Entry> tile_list(std::mt19937& g, uint32_t ring, uint32_t keys, uint32_t rows) {
    std::vector<Entry> v;
    for (uint32_t i = 0u; i < ring; ++i) v.push_back({~0, int32_t(i % kRing)});
    const uint32_t from = g() % rows;
    for (uint32_t i = 0u; v.size() < keys; ++i) {
        const uint32_t at = (from + i) % (kPages * rows);
        v.push_back({int32_t(at / rows), int32_t(at % rows)});
    }
    return v;
}

std::vector<Entry> mixed_list(std::mt19937& g, uint32_t keys, uint32_t rows) {
    std::vector<Entry> v;
    while (v.size() < keys) {
        const uint32_t kind = g() % 4u, run = 1u + g() % 9u;
        for (uint32_t i = 0u; i < run && v.size() < keys; ++i) {
            if (kind == 0u) v.push_back({~int32_t(g() % kSlots), int32_t(g() % kRing)});
            if (kind == 1u) v.push_back({int32_t(g() % kPages), -1});
            if (kind >= 2u) v.push_back(page_entry(g, rows));
        }
    }
    return v;
}

std::vector<Case> all_cases() {
    std::mt19937 g(0x4B1Du);
    std::vector<Case> c;
    c.push_back({"step_6rows", 64u, step_list(g, 6u, 64u, 0u)});
    c.push_back({"step_16rows", 128u, step_list(g, 16u, 128u, 0u)});
    c.push_back({"step_16rows_holes7", 64u, step_list(g, 16u, 64u, 7u)});
    c.push_back({"step_8rows_short", 128u, step_list(g, 8u, 128u, 395u)});
    c.push_back({"tile_1024", 64u, tile_list(g, 0u, 1024u, 64u)});
    c.push_back({"tile_1024_ring255", 128u, tile_list(g, 255u, 1024u, 128u)});
    c.push_back({"tile_4096", 128u, tile_list(g, 0u, 4096u, 128u)});
    c.push_back({"mixed_1000", 64u, mixed_list(g, 1000u, 64u)});
    c.push_back({"mixed_3001", 128u, mixed_list(g, 3001u, 128u)});
    c.push_back({"few_13", 64u, mixed_list(g, 13u, 64u)});
    return c;
}

// BF16 bits of E2M1 code `c` times the scale whose byte is `b` (bits 0x3600 + 16 b): exact, 6 significant bits at most.
uint16_t value_of(uint32_t c, uint32_t b) {
    constexpr float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const uint32_t  bits = (0x3600u + 16u * b) << 16;
    float           s = 0.0f;
    std::memcpy(&s, &bits, 4u);
    return simab::to_bf16((c & 8u) != 0u ? -kMag[c & 7u] * s : kMag[c & 7u] * s);
}

// Fills page row `row` of block `at` (codes, scales) and its BF16 twin.
void fill_row(std::mt19937& g, uint8_t* block, uint32_t rows, uint32_t row, uint16_t* bf) {
    uint8_t* scales = block + size_t(rows + row / 8u) * kLine + 32u * (row % 8u);
    for (uint32_t i = 0u; i < 32u; ++i) scales[i] = uint8_t(g());
    auto* lanes = reinterpret_cast<uint16_t*>(block + size_t(row) * kLine);
    for (uint32_t i = 0u; i < kD; ++i) {
        uint32_t code = g() & 15u;
        if (code == 8u) code = 0u;  // the packer never writes a negative zero
        const uint32_t chunk = i / 128u, lane = i % 128u;
        lanes[lane] = uint16_t(lanes[lane] | (code << (4u * chunk)));
        bf[i]       = value_of(code, scales[8u * chunk + lane / 16u]);
    }
}

struct Pools {
    std::vector<uint8_t>  pages;
    std::vector<uint16_t> bf, ring;
};

Pools make_pools(uint32_t rows) {
    std::mt19937 g(0x90D5u);
    const size_t block = size_t(rows + rows / 8u) * kLine;
    Pools        p{std::vector<uint8_t>(block * kPages, 0u), std::vector<uint16_t>(size_t(kD) * rows * kPages),
                   std::vector<uint16_t>(size_t(kD) * kRing * kSlots)};
    for (uint32_t b = 0u; b < kPages; ++b) {
        for (uint32_t r = 0u; r < rows; ++r) {
            fill_row(g, p.pages.data() + b * block, rows, r, p.bf.data() + (size_t(b) * rows + r) * kD);
        }
    }
    for (uint16_t& v : p.ring) v = uint16_t(g());
    return p;
}

simab::Bench make_bench(const Case& c, const Pools& p, bool fp4, bool control) {
    using tsim::Dt;
    simab::Bench         b;
    std::vector<int32_t> pb, sl;
    for (const Entry& e : c.list) {
        pb.push_back(e.pb);
        sl.push_back(e.sl);
    }
    const uint32_t       n = uint32_t(c.list.size()), lines = c.rows + c.rows / 8u;
    std::vector<uint8_t> pages = p.pages;
    const auto first = std::find_if(c.list.begin(), c.list.end(), [](const Entry& e) { return e.pb >= 0 && e.sl >= 0; });
    if (control && first != c.list.end()) {
        pages[size_t(first->pb) * lines * kLine + size_t(first->sl) * kLine + 37u] ^= 0x35u;
    }
    const int pool = fp4 ? simab::add_vec(b, pages, false) : simab::add_vec(b, p.bf, false);
    const int ring = simab::add_vec(b, p.ring, false);
    const int r_pb = simab::add_vec(b, pb, false), r_sl = simab::add_vec(b, sl, false);
    const int out  = simab::add_out(b, size_t(n) * kD * 2u);
    b.launch.tensors = {fp4 ? simab::ten(pool, Dt::U8, {kLine, lines, 1u, kPages})
                            : simab::ten(pool, Dt::BF16, {kD, c.rows, 1u, kPages}),
                        simab::ten(ring, Dt::BF16, {kD, kRing, 1u, kSlots}), simab::ten(r_pb, Dt::I32, {n, 1u}),
                        simab::ten(r_sl, Dt::I32, {n, 1u}), simab::ten(out, Dt::BF16, {kD, n})};
    b.launch.srfs = {n, 0u};
    b.launch.grid = {n, 1u, 1u, 1u, 1u};
    return b;
}

// The launch in boxes of ceil(n / 24) entries, as the engine cuts it; the slowest member's cycles.
uint64_t run(const tsim::Api& api, simab::Bench& b, const std::vector<uint8_t>& text) {
    const uint32_t n = b.launch.grid[0], box = (n + kMembers - 1u) / kMembers;
    uint64_t       worst = 0u;
    b.mem.text = &text;
    for (uint32_t x = 0u; x < n; x += box) {
        worst = std::max(worst, tsim::run_box(api, b.mem, text, b.launch, {int(x), 0, 0, 0, 0},
                                              {int(std::min(box, n - x)), 1, 1, 1, 1}, nullptr));
    }
    b.mem.text = nullptr;
    return worst;
}

}  // namespace

int main(int argc, char** argv) {
    const std::vector<Case> cases = all_cases();
    if (argc < 6) {
        for (const Case& c : cases) std::printf("%s\n", c.name.c_str());
        return argc == 1 ? 0 : 2;
    }
    const auto c = std::find_if(cases.begin(), cases.end(), [&](const Case& x) { return x.name == argv[4]; });
    if (c == cases.end()) return 2;
    tsim::Api api;
    api.load(argv[1]);
    const auto     bf_text = tsim::elf_text(argv[2]), fp_text = tsim::elf_text(argv[3]);
    const Pools    p       = make_pools(c->rows);
    simab::Bench   a = make_bench(*c, p, false, false), b = make_bench(*c, p, true, std::string(argv[5]) == "control");
    const uint64_t ca = run(api, a, bf_text), cb = run(api, b, fp_text);
    size_t         first = 0u, differ = 0u;
    const auto &   ra = a.mem.regions[size_t(a.outs[0])], &rb = b.mem.regions[size_t(b.outs[0])];
    for (size_t i = 0u; i < ra.bytes; ++i) {
        if (ra.data()[i] == rb.data()[i]) continue;
        if (differ++ == 0u) first = i;
    }
    const bool   ok   = differ == 0u && simab::clean(a) && simab::clean(b) && simab::written_bytes(b) > 0u;
    const double keys = double((c->list.size() + kMembers - 1u) / kMembers);
    std::printf("case %s: %zu keys, %zu bytes differ (first key %zu value %zu), cycles a key bf16 %.1f fp4 %.1f %s\n",
                c->name.c_str(), c->list.size(), differ, first / (kD * 2u), first / 2u % kD, double(ca) / keys,
                double(cb) / keys, ok ? "EQUAL" : "DIFFER");
    return ok ? 0 : 1;
}
