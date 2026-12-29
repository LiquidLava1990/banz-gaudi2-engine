// Simulator test of the compressor tails at a prefix stop (BANZ_DSV41_PREFIX_STOPS): the real compressor pool kernel
// (banz_dsv41_csa_pool_f32, the launch of every kv source layer whose ratio is above 1) reads its tail rows across the
// stop. A cold read runs the 16 positions before the stop, then the 16 from it, over tail rows that hold whatever the
// earlier positions left (random). A chat restored from the stop has its slot reset as a fresh one (kv rows 0, scores
// -inf, reset_slot_tails) and runs the same 16 positions from the stop. Every pooled output byte must be equal: no
// group is open at the stop, so the tails carry nothing across it. A ratio-1 layer has no pool and no tails.
// Control: a ratio the stop distance does not divide (3 at 4,096) leaves an open group at the stop, so the restored
// read must differ; the check then proves it can fail.
// usage: test_stop_tails list <ratio>...                     the case names, one a line
//        test_stop_tails <libtpcsim.so> <pool.o> <case>      one case: r<ratio>_d<depth>_s<ring>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <random>

#include "tpcsim.hpp"

namespace {

constexpr uint32_t kWidth = 512u, kRows = 16u, kSlots = 1u;
constexpr uint32_t kDepths[] = {4096u, 32768u};  // the first and the deepest stop of a 34,581 token beginning
constexpr uint32_t kRings[]  = {18u, 2052u};     // tail rows: the least (B12), and tail_rows(2048) of the release

struct Case {
    uint32_t ratio = 0u, depth = 0u, ring = 0u;
};

std::string name_of(const Case& c) {
    return "r" + std::to_string(c.ratio) + "_d" + std::to_string(c.depth) + "_s" + std::to_string(c.ring);
}

bool parse(const std::string& s, Case& c) {
    return std::sscanf(s.c_str(), "r%u_d%u_s%u", &c.ratio, &c.depth, &c.ring) == 3 && c.ratio >= 2u &&
           c.ring >= c.ratio && c.depth >= kRows;
}

// One run of the pool over one chat slot: inputs of positions [depth - kRows, depth + kRows), the tails, the output.
struct Bench {
    tsim::Memory mem;
    int          kv = -1, score = -1, pos = -1, slots = -1, kv_state = -1, score_state = -1, out = -1;
};

void put_f32(tsim::Memory& m, int region, const std::vector<float>& v) {
    std::memcpy(m.regions[size_t(region)].data(), v.data(), v.size() * 4u);
}
void put_i32(tsim::Memory& m, int region, const std::vector<int32_t>& v) {
    std::memcpy(m.regions[size_t(region)].data(), v.data(), v.size() * 4u);
}

std::vector<float> randoms(size_t n, uint32_t seed) {
    std::mt19937                          g(seed);
    std::uniform_real_distribution<float> d(-2.0f, 2.0f);
    std::vector<float>                    v(n);
    for (float& x : v) x = d(g);
    return v;
}

// The tails a cold read holds when it reaches the 16 rows before the stop (earlier positions' values), or a fresh
// slot's (kv 0, score -inf).
void fill_tails(Bench& b, const Case& c, bool fresh) {
    const size_t n = size_t(kWidth) * c.ring * kSlots;
    if (fresh) {
        put_f32(b.mem, b.kv_state, std::vector<float>(n, 0.0f));
        put_f32(b.mem, b.score_state, std::vector<float>(n, -std::numeric_limits<float>::infinity()));
        return;
    }
    put_f32(b.mem, b.kv_state, randoms(n, 0x51u + c.ring));
    put_f32(b.mem, b.score_state, randoms(n, 0x52u + c.ring));
}

void build(Bench& b, const Case& c, bool fresh) {
    tsim::Memory& m = b.mem;
    const size_t  io = size_t(kWidth) * kRows * 4u, st = size_t(kWidth) * c.ring * kSlots * 4u;
    b.kv          = m.add(io, false, 0);
    b.score       = m.add(io, false, 0);
    b.pos         = m.add(kRows * 4u, false, 0);
    b.slots       = m.add(kRows * 4u, false, 0);
    b.kv_state    = m.add(st, true, 0);
    b.score_state = m.add(st, true, 0);
    b.out         = m.add(size_t(kWidth) * kRows * 2u, true, 0x5A);
    put_i32(m, b.slots, std::vector<int32_t>(kRows, 0));
    fill_tails(b, c, fresh);
}

tsim::Tensor ten(int region, tsim::Dt dt, std::initializer_list<uint32_t> dims) {
    tsim::Tensor t;
    t.region = region;
    t.dt     = dt;
    t.rank   = uint32_t(dims.size());
    size_t i = 0u;
    for (const uint32_t d : dims) t.size[i++] = d;
    return t;
}

// One launch of the pool over positions [first, first + kRows), the inputs of those positions seeded by `first`.
void launch(const tsim::Api& api, Bench& b, const Case& c, const std::vector<uint8_t>& text, uint32_t first) {
    std::vector<int32_t> pos(kRows);
    for (uint32_t i = 0u; i < kRows; ++i) pos[i] = int32_t(first + i);
    put_i32(b.mem, b.pos, pos);
    put_f32(b.mem, b.kv, randoms(size_t(kWidth) * kRows, first));
    put_f32(b.mem, b.score, randoms(size_t(kWidth) * kRows, first + 1u));
    using tsim::Dt;
    tsim::Launch l;
    l.tensors = {ten(b.kv, Dt::F32, {kWidth, kRows}),       ten(b.score, Dt::F32, {kWidth, kRows}),
                 ten(b.pos, Dt::I32, {kRows}),               ten(b.slots, Dt::I32, {kRows}),
                 ten(b.kv_state, Dt::F32, {kWidth, c.ring, 1u, kSlots}),
                 ten(b.score_state, Dt::F32, {kWidth, c.ring, 1u, kSlots}), ten(b.out, Dt::BF16, {kWidth, kRows})};
    l.srfs = {c.ratio};
    l.grid = {kWidth / 128u, kRows, 1, 1, 1};
    (void)tsim::run_grid(api, b.mem, text, l, 24u);
}

bool clean(const Bench& b) {
    bool ok = b.mem.violations.empty();
    for (const auto& r : b.mem.regions) ok = ok && r.guards_ok();
    for (const auto& v : b.mem.violations) std::printf("    VIOLATION %s\n", v.c_str());
    return ok;
}

// Pooled output bytes that differ, and the rows the kernel pooled (bytes changed from the fill) in `a`.
size_t diff_out(const Bench& a, const Bench& b, size_t& written) {
    const auto& ra = a.mem.regions[size_t(a.out)];
    const auto& rb = b.mem.regions[size_t(b.out)];
    size_t      n  = 0u;
    written        = 0u;
    for (size_t i = 0u; i < ra.bytes; ++i) {
        n += ra.data()[i] != rb.data()[i] ? 1u : 0u;
        written += ra.data()[i] != 0x5A ? 1u : 0u;
    }
    return n;
}

int list_cases(int argc, char** argv) {
    for (int i = 2; i < argc; ++i) {
        const uint32_t ratio = uint32_t(std::strtoul(argv[i], nullptr, 10));
        if (ratio < 2u) continue;  // ratio 1: a plain projection, no pool and no tails
        for (const uint32_t d : kDepths) {
            for (const uint32_t s : kRings) std::printf("%s\n", name_of({ratio, d, s}).c_str());
        }
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc >= 2 && std::string(argv[1]) == "list") return list_cases(argc, argv);
    Case c;
    if (argc != 4 || !parse(argv[3], c)) {
        std::fprintf(stderr, "usage: test_stop_tails list <ratio>... | <libtpcsim.so> <pool.o> r<ratio>_d<depth>_s<ring>\n");
        return 2;
    }
    tsim::Api api;
    api.load(argv[1]);
    const auto text = tsim::elf_text(argv[2]);
    Bench      cold, restored;
    build(cold, c, false);
    build(restored, c, true);
    launch(api, cold, c, text, c.depth - kRows);
    std::memset(cold.mem.regions[size_t(cold.out)].data(), 0x5A, cold.mem.regions[size_t(cold.out)].bytes);
    launch(api, cold, c, text, c.depth);
    launch(api, restored, c, text, c.depth);
    size_t       written = 0u;
    const size_t diff    = diff_out(cold, restored, written);
    const bool   equal   = diff == 0u && written > 0u && clean(cold) && clean(restored);
    std::printf("case %-16s cold_vs_restored diff=%zu written=%zu %s\n", name_of(c).c_str(), diff, written,
                equal ? "EQUAL" : "DIFFER");
    return equal ? 0 : 1;
}
