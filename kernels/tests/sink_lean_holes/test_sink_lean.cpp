// Simulator test of the lean sink list walk (BANZ_DSV41_SINK_LEAN: mla_dsa_attn_decode_sink_lean_bf16, B) against the
// full sink build (mla_dsa_attn_decode_sink_bf16, A) on lists with -1 holes, as the list-ready guard
// (engine/include/banz/core/key_search/list_ready.hpp) lets them through: up to 7 trailing -1 pick entries (candidate slack) on every
// step, and on the 63 of 64 steps that check only the end slots, -1 anywhere between the ends. Both builds run all 24
// boxes of the live decode launch (6 rows, 16 heads in boxes of 4, D 512 shared KV, list {640, rows}: ring entries
// 0..127 then 512 ascending picks 128 + ci, power-of-two page blocks, a ring of 128 rows) on identical inputs; every
// byte of out and out_lse and every guard must be equal. Then B on the holes list must equal B on the same list with
// every hole an entry past kv_len (the walk skips a -1 as it skips any entry it cannot read, in its place: taking the
// holes out instead moves picks across the 64 entry softmax blocks, which changes the rounding in both builds).
// Control (argv[5] "control"): B reads the holes as row 0, which must differ.
// argv[6] "fp4": the pool is FP4 pages of random codes and scales (banz/core/attention/kv_page_fp4.hpp), A and B the FP4 builds.
// usage: test_sink_lean <libtpcsim.so> <A.o> <B.o> [case] [run|control] [bf16|fp4]   (no arguments: list the case names)
#include <algorithm>
#include <cmath>
#include <functional>
#include <random>

#include "tpcsim.hpp"

namespace {

constexpr uint32_t kRows = 6u, kHeads = 16u, kBoxH = 4u, kD = 512u, kWin = 128u, kTopk = 512u, kWidth = kTopk + kWin;
constexpr uint32_t kRowBytes = kD * 2u;

// Holes of one row: true where the list entry at that position is -1.
using HoleFn = std::function<bool(uint32_t row, uint32_t pos)>;

struct Case {
    std::string name;
    uint32_t    block     = 64u;    // pool rows a page block (64 ratio 2, 128 ratio 1)
    uint32_t    comp_rows = 4096u;  // compressed rows of the chat
    bool        permuted  = false;  // physical blocks shuffled
    HoleFn      hole;
};

bool pick_slot(uint32_t pos) { return pos >= kWin; }

std::vector<Case> all_cases() {
    return {
        {"none", 64u, 4096u, false, [](uint32_t, uint32_t) { return false; }},
        {"tail1", 64u, 4096u, false, [](uint32_t, uint32_t p) { return p == kWidth - 1u; }},
        {"tail7", 64u, 4096u, false, [](uint32_t, uint32_t p) { return p >= kWidth - 7u; }},
        {"inner_37", 64u, 4096u, false, [](uint32_t, uint32_t p) { return pick_slot(p) && p % 37u == 5u; }},
        {"inner_odd", 64u, 4096u, false, [](uint32_t, uint32_t p) { return pick_slot(p) && p % 32u == 5u; }},
        {"block_edges", 64u, 4096u, false,
         [](uint32_t, uint32_t p) { return p % 32u == 31u || (pick_slot(p) && p % 32u == 0u); }},
        {"window_holes", 64u, 4096u, false, [](uint32_t, uint32_t p) { return p == 3u || p == 50u || p == 127u; }},
        {"ends_only", 64u, 4096u, false,
         [](uint32_t, uint32_t p) { return pick_slot(p) && p != kWin && p != kWidth - 8u; }},
        {"per_row", 64u, 4096u, false,
         [](uint32_t r, uint32_t p) { return pick_slot(p) && (p * 7u + r * 13u) % (r + 3u) == 0u; }},
        {"run_of_40", 64u, 4096u, false, [](uint32_t, uint32_t p) { return p >= 300u && p < 340u; }},
        {"all", 64u, 4096u, false, [](uint32_t, uint32_t) { return true; }},
        {"r1_inner_perm", 128u, 8192u, true, [](uint32_t, uint32_t p) { return pick_slot(p) && p % 11u == 4u; }},
        {"r2_160k_tail7_perm", 64u, 81920u, true, [](uint32_t, uint32_t p) { return p >= kWidth - 7u; }},
    };
}

uint32_t blocks_of(const Case& c) { return (c.comp_rows + c.block - 1u) / c.block; }

uint32_t next_rand(uint32_t& s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

uint16_t to_bf16(float f) {
    uint32_t u = 0u;
    std::memcpy(&u, &f, 4);
    return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

void fill_bf16(tsim::Memory& m, int r, uint32_t seed, float span) {
    auto*        p = reinterpret_cast<uint16_t*>(m.regions[size_t(r)].data());
    const size_t n = m.regions[size_t(r)].bytes / 2u;
    for (size_t i = 0u; i < n; ++i) p[i] = to_bf16((float(next_rand(seed) & 0xFFFFu) / 32768.0f - 1.0f) * span);
}

// FP4 pages: every code and every scale byte random; code 8 is never written by the packer, so it becomes 0.
void fill_fp4(tsim::Memory& m, int r, uint32_t seed, uint32_t rows) {
    auto&        reg  = m.regions[size_t(r)];
    const size_t line = 256u, page = size_t(rows + rows / 8u) * line;
    for (size_t i = 0u; i < reg.bytes; ++i) {
        uint8_t b = uint8_t(next_rand(seed) >> 8);
        if (i % page < size_t(rows) * line) {
            if ((b & 0x0Fu) == 0x08u) b = uint8_t(b & 0xF0u);
            if ((b & 0xF0u) == 0x80u) b = uint8_t(b & 0x0Fu);
        } else {
            b = uint8_t(0x60u + b % 0x40u);  // scales 2^-7 to 1.9: every softmax input finite
        }
        reg.data()[i] = b;
    }
}

void put_ints(tsim::Memory& m, int r, const std::vector<int32_t>& v) {
    std::memcpy(m.regions[size_t(r)].data(), v.data(), v.size() * 4u);
}

tsim::Tensor ten(int region, tsim::Dt dt, std::initializer_list<uint32_t> dims) {
    tsim::Tensor t;
    t.region = region;
    t.dt     = dt;
    t.rank   = uint32_t(dims.size());
    size_t i = 0u;
    for (uint32_t d : dims) t.size[i++] = d;
    return t;
}

// What a hole holds: -1, an entry past kv_len, or row 0 (the control).
enum class ListKind { kHoles, kHolesPastEnd, kHolesAsZero };

int32_t hole_value(const Case& c, ListKind kind) {
    if (kind == ListKind::kHolesPastEnd) return int32_t(kWin + c.comp_rows + 5u);
    return kind == ListKind::kHolesAsZero ? 0 : -1;
}

// The list {640, rows}: ring entries 0..127, then 512 ascending picks (one draw for the chat), the hole value at the
// holes.
std::vector<int32_t> list_table(const Case& c, ListKind kind) {
    std::mt19937         g(0x51D0u);
    std::vector<int32_t> ci;
    std::vector<char>    used(c.comp_rows, 0);
    while (ci.size() < kTopk) {
        const uint32_t s = g() % c.comp_rows;
        if (used[s] == 0) ci.push_back(int32_t(s));
        used[s] = 1;
    }
    std::sort(ci.begin(), ci.end());
    const int32_t        hv = hole_value(c, kind);
    std::vector<int32_t> out(size_t(kWidth) * kRows, -1);
    for (uint32_t r = 0u; r < kRows; ++r) {
        int32_t* row = out.data() + size_t(r) * kWidth;
        for (uint32_t p = 0u; p < kWidth; ++p) {
            const int32_t e = p < kWin ? int32_t(p) : int32_t(kWin) + ci[p - kWin];
            row[p]          = c.hole(r, p) ? hv : e;
        }
    }
    return out;
}

// block_tables {read_blocks, rows}: logical block lb at physical block lb, or a seeded shuffle.
std::vector<int32_t> block_table(const Case& c) {
    std::vector<int32_t> phys(blocks_of(c));
    for (uint32_t b = 0u; b < phys.size(); ++b) phys[b] = int32_t(b);
    if (c.permuted) {
        std::mt19937 g(0xB10Cu);
        std::shuffle(phys.begin(), phys.end(), g);
    }
    std::vector<int32_t> out;
    for (uint32_t r = 0u; r < kRows; ++r) out.insert(out.end(), phys.begin(), phys.end());
    return out;
}

// seq_meta {4, rows}: kv_len (ring + compressed rows), q_pos (context + row), no tree mask, the whole list counted.
std::vector<int32_t> meta_table(const Case& c) {
    std::vector<int32_t> out(size_t(4u) * kRows, 0);
    for (uint32_t r = 0u; r < kRows; ++r) {
        out[4u * r]      = int32_t(kWin + c.comp_rows);
        out[4u * r + 1u] = int32_t(2u * c.comp_rows + r);
        out[4u * r + 3u] = int32_t(kWidth);
    }
    return out;
}

struct Bench {
    tsim::Memory     mem;
    tsim::Launch     launch;
    std::vector<int> outs;
};

// The live launch (binder rule_mla_dsa_attn_decode_sink): q, k and v caches over one BF16 pool, block tables,
// seq_meta, the list, out, out_lse, attn_sink, the BF16 ring, row slots; SRFs scale, mask mode 3, window 128,
// diff block 1, 1 KV head, normalized out, shared KV (1 << 18), no softcap. Box {4 heads, 1 row}.
void build(Bench& bn, const Case& c, ListKind kind, bool fp4) {
    tsim::Memory&  m  = bn.mem;
    const uint32_t nb = blocks_of(c);
    const uint32_t lines = c.block + c.block / 8u;  // of an FP4 page
    const size_t   qo = size_t(kD) * kHeads * kRows * 2u;
    const size_t   pool_bytes = size_t(nb) * (fp4 ? size_t(lines) * 256u : size_t(c.block) * kRowBytes);
    const int      q = m.add(qo, false, 0), pool = m.add(pool_bytes, false, 0);
    const int      bt = m.add(size_t(nb) * kRows * 4u, false, 0), meta = m.add(size_t(4u) * kRows * 4u, false, 0);
    const int      list = m.add(size_t(kWidth) * kRows * 4u, false, 0), out = m.add(qo, true, 0x5A);
    const int      lse = m.add(size_t(kHeads) * kRows * 4u, true, 0x5A), sink = m.add(size_t(kHeads) * 4u, false, 0);
    const int      win = m.add(size_t(kD) * kWin * 2u, false, 0), slots = m.add(size_t(kRows) * 4u, false, 0);
    bn.outs = {out, lse};
    fill_bf16(m, q, 0x1234u, 2.0f);
    fp4 ? fill_fp4(m, pool, 0x2345u, c.block) : fill_bf16(m, pool, 0x2345u, 1.0f);
    fill_bf16(m, win, 0x3456u, 1.0f);
    auto* sk = reinterpret_cast<float*>(m.regions[size_t(sink)].data());
    for (uint32_t h = 0u; h < kHeads; ++h) sk[h] = -1.0f + 0.125f * float(h);
    put_ints(m, bt, block_table(c));
    put_ints(m, meta, meta_table(c));
    put_ints(m, list, list_table(c, kind));
    put_ints(m, slots, std::vector<int32_t>(kRows, 0));
    const float scale      = 1.0f / std::sqrt(float(kD));
    uint32_t    scale_bits = 0u;
    std::memcpy(&scale_bits, &scale, 4u);
    using tsim::Dt;
    const tsim::Tensor pages = fp4 ? ten(pool, Dt::U8, {256u, lines, 1u, nb}) : ten(pool, Dt::BF16, {kD, c.block, 1u, nb});
    bn.launch.tensors = {ten(q, Dt::BF16, {kD, kHeads, kRows}),     pages,
                         pages,                                      ten(bt, Dt::I32, {nb, kRows}),
                         ten(meta, Dt::I32, {4u, kRows}),            ten(list, Dt::I32, {kWidth, kRows}),
                         ten(out, Dt::BF16, {kD, kHeads, kRows}),    ten(lse, Dt::F32, {kHeads, kRows}),
                         ten(sink, Dt::F32, {kHeads, 1u}),           ten(win, Dt::BF16, {kD, kWin, 1u, 1u}),
                         ten(slots, Dt::I32, {kRows, 1u})};
    bn.launch.srfs = {scale_bits, 3u, kWin, 1u, 1u, 0u, 1u << 18, 0u};
    bn.launch.grid = {kHeads / kBoxH, kRows, 1, 1, 1};
}

// Every box of the launch; the grid counts boxes, so the index space is scaled by the box's heads.
void run_all(const tsim::Api& api, Bench& bn, const std::vector<uint8_t>& text) {
    bn.mem.text = &text;
    for (uint32_t y = 0u; y < kRows; ++y) {
        for (uint32_t x = 0u; x < kHeads / kBoxH; ++x) {
            (void)tsim::run_box(api, bn.mem, text, bn.launch, {int(x * kBoxH), int(y), 0, 0, 0},
                                {int(kBoxH), 1, 1, 1, 1}, nullptr);
        }
    }
    bn.mem.text = nullptr;
}

bool clean(const Bench& bn) {
    bool ok = bn.mem.violations.empty();
    for (const auto& r : bn.mem.regions) ok = ok && r.guards_ok();
    for (const auto& v : bn.mem.violations) std::printf("    VIOLATION %s\n", v.c_str());
    return ok;
}

// Differing bytes of out and out_lse, guards included.
size_t diff_bytes(const Bench& a, const Bench& b) {
    size_t n = 0u;
    for (int r : a.outs) {
        const auto& ra = a.mem.regions[size_t(r)].raw;
        const auto& rb = b.mem.regions[size_t(r)].raw;
        for (size_t i = 0u; i < ra.size(); ++i) n += ra[i] != rb[i] ? 1u : 0u;
    }
    return n;
}

// Bytes of out the run wrote (changed from the 0x5A fill).
size_t written(const Bench& bn) {
    const auto& r = bn.mem.regions[size_t(bn.outs[0])];
    size_t      n = 0u;
    for (size_t i = 0u; i < r.bytes; ++i) n += r.data()[i] != 0x5A ? 1u : 0u;
    return n;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 1) {
        for (const Case& c : all_cases()) std::printf("%s\n", c.name.c_str());
        return 0;
    }
    if (argc < 4) {
        std::fprintf(stderr, "usage: test_sink_lean <libtpcsim.so> <A.o> <B.o> [case] [control]\n");
        return 2;
    }
    tsim::Api api;
    api.load(argv[1]);
    const auto        ta      = tsim::elf_text(argv[2]);
    const auto        tb      = tsim::elf_text(argv[3]);
    const std::string only    = argc > 4 ? argv[4] : "";
    const bool        control = argc > 5 && std::string(argv[5]) == "control";
    const bool        fp4     = argc > 6 && std::string(argv[6]) == "fp4";
    int               fails = 0, ran = 0;
    for (const Case& c : all_cases()) {
        if (!only.empty() && c.name != only) continue;
        ++ran;
        Bench a, b, k;
        build(a, c, ListKind::kHoles, fp4);
        build(b, c, control ? ListKind::kHolesAsZero : ListKind::kHoles, fp4);
        build(k, c, ListKind::kHolesPastEnd, fp4);
        run_all(api, a, ta);
        run_all(api, b, tb);
        run_all(api, k, tb);
        const size_t d_ab = diff_bytes(a, b), d_bk = diff_bytes(b, k);
        const bool   ok   = d_ab == 0u && d_bk == 0u && clean(a) && clean(b) && clean(k) && written(a) > 0u;
        std::printf("case %-20s full_vs_lean diff=%zu lean_vs_past_end diff=%zu written=%zu %s\n", c.name.c_str(),
                    d_ab, d_bk, written(a), ok ? "EQUAL" : "FAIL");
        fails += ok ? 0 : 1;
    }
    if (ran == 0) fails = 1;
    std::printf("RESULT %s cases=%d failures=%d%s\n", fails == 0 ? "PASS" : "FAIL", ran, fails,
                control ? " (control)" : "");
    return fails == 0 ? 0 : 1;
}
