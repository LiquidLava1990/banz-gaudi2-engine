// The common candidate list union and per row compact in the vendor TPC simulator against the host reference
// (engine/include/banz/core/cand_union.hpp), byte for byte:
//   banz_cand_union_i32    one ascending list a group of rows (count, overflow, longest own list in meta)
//   banz_cand_compact_bf16 each row's own scores out of its group's union scores into today's per row layout
//                          (own slots, -inf to the end of their 128 slot tile, nothing past it, padding rows untouched)
//   test_cand_union                                   prints the case names
//   test_cand_union <sim .so> <union.o> <compact.o> <case> <seed>
// Case <chats>_<rows>_<mc>_<lists>: chats of `rows` rows (the last row of chat 0 is padding with lists "pad"),
// lists: same (one list for every row), near (adjacent positions: the list of the row before with a few blocks
// swapped), far (independent picks), over (the union room UC is mc: count stops at UC, overflow set, rows that need
// a block past it report it in rmeta, rows that do not are exact).
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#include "../sim_ab.hpp"
#include "banz/core/cand_union.hpp"

namespace {

constexpr uint32_t kOld = 0x7B007B00u;  // two BF16 1.5e36-ish old values past a row's tile, as idx_score leaves them

struct Case {
    uint32_t                      chats = 0u, rows = 0u, mc = 0u, uc = 0u, R = 0u, su = 0u, s = 0u;
    std::string                   lists;
    std::vector<int32_t>          cand, groups, rowgroup;
    std::vector<banz::core::IdxWideRow> idrows;
};

uint32_t up(uint32_t v, uint32_t m) { return (v + m - 1u) / m * m; }

uint16_t score(uint32_t row, int32_t key) { return simab::to_bf16(float((int64_t(key) * 37 + row * 101) % 977) - 488.0f); }

std::vector<int32_t> pick(std::mt19937& g, uint32_t nb, uint32_t take) {
    std::vector<int32_t> b(nb);
    for (uint32_t i = 0u; i < nb; ++i) b[i] = int32_t(i);
    std::shuffle(b.begin(), b.end() - 1, g);  // the last block is always kept (mode 1 pins it)
    b.resize(take - 1u);
    b.push_back(int32_t(nb - 1u));
    std::sort(b.begin(), b.end());
    return b;
}

void fill(Case& c, uint32_t seed) {
    std::mt19937   g(seed * 7919u + c.chats * 31u + c.rows * 7u + c.mc);
    const uint32_t nb = c.mc * 3u;  // blocks a row may reach: more than the cap, so lists are real picks
    c.cand.assign(size_t(c.mc) * c.R, -1);
    for (uint32_t ch = 0u; ch < c.chats; ++ch) {
        std::vector<int32_t> prev = pick(g, nb, c.mc);
        c.groups.push_back(int32_t(ch * c.rows));
        c.groups.push_back(int32_t(c.rows));
        for (uint32_t k = 0u; k < c.rows; ++k) {
            const uint32_t r   = ch * c.rows + k;
            const bool     pad = c.lists == "pad" && ch == 0u && k + 1u == c.rows && c.rows > 1u;
            std::vector<int32_t> l = prev;
            if (k > 0u && (c.lists == "near" || c.lists == "over" || c.lists == "pad")) {
                std::vector<int32_t> swap = pick(g, nb, std::max(2u, c.mc / 16u));
                for (size_t i = 0u; i + 1u < swap.size(); ++i) l[(size_t(swap[i]) * 7u) % (l.size() - 1u)] = swap[i];
                std::sort(l.begin(), l.end());
                l.erase(std::unique(l.begin(), l.end()), l.end());
            } else if (k > 0u && c.lists == "far") {
                l = pick(g, nb, c.mc);
            }
            prev = l;
            c.idrows.push_back({pad ? -1 : int32_t(ch), pad ? -1 : int32_t(1000 + k)});
            c.rowgroup.push_back(pad ? -1 : int32_t(ch));
            if (!pad) std::copy(l.begin(), l.end(), c.cand.begin() + size_t(r) * c.mc);
        }
    }
}

bool parse(const std::string& name, uint32_t seed, Case& c) {
    char lists[8] = {};
    if (std::sscanf(name.c_str(), "%u_%u_%u_%7s", &c.chats, &c.rows, &c.mc, lists) != 4) return false;
    c.lists = lists;
    c.R     = c.chats * c.rows;
    c.uc    = c.lists == "over" ? c.mc : c.rows * c.mc;
    c.su    = 8u * c.uc;
    c.s     = up(8u * c.mc, 128u) + 128u;
    fill(c, seed);
    return true;
}

// Union scores of a row: its group's union slots, each the row's score of that key (what the matrix score writes).
std::vector<uint16_t> union_scores(const Case& c, const std::vector<std::vector<int32_t>>& unions) {
    std::vector<uint16_t> us(size_t(c.su) * c.R, simab::to_bf16(-1.0f));
    for (uint32_t r = 0u; r < c.R; ++r) {
        if (c.rowgroup[r] < 0) continue;
        const std::vector<int32_t>& u = unions[size_t(c.rowgroup[r])];
        for (uint32_t s = 0u; s < std::min<uint32_t>(uint32_t(u.size()), c.uc) * 8u; ++s) {
            us[size_t(r) * c.su + s] = score(r, u[s / 8u] * 8 + int32_t(s % 8u));
        }
    }
    return us;
}

struct Want {
    std::vector<int32_t>  uni, meta, rmeta;
    std::vector<uint32_t> out;
};

Want reference(const Case& c, const std::vector<std::vector<int32_t>>& unions) {
    Want w;
    w.uni.assign(size_t(c.uc) * c.chats, -1);
    w.meta.assign(4u * c.chats, 0);
    for (uint32_t ch = 0u; ch < c.chats; ++ch) {
        const std::vector<int32_t>& u = unions[ch];
        const bool                  over = u.size() > c.uc;
        std::copy(u.begin(), u.begin() + std::min<size_t>(u.size(), c.uc), w.uni.begin() + size_t(ch) * c.uc);
        uint32_t own = 0u;
        for (uint32_t k = 0u; k < c.rows; ++k) {
            own = std::max(own, banz::core::cand_list_len(c.cand.data() + size_t(ch * c.rows + k) * c.mc, c.mc));
        }
        w.meta[4u * ch + 0u] = int32_t(std::min<size_t>(u.size(), c.uc));
        w.meta[4u * ch + 1u] = over ? 1 : 0;
        w.meta[4u * ch + 2u] = over ? -1 : int32_t(own);
    }
    std::vector<uint16_t> out(size_t(c.s) * c.R);
    for (size_t i = 0u; i < out.size(); ++i) out[i] = uint16_t(kOld >> (i % 2u ? 16u : 0u));
    w.rmeta.assign(c.R, 0);
    const std::vector<uint16_t> us = union_scores(c, unions);
    for (uint32_t r = 0u; r < c.R; ++r) {
        if (c.rowgroup[r] < 0) continue;
        const uint32_t ch = uint32_t(c.rowgroup[r]);
        const int32_t* u  = w.uni.data() + size_t(ch) * c.uc;
        const int32_t* own = c.cand.data() + size_t(r) * c.mc;
        const bool ok = banz::core::cand_compact_row(us.data() + size_t(r) * c.su, u, uint32_t(w.meta[4u * ch]), own,
                                                     c.mc, out.data() + size_t(r) * c.s, c.s);
        if (!ok) {
            std::fill(out.begin() + size_t(r) * c.s, out.begin() + size_t(r + 1u) * c.s, uint16_t(0));
            w.rmeta[r] = 1;
        }
    }
    w.out.assign(out.size() / 2u, 0u);
    std::memcpy(w.out.data(), out.data(), out.size() * 2u);
    return w;
}

struct Got {
    std::vector<int32_t>  uni, meta, rmeta;
    std::vector<uint32_t> out;
    uint64_t              cycles_union = 0u, cycles_compact = 0u;
    bool                  clean = false;
};

template <typename T>
std::vector<T> region(const simab::Bench& b, int r) {
    const auto& reg = b.mem.regions[size_t(r)];
    std::vector<T> v(reg.bytes / sizeof(T));
    std::memcpy(v.data(), reg.data(), reg.bytes);
    return v;
}

Got run(const tsim::Api& api, const Case& c, const std::vector<uint8_t>& ut, const std::vector<uint8_t>& ct,
        const std::vector<std::vector<int32_t>>& unions) {
    using tsim::Dt;
    simab::Bench b;
    const uint32_t G = c.chats, R = c.R;
    const int rl = simab::add_vec(b, c.cand, false), rg = simab::add_vec(b, c.groups, false);
    const int ru = simab::add_out(b, size_t(c.uc) * G * 4u), rm = simab::add_out(b, 4u * G * 4u);
    const int rs = simab::add_vec(b, union_scores(c, unions), false), rr = simab::add_vec(b, c.rowgroup, false);
    std::vector<uint32_t> old(size_t(c.s / 2u) * R, kOld);
    const int ro = simab::add_vec(b, old, true), rq = simab::add_vec(b, std::vector<int32_t>(R, 0x5A5A5A5A), true);
    const tsim::Tensor li = simab::ten(rl, Dt::I32, {c.mc, R}), gr = simab::ten(rg, Dt::I32, {2u, G});
    const tsim::Tensor un = simab::ten(ru, Dt::I32, {c.uc, G}), me = simab::ten(rm, Dt::I32, {4u, G});
    const tsim::Tensor us = simab::ten(rs, Dt::I32, {c.su / 2u, R}), rw = simab::ten(rr, Dt::I32, {R});
    const tsim::Tensor ou = simab::ten(ro, Dt::I32, {c.s / 2u, R}), rq_t = simab::ten(rq, Dt::I32, {R});
    Got g;
    b.launch = {{li, gr, un, me}, {}, {1u, G, 1u, 1u, 1u}};
    b.mem.text = &ut;
    for (uint32_t x = 0u; x < G; ++x) {
        g.cycles_union = std::max(g.cycles_union, tsim::run_box(api, b.mem, ut, b.launch, {0, int(x), 0, 0, 0},
                                                                {1, 1, 1, 1, 1}, nullptr));
    }
    b.launch = {{us, un, rw, li, ou, rq_t}, {}, {1u, R, 1u, 1u, 1u}};
    b.mem.text = &ct;
    for (uint32_t r = 0u; r < R; ++r) {
        g.cycles_compact = std::max(g.cycles_compact, tsim::run_box(api, b.mem, ct, b.launch, {0, int(r), 0, 0, 0},
                                                                    {1, 1, 1, 1, 1}, nullptr));
    }
    b.mem.text = nullptr;
    g.uni   = region<int32_t>(b, ru);  // a region may be padded past its tensor: keep the tensor's entries
    g.uni.resize(size_t(c.uc) * G);
    g.meta  = region<int32_t>(b, rm);
    g.meta.resize(4u * G);
    g.out   = region<uint32_t>(b, ro);
    g.rmeta = region<int32_t>(b, rq);
    g.clean = simab::clean(b);
    return g;
}

std::vector<std::string> names() {
    std::vector<std::string> out;
    for (const char* lists : {"same", "near", "far", "pad", "over"}) {
        for (uint32_t chats : {1u, 4u, 8u}) {
            for (uint32_t rows : {1u, 2u, 6u}) {
                for (uint32_t mc : {64u, 2048u}) {
                    if (std::string(lists) == "pad" && rows == 1u) continue;
                    out.push_back(std::to_string(chats) + "_" + std::to_string(rows) + "_" + std::to_string(mc) + "_" +
                                  lists);
                }
            }
        }
    }
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 1) {
        for (const auto& n : names()) std::printf("%s\n", n.c_str());
        return 0;
    }
    Case c;
    if (argc != 6 || !parse(argv[4], uint32_t(std::atoi(argv[5])), c)) {
        std::fprintf(stderr, "usage: test_cand_union <sim> <union.o> <compact.o> <case> <seed>\n");
        return 2;
    }
    std::vector<std::vector<int32_t>> unions;
    for (uint32_t ch = 0u; ch < c.chats; ++ch) {
        std::vector<uint32_t> members;
        for (uint32_t k = 0u; k < c.rows; ++k) members.push_back(ch * c.rows + k);
        unions.push_back(banz::core::cand_union(c.cand.data(), c.mc, members));
    }
    tsim::Api api;
    api.load(argv[1]);
    const auto ut = tsim::elf_text(argv[2]), ct = tsim::elf_text(argv[3]);
    const Want w = reference(c, unions);
    const Got  g = run(api, c, ut, ct, unions);
    // Rows that report a block outside the union: their out bytes are not promised, every other byte is.
    size_t diff = 0u;
    for (uint32_t r = 0u; r < c.R; ++r) {
        if (w.rmeta[r] != 0 && g.rmeta[r] != 0) continue;
        for (uint32_t i = 0u; i < c.s / 2u; ++i) diff += w.out[size_t(r) * (c.s / 2u) + i] != g.out[size_t(r) * (c.s / 2u) + i];
    }
    for (uint32_t r = 0u; r < c.R; ++r) {
        const int32_t want = c.rowgroup[r] < 0 ? 0x5A5A5A5A : w.rmeta[r];
        diff += (want == 0 || want == 0x5A5A5A5A) ? g.rmeta[r] != want : g.rmeta[r] <= 0;
    }
    const bool uni_ok = g.uni == w.uni, meta_ok = g.meta == w.meta;
    diff += uni_ok ? 0u : 1u;
    diff += meta_ok ? 0u : 1u;
    size_t ubig = 0u;
    for (const auto& u : unions) ubig = std::max(ubig, u.size());
    const bool ok = diff == 0u && g.clean && ut.size() < 65536u && ct.size() < 65536u;
    std::printf("case %s seed %s union_max %zu uc %u cycles union %llu compact %llu union %s meta %s diff %zu %s\n",
                argv[4], argv[5],
                ubig, c.uc, (unsigned long long)g.cycles_union, (unsigned long long)g.cycles_compact,
                uni_ok ? "ok" : "differ", meta_ok ? "ok" : "differ", diff,
                ok ? "EQUAL" : "DIFF");
    if (!meta_ok) {
        std::printf("  meta group 0 got %d %d %d %d want %d %d %d %d\n", g.meta[0], g.meta[1], g.meta[2], g.meta[3],
                    w.meta[0], w.meta[1], w.meta[2], w.meta[3]);
    }
    return ok ? 0 : 1;
}
