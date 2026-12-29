// The key list emits in the vendor TPC simulator on one selection, whole launches in the boxes of the card (the rows dealt
// over 24 cores): banz_dsv41_idx_emit_i32, banz_key_list_emit_i32 (v2, both one entry at a time) and
// banz_key_list_squeeze_i32 (64 slots at a time). The three lists [L, R] must be equal byte for byte; rows of position -1 and
// entries below entry0 stay as they were (0x5A bytes). The selection comes from ../idx_pick/select_ref.hpp.
//   test_key_list_squeeze                                                        the case names
//   test_key_list_squeeze <sim .so> <case> <seed> <emit.o> <emit_v2.o> <squeeze.o>
//   test_key_list_squeeze select                                                 the case names of the selection's own check
//   test_key_list_squeeze select <sim .so> <case> <seed> <select.o>              the host selection against the select kernel
// Bundles: the busiest core, one number a kernel (a simulator count, guidance only, never a speed result).
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "../idx_pick/select_ref.hpp"

namespace {

using namespace pickcases;
using tsim::Dt;

struct Shape {
    std::vector<const char*> layers;
    std::vector<uint32_t>    tokens, rows;
    std::vector<const char*> data;
};

// Layers and data of pick_cases.hpp; more data here: hole (candidate blocks missing), room (more picks than the list has
// room for), off (entry0 and L off the 64 entry grid), idle (every third row without a position).
const std::vector<Shape> kShapes = {
    {{"r2", "r1", "cs", "cl"}, {300u, 1100u, 4096u, 16384u, 40960u, 55329u}, {1u, 2u, 6u, 24u}, {"norm", "ties", "edge", "cut", "pad"}},
    {{"r2", "r1", "cs", "cl"}, {131072u}, {1u, 2u, 6u}, {"norm", "ties", "edge", "cut", "pad"}},
    {{"r2", "r1", "cs", "cl"}, {131073u, 200000u, 262144u}, {1u, 2u}, {"norm", "cut", "pad"}},
    {{"r2", "r1", "cs", "cl"}, {131072u}, {24u, 48u, 96u}, {"norm", "cut", "pad"}},
    {{"r2", "r1", "cs", "cl"}, {14336u, 40960u}, {12u, 48u, 96u}, {"norm", "ties", "idle"}},
    {{"r2", "r1", "cs", "cl"}, {524288u, 1048576u}, {1u, 2u}, {"norm", "cut"}},
    {{"r2", "r1", "cs", "cl"}, {900u, 14336u, 40960u}, {3u, 50u}, {"room", "off", "idle"}},
    {{"cl"}, {1100u, 14336u, 131072u}, {2u, 30u}, {"hole"}},
    {{"r2", "cs"}, {300u}, {300u, 2048u}, {"norm", "idle"}},  // a prompt's rows: up to 86 a core
};

std::vector<std::string> names(bool select) {
    std::vector<std::string> out;
    for (const Shape& s : kShapes) {
        for (const char* layer : s.layers) for (uint32_t tokens : s.tokens) for (uint32_t rows : s.rows) for (const char* data : s.data) {
            if (std::string(data) == "pad" && rows < 2u) continue;  // the pad row is row 1
            if (select && (tokens > 41000u || rows > 2u)) continue;
            out.push_back(std::string(layer) + "_" + std::to_string(tokens) + "_" + std::to_string(rows) + "_" + data);
        }
    }
    return out;
}

bool make(const std::string& name, uint32_t seed, Case& c) {
    const std::string data = name.substr(name.rfind('_') + 1u);
    const bool        own  = data == "hole" || data == "room" || data == "off" || data == "idle";
    if (!parse(own ? name.substr(0u, name.rfind('_')) + "_ties" : name, seed, c)) return false;
    if (data == "hole") {
        for (size_t i = 0u; i < c.cand.size(); i += 3u) c.cand[i] = -1;
    } else if (data == "room") {
        c.L = c.entry0 + (c.mode == 1u ? 700u : 301u);
    } else if (data == "off") {
        c.entry0 += 37u;
        c.L = c.entry0 + (c.mode == 1u ? kMc : kTopk) + 5u;
    } else if (data == "idle") {
        for (uint32_t r = 0u; r < c.rows; r += 3u) c.pos[r] = -1;
    }
    return true;
}

// Boxes of ceil(rows / 24) rows, as the engine deals them (tpc_arg_bind_rule.hpp row_box); the busiest core's bundles.
uint64_t run_rows(const tsim::Api& api, simab::Bench& b, const std::vector<uint8_t>& text, uint32_t rows) {
    const uint32_t box = std::max(1u, (rows + 23u) / 24u);
    uint64_t       most = 0u;
    b.mem.text = &text;
    for (uint32_t r = 0u; r < rows; r += box) {
        const int n = int(std::min(box, rows - r));
        most = std::max(most, tsim::run_box(api, b.mem, text, b.launch, {0, int(r), 0, 0, 0}, {1, n, 1, 1, 1}, nullptr));
    }
    b.mem.text = nullptr;
    return most;
}

struct Run {
    std::vector<uint8_t> list;
    uint64_t             bundles = 0u;
    bool                 clean   = false;
};

Run run_emit(const tsim::Api& api, const Case& c, const Selection& sel, const std::vector<uint8_t>& text) {
    simab::Bench   b;
    const uint32_t R = c.rows;
    const int rp = simab::add_vec(b, c.pos, false), rt = simab::add_vec(b, sel.meta, false);
    const int rb = simab::add_vec(b, sel.bits, false), rm = simab::add_vec(b, sel.summ, false);
    const int rc = simab::add_vec(b, c.cand, false), rl = simab::add_out(b, size_t(c.L) * R * 4u);
    b.launch = {{simab::ten(rp, Dt::I32, {R}), simab::ten(rt, Dt::I32, {64u, R}), simab::ten(rb, Dt::I32, {sel.W, R}),
                 simab::ten(rm, Dt::I32, {sel.Ws, R}), simab::ten(rc, Dt::I32, {kMc, R}), simab::ten(rl, Dt::I32, {c.L, R})},
                srfs_emit(c),
                {1u, R, 1u, 1u, 1u}};
    Run out;
    out.bundles     = run_rows(api, b, text, R);
    const auto& reg = b.mem.regions[size_t(rl)];
    out.list.assign(reg.data(), reg.data() + reg.bytes);
    out.clean = simab::clean(b);
    return out;
}

long long first_diff(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
    if (a.size() != b.size()) return 0;
    const auto at = std::mismatch(a.begin(), a.end(), b.begin()).first;
    return at == a.end() ? -1 : at - a.begin();
}

int check_emits(char** a) {
    Case c;
    if (!make(a[2], uint32_t(std::atoi(a[3])), c)) return 2;
    tsim::Api api;
    api.load(a[1]);
    const Selection    sel = host_select(c, c.mode == 1u ? kMc : kTopk);
    std::array<Run, 3> run;
    bool               ok = true;
    for (size_t i = 0u; i < run.size(); ++i) {
        const auto text = tsim::elf_text(a[4u + i]);
        run[i]          = run_emit(api, c, sel, text);
        ok              = ok && run[i].clean && text.size() < 65536u;  // text under 64 KiB
    }
    const long long v2 = first_diff(run[0].list, run[1].list), own = first_diff(run[0].list, run[2].list);
    ok = ok && v2 < 0 && own < 0;
    std::printf("case %s seed %s L %u emit %llu v2 %llu squeeze %llu first %lld %lld %s\n", a[2], a[3], c.L,
                (unsigned long long)run[0].bundles, (unsigned long long)run[1].bundles,
                (unsigned long long)run[2].bundles, v2, own, ok ? "EQUAL" : "DIFF");
    return ok ? 0 : 1;
}

// The select kernel's bits, summary and meta (stale words where it writes none) against the host's.
int check_select(char** a) {
    Case c;
    if (!make(a[2], uint32_t(std::atoi(a[3])), c)) return 2;
    tsim::Api api;
    api.load(a[1]);
    const Selection want = host_select(c, c.mode == 1u ? kMc : kTopk);
    const auto      text = tsim::elf_text(a[4]);
    simab::Bench    b;
    const uint32_t  R  = c.rows;
    const int       rs = simab::add_vec(b, c.scores, false), rp = simab::add_vec(b, c.pos, false);
    const std::array<const std::vector<int32_t>*, 3> wants = {&want.bits, &want.summ, &want.meta};
    std::array<int, 3>                               out{};
    for (size_t i = 0u; i < out.size(); ++i) out[i] = simab::add_out(b, wants[i]->size() * 4u);
    std::vector<uint32_t> srfs = srfs_select(c);
    srfs[3]  = c.mode == 1u ? kMc : kTopk;
    b.launch = {{simab::ten(rs, Dt::BF16, {c.S, R}), simab::ten(rp, Dt::I32, {R}), simab::ten(out[0], Dt::I32, {want.W, R}),
                 simab::ten(out[1], Dt::I32, {want.Ws, R}), simab::ten(out[2], Dt::I32, {64u, R})},
                srfs,
                {1u, R, 1u, 1u, 1u}};
    const uint64_t n  = run_rows(api, b, text, R);
    bool           ok = simab::clean(b);
    for (size_t i = 0u; i < out.size(); ++i) {
        ok = ok && std::memcmp(b.mem.regions[size_t(out[i])].data(), wants[i]->data(), wants[i]->size() * 4u) == 0;
    }
    std::printf("case %s seed %s select %llu %s\n", a[2], a[3], (unsigned long long)n, ok ? "EQUAL" : "DIFF");
    return ok ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    const bool select = argc > 1 && std::strcmp(argv[1], "select") == 0;
    if (argc == (select ? 2 : 1)) {
        for (const auto& n : names(select)) std::printf("%s\n", n.c_str());
        return 0;
    }
    if (argc != (select ? 6 : 7)) return std::fprintf(stderr, "usage: see the head of the source\n"), 2;
    return select ? check_select(argv + 1) : check_emits(argv);
}
