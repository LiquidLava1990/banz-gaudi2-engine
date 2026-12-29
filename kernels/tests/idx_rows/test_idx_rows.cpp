// BANZ_DSV41_IDX_REAL_ROWS in the TPC simulator: banz_dsv41_idx_score_bf16, its FP4 key build
// banz_dsv41_idx_score_fp4 (keys U8 [256, 17, 1, N], banz_dsv41_kv_fp4.h) and banz_dsv41_idx_select_bf16 of one
// short last prompt piece (R real rows, then padding rows with position -1, in a 2,048 row bucket) run once over
// today's grid (the bucket's rows, 86 rows a TPC) and once over the engine's cut grid (engine/include/banz/core/key_search/idx_real_rows.hpp
// idx_rows::launch_rows and space); every box of each grid runs, and every output byte must match. One sequence: every row has the
// same block table, so the score kernel's four row path runs where its rows allow it (H up to 8) and its one row
// path elsewhere. Control: the cut grid without the box holding the last real row must differ (the compare sees
// missing rows; the grid's last box may hold only padding rows).
//
// usage: test_idx_rows <libtpcsim.so> <kernel.o> <case> <seed> [control]   (no arguments: list the case names)
#include <cmath>
#include <cstdlib>
#include <limits>
#include <random>

#include "../sim_ab.hpp"
#include "banz/core/key_search/idx_real_rows.hpp"

namespace {

namespace ir = banz::core::key_search::idx_rows;

constexpr uint32_t kBucket = 2048u, kSlots = 1024u, kBlock = 64u, kBlocks = 16u, kRatio = 4u, kMc = 128u;
constexpr int32_t kPos0 = 1024;  // first row's position: C = (pos + 1) / 4 from 256 on, above the 128 of the 4 row path

struct Case {
    const char* name;
    uint32_t kind;  // 0 score, 2 select
    uint32_t heads, real, use_cand, mode, topk;
    uint32_t fp4;  // score over FP4 key pages
};

const Case kCases[] = {
    {"score_h8_r785", 0u, 8u, 785u, 0u, 0u, 0u, 0u},         {"score_h8_r1095", 0u, 8u, 1095u, 0u, 0u, 0u, 0u},
    {"score_h8_r23", 0u, 8u, 23u, 0u, 0u, 0u, 0u},           {"score_h16_r785", 0u, 16u, 785u, 0u, 0u, 0u, 0u},
    {"score_h8_cand_r785", 0u, 8u, 785u, 1u, 0u, 0u, 0u},    {"score_h4_r100", 0u, 4u, 100u, 0u, 0u, 0u, 0u},
    {"fp4_score_h8_r785", 0u, 8u, 785u, 0u, 0u, 0u, 1u},     {"fp4_score_h8_cand_r785", 0u, 8u, 785u, 1u, 0u, 0u, 1u},
    {"fp4_score_h4_r100", 0u, 4u, 100u, 0u, 0u, 0u, 1u},     {"fp4_score_h16_r1095", 0u, 16u, 1095u, 0u, 0u, 0u, 1u},
    {"select_r785", 2u, 0u, 785u, 0u, 0u, 512u, 0u},         {"select_r23", 2u, 0u, 23u, 0u, 0u, 512u, 0u},
    {"select_cand_r785", 2u, 0u, 785u, 1u, 0u, 512u, 0u},    {"select_mode1_r1095", 2u, 0u, 1095u, 0u, 1u, 64u, 0u}};

std::vector<uint16_t> bf16s(std::mt19937& g, size_t n, float sd) {
    std::vector<uint16_t> v(n);
    for (uint16_t& x : v) x = simab::to_bf16(std::normal_distribution<float>(0.0f, sd)(g));
    return v;
}

std::vector<int32_t> positions(uint32_t real) {
    std::vector<int32_t> p(kBucket, -1);
    for (uint32_t r = 0; r < real; ++r) p[r] = kPos0 + int32_t(r);
    return p;
}

// cand [MC, R]: every other block of the row's reach, ascending, -1 after the last.
std::vector<int32_t> candidates(const std::vector<int32_t>& pos) {
    std::vector<int32_t> c(size_t(kMc) * kBucket, -1);
    for (uint32_t r = 0; r < kBucket; ++r) {
        const int32_t nb = pos[r] < 0 ? 0 : ((pos[r] + 1) / int32_t(kRatio) + 7) / 8;
        for (uint32_t i = 0; i < kMc && int32_t(2u * i) < nb; ++i) c[size_t(r) * kMc + i] = int32_t(2u * i);
    }
    return c;
}

// Scores with ties, -inf tails and a NaN-free spread, as the all-reduce hands them to the select.
std::vector<uint16_t> select_scores(std::mt19937& g) {
    std::vector<uint16_t> s = bf16s(g, size_t(kSlots) * kBucket, 3.0f);
    for (size_t i = 0; i < s.size(); ++i) {
        if (i % 37u == 3u) s[i] = s[i - 1u];
        if (i % kSlots > 900u) s[i] = 0xFF80u;
    }
    return s;
}

// FP4 key pages U8 [256, 17, 1, kBlocks] (64 rows a block): 16 lines of codes, any nibble, then one line of E8M0
// scale bytes kept to 2^-7 .. 2^3 so no key is infinite.
std::vector<uint8_t> fp4_keys(std::mt19937& g) {
    constexpr size_t kLine = 256u, kLines = 17u;
    std::vector<uint8_t> k(kLine * kLines * kBlocks);
    for (size_t i = 0; i < k.size(); ++i) {
        const bool scale_line = (i / kLine) % kLines == kLines - 1u;
        k[i] = scale_line ? uint8_t(120u + g() % 11u) : uint8_t(g() & 0xFFu);
    }
    return k;
}

tsim::Tensor score_keys(const Case& c, std::mt19937& g, simab::Bench& b) {
    using tsim::Dt;
    if (c.fp4 != 0u) return simab::ten(simab::add_vec(b, fp4_keys(g), false), Dt::U8, {256u, 17u, 1u, kBlocks});
    return simab::ten(simab::add_vec(b, bf16s(g, size_t(128u) * kBlock * kBlocks, 1.0f), false), Dt::BF16,
                      {128u, kBlock, 1u, kBlocks});
}

void build_score(const Case& c, uint32_t seed, simab::Bench& b) {
    using tsim::Dt;
    std::mt19937 g(977u + seed * 7919u + c.real + c.heads * 31u + c.use_cand);
    const std::vector<int32_t> pos = positions(c.real);
    std::vector<int32_t> bt(size_t(kBlocks) * kBucket);
    for (size_t i = 0; i < bt.size(); ++i) bt[i] = int32_t(((i % kBlocks) * 5u) % kBlocks);
    const int rq = simab::add_vec(b, bf16s(g, size_t(128u) * c.heads * kBucket, 1.0f), false);
    const int rw = simab::add_vec(b, bf16s(g, size_t(c.heads) * kBucket, 1.0f), false);
    const int rp = simab::add_vec(b, pos, false), rb = simab::add_vec(b, bt, false);
    const tsim::Tensor keys = score_keys(c, g, b);
    const int rc = simab::add_vec(b, candidates(pos), false);
    const int rs = simab::add_out(b, size_t(kSlots) * kBucket * 2u);
    b.launch.tensors = {simab::ten(rq, Dt::BF16, {128u, c.heads, kBucket}), simab::ten(rw, Dt::BF16, {c.heads, kBucket}),
                        simab::ten(rp, Dt::I32, {kBucket}), simab::ten(rb, Dt::I32, {kBlocks, kBucket}),
                        keys, simab::ten(rc, Dt::I32, {kMc, kBucket}),
                        simab::ten(rs, Dt::BF16, {kSlots, kBucket})};
    float w_scale = 0.0883883f;
    uint32_t ws = 0u;
    std::memcpy(&ws, &w_scale, 4u);
    b.launch.srfs = {kRatio, c.use_cand, ws};
}

void build_select(const Case& c, uint32_t seed, simab::Bench& b) {
    using tsim::Dt;
    std::mt19937 g(1499u + seed * 7919u + c.real + c.mode * 13u + c.use_cand);
    const std::vector<int32_t> pos = positions(c.real);
    const uint32_t bits_w = 64u * ((kSlots + 1023u) / 1024u), summ_w = 64u * ((kSlots + 16383u) / 16384u);
    const int rs = simab::add_vec(b, select_scores(g), false), rp = simab::add_vec(b, pos, false);
    const int rbits = simab::add_out(b, size_t(bits_w) * kBucket * 4u);
    const int rsumm = simab::add_out(b, size_t(summ_w) * kBucket * 4u);
    const int rmeta = simab::add_out(b, size_t(64u) * kBucket * 4u);
    b.launch.tensors = {simab::ten(rs, Dt::BF16, {kSlots, kBucket}), simab::ten(rp, Dt::I32, {kBucket}),
                        simab::ten(rbits, Dt::I32, {bits_w, kBucket}), simab::ten(rsumm, Dt::I32, {summ_w, kBucket}),
                        simab::ten(rmeta, Dt::I32, {64u, kBucket})};
    b.launch.srfs = {c.mode, kRatio, c.use_cand, c.topk, kMc};
}

// Runs every box of the space over `rows` rows (the engine's split, engine/include/banz/core/key_search/idx_real_rows.hpp); `drop_last`
// leaves out the last slot box of the rows holding the last real row (the control). Returns the busiest box's cycles.
uint64_t run_space(const tsim::Api& api, const std::vector<uint8_t>& text, const Case& c, uint32_t rows,
                   bool drop_last, simab::Bench& b) {
    const ir::Space sp = ir::space(c.kind, kSlots, rows);
    const uint32_t n0 = ir::ceil_div(sp.grid[0], sp.box[0]), n1 = ir::ceil_div(sp.grid[1], sp.box[1]);
    const uint32_t last_real_box = (c.real - 1u) / sp.box[1];
    uint64_t busiest = 0u;
    b.mem.text = &text;
    for (uint32_t i1 = 0; i1 < n1; ++i1) {
        for (uint32_t i0 = 0; i0 < n0; ++i0) {
            if (drop_last && i1 == last_real_box && i0 + 1u == n0) continue;
            const uint32_t o0 = i0 * sp.box[0], o1 = i1 * sp.box[1];
            const std::array<int, 5> off{int(o0), int(o1), 0, 0, 0};
            const std::array<int, 5> size{int(std::min(sp.box[0], sp.grid[0] - o0)),
                                          int(std::min(sp.box[1], sp.grid[1] - o1)), 1, 1, 1};
            busiest = std::max(busiest, tsim::run_box(api, b.mem, text, b.launch, off, size, nullptr));
        }
    }
    b.mem.text = nullptr;
    return busiest;
}

bool compare(const tsim::Api& api, const std::vector<uint8_t>& text, const Case& c, uint32_t seed, bool control) {
    simab::Bench a, b;
    (c.kind == 0u ? build_score : build_select)(c, seed, a);
    (c.kind == 0u ? build_score : build_select)(c, seed, b);
    const uint64_t ca = run_space(api, text, c, kBucket, false, a);
    const uint32_t grid = ir::launch_rows(kBucket, c.real, true);
    const uint64_t cb = run_space(api, text, c, grid, control, b);
    size_t at = 0;
    const size_t n = simab::diff_bytes(a, b, &at);
    const bool ok = n == 0u && simab::clean(a) && simab::clean(b) && simab::written_bytes(a) > 0u;
    std::printf("case %s seed %u rows %u of %u grid %u busiest box cycles bucket=%llu cut=%llu ratio=%.3f diff_bytes=%zu %s\n",
                c.name, seed, c.real, kBucket, grid, (unsigned long long)ca, (unsigned long long)cb,
                double(cb) / double(ca), n, ok ? "EQUAL" : "DIFF");
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 1) {
        for (const Case& c : kCases) std::printf("%s\n", c.name);
        return 0;
    }
    if (argc != 5 && argc != 6) {
        std::fprintf(stderr, "usage: test_idx_rows <libtpcsim.so> <kernel.o> <case> <seed> [control]\n");
        return 2;
    }
    const Case* c = nullptr;
    for (const Case& k : kCases) c = std::strcmp(k.name, argv[3]) == 0 ? &k : c;
    if (c == nullptr) {
        std::fprintf(stderr, "unknown case %s\n", argv[3]);
        return 2;
    }
    tsim::Api api;
    api.load(argv[1]);
    const auto text = tsim::elf_text(argv[2]);
    const bool control = argc == 6 && std::strcmp(argv[5], "control") == 0;
    return compare(api, text, *c, uint32_t(std::atoi(argv[4])), control) ? 0 : 1;
}
