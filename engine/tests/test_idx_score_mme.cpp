// SPDX-License-Identifier: Apache-2.0
// Decode indexer scoring on the matrix engine (banz/core/key_search/idx_score_mme.hpp, BANZ_DECODE_IDX_MME): the keys each row picks
// must equal today's decode search, which is restated here from the kernel sources, not from the module:
//   today:  banz_dsv41_idx_score_bf16.c per rank (lane tree dot: per lane q[2l] k[2l] + q[2l+1] k[2l+1], then pair sums
//           over lane bits 5 to 0; per 128 slot tile the prefix of valid slots; -inf to the tile end; rows skipped
//           when padding or when their tiles pass the scores), the sum over cards, banz_dsv41_idx_select_bf16.c and
//           banz_dsv41_idx_emit_i32.c (mode 0: top K = min(topk, C) by value, NaN above +inf, -0 equal to +0, the
//           lowest slot first on ties, emitted in slot order as positions; mode 1: candidate blocks by their max, the
//           last block pinned to +inf, kept when above -inf).
//   new:    the module's plan (row groups, key row, gathered keys, jobs), a key gather a 1024 key tile from the key
//           row's tables, the dot as the matrix engine would add it (a plain FP32 loop), the reduce (relu, bf16 weight,
//           ordered FP32 head sum, -inf from each row's valid count to its reach).
// Shapes from the spec: index heads, top-k, candidate blocks, compress ratios of the index layers; pool block rows
// 128 / ratio. Six layouts (TP1, TP2, TP4, TP8, EP4, EP8: the index heads split over all cards), 1 to 6 real rows in
// a 6 row launch (padding rows -1), lengths across every pool block edge up to 131,072 tokens (TP1, both ratios,
// dense and candidate layers) and the tile, trim and key tile edges on every layout. Keys come from a dictionary of
// 512 FP4 (E8M0 per 32) vectors, so every key repeats and scores tie at the K-th pick. Controls: a plan that puts
// rows with other keys in one group, and a mask at the reach instead of the valid count, must both be caught; on
// wide scale spreads the lane tree and a plain loop must differ somewhere and idx_dot_order_free must flag every
// such dot.
// Usage: test_idx_score_mme REPO (the spec is REPO/models/deepseek_v4_1_flash_1214.json).
#include "banz/core/key_search/idx_score_mme.hpp"
#include "banz/layer_graph.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

int g_checks   = 0;
int g_failures = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

constexpr uint16_t kNegInf = 0xFF80u;
constexpr uint16_t kUntouched = 0x7FC1u;  // a NaN no kernel writes
constexpr uint32_t kDim = 128u, kDict = 512u, kLaunchRows = 6u;

float bf(uint16_t b) {
    const uint32_t u = uint32_t(b) << 16u;
    float          f = 0.0f;
    std::memcpy(&f, &u, 4u);
    return f;
}

uint16_t to_bf(float x) {
    uint32_t u = 0u;
    std::memcpy(&u, &x, 4u);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return uint16_t((u | 0x00400000u) >> 16u);
    return uint16_t((u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u);
}

float bf_round(float x) { return bf(to_bf(x)); }

// ---- dots: the TPC lane tree, a plain loop (matrix engine), and two other orders for the order test ----

float dot_lane_tree(const uint16_t* q, const uint16_t* k) {
    float v[64];
    for (uint32_t l = 0u; l < 64u; ++l) v[l] = std::fma(bf(q[2u * l + 1u]), bf(k[2u * l + 1u]), bf(q[2u * l]) * bf(k[2u * l]));
    for (uint32_t stride = 32u; stride >= 1u; stride >>= 1u) {
        for (uint32_t l = 0u; l < stride; ++l) v[l] = v[l] + v[l + stride];
    }
    return v[0];
}

float dot_plain(const uint16_t* q, const uint16_t* k) {
    float acc = 0.0f;
    for (uint32_t d = 0u; d < kDim; ++d) acc += bf(q[d]) * bf(k[d]);
    return acc;
}

float dot_reverse(const uint16_t* q, const uint16_t* k) {
    float acc = 0.0f;
    for (uint32_t d = kDim; d-- > 0u;) acc += bf(q[d]) * bf(k[d]);
    return acc;
}

float dot_blocks32(const uint16_t* q, const uint16_t* k) {
    float part[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t d = 0u; d < kDim; ++d) part[d / 32u] += bf(q[d]) * bf(k[d]);
    return (part[3] + part[1]) + (part[2] + part[0]);
}

// ---- data: FP4 E2M1 values times one power of two a 32 value block ----

uint16_t fp4_value(std::mt19937& g, int e) {
    static constexpr float kE2M1[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float v = kE2M1[g() % 8u] * std::ldexp(1.0f, e);
    return to_bf((g() & 1u) != 0u ? -v : v);
}

// One FP4 vector whose four block exponents lie in [base - spread, base + spread].
void fp4_vector(std::mt19937& g, uint16_t* out, int base, int spread) {
    for (uint32_t b = 0u; b < 4u; ++b) {
        const int e = base + int(g() % uint32_t(2 * spread + 1)) - spread;
        for (uint32_t d = 0u; d < 32u; ++d) out[32u * b + d] = fp4_value(g, e);
    }
}

void test_switch() {
    check(!banz::idx_score_mme_on(nullptr) && !banz::idx_score_mme_on("") && !banz::idx_score_mme_on("0") &&
              !banz::idx_score_mme_on("true") && banz::idx_score_mme_on("1"),
          "switch: only the value 1 turns it on");
    check(banz::idx_score_mme_min_slots(nullptr) == 4096u && banz::idx_score_mme_min_slots("8192") == 8192u &&
              banz::idx_score_mme_min_slots("100") == 4096u && banz::idx_score_mme_min_slots("4100") == 4096u &&
              banz::idx_score_mme_min_slots("x") == 4096u,
          "min slots: a multiple of 128 or the default 4096");
    check(banz::idx_score_mme_max_rows(nullptr) == 0u && banz::idx_score_mme_max_rows("") == 0u &&
              banz::idx_score_mme_max_rows("0") == 0u && banz::idx_score_mme_max_rows("x") == 0u &&
              banz::idx_score_mme_max_rows("12x") == 0u && banz::idx_score_mme_max_rows("-3") == 0u &&
              banz::idx_score_mme_max_rows("12") == 12u && banz::idx_score_mme_max_rows("1") == 1u &&
              banz::idx_score_mme_max_rows("4096") == 4096u && banz::idx_score_mme_max_rows("4097") == 0u,
          "max rows: 1 to 4096 rows, anything else no limit (0)");
    check(banz::idx_score_mme_rows_allowed(96u, 0u) && banz::idx_score_mme_rows_allowed(12u, 12u) &&
              !banz::idx_score_mme_rows_allowed(13u, 12u) && !banz::idx_score_mme_rows_allowed(24u, 12u) &&
              banz::idx_score_mme_rows_allowed(1u, 1u),
          "max rows: a step of more rows than the limit keeps the TPC score; 0 never limits");
}

// A 128 vector of one value in every dim.
std::vector<uint16_t> flat(float v) { return std::vector<uint16_t>(kDim, to_bf(v)); }

// The rule holds only where FP32 holds every partial sum as a normal number: products below 2^-126 (underflow, or a
// flush to zero), a subnormal BF16 input (the engines may flush it) and sums at or past 2^128 are not order free.
void test_order_rule_ranges() {
    const auto one = flat(1.0f), tiny = flat(std::ldexp(1.0f, -70)), small = flat(std::ldexp(1.0f, -60));
    const auto big = flat(std::ldexp(1.0f, 60)), sub = flat(bf(0x0040u));
    check(banz::idx_dot_order_free(one.data(), one.data()), "order rule: 128 ones are order free");
    check(banz::idx_dot_order_free(small.data(), small.data()), "order rule: products of 2^-120 are order free");
    check(!banz::idx_dot_order_free(tiny.data(), tiny.data()), "order rule: products of 2^-140 underflow, not free");
    check(!banz::idx_dot_order_free(sub.data(), one.data()), "order rule: a subnormal BF16 input is not order free");
    check(!banz::idx_dot_order_free(big.data(), big.data()), "order rule: a sum past 2^128 is not order free");
    check(banz::idx_dot_order_free(big.data(), one.data()), "order rule: a sum of 2^67 is order free");
}

// Order rule: on realistic spreads every dot is order free and all four orders agree; on wide spreads some dots
// differ between orders and the rule flags every one of them (never order free where orders differ).
void test_order_rule() {
    std::mt19937 g(0xD0C5u);
    uint16_t     q[kDim], k[kDim];
    uint32_t     free_n = 0u, differ = 0u, unsound = 0u;
    for (uint32_t i = 0u; i < 200000u; ++i) {
        const int spread = i < 100000u ? 2 : 12;
        fp4_vector(g, q, -2, spread);
        fp4_vector(g, k, 0, spread);
        const float a = dot_lane_tree(q, k), b = dot_plain(q, k), c = dot_reverse(q, k), d = dot_blocks32(q, k);
        const bool  same = to_bf(a) == to_bf(b) && std::memcmp(&a, &b, 4u) == 0 && std::memcmp(&a, &c, 4u) == 0 &&
                          std::memcmp(&a, &d, 4u) == 0;
        const bool  of = banz::idx_dot_order_free(q, k);
        free_n += of ? 1u : 0u;
        differ += same ? 0u : 1u;
        unsound += (of && !same) ? 1u : 0u;
        if (i == 99999u) check(free_n == 100000u && differ == 0u, "order rule: spread 2 dots all order free, all orders equal");
    }
    std::printf("order rule: %u of 200000 order free, %u differ between orders, %u unsound\n", free_n, differ, unsound);
    check(differ > 0u, "order rule control: wide spreads make the lane tree and a plain loop differ somewhere");
    check(unsound == 0u, "order rule: never order free where two orders differ");
    const uint16_t nan[kDim] = {0x7FC0u};
    check(!banz::idx_dot_order_free(nan, k), "order rule: NaN input is not order free");
    test_order_rule_ranges();
}

// ---- the spec ----

struct Shapes {
    uint32_t heads = 0u, topk = 0u, mc = 0u, ratio_lo = 0u, ratio_hi = 0u;
};

Shapes load_shapes(const std::string& repo) {
    ge::ModelGraphSpec s{};
    std::string        err;
    Shapes             sh;
    if (!ge::ModelGraphSpec::load_file(repo + "/models/deepseek_v4_1_flash_1214.json", s, &err)) {
        check(false, "spec loads: " + err);
        return sh;
    }
    sh.heads = s.attention.sparse_indexer.num_heads;
    sh.topk  = s.attention.sparse_indexer.topk_tokens;
    sh.mc    = s.attention.sparse_indexer.candidate_topk_blocks;
    for (uint32_t L = 0u; L < s.num_hidden_layers; ++L) {
        if (!s.is_index_source_layer(L)) continue;
        const uint32_t r = s.compress_ratio(L);
        sh.ratio_lo      = sh.ratio_lo == 0u ? r : std::min(sh.ratio_lo, r);
        sh.ratio_hi      = std::max(sh.ratio_hi, r);
    }
    check(sh.heads > 0u && sh.topk > 0u && sh.mc > 0u && sh.ratio_lo >= 1u && sh.ratio_hi > sh.ratio_lo,
          "spec gives index heads, top-k, candidate blocks and two compress ratios of the index layers");
    return sh;
}

// ---- one layout's data: q and w per card, row and head; scores of each (card, row, key) both ways ----

struct Layout {
    const char* name;
    uint32_t    world;
};

struct Data {
    uint32_t              world = 0u, heads = 0u;  // heads of one card
    std::vector<uint16_t> keys;                    // [kDict, 128]
    std::vector<uint16_t> tpc;                     // [world, rows, kDict] score of one card
    std::vector<uint16_t> mme;
};

// Score of one card for row r and key k given its heads' dots: bf16(dot), relu, times bf16(w * w_scale), bf16,
// FP32 sum in head order from +0, bf16.
uint16_t head_sum(const std::vector<float>& dots, const std::vector<float>& weff) {
    float acc = 0.0f;
    for (size_t h = 0u; h < dots.size(); ++h) acc += bf_round(std::max(bf_round(dots[h]), 0.0f) * weff[h]);
    return to_bf(acc);
}

Data make_data(const Shapes& sh, uint32_t world, uint32_t seed) {
    std::mt19937 g(seed);
    Data         d;
    d.world = world;
    d.heads = sh.heads / world;
    d.keys.resize(size_t(kDict) * kDim);
    for (uint32_t k = 0u; k < kDict; ++k) fp4_vector(g, &d.keys[size_t(k) * kDim], 0, 2);
    std::memcpy(&d.keys[size_t(kDict - 1u) * kDim], &d.keys[0], kDim * 2u);  // one exact duplicate key
    d.tpc.assign(size_t(world) * kLaunchRows * kDict, 0u);
    d.mme = d.tpc;
    const float w_scale = 1.0f / std::sqrt(float(sh.heads)) / std::sqrt(float(kDim));
    uint32_t    not_free = 0u;
    std::vector<uint16_t> q(size_t(d.heads) * kDim);
    for (uint32_t c = 0u; c < world; ++c) {
        for (uint32_t r = 0u; r < kLaunchRows; ++r) {
            std::vector<float> weff(d.heads), dt(d.heads), dm(d.heads);
            for (uint32_t h = 0u; h < d.heads; ++h) {
                fp4_vector(g, &q[size_t(h) * kDim], -2, 2);
                weff[h] = bf_round(bf(to_bf(float(int(g() % 401u) - 100) / 100.0f)) * w_scale);
            }
            for (uint32_t k = 0u; k < kDict; ++k) {
                for (uint32_t h = 0u; h < d.heads; ++h) {
                    const uint16_t* qp = &q[size_t(h) * kDim];
                    const uint16_t* kp = &d.keys[size_t(k) * kDim];
                    dt[h]              = dot_lane_tree(qp, kp);
                    dm[h]              = dot_plain(qp, kp);
                    not_free += banz::idx_dot_order_free(qp, kp) ? 0u : 1u;
                }
                d.tpc[(size_t(c) * kLaunchRows + r) * kDict + k] = head_sum(dt, weff);
                d.mme[(size_t(c) * kLaunchRows + r) * kDict + k] = head_sum(dm, weff);
            }
        }
    }
    check(not_free == 0u, "data of " + std::to_string(world) + " cards: every (head, key) dot order free (" +
                              std::to_string(not_free) + " not)");
    return d;
}

// ---- one case: a launch of 6 rows, a pool of shuffled blocks whose rows hold dictionary keys ----

struct Case {
    banz::IdxMmeLaunch    l;
    std::vector<uint16_t> pool_kid;  // key id of every pool row
    uint32_t              topk = 0u, mc = 0u;
    bool                  mode1 = false;  // candidate source layer: select candidate blocks
};

// Slots of the launch as the decode hook trims them: the reach of the largest position, 128 doubled up to 2048, else
// rounded up to 512, at most the compiled slots.
uint32_t hook_slots(int32_t max_pos, uint32_t ratio, bool use_cand, uint32_t mc, uint32_t full) {
    const uint32_t c = max_pos < 0 ? 0u : uint32_t(max_pos + 1) / ratio, nb = (c + 7u) / 8u;
    const uint32_t need = use_cand ? 8u * std::min(nb, mc) : c;
    uint32_t       s    = 128u;
    if (need <= 2048u) {
        while (s < need && s < full) s <<= 1u;
    } else {
        s = (need + 511u) / 512u * 512u;
    }
    return std::min(s, full);
}

// Ascending candidate blocks of one row below ceil(C / 8): at most mc, the last block always kept, -1 after.
void cand_row(std::mt19937& g, uint32_t c, uint32_t mc, int32_t* out) {
    const uint32_t       nb = (c + 7u) / 8u, keep = std::min(nb, mc);
    std::vector<int32_t> all(nb);
    std::iota(all.begin(), all.end(), 0);
    if (keep < nb) {
        std::shuffle(all.begin(), all.end() - 1, g);
        std::swap(all[keep - 1u], all[nb - 1u]);
    }
    std::sort(all.begin(), all.begin() + keep);
    for (uint32_t i = 0u; i < mc; ++i) out[i] = i < keep ? all[i] : -1;
}

struct CaseSpec {
    uint32_t ratio = 1u, real_rows = 6u, mc = 0u, topk = 0u, world = 1u, heads = 0u;
    int64_t  first_pos = 0;
    bool     use_cand = false, shared_cand = false, mode1 = false;
};

Case make_case(const CaseSpec& cs, uint32_t seed) {
    std::mt19937 g(seed);
    Case         k;
    banz::IdxMmeLaunch& l = k.l;
    l.world = cs.world;
    l.index_heads = cs.heads;
    l.ratio = cs.ratio;
    l.block_rows = ge::kDsv41KvBlockTokens / cs.ratio;
    l.use_cand = cs.use_cand;
    l.cand_blocks = cs.use_cand ? cs.mc : 0u;
    l.positions.assign(kLaunchRows, -1);
    for (uint32_t r = 0u; r < cs.real_rows; ++r) l.positions[r] = int32_t(std::max<int64_t>(0, cs.first_pos + r));
    const int32_t max_pos = *std::max_element(l.positions.begin(), l.positions.end());
    l.slots = hook_slots(max_pos, cs.ratio, cs.use_cand, cs.mc, 131072u);
    const uint32_t cmax = uint32_t(max_pos + 1) / cs.ratio;
    l.table_width = (cmax + l.block_rows - 1u) / l.block_rows + 1u;
    std::vector<int32_t> perm(l.table_width);
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), g);
    l.block_tables.resize(size_t(kLaunchRows) * l.table_width);
    for (uint32_t r = 0u; r < kLaunchRows; ++r) std::copy(perm.begin(), perm.end(), l.block_tables.begin() + size_t(r) * l.table_width);
    k.pool_kid.resize(size_t(l.table_width) * l.block_rows);
    for (auto& v : k.pool_kid) v = uint16_t(g() % kDict);
    if (cs.use_cand) {
        l.cand.assign(size_t(kLaunchRows) * cs.mc, -1);
        for (uint32_t r = 0u; r < kLaunchRows; ++r) {
            const uint32_t src = cs.shared_cand ? cs.real_rows - 1u : r;
            if (l.positions[r] >= 0) cand_row(g, idx_row_compressed(l, src), cs.mc, &l.cand[size_t(r) * cs.mc]);
        }
        if (cs.shared_cand) {
            for (uint32_t r = 0u; r < kLaunchRows; ++r) std::copy_n(&l.cand[size_t(cs.real_rows - 1u) * cs.mc], cs.mc, &l.cand[size_t(r) * cs.mc]);
        }
    }
    k.topk = cs.topk;
    k.mc = cs.mc;
    k.mode1 = cs.mode1;
    return k;
}

// ---- today's decode scores of one card, restated from banz_dsv41_idx_score_bf16.c ----

void tpc_scores(const Case& k, const Data& d, uint32_t card, std::vector<uint16_t>& out) {
    const banz::IdxMmeLaunch& l = k.l;
    out.assign(size_t(kLaunchRows) * l.slots, kUntouched);
    const uint32_t st = l.slots / 128u, mb = l.table_width, bsz = l.block_rows;
    for (uint32_t r = 0u; r < kLaunchRows; ++r) {
        const int32_t pos = l.positions[r];
        const int64_t C = pos < 0 ? 0 : (pos + 1) / int64_t(l.ratio), nb = (C + 7) / 8;
        const int64_t need = ((l.use_cand ? 8 * std::min<int64_t>(nb, l.cand_blocks) : C) + 127) / 128;
        if (pos < 0 || need > st) continue;
        for (int64_t t = 0; t < need; ++t) {
            int64_t blk[16], row[16], nv = 0;
            for (int64_t gi = 0; gi < 16; ++gi) {
                int64_t ci = 128 * t + 8 * gi;
                if (l.use_cand) {
                    const int32_t cb = l.cand[size_t(r) * l.cand_blocks + size_t(16 * t + gi)];
                    ci               = cb < 0 ? -1 : 8 * int64_t(cb);
                }
                const bool ok = ci >= 0 && ci < C && ci / bsz < mb;
                blk[gi] = ok ? l.block_tables[size_t(r) * mb + size_t(ci / bsz)] : 0;
                row[gi] = ok ? ci % bsz : 0;
                nv += ok ? std::min<int64_t>(C - ci, 8) : 0;
            }
            for (int64_t s = 0; s < 128; ++s) {
                const size_t o = size_t(r) * l.slots + size_t(128 * t + s);
                const size_t pr = size_t(blk[s / 8] * bsz + row[s / 8] + s % 8);
                out[o] = s < nv ? d.tpc[(size_t(card) * kLaunchRows + r) * kDict + k.pool_kid[pr]] : kNegInf;
            }
        }
    }
}

// ---- the new path of one card: the module's plan, a key tile gather from the key row, matrix dots, reduce ----

enum class Plant { kNone, kOneGroup, kMaskAtReach };

void mme_group(const Case& k, const Data& d, uint32_t card, const banz::IdxMmeGroup& gr, Plant plant,
               std::vector<uint16_t>& out) {
    const banz::IdxMmeLaunch& l = k.l;
    std::vector<int64_t>      tile(banz::kIdxMmeKeyTile);
    for (uint32_t j = 0u; j < std::max(gr.jobs, 1u); ++j) {
        const uint32_t s0 = j * banz::kIdxMmeKeyTile;
        for (uint32_t i = 0u; i < banz::kIdxMmeKeyTile; ++i) tile[i] = s0 + i < gr.keys ? banz::idx_slot_pool_row(l, gr.key_row, s0 + i) : -1;
        for (const uint32_t r : gr.rows) {
            const uint32_t reach = banz::idx_row_reach(l, r);
            const uint32_t valid = plant == Plant::kMaskAtReach ? reach : banz::idx_row_valid(l, r);
            for (uint32_t i = 0u; i < banz::kIdxMmeKeyTile && s0 + i < reach; ++i) {
                const bool    live = s0 + i < valid && tile[i] >= 0;
                const size_t  o    = size_t(r) * l.slots + s0 + i;
                out[o] = live ? d.mme[(size_t(card) * kLaunchRows + r) * kDict + k.pool_kid[size_t(tile[i])]] : kNegInf;
            }
        }
    }
    for (const uint32_t r : gr.rows) {  // the -inf fill of key tiles past the group's keys
        for (uint32_t s = std::max(gr.jobs, 1u) * banz::kIdxMmeKeyTile; s < banz::idx_row_reach(l, r); ++s) out[size_t(r) * l.slots + s] = kNegInf;
    }
}

bool mme_scores(const Case& k, const Data& d, uint32_t card, Plant plant, std::vector<uint16_t>& out,
                banz::IdxMmePlan* plan_out) {
    banz::IdxMmePlan p = banz::plan_idx_score_mme(k.l, true, 128u);
    if (plan_out != nullptr) *plan_out = p;
    if (!p.ready) return false;
    if (plant == Plant::kOneGroup) {
        for (size_t i = 1u; i < p.groups.size(); ++i) {
            p.groups[0].rows.insert(p.groups[0].rows.end(), p.groups[i].rows.begin(), p.groups[i].rows.end());
        }
        p.groups.resize(1u);
    }
    out.assign(size_t(kLaunchRows) * k.l.slots, kUntouched);
    for (const banz::IdxMmeGroup& gr : p.groups) mme_group(k, d, card, gr, plant, out);
    return true;
}

// ---- the sum over cards, the select and the emit ----

std::vector<uint16_t> card_sum(const std::vector<std::vector<uint16_t>>& per_card) {
    std::vector<uint16_t> out(per_card[0].size());
    for (size_t i = 0u; i < out.size(); ++i) {
        float acc = 0.0f;
        for (const auto& c : per_card) acc += bf(c[i]);
        out[i] = per_card[0][i] == kUntouched ? kUntouched : to_bf(acc);
    }
    return out;
}

// Order of one BF16 value for the top-k: NaN above +inf, -0 equal to +0.
int32_t order_key(uint16_t b) {
    if ((b & 0x7FFFu) > 0x7F80u) return INT32_MAX;
    if ((b & 0x7FFFu) == 0u) return 0;
    return (b & 0x8000u) != 0u ? -int32_t(b & 0x7FFFu) : int32_t(b);
}

// Mode 0: the row's positions of the top K slots below its reach, in slot order (-1 at or past C).
std::vector<int64_t> pick_tokens(const banz::IdxMmeLaunch& l, uint32_t r, const uint16_t* sc, uint32_t topk) {
    const uint32_t n = banz::idx_row_reach(l, r), c = banz::idx_row_compressed(l, r), kk = std::min(topk, c);
    std::vector<uint32_t> idx(n);
    std::iota(idx.begin(), idx.end(), 0u);
    auto before = [sc](uint32_t a, uint32_t b) {
        const int32_t ka = order_key(sc[a]), kb = order_key(sc[b]);
        return ka != kb ? ka > kb : a < b;
    };
    std::nth_element(idx.begin(), idx.begin() + std::min<size_t>(kk, n), idx.end(), before);
    idx.resize(std::min<size_t>(kk, n));
    std::sort(idx.begin(), idx.end());
    std::vector<int64_t> out;
    for (const uint32_t s : idx) out.push_back(banz::idx_slot_row(l, r, s));
    return out;
}

// Mode 1: the kept candidate blocks, ascending.
std::vector<int64_t> pick_blocks(const banz::IdxMmeLaunch& l, uint32_t r, const uint16_t* sc, uint32_t mc) {
    const uint32_t c = banz::idx_row_compressed(l, r), nb = (c + 7u) / 8u;
    std::vector<int32_t> val(nb);
    for (uint32_t j = 0u; j < nb; ++j) {
        int32_t v = order_key(kNegInf);
        for (uint32_t s = 8u * j; s < std::min(8u * j + 8u, c); ++s) v = std::max(v, order_key(sc[s]));
        val[j] = j + 1u == nb ? order_key(0x7F80u) : v;
    }
    std::vector<uint32_t> idx(nb);
    std::iota(idx.begin(), idx.end(), 0u);
    auto before = [&val](uint32_t a, uint32_t b) { return val[a] != val[b] ? val[a] > val[b] : a < b; };
    const size_t kk = std::min<size_t>(mc, nb);
    std::nth_element(idx.begin(), idx.begin() + kk, idx.end(), before);
    idx.resize(kk);
    std::sort(idx.begin(), idx.end());
    std::vector<int64_t> out;
    for (const uint32_t j : idx) {
        if (val[j] > order_key(kNegInf)) out.push_back(j);
    }
    return out;
}

// ---- one case on one layout: scores per card on the read slots, then the picks of every row ----

struct Tally {
    uint64_t cases = 0u, rows = 0u, score_diffs = 0u, pick_diffs = 0u, tie_rows = 0u, refused = 0u, empty = 0u;
};

// Rows whose K-th pick ties with a slot left out (the lowest slot first rule decides).
bool tie_at_cut(const banz::IdxMmeLaunch& l, uint32_t r, const uint16_t* sc, uint32_t topk) {
    const uint32_t n = banz::idx_row_reach(l, r), kk = std::min(topk, banz::idx_row_compressed(l, r));
    if (kk == 0u || kk >= n) return false;
    std::vector<int32_t> keys(n);
    for (uint32_t s = 0u; s < n; ++s) keys[s] = order_key(sc[s]);
    std::nth_element(keys.begin(), keys.begin() + (kk - 1u), keys.end(), std::greater<int32_t>());
    const int32_t t = keys[kk - 1u];
    return std::count(keys.begin(), keys.end(), t) > std::count(keys.begin(), keys.begin() + kk, t);
}

// A launch with no scored row (every row padding or under one compressed row) is refused and keeps the TPC kernel,
// which writes nothing either: counted apart, not as a refusal.
bool none_scored(const banz::IdxMmeLaunch& l) {
    for (uint32_t r = 0u; r < kLaunchRows; ++r) {
        if (banz::idx_row_scored(l, r)) return false;
    }
    return true;
}

void run_case(const Case& k, const Data& d, Plant plant, Tally& ty) {
    std::vector<std::vector<uint16_t>> a(d.world), b(d.world);
    for (uint32_t c = 0u; c < d.world; ++c) {
        tpc_scores(k, d, c, a[c]);
        if (!mme_scores(k, d, c, plant, b[c], nullptr)) {
            const bool empty = none_scored(k.l) && std::count(a[c].begin(), a[c].end(), kUntouched) == long(a[c].size());
            ty.empty += empty ? 1u : 0u;
            ty.refused += empty ? 0u : 1u;
            return;
        }
    }
    ++ty.cases;
    const std::vector<uint16_t> sa = card_sum(a), sb = card_sum(b);
    for (uint32_t r = 0u; r < kLaunchRows; ++r) {
        const bool scored = banz::idx_row_scored(k.l, r);
        const uint32_t n = scored ? banz::idx_row_reach(k.l, r) : 0u;
        const uint16_t* ra = &sa[size_t(r) * k.l.slots];
        const uint16_t* rb = &sb[size_t(r) * k.l.slots];
        if (!scored) {
            ty.score_diffs += (ra[0] != kUntouched || rb[0] != kUntouched) ? 1u : 0u;
            continue;
        }
        ++ty.rows;
        ty.score_diffs += std::memcmp(ra, rb, size_t(n) * 2u) == 0 ? 0u : 1u;
        const bool same = k.mode1 ? pick_blocks(k.l, r, ra, k.mc) == pick_blocks(k.l, r, rb, k.mc)
                                  : pick_tokens(k.l, r, ra, k.topk) == pick_tokens(k.l, r, rb, k.topk);
        ty.pick_diffs += same ? 0u : 1u;
        ty.tie_rows += (!k.mode1 && tie_at_cut(k.l, r, ra, k.topk)) ? 1u : 0u;
    }
}

// ---- the plan on the six layouts ----

// The index heads split over every card in all six layouts (the spec's attention sharding); EP only moves experts.
const Layout kLayouts[] = {{"TP1", 1u}, {"TP2", 2u}, {"TP4", 4u}, {"TP8", 8u}, {"EP4", 4u}, {"EP8", 8u}};

void test_plan(const Shapes& sh) {
    for (const Layout& lay : kLayouts) {
        for (uint32_t rows = 1u; rows <= kLaunchRows; ++rows) {
            CaseSpec cs;
            cs.ratio = sh.ratio_lo;
            cs.real_rows = rows;
            cs.world = lay.world;
            cs.heads = sh.heads;
            cs.first_pos = 40000;
            const Case             k = make_case(cs, 7u + rows);
            const banz::IdxMmePlan p = banz::plan_idx_score_mme(k.l, true, 4096u);
            const uint32_t         keys = banz::idx_row_valid(k.l, rows - 1u);
            check(p.ready && p.heads == sh.heads / lay.world && p.groups.size() == 1u &&
                      p.groups[0].rows.size() == rows && p.groups[0].key_row == rows - 1u &&
                      p.jobs == (keys + 1023u) / 1024u,
                  std::string(lay.name) + " " + std::to_string(rows) + " rows of one chat: one group, M = rows x " +
                      std::to_string(sh.heads / lay.world) + " heads, jobs to the key row's keys");
            check(!banz::plan_idx_score_mme(k.l, false, 4096u).ready, std::string(lay.name) + ": switch off refuses");
        }
    }
    CaseSpec cs;
    cs.ratio = sh.ratio_lo;
    cs.world = 4u;
    cs.heads = sh.heads;
    cs.first_pos = 1000;
    Case k = make_case(cs, 3u);
    check(banz::plan_idx_score_mme(k.l, true, 4096u).why.find("slots") == 0u, "slots below the minimum refuse");
    cs.first_pos = 40000;
    k = make_case(cs, 4u);
    k.l.positions[5] = -1;
    for (uint32_t i = 0u; i < k.l.table_width; ++i) k.l.block_tables[size_t(4) * k.l.table_width + i] = int32_t(i);
    const banz::IdxMmePlan two = banz::plan_idx_score_mme(k.l, true, 4096u);
    check(two.ready && two.groups.size() == 2u && two.groups[0].rows == std::vector<uint32_t>{4u} &&
              two.groups[1].rows == (std::vector<uint32_t>{3u, 2u, 1u, 0u}),
          "a row of another chat (other table) gets its own group, padding rows none");
    k.l.positions[3] = 200000;
    check(!banz::idx_row_scored(k.l, 3u), "a row whose tiles pass the scores is not scored (TPC skips it too)");
    k.l.index_heads = 30u;
    check(!banz::plan_idx_score_mme(k.l, true, 4096u).ready, "heads not split evenly refuse");
}

// ---- lengths ----

struct Sweep {
    const Shapes* sh;
    const Data*   d;
    Tally         ty;
};

void run_spec(Sweep& sw, CaseSpec cs, uint32_t seed) {
    cs.world = sw.d->world;
    cs.heads = sw.sh->heads;
    cs.topk = sw.sh->topk;
    cs.mc = sw.sh->mc;
    run_case(make_case(cs, seed), *sw.d, Plant::kNone, sw.ty);
}

// Every pool block edge up to 131,072 tokens: rows straddle the edge, 1 to 6 real rows in turn.
void sweep_block_edges(Sweep& sw, uint32_t ratio, bool use_cand, uint32_t stride) {
    const uint32_t block = ge::kDsv41KvBlockTokens / ratio, edges = 131072u / ratio / block;
    for (uint32_t e = 1u; e <= edges; e += stride) {
        CaseSpec cs;
        cs.ratio = ratio;
        cs.real_rows = 1u + e % kLaunchRows;
        cs.first_pos = int64_t(e) * block * ratio - 1 - int64_t(cs.real_rows / 2u) * ratio;
        cs.use_cand = use_cand;
        cs.shared_cand = use_cand && (e % 2u == 0u);
        cs.mode1 = !use_cand && ratio == sw.sh->ratio_lo && (e % 2u == 1u);  // the candidate source layer's select
        run_spec(sw, cs, 1000u + e);
    }
}

// Tile, trim and key tile edges (and the largest lengths) on one layout.
void sweep_named_edges(Sweep& sw) {
    const uint32_t cs_list[] = {1u, 7u, 8u, 9u, 127u, 128u, 129u, 1023u, 1024u, 1025u, 2047u, 2048u, 2049u, 2560u,
                                4095u, 4096u, 4097u, 16383u, 16384u, 16385u, 65535u, 65536u};
    for (const uint32_t ratio : {sw.sh->ratio_lo, sw.sh->ratio_hi}) {
        for (const uint32_t c : cs_list) {
            for (const bool cand : {false, true}) {
                if (cand && ratio != sw.sh->ratio_lo) continue;  // candidate layers keep every row (ratio 1)
                CaseSpec cs;
                cs.ratio = ratio;
                cs.real_rows = 1u + c % kLaunchRows;
                cs.first_pos = int64_t(c) * ratio - 1 - int64_t(cs.real_rows / 2u) * ratio;
                cs.use_cand = cand;
                run_spec(sw, cs, c * 3u + ratio + (cand ? 1u : 0u));
            }
        }
    }
    CaseSpec top;
    top.ratio = sw.sh->ratio_lo;
    top.real_rows = kLaunchRows;
    top.first_pos = 131071 - int64_t(kLaunchRows) + 1;
    run_spec(sw, top, 99u);
    top.mode1 = true;
    run_spec(sw, top, 98u);
}

void report(const std::string& what, const Tally& t, bool need_ties) {
    std::printf("%s: cases %llu (and %llu with no row scored), rows %llu, refused %llu, score diffs %llu, pick diffs "
                "%llu, rows tied at the cut %llu\n",
                what.c_str(), (unsigned long long)t.cases, (unsigned long long)t.empty, (unsigned long long)t.rows,
                (unsigned long long)t.refused,
                (unsigned long long)t.score_diffs, (unsigned long long)t.pick_diffs, (unsigned long long)t.tie_rows);
    check(t.cases > 0u && t.refused == 0u && t.score_diffs == 0u && t.pick_diffs == 0u,
          what + ": scores byte equal on every read slot and the same picks on every row");
    if (need_ties) check(t.tie_rows > 0u, what + ": ties at the K-th pick were exercised");
}

void test_lengths(const Shapes& sh) {
    for (const Layout& lay : kLayouts) {
        const Data d = make_data(sh, lay.world, 0x1DC0u + lay.world * 7u + (lay.name[0] == 'E' ? 1u : 0u));
        Sweep      sw{&sh, &d, {}};
        sweep_named_edges(sw);
        report(std::string(lay.name) + " named edges", sw.ty, true);
        if (lay.world != 1u) continue;
        Sweep all{&sh, &d, {}};
        sweep_block_edges(all, sh.ratio_hi, false, 1u);
        sweep_block_edges(all, sh.ratio_lo, false, 1u);
        sweep_block_edges(all, sh.ratio_lo, true, 1u);
        report("TP1 every pool block edge to 131072 tokens", all.ty, true);
    }
}

// ---- controls: the checks catch a wrong plan and a wrong mask ----

void test_controls(const Shapes& sh) {
    const Data d = make_data(sh, 4u, 0xC0DEu);
    for (const Plant plant : {Plant::kOneGroup, Plant::kMaskAtReach}) {
        Tally ty;
        for (uint32_t i = 0u; i < 24u; ++i) {
            CaseSpec cs;
            cs.ratio = sh.ratio_lo;
            cs.world = 4u;
            cs.heads = sh.heads;
            cs.topk = sh.topk;
            cs.mc = sh.mc;
            cs.use_cand = true;
            cs.first_pos = 9001 + int64_t(i) * 777;
            run_case(make_case(cs, 500u + i), d, plant, ty);
        }
        std::printf("control %s: %llu rows, score diffs %llu, pick diffs %llu\n",
                    plant == Plant::kOneGroup ? "one group" : "mask at reach", (unsigned long long)ty.rows,
                    (unsigned long long)ty.score_diffs, (unsigned long long)ty.pick_diffs);
        check(ty.score_diffs > 0u && ty.pick_diffs > 0u,
              std::string("control ") + (plant == Plant::kOneGroup ? "one group" : "mask at reach") +
                  " is caught (score diffs " + std::to_string(ty.score_diffs) + ", pick diffs " +
                  std::to_string(ty.pick_diffs) + ")");
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: test_idx_score_mme REPO\n");
        return 2;
    }
    test_switch();
    test_order_rule();
    const Shapes sh = load_shapes(argv[1]);
    if (g_failures == 0) {
        test_plan(sh);
        test_lengths(sh);
        test_controls(sh);
    }
    std::printf("test_idx_score_mme: %d checks, %d failed\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
