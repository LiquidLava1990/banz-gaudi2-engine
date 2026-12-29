// SPDX-License-Identifier: Apache-2.0
// Records of decode indexer scoring on the matrix engine (banz/core/key_search/idx_score_mme_jobs.hpp): launches of 1 to 48 rows,
// played on the host record by record (the gather as banz_dsv41_idx_k_gather_bf16.c reads keys, the matrix dots, the
// reduce and fill as banz_dsv41_idx_mme_reduce_bf16.c writes them with POS_IS_NVALID and DOTS_FP32), must leave one
// card's whole scores buffer [S, R] byte equal to banz_dsv41_idx_score_bf16.c restated: per 128 slot tile the prefix
// of valid slots, -inf to the tile end, rows skipped when padding or past the scores, bytes past a row's tiles
// untouched. The -inf start is a parameter: today's valid count, or any bound below it (an exact slot, not a candidate
// block of 8), restated as -inf from the bound on. One FP32 dot per (card, row, head, key) serves both sides: the dot
// order is core_idx_score_mme's subject (its rule holds for every dot here, checked); this test proves which q rows,
// keys, slots and bytes each record touches.
// Shapes from the spec (index heads, candidate blocks, compress ratios of the index layers); six layouts (the index
// heads split over all cards); chats of 1 to 6 rows with their own block tables, or rows sharing one table up to 48,
// padding rows, candidate lists shared in a chat or per row, lengths at the tile and key tile edges. Every template the
// records use, and every span of 1 to 48 rows on each layout at every key tile width, compiles and validates.
// Controls: bounds rounded up to a block of 8, and a matrix job one q row off, must be caught.
// Usage: test_idx_score_mme_jobs REPO (the spec is REPO/models/deepseek_v4_1_flash_1214.json).
#include "banz/core/key_search/idx_score_mme_jobs.hpp"
#include "banz/layer_graph.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iterator>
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
        std::printf("FAIL %s\n", what.c_str());
    }
}

constexpr uint32_t kDim       = 128u;
constexpr uint32_t kDict      = 64u;  // dictionary keys: every key repeats
constexpr uint32_t kMaxRows   = 48u;
constexpr uint16_t kNegInf    = 0xFF80u;
constexpr uint16_t kUntouched = 0x7FC1u;  // a NaN no path writes

float bf(uint16_t b) {
    const uint32_t u = uint32_t(b) << 16u;
    float          f = 0.0f;
    std::memcpy(&f, &u, 4u);
    return f;
}

uint16_t to_bf(float x) {
    uint32_t u = 0u;
    std::memcpy(&u, &x, 4u);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return uint16_t((u >> 16u) | 0x40u);
    u += 0x7FFFu + ((u >> 16u) & 1u);
    return uint16_t(u >> 16u);
}

float bf_round(float x) { return bf(to_bf(x)); }

// FP4 (E2M1) value times 2^e, as BF16.
uint16_t fp4_value(std::mt19937& g, int e) {
    static const float kV[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float        x     = kV[g() % 8u] * std::ldexp(1.0f, e);
    return to_bf((g() & 1u) != 0u ? -x : x);
}

// 128 FP4 values, one E8M0 exponent a 32 value block in [base, base + spread].
void fp4_vector(std::mt19937& g, uint16_t* out, int base, int spread) {
    for (uint32_t b = 0u; b < kDim / 32u; ++b) {
        const int e = base + int(g() % uint32_t(spread + 1));
        for (uint32_t i = 0u; i < 32u; ++i) out[b * 32u + i] = fp4_value(g, e);
    }
}

struct Shapes {
    uint32_t heads = 0u, mc = 0u, ratio_lo = 0u, ratio_hi = 0u;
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
    sh.mc    = s.attention.sparse_indexer.candidate_topk_blocks;
    for (uint32_t L = 0u; L < s.num_hidden_layers; ++L) {
        if (!s.is_index_source_layer(L)) continue;
        const uint32_t r = s.compress_ratio(L);
        sh.ratio_lo      = sh.ratio_lo == 0u ? r : std::min(sh.ratio_lo, r);
        sh.ratio_hi      = std::max(sh.ratio_hi, r);
    }
    check(sh.heads > 0u && sh.mc > 0u && sh.ratio_lo >= 1u && sh.ratio_hi > sh.ratio_lo,
          "spec gives index heads, candidate blocks and two compress ratios of the index layers");
    return sh;
}

// ---- one layout's data: per card, row and head a q vector and a weight; one dot per (card, row, head, key) ----

struct Data {
    uint32_t              world = 1u, heads = 0u;
    std::vector<float>    dots;  // [world, kMaxRows, heads, kDict]
    std::vector<float>    weff;  // [world, kMaxRows, heads]: bf16(w * w_scale)
    float dot(uint32_t c, uint32_t r, uint32_t h, uint32_t k) const {
        return dots[((size_t(c) * kMaxRows + r) * heads + h) * kDict + k];
    }
    float w(uint32_t c, uint32_t r, uint32_t h) const { return weff[(size_t(c) * kMaxRows + r) * heads + h]; }
};

float dot_plain(const uint16_t* q, const uint16_t* k) {
    float acc = 0.0f;
    for (uint32_t d = 0u; d < kDim; ++d) acc += bf(q[d]) * bf(k[d]);
    return acc;
}

Data make_data(const Shapes& sh, uint32_t world, uint32_t seed) {
    std::mt19937          g(seed);
    Data                  d;
    std::vector<uint16_t> keys(size_t(kDict) * kDim), q(kDim);
    d.world = world;
    d.heads = sh.heads / world;
    for (uint32_t k = 0u; k < kDict; ++k) fp4_vector(g, &keys[size_t(k) * kDim], 0, 2);
    const float w_scale = 1.0f / std::sqrt(float(sh.heads)) / std::sqrt(float(kDim));
    uint32_t    not_free = 0u;
    for (uint32_t i = 0u; i < world * kMaxRows * d.heads; ++i) {
        fp4_vector(g, q.data(), -2, 2);
        d.weff.push_back(bf_round(bf(to_bf(float(int(g() % 401u) - 100) / 100.0f)) * w_scale));
        for (uint32_t k = 0u; k < kDict; ++k) {
            d.dots.push_back(dot_plain(q.data(), &keys[size_t(k) * kDim]));
            not_free += banz::idx_dot_order_free(q.data(), &keys[size_t(k) * kDim]) ? 0u : 1u;
        }
    }
    check(not_free == 0u, "data of " + std::to_string(world) + " cards: every dot order free");
    return d;
}

// Score of one card, row and key: bf16(dot), relu, times the weight, bf16, FP32 head sum in order from +0, bf16.
uint16_t score(const Data& d, uint32_t c, uint32_t r, uint32_t k) {
    float acc = 0.0f;
    for (uint32_t h = 0u; h < d.heads; ++h) acc += bf_round(std::max(bf_round(d.dot(c, r, h, k)), 0.0f) * d.w(c, r, h));
    return to_bf(acc);
}

// ---- one case: a launch of R rows in chats, a pool of blocks whose rows hold dictionary keys ----

struct Case {
    banz::IdxMmeLaunch   l;
    std::vector<uint8_t> pool_kid;  // dictionary key of every pool row
    uint32_t             blocks = 0u, card = 0u;
};

struct Gen {
    uint32_t rows = 1u, world = 1u, heads = 0u, ratio = 1u, mc = 0u, chat_max = 6u;
    bool     use_cand = false, shared_cand = true;
};

const uint32_t kLengths[] = {1u, 7u, 8u, 9u, 100u, 127u, 128u, 129u, 1000u, 1023u, 1024u, 1025u, 2047u, 2049u, 3001u, 4100u};

// Ascending candidate blocks of a row with c compressed rows: at most mc of the ceil(c / 8), the last one kept.
void cand_row(std::mt19937& g, uint32_t c, uint32_t mc, int32_t* out) {
    const uint32_t       nb = (c + 7u) / 8u, keep = std::min(nb, mc);
    std::vector<int32_t> all(nb);
    std::iota(all.begin(), all.end(), 0);
    if (keep < nb && keep > 0u) {
        std::shuffle(all.begin(), all.end() - 1, g);
        std::swap(all[keep - 1u], all[nb - 1u]);
    }
    std::sort(all.begin(), all.begin() + keep);
    for (uint32_t i = 0u; i < mc; ++i) out[i] = i < keep ? all[i] : -1;
}

// Positions of one chat of n rows from row r0: consecutive, the last at a length from the list, some padding.
uint32_t chat_positions(std::mt19937& g, const Gen& gs, uint32_t r0, uint32_t n, banz::IdxMmeLaunch& l) {
    const uint32_t c_last  = kLengths[g() % std::size(kLengths)] + g() % 3u;
    const int64_t  p_last  = int64_t(c_last) * gs.ratio - 1 + int64_t(g() % gs.ratio);
    for (uint32_t i = 0u; i < n; ++i) {
        const int64_t p    = std::max<int64_t>(0, p_last - int64_t(n - 1u - i));
        l.positions[r0 + i] = g() % 8u == 0u ? -1 : int32_t(p);
    }
    return uint32_t((p_last + 1) / gs.ratio);
}

// Block tables of the chats (own physical blocks each, shuffled), pool keys.
void chat_tables(std::mt19937& g, const std::vector<uint32_t>& starts, const std::vector<uint32_t>& cmax, Case& k) {
    banz::IdxMmeLaunch& l = k.l;
    l.table_width         = 1u;
    for (const uint32_t c : cmax) l.table_width = std::max(l.table_width, c / l.block_rows + 2u);
    l.block_tables.assign(size_t(idx_rows(l)) * l.table_width, -1);
    for (size_t c = 0u; c < starts.size(); ++c) {
        const uint32_t       own = cmax[c] / l.block_rows + 2u, end = c + 1u < starts.size() ? starts[c + 1u] : idx_rows(l);
        std::vector<int32_t> perm(own);
        std::iota(perm.begin(), perm.end(), int32_t(k.blocks));
        std::shuffle(perm.begin(), perm.end(), g);
        k.blocks += own;
        for (uint32_t r = starts[c]; r < end; ++r) std::copy(perm.begin(), perm.end(), &l.block_tables[size_t(r) * l.table_width]);
    }
    k.pool_kid.resize(size_t(k.blocks) * l.block_rows);
    for (auto& v : k.pool_kid) v = uint8_t(g() % kDict);
}

void chat_cands(std::mt19937& g, const Gen& gs, const std::vector<uint32_t>& starts, banz::IdxMmeLaunch& l) {
    if (!gs.use_cand) return;
    l.cand.assign(size_t(idx_rows(l)) * gs.mc, -1);
    for (size_t c = 0u; c < starts.size(); ++c) {
        const uint32_t end = c + 1u < starts.size() ? starts[c + 1u] : idx_rows(l);
        uint32_t       top = 0u;  // the chat's largest C: a shared list is built for it
        for (uint32_t r = starts[c]; r < end; ++r) top = std::max(top, banz::idx_row_compressed(l, r));
        cand_row(g, top, gs.mc, &l.cand[size_t(starts[c]) * gs.mc]);
        for (uint32_t r = starts[c] + 1u; r < end; ++r) {
            int32_t* row = &l.cand[size_t(r) * gs.mc];
            if (gs.shared_cand) std::copy_n(&l.cand[size_t(starts[c]) * gs.mc], gs.mc, row);
            if (!gs.shared_cand) cand_row(g, banz::idx_row_compressed(l, r), gs.mc, row);
        }
    }
}

// Slots: the largest reach up to 128, sometimes a tile short (the longest rows skipped) or wider.
uint32_t case_slots(std::mt19937& g, const banz::IdxMmeLaunch& l) {
    uint32_t reach = 0u;
    for (uint32_t r = 0u; r < idx_rows(l); ++r) reach = std::max(reach, banz::idx_row_reach(l, r));
    uint32_t s       = std::max(128u, (reach + 127u) / 128u * 128u);
    const uint32_t v = g() % 6u;
    if (v == 0u && s > 128u) s -= 128u;
    if (v == 1u) s += 128u * (1u + g() % 4u);
    return s;
}

Case make_case(const Gen& gs, uint32_t seed) {
    std::mt19937        g(seed);
    Case                k;
    banz::IdxMmeLaunch& l = k.l;
    l.world               = gs.world;
    l.index_heads         = gs.heads;
    l.ratio               = gs.ratio;
    l.block_rows          = ge::kDsv41KvBlockTokens / gs.ratio;
    l.use_cand            = gs.use_cand;
    l.cand_blocks         = gs.use_cand ? gs.mc : 0u;
    l.positions.assign(gs.rows, -1);
    std::vector<uint32_t> starts, cmax;
    for (uint32_t r = 0u; r < gs.rows;) {
        const uint32_t n = std::min(gs.rows - r, uint32_t(1u + g() % gs.chat_max));
        starts.push_back(r);
        cmax.push_back(chat_positions(g, gs, r, n, l));
        r += n;
    }
    chat_tables(g, starts, cmax, k);
    chat_cands(g, gs, starts, l);
    l.slots = case_slots(g, l);
    k.card  = g() % gs.world;
    return k;
}

// ---- today's scores of one card, restated from banz_dsv41_idx_score_bf16.c, -inf from the bound on ----

uint32_t tile_groups(const banz::IdxMmeLaunch& l, uint32_t r, uint32_t t, int64_t* pool_row) {
    const int64_t C = banz::idx_row_compressed(l, r);
    uint32_t      nv = 0u;
    for (uint32_t gi = 0u; gi < 16u; ++gi) {
        int64_t ci = 128 * int64_t(t) + 8 * int64_t(gi);
        if (l.use_cand) {
            const int32_t cb = l.cand[size_t(r) * l.cand_blocks + 16u * t + gi];
            ci               = cb < 0 ? -1 : 8 * int64_t(cb);
        }
        const bool ok = ci >= 0 && ci < C && ci / l.block_rows < l.table_width;
        pool_row[gi]  = ok ? int64_t(l.block_tables[size_t(r) * l.table_width + size_t(ci / l.block_rows)]) * l.block_rows + ci % l.block_rows : 0;
        nv += ok ? uint32_t(std::min<int64_t>(C - ci, 8)) : 0u;
    }
    return nv;
}

std::vector<uint16_t> tpc_scores(const Case& k, const Data& d, const std::vector<uint32_t>& bound) {
    const banz::IdxMmeLaunch& l = k.l;
    std::vector<uint16_t>     out(size_t(idx_rows(l)) * l.slots, kUntouched);
    for (uint32_t r = 0u; r < idx_rows(l); ++r) {
        const uint32_t need = (banz::idx_row_reach(l, r) + 127u) / 128u;
        if (l.positions[r] < 0 || need * 128u > l.slots) continue;
        for (uint32_t t = 0u; t < need; ++t) {
            int64_t        pr[16];
            const uint32_t nv = tile_groups(l, r, t, pr);
            for (uint32_t s = 0u; s < 128u; ++s) {
                const bool live = s < nv && 128u * t + s < bound[r];
                out[size_t(r) * l.slots + 128u * t + s] = live ? score(d, k.card, r, k.pool_kid[size_t(pr[s / 8u] + s % 8u)]) : kNegInf;
            }
        }
    }
    return out;
}

// ---- the records of one card played: gather, matrix dots, reduce and fill ----

// Dictionary key of every slot of a gather, -1 for a +0 key (banz_dsv41_idx_k_gather_bf16.c mode 0).
std::vector<int32_t> play_gather(const Case& k, const banz::IdxMmeGatherRec& gr) {
    const banz::IdxMmeLaunch& l = k.l;
    std::vector<int32_t>      kid(gr.s_tile, -1);
    for (uint32_t j = 0u; j < gr.s_tile; ++j) {
        const uint32_t s  = gr.s_start + j;
        int64_t        ci = s;
        if (l.use_cand) {
            const int32_t cb = s / 8u < l.cand_blocks ? l.cand[size_t(gr.key_row) * l.cand_blocks + s / 8u] : -1;
            ci               = cb < 0 ? -1 : int64_t(cb) * 8 + s % 8u;
        }
        if (ci < 0 || ci >= int64_t(gr.c_limit) || ci / l.block_rows >= l.table_width) continue;
        const int32_t pb = l.block_tables[size_t(gr.key_row) * l.table_width + size_t(ci / l.block_rows)];
        if (pb >= 0 && uint32_t(pb) < k.blocks) kid[j] = k.pool_kid[size_t(pb) * l.block_rows + ci % l.block_rows];
    }
    return kid;
}

// FP32 dots [M, N] of a matrix job: q row m is row r_start + m / heads, head m % heads.
std::vector<float> play_mat(const Case& k, const Data& d, const banz::IdxMmeMatRec& m, const std::vector<int32_t>& kid) {
    std::vector<float> dots(size_t(m.shape.m) * m.shape.n, 0.0f);
    for (uint32_t i = 0u; i < m.shape.m; ++i) {
        const uint32_t r = m.r_start + i / d.heads, h = i % d.heads;
        for (uint32_t n = 0u; n < m.shape.n; ++n) dots[size_t(i) * m.shape.n + n] = kid[n] < 0 ? 0.0f : d.dot(k.card, r, h, uint32_t(kid[n]));
    }
    return dots;
}

// One 128 slot chunk of a reduce record for row rl (banz_dsv41_idx_mme_reduce_bf16.c, DOTS_FP32, head inner).
void play_chunk(const Data& d, uint32_t card, const banz::IdxMmeReduceRec& rr, const std::vector<float>& dots, uint32_t n,
                uint32_t rl, uint32_t chunk, int32_t pv, uint16_t* out) {
    const uint32_t r = rr.r_start + rl, s_global = rr.s_start + 128u * chunk;
    const int32_t  tile_nv = std::clamp(pv - int32_t(s_global), 0, 128);
    for (uint32_t lane = 0u; lane < 128u; ++lane) {
        float acc = 0.0f;
        for (uint32_t h = 0u; h < d.heads && int32_t(lane) < tile_nv; ++h) {
            const float db = bf_round(dots[size_t(rl * d.heads + h) * n + rr.dots_off + 128u * chunk + lane]);
            acc += bf_round(std::max(db, 0.0f) * d.w(card, r, h));
        }
        out[s_global + lane] = int32_t(lane) < tile_nv ? to_bf(acc) : kNegInf;
    }
}

void play_reduce(const Case& k, const Data& d, const banz::IdxMmeJobs& j, const banz::IdxMmeReduceRec& rr,
                 const std::vector<std::vector<float>>& dots, std::vector<uint16_t>& out) {
    const uint32_t S = k.l.slots;
    for (uint32_t rl = 0u; rl < rr.r_tile; ++rl) {
        const uint32_t r = rr.r_start + rl;
        if (r >= j.rows) continue;
        const int32_t pv = j.bounds[size_t(rr.bounds) * j.rows + r];
        if (pv < 0) continue;
        for (uint32_t c = 0u; c < rr.s_tile / 128u; ++c) {
            const uint32_t sg = rr.s_start + 128u * c;
            if (sg + 128u > S) continue;
            if (rr.mat == banz::kIdxMmeNoMat) {
                std::fill_n(&out[size_t(r) * S + sg], 128u, kNegInf);
                continue;
            }
            play_chunk(d, k.card, rr, dots[rr.mat], j.mats[rr.mat].shape.n, rl, c, pv, &out[size_t(r) * S]);
        }
    }
}

std::vector<uint16_t> mme_scores(const Case& k, const Data& d, const banz::IdxMmeJobs& j) {
    std::vector<std::vector<int32_t>> kid;
    std::vector<std::vector<float>>   dots;
    for (const auto& gr : j.gathers) kid.push_back(play_gather(k, gr));
    for (const auto& m : j.mats) dots.push_back(play_mat(k, d, m, kid[m.gather]));
    std::vector<uint16_t> out(size_t(j.rows) * k.l.slots, kUntouched);
    for (const auto& rr : j.reduces) play_reduce(k, d, j, rr, dots, out);
    return out;
}

// ---- record shapes: what the kernels and the matrix engine accept ----

bool reduce_ok(const banz::IdxMmeJobs& j, const banz::IdxMmeReduceRec& rr) {
    const bool slots = rr.s_tile > 0u && rr.s_start % 128u == 0u && rr.s_tile % 128u == 0u && rr.bounds * j.rows < j.bounds.size();
    if (rr.mat == banz::kIdxMmeNoMat) return slots;
    if (rr.mat >= j.mats.size()) return false;
    const banz::IdxMmeMatRec& m = j.mats[rr.mat];
    return slots && rr.r_start == m.r_start && rr.r_tile == m.r_span && rr.dots_off + rr.s_tile <= m.shape.n &&
           rr.s_start - rr.dots_off == j.gathers[m.gather].s_start;
}

bool records_ok(const banz::IdxMmePlan& p, const banz::IdxMmeJobs& j) {
    bool ok = j.gathers.size() == p.jobs;
    for (const auto& gr : j.gathers) ok = ok && gr.s_tile > 0u && gr.s_tile <= 1024u && gr.s_tile % 128u == 0u && gr.s_start % 1024u == 0u;
    for (const auto& m : j.mats) {
        ok = ok && m.gather < j.gathers.size() && m.shape.m == m.r_span * j.heads && m.shape.m <= banz::kIdxMmeMaxM &&
             m.shape.n == j.gathers[m.gather].s_tile;
    }
    for (const auto& rr : j.reduces) ok = ok && reduce_ok(j, rr);
    return ok;
}

// ---- tallies ----

struct Tally {
    uint64_t cases = 0u, empty = 0u, refused = 0u, rows = 0u, mats = 0u, reduces = 0u, diffs = 0u, bad = 0u;
    uint64_t multi_span = 0u, multi_group = 0u;
};

void add_shapes(const banz::IdxMmeJobs& j, std::vector<banz::IdxMmeShape>& all) {
    for (const auto& s : j.shapes) {
        if (std::find(all.begin(), all.end(), s) == all.end()) all.push_back(s);
    }
}

// One case: plan, records with the bounds, played against the restated kernel. Returns the records (empty when none).
banz::IdxMmeJobs run_case(const Case& k, const Data& d, const std::vector<uint32_t>& bound, Tally& t) {
    const banz::IdxMmePlan p = banz::plan_idx_score_mme(k.l, true, 128u);
    if (!p.ready) {
        t.empty += p.why == "no row scored" ? 1u : 0u;
        t.refused += p.why == "no row scored" ? 0u : 1u;
        return {};
    }
    banz::IdxMmeJobs j = banz::build_idx_mme_jobs(k.l, p, bound);
    if (!j.ready) {
        ++t.refused;
        return j;
    }
    ++t.cases;
    t.mats += j.mats.size();
    t.reduces += j.reduces.size();
    t.bad += records_ok(p, j) ? 0u : 1u;
    t.diffs += mme_scores(k, d, j) == tpc_scores(k, d, bound) ? 0u : 1u;
    t.multi_group += p.groups.size() > 1u ? 1u : 0u;
    for (const auto& g : p.groups) t.multi_span += banz::idx_mme_spans(g, j.heads).size() > 1u ? 1u : 0u;
    for (uint32_t r = 0u; r < idx_rows(k.l); ++r) t.rows += banz::idx_row_scored(k.l, r) ? 1u : 0u;
    return j;
}

void report(const std::string& what, const Tally& t) {
    std::printf("%s: cases %llu (and %llu with no row scored), scored rows %llu, matrix jobs %llu, reduces %llu, "
                "groups of more than one span %llu, launches of more than one group %llu, refused %llu, bad records "
                "%llu, buffers not byte equal %llu\n",
                what.c_str(), (unsigned long long)t.cases, (unsigned long long)t.empty, (unsigned long long)t.rows,
                (unsigned long long)t.mats, (unsigned long long)t.reduces, (unsigned long long)t.multi_span,
                (unsigned long long)t.multi_group, (unsigned long long)t.refused, (unsigned long long)t.bad,
                (unsigned long long)t.diffs);
    check(t.cases > 0u && t.refused == 0u && t.bad == 0u && t.diffs == 0u,
          what + ": every record well formed and every scores buffer byte equal");
}

// ---- the launches: six layouts, 1 to 48 rows ----

struct Layout {
    const char* name;
    uint32_t    world;
};
const Layout kLayouts[] = {{"TP1", 1u}, {"TP2", 2u}, {"TP4", 4u}, {"TP8", 8u}, {"EP4", 4u}, {"EP8", 8u}};

// Generator of variant v for a layout and row count: dense at both ratios, candidates with few or the spec's blocks.
Gen variant(const Shapes& sh, uint32_t world, uint32_t rows, uint32_t v) {
    Gen gs;
    gs.rows        = rows;
    gs.world       = world;
    gs.heads       = sh.heads;
    gs.ratio       = v == 0u ? sh.ratio_hi : sh.ratio_lo;
    gs.use_cand    = v >= 2u;
    gs.mc          = v == 2u ? 16u : (v == 3u ? 64u : sh.mc);
    gs.shared_cand = v != 3u;
    gs.chat_max    = v == 4u || rows % 7u == 0u ? 48u : 6u;
    return gs;
}

void test_layouts(const Shapes& sh, std::vector<banz::IdxMmeShape>& shapes) {
    for (const Layout& lay : kLayouts) {
        const Data d = make_data(sh, lay.world, 0x5C0u + lay.world * 7u + (lay.name[0] == 'E' ? 1u : 0u));
        Tally      t;
        for (uint32_t rows = 1u; rows <= kMaxRows; ++rows) {
            for (uint32_t v = 0u; v < 5u; ++v) {
                const Case k = make_case(variant(sh, lay.world, rows, v), rows * 131u + v * 7u + lay.world);
                add_shapes(run_case(k, d, banz::idx_mme_bounds_valid(k.l), t), shapes);
            }
        }
        report(std::string(lay.name) + " 1 to 48 rows, today's bounds", t);
    }
}

// ---- the bound parameter ----

// Bounds below each row's valid count: exact slots, most not on a block of 8, some 0.
std::vector<uint32_t> low_bounds(const Case& k, uint32_t seed) {
    std::mt19937          g(seed);
    std::vector<uint32_t> b = banz::idx_mme_bounds_valid(k.l);
    for (auto& v : b) v = g() % 5u == 0u ? 0u : v - std::min(v, uint32_t(g() % 13u));
    return b;
}

void test_bounds(const Shapes& sh) {
    const Data d = make_data(sh, 4u, 0xB0u);
    Tally      t;
    uint32_t   refused_past = 0u, tries_past = 0u;
    for (uint32_t i = 0u; i < 240u; ++i) {
        const Case k = make_case(variant(sh, 4u, 1u + i % kMaxRows, i % 5u), 9000u + i);
        run_case(k, d, low_bounds(k, i), t);
        std::vector<uint32_t> past = banz::idx_mme_bounds_valid(k.l);
        for (uint32_t r = 0u; r < idx_rows(k.l); ++r) {
            if (!banz::idx_row_scored(k.l, r)) continue;
            ++past[r];
            ++tries_past;
            const banz::IdxMmePlan p = banz::plan_idx_score_mme(k.l, true, 128u);
            const banz::IdxMmeJobs j = banz::build_idx_mme_jobs(k.l, p, past);
            refused_past += !j.ready && j.why.find("past its") != std::string::npos ? 1u : 0u;
            --past[r];
        }
    }
    report("EP4 bounds below the valid count (exact slots)", t);
    std::printf("bound one past the valid count: refused %u of %u\n", refused_past, tries_past);
    check(tries_past > 0u && refused_past == tries_past, "a bound past a row's valid count is refused");
}

// ---- controls: a bound rounded up to a block of 8, a matrix job one q row off ----

void plant_round8(banz::IdxMmeJobs& j) {
    for (const auto& rr : j.reduces) {
        if (rr.mat == banz::kIdxMmeNoMat) continue;
        for (uint32_t r = 0u; r < j.rows; ++r) {
            int32_t& v = j.bounds[size_t(rr.bounds) * j.rows + r];
            if (v > 0) v = (v + 7) / 8 * 8;
        }
    }
}

bool plant_row_off(banz::IdxMmeJobs& j) {
    for (auto& m : j.mats) {
        if (m.r_start + m.r_span < j.rows) {
            ++m.r_start;
            return true;
        }
    }
    return false;
}

void test_controls(const Shapes& sh) {
    const Data d = make_data(sh, 4u, 0xC0DEu);
    uint32_t   caught8 = 0u, caught_row = 0u, tried_row = 0u;
    for (uint32_t i = 0u; i < 96u; ++i) {
        const Case             k = make_case(variant(sh, 4u, 6u + i % 43u, 2u + i % 3u), 777u + i);
        const banz::IdxMmePlan p = banz::plan_idx_score_mme(k.l, true, 128u);
        if (!p.ready) continue;
        const std::vector<uint32_t> bound = banz::idx_mme_bounds_valid(k.l);
        const std::vector<uint16_t> want  = tpc_scores(k, d, bound);
        banz::IdxMmeJobs            j     = banz::build_idx_mme_jobs(k.l, p, bound);
        banz::IdxMmeJobs            j8    = j;
        plant_round8(j8);
        caught8 += mme_scores(k, d, j8) != want ? 1u : 0u;
        if (!plant_row_off(j)) continue;
        ++tried_row;
        caught_row += mme_scores(k, d, j) != want ? 1u : 0u;
    }
    std::printf("control bound rounded up to 8: %u launches differ; control q row off: %u of %u differ\n", caught8,
                caught_row, tried_row);
    check(caught8 > 0u, "control: bounds rounded up to a block of 8 are caught");
    check(tried_row > 0u && caught_row == tried_row, "control: a matrix job one q row off is caught every time");
}

// ---- templates: every shape the records use, every span on every layout at every key tile width ----

void test_templates(const Shapes& sh, const std::vector<banz::IdxMmeShape>& used) {
    std::vector<banz::IdxMmeShape> all = used;
    for (const Layout& lay : kLayouts) {
        const uint32_t heads = sh.heads / lay.world, spans = std::min(kMaxRows, banz::kIdxMmeMaxM / heads);
        for (uint32_t r = 1u; r <= spans; ++r) {
            for (uint32_t n = 128u; n <= 1024u; n += 128u) {
                const banz::IdxMmeShape s{r * heads, n};
                if (std::find(all.begin(), all.end(), s) == all.end()) all.push_back(s);
            }
        }
    }
    uint32_t    bad = 0u;
    std::string first;
    for (const auto& s : all) {
        ge::MmeDescriptorTemplate tmpl;
        std::string               err;
        if (banz::idx_mme_compile(s, tmpl, &err)) continue;
        if (bad++ == 0u) first = std::to_string(s.m) + " x " + std::to_string(s.n) + ": " + err;
    }
    std::printf("templates: %zu shapes (%zu used by the launches), %u fail%s%s\n", all.size(), used.size(), bad,
                bad != 0u ? ", first " : "", first.c_str());
    check(!used.empty() && bad == 0u, "every matrix job template compiles and validates");
    ge::MmeDescriptorTemplate tmpl;
    check(!banz::idx_mme_compile({257u, 1024u}, tmpl) && !banz::idx_mme_compile({48u, 1000u}, tmpl) &&
              !banz::idx_mme_compile({0u, 128u}, tmpl),
          "shapes outside 1..256 rows or 128..1024 keys by 128 are refused");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: test_idx_score_mme_jobs REPO\n");
        return 2;
    }
    const Shapes sh = load_shapes(argv[1]);
    if (g_failures == 0) {
        std::vector<banz::IdxMmeShape> shapes;
        test_layouts(sh, shapes);
        test_bounds(sh);
        test_controls(sh);
        test_templates(sh, shapes);
    }
    std::printf("test_idx_score_mme_jobs: %d checks, %d failed\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
