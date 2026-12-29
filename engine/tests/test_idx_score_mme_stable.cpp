// Host test of banz/core/key_search/idx_score_mme_stable.hpp: decode score records that stay the same while every row stays inside its
// 128 slot tile, with the step's real -inf bounds in the bound arrays. A slot model plays the records (gather with its
// row limit, the matrix job's tile, reduce and fill by their bound arrays) and today's TPC score (valid slots scored,
// -inf to the row's tile end, the rest untouched) on dense launches of 1 to 12 rows, one or two chats, ratio 1, 2, 4,
// pool blocks of 64 and 128. Keys a gather reads past a row's C are stale (planted as a marker that must never reach
// the scores). No card.
#include "banz/core/key_search/idx_score_mme_stable.hpp"

#include <algorithm>
#include <cstdio>
#include <map>
#include <random>
#include <set>
#include <string>
#include <tuple>
#include <vector>

namespace {

int g_fail = 0, g_checks = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_fail;
        if (g_fail <= 20) std::printf("FAIL %s\n", what.c_str());
    }
}

constexpr uint16_t kNegInf  = 0xFF80u;
constexpr uint16_t kUntouch = 0xAAAAu;
constexpr uint16_t kStale   = 0x7FC1u;  // a NaN: what a stale key past C may give
constexpr int64_t  kZeroKey = -1, kStaleKey = -2;

uint16_t val(uint32_t r, int64_t key) {
    if (key == kStaleKey) return kStale;
    if (key == kZeroKey) return 0u;
    return static_cast<uint16_t>(((uint64_t(key) * 2654435761u + r * 40503u) >> 7u) & 0x3F7Fu) | 0x0080u;
}

// Today's TPC score of a dense launch: valid slots scored, -inf to the row's tile end, the rest untouched.
std::vector<uint16_t> tpc(const banz::IdxMmeLaunch& l) {
    std::vector<uint16_t> s(size_t(l.slots) * banz::idx_rows(l), kUntouch);
    for (uint32_t r = 0u; r < banz::idx_rows(l); ++r) {
        const uint32_t end = banz::idx_row_end(l, r), valid = banz::idx_row_valid(l, r);
        for (uint32_t k = 0u; k < end; ++k)
            s[size_t(r) * l.slots + k] = k < valid ? val(r, banz::idx_slot_pool_row(l, r, k)) : kNegInf;
    }
    return s;
}

// Compressed rows written in the chat of row r: the largest C of the rows on its block table (the step's newest keys
// are written before the score, so a row's view holds keys up to its chat's newest row; past it the pool is stale).
uint32_t chat_written(const banz::IdxMmeLaunch& l, uint32_t r) {
    uint32_t c = 0u;
    for (uint32_t o = 0u; o < banz::idx_rows(l); ++o) {
        const bool same = std::equal(l.block_tables.begin() + std::ptrdiff_t(size_t(o) * l.table_width),
                                     l.block_tables.begin() + std::ptrdiff_t(size_t(o + 1u) * l.table_width),
                                     l.block_tables.begin() + std::ptrdiff_t(size_t(r) * l.table_width));
        if (same && l.positions[o] >= 0) c = std::max(c, banz::idx_row_compressed(l, o));
    }
    return c;
}

// Key the gather of record g writes at slot k: its key row's pool row below c_limit, stale past the chat's newest row.
int64_t gathered(const banz::IdxMmeLaunch& l, const banz::IdxMmeGatherRec& g, uint32_t k, uint32_t written) {
    const uint32_t ci = g.s_start + k;
    if (ci >= g.c_limit || ci / l.block_rows >= l.table_width) return kZeroKey;
    const int32_t blk = l.block_tables[size_t(g.key_row) * l.table_width + ci / l.block_rows];
    if (blk < 0) return kZeroKey;
    return ci >= written ? kStaleKey : int64_t(blk) * l.block_rows + ci % l.block_rows;
}

// The records played on the slot model, in the executor's order.
std::vector<uint16_t> play(const banz::IdxMmeLaunch& l, const banz::IdxMmeJobs& j) {
    std::vector<uint32_t> written(banz::idx_rows(l));
    for (uint32_t r = 0u; r < banz::idx_rows(l); ++r) written[r] = chat_written(l, r);
    std::vector<uint16_t> s(size_t(l.slots) * banz::idx_rows(l), kUntouch);
    for (const banz::IdxMmeReduceRec& rd : j.reduces) {
        const banz::IdxMmeGatherRec* g = rd.mat == banz::kIdxMmeNoMat ? nullptr : &j.gathers[j.mats[rd.mat].gather];
        for (uint32_t r = rd.r_start; r < rd.r_start + rd.r_tile; ++r) {
            const int32_t b = j.bounds[size_t(rd.bounds) * j.rows + r];
            if (b < 0) continue;
            for (uint32_t k = rd.s_start; k < rd.s_start + rd.s_tile; ++k) {
                uint16_t v = kNegInf;
                if (g != nullptr && k < uint32_t(b))
                    v = val(r, gathered(l, *g, rd.dots_off + k - rd.s_start, written[g->key_row]));
                s[size_t(r) * l.slots + k] = v;
            }
        }
    }
    return s;
}

struct Chat {
    uint32_t rows = 0u, pos0 = 0u;
};

// A dense launch: chats of consecutive positions, each chat one table row shared by its rows, distinct blocks.
banz::IdxMmeLaunch launch(std::mt19937& g, const std::vector<Chat>& chats, uint32_t ratio, uint32_t bsz,
                          uint32_t pad) {
    banz::IdxMmeLaunch l;
    l.world = 4u, l.index_heads = 32u, l.ratio = ratio, l.block_rows = bsz;
    uint32_t cmax = 1u;
    for (const Chat& c : chats) cmax = std::max(cmax, (c.pos0 + c.rows) / ratio + 1u);
    l.table_width = (cmax + 127u) / 128u * 128u / bsz + 2u;
    uint32_t next = 0u;
    for (const Chat& c : chats) {
        std::vector<int32_t> row(l.table_width);
        for (int32_t& b : row) b = int32_t(next += 1u + uint32_t(g() % 3u));
        for (uint32_t i = 0u; i < c.rows; ++i) {
            l.positions.push_back(int32_t(c.pos0 + i));
            l.block_tables.insert(l.block_tables.end(), row.begin(), row.end());
        }
    }
    for (uint32_t i = 0u; i < pad; ++i) {
        l.positions.push_back(-1);
        l.block_tables.insert(l.block_tables.end(), l.table_width, 0);
    }
    l.slots = std::max(4096u, (cmax + 1023u) / 1024u * 1024u);
    return l;
}

void test_exact(std::mt19937& g, const std::vector<Chat>& chats, uint32_t ratio, uint32_t bsz, uint32_t pad,
                uint32_t& n) {
    const banz::IdxMmeLaunch l = launch(g, chats, ratio, bsz, pad);
    const banz::IdxMmeStable st = banz::idx_mme_stable_jobs(l, true, 128u);
    check(st.jobs.ready && st.sig != 0u, "stable records ready: " + st.jobs.why);
    if (!st.jobs.ready) return;
    const std::vector<uint16_t> want = tpc(l);
    check(play(l, st.jobs) == want, "stable records equal today's scores, pos0 " + std::to_string(chats[0].pos0) +
                                        " ratio " + std::to_string(ratio) + " bsz " + std::to_string(bsz));
    const banz::IdxMmeJobs real = banz::build_idx_mme_jobs(l, banz::plan_idx_score_mme(l, true, 128u),
                                                           banz::idx_mme_bounds_valid(l));
    check(real.ready && play(l, real) == want, "the slot model takes the real records too");
    ++n;
}

// Every 6 row step whose rows keep their tile ends gives one signature; other tile ends give other signatures.
void test_sig() {
    std::map<std::vector<uint32_t>, uint64_t> by_class;
    std::set<uint64_t>                        sigs;
    uint32_t                                  clash = 0u, steps = 0u;
    for (uint32_t p = 40000u; p < 43000u; ++p, ++steps) {
        std::mt19937             g(7u);
        const banz::IdxMmeLaunch l  = launch(g, {{6u, p}}, 4u, 64u, 0u);
        const banz::IdxMmeStable st = banz::idx_mme_stable_jobs(l, true, 128u);
        std::vector<uint32_t>    ends;
        for (uint32_t r = 0u; r < 6u; ++r) ends.push_back(banz::idx_row_end(l, r));
        const auto [it, fresh] = by_class.emplace(ends, st.sig);
        if (!fresh && it->second != st.sig) ++clash;
        sigs.insert(st.sig);
    }
    check(clash == 0u, "one signature a tile class over " + std::to_string(steps) + " steps");
    check(by_class.size() > 2u && sigs.size() == by_class.size(), "each tile class its own signature: " +
                                                                      std::to_string(by_class.size()) + " classes, " +
                                                                      std::to_string(sigs.size()) + " signatures");
}

void test_bounds_real() {
    std::mt19937             g(3u);
    const banz::IdxMmeLaunch l  = launch(g, {{6u, 55000u}}, 4u, 64u, 0u);
    const banz::IdxMmeStable st = banz::idx_mme_stable_jobs(l, true, 128u);
    bool                     ok = st.jobs.ready;
    for (size_t i = 0u; ok && i < st.jobs.bounds.size(); ++i) {
        const int32_t b = st.jobs.bounds[i];
        const uint32_t r = uint32_t(i % st.jobs.rows);
        ok = b <= 0 || uint32_t(b) == banz::idx_row_valid(l, r);
    }
    check(ok, "bound arrays carry the real valid counts");
    for (const banz::IdxMmeGatherRec& gr : st.jobs.gathers)
        check(gr.c_limit % 128u == 0u, "gathers read to the key row's tile end");
}

void test_refusals() {
    std::mt19937       g(5u);
    banz::IdxMmeLaunch l = launch(g, {{6u, 9000u}}, 4u, 64u, 0u);
    l.use_cand           = true;
    l.cand_blocks        = 16u;
    l.cand.assign(6u * 16u, 0);
    check(!banz::idx_mme_stable_jobs(l, true, 128u).jobs.ready, "candidates refused");
    l = launch(g, {{6u, 9000u}}, 4u, 8u, 0u);  // C 2,250 to 2,251, tile end 2,304
    l.table_width = 282u;                        // 2,256 rows: every C fits, the tile end does not
    l.block_tables.resize(6u * l.table_width);
    check(!banz::idx_mme_stable_jobs(l, true, 128u).jobs.ready, "tile end past the table refused");
    check(!banz::idx_mme_stable_jobs(launch(g, {{6u, 9000u}}, 4u, 64u, 0u), false, 128u).jobs.ready, "switch off");
}

// Control: records of the tile launch with its own bounds (the tile ends) leak stale keys into the scores.
void test_control() {
    std::mt19937             g(11u);
    const banz::IdxMmeLaunch l  = launch(g, {{6u, 30001u}}, 4u, 64u, 0u);
    const banz::IdxMmeLaunch lt = banz::idx_mme_tile_launch(l);
    const banz::IdxMmeJobs   j  = banz::build_idx_mme_jobs(lt, banz::plan_idx_score_mme(lt, true, 128u),
                                                           banz::idx_mme_bounds_valid(lt));
    check(j.ready && play(l, j) != tpc(l), "control: tile ends as bounds are caught");
}

// The wide path's records: idx_mme_wide_jobs (coarse launch, real bounds, steady gathers); `fixed` false gives the ks4
// card form for the control (the real launch's plan and bounds, only the gather limits at their tile ends).
banz::IdxMmeJobs steady(const banz::IdxMmeLaunch& l, bool fixed = true) {
    if (fixed) return banz::idx_mme_wide_jobs(l, 128u);
    banz::IdxMmeJobs j = banz::build_idx_mme_jobs(l, banz::plan_idx_score_mme(l, true, 128u), banz::idx_mme_bounds_valid(l));
    for (banz::IdxMmeGatherRec& g : j.gathers) g.c_limit = g.s_start + g.s_tile;
    return j;
}

// Today's bytes below each row's tile end; past it only -inf (the coarse end) or untouched.
bool same_scores(const banz::IdxMmeLaunch& l, const std::vector<uint16_t>& got, const std::vector<uint16_t>& want) {
    for (uint32_t r = 0u; r < banz::idx_rows(l); ++r) {
        const uint32_t end = banz::idx_row_end(l, r);
        for (uint32_t k = 0u; k < l.slots; ++k) {
            const uint16_t a = got[size_t(r) * l.slots + k], b = want[size_t(r) * l.slots + k];
            if (k < end ? a != b : (a != kNegInf && a != kUntouch)) return false;
        }
    }
    return true;
}

// Coarse ends of the rows (a key tile, at most the slots): the records' class.
std::vector<uint32_t> coarse_ends(const banz::IdxMmeLaunch& l) {
    std::vector<uint32_t> e{l.slots};
    for (uint32_t r = 0u; r < banz::idx_rows(l); ++r)
        e.push_back(std::min((banz::idx_row_end(l, r) + 1023u) / 1024u * 1024u, l.slots));
    return e;
}

bool same_records(const banz::IdxMmeJobs& a, const banz::IdxMmeJobs& b) {
    const auto gk = [](const banz::IdxMmeGatherRec& g) { return std::tuple(g.key_row, g.s_start, g.s_tile, g.c_limit); };
    const auto mk = [](const banz::IdxMmeMatRec& m) { return std::tuple(m.gather, m.r_start, m.r_span, m.shape.m, m.shape.n); };
    const auto rk = [](const banz::IdxMmeReduceRec& r) {
        return std::tuple(r.mat, r.r_start, r.r_tile, r.s_start, r.s_tile, r.dots_off, r.bounds);
    };
    if (a.gathers.size() != b.gathers.size() || a.mats.size() != b.mats.size() || a.reduces.size() != b.reduces.size())
        return false;
    for (size_t i = 0u; i < a.gathers.size(); ++i) if (gk(a.gathers[i]) != gk(b.gathers[i])) return false;
    for (size_t i = 0u; i < a.mats.size(); ++i) if (mk(a.mats[i]) != mk(b.mats[i])) return false;
    for (size_t i = 0u; i < a.reduces.size(); ++i) if (rk(a.reduces[i]) != rk(b.reduces[i])) return false;
    return true;
}

// Identity candidate lists (block g of a row is g below its block count, -1 past it), as the wide hook builds them.
void identity_cands(banz::IdxMmeLaunch& l, uint32_t cand_blocks) {
    l.use_cand    = true;
    l.cand_blocks = cand_blocks;
    l.cand.assign(size_t(banz::idx_rows(l)) * cand_blocks, -1);
    for (uint32_t r = 0u; r < banz::idx_rows(l); ++r) {
        const uint32_t nb = (banz::idx_row_compressed(l, r) + banz::kIdxMmeCandBlock - 1u) / banz::kIdxMmeCandBlock;
        for (uint32_t b = 0u; b < nb && b < cand_blocks; ++b) l.cand[size_t(r) * cand_blocks + b] = int32_t(b);
    }
}

// Steady gathers keep today's scores: real launches of 1 to 8 chats, own lengths, padding rows, ratio 1, 2, 4.
void test_steady_exact(std::mt19937& g) {
    uint32_t n = 0u, ok = 0u;
    for (const uint32_t ratio : {1u, 2u, 4u}) {
        for (uint32_t i = 0u; i < 40u; ++i) {
            std::vector<Chat> chats;
            for (uint32_t c = 0u, nc = 1u + uint32_t(g() % 8u); c < nc; ++c)
                chats.push_back({6u, 1u + uint32_t(g() % (60000u / ratio))});
            const banz::IdxMmeLaunch l = launch(g, chats, ratio, 64u, uint32_t(g() % 7u));
            const banz::IdxMmeJobs   j = steady(l);
            ++n;
            ok += (j.ready && same_scores(l, play(l, j), tpc(l))) ? 1u : 0u;
        }
    }
    check(ok == n, "steady gathers equal today's scores in " + std::to_string(ok) + " of " + std::to_string(n));
}

// 4 and 8 chats of 6 rows, each chat moving 1 to 6 tokens a step for 300 steps: while no row's tile end moves the
// records are the same (one staged chain), with and without candidates. Control: the plan's key rows (the ks4 card
// form) move nearly every step.
void test_steady_stable(std::mt19937& g, uint32_t nchats, bool cand) {
    std::vector<Chat> chats;
    for (uint32_t c = 0u; c < nchats; ++c) chats.push_back({6u, 12000u + uint32_t(g() % 4000u)});
    banz::IdxMmeJobs      prev, prev_ctl;
    std::vector<uint32_t> prev_ends, prev_coarse;
    uint32_t              moved = 0u, moved_ctl = 0u, same_class = 0u, changes = 0u, changes_ctl = 0u;
    for (uint32_t step = 0u; step < 300u; ++step) {
        std::mt19937       tg(99u);  // one block layout every step
        banz::IdxMmeLaunch l = launch(tg, chats, 4u, 64u, 0u);
        l.table_width        = 128u;
        l.block_tables.resize(size_t(banz::idx_rows(l)) * l.table_width);
        for (uint32_t r = 0u; r < banz::idx_rows(l); ++r)
            for (uint32_t b = 0u; b < l.table_width; ++b) l.block_tables[size_t(r) * 128u + b] = int32_t((r / 6u) * 128u + b);
        if (cand) identity_cands(l, 1024u);
        std::vector<uint32_t> ends;
        for (uint32_t r = 0u; r < banz::idx_rows(l); ++r) ends.push_back(banz::idx_row_end(l, r));
        const std::vector<uint32_t> coarse = coarse_ends(l);
        const banz::IdxMmeJobs      j = steady(l), ctl = steady(l, false);
        check(j.ready, "steady records ready: " + j.why);
        if (step > 0u) {
            const bool fixed_moved = !same_records(j, prev);
            changes += fixed_moved ? 1u : 0u;
            moved += (fixed_moved && coarse == prev_coarse) ? 1u : 0u;
            changes_ctl += same_records(ctl, prev_ctl) ? 0u : 1u;
            if (ends == prev_ends) ++same_class, moved_ctl += same_records(ctl, prev_ctl) ? 0u : 1u;
        }
        prev = j, prev_ctl = ctl, prev_ends = ends, prev_coarse = coarse;
        for (Chat& c : chats) c.pos0 += 1u + uint32_t(g() % 6u);
    }
    const std::string what = std::to_string(nchats) + " chats" + (cand ? " with candidates" : "") + ": ";
    std::printf("%srecords changed %u of 299 steps (ks4 form %u, of them %u inside one 128 slot class of %u)\n",
                what.c_str(), changes, changes_ctl, moved_ctl, same_class);
    check(moved == 0u, what + "records moved " + std::to_string(moved) + " times inside one coarse class");
    check(changes * 8u < changes_ctl, what + "records change at most an eighth as often as the ks4 form");
    check(moved_ctl * 2u > same_class, what + "control: the plan's key rows moved " + std::to_string(moved_ctl) +
                                           " times in " + std::to_string(same_class) + " steps");
}

// A padding row that still holds a live chat's table (point_batch_tables leaves padding rows as they were) is never
// a key row; a key row keeps its candidate row.
void test_steady_rows() {
    std::mt19937       g(21u);
    // Each chat's last row starts a new candidate block (C 7,505 and 7,761): its list is one block longer.
    banz::IdxMmeLaunch l = launch(g, {{6u, 30014u}, {6u, 31038u}}, 4u, 64u, 3u);
    for (uint32_t p = 12u; p < 15u; ++p)
        std::copy_n(l.block_tables.begin(), l.table_width, l.block_tables.begin() + std::ptrdiff_t(size_t(p) * l.table_width));
    identity_cands(l, 1024u);
    const banz::IdxMmeJobs j = steady(l);
    bool ok = j.ready && !j.gathers.empty();
    for (size_t i = 0u; ok && i < j.gathers.size(); ++i) {
        const uint32_t k = j.gathers[i].key_row, first = k < 6u ? 0u : 6u;
        ok = (k == 5u || k == 11u) && banz::idx_mme_row_covers(l, k, first) && !banz::idx_mme_row_covers(l, first, k);
    }
    check(ok, "key rows: the last real row of each chat (it covers the chat's shorter candidate rows), never padding");
    banz::IdxMmeLaunch other = l;
    other.cand[5u * 1024u + 1u] = 7;  // not an identity row: keeps its own position, the others go coarse
    const banz::IdxMmeLaunch t = banz::idx_mme_coarse_launch(other, 1024u);
    check(t.positions[5] == l.positions[5] && t.positions[4] != l.positions[4] && (t.positions[4] + 1) % 4096 == 0,
          "coarse launch: identity rows move to their key tile end, other candidate rows stay");
}

}  // namespace

int main() {
    std::mt19937 g(1u);
    uint32_t     n = 0u;
    for (const uint32_t ratio : {1u, 2u, 4u}) {
        for (const uint32_t bsz : {64u, 128u}) {
            for (uint32_t i = 0u; i < 60u; ++i) {
                const uint32_t p = 1u + uint32_t(g() % 70000u), rows = 1u + uint32_t(g() % 6u);
                test_exact(g, {{rows, p}}, ratio, bsz, 6u - rows, n);
                const uint32_t p2 = 1u + uint32_t(g() % 70000u);
                test_exact(g, {{6u, p}, {6u, p2}}, ratio, bsz, 0u, n);
                const uint32_t edge = (1u + uint32_t(g() % 400u)) * 128u * ratio - 1u - uint32_t(g() % 6u);
                test_exact(g, {{6u, edge}}, ratio, bsz, 0u, n);
            }
        }
    }
    for (const uint32_t ratio : {1u, 2u, 4u}) {
        for (const uint32_t nchats : {12u, 16u, 24u}) {
            for (uint32_t i = 0u; i < 3u; ++i) {
                std::vector<Chat> many;
                for (uint32_t c = 0u; c < nchats; ++c) many.push_back({6u, 1u + uint32_t(g() % (60000u / ratio))});
                test_exact(g, many, ratio, 64u, 0u, n);
            }
        }
    }
    test_sig();
    test_bounds_real();
    test_refusals();
    test_control();
    test_steady_exact(g);
    for (const uint32_t nchats : {4u, 8u}) {
        test_steady_stable(g, nchats, false);
        test_steady_stable(g, nchats, true);
    }
    test_steady_rows();
    std::printf("%u launches; %d checks, %d failed\n", n, g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
