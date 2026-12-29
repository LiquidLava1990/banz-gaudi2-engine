// The attention's shard decision (engine/include/banz/core/key_search/rows_split_chain.hpp): which rows of a key index
// layer's list each card builds. Checks: the lifted work weighted cut equals the loop it came from on random and edge
// row sets at 1, 2, 4 and 8 cards (cuts rise, cover every chunk, each card at least one chunk); refusals (no cards, too
// many cards, too few chunks, too many chunks); the rows of a card follow its chunks and the last card ends at the real
// rows; shard_plan gives the attention's former gate, scan, take and cut at 1, 2, 4 and 8 cards over random pieces, with
// each gate refusal named; the attention file calls the core cut (the file path is the argument).
// Usage: test_core_rows_split_chain <attention file>
#include "banz/core/key_search/rows_split_chain.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

namespace ks = banz::core::key_search;

constexpr uint32_t kQ = 64u;
constexpr uint32_t kW = 8u;

int g_checks   = 0;
int g_failures = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (ok) return;
    ++g_failures;
    std::printf("FAIL %s\n", what.c_str());
}

// The cut as the attention wrote it before the lift (reference only).
std::array<uint32_t, kW + 1u> reference_cuts(const std::vector<int32_t>& sm, uint32_t eff_rows, uint32_t bq,
                                             uint32_t world, int32_t w_chk, int32_t list_width) {
    const uint32_t nqc = (eff_rows + bq - 1u) / bq;
    std::array<uint64_t, kQ + 1u> pref{};
    for (uint32_t qc = 0u; qc < nqc; ++qc) {
        const uint32_t q0   = qc * bq;
        const uint32_t q1   = std::min(q0 + bq, eff_rows);
        uint64_t       w_qc = 1ULL;
        for (uint32_t q = q0; q < q1; ++q) {
            const int32_t kvl = sm[size_t(q) * 4u + 0u];
            const int32_t qp  = sm[size_t(q) * 4u + 1u];
            if (qp >= 0 && kvl > w_chk) {
                const int32_t sc = std::min<int32_t>(sm[size_t(q) * 4u + 3u], list_width);
                const int32_t ce = std::min(sc, kvl) - w_chk;
                if (ce > 0) w_qc += static_cast<uint64_t>(ce);
            }
        }
        pref[qc + 1u] = pref[qc] + w_qc;
    }
    const uint64_t                tot_w = pref[nqc];
    std::array<uint32_t, kW + 1u> cuts{};
    cuts[world] = nqc;
    for (uint32_t r = 1u; r < world; ++r) {
        const uint64_t tgt       = (tot_w * uint64_t(r)) / uint64_t(world);
        const uint32_t lo        = cuts[r - 1u] + 1u;
        const uint32_t hi        = nqc - (world - r);
        uint32_t       best_qc   = lo;
        uint64_t       best_diff = (pref[lo] >= tgt) ? (pref[lo] - tgt) : (tgt - pref[lo]);
        for (uint32_t qc = lo + 1u; qc <= hi; ++qc) {
            const uint64_t diff = (pref[qc] >= tgt) ? (pref[qc] - tgt) : (tgt - pref[qc]);
            if (diff < best_diff) {
                best_diff = diff;
                best_qc   = qc;
            }
        }
        cuts[r] = best_qc;
    }
    return cuts;
}

// Seq meta of one prompt piece: 4 ints a row (keys, position, unused, list slots), history `hist` before row 0.
std::vector<int32_t> piece_meta(uint32_t rows, uint32_t hist, uint32_t ratio, uint32_t pad_rows, std::mt19937& rng) {
    std::vector<int32_t> sm(size_t(rows) * 4u, 0);
    std::uniform_int_distribution<int32_t> slots(64, 640);
    for (uint32_t q = 0u; q < rows; ++q) {
        const bool pad      = q >= rows - pad_rows;
        sm[q * 4u + 0u]     = static_cast<int32_t>((hist + q + 1u) / ratio);
        sm[q * 4u + 1u]     = pad ? -1 : static_cast<int32_t>(hist + q);
        sm[q * 4u + 3u]     = slots(rng);
    }
    return sm;
}

ks::ShardCutIn cut_in(const std::vector<int32_t>& sm, uint32_t eff_rows, uint32_t bq, uint32_t world, int32_t window,
                      int32_t list_width) {
    ks::ShardCutIn in;
    in.seq_meta   = sm.data();
    in.eff_rows   = eff_rows;
    in.bq         = bq;
    in.world      = world;
    in.window     = window;
    in.list_width = list_width;
    return in;
}

void test_cut_equal() {
    std::mt19937 rng(7u);
    int          compared = 0;
    for (uint32_t world : {1u, 2u, 4u, 8u}) {
        for (uint32_t hist : {0u, 2048u, 12288u, 38912u, 120000u}) {
            for (uint32_t bq : {32u, 64u, 128u}) {
                for (uint32_t pad : {0u, 7u, 300u}) {
                    const uint32_t rows = 2048u;
                    if (rows / bq > kQ) continue;
                    const auto sm = piece_meta(rows, hist, 4u, pad, rng);
                    ks::ShardCuts<kQ, kW> got;
                    const bool ok = ks::work_weighted_cuts(cut_in(sm, rows, bq, world, 128, 640), got);
                    const auto ref = reference_cuts(sm, rows, bq, world, 128, 640);
                    const std::string tag = "w" + std::to_string(world) + " h" + std::to_string(hist) + " bq" +
                                            std::to_string(bq) + " pad" + std::to_string(pad);
                    check(ok, "cut planned " + tag);
                    bool same = got.world == world && got.chunks == (rows + bq - 1u) / bq;
                    for (uint32_t r = 0u; r <= world; ++r) same = same && got.cuts[r] == ref[r];
                    check(same, "cut equals the attention loop " + tag);
                    bool rising = got.cuts[0] == 0u && got.cuts[world] == got.chunks;
                    for (uint32_t r = 0u; r < world; ++r) rising = rising && got.cuts[r + 1u] > got.cuts[r];
                    check(rising, "every card at least one chunk, all chunks covered " + tag);
                    const ks::RowSpan last = ks::shard_rows(got, world - 1u, bq, rows);
                    check(last.r1 == rows, "last card ends at the real rows " + tag);
                    ++compared;
                }
            }
        }
    }
    check(compared >= 150, "cases compared " + std::to_string(compared));
}

void test_cut_refusals() {
    std::mt19937 rng(3u);
    const auto   sm = piece_meta(2048u, 4096u, 4u, 0u, rng);
    ks::ShardCuts<kQ, kW> c;
    check(!ks::work_weighted_cuts(cut_in(sm, 2048u, 128u, 0u, 128, 640), c), "world 0 refused");
    check(!ks::work_weighted_cuts(cut_in(sm, 2048u, 128u, 9u, 128, 640), c), "world past the cap refused");
    check(!ks::work_weighted_cuts(cut_in(sm, 256u, 128u, 4u, 128, 640), c), "fewer chunks than cards refused");
    check(!ks::work_weighted_cuts(cut_in(sm, 2048u, 16u, 4u, 128, 640), c), "chunks past the cap refused");
    ks::ShardCutIn none = cut_in(sm, 2048u, 128u, 4u, 128, 640);
    none.seq_meta       = nullptr;
    check(!ks::work_weighted_cuts(none, c), "no seq meta refused");
    check(c.world == 0u, "a refusal leaves no cut");
}

void test_rows_of_cards() {
    std::mt19937 rng(11u);
    const auto   sm = piece_meta(2000u, 30000u, 4u, 0u, rng);
    ks::ShardCuts<kQ, kW> c;
    check(ks::work_weighted_cuts(cut_in(sm, 2000u, 128u, 4u, 128, 640), c), "2,000 rows planned");
    uint32_t next = 0u;
    for (uint32_t r = 0u; r < 4u; ++r) {
        const ks::RowSpan s = ks::shard_rows(c, r, 128u, 2000u);
        check(s.r0 == next && !s.empty(), "card " + std::to_string(r) + " follows the one before");
        check(s.r0 == c.cuts[r] * 128u, "card " + std::to_string(r) + " starts at its chunk");
        next = s.r1;
    }
    check(next == 2000u, "the cards cover the real rows once");
    check(ks::shard_rows(c, 4u, 128u, 2000u).empty(), "a card past the world has no rows");
}

// The attention's one pass scan before the lift (reference only): rows past the window, their first and last row,
// largest keys and compressed count, and whether every such row reads all its compressed keys (no list needed).
struct RefScan {
    bool     needs_bt = false, dense = false;
    int32_t  max_kvl = 0, max_cc = 0;
    uint32_t first_bt = 0u, last_bt = 0u;
};

RefScan reference_scan(const std::vector<int32_t>& sm, uint32_t eff_rows, const ks::ShardScanIn& p) {
    RefScan  o;
    o.first_bt = eff_rows;
    const int32_t w_chk = p.window;
    bool chk_dense = p.dense_emit && w_chk > 0;
    const bool r_p2 = (p.idx_ratio > 0u) && ((p.idx_ratio & (p.idx_ratio - 1u)) == 0u);
    uint32_t r_sh = 0u;
    if (r_p2) { while ((1u << r_sh) < p.idx_ratio) ++r_sh; }
    for (uint32_t q = 0u; q < eff_rows; ++q) {
        const int32_t kvl = sm[size_t(q) * 4u + 0u];
        const int32_t qp  = sm[size_t(q) * 4u + 1u];
        if (kvl > o.max_kvl) o.max_kvl = kvl;
        if (kvl > w_chk) {
            o.needs_bt = true;
            if (qp >= 0) {
                if (q < o.first_bt) o.first_bt = q;
                o.last_bt = q;
                const int32_t c_cnt = kvl - w_chk;
                if (c_cnt > o.max_cc) o.max_cc = c_cnt;
                if (chk_dense) {
                    const int32_t sc = std::min<int32_t>(sm[size_t(q) * 4u + 3u], p.list_width);
                    const int32_t c_pos = r_p2 ? ((qp + 1) >> r_sh) : ((qp + 1) / static_cast<int32_t>(p.idx_ratio));
                    if (c_cnt != c_pos || c_cnt > static_cast<int32_t>(p.idx_topk) || c_cnt > (sc - w_chk) ||
                        c_cnt > static_cast<int32_t>(p.idx_full_slots)) {
                        chk_dense = false;
                    } else if (p.idx_use_cand) {
                        const uint32_t nb = (static_cast<uint32_t>(c_cnt) + 7u) / 8u;
                        if (nb > p.idx_cand_mc || (nb * 8u) > p.idx_full_slots ||
                            static_cast<uint32_t>(c_cnt) > p.idx_cand_src_slots) {
                            chk_dense = false;
                        }
                    }
                }
            }
        }
    }
    if (!o.needs_bt || o.first_bt >= eff_rows) chk_dense = false;
    o.dense = chk_dense;
    return o;
}

// Seq meta whose keys count the window plus the compressed keys (as the dense path expects).
std::vector<int32_t> window_meta(uint32_t rows, uint32_t hist, uint32_t ratio, int32_t window, uint32_t pad_rows,
                                 bool bend, std::mt19937& rng) {
    std::vector<int32_t> sm(size_t(rows) * 4u, 0);
    std::uniform_int_distribution<int32_t> jitter(0, 3);
    for (uint32_t q = 0u; q < rows; ++q) {
        const int32_t pos = static_cast<int32_t>(hist + q);
        const int32_t c   = (pos + 1) / static_cast<int32_t>(ratio);
        sm[q * 4u + 0u]   = window + c + (bend ? jitter(rng) : 0);
        sm[q * 4u + 1u]   = q >= rows - pad_rows ? -1 : pos;
        sm[q * 4u + 3u]   = window + std::min(c, 512);
    }
    return sm;
}

void test_scan_equal() {
    std::mt19937 rng(5u);
    int          compared = 0;
    for (uint32_t hist : {0u, 100u, 1500u, 2048u, 6000u, 38912u}) {
        for (bool dense_emit : {false, true}) {
            for (bool cand : {false, true}) {
                for (bool bend : {false, true}) {
                    for (uint32_t ratio : {4u, 3u}) {
                        const uint32_t rows = 2048u;
                        const auto sm = window_meta(rows, hist, ratio, 128, 9u, bend, rng);
                        ks::ShardScanIn p;
                        p.seq_meta = sm.data();
                        p.eff_rows = rows;
                        p.window = 128;
                        p.list_width = 640;
                        p.dense_emit = dense_emit;
                        p.idx_ratio = ratio;
                        p.idx_topk = 512u;
                        p.idx_full_slots = 16384u;
                        p.idx_use_cand = cand;
                        p.idx_cand_mc = 2048u;
                        p.idx_cand_src_slots = 16384u;
                        const ks::ShardScan got = ks::shard_scan(p);
                        const RefScan ref = reference_scan(sm, rows, p);
                        const std::string tag = "h" + std::to_string(hist) + " d" + std::to_string(dense_emit) +
                                                " c" + std::to_string(cand) + " b" + std::to_string(bend) + " r" +
                                                std::to_string(ratio);
                        check(got.needs_bt == ref.needs_bt && got.dense == ref.dense && got.max_kvl == ref.max_kvl &&
                                  got.max_cc == ref.max_cc && got.first_bt == ref.first_bt && got.last_bt == ref.last_bt,
                              "scan equals the attention's " + tag);
                        ++compared;
                    }
                }
            }
        }
    }
    check(compared == 96, "scan cases " + std::to_string(compared));
    std::vector<int32_t> none(2048u * 4u, 0);
    ks::ShardScanIn p;
    p.seq_meta = none.data();
    p.eff_rows = 2048u;
    p.window = 128;
    const ks::ShardScan s = ks::shard_scan(p);
    check(!s.needs_bt && !s.dense && s.first_bt == 2048u, "rows inside the window need no list");
    ks::ShardScanIn nul;
    nul.eff_rows = 8u;
    check(!ks::shard_scan(nul).needs_bt, "no seq meta scans nothing");
}

void test_shard_take() {
    ks::ShardScan s;
    s.needs_bt = true;
    s.first_bt = 0u;
    s.max_kvl  = 9000;
    ks::ShardTakeIn t;
    t.eff_rows = 2048u;
    t.world    = 4u;
    t.bq       = 128u;
    t.deep_bq  = 256u;
    t.deep_usable = true;
    t.plan_rows = 2048u;
    t.deep_kv_min = 8192;
    check(ks::shard_bq(s, t) == 256u, "deep chunk rows past the deep key floor");
    t.bq_override = true;
    check(ks::shard_bq(s, t) == 128u, "an override keeps the plain chunk rows");
    t.bq_override = false;
    t.plan_rows   = 128u;
    check(ks::shard_bq(s, t) == 128u, "short plans keep the plain chunk rows");
    t.plan_rows = 2048u;
    check(ks::shard_take(s, t, 64u), "2,048 rows at 256 a chunk: 8 chunks, taken");
    s.dense = true;
    check(!ks::shard_take(s, t, 64u), "dense compressed path: no shard");
    s.dense    = false;
    s.needs_bt = false;
    check(!ks::shard_take(s, t, 64u), "no rows past the window: no shard");
    s.needs_bt = true;
    t.eff_rows = 600u;
    check(!ks::shard_take(s, t, 64u), "3 chunks under max(world, 4): no shard");
    t.eff_rows = 2048u;
    t.bq       = 16u;
    t.deep_usable = false;
    check(!ks::shard_take(s, t, 64u), "128 chunks past the cap: no shard");
    s.first_bt = 2048u;
    t.bq       = 128u;
    check(!ks::shard_take(s, t, 64u), "first row past the window outside the rows: no shard");
}

// One prompt piece of one chat: `rows` rows from position `pos0`, keys = position + 1, list slots `slots`.
std::vector<int32_t> chat_meta(uint32_t rows, int32_t pos0, int32_t slots, uint32_t pad) {
    std::vector<int32_t> sm(size_t(rows) * 4u, 0);
    for (uint32_t q = 0u; q < rows; ++q) {
        const bool real = q + pad < rows;
        sm[size_t(q) * 4u + 0u] = real ? pos0 + int32_t(q) + 1 : 0;
        sm[size_t(q) * 4u + 1u] = real ? pos0 + int32_t(q) : -1;
        sm[size_t(q) * 4u + 3u] = slots;
    }
    return sm;
}

ks::ShardPlanIn plan_in(const std::vector<int32_t>& sm, uint32_t rows, uint32_t world, uint32_t rank, uint32_t bq) {
    ks::ShardPlanIn in;
    in.build_on        = true;
    in.have_row_slots  = true;
    in.has_list        = true;
    in.max_ranks       = kW;
    in.rank            = rank;
    in.max_chunks      = kQ;
    in.scan.seq_meta   = sm.data();
    in.scan.eff_rows   = rows;
    in.scan.window     = 128;
    in.scan.list_width = 512;
    in.take.eff_rows   = rows;
    in.take.world      = world;
    in.take.bq         = bq;
    return in;
}

// The attention's sequence before the lift: scan, take, cut (reference).
bool reference_plan(const ks::ShardPlanIn& in, ks::RowSpan& rows) {
    const ks::ShardScan s = ks::shard_scan(in.scan);
    if (!ks::shard_take(s, in.take, in.max_chunks)) return false;
    ks::ShardCutIn c;
    c.seq_meta   = in.scan.seq_meta;
    c.eff_rows   = in.take.eff_rows;
    c.bq         = ks::shard_bq(s, in.take);
    c.world      = in.take.world;
    c.window     = in.scan.window;
    c.list_width = in.scan.list_width;
    ks::ShardCuts<kQ, kW> cuts;
    if (!ks::work_weighted_cuts(c, cuts)) return false;
    rows = ks::shard_rows(cuts, in.rank, c.bq, c.eff_rows);
    return true;
}

void test_shard_plan_equal() {
    std::mt19937 rng(7u);
    int          taken = 0;
    for (uint32_t world : {1u, 2u, 4u, 8u}) {
        for (int it = 0; it < 60; ++it) {
            const uint32_t rows = 64u * (1u + rng() % 32u);
            const int32_t  pos0 = int32_t(rng() % 120000u);
            const uint32_t pad  = rng() % 3u == 0u ? rng() % 64u : 0u;
            const auto     sm   = chat_meta(rows, pos0, 512 + int32_t(rng() % 4096u), pad);
            const uint32_t bq   = rng() % 2u == 0u ? 64u : 128u;
            uint32_t       next = 0u;
            for (uint32_t rank = 0u; rank < world; ++rank) {
                const ks::ShardPlanIn in = plan_in(sm, rows, world, rank, bq);
                ks::RowSpan           ref{};
                const bool            want = reference_plan(in, ref);
                const ks::ShardPlan   p    = ks::shard_plan<kQ, kW>(in);
                check(p.taken == want && p.scanned, "plan taken as the attention, world " + std::to_string(world));
                if (!want) continue;
                ++taken;
                check(p.rows.r0 == ref.r0 && p.rows.r1 == ref.r1, "plan rows equal the attention's cut");
                check(p.rows.r0 == next, "cards' rows follow each other");
                next = p.rows.r1;
            }
            const ks::ShardPlan last = ks::shard_plan<kQ, kW>(plan_in(sm, rows, world, world - 1u, bq));
            if (last.taken) check(last.rows.r1 == rows, "the last card ends at the real rows");
        }
    }
    check(taken > 100, "many pieces take shards (" + std::to_string(taken) + ")");
}

void test_shard_gate() {
    const auto sm   = chat_meta(2048u, 40000, 4096, 0u);
    auto       base = plan_in(sm, 2048u, 4u, 1u, 64u);
    auto       off  = [&](auto&& edit, const char* name) {
        ks::ShardPlanIn in = base;
        edit(in);
        const ks::ShardPlan p = ks::shard_plan<kQ, kW>(in);
        check(!p.taken && !p.scanned && std::strlen(p.why) > 0u, std::string("gate refuses: ") + name);
    };
    off([](ks::ShardPlanIn& in) { in.build_on = false; }, "build off");
    off([](ks::ShardPlanIn& in) { in.take.world = 16u; }, "too many cards");
    off([](ks::ShardPlanIn& in) { in.rank = 4u; }, "rank outside");
    off([](ks::ShardPlanIn& in) { in.take.eff_rows = 32u; }, "under 64 rows");
    off([](ks::ShardPlanIn& in) { in.have_row_slots = false; }, "no row slots");
    off([](ks::ShardPlanIn& in) { in.has_list = false; }, "no list");
    off([](ks::ShardPlanIn& in) { in.scan.seq_meta = nullptr; }, "no seq meta");
    const ks::ShardPlan ok = ks::shard_plan<kQ, kW>(base);
    check(ok.taken && ok.rows.rows() > 0u && ok.bq == 64u, "a 40K piece takes shards");
    const auto     short_sm = chat_meta(2048u, 0, 4096, 0u);
    auto           in2      = plan_in(short_sm, 2048u, 4u, 0u, 64u);
    in2.scan.window         = 4096;
    const ks::ShardPlan no  = ks::shard_plan<kQ, kW>(in2);
    check(!no.taken && no.scanned, "no row past the window: scanned, not taken");
}

std::string read_file(const char* path) {
    std::ifstream f(path);
    std::stringstream s;
    s << f.rdbuf();
    return s.str();
}

void test_hook_points(const char* attn) {
    const std::string a = read_file(attn);
    check(!a.empty(), "attention file read");
    // The scan, take and cut reach the attention through the core shard_plan (rows_split_chain.hpp), one call.
    check(a.find("::shard_plan<") != std::string::npos, "attention scans, decides and cuts with the core shard_plan");
    check(a.find("tot_w * uint64_t(r)") == std::string::npos, "the old cut loop is gone from the attention");
    check(a.find("chk_first_bt") == std::string::npos, "the old scan is gone from the attention");
}

}  // namespace

int main(int argc, char** argv) {
    test_cut_equal();
    test_cut_refusals();
    test_rows_of_cards();
    test_scan_equal();
    test_shard_take();
    test_shard_plan_equal();
    test_shard_gate();
    if (argc > 1) {
        test_hook_points(argv[1]);
    } else {
        check(false, "attention file argument");
    }
    std::printf("test_core_rows_split_chain: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
