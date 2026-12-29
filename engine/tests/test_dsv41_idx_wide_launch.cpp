// Host test of the wide key search's launch building (banz/core/key_search/wide_launch.hpp): idx_score's bound
// tensors and SRFs, the step's rows and the host block tables into the executor's IdxMmeLaunch; candidate lists known
// on the host up to the candidate cap; refusals that keep today's TPC score; tile stable records and the prepared
// chain's key; the executor's score inputs; the bound arrays' step parity ring.
#include "banz/core/key_search/wide_launch.hpp"
#include "banz/core/key_search/idx_exec.hpp"
#include "banz/core/key_search/idx_score_mme_stable.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace {

int g_fail = 0;
int g_pass = 0;

void check(bool ok, const std::string& what) {
    if (ok) {
        ++g_pass;
        return;
    }
    ++g_fail;
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
}

namespace wl = banz::core::idx_wide;

constexpr uint32_t kRows  = 48u;
constexpr uint32_t kMb    = 256u;  // block table width: 16,384 compressed rows, 64K tokens at ratio 4
constexpr uint32_t kB     = 64u;   // compressed rows a pool block
constexpr uint32_t kMc    = 2048u;
constexpr uint64_t kBtVa  = 0x1000000ULL;

::ge::BlockTpcTensor t2(uint64_t va, uint32_t d0, uint32_t d1) {
    return banz::idx_exec_tensor(va, ::ge::kTpcDtBf16, d0, d1, d0);
}

// idx_score's bound launch: q, w, positions, block tables, keys [128, B, 1, N], cand [MC, R], scores [S, R].
::ge::TpcLaunchParams bound(uint32_t slots) {
    ::ge::TpcLaunchParams p{};
    p.tensors = {t2(0x2000000ULL, 128u, 8u * kRows), t2(0x3000000ULL, 8u, kRows), t2(0x4000000ULL, kRows, 1u),
                 t2(kBtVa, kMb, kRows), t2(0x5000000ULL, 128u, kB), t2(0x6000000ULL, kMc, kRows),
                 t2(0x7000000ULL, slots, kRows)};
    p.srfs = {4u, 1u, 0x3e000000u};
    return p;
}

std::vector<banz::core::IdxWideRow> rows8(int32_t base) {
    std::vector<banz::core::IdxWideRow> rows;
    for (int32_t c = 0; c < 8; ++c) {
        for (int32_t r = 0; r < 6; ++r) rows.push_back({c, base + 100 * c + r});
    }
    return rows;
}

// Host tables: row j of slot s holds pages s * 1000 + b.
wl::TableReader tables(const std::vector<banz::core::IdxWideRow>& rows) {
    return [rows](uint64_t va, uint32_t width, std::vector<int32_t>& out) {
        if (va != kBtVa) return false;
        out.assign(size_t(width) * rows.size(), -1);
        for (size_t j = 0; j < rows.size(); ++j) {
            for (uint32_t b = 0; b < width && rows[j].slot >= 0; ++b) {
                out[j * width + b] = rows[j].slot * 1000 + int32_t(b);
            }
        }
        return true;
    };
}

wl::LaunchIn launch_in(const std::vector<banz::core::IdxWideRow>& rows, const ::ge::TpcLaunchParams& p,
                       uint32_t slots) {
    wl::LaunchIn in{};
    in.bound  = &p;
    in.rows   = &rows;
    in.slots  = slots;
    in.heads  = 32u;
    in.world  = 4u;
    in.tables = tables(rows);
    return in;
}

::ge::TpcLaunchParams no_cand(::ge::TpcLaunchParams p) {
    p.srfs[1] = 0u;
    return p;
}

void test_launch_fields() {
    const auto rows = rows8(40000);
    const auto p    = bound(16384u);
    banz::IdxMmeLaunch l;
    const std::string why = wl::make_launch(launch_in(rows, p, 16384u), l);
    check(why.empty(), "launch built: " + why);
    check(l.world == 4u && l.index_heads == 32u && l.ratio == 4u && l.block_rows == kB && l.slots == 16384u,
          "world, heads, ratio, pool block rows from keys dim 1, slots");
    check(l.use_cand && l.cand_blocks == kMc && l.table_width == kMb, "candidates and table width from the tensors");
    check(l.positions.size() == kRows && l.positions[7] == 40101, "positions from the step rows");
    check(l.block_tables.size() == size_t(kRows) * kMb && l.block_tables[6 * kMb + 1] == 1001, "host tables by row");
    const uint32_t nb = ((40005u + 1u) / 4u + 7u) / 8u;
    check(l.cand.size() == size_t(kRows) * kMc && l.cand[5 * kMc + nb - 1u] == int32_t(nb - 1u) &&
              l.cand[5 * kMc + nb] == -1,
          "candidate list 0, 1, 2, ... up to the row's blocks, -1 after");
    const banz::IdxMmePlan plan = banz::plan_idx_score_mme(l, true, 128u);
    check(plan.ready && plan.groups.size() == 8u, "8 chats share keys within the chat: 8 groups");
}

void test_refusals() {
    auto rows = rows8(40000);
    const auto p = bound(16384u);
    banz::IdxMmeLaunch l;
    rows[3].position = 70000;  // past 2,048 candidate blocks at ratio 4 (65,536 tokens)
    check(wl::make_launch(launch_in(rows, p, 16384u), l) == "row past the candidate cap",
          "past the cap on a candidate layer: TPC score");
    const auto pn = no_cand(p);
    check(wl::make_launch(launch_in(rows, pn, 16384u), l).empty() && !l.use_cand && l.cand.empty(),
          "past the cap on a layer without candidates");
    const auto short_rows = rows8(40000);
    std::vector<banz::core::IdxWideRow> fewer(short_rows.begin(), short_rows.begin() + 40);
    check(wl::make_launch(launch_in(fewer, pn, 16384u), l) == "step rows do not match the launch",
          "rows of another launch refused");
    auto in = launch_in(short_rows, pn, 16384u);
    in.tables = [](uint64_t, uint32_t, std::vector<int32_t>&) { return false; };
    check(wl::make_launch(in, l) == "no host block table", "no host table refused");
    ::ge::TpcLaunchParams thin = pn;
    thin.tensors.resize(5u);
    check(wl::make_launch(launch_in(short_rows, thin, 16384u), l) == "bound launch is not idx_score's",
          "a launch without idx_score's tensors refused");
    ::ge::TpcLaunchParams fp4 = pn;
    fp4.tensors[4].dim_0_size = 64u;
    check(wl::make_launch(launch_in(short_rows, fp4, 16384u), l) == "keys not BF16", "FP4 keys refused");
}

// Records of a step at `base` tokens as the wide hook's stable_jobs builds them (core idx_mme_wide_jobs: rows at their
// key tile ends, real bounds, steady gathers).
banz::IdxMmeJobs jobs_at(int32_t base, const ::ge::TpcLaunchParams& p, banz::IdxMmeLaunch& l) {
    const auto rows = rows8(base);
    check(wl::make_launch(launch_in(rows, p, 16384u), l).empty(), "launch built at " + std::to_string(base));
    return banz::idx_mme_wide_jobs(l, 128u);
}

void test_stable_records() {
    const auto         p = bound(16384u);
    banz::IdxMmeLaunch l0, l1, l2;
    // At 40,020 every chat's rows stay inside their 128 slot ends one step on (at 40,000 chat 7's last key tile grows
    // from 960 to 1,024 slots a step later: new records, a new chain, as it should).
    const auto         j0 = jobs_at(40020, p, l0);
    const auto         j1 = jobs_at(40024, p, l1);  // every row's C one higher
    const auto         j2 = jobs_at(44100, p, l2);  // past a 1,024 slot key tile: more records
    check(j0.ready && j1.ready && j2.ready, "records ready");
    bool limits_at_tile_end = !j0.gathers.empty();
    for (const auto& g : j0.gathers) limits_at_tile_end = limits_at_tile_end && g.c_limit == g.s_start + g.s_tile;
    check(limits_at_tile_end, "gather limit at its tile end (the kernel zeroes missing pages, the reduce masks)");
    check(j0.bounds != j1.bounds, "the bounds move with the step");
    check(wl::jobs_key(j0, p, 3u, 9u) == wl::jobs_key(j1, p, 3u, 9u), "same records a step later: same chain key");
    // A step accepts 1 to 6 tokens, not one ratio: the chat's key row must not move with the position mod 4 (ks4).
    for (const int32_t d : {1, 2, 3}) {
        banz::IdxMmeLaunch ld;
        check(wl::jobs_key(jobs_at(40020 + d, p, ld), p, 3u, 9u) == wl::jobs_key(j0, p, 3u, 9u),
              "same tile class " + std::to_string(d) + " tokens on: same chain key");
    }
    check(wl::jobs_key(j0, p, 3u, 9u) != wl::jobs_key(j2, p, 3u, 9u), "more key tiles: another chain");
    check(wl::jobs_key(j0, p, 3u, 9u) != wl::jobs_key(j0, p, 4u, 9u), "the layer changes the key");
    check(wl::jobs_key(j0, p, 3u, 9u) != wl::jobs_key(j0, p, 3u, 10u), "the kernel epoch changes the key");
    auto q = p;
    q.tensors[6].base_addr_low += 0x100u;
    check(wl::jobs_key(j0, p, 3u, 9u) != wl::jobs_key(j0, q, 3u, 9u), "a bound tensor address changes the key");
}

void test_score_in() {
    const auto                p  = bound(16384u);
    const banz::IdxExecScoreIn in = wl::score_in(p);
    check(in.q_va == 0x2000000ULL && wl::tensor_va(in.w) == 0x3000000ULL && wl::tensor_va(in.block_tables) == kBtVa &&
              wl::tensor_va(in.keys) == 0x5000000ULL && wl::tensor_va(in.cand) == 0x6000000ULL &&
              wl::tensor_va(in.scores) == 0x7000000ULL && in.w_scale_bits == 0x3e000000u,
          "score inputs are idx_score's bound tensors and w_scale SRF");
}

void test_bounds_ring() {
    wl::BoundsRing ring(0x9000000ULL, 4096u, 2u);  // 2 slots a step parity of 4 KiB
    const std::vector<int32_t> a(48, 7), b(48, 9), big(2048, 1);
    bool        up = false;
    const auto  s0 = ring.place(10u, a, up);
    check(s0 == 0x9000000ULL && up, "first content of a step uploaded to slot 0 of its parity");
    check(ring.place(10u, a, up) == s0 && !up, "same content in the same step: no upload");
    const auto s1 = ring.place(10u, b, up);
    check(s1 == 0x9000000ULL + 4096u && up, "other content: next slot");
    check(ring.place(10u, std::vector<int32_t>(48, 3), up) == 0ULL, "slots of the parity full: refused");
    check(ring.place(11u, a, up) == 0x9000000ULL + 2u * 4096u && up, "next step: the other parity, uploaded again");
    check(ring.place(12u, b, up) == 0x9000000ULL && up, "two steps on: parity 0 reused from slot 0");
    check(ring.place(12u, big, up) == 0ULL, "content past a slot refused");
    check(ring.bytes() == 4u * 4096u, "ring bytes: 2 parities x 2 slots");
}

}  // namespace

int main() {
    test_launch_fields();
    test_refusals();
    test_stable_records();
    test_score_in();
    test_bounds_ring();
    std::printf("dsv41_idx_wide_launch: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
