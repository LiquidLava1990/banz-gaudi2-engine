// Host test of the wide key search's executor call (banz/core/key_search/wide_exec.hpp): templates compiled once a
// shape, the score ops of a 48 row launch from the stable records (kernels, SRAM tile and dots, the bound arrays' VA),
// and the refusals that keep today's TPC score. The prepare and the launch need a card (the card session covers them).
#include "banz/core/key_search/wide_exec.hpp"
#include "banz/core/key_search/wide_run.hpp"

#include <cstdio>
#include <string>
#include <unordered_map>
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
constexpr uint64_t kTile  = 0x7f000000ULL;
constexpr uint64_t kDots  = kTile + (256u << 10u);
constexpr uint64_t kBound = 0x9000000ULL;

::ge::TpcLaunchParams bound48() {
    auto t = [](uint64_t va, uint32_t d0, uint32_t d1) {
        return banz::idx_exec_tensor(va, ::ge::kTpcDtBf16, d0, d1, d0);
    };
    ::ge::TpcLaunchParams p{};
    p.tensors = {t(0x2000000ULL, 128u, 8u * kRows), t(0x3000000ULL, 8u, kRows), t(0x4000000ULL, kRows, 1u),
                 t(0x1000000ULL, 256u, kRows),      t(0x5000000ULL, 128u, 64u), t(0x6000000ULL, 2048u, kRows),
                 t(0x7000000ULL, 16384u, kRows)};
    p.srfs = {4u, 1u, 0x3e000000u};
    return p;
}

std::vector<banz::core::IdxWideRow> rows8() {
    std::vector<banz::core::IdxWideRow> rows;
    for (int32_t c = 0; c < 8; ++c) {
        for (int32_t r = 0; r < 6; ++r) rows.push_back({c, 40020 + 100 * c + r});
    }
    return rows;
}

struct Fixture {
    ::ge::TpcLaunchParams               p    = bound48();
    std::vector<banz::core::IdxWideRow> rows = rows8();
    banz::IdxMmeLaunch                  l;
    banz::IdxMmeJobs                    j;
};

void build(Fixture& f) {
    wl::LaunchIn in{};
    in.bound  = &f.p;
    in.rows   = &f.rows;
    in.slots  = 16384u;
    in.heads  = 32u;
    in.world  = 4u;
    in.tables = [&f](uint64_t, uint32_t width, std::vector<int32_t>& out) {
        out.assign(size_t(width) * f.rows.size(), 0);
        for (size_t j = 0; j < f.rows.size(); ++j) {
            for (uint32_t b = 0; b < width; ++b) out[j * width + b] = f.rows[j].slot * 1000 + int32_t(b);
        }
        return true;
    };
    check(wl::make_launch(in, f.l).empty(), "launch built");
    std::string why;
    check(wl::stable_jobs(f.l, f.j, why) && why.empty(), "stable records built: " + why);
}

wl::ExecRes res() {
    wl::ExecRes r;
    r.kernels.gather = {0xA000ULL, 0x11ULL, false};
    r.kernels.reduce = {0xB000ULL, 0x22ULL, false};
    r.sram_tile      = kTile;
    r.sram_dots      = kDots;
    r.sram_win_base  = kTile;
    r.sram_win_bytes = 50329600ULL;
    return r;
}

void test_templates() {
    Fixture f;
    build(f);
    wl::TmplCache cache;
    std::vector<::ge::MmeDescriptorTemplate> t1, t2;
    std::string                              why;
    check(cache.get(f.j.shapes, t1, why) && t1.size() == f.j.shapes.size(), "a template a shape: " + why);
    const size_t compiled = cache.compiled();
    check(compiled == f.j.shapes.size(), "each shape compiled once");
    check(cache.get(f.j.shapes, t2, why) && cache.compiled() == compiled && t1 == t2, "second launch: no compile");
    std::vector<banz::IdxMmeShape> bad = {{300u, 1024u}};
    check(!cache.get(bad, t1, why) && !why.empty(), "a shape outside the engine refused: " + why);
}

void test_ops() {
    Fixture f;
    build(f);
    wl::TmplCache                            cache;
    std::vector<::ge::MmeDescriptorTemplate> tmpls;
    std::vector<::ge::ChainOpSpec>           ops;
    std::string                              why;
    const wl::ExecRes                        r = res();
    check(wl::score_ops(f.l, f.j, f.p, r, kBound, cache, tmpls, ops, why), "ops built: " + why);
    check(ops.size() == f.j.gathers.size() + f.j.mats.size() + f.j.reduces.size(), "one op a record");
    check(ops[0].engine_group == ::ge::kScalGroupTpc && ops[0].tpc.kernel_text_hbm_va == 0xA000ULL &&
              ops[0].tpc.srfs.size() == 6u && ops[0].tpc.srfs[3] == f.j.gathers[0].s_start + f.j.gathers[0].s_tile,
          "first op: the gather with its tile end as the limit");
    bool mats_ok = true, reduces_ok = true;
    for (const ::ge::ChainOpSpec& op : ops) {
        if (op.engine_group == ::ge::kScalGroupMme) {
            mats_ok = mats_ok && op.mme_tmpl >= tmpls.data() && op.mme_tmpl < tmpls.data() + tmpls.size() &&
                      op.mme_addr_b == kTile && op.mme_addr_c == kDots;
        } else if (op.tpc.kernel_text_hbm_va == 0xB000ULL) {
            const uint64_t va = wl::tensor_va(op.tpc.tensors[2]);
            reduces_ok = reduces_ok && va >= kBound && va < kBound + f.j.bounds.size() * 4u;
        }
    }
    check(mats_ok, "matrix jobs: their template, the SRAM tile and dots");
    check(reduces_ok, "reduces: bound arrays inside the ring slot");
    auto in_sram = f.p;
    in_sram.tensors[1] = banz::idx_exec_tensor(kDots + 64u, ::ge::kTpcDtBf16, 8u, kRows, 8u);
    check(!wl::score_ops(f.l, f.j, in_sram, r, kBound, cache, tmpls, ops, why) && ops.empty() &&
              why == "an input inside the executor's SRAM",
          "w inside the tile or dots: refused");
    auto q_sram = f.p;
    q_sram.tensors[0] = banz::idx_exec_tensor(kTile + (8ull << 20u), ::ge::kTpcDtBf16, 128u, 8u * kRows, 128u);
    // A template reads A at the op's VA, HBM or SRAM alike (the compiler reads no memory space option).
    check(wl::score_ops(f.l, f.j, q_sram, r, kBound, cache, tmpls, ops, why), "q in SRAM: ops built " + why);
    bool q_at_sram = false;
    for (const ::ge::ChainOpSpec& op : ops) q_at_sram = q_at_sram || op.mme_addr_a >= kTile + (8ull << 20u);
    std::vector<::ge::MmeDescriptorTemplate> th;
    check(q_at_sram && cache.get(f.j.shapes, th, why) && tmpls == th, "q in SRAM: same templates, A at q's SRAM VA");
    wl::ExecRes none = r;
    none.kernels.gather.text = 0ULL;
    check(!wl::score_ops(f.l, f.j, f.p, none, kBound, cache, tmpls, ops, why) && ops.empty() &&
              why.find("gather or reduce kernel not loaded") != std::string::npos,
          "no gather kernel: refused, " + why);
}

void test_sram_fits() {
    check(wl::exec_sram_fits(0x7f000000ULL, 0x7f000000ULL, 50329600ULL), "1.25 MiB at the window start fits");
    check(!wl::exec_sram_fits(0x7f000000ULL + 50329600ULL - (1ULL << 20u), 0x7f000000ULL, 50329600ULL),
          "past the window end refused");
    check(!wl::exec_sram_fits(0ULL, 0x7f000000ULL, 50329600ULL), "no SRAM base refused");
}

// The chain cache's victim: the least recently used chain last launched 2 or more steps ago, freed without a drain;
// only when every chain is that recent the least recently used one, after a drain.
void test_pick_victim() {
    std::unordered_map<uint64_t, wl::ChainEntry> c;
    check(!wl::pick_victim(c, 10u).found, "empty cache: nothing to free");
    c[1u].last_use = 5u, c[1u].last_step = 9u;  // launched last step: may still run
    c[2u].last_use = 7u, c[2u].last_step = 8u;  // two steps ago: idle
    c[3u].last_use = 6u, c[3u].last_step = 4u;  // idle, used before 2
    wl::Victim v = wl::pick_victim(c, 10u);
    check(v.found && v.key == 3u && !v.drain, "the least recently used idle chain, no drain");
    c.erase(3u);
    v = wl::pick_victim(c, 10u);
    check(v.found && v.key == 2u && !v.drain, "an idle chain goes before an older busy one, no drain");
    c.erase(2u);
    c[4u].last_use = 8u, c[4u].last_step = 10u;
    v = wl::pick_victim(c, 10u);
    check(v.found && v.key == 1u && v.drain, "all busy: the least recently used, after a drain");
}

}  // namespace

int main() {
    test_templates();
    test_ops();
    test_sram_fits();
    test_pick_victim();
    std::printf("dsv41_idx_wide_exec: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
