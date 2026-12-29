// Host test of banz/core/key_search/idx_exec.hpp, the decode indexer executor: the score ops a set of records turns into (order, kinds,
// kernels, tensors, SRFs, matrix addresses and templates) and its refusals. No card.
#include "banz/core/key_search/idx_exec.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace {

int g_fail = 0, g_checks = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_fail;
        std::printf("FAIL %s\n", what.c_str());
    }
}

uint64_t va_of(const ::ge::BlockTpcTensor& t) { return (uint64_t(t.base_addr_high) << 32u) | t.base_addr_low; }

constexpr uint64_t kQ = 0x1000000ULL, kTile = 0x2000000ULL, kDots = 0x3000000ULL, kBounds = 0x4000000ULL;

// Six rows, 8 heads: two key tiles (1024 and 512 slots), two matrix jobs, two reduces and one fill.
banz::IdxMmeJobs jobs() {
    banz::IdxMmeJobs j;
    j.ready   = true;
    j.heads   = 8u;
    j.rows    = 6u;
    j.gathers = {{0u, 0u, 1024u, 1500u}, {0u, 1024u, 512u, 1500u}};
    j.shapes  = {{48u, 1024u}, {48u, 512u}};
    j.mats    = {{0u, 0u, 6u, {48u, 1024u}}, {1u, 0u, 6u, {48u, 512u}}};
    j.reduces = {{0u, 0u, 6u, 0u, 1024u, 0u, 0u}, {1u, 2u, 4u, 1024u, 256u, 256u, 1u},
                 {banz::kIdxMmeNoMat, 0u, 6u, 1536u, 128u, 0u, 0u}};
    j.bounds  = std::vector<int32_t>(12u, 1500);
    return j;
}

struct World {
    banz::IdxMmeLaunch                         l;
    banz::IdxExecScoreIn                       in;
    banz::IdxExecScratch                       s;
    banz::IdxExecKernels                       k;
    std::vector<::ge::MmeDescriptorTemplate>   tmpls = std::vector<::ge::MmeDescriptorTemplate>(2u);
};

void setup(World& w, bool cand) {
    w.l.ratio        = 1u;
    w.l.use_cand     = cand;
    w.in.q_va        = kQ;
    w.in.w           = banz::idx_exec_tensor(0x5000000ULL, ::ge::kTpcDtBf16, 8u, 6u, 8u);
    w.in.cand        = banz::idx_exec_tensor(0x6000000ULL, ::ge::kTpcDtInt32, 2048u, 6u, 2048u);
    w.in.scores      = banz::idx_exec_tensor(0x7000000ULL, ::ge::kTpcDtBf16, 2048u, 6u, 2048u);
    w.in.keys        = banz::idx_exec_tensor(0x8000000ULL, ::ge::kTpcDtBf16, 128u, 64u, 128u);
    w.in.w_scale_bits = 0x3E000000u;
    w.s.sram_tile    = kTile;
    w.s.sram_dots    = kDots;
    w.s.bounds       = kBounds;
    w.k.gather.text  = 0xA000ULL;
    w.k.reduce.text  = 0xB000ULL;
    w.k.tmpls        = &w.tmpls;
}

void test_order_and_fields() {
    World w;
    setup(w, false);
    const auto  j = jobs();
    std::string why;
    const auto  ops = banz::idx_exec_score_ops(w.l, j, w.in, w.s, w.k, &why);
    check(ops.size() == 7u, "seven ops: " + why);
    if (ops.size() != 7u) return;
    const uint8_t kinds[7] = {::ge::kScalGroupTpc, ::ge::kScalGroupMme, ::ge::kScalGroupTpc, ::ge::kScalGroupTpc,
                              ::ge::kScalGroupMme, ::ge::kScalGroupTpc, ::ge::kScalGroupTpc};
    for (size_t i = 0u; i < 7u; ++i) check(ops[i].engine_group == kinds[i], "op kind " + std::to_string(i));
    const auto& g1 = ops[3].tpc;
    check(g1.kernel_text_hbm_va == 0xA000ULL && g1.srfs == std::vector<uint32_t>{0u, 1024u, 512u, 1500u, 0u, 0u},
          "second gather SRFs");
    check(va_of(g1.tensors[3]) == kTile && g1.tensors[3].dim_1_size == 512u && g1.grid_size[0] == 512u,
          "gather writes the SRAM tile");
    check(ops[4].mme_tmpl == &w.tmpls[1] && ops[4].mme_addr_a == kQ && ops[4].mme_addr_b == kTile &&
              ops[4].mme_addr_c == kDots,
          "matrix job: template of its shape, q, tile, dots");
    const auto& r1 = ops[5].tpc;
    check(r1.kernel_text_hbm_va == 0xB000ULL && va_of(r1.tensors[0]) == kDots + (2u * 8u * 512u + 256u) * 4u,
          "reduce dots at its rows and column");
    check(r1.tensors[0].dim_0_size == 256u && r1.tensors[0].dim_1_stride == 512u && r1.tensors[0].dim_1_size == 32u,
          "reduce dots dims");
    check(va_of(r1.tensors[2]) == kBounds + 6u * 4u && va_of(r1.tensors[4]) == 0x7000000ULL, "reduce bounds, scores");
    check(r1.srfs == std::vector<uint32_t>{8u, 2u, 4u, 6u, 1024u, 256u, 1u, 0u, 0x3E000000u,
                                           banz::kIdxExecReducePosNvalid | banz::kIdxExecReduceDotsFp32},
          "reduce SRFs");
    check(r1.grid_size[0] == 8u && r1.box_size[0] == 1u, "reduce items");
    const auto& f = ops[6].tpc;
    check(f.srfs[9] == (banz::kIdxExecReducePosNvalid | banz::kIdxExecReduceFillNegInf) && f.srfs[4] == 1536u,
          "fill last, -inf without dots");
}

void test_candidates() {
    World w;
    setup(w, true);
    const auto ops = banz::idx_exec_score_ops(w.l, jobs(), w.in, w.s, w.k, nullptr);
    check(ops.size() == 7u && ops[0].tpc.srfs[5] == banz::kIdxExecGatherUseCand &&
              va_of(ops[0].tpc.tensors[2]) == 0x6000000ULL && va_of(ops[2].tpc.tensors[3]) == 0x6000000ULL &&
              ops[2].tpc.srfs[7] == 1u,
          "candidates reach gather and reduce");
}

void test_refusals() {
    World w;
    setup(w, false);
    auto        j = jobs();
    std::string why;
    j.ready = false;
    j.why   = "spread";
    check(banz::idx_exec_score_ops(w.l, j, w.in, w.s, w.k, &why).empty() && why.find("spread") != std::string::npos,
          "records not ready");
    j.ready = true;
    w.tmpls.pop_back();
    check(banz::idx_exec_score_ops(w.l, j, w.in, w.s, w.k, &why).empty() && why.find("templates") != std::string::npos,
          "template missing");
    w.tmpls.resize(2u);
    w.k.reduce.text = 0ULL;
    check(banz::idx_exec_score_ops(w.l, j, w.in, w.s, w.k, &why).empty() && why.find("kernel") != std::string::npos,
          "kernel missing");
    w.k.reduce.text = 0xB000ULL;
    w.s.sram_dots   = 0ULL;
    check(banz::idx_exec_score_ops(w.l, j, w.in, w.s, w.k, &why).empty() && why.find("scratch") != std::string::npos,
          "scratch missing");
}

// The pick of a 6 row launch at S slots: 10 phase launches over {P, R}, select's and emit's tensors and SRFs.
struct PickWorld {
    banz::IdxExecPickIn  in;
    banz::IdxExecScratch s;
    banz::IdxExecKernels k;
};

PickWorld pick_world(uint32_t rows, uint32_t slots) {
    PickWorld w;
    w.in.scores    = banz::idx_exec_tensor(0x7000000ULL, ::ge::kTpcDtBf16, slots, rows, slots);
    w.in.positions = banz::idx_exec_tensor(0x4000000ULL, ::ge::kTpcDtInt32, rows, 1u, rows);
    w.in.cand      = banz::idx_exec_tensor(0x6000000ULL, ::ge::kTpcDtInt32, 2048u, rows, 2048u);
    w.in.list      = banz::idx_exec_tensor(0x8000000ULL, ::ge::kTpcDtInt32, 1152u, rows, 1152u);
    w.in.mode = 0u, w.in.ratio = 4u, w.in.use_cand = 0u, w.in.topk = 512u, w.in.mc = 2048u, w.in.entry0 = 128u;
    w.in.voff = 128u;
    const banz::IdxExecSizes z = banz::idx_exec_sizes(slots, rows, banz::idx_pick_parts(rows), 0u);
    w.s.pick_state = 0x9000000ULL, w.s.pick_bits = 0xA000000ULL, w.s.pick_summ = 0xB000000ULL;
    w.s.pick_state_bytes = z.pick_state, w.s.pick_words_bytes = z.pick_words;
    w.k.pick.text        = 0xC000ULL;
    return w;
}

void test_pick() {
    PickWorld   w = pick_world(6u, 16384u);
    std::string why;
    const auto  ops = banz::idx_exec_pick_ops(w.in, w.s, w.k, 12u, &why);
    check(ops.size() == banz::kIdxPickPhases, "ten phase launches: " + why);
    if (ops.size() != banz::kIdxPickPhases) return;
    const uint32_t W = 64u * 16u;
    for (uint32_t ph = 0u; ph < banz::kIdxPickPhases; ++ph) {
        const auto& t = ops[ph].tpc;
        check(ops[ph].engine_group == ::ge::kScalGroupTpc && t.kernel_text_hbm_va == 0xC000ULL, "pick kernel");
        check(t.srfs == std::vector<uint32_t>{0u, 4u, 0u, 512u, 2048u, 128u, 128u, ph}, "pick SRFs and phase");
        check(t.grid_size[0] == 4u && t.grid_size[1] == 6u && t.box_size[0] == 1u && t.box_size[1] == 1u,
              "index space {P, R}, one member a part and row");
        check(t.tensors.size() == 7u && va_of(t.tensors[0]) == 0x7000000ULL && va_of(t.tensors[1]) == 0x4000000ULL &&
                  va_of(t.tensors[2]) == 0x6000000ULL && va_of(t.tensors[3]) == 0x9000000ULL &&
                  va_of(t.tensors[4]) == 0xA000000ULL && va_of(t.tensors[5]) == 0xB000000ULL &&
                  va_of(t.tensors[6]) == 0x8000000ULL,
              "tensors scores, positions, cand, state, bits, summ, list");
        check(t.tensors[3].dim_0_size == 64u && t.tensors[3].dim_1_size == banz::kIdxPickStateWords &&
                  t.tensors[3].dim_2_size == 4u && t.tensors[3].dim_3_size == 6u && t.tensors[4].dim_0_size == W &&
                  t.tensors[4].dim_1_size == 6u && t.tensors[5].dim_0_size == W,
              "state [64, 36, P, R], words [W, R]");
        check(ops[ph].wait_before == ::ge::ChainBarrierMode::kWaitAll, "each phase waits on the one before");
    }
    check(banz::idx_exec_pick_ops(pick_world(12u, 16384u).in, pick_world(12u, 16384u).s, w.k, 12u, &why).size() ==
              banz::kIdxPickPhases,
          "12 rows taken at the default cap");
    check(banz::idx_exec_pick_ops(pick_world(18u, 16384u).in, pick_world(18u, 16384u).s, w.k, 12u, &why).empty() &&
              why.find("rows") != std::string::npos,
          "18 rows refused above the cap");
    PickWorld small = pick_world(6u, 16384u);
    small.s.pick_words_bytes /= 2u;
    check(banz::idx_exec_pick_ops(small.in, small.s, small.k, 12u, &why).empty(), "small word scratch refused");
    PickWorld nok = pick_world(6u, 16384u);
    nok.k.pick.text = 0u;
    check(banz::idx_exec_pick_ops(nok.in, nok.s, nok.k, 12u, &why).empty(), "pick kernel missing refused");
    PickWorld odd = pick_world(6u, 16100u);
    check(banz::idx_exec_pick_ops(odd.in, odd.s, odd.k, 12u, &why).empty(), "slots not a multiple of 128 refused");
}

}  // namespace

int main() {
    test_order_and_fields();
    test_candidates();
    test_refusals();
    test_pick();
    std::printf("%d checks, %d failed\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
