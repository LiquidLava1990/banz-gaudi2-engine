// Hook test of the Direct Decode score on the matrix engine (banz/core/direct/index_scores.hpp). Run twice by CTest:
// switch unset (off: nothing noted, allocated, put or launched, the TPC idx_score stays) and BANZ_DECODE_IDX_MME=1
// (on: the score ops in place of idx_score, real bounds put each step, one signature a tile class, refusals keep the
// TPC; with BANZ_DECODE_IDX_MME_MAX_ROWS under the 6 rows of a step, every step keeps idx_score). Both runs check the SRAM layout: the key tile and dots placed above every region of the 1 to 6 row bucket
// (attention and RMW layouts, ping-pong banks, the step driver's tile buffers) inside Gaudi 2's window, and the
// hook points in tools/banz_dsv41_session.hpp.
#include "banz/core/direct/index_scores.hpp"
#include "banz_dsv41_direct_decode.hpp"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <initializer_list>
#include <sstream>
#include <string>
#include <vector>

#include "banz/contracts.hpp"
#include "banz/dsv41_driver.hpp"
#include "banz/sram_arena.hpp"

namespace {

namespace dw = banz::dsv41;

int g_fail = 0, g_pass = 0;

void check(bool ok, const std::string& what) {
    if (ok) {
        ++g_pass;
        return;
    }
    ++g_fail;
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
}

constexpr uint64_t kWin = 0x1000fffffd000000ULL;

bool overlaps(uint64_t a, uint64_t an, uint64_t b, uint64_t bn) { return a < b + bn && b < a + an; }

// The live SRAM regions of an EP4 Direct Decode bucket of `rows` on the whole window.
std::vector<dw::SramRegion> bucket_regions(uint32_t rows, dw::DirectDecodeBucketState& bs) {
    const dw::DirectDecodeDims d{};
    std::string                err;
    check(dw::DirectDecodeAttnSramLayout::build(kWin, ge::kSramTotalBytes, rows, d, bs.attn_sram, &err),
          "attention layout of " + std::to_string(rows) + " rows: " + err);
    check(dw::DirectDecodeRmwSramLayout::build(kWin, ge::kSramTotalBytes, dw::kDirectDecodeCapLarge, d, bs.rmw_sram,
                                               &err),
          "RMW layout: " + err);
    check(dw::Ep4PingPongSramLayout::build(kWin, ge::kSramTotalBytes, bs.attn_sram, bs.ep4_pp_binding.sram, &err) &&
              bs.ep4_pp_binding.sram.disjoint_from_attn,
          "ping-pong banks behind the attention layout: " + err);
    uint64_t tile = 0u;
    check(banz::dsv41::tile_buffer_bytes(ge::kSramTotalBytes, tile, &err) && tile == 23ull << 20u,
          "driver tiles of 23 MiB as live: " + err);
    ge::SramArena arena(kWin, ge::kSramTotalBytes);
    std::vector<std::pair<uint64_t, uint64_t>> tiles;
    for (int i = 0; i < 2; ++i) tiles.push_back({arena.alloc(tile).value_or(0u), tile});
    return dw::dd_idx_live_regions(bs, kWin, tiles);
}

void test_sram_layout() {
    for (uint32_t rows = 1u; rows <= 6u; ++rows) {
        for (const uint32_t heads : {8u, 32u}) {
            dw::DirectDecodeBucketState       bs;
            const std::vector<dw::SramRegion> live = bucket_regions(rows, bs);
            const dw::DdIdxSram s = dw::dd_idx_sram_place(kWin, ge::kSramTotalBytes, live, rows * heads);
            check(s.why.empty() && s.end <= kWin + ge::kSramTotalBytes && s.dots == s.tile + dw::kDdIdxTileBytes,
                  "placed at " + std::to_string(rows) + " rows x " + std::to_string(heads) + " heads: " + s.why);
            bool clear = true;
            for (const dw::SramRegion& g : live) clear = clear && !overlaps(s.tile, s.end - s.tile, g.addr, g.bytes);
            check(clear && live.size() > 40u, "tile and dots overlap no live region (" + std::to_string(live.size()) +
                                                  " regions)");
            if (rows == 6u)
                std::printf("rows 6 x %u heads: %llu B placed, %llu B left above it\n", heads,
                            (unsigned long long)(s.end - s.tile),
                            (unsigned long long)(kWin + ge::kSramTotalBytes - s.end));
        }
    }
    dw::DirectDecodeBucketState bs;
    std::vector<dw::SramRegion> live = bucket_regions(6u, bs);
    live.push_back({"planted_top", kWin + ge::kSramTotalBytes - 4096u, 4096u});
    check(!dw::dd_idx_sram_place(kWin, ge::kSramTotalBytes, live, 48u).why.empty(), "control: a top region refuses");
}

::ge::BlockTpcTensor tensor(uint64_t va, ::ge::TpcTensorDataType dt, uint32_t d0, uint32_t d1, uint32_t d2 = 1u) {
    ::ge::BlockTpcTensor t = banz::idx_exec_tensor(va, dt, d0, d1, d0);
    t.dim_2_size           = d2;
    t.dim_2_stride         = d0 * d1;
    return t;
}

// idx_score of a 6 row launch on EP4: q, w, positions, tables, keys, cand, scores; SRFs ratio, use_cand, w_scale.
::ge::TpcLaunchParams bound(uint32_t slots, uint32_t use_cand, uint64_t q_va = 0x2000000ULL) {
    ::ge::TpcLaunchParams p{};
    p.tensors = {tensor(q_va, ::ge::kTpcDtBf16, 128u, 8u, 6u),          tensor(0x3000000ULL, ::ge::kTpcDtBf16, 8u, 6u),
                 tensor(0x4000000ULL, ::ge::kTpcDtInt32, 6u, 1u),       tensor(0x1000000ULL, ::ge::kTpcDtInt32, 256u, 6u),
                 tensor(0x5000000ULL, ::ge::kTpcDtBf16, 128u, 64u, 900u), tensor(0x6000000ULL, ::ge::kTpcDtInt32, 2048u, 6u),
                 tensor(0x7000000ULL, ::ge::kTpcDtBf16, slots, 6u)};
    p.srfs    = {4u, use_cand, 0x3e000000u};
    return p;
}

struct Fake {
    uint64_t             allocs = 0u, puts = 0u, put_va = 0u;
    std::vector<int32_t> put_data;
    dw::DdIdxCard        card;
    Fake() {
        card.alloc   = [this](uint64_t) { return ++allocs, uint64_t(0x9000000ULL); };
        card.put     = [this](uint64_t va, const void* p, uint64_t n) {
            ++puts, put_va = va;
            put_data.assign(static_cast<const int32_t*>(p), static_cast<const int32_t*>(p) + n / 4u);
            return true;
        };
        card.kernels = [](banz::IdxExecKernels& k, std::string&) {
            k.gather.text = 0xA000ULL, k.reduce.text = 0xB000ULL;
            return true;
        };
        card.win_base  = kWin;
        card.win_bytes = ge::kSramTotalBytes;
        dw::DirectDecodeBucketState bs;
        card.live = bucket_regions(6u, bs);
    }
};

void note(dw::DdIdxHook& h, int32_t p0) {
    const std::vector<int32_t> pos{p0, p0 + 1, p0 + 2, p0 + 3, p0 + 4, p0 + 5}, slots(6u, 3);
    dw::dd_idx_note_step(h, pos.data(), slots.data(), 6u);
}

// A limit under the 6 rows of test_hook's steps (BANZ_DECODE_IDX_MME_MAX_ROWS=1 to 5) refuses every step: no ops,
// no bounds put, nothing allocated, each step counted (fails when the hook ignores the limit).
void check_hook_over_limit(Fake& f, dw::DdIdxHook& h, bool took, const std::vector<::ge::ChainOpSpec>& ops,
                           uint64_t sig) {
    check(!took && ops.empty() && sig == 0u && f.puts == 0u && f.allocs == 0u && h.pos.empty() && h.over_rows == 1u,
          "on, limit under 6 rows: idx_score kept, nothing put or allocated, the step counted");
    note(h, 55001);
    check(dw::dd_idx_prepare(h, f.card, 6u, 2u, 16384u) == 0u && f.puts == 0u && h.over_rows == 2u,
          "on, limit under 6 rows: the next step keeps idx_score too, counted");
    check(h.taken == 0u, "on, limit under 6 rows: no take");
}

void test_hook(bool on) {
    Fake                           f;
    dw::DdIdxHook                  h;
    std::vector<::ge::ChainOpSpec> ops;
    uint64_t                       sig = 0u;
    note(h, 55000);
    check(dw::dd_idx_prepare(h, f.card, 6u, 2u, 16384u) == 0u, "no records before the layer was bound");
    const bool took = dw::dd_idx_score_ops(h, f.card, 6u, 2u, bound(16384u, 0u), 0u, ops, sig);
    if (!on) {
        check(!took && ops.empty() && sig == 0u && f.allocs == 0u && f.puts == 0u && h.pos.empty(),
              "off: nothing noted, allocated, put or launched");
        return;
    }
    if (!banz::idx_score_mme_rows_allowed(6u, dw::dd_idx_max_rows()))
        return check_hook_over_limit(f, h, took, ops, sig);
    check(took && !ops.empty() && sig != 0u, "on: the score ops replace idx_score");
    check(f.puts == 1u && f.put_va == 0x9000000ULL + 2u * dw::kDdIdxBoundsLayerB, "bounds put into layer 2's slab");
    bool real = !f.put_data.empty();
    for (size_t i = 0u; i < f.put_data.size(); ++i)
        real = real && (f.put_data[i] <= 0 || f.put_data[i] == (55000 + int32_t(i % 6u) + 1) / 4);
    check(real, "bounds are the rows' real valid counts");
    note(h, 55001);
    const uint64_t again = dw::dd_idx_prepare(h, f.card, 6u, 2u, 16384u);
    check(again == sig && f.puts == 2u, "next step in the tile class: same signature, bounds put again");
    note(h, 55400);
    check(dw::dd_idx_prepare(h, f.card, 6u, 2u, 16384u) != sig, "another tile class: another signature");
    check(!dw::dd_idx_score_ops(h, f.card, 6u, 30u, bound(16384u, 1u), 0u, ops, sig), "candidate layer keeps TPC");
    check(!dw::dd_idx_score_ops(h, f.card, 6u, 31u, bound(2048u, 0u), 0u, ops, sig), "slots below 4096 keep TPC");
    check(!dw::dd_idx_score_ops(h, f.card, 6u, 32u, bound(16384u, 0u, kWin + 0x1000u), 0u, ops, sig),
          "q in SRAM keeps TPC");
    check(h.refused.size() == 3u && h.taken == 1u, "three refusals counted, one take");
}

// BANZ_DECODE_IDX_MME_MAX_ROWS: a step of more rows than the limit keeps no rows (every layer keeps the TPC score)
// and is counted; at or under the limit, or with no limit (0, unset), the rows are kept as before.
void test_max_rows(bool on) {
    Fake                           f;
    dw::DdIdxHook                  h;
    std::vector<::ge::ChainOpSpec> ops;
    uint64_t                       sig = 0u;
    std::vector<int32_t>           pos(18u), slots(18u);
    for (uint32_t i = 0u; i < 18u; ++i) pos[i] = 55000 + int32_t(i % 6u), slots[i] = int32_t(i / 6u);
    dw::dd_idx_note_step(h, pos.data(), slots.data(), 12u, 12u, 1u);
    check(h.pos.size() == (on ? 12u : 0u) && h.over_rows == 0u, "12 rows at a limit of 12: kept when on");
    dw::dd_idx_note_step(h, pos.data(), slots.data(), 18u, 12u, 1u);
    check(h.pos.empty() && h.slots.empty() && h.over_rows == (on ? 1u : 0u), "18 rows over 12: none kept, counted");
    check(dw::dd_idx_prepare(h, f.card, 18u, 2u, 16384u) == 0u, "over the limit: no records");
    check(!dw::dd_idx_score_ops(h, f.card, 18u, 2u, bound(16384u, 0u), 0u, ops, sig) && f.allocs == 0u,
          "over the limit: idx_score kept, nothing allocated");
    dw::dd_idx_note_step(h, pos.data(), slots.data(), 18u, 0u, 1u);
    check(h.pos.size() == (on ? 18u : 0u) && h.over_rows == (on ? 1u : 0u), "no limit (0): 18 rows kept as today");
    std::vector<int32_t> pos24(24u, -1), slots24(24u, 24);  // 2 chats in the 24 row bucket, padding rows after
    for (uint32_t i = 0u; i < 12u; ++i) pos24[i] = pos[i], slots24[i] = slots[i];
    dw::dd_idx_note_step(h, pos24.data(), slots24.data(), 24u, 12u, 1u);
    check(h.pos.size() == (on ? 24u : 0u) && h.over_rows == (on ? 1u : 0u),
          "the limit counts real rows: 12 real rows in the 24 row bucket are kept");
    check(dw::dd_idx_max_rows() == banz::idx_score_mme_max_rows(std::getenv(banz::kIdxScoreMmeMaxRowsEnv)),
          "the limit comes from BANZ_DECODE_IDX_MME_MAX_ROWS");
}

size_t count(const std::string& text, const std::string& needle) {
    size_t n = 0u;
    for (size_t at = text.find(needle); at != std::string::npos; at = text.find(needle, at + 1u)) ++n;
    return n;
}

std::string source(const std::string& path) {
    std::ifstream     f(std::string(BANZ_SRC_DIR) + path);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

// `text` holds the needles in this order, each behind the one before.
bool in_order(const std::string& text, std::initializer_list<const char*> needles) {
    size_t at = 0u;
    for (const char* n : needles) {
        at = text.find(n, at);
        if (at == std::string::npos) return false;
    }
    return true;
}

void test_hook_points() {
    const std::string s = source("/tools/banz_dsv41_session.hpp");
    check(!s.empty(), "session source readable");
    check(count(s, "#include \"banz/core/direct/index_scores.hpp\"") == 1u, "one include");
    check(count(s, "dw::dd_idx_note_step(") == 1u, "the step's rows noted at one place");
    check(count(s, "dw::dd_idx_max_rows(), r.rank)") == 1u, "the step's rows noted with the row limit and rank");
    check(count(s, "dw::dd_idx_prepare(") == 1u, "records before the hook key at one place");
    check(count(s, "dw::dd_idx_score_ops(") == 1u, "score hook at one place");
    const std::string ks = source("/engine/include/banz/core/session/staged_chains.hpp");
    check(count(ks, "idx_sig == o.idx_sig") == 1u && count(ks, "mix(k.idx_sig);") == 1u, "signature in the hook key");
    // The order is the core's (core/session/chain_index.hpp), the session gives the parts it calls.
    const std::string core = source("/engine/include/banz/core/session/chain_index.hpp");
    check(in_order(core, {"bool run_first(", "parts.begin(li, at, search, key);", "parts.run(key, async, build, err)"}) &&
              in_order(s, {"void begin(uint32_t li,", "dw::dd_idx_prepare(", "k.idx_sig  = score_sig;", "bool append(const Rec& op,"}) &&
              in_order(ks, {"inline bool run_hook_chain(", "try_launch_kept(", "build(ops, last_group, err)"}),
          "records and signature before the cached chain lookup");
    check(in_order(core, {"bool run(uint32_t li,", "!run_first(", "!sum_bf16(", "run_after("}) &&
              count(core, "return parts.run(key, async, build, err) && parts.scored(li, at, key, err);") == 1u &&
              count(s, "dd_idx_check_layer(r, r.dd_idx, score_card,") == 1u,
          "check mode once, after phase 1 ran and before the score all-reduce");
    check(count(s, "\"[IDX_MME] Direct Decode") == 0u, "proof line lives in the hook header only");
    check(count(s, "dw::dd_pick_ops(") == 1u && count(s, "dd_take_pick(") == 2u, "pick hook at one place in phase 3");
    check(in_order(s, {"bool append_after(", "dd_take_pick(r, bp, bufs, recs,", "void listed("}) &&
              in_order(core, {"bool run_after(", "parts.append_after("}),
          "pick hook inside phase 3");
}

// A bound select (scores, positions, bits, summ, meta) and emit (positions, meta, bits, summ, cand, list).
std::pair<::ge::TpcLaunchParams, ::ge::TpcLaunchParams> sel_emit(uint32_t rows, uint32_t slots) {
    ::ge::TpcLaunchParams s{}, e{};
    const auto            sc = tensor(0x7000000ULL, ::ge::kTpcDtBf16, slots, rows);
    const auto            po = tensor(0x4000000ULL, ::ge::kTpcDtInt32, rows, 1u);
    const auto            x  = tensor(0x1000000ULL, ::ge::kTpcDtInt32, 64u, rows);
    s.tensors = {sc, po, x, x, x};
    s.srfs    = {0u, 4u, 0u, 512u, 2048u};
    e.tensors = {po, x, x, x, tensor(0x6000000ULL, ::ge::kTpcDtInt32, 2048u, rows),
                 tensor(0x8000000ULL, ::ge::kTpcDtInt32, 1152u, rows)};
    e.srfs    = {0u, 4u, 0u, 128u, 128u};
    return {s, e};
}

void test_pick(bool on) {
    Fake          f;
    dw::DdIdxHook h;
    f.card.pick_kernel = [](banz::IdxExecKernel& k, std::string&) { return k.text = 0xD000ULL, true; };
    std::vector<::ge::ChainOpSpec> ops;
    const auto [s6, e6] = sel_emit(6u, 16384u);
    const bool took     = dw::dd_pick_ops(h, f.card, 2u, s6, e6, ops);
    check(took == on && ops.size() == (on ? banz::kIdxPickPhases : 0u), on ? "on: pick takes 6 rows" : "off: no pick");
    check(on ? f.allocs == 3u : f.allocs == 0u, "pick scratch: state, bits, summ allocated only when on");
    if (!on) return;
    check(ops[0].tpc.kernel_text_hbm_va == 0xD000ULL && ops[9].tpc.srfs[7] == 9u, "pick kernel, last phase 9");
    const auto [s18, e18] = sel_emit(18u, 16384u);
    check(!dw::dd_pick_ops(h, f.card, 3u, s18, e18, ops), "18 rows above the default cap keep select and emit");
    auto [sx, ex] = sel_emit(6u, 16384u);
    ex.srfs[1]    = 2u;
    check(!dw::dd_pick_ops(h, f.card, 4u, sx, ex, ops), "select and emit of different ratio keep TPC");
    check(dw::dd_pick_max_rows("24") == 24u && dw::dd_pick_max_rows("0") == 12u && dw::dd_pick_max_rows(nullptr) == 12u,
          "row cap from BANZ_DECODE_IDX_PICK_MAX_ROWS, default 12");
}

// The check mode's compare: every scored row up to its tile end, nothing past it, padding rows skipped.
void test_differ() {
    banz::IdxMmeLaunch l;
    l.ratio = 4u, l.block_rows = 64u, l.slots = 4096u, l.table_width = 64u, l.world = 1u, l.index_heads = 8u;
    l.positions = {5000, 5001, -1};
    const uint32_t       stride = 4096u, end = banz::idx_row_end(l, 1u);
    std::vector<uint16_t> a(size_t(stride) * 3u, 7u), b = a;
    dw::DdIdxVerify      v;
    check(dw::dd_idx_score_differ(l, a.data(), b.data(), stride, v) == 0u && v.rows == 2u && v.slots == 2u * end,
          "equal scores: 0 differ, 2 rows scored");
    b[size_t(stride) + end - 1u] = 8u;
    b[size_t(stride) + end]      = 8u;  // past the row's tile end: not compared
    b[size_t(2u) * stride]       = 8u;  // padding row: not compared
    check(dw::dd_idx_score_differ(l, a.data(), b.data(), stride, v) == 1u, "one planted slot inside a row end found");
}

// The smallest slot count is read once per process (every layer of every step asks), not again per step. Runs first,
// with the switch unset as CTest starts it.
void test_min_slots_read_once() {
    const uint32_t first = dw::dd_idx_min_slots();
    check(first == banz::idx_score_mme_min_slots(std::getenv(banz::kIdxScoreMmeMinSlotsEnv)),
          "the switch read at the first ask");
    ::setenv(banz::kIdxScoreMmeMinSlotsEnv, first == 8192u ? "16384" : "8192", 1);
    check(dw::dd_idx_min_slots() == first, "a later switch change is not read again");
    ::unsetenv(banz::kIdxScoreMmeMinSlotsEnv);
}

}  // namespace

int main() {
    const bool on = dw::dd_idx_on();
    test_min_slots_read_once();
    test_sram_layout();
    test_hook(on);
    test_max_rows(on);
    test_hook_points();
    test_differ();
    test_pick(dw::dd_pick_on());
    std::printf("%s: %d passed, %d failed\n", on ? "on" : "off", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
