// Host checks of the wide key tiles of the prompt key score (core/key_search/key_tile.hpp, BANZ_CORE_KEY_TILE): the
// switch values, chip memory, matrix templates, launches a layer, every (row, key) scored exactly once, and a race
// check over the waits the chain itself carries. No card.
#include "banz/core/key_search/key_tile.hpp"
#include "banz/core/key_search/mme_indexer.hpp"

#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace banz::core::key_search;
namespace kt = banz::core::key_search;

constexpr uint64_t kSramBase = 0x00007FFC00000000ULL;
constexpr uint32_t kRows = 2048u, kHeads = 8u, kRowTile = 256u;
int g_bad = 0, g_all = 0;

void check(bool ok, const std::string& what) {
    ++g_all;
    if (!ok) { ++g_bad; std::printf("FAIL %s\n", what.c_str()); }
}

struct Rig {
    MmeIndexerSramPlan  sram{};
    MmeIndexerTemplates tmpls{};
    explicit Rig(uint32_t cap) {
        sram = MmeIndexerSramPlan::build_wide(kSramBase, 47ULL << 20u, kMmeIndexerMaxM, kMmeIndexerMaxSTile, cap);
        std::string err;
        check(sram.validate() && tmpls.compile_all(kRowTile * kHeads, false, &err, sram.max_s), "rig " + err);
    }
};

// A piece of kRows rows after `history` tokens: the reach of each row tile, as the indexer computes it.
std::vector<uint32_t> reaches(uint32_t history, uint32_t ratio) {
    std::vector<uint32_t> out;
    for (uint32_t r = kRowTile; r <= kRows; r += kRowTile) out.push_back((history + r) / ratio);
    return out;
}

MmeIndexerChainArgs args_of(const Rig& rig, uint32_t s_act, const std::vector<uint32_t>& reach, uint32_t cand) {
    MmeIndexerChainArgs a{};
    a.kg_kernel_va = 0x100010000ULL;
    a.red_kernel_va = 0x100020000ULL;
    a.sram = &rig.sram;
    a.tmpls = &rig.tmpls;
    a.q_va = 0x200000000ULL;
    a.scores_out_va = 0x205000000ULL;
    a.rows = kRows;
    a.heads = kHeads;
    a.r_tile = kRowTile;
    a.s_act = a.s_valid_max = s_act;
    a.s_tile_cap = rig.sram.max_s;
    a.use_cand = cand;
    a.causal_skip = cand == 0u;
    a.r_tile_max_reach = cand == 0u ? reach.data() : nullptr;
    return a;
}

struct Span { uint64_t lo, hi; bool write; };

uint64_t va_of(const ::ge::BlockTpcTensor& t) { return uint64_t(t.base_addr_low) | (uint64_t(t.base_addr_high) << 32u); }

Span tensor_span(const ::ge::BlockTpcTensor& t, uint64_t elem, bool write) {
    return {va_of(t), va_of(t) + uint64_t(t.dim_0_size) * t.dim_1_size * elem, write};
}

// Chip memory one op reads or writes: the gather its key tile, the matrix job keys and dots, the reduce its dots.
std::vector<Span> spans(const ::ge::ChainOpSpec& op) {
    if (op.engine_group == ::ge::kScalGroupMme) {
        return {{op.mme_b2b_reads[1].lo, op.mme_b2b_reads[1].hi, false},
                {op.mme_b2b_writes[0].lo, op.mme_b2b_writes[0].hi, true}};
    }
    if (op.tpc.tensors.size() == 4u) return {tensor_span(op.tpc.tensors[3], 2u, true)};
    if ((op.tpc.srfs[9] & kIdxBf16FlagFillNegInf) != 0u) return {};
    return {tensor_span(op.tpc.tensors[0], 2u, false)};
}

bool clash(const std::vector<Span>& a, const std::vector<Span>& b) {
    for (const Span& x : a) for (const Span& y : b) if ((x.write || y.write) && x.lo < y.hi && y.lo < x.hi) return true;
    return false;
}

// Pairs of ops that touch the same chip memory, one of them writing, with no wait between them. An op follows every
// earlier signal of the slots it waits on (counted when the op is queued); vector launches of one queue may overlap,
// matrix jobs run in order.
size_t races(const std::vector<::ge::ChainOpSpec>& ops) {
    const size_t n = ops.size();
    std::vector<std::vector<char>> after(n, std::vector<char>(n, 0));
    size_t bad = 0u;
    for (size_t i = 0u; i < n; ++i) {
        for (size_t j = 0u; j < i; ++j) {
            const bool     mme  = ops[j].engine_group == ::ge::kScalGroupMme;
            const uint32_t slot = ops[j].signal_sob_slot + (mme ? ::ge::ChainSyncConfig::kNumTpcSobs : 0u);
            const bool     fifo = mme && ops[i].engine_group == ::ge::kScalGroupMme;
            if (!fifo && (ops[i].wait_sob_mask & (1u << slot)) == 0u) continue;
            after[i][j] = 1;
            for (size_t k = 0u; k < j; ++k) after[i][k] = static_cast<char>(after[i][k] | after[j][k]);
        }
        for (size_t j = 0u; j < i; ++j) bad += !after[i][j] && clash(spans(ops[i]), spans(ops[j])) ? 1u : 0u;
    }
    return bad;
}

// Every key tile column of every row tile written once, and a reduce fed by the matrix job of its own rows and keys.
bool covers_once(const std::vector<::ge::ChainOpSpec>& ops, uint32_t s_act) {
    std::vector<uint32_t> hits(size_t(kRows / kRowTile) * (s_act / 128u), 0u);
    const ::ge::ChainOpSpec* mme = nullptr;
    uint64_t keys_at[2][3] = {};
    bool ok = true;
    for (const auto& op : ops) {
        if (op.engine_group == ::ge::kScalGroupMme) {
            mme = &op;
            continue;
        }
        const auto& s = op.tpc.srfs;
        if (op.tpc.tensors.size() == 4u) {
            const size_t bank = (op.signal_sob_slot & 1u);
            keys_at[bank][0] = va_of(op.tpc.tensors[3]);
            keys_at[bank][1] = s[1];
            keys_at[bank][2] = s[2];
            continue;
        }
        for (uint32_t c = s[4]; c < s[4] + s[5]; c += 128u) ++hits.at(size_t(s[1] / kRowTile) * (s_act / 128u) + c / 128u);
        if ((s[9] & kIdxBf16FlagFillNegInf) != 0u) continue;
        const uint64_t* k = mme != nullptr && mme->mme_addr_b == keys_at[0][0] ? keys_at[0] : keys_at[1];
        ok = ok && mme != nullptr && mme->mme_addr_c == va_of(op.tpc.tensors[0]) && mme->mme_addr_b == k[0] &&
             k[1] == s[4] && k[2] == s[5] && mme->mme_tmpl->key.n == s[5] &&
             mme->mme_addr_a == 0x200000000ULL + uint64_t(s[1]) * kHeads * 256u;
    }
    for (uint32_t h : hits) ok = ok && h == 1u;
    return ok;
}

void test_switch_and_memory() {
    check(kt::key_tile_value(nullptr) == 0u && kt::key_tile_value("") == 0u && kt::key_tile_value("0") == 0u &&
              kt::key_tile_value("1024") == 0u && kt::key_tile_value("8192") == 0u && kt::key_tile_value("4096x") == 0u,
          "unset, 0 and every other value keep today's tile");
    check(kt::key_tile_value("2048") == 2048u && kt::key_tile_value("4096") == 4096u, "2048 and 4096 are taken");
    const auto today = MmeIndexerSramPlan::build(kSramBase, 47ULL << 20u, kMmeIndexerMaxM, kMmeIndexerMaxSTile, false);
    const auto off   = MmeIndexerSramPlan::build_wide(kSramBase, 47ULL << 20u, kMmeIndexerMaxM, kMmeIndexerMaxSTile, 0u);
    check(off.total_bytes == today.total_bytes && off.max_s == today.max_s && off.dots_va[1] == today.dots_va[1],
          "off is today's plan");
    const auto w = MmeIndexerSramPlan::build_wide(kSramBase, 47ULL << 20u, kMmeIndexerMaxM, kMmeIndexerMaxSTile, 4096u);
    check(w.validate() && w.max_s == 4096u && w.max_m == kMmeIndexerMaxM && w.total_bytes < (35ULL << 20u),
          "4,096 keys fit with both banks");
    check(kt::key_tile_line(0u, 1024u, 2048u, 1u).empty(), "off says nothing");
    check(kt::key_tile_line(4096u, 4096u, 2048u, w.total_bytes) == "[KEY_TILE] on keys=4096 rows=2048 sram=34 MiB" &&
              kt::key_tile_line(4096u, 1024u, 2048u, 1u).rfind("[KEY_TILE] refused keys=4096", 0u) == 0u,
          "the line names the tile in use or the refusal");
    const auto small = MmeIndexerSramPlan::build_wide(kSramBase, 20ULL << 20u, kMmeIndexerMaxM, kMmeIndexerMaxSTile, 4096u);
    check(small.validate() && small.max_s == kMmeIndexerMaxSTile && small.max_m == kMmeIndexerMaxM,
          "no room for wide tiles keeps today's keys and rows, never fewer rows");
}

void test_chain(const Rig& rig, uint32_t history, uint32_t ratio, uint32_t cand, uint32_t want_reduces) {
    const uint32_t s_act = (history + kRows + ratio * 128u - 1u) / (ratio * 128u) * 128u;
    const auto     reach = reaches(history, ratio);
    std::vector<::ge::ChainOpSpec> ops;
    MmeIndexerChainStats st{};
    std::string err;
    const std::string name = "tile " + std::to_string(rig.sram.max_s) + " history " + std::to_string(history) + " ratio " +
                             std::to_string(ratio) + (cand != 0u ? " cand" : "");
    check(build_mme_indexer_chain_ops(args_of(rig, s_act, reach, cand), ops, &st, &err), name + " builds " + err);
    check(covers_once(ops, s_act), name + " scores every row and key once from its own keys");
    check(races(ops) == 0u, name + " has " + std::to_string(races(ops)) + " races");
    const uint32_t got = st.reduce_ops + st.neginf_fill_ops;
    check(want_reduces == 0u || got == want_reduces, name + " vector launches " + std::to_string(got));
    size_t behind = 0u;  // gathers queued in front of a reduce of the tile before theirs
    for (size_t i = 0u; i + 1u < ops.size(); ++i) {
        const auto &g = ops[i].tpc, &next = ops[i + 1u].tpc;
        behind += g.tensors.size() == 4u && next.tensors.size() == 5u && next.srfs[4] < g.srfs[1] ? 1u : 0u;
    }
    const bool wide = rig.sram.max_s > kMmeIndexerMaxSTile;
    check(behind == (wide ? st.gather_ops - 1u : 0u), name + " keys fetched ahead of the last reduce: " + std::to_string(behind));
}

void test_race_check_sees_a_race(const Rig& rig) {
    std::vector<::ge::ChainOpSpec> ops;
    std::string err;
    const auto reach = reaches(12288u, 1u);
    check(build_mme_indexer_chain_ops(args_of(rig, 14336u, reach, 0u), ops, nullptr, &err), "control builds " + err);
    for (auto& op : ops) if (op.engine_group == ::ge::kScalGroupMme) op.wait_sob_mask &= 3u;  // no wait on the reduce
    check(races(ops) != 0u, "a dropped wait is seen");
}

}  // namespace

int main() {
    test_switch_and_memory();
    const Rig today(0u), two(2048u), four(4096u);
    test_race_check_sees_a_race(four);
    for (const Rig* rig : {&today, &two, &four}) {
        const uint32_t per = rig->sram.max_s / 1024u;
        for (uint32_t history : {0u, 2048u, 6144u, 12288u, 38912u, 61440u}) {
            for (uint32_t ratio : {1u, 2u}) {
                const uint32_t tiles = (history + kRows) / ratio / 1024u;
                test_chain(*rig, history, ratio, 0u, tiles % per == 0u ? tiles / per * 8u : 0u);
                test_chain(*rig, history, ratio, 1u, 0u);
            }
        }
        test_chain(*rig, 3000u, 2u, 0u, 0u);
        test_chain(*rig, 13001u, 1u, 0u, 0u);
    }
    std::printf("key_tile: %d of %d checks\n", g_all - g_bad, g_all);
    return g_bad == 0 ? 0 : 1;
}
