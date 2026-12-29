// SPDX-License-Identifier: Apache-2.0
// Bundled prompt attention (bundle_plan.hpp, bundle_chain.hpp): every row reads each of its keys once and nothing else,
// and no launch touches a bank before the launch that last used it has ended. Host code only.
#include "banz/core/attention/bundle_chain.hpp"
#include "banz/core/attention/row_order.hpp"

#include <cstdio>
#include <random>
#include <set>

namespace at = banz::core::attention;

namespace {

int g_bad = 0;
void check(bool ok, const char* what) {
    if (ok) return;
    ++g_bad;
    std::fprintf(stderr, "FAIL %s\n", what);
}

constexpr uint32_t kRows = 256u, kHeads = 4u, kDim = 64u;
constexpr at::BundleShape kShapes[] = {{128u, 1u, false}, {128u, 1u, true}, {32u, 4u, true}, {16u, 8u, true}, {8u, 16u, true}, {4u, 32u, true}, {256u, 1u, true}};

std::vector<at::RowKeys> rows_of_a_prompt() {
    std::mt19937             g(7u);
    std::vector<at::RowKeys> rows(kRows);
    for (uint32_t r = 0u; r < kRows; ++r) {
        for (uint32_t w = 0u; w < 128u; ++w) rows[r].push_back(~int32_t(r + w));
        std::set<int32_t> picks;
        while (picks.size() < 200u) picks.insert(int32_t(g() % 9000u));
        rows[r].insert(rows[r].end(), picks.begin(), picks.end());
    }
    return rows;
}

void plans_are_exact(const std::vector<at::RowKeys>& rows) {
    for (const at::BundleShape& s : kShapes) {
        at::BundlePlan p = at::plan_bundles(rows, s);
        check(at::bundle_plan_exact(rows, p), "a plan loses or adds a key");
        for (const at::BundleTile& t : p.tiles) {
            check(t.keys == at::bundle_tier(t.keys), "a tile that is no tier");
            check(!t.window || s.own_window, "a window tile nobody asked for");
        }
        p.mask[0] ^= 1u;
        check(!at::bundle_plan_exact(rows, p), "a changed mask bit is not found");
    }
    const auto scored = [&](const at::BundleShape& s) { return at::plan_bundles(rows, s).store.size() * s.block_rows; };
    check(scored({16u, 8u, true}) < scored({128u, 1u, true}), "small blocks do not score fewer keys");
}

// Rows of eight topics in turns: the order brings a topic's rows together, every row stands in it once.
void rows_are_sorted() {
    std::mt19937             g(9u);
    std::vector<at::RowKeys> rows(kRows), sorted;
    for (uint32_t r = 0u; r < kRows; ++r) {
        rows[r] = {~int32_t(r), 0};  // its own window row, and a key all read
        std::set<int32_t> picks;
        while (picks.size() < 100u) picks.insert(1 + int32_t(r % 8u * 1000u + g() % 300u));
        rows[r].insert(rows[r].end(), picks.begin(), picks.end());
    }
    for (const uint32_t block : {16u, 32u}) {
        const auto order = at::order_rows(rows, block);
        check(std::set<uint32_t>(order.begin(), order.end()).size() == kRows && order.size() == kRows, "a row is lost or stands twice");
        sorted.clear();
        for (const uint32_t r : order) sorted.push_back(rows[r]);
        for (size_t i = 0u; i < order.size(); ++i) check(order[i] % 8u == order[i / block * block] % 8u, "a block mixes topics");
        const at::BundleShape s{block, 128u / block, true};
        check(at::plan_bundles(sorted, s).store.size() * 3u < at::plan_bundles(rows, s).store.size(), "sorted rows save too little");
    }
}

// ---- the waits ----

using Ops = std::vector<ge::ChainOpSpec>;
struct Use {
    std::vector<uint64_t> reads, writes;
};

at::BundleBuffers buffers(bool in_sram) {
    at::BundleBuffers b;
    b.pages = b.ring = ge::make_tpc_tensor_2d(0x100u, ge::kTpcDtBf16, kDim, 1u);
    b.out = ge::make_tpc_tensor_2d(0x200u, ge::kTpcDtBf16, kDim, kHeads), b.sink = ge::make_tpc_tensor_2d(0x300u, ge::kTpcDtFp32, kHeads, 1u);
    b.q = 1ull << 40u, b.store = 2ull << 40u, b.window = 3ull << 40u, b.store_pb = 0x400u, b.store_sl = 0x500u, b.window_pb = 0x600u, b.window_sl = 0x700u;
    b.mask = 4ull << 40u, b.kinds = 5ull << 40u, b.dummy = 0x800u, b.sram = 6ull << 40u;
    b.heads = kHeads, b.dim = kDim, b.tiles_in_sram = in_sram;
    return b;
}

uint64_t at_of(const ge::BlockTpcTensor& t) { return uint64_t(t.base_addr_high) << 32u | t.base_addr_low; }

Use use_of(const ge::ChainOpSpec& op, const at::BundleKernels& k) {
    if (op.engine_group == ge::kScalGroupMme) return {{op.mme_addr_a, op.mme_addr_b}, {op.mme_addr_c}};
    std::vector<uint64_t> t;
    for (const auto& x : op.tpc.tensors) t.push_back(at_of(x));
    if (op.tpc.code_hash == k.gather.hash) return {{}, {t[4]}};
    if (op.tpc.code_hash == k.softmax.hash) return {{t[0]}, {t[2], t[3]}};
    return {{t[0], t[1], t[2], t[3]}, {t[2], t[3]}};
}

// Card addresses stand for their bank or, in the window's list of tiles, for the whole list.
uint64_t bank(uint64_t a, const at::BundleBuffers& b) { return a >= b.window && a < b.mask ? b.window : a; }

// Whether every launch waits, itself or through others, for the last user of what it reads or writes.
bool waits_hold(const Ops& ops, const at::BundleKernels& k, const at::BundleBuffers& b) {
    std::vector<std::vector<bool>> done(ops.size(), std::vector<bool>(ops.size(), false));
    std::vector<Use>               uses;
    for (size_t i = 0u; i < ops.size(); ++i) {
        uses.push_back(use_of(ops[i], k));
        for (size_t j = 0u; j < i; ++j) {
            const uint32_t slot = ops[j].signal_sob_slot + (ops[j].engine_group == ge::kScalGroupMme ? ge::ChainSyncConfig::kNumTpcSobs : 0u);
            if ((ops[i].wait_sob_mask >> slot & 1u) == 0u) continue;
            done[i][j] = true;
            for (size_t h = 0u; h < j; ++h)
                if (done[j][h]) done[i][h] = true;
        }
        const auto clash = [&](const std::vector<uint64_t>& x, const std::vector<uint64_t>& y) {
            for (const uint64_t p : x)
                for (const uint64_t q : y)
                    if (bank(p, b) == bank(q, b)) return true;
            return false;
        };
        for (size_t j = 0u; j < i; ++j)
            if (!done[i][j] && (clash(uses[i].reads, uses[j].writes) || clash(uses[i].writes, uses[j].reads) || clash(uses[i].writes, uses[j].writes))) return false;
    }
    return true;
}

// The job's ranges are its dense shape, so jobs over different banks may overlap.
bool range_right(const ge::ChainOpSpec& op, const at::BundleShape& s) {
    const auto& k = op.mme_tmpl->key;
    const auto  bytes = [](const auto& r) { return r.hi - r.lo; };
    return op.mme_b2b_footprint_valid && bytes(op.mme_b2b_reads[0]) == uint64_t(s.blocks) * k.m * k.k * 2u && bytes(op.mme_b2b_reads[1]) == uint64_t(s.blocks) * k.k * k.n * 2u &&
           bytes(op.mme_b2b_writes[0]) == uint64_t(s.blocks) * k.m * k.n * 4u;
}

void waits_are_enough(const std::vector<at::RowKeys>& rows) {
    const at::BundleKernels k{{1u, 1u, false}, {2u, 2u, false}, {3u, 3u, false}, true};
    for (const at::BundleShape& s : kShapes) {
        if (s.block_rows > 128u) continue;
        const at::BundlePlan  p = at::plan_bundles(rows, s);
        const auto            b = buffers(!s.own_window);
        at::BundleTemplates   t;
        std::string           err;
        check(t.make(p, kHeads, kDim, err), "a matrix template is refused");
        if (!err.empty()) continue;
        Ops ops = at::BundleChain(p, b, k, t).layer();
        check(ops.size() == p.tiles.size() * (s.own_window ? 4u : 5u) + (s.own_window ? 1u : 0u), "a launch too many or too few");
        check(waits_hold(ops, k, b), "a launch may start before its bank is free");
        for (const auto& op : ops) check(op.engine_group != ge::kScalGroupMme || range_right(op, s), "a matrix job without its range");
        size_t found = 0u, tried = 0u;
        for (size_t i = 0u; i < ops.size(); ++i) {  // planted: a launch without its waits
            if (ops[i].wait_sob_mask == 0u) continue;
            const uint32_t was = std::exchange(ops[i].wait_sob_mask, 0u);
            ++tried, found += waits_hold(ops, k, b) ? 0u : 1u;
            ops[i].wait_sob_mask = was;
        }
        check(tried > 0u && found == tried, "a missing wait is not found");
    }
}

// Every other way through a layer the bundles allow: smaller tiles, the window last, one tile ahead, tiles gathered on chip,
// cores of their own for the gathers. The same keys, and no bank used too early.
void other_ways_hold(const std::vector<at::RowKeys>& rows) {
    const at::BundleKernels k{{1u, 1u, false}, {2u, 2u, false}, {3u, 3u, false}, true};
    for (const uint32_t tile : {256u, 512u, 768u, 1024u})
        for (const uint32_t ahead : {1u, 2u})
            for (const uint32_t cores : {0u, 6u})
                for (const int window : {0, 1, 2}) {  // inside the tiles, first, last
                    const at::BundleShape s{16u, 8u, window != 0, tile, window == 2};
                    const at::BundlePlan  p = at::plan_bundles(rows, s);
                    check(at::bundle_plan_exact(rows, p), "a plan of another way loses or adds a key");
                    for (const at::BundleTile& x : p.tiles) check(x.keys <= tile, "a tile over its size");
                    check(window == 0 || p.tiles[0].window == (window == 1), "the window stands in the wrong place");
                    for (const bool chip : {false, true}) {
                        auto b = buffers(chip);
                        b.ahead = ahead, b.gather_cores = chip ? cores : 0u;
                        at::BundleTemplates t;
                        std::string         err;
                        check(t.make(p, kHeads, kDim, err), "a matrix template is refused");
                        const Ops ops = at::BundleChain(p, b, k, t).layer();
                        check(waits_hold(ops, k, b), "another way starts a launch before its bank is free");
                    }
                }
    const uint64_t whole = at::bundle_sram(0u, 2048u, 8u, 512u, true).end;
    check(at::bundle_sram(0u, 2048u, 8u, 512u, true, 512u).end < whole && at::bundle_sram(0u, 2048u, 8u, 512u, true, 1024u, 1u).end < whole, "smaller tiles or fewer banks take no less room");
}

void cheap_order_keeps_rows() {
    std::vector<at::RowKeys> rows(kRows);
    for (uint32_t r = 0u; r < kRows; ++r) rows[r] = {~int32_t(r), int32_t(r % 4u * 100u + r / 4u), int32_t(r % 4u * 100u + 90u)};
    rows[5] = {~5};  // a row without stored keys
    const auto order = at::order_rows_by_middle(rows);
    check(order.size() == kRows && std::set<uint32_t>(order.begin(), order.end()).size() == kRows, "the cheap order loses a row");
    check(order[0] == 5u && order[1] % 4u == 0u && order.back() % 4u == 3u, "the cheap order does not follow the middle key");
}

}  // namespace

int main() {
    const auto rows = rows_of_a_prompt();
    plans_are_exact(rows);
    rows_are_sorted();
    waits_are_enough(rows);
    other_ways_hold(rows);
    cheap_order_keeps_rows();
    std::printf("%s\n", g_bad == 0 ? "PASS" : "FAIL");
    return g_bad == 0 ? 0 : 1;
}
