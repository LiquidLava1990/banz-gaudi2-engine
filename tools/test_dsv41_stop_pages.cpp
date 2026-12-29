// SPDX-License-Identifier: Apache-2.0
// test_dsv41_stop_pages: the card copies of a DeepSeek V4.1 prefix stop (session::stop_pieces) byte for byte against
// the rows the kernels write (dw::slot_tables over the 1214's own sink and index layers, the pool with its widened
// rings and 4 chat slots), no card: every compressed row and index key of the donor below the stop lands on the same
// position of the target; nothing of the target at or past the stop (its last partial page included) and nothing of
// another slot is written; the pieces hold exactly those bytes. The stop's window (session::window_runs, saved and
// put back) lands on the kernels' ring rows of the newest 128 positions alone, and the restored n-gram history
// (session::ngram_after) hashes the positions after the stop as a cold read's. Run with the repo root as argument.
#include "banz_dsv41_session.hpp"

#include <algorithm>
#include <cstdio>
#include <map>
#include <random>
#include <string>
#include <vector>

namespace {

namespace dw = banz::dsv41;
namespace se = banz::dsv41::session;
namespace ps = banz::dsv41::prefix_stops;

constexpr uint64_t kPoolVa = 0x100000000000ull, kKeysVa = 0x200000000000ull, kKeyStride = 0x1000000000ull;
constexpr uint64_t kTableVa = 0x300000000000ull, kTableStride = 0x100000ull;
constexpr uint32_t kSlots = 4u, kPositions = 20480u, kRing = 128u + 2048u;

int g_checks = 0;
int g_fails  = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) ++g_fails;
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
}

// The pool views as alloc_kv lays them out (dense rows, split read, rings of a 2,048 row chunk), at made up addresses.
bool sink_views(const ge::LayerGraph& graph, se::Rank& r, std::string& err) {
    std::vector<dw::DenseKvVa> layers = dw::sink_layers(graph);
    for (dw::DenseKvVa& kv : layers) kv.read_split = true;
    const uint32_t tokens = dw::KvPages::pages(kPositions) * ge::kDsv41KvBlockTokens;
    if (layers.empty() || !dw::kv_pool_layout(layers, tokens, false, r.pool, &err, dw::KvRoom::Tokens) ||
        !se::widen_rings(r.pool, layers, kRing, err)) {
        return (err = "the 1214's sink layers give no pool: " + err, false);
    }
    for (size_t i = 0; i < layers.size(); ++i) {
        dw::DenseKvVa kv = layers[i];
        kv.ring          = kRing;
        kv.pool_va       = kPoolVa;
        kv.pool_rows     = r.pool.rows;
        kv.cache_va      = kPoolVa + uint64_t(r.pool.ring_row[i]) * kv.kv_row * 2u;
        kv.block_va      = kTableVa + (2u * i) * kTableStride;
        kv.table_va      = r.pool.write[i].empty() ? 0u : kTableVa + (2u * i + 1u) * kTableStride;
        r.views.kv.push_back(kv);
    }
    return true;
}

// The index key pools as alloc_key_pool lays them out without FP4 pages: an owned pool a source, readers share it.
void index_views(const ge::LayerGraph& graph, se::Rank& r) {
    std::vector<dw::IndexerVa> xs   = dw::indexer_layers(graph);
    uint64_t                   next = 0u;
    for (dw::IndexerVa& x : xs) {
        if (x.key_source != x.layer) continue;
        x.slice_blocks = x.blocks = dw::KvPages::pages(kPositions);
        x.keys_va                 = kKeysVa + next * kKeyStride;
        x.table_va                = kTableVa + (1000u + next++) * kTableStride;
    }
    for (dw::IndexerVa& x : xs) {
        const auto src = std::find_if(xs.begin(), xs.end(), [&](const auto& s) { return s.layer == x.key_source; });
        if (x.key_source == x.layer || src == xs.end()) continue;
        std::tie(x.blocks, x.slice_blocks, x.keys_va, x.table_va) =
            std::tuple(src->blocks, src->slice_blocks, src->keys_va, src->table_va);
    }
    r.views.indexer = xs;
}

const std::vector<int32_t>* table_at(const std::vector<dw::TableWrite>& writes, uint64_t va) {
    const auto it = std::find_if(writes.begin(), writes.end(), [va](const dw::TableWrite& w) { return w.va == va; });
    return it == writes.end() ? nullptr : &it->values;
}

// Where the kernels put row `c` of a table of `block` rows a block, `row` bytes a row, from `base`; 0 when unmapped.
uint64_t row_va(const std::vector<int32_t>& table, uint32_t block, uint64_t row, uint64_t base, uint64_t c) {
    const uint64_t b = c / block;
    if (b >= table.size() || table[b] < 0) return 0u;
    return base + (uint64_t(table[b]) * block + c % block) * row;
}

// The target byte the pieces put donor byte `at` on (0: no piece reads it), and whether any piece writes byte `at`.
uint64_t landed(const std::vector<se::StopPiece>& pieces, uint64_t at) {
    for (const se::StopPiece& p : pieces) {
        if (at >= p.src && at < p.src + p.bytes) return p.dst + (at - p.src);
    }
    return 0u;
}

bool written(const std::vector<se::StopPiece>& pieces, uint64_t at) {
    return std::any_of(pieces.begin(), pieces.end(), [at](const auto& p) { return at >= p.dst && at < p.dst + p.bytes; });
}

// One table's rows under a stop: below it each row's first and last byte land on the target's same row; from it to
// two blocks on (the partial page a prompt leaves past its stop) the target is not written. Returns the bytes due.
uint64_t rows_match(const std::vector<se::StopPiece>& pieces, const std::vector<int32_t>& from,
                    const std::vector<int32_t>& to, uint32_t block, uint64_t row, uint64_t base, uint64_t stop,
                    bool& ok) {
    for (uint64_t c = 0u; c < stop; ++c) {
        const uint64_t a = row_va(from, block, row, base, c), t = row_va(to, block, row, base, c);
        ok = ok && a != 0u && t != 0u && landed(pieces, a) == t && landed(pieces, a + row - 1u) == t + row - 1u;
    }
    for (uint64_t c = stop; c < stop + 2u * block; ++c) {
        const uint64_t t = row_va(to, block, row, base, c);
        ok = ok && (t == 0u || !written(pieces, t));
    }
    return stop * row;
}

// Every kv source's compressed rows below the stop; the bytes due.
uint64_t kv_rows_match(const se::Rank& r, const ps::Order& o, const std::vector<se::StopPiece>& pieces,
                       const std::vector<dw::TableWrite>& from, const std::vector<dw::TableWrite>& to, bool& ok) {
    uint64_t due = 0u;
    for (const dw::DenseKvVa& kv : r.views.kv) {
        if (kv.ratio == 0u || kv.table_va == 0u) continue;
        const auto* a = table_at(from, kv.table_va);
        const auto* b = table_at(to, kv.table_va);
        if (a == nullptr || b == nullptr) return (ok = false, 0u);
        due += rows_match(pieces, *a, *b, ge::kDsv41KvBlockTokens / kv.ratio, uint64_t(kv.kv_row) * 2u, kv.pool_va,
                          o.depth / kv.ratio, ok);
    }
    return due;
}

// Every owned index key pool's keys below the stop; the bytes due.
uint64_t key_rows_match(const se::Rank& r, const ps::Order& o, const std::vector<se::StopPiece>& pieces,
                        const std::vector<dw::TableWrite>& from, const std::vector<dw::TableWrite>& to, bool& ok) {
    uint64_t due = 0u;
    for (const dw::IndexerVa& x : r.views.indexer) {
        if (x.key_source != x.layer || x.keys_va == 0u) continue;
        const auto* a = table_at(from, x.table_va);
        const auto* b = table_at(to, x.table_va);
        if (a == nullptr || b == nullptr) return (ok = false, 0u);
        due += rows_match(pieces, *a, *b, ge::kDsv41KvBlockTokens / x.ratio, uint64_t(x.head_dim) * 2u, x.keys_va,
                          o.depth / x.ratio, ok);
    }
    return due;
}

bool apart(std::vector<se::StopPiece> pieces) {
    std::sort(pieces.begin(), pieces.end(), [](const auto& a, const auto& b) { return a.dst < b.dst; });
    for (size_t i = 1u; i < pieces.size(); ++i) {
        if (pieces[i - 1u].dst + pieces[i - 1u].bytes > pieces[i].dst) return false;
    }
    return true;
}

void stop_case(const se::Rank& r, uint32_t depth, uint32_t donor, uint32_t target) {
    ps::Order o;
    o.kind   = ps::Order::Kind::Copy;
    o.depth  = depth;
    o.donor  = donor;
    o.target = target;
    std::vector<se::StopPiece>  pieces;
    std::vector<dw::TableWrite> from, to;
    std::string                 err;
    const std::string           name = "stop " + std::to_string(depth) + " from slot " + std::to_string(donor) +
                                 " into slot " + std::to_string(target);
    if (!se::stop_pieces(r, o, pieces, err) || !dw::slot_tables(r.views, r.pool, donor, from, &err) ||
        !dw::slot_tables(r.views, r.pool, target, to, &err)) {
        return check(false, name + ": " + err);
    }
    bool           ok  = true;
    const uint64_t due = kv_rows_match(r, o, pieces, from, to, ok) + key_rows_match(r, o, pieces, from, to, ok);
    uint64_t       sum = 0u;
    for (const se::StopPiece& p : pieces) sum += p.bytes;
    check(ok, name + ": every row below the stop lands on its own position, nothing at or past it is written");
    check(sum == due && apart(pieces), name + ": the pieces hold exactly those bytes (" + std::to_string(sum) + " of " +
                                           std::to_string(due) + "), none written twice");
}

// Where the kernels keep position `p` of slot `slot` in layer `kv`'s window ring (dw::window_ring_view's strides).
uint64_t ring_va(const dw::DenseKvVa& kv, uint32_t slot, uint64_t p) {
    const auto v = dw::window_ring_view(kv);
    return v.va + (p % kv.ring * v.stride[1] + uint64_t(slot) * v.stride[3]) * 2u;
}

uint64_t tag(int32_t layer, uint64_t p) { return (uint64_t(uint32_t(layer)) << 40) | (p + 1u); }

uint64_t row_bytes(const se::Rank& r, int32_t layer) {
    for (const dw::DenseKvVa& kv : r.views.kv) {
        if (kv.layer == layer) return uint64_t(kv.kv_row) * 2u;
    }
    return 0u;
}

// The row tags of session::window_runs of `slot` at `end` in order (read), or written from `rows` (put).
void move_rows(const se::Rank& r, uint32_t slot, uint32_t end, std::map<uint64_t, uint64_t>& card,
               std::vector<uint64_t>& rows, bool save) {
    size_t i = 0u;
    for (const se::WindowRun& w : se::window_runs(r, slot, end)) {
        const uint64_t row = row_bytes(r, w.layer);
        for (uint64_t b = 0u; row > 0u && b < w.bytes; b += row) {
            if (save) rows.push_back(card[w.va + b]);
            if (!save && i < rows.size()) card[w.va + b] = rows[i++];
        }
    }
}

// A stop's window saved from `donor` and put back into an empty `target` (session::window_runs both ways, a row map
// standing in for the card): the target's ring then holds the donor's newest 128 positions where the kernels read
// them, as a cold read of the same tokens leaves them, and no other row of the target's ring.
void window_case(const se::Rank& r, uint32_t end, uint32_t donor, uint32_t target) {
    std::map<uint64_t, uint64_t> card;
    for (const dw::DenseKvVa& kv : r.views.kv) {
        for (uint64_t p = end - std::min(end, kv.ring); p < end; ++p) card[ring_va(kv, donor, p)] = tag(kv.layer, p);
    }
    std::vector<uint64_t> rows;
    move_rows(r, donor, end, card, rows, true);
    move_rows(r, target, end, card, rows, false);
    bool ok = rows.size() == r.views.kv.size() * 128u;
    for (const dw::DenseKvVa& kv : r.views.kv) {
        for (uint64_t p = end - std::min(end, kv.ring); p < end; ++p) {
            const auto at = card.find(ring_va(kv, target, p));
            ok = ok && (p + 128u >= end ? at != card.end() && at->second == tag(kv.layer, p) : at == card.end());
        }
    }
    check(ok, "window of stop " + std::to_string(end) + " from slot " + std::to_string(donor) + " into slot " +
                  std::to_string(target) + ": the newest 128 positions of every ring where the kernels read them, "
                  "no other ring row");
}

// The n-gram history a restored slot resumes with (session::ngram_after over the stop's last 7 tokens, as resume()
// passes them) hashes the 64 positions after the stop as a cold read that fed every token before it.
void engram_case(const dw::EngramTables& t, uint32_t stop) {
    std::mt19937 rng(stop);
    std::vector<int64_t> tokens(stop + 64u);
    for (int64_t& x : tokens) x = int64_t(rng() % t.token_map.size());
    const size_t         cols = size_t(t.layers()) * t.cols();
    std::vector<int64_t> before(size_t(stop) * cols), want(64u * cols), got(64u * cols);
    dw::NgramState       cold, rest;
    std::string          err;
    const std::vector<int32_t> tail(tokens.end() - 64 - 7, tokens.end() - 64);
    const bool ok = dw::engram_hash(t, cold, tokens.data(), nullptr, stop, before.data(), &err) &&
                    dw::engram_hash(t, cold, tokens.data() + stop, nullptr, 64u, want.data(), &err) &&
                    se::ngram_after(t, tail, stop, rest, err) &&
                    dw::engram_hash(t, rest, tokens.data() + stop, nullptr, 64u, got.data(), &err);
    check(ok && got == want && rest.seen == cold.seen, "engram after stop " + std::to_string(stop) +
                                                           ": the restored history hashes the next 64 positions as "
                                                           "the cold one " + err);
}

}  // namespace

int main(int argc, char** argv) {
    const std::string  repo = argc > 1 ? argv[1] : ".";
    const std::string  path = repo + "/models/deepseek_v4_1_flash_1214.json";
    ge::ModelGraphSpec spec;
    std::string        err;
    check(ge::ModelGraphSpec::load_file(path, spec, &err), "the 1214 spec loads: " + err);
    dw::RankDriver    d;
    dw::DriverOptions opt;
    opt.spec_path = path;
    opt.layers          = spec.layer_schedule.kv_source_layers;
    opt.indexer_on_card = true;  // the release's index keys live in card pools (the runner logs 8 index sources)
    check(d.compile(opt, &err), "the kv source layers compile with the indexer on the card: " + err);
    se::Rank r;
    check(sink_views(d.graph(), r, err), "the pool lays out: " + err);
    index_views(d.graph(), r);
    dw::page_slots(r.views, kSlots);
    check(!r.views.indexer.empty(), "the 1214 has index key pools to copy");
    for (const uint32_t depth : {4096u, 8192u, 16384u}) {
        stop_case(r, depth, 0u, 3u);
        stop_case(r, depth, 2u, 1u);
        window_case(r, depth, 0u, 3u);
        window_case(r, depth, 2u, 1u);
    }
    dw::EngramTables t;
    check(dw::load_engram_tables(repo + "/engine/tests/data/dsv41_engram/engram_hash_tables.bin", t, &err),
          "the 1214 engram tables load: " + err);
    for (const uint32_t stop : {4096u, 8192u, 16384u}) engram_case(t, stop);
    std::printf("%s: %d checks, %d failed\n", g_fails == 0 ? "PASS" : "FAIL", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
