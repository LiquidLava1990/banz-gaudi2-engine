// SPDX-License-Identifier: Apache-2.0
#pragma once
// A made up model for the tests of banz/core/session: a card of host memory and a rank with its own views, layer types
// and sizes (window 8, pool blocks of 16 tokens, rows of 4 values), none of them any served model's.
#include "banz/core/session/chat_copies.hpp"
#include "banz/core/session/step_tables.hpp"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace toy {

inline std::atomic<int> g_checks{0}, g_fails{0};

inline void check(bool ok, const std::string& what) {
    ++g_checks;
    if (ok) return;
    ++g_fails;
    std::printf("FAIL: %s\n", what.c_str());
}

inline int done(const char* name) {
    std::printf("%s: %d checks, %d failed\n", name, g_checks.load(), g_fails.load());
    return g_fails == 0 ? 0 : 1;
}

// A card whose memory is host memory: addresses count up from kBase, copies land at once.
struct Dev {
    static constexpr uint64_t kBase = 0x1000u, kScratchVa = 0x40000000u;
    std::vector<uint8_t> mem = std::vector<uint8_t>(1u << 20u, 0xEEu), scratch = std::vector<uint8_t>(256u);
    uint32_t             h2d = 0u, d2h = 0u, pdma = 0u;
    bool                 open = true, busy = false;

    uint8_t* at(uint64_t va) { return va >= kScratchVa ? scratch.data() + (va - kScratchVa) : mem.data() + (va - kBase); }
    bool     is_open() const { return open; }
    void*    scratch_host_ptr() { return scratch.data(); }
    uint64_t scratch_dev_va() const { return kScratchVa; }
    uint64_t scratch_bytes() const { return scratch.size(); }
    bool     memcpy_h2d(uint64_t dst, uint64_t src, uint64_t n, std::nullptr_t, std::string*) {
        ++h2d;
        std::memmove(at(dst), at(src), n);
        return true;
    }
    bool memcpy_d2h(uint64_t dst, uint64_t src, uint64_t n, std::nullptr_t, std::string*) {
        ++d2h;
        std::memmove(at(dst), at(src), n);
        return true;
    }
    template <class Dir>
    bool submit_pdma_async(Dir, uint64_t dst, uint64_t src, uint64_t n, uint64_t* target, std::string*) {
        std::memmove(at(dst), at(src), n);
        *target = ++pdma;
        return true;
    }
    template <class Dir>
    bool wait_pdma_cg(Dir, uint64_t, double, std::string*) { return true; }
    template <class Dir>
    bool pdma_cg_reached(Dir, uint64_t) { return true; }
    bool     compute_busy() const { return busy; }
    uint64_t compute_cg_target() const { return 0u; }
    bool     wait_compute_cg(uint64_t, double, std::string*) { return true; }
    // No host memory can be mapped: the table writes take the staging path.
    uint64_t map_host(void*, uint64_t, std::string* why) { return (*why = "toy", 0u); }
    void     unmap_host(uint64_t) {}
};

struct Held {
    uint64_t dev_va = 0u, bytes = 0u;
};

struct Card {
    Dev               d;
    std::vector<Held> all;
    uint64_t          next = Dev::kBase;
    uint32_t          batches = 0u;
    uint64_t          batch_bytes = 0u;

    Dev&               dev() { return d; }
    std::vector<Held>& held() { return all; }
    uint64_t           alloc(uint64_t bytes, std::string& err) {
        if (next + bytes > Dev::kBase + d.mem.size()) return (err = "toy card full", 0u);
        all.push_back({next, bytes});
        next += (bytes + 63u) / 64u * 64u;
        return all.back().dev_va;
    }
    bool put(uint64_t va, const void* src, uint64_t n, std::string&) { return (std::memcpy(d.at(va), src, n), true); }
    bool get(uint64_t va, void* dst, uint64_t n, std::string&) { return (std::memcpy(dst, d.at(va), n), true); }
    template <class Slice>
    bool put_batch(const std::vector<Slice>& slices, std::string& err) {
        ++batches;
        for (const Slice& s : slices) {
            batch_bytes += s.bytes;
            if (!put(s.dst_va, s.src, s.bytes, err)) return false;
        }
        return true;
    }
};

// A sink layer: a window ring, and on every second layer compressed rows of its own.
struct Kv {
    int32_t  layer = -1, kv_source = -1;
    uint32_t kv_row = 4u, list_width = 12u, window = 8u, ring = 8u, ratio = 0u, read_ratio = 0u, pool_rows = 0u;
    uint32_t read_blocks = 0u, write_blocks = 0u, table_rows = 0u, slots = 1u, comp_pages = 0u, page_bytes = 0u;
    uint64_t pool_va = 0u, cache_va = 0u, block_va = 0u, meta_va = 0u, mask_va = 0u, table_va = 0u, comp_va = 0u;
    bool     read_split = false;
};
inline bool     reads_compressed(const Kv& kv) { return kv.read_ratio > 0u; }
inline uint32_t read_block_rows(const Kv& kv) { return kv.read_ratio > 0u ? 16u / kv.read_ratio : 16u; }

struct Tail {
    int32_t  layer = -1;
    uint32_t width = 4u, ratio = 2u, ring = 0u, slots = 0u;
    uint64_t kv_state_va = 0u, score_state_va = 0u;
};

struct Index {
    int32_t  layer = -1, key_source = -1;
    uint32_t head_dim = 2u, ratio = 2u, blocks = 0u, table_rows = 0u, list_width = 0u, cand = 4u, slice_blocks = 0u;
    uint32_t pages = 0u, page_bytes = 0u;
    uint64_t keys_va = 0u, table_va = 0u, list_va = 0u, cand_va = 0u;
};

struct Views {
    std::vector<Kv>    kv;
    std::vector<Tail>  tails;
    std::vector<Index> indexer;
};

struct Pool {
    uint32_t                          rows = 0u;
    std::vector<uint32_t>             ring_row;
    std::vector<std::vector<int32_t>> read, write;
};

struct Page {
    struct Source {
        int32_t  layer = -1;
        uint32_t latent = 0u, key = 0u;
    };
    uint32_t      bytes = 0u;
    const Source* find(int32_t) const { return nullptr; }
};
inline bool kv_page_layout(const std::vector<Kv>&, Page&, std::string* err) { return (*err = "toy has no pages", false); }
inline void page_tables(const std::vector<Kv>&, uint32_t, Pool&) {}

// Pages every slot shares; unused here (nullptr), its calls only have to exist.
struct Shared {
    uint32_t slice_pages() const { return 0u; }
    uint32_t slot_pages() const { return 0u; }
    bool     holds(uint32_t, int32_t) const { return true; }
    uint32_t epoch(uint32_t) const { return 0u; }
};

struct Config {
    uint32_t max_slots = 1u, positions = 32u;
    bool     split = true, indexer = true;
    Shared*  kv_pages = nullptr;
};

struct Write {
    uint64_t             va = 0u;
    std::vector<int32_t> values;
};

struct Spec {
    int32_t list_source_of(uint32_t layer) const { return layer == 3u ? 1 : int32_t(layer); }
};
struct Graph {
    Spec s;
    const Spec& spec() const { return s; }
};
struct Driver {
    Graph g;
    const Graph& graph() const { return g; }
};

struct Rank {
    static constexpr banz::core::session::ChatSpec kChat{8u, 16u, 3u, 2u, 5u, 16u, "toy: dense slices only"};
    using TableWrite = Write;
    const Config*                                    cfg = nullptr;
    Card                                             card;
    Driver                                           driver;
    uint32_t                                         rank = 0u, chunk = 12u, host_misses = 0u, page_count = 0u;
    uint32_t                                         table_slot = 0u, table_epoch = 0u;
    Views                                            views;
    Pool                                             pool;
    Page                                             page;
    uint64_t                                         page_va = 0u, pool_va = 0u, pool_bytes = 0u, slot_bytes = 0u;
    uint64_t                                         meta_va = 0u;
    std::vector<size_t>                              list_slice;
    std::unique_ptr<banz::core::session::MetaSlab>   meta_slab;
    std::vector<std::pair<uint64_t, uint64_t>>       key_pools;
    banz::core::session::HostFrames                  host_frames;
};

// Layer 1 owns compressed rows (2 tokens a row) that layer 3 reads too, layer 2 has its window alone.
inline std::vector<Kv> layers() {
    Kv a, b, c;
    a.layer = 1, a.kv_source = 1, a.ratio = 2u, a.read_ratio = 2u;
    b.layer = 2, b.list_width = 8u;
    c.layer = 3, c.kv_source = 1, c.read_ratio = 2u;
    return {a, b, c};
}

// Rings first, a block each, then layer 1's compressed rows: `tokens` / 2 rows in blocks of 8.
inline bool lay_out(const std::vector<Kv>& ls, uint32_t tokens, Pool& pool) {
    pool.rows = 0u;
    for (size_t i = 0; i < ls.size(); ++i) {
        pool.ring_row.push_back(pool.rows);
        pool.rows += 16u;
    }
    std::vector<int32_t> comp;
    for (uint32_t b = 0; b < tokens / 16u; ++b) comp.push_back(int32_t(pool.rows / 8u + b));
    pool.rows += tokens / 2u;
    pool.read  = {comp, {}, comp};
    pool.write = {comp, {}, {}};
    return true;
}

// Slot `slot`'s tables: the first launch row's, moved by the slot's slice.
inline bool chat_tables(const Rank& r, const Views& v, uint32_t slot, std::vector<Write>& out, std::string&) {
    for (size_t i = 0; i < v.kv.size(); ++i) {
        for (const auto& [va, table] : {std::pair(v.kv[i].block_va, &r.pool.read[i]), std::pair(v.kv[i].table_va, &r.pool.write[i])}) {
            if (table->empty()) continue;
            Write w{va, *table};
            for (int32_t& b : w.values) b += int32_t(slot * r.pool.rows / 8u);
            out.push_back(std::move(w));
        }
    }
    return true;
}

// A copy on the card (row_fill.hpp asks for it by name; the toy's tables are too small to take it).
template <class B>
inline bool card_copy(Rank& r, B&, uint64_t to, uint64_t from, uint64_t bytes, std::string&) {
    return (std::memcpy(r.card.d.at(to), r.card.d.at(from), bytes), true);
}

inline bool open(Rank& r, const Config& cfg, std::string& err) {
    namespace cs = banz::core::session;
    r.cfg = &cfg;
    std::vector<Index> xs(2u);
    xs[0].layer = 1, xs[0].key_source = 1, xs[1].layer = 3, xs[1].key_source = 1;
    Tail t;
    t.layer = 1;
    const auto lay = [&](const std::vector<Kv>& ls, uint32_t tokens) { return lay_out(ls, tokens, r.pool); };
    if (!cs::alloc_kv(r, layers(), false, lay, err) || !cs::alloc_indexer(r, xs, err) ||
        !cs::alloc_slot_tails(r, std::vector<Tail>{t}, err)) {
        return false;
    }
    for (Kv& kv : r.views.kv) kv.slots = cs::slots_of(r), kv.pool_rows = r.pool.rows * cs::slots_of(r);
    for (Tail& x : r.views.tails) x.slots = cs::slots_of(r);
    return true;
}

}  // namespace toy
