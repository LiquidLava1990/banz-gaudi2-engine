// SPDX-License-Identifier: Apache-2.0
#pragma once
// The card memory of a rank's chats: one KV pool of a slice a chat slot (window rings and compressed rows, or whole
// pages every slot shares), the index key pools, the compressor tails, their start values, and the block tables a step
// reads them through. No model: `R` is the caller's rank, read by its field names (cfg, card, views, pool, page,
// chunk); the sizes are R::kChat, the layers and how a pool is laid out come from the caller.
#include "banz/core/kv_page_pool.hpp"
#include "banz/core/session/host_card.hpp"
#include "banz/core/session/step_slab.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <tuple>
#include <vector>

namespace banz::core::session {

// The sizes of a model's chat memory.
struct ChatSpec {
    uint32_t    window     = 0u;  // window list entries of every sink layer
    uint32_t    block      = 0u;  // tokens a pool block holds
    uint32_t    tail_min   = 1u;  // compressor tail rows a chat slot at least
    uint32_t    tail_align = 1u;  // tail rows round up to it: the largest pooling ratio
    uint32_t    top_k      = 0u;  // the indexer's top-k: a list past it needs the indexer
    uint32_t    meta_bytes = 16u; // a sink layer's row counts, bytes a launch row
    const char* dense_only = "the stops copy dense slot slices";  // why pages keep the stops off
};

// `bytes` zeros at device `va`.
template <class R>
inline bool zero_device(R& r, uint64_t va, uint64_t bytes, std::string& err) {
    if (bytes == 0u) return true;
    auto& dev = r.card.dev();
    if (dev.is_open() && dev.scratch_host_ptr() != nullptr && dev.scratch_bytes() > 0u) {
        const size_t chunk = static_cast<size_t>(std::min<uint64_t>(bytes, dev.scratch_bytes()));
        std::memset(dev.scratch_host_ptr(), 0, chunk);
        uint64_t off = 0u;
        while (off < bytes) {
            const size_t n = static_cast<size_t>(std::min<uint64_t>(bytes - off, chunk));
            if (!dev.memcpy_h2d(va + off, dev.scratch_dev_va(), n, nullptr, &err)) return false;
            off += n;
        }
        return true;
    }
    const Bytes zeros(size_t(bytes), 0u);
    return r.card.put(va, zeros.data(), zeros.size(), err);
}

// Every tail to a sequence's start: the kept rows zeros, their scores -inf.
template <class C, class Tail>
inline bool reset_tails(C& card, const std::vector<Tail>& tails, std::string& err) {
    for (const Tail& t : tails) {
        const size_t             n = size_t(t.width) * t.ring * t.slots;
        const std::vector<float> kv(n, 0.0f), score(n, -std::numeric_limits<float>::infinity());
        if (!card.put(t.kv_state_va, kv.data(), n * 4u, err) ||
            !card.put(t.score_state_va, score.data(), n * 4u, err)) {
            return (err = "compressor tails of layer " + std::to_string(t.layer) + ": " + err, false);
        }
    }
    return true;
}

// The tails of `layers` (`ring` rows, one chat slot), at a sequence's start.
template <class C, class Tail>
inline bool alloc_tails(C& card, const std::vector<Tail>& layers, uint32_t ring, std::vector<Tail>& out,
                        std::string& err) {
    for (Tail t : layers) {
        t.ring               = ring;
        t.slots              = 1u;
        const uint64_t bytes = uint64_t(t.width) * t.ring * t.slots * 4u;
        t.kv_state_va        = card.alloc(bytes, err);
        t.score_state_va     = card.alloc(bytes, err);
        if (t.kv_state_va == 0u || t.score_state_va == 0u) return (err = "compressor tails: " + err, false);
        out.push_back(t);
    }
    return reset_tails(card, out, err);
}

// Chat slots of a rank's KV room (Config::max_slots, at least 1).
template <class R>
inline uint32_t slots_of(const R& r) {
    return std::max(1u, r.cfg->max_slots);
}

// Window ring rows of every sink layer: with the read split (window keys read from the ring at row p mod ring) the
// window plus one chunk, so no row of a chunk overwrites a key an earlier row of it still reads; without it the window
// itself.
template <class R>
inline uint32_t ring_rows(const R& r) {
    if (!r.cfg->split) return R::kChat.window;
    return R::kChat.window + r.chunk;
}

// Compressor tail rows a chat slot: room for a chunk from an unaligned start (the pool kernel needs
// S >= chunk + ratio - 1), rounded up to `align`, at least `least`.
inline uint32_t tail_rows(uint32_t chunk, uint32_t least, uint32_t align) {
    const uint32_t want = (chunk + align - 1u + align - 1u) / align * align;
    return std::max(least, want);
}

// With the indexer on the cards, the list a compressed layer attends is its index source's (the source's top-k
// serves the layers up to the next source): for each sink layer, the index of the layer whose list it reads,
// its own when it has a list of its own (no indexer, its own source, or a source not among the earlier layers).
template <class Graph, class Kv>
inline std::vector<size_t> list_slices(const Graph& graph, bool indexer, const std::vector<Kv>& kv) {
    std::vector<size_t> at(kv.size());
    for (size_t i = 0; i < kv.size(); ++i) {
        const int32_t src = indexer ? graph.spec().list_source_of(uint32_t(kv[i].layer)) : -1;
        at[i]             = i;
        for (size_t j = 0; j < i && src >= 0 && src != kv[i].layer; ++j) {
            if (kv[j].layer == src) at[i] = at[j];
        }
    }
    return at;
}

// The slab parts of the sink layers (MetaSlab, each part 256 B aligned): a layer's seq_meta, then its list of
// list_width int32 entries, none for a layer reading another's list.
template <class Kv>
inline std::vector<LayerBytes> meta_layout(const std::vector<Kv>& kv, const std::vector<size_t>& lists,
                                           size_t meta_bytes) {
    std::vector<LayerBytes> out;
    out.reserve(kv.size());
    for (size_t i = 0; i < kv.size() && i < lists.size(); ++i) {
        out.push_back({kv[i].layer, meta_bytes, lists[i] == i ? size_t(kv[i].list_width) * 4u : 0u});
    }
    return out;
}

// The block sized pages a slot slice holds in every pool: its share of the shared pages, or a whole chat's room.
template <class R>
inline uint32_t slice_pages(const R& r) {
    return r.cfg->kv_pages != nullptr ? r.cfg->kv_pages->slice_pages()
                                      : banz::kvpool::pages_for_tokens(std::max(r.cfg->positions, R::kChat.window),
                                                                       R::kChat.block);
}

// One launch row's compressed block table as first written: the slot slice's own blocks, or a whole chat's entries
// with none mapped under the shared pages.
template <class R>
inline std::vector<int32_t> first_table(const R& r, const std::vector<int32_t>& slice, bool compressed) {
    if (r.cfg->kv_pages == nullptr || !compressed || slice.empty()) return slice;
    return std::vector<int32_t>(r.cfg->kv_pages->slot_pages(), -1);
}

// True when chat slot `slot` may feed position `p`: always on its own slice, else only on a page it holds.
template <class R>
inline bool position_mapped(const R& r, uint32_t slot, int32_t p, std::string& err) {
    if (r.cfg->kv_pages == nullptr || r.cfg->kv_pages->holds(slot, p)) return true;
    return (err = "slot " + std::to_string(slot) + " holds no KV page for position " + std::to_string(p), false);
}

// One slab on the card for every sink layer's seq_meta and list, zeros as each buffer was alone: write_meta then
// copies one step's metadata in one H2D copy instead of two a layer.
template <class R, class Kv>
inline bool alloc_meta(R& r, const std::vector<Kv>& kv, std::string& err) {
    r.list_slice                              = list_slices(r.driver.graph(), r.cfg->indexer, kv);
    const std::vector<LayerBytes> parts = meta_layout(kv, r.list_slice, R::kChat.meta_bytes);
    r.meta_slab = std::make_unique<MetaSlab>(std::span<const LayerBytes>(parts));
    r.meta_va   = put_new(r.card, Bytes(r.meta_slab->size(), 0u), err);
    return r.meta_va != 0u ||
        (err = "seq_meta and list slab of " + std::to_string(kv.size()) + " layers: " + err, false);
}

// Sink layer i of the pool: its ring, its one launch row's read and write tables, its seq_meta and list in the slab
// (rewritten every step, write_meta; shared with its index source's under the card indexer). Every sink layer attends
// a list (mode 3).
template <class R, class Kv>
inline bool alloc_layer_kv(R& r, Kv kv, size_t i, uint64_t pool_va, std::string& err) {
    if (kv.list_width == 0u) return (err = "layer " + std::to_string(kv.layer) + " attends no list (mode 3)", false);
    kv.ring         = ring_rows(r);
    kv.pool_va      = pool_va;
    kv.pool_rows    = r.pool.rows;
    kv.cache_va     = pool_va + uint64_t(r.pool.ring_row[i]) * kv.kv_row * 2u;
    const std::vector<int32_t> read  = first_table(r, r.pool.read[i], reads_compressed(kv));
    const std::vector<int32_t> write = first_table(r, r.pool.write[i], true);
    kv.read_blocks  = static_cast<uint32_t>(read.size());
    kv.write_blocks = static_cast<uint32_t>(write.size());
    kv.table_rows   = 1u;
    kv.block_va = put_new(r.card, raw_bytes(read), err);
    kv.table_va = write.empty() ? 0u : put_new(r.card, raw_bytes(write), err);
    kv.meta_va  = r.meta_va + r.meta_slab->slice(i).seq_meta_offset;
    kv.mask_va  = r.meta_va + r.meta_slab->slice(r.list_slice.at(i)).mask_offset;
    if (kv.block_va == 0u || (!r.pool.write[i].empty() && kv.table_va == 0u)) {
        return (err = "test KV of layer " + std::to_string(kv.layer) + ": " + err, false);
    }
    r.views.kv.push_back(kv);
    return true;
}

// The rows a pool row moves when every ring region (one block at each `ring_row`) grows by `extra` rows: the
// rings wholly before it.
inline uint32_t ring_shift(const std::vector<uint32_t>& ring_row, uint32_t row, uint32_t extra, uint32_t ring_block) {
    uint32_t before = 0u;
    for (const uint32_t at : ring_row) before += at + ring_block <= row ? 1u : 0u;
    return before * extra;
}

// Table entries (blocks of `block` rows, -1 none) moved with their rows.
inline void shift_blocks(std::vector<int32_t>& table, const std::vector<uint32_t>& ring_row, uint32_t block,
                         uint32_t extra, uint32_t ring_block) {
    for (int32_t& b : table) {
        if (b >= 0) b += static_cast<int32_t>(ring_shift(ring_row, uint32_t(b) * block, extra, ring_block) / block);
    }
}

// A pool layout gives each sink layer's ring one `block` row block; a ring of `ring` rows (ring_rows) gets whole
// blocks enough, every later region and its read and write table entries moving down with it (a shift of whole
// blocks, so every table's block rows divide it). A ring of at most one block keeps the layout as it is.
template <class Pool, class Kv>
inline bool widen_rings(Pool& pool, const std::vector<Kv>& layers, uint32_t ring, uint32_t block, std::string& err) {
    if (ring <= block) return true;
    if (pool.ring_row.size() != layers.size() || pool.read.size() != layers.size() ||
        pool.write.size() != layers.size()) {
        return (err = "KV pool layout of " + std::to_string(pool.ring_row.size()) + " rings for " +
                      std::to_string(layers.size()) + " sink layers",
                false);
    }
    const uint32_t              extra = (ring + block - 1u) / block * block - block;
    const std::vector<uint32_t> rings = pool.ring_row;
    for (size_t i = 0; i < layers.size(); ++i) {
        shift_blocks(pool.read[i], rings, read_block_rows(layers[i]), extra, block);
        if (layers[i].ratio > 0u) shift_blocks(pool.write[i], rings, block / layers[i].ratio, extra, block);
        pool.ring_row[i] += ring_shift(rings, rings[i], extra, block);
    }
    pool.rows += extra * static_cast<uint32_t>(rings.size());
    return true;
}

// Every slot's packed (FP4) pages, zeros, and each compressed layer's block and tables over them.
template <class R, class Kv>
inline bool alloc_pages(R& r, std::vector<Kv>& layers, std::string& err) {
    if (!kv_page_layout(layers, r.page, &err)) return false;
    const uint32_t slice = slice_pages(r);
    r.page_count         = slice * slots_of(r);
    const uint64_t bytes = uint64_t(r.page_count) * r.page.bytes;
    r.page_va            = r.card.alloc(bytes, err);
    if (r.page_va == 0u || !zero_device(r, r.page_va, bytes, err)) {
        return (err = std::to_string(r.page_count) + " FP4 KV pages of " + std::to_string(r.page.bytes) + " B: " + err,
                false);
    }
    for (Kv& kv : layers) {
        const auto* src = r.page.find(kv.kv_source);
        if (src == nullptr) continue;  // a window layer: its list never leaves its ring
        kv.comp_va    = r.page_va + src->latent;
        kv.comp_pages = r.page_count;
        kv.page_bytes = r.page.bytes;
    }
    page_tables(layers, slice, r.pool);
    return true;
}

// The KV of every sink layer in one paged pool, zeros at the sequence start, room for slice_pages pages a kv source
// (a page is 128 / ratio compressed rows), each ring ring_rows rows, a slice a chat slot (slots_of; setup pages the
// views over them). With `packed` pages the pool holds the rings alone (alloc_pages). `lay_out(layers,
// tokens)` lays r.pool out.
template <class R, class Kv, class LayOut>
inline bool alloc_kv(R& r, std::vector<Kv> layers, bool fp4, const LayOut& lay_out, std::string& err) {
    const uint32_t tokens = fp4 ? 0u : slice_pages(r) * R::kChat.block;
    for (Kv& kv : layers) kv.read_split = r.cfg->split;
    if (!lay_out(layers, tokens) ||
        !widen_rings(r.pool, layers, ring_rows(r), R::kChat.block, err) || (fp4 && !alloc_pages(r, layers, err))) {
        return false;
    }
    r.slot_bytes = uint64_t(r.pool.rows) * layers.front().kv_row * 2u;
    r.pool_bytes = r.slot_bytes * slots_of(r);
    r.pool_va    = put_new(r.card, Bytes(size_t(r.pool_bytes), 0u), err);
    if (r.pool_va == 0u) return (err = "test KV pool of " + std::to_string(r.pool.rows) + " rows: " + err, false);
    if (!alloc_meta(r, layers, err)) return false;
    for (size_t i = 0; i < layers.size(); ++i) {
        if (!alloc_layer_kv(r, layers[i], i, r.pool_va, err)) return false;
    }
    std::printf("[INFO] rank %u test KV pool: %zu sink layers, %u rows, %s read, %u row rings, %u row chunks\n", r.rank,
                layers.size(), r.pool.rows, r.cfg->split ? "split" : "combined", ring_rows(r), r.chunk);
    return true;
}

// Index source x's index key pool (a kv source's own, zeros, slice_pages blocks of 128 / ratio rows a slot slice, an
// identity block table or an unmapped one under the shared pages); a source past it reads its key source's pool.
template <class R, class Index>
inline bool alloc_key_pool(R& r, Index& x, std::string& err) {
    for (const Index& s : r.views.indexer) {
        if (s.layer != x.key_source || x.key_source == x.layer) continue;
        std::tie(x.blocks, x.slice_blocks, x.keys_va, x.table_va, x.pages, x.page_bytes) =
            std::tuple(s.blocks, s.slice_blocks, s.keys_va, s.table_va, s.pages, s.page_bytes);
        return true;
    }
    if (x.key_source != x.layer) return (err = "index source " + std::to_string(x.layer) + " has no key pool", false);
    x.slice_blocks = slice_pages(r);
    std::vector<int32_t> slice(x.slice_blocks);
    for (uint32_t b = 0; b < x.slice_blocks; ++b) slice[b] = int32_t(b);
    const std::vector<int32_t> table = first_table(r, slice, true);
    x.blocks             = static_cast<uint32_t>(table.size());
    if (const auto* src = r.page.find(x.layer); src != nullptr) {  // its block of the FP4 pages
        x.keys_va    = r.page_va + src->key;
        x.pages      = r.page_count;
        x.page_bytes = r.page.bytes;
        x.table_va   = put_new(r.card, raw_bytes(table), err);
        return x.table_va != 0u;
    }
    const uint64_t slot  = uint64_t(x.slice_blocks) * (R::kChat.block / x.ratio) * x.head_dim * 2u;
    const uint64_t bytes = slot * slots_of(r);  // a slice a chat slot, slot 0's first
    x.keys_va            = put_new(r.card, Bytes(size_t(bytes), 0u), err);
    x.table_va           = put_new(r.card, raw_bytes(table), err);
    r.key_pools.emplace_back(x.keys_va, bytes);
    return x.blocks > 0u && x.keys_va != 0u && x.table_va != 0u;
}

// The indexer's views: each index source's key pool, its own list (the sink layer's) and the step's candidate
// blocks, one launch row a table.
template <class R, class Index>
inline bool alloc_indexer(R& r, std::vector<Index> xs, std::string& err) {
    uint64_t cand = 0u;
    for (Index& x : xs) {
        x.table_rows = 1u;
        if (cand == 0u) cand = put_new(r.card, Bytes(size_t(x.cand) * 4u, 0u), err);
        x.cand_va = cand;
        for (const auto& kv : r.views.kv) {
            if (kv.layer == x.layer) std::tie(x.list_va, x.list_width) = std::tuple(kv.mask_va, kv.list_width);
        }
        if (!alloc_key_pool(r, x, err) || x.list_va == 0u || cand == 0u) {
            return (err = "indexer views of layer " + std::to_string(x.layer) + ": " + err, false);
        }
        r.views.indexer.push_back(x);
    }
    std::printf("[INFO] rank %u indexer on the card: %zu index sources\n", r.rank, xs.size());
    return true;
}

// The compressor tails of every chat slot: one tail of S x slots rows (S = tail_rows) is the same bytes as slots tails
// of S rows, slot-major ({W, S, 1, C}), so one allocation of one slot serves them all; the caller's views set C.
template <class R, class Tail>
inline bool alloc_slot_tails(R& r, const std::vector<Tail>& layers, std::string& err) {
    const uint32_t rows = tail_rows(r.chunk, R::kChat.tail_min, R::kChat.tail_align);
    if (!alloc_tails(r.card, layers, rows * slots_of(r), r.views.tails, err)) return false;
    for (Tail& t : r.views.tails) t.ring = rows;
    return true;
}

// Bytes of every block the card holds.
template <class C>
inline uint64_t held_bytes(C& card) {
    uint64_t n = 0u;
    for (const auto& a : card.held()) n += a.bytes;
    return n;
}

// A new sequence: every KV row to zeros and the compressor tails to their start.
template <class R>
inline bool zero_chats(R& r, std::string& err) {
    if (r.pool_va == 0u || !zero_device(r, r.pool_va, r.pool_bytes, err)) {
        return (err = "KV pool reset: " + (r.pool_va == 0u ? std::string("not set up") : err), false);
    }
    for (const auto& [va, bytes] : r.key_pools) {
        if (!zero_device(r, va, bytes, err)) return (err = "index key pool reset: " + err, false);
    }
    if (r.page_va != 0u && !zero_device(r, r.page_va, uint64_t(r.page_count) * r.page.bytes, err)) {
        return (err = "FP4 KV page reset: " + err, false);
    }
    return reset_tails(r.card, r.views.tails, err);
}

// Chat slot `slot`'s compressor tails to their start (kept rows zeros, scores -inf), every other slot's
// untouched: slot s is the s-th slice of W x S values of each tail ({W, S, 1, C}).
template <class R>
inline bool reset_slot_tails(R& r, uint32_t slot, std::string& err) {
    for (const auto& t : r.views.tails) {
        const size_t             n   = size_t(t.width) * t.ring;
        const uint64_t           off = uint64_t(slot) * n * 4u;
        const std::vector<float> kv(n, 0.0f), score(n, -std::numeric_limits<float>::infinity());
        if (slot >= t.slots || !r.card.put(t.kv_state_va + off, kv.data(), n * 4u, err) ||
            !r.card.put(t.score_state_va + off, score.data(), n * 4u, err)) {
            return (err = "compressor tails of layer " + std::to_string(t.layer) + ", slot " + std::to_string(slot) +
                          ": " + err, false);
        }
    }
    return true;
}

// A new sequence on chat slot `slot` alone: its KV pool, index key pool and compressor tail slices to their start;
// no other slot's state moves. One slot: zero_chats. `keep_rows`: the slices are not zeroed (each chat writes a row
// before it reads it).
template <class R>
inline bool zero_slot(R& r, uint32_t slot, bool keep_rows, std::string& err) {
    const uint32_t slots = slots_of(r);
    if (slot >= slots) {
        return (err = "slot " + std::to_string(slot) + " is past max_slots " + std::to_string(slots), false);
    }
    if (slots == 1u) return zero_chats(r, err);
    if (r.pool_va == 0u || r.slot_bytes == 0u) return (err = "KV slot reset: not set up", false);
    // Under the shared pages a slice holds other chats' rows, so it is never zeroed: every reader stops at its row's
    // reach, and the chat rewrites each page before it reads it.
    if (!keep_rows && r.cfg->kv_pages == nullptr) {
        if (!zero_device(r, r.pool_va + uint64_t(slot) * r.slot_bytes, r.slot_bytes, err)) {
            return (err = "KV slot " + std::to_string(slot) + " reset: " + err, false);
        }
        for (const auto& [va, bytes] : r.key_pools) {
            const uint64_t each = bytes / slots;
            if (!zero_device(r, va + uint64_t(slot) * each, each, err)) {
                return (err = "index key slot reset: " + err, false);
            }
        }
        const uint64_t slice = uint64_t(r.page_count / slots) * r.page.bytes;  // 0 without FP4 pages
        if (!zero_device(r, r.page_va + uint64_t(slot) * slice, slice, err)) {
            return (err = "FP4 KV slot reset: " + err, false);
        }
    }
    return reset_slot_tails(r, slot, err);
}

// The block tables pointed at chat slot `slot` (the caller's chat_tables: every sink layer's read and write tables,
// every owned index key pool's), written only when the slot changes, so one slot never writes them.
template <class R>
inline bool point_tables(R& r, uint32_t slot, std::string& err) {
    const uint32_t epoch = r.cfg->kv_pages != nullptr ? r.cfg->kv_pages->epoch(slot) : 0u;
    if (slot == r.table_slot && epoch == r.table_epoch) return true;
    std::vector<typename R::TableWrite> writes;
    if (!chat_tables(r, r.views, slot, writes, err)) return false;
    for (const auto& w : writes) {
        if (!r.card.put(w.va, w.values.data(), w.values.size() * 4u, err)) {
            return (err = "slot " + std::to_string(slot) + " tables: " + err, false);
        }
    }
    r.table_slot  = slot;
    r.table_epoch = epoch;
    return true;
}

}  // namespace banz::core::session
