// SPDX-License-Identifier: Apache-2.0
#pragma once
// The matrix attention's key lists of one step written by the host: which pool block and which row of it every key of a
// query row sits in, and a mask of the live ones. Only for a card without the kernel that makes them itself (then the
// check below still says whether a step's rows fit the planned lists). A row reads its window ring first, oldest key
// first, then the listed keys behind the window through the chat's block table. No model: the numbers come from the
// caller's KV views (reads_compressed and read_block_rows of their own namespace), its bucket's tables and its metadata.
#include <cstddef>
#include <type_traits>
#ifndef BANZ_DD_MME_ATTN_HOST_FIXTURE
#include "banz/core/attention/row_meta.hpp"
#include "banz/core/session/host_card.hpp"
#endif

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace banz::core::session {

struct KeyListShape {
    uint32_t rows    = 0u;
    uint32_t keys    = 0u;     // keys a row's list holds
    bool     by_card = false;  // the card makes the lists
    bool     dense   = false;  // it lists every key, not the picked ones
};

struct KeyListAddrs {
    uint64_t blocks = 0ULL, rows = 0ULL, mask = 0ULL;
};

// The host's copy of the block table the card reads at `block_va`, nullptr without one or when the card filled rows of
// it that the host copy lacks (row_fill.hpp); `stride` entries a row.
template <class Plan>
const int32_t* host_block_table(const Plan& bp, uint64_t block_va, size_t& stride) noexcept {
    for (size_t t = 0u; t < bp.table_vas.size() && !bp.host_stale; ++t) {
        if (bp.table_vas[t] != block_va) continue;
        stride = bp.table_per_row[t];
        if (bp.table_host.ready()) {
            return reinterpret_cast<const int32_t*>(static_cast<const uint8_t*>(bp.table_host.host) + bp.table_offsets[t]);
        }
        return t < bp.table_bufs.size() ? bp.table_bufs[t].values.data() : nullptr;
    }
    return nullptr;
}

// One layer's keys as the lists count them.
struct RowKeys {
    int32_t q_pos = -1, held = 0, listed = 0;  // the query's position, the keys it may see, the ones its list names
    RowKeys(const int32_t* meta, uint32_t row, uint32_t list_width) {
        const RowMeta m = read_row_meta(meta, row);
        q_pos = m.q_pos, held = m.keys, listed = std::min<int32_t>(m.listed, static_cast<int32_t>(list_width));
    }
    bool past(int32_t window) const noexcept { return q_pos >= 0 && held > window && listed > window; }
};

// Every row's keys fit the planned lists on every layer, and the host has what it needs to write them. Before a step
// goes the direct way: afterwards nothing may refuse. `meta_bytes`: one row's metadata.
template <class Plan>
bool key_lists_fit(const Plan& bp, const KeyListShape& s, size_t meta_bytes) noexcept {
    if (s.rows == 0u || s.keys == 0u || bp.slab == nullptr || bp.views.kv.empty()) return false;
    for (size_t i = 0u; i < bp.views.kv.size(); ++i) {
        const auto& kv = bp.views.kv[i];
        const auto& at = bp.slab->slice(i);
        if (at.seq_meta_bytes < size_t(s.rows) * meta_bytes) return false;
        const int32_t* meta  = reinterpret_cast<const int32_t*>(bp.slab->data() + at.seq_meta_offset);
        bool           table = false;
        for (uint32_t q = 0u; q < s.rows; ++q) {
            const RowKeys k(meta, q, kv.list_width);
            if (k.q_pos < 0 || k.held <= 0) continue;
            if ((s.by_card && s.dense ? k.held : k.listed) > static_cast<int32_t>(s.keys)) return false;
            table = table || (!s.by_card && reads_compressed(kv) && k.past(static_cast<int32_t>(kv.window)));
        }
        size_t stride = 0u;
        if (table && (host_block_table(bp, kv.block_va, stride) == nullptr || stride < kv.read_blocks)) return false;
    }
    return true;
}

class HostKeyLists {
public:
    void clear() { ++generation_; blocks_.clear(), rows_.clear(), mask_.clear(), listed_.clear(); }

    // The lists of layer `layer` (and of every layer that reads its pool) to the card at `to`. `Lists`: the attention's
    // list layout (set_row, ring_block). `R`: the caller's rank by its field names (card, cfg, list_slice).
    template <class Lists, class R, class Plan, class Dispatch = std::nullptr_t>
    bool stage(R& r, const Plan& bp, const KeyListShape& s, const KeyListAddrs& to, uint32_t layer, const int32_t* row_slots,
               std::string* err, Dispatch dispatch = nullptr) {
        const std::string at = " at L" + std::to_string(layer);
        size_t            i  = 0u;
        while (i < bp.views.kv.size() && bp.views.kv[i].layer != static_cast<int32_t>(layer)) ++i;
        if (i == bp.views.kv.size() || bp.slab == nullptr || row_slots == nullptr) return refuse(err, "missing KV view or metadata slab" + at);
        if (to.blocks == 0ULL || to.rows == 0ULL || to.mask == 0ULL || s.keys == 0u) return refuse(err, "workspace key-list buffers not allocated");
        const auto&    kv   = bp.views.kv[i];
        const int32_t* meta = reinterpret_cast<const int32_t*>(bp.slab->data() + bp.slab->slice(i).seq_meta_offset);
        Pool           pool{};
        if (!find_pool(r, bp, kv, i, meta, s.rows, at, pool, err)) return false;
        blocks_.resize(size_t(s.rows) * s.keys), rows_.resize(size_t(s.rows) * s.keys), mask_.resize(size_t(s.rows) * (s.keys / 32u));
        const Lists lists{s.rows, s.keys, blocks_.data(), rows_.data(), mask_.data()};
        Row         out(s.keys);
        for (uint32_t q = 0u; q < s.rows; ++q) {
            const RowKeys k(meta, q, kv.list_width);
            out.n = 0u;
            if (k.q_pos >= 0 && k.listed > 0 && k.held > 0) {
                if (!ring_keys<Lists>(kv, k, row_slots[q], out)) return refuse(err, "window key count exceeds keys_per_row");
                if (pool.used && k.past(static_cast<int32_t>(kv.window)) && !pool_keys(kv, k, pool, q, out)) {
                    return refuse(err, "sparse key count exceeds keys_per_row");
                }
            }
            if (!lists.set_row(q, out.block.data(), out.row.data(), out.n)) return refuse(err, "set_row failed" + at);
        }
        // The ordinary instantiation has no dispatcher or pitch calculation. Only
        // the owner of the freshly resolved, private rows can commit a short DMA.
        if constexpr (!std::is_same_v<Dispatch, std::nullptr_t>) {
            if (!s.by_card && !bp.host_stale && s.rows == 6u && s.keys == 640u) {
                Lists resolved = lists;
                const auto done = dispatch(resolved, kv, meta, pool.used, generation_, err);
                if (done.has_value()) return *done;
                if (resolved.keys_per_row != s.keys) return refuse(err, "short MLA changed fallback pitch");
            }
        }
        const std::vector<Card::PutSlice> slices = {{to.blocks, blocks_.data(), blocks_.size() * sizeof(int32_t), 0ULL},
                                                    {to.rows, rows_.data(), rows_.size() * sizeof(int32_t), 0ULL},
                                                    {to.mask, mask_.data(), mask_.size() * sizeof(uint32_t), 0ULL}};
        std::string why;
        return r.card.put_batch(slices, why) || refuse(err, "key-list H2D failed" + at + ": " + why);
    }

    // One ticket per synchronous step. clear() also invalidates an outstanding snapshot.
    uint64_t begin_resolution() noexcept { return ++generation_; }

private:
    uint64_t generation_ = 0;
    struct Row {
        explicit Row(uint32_t keys) : block(keys), row(keys) {}
        std::vector<int32_t> block, row;
        uint32_t             n = 0u;
        bool add(int32_t b, int32_t r) {
            if (n >= block.size()) return false;
            block[n] = b, row[n++] = r;
            return true;
        }
    };
    // The compressed keys behind the window: the chats' block tables, and the picked keys (nullptr: all in order).
    struct Pool {
        bool           used   = false;
        const int32_t* table  = nullptr;
        size_t         stride = 0u;
        const int32_t* listed = nullptr;
    };

    static bool refuse(std::string* err, const std::string& why) {
        if (err != nullptr) *err = "dd_mme_attn: " + why;
        return false;
    }

    template <class R, class Plan, class Kv>
    bool find_pool(R& r, const Plan& bp, const Kv& kv, size_t i, const int32_t* meta, uint32_t rows, const std::string& at,
                   Pool& out, std::string* err) {
        for (uint32_t q = 0u; q < rows && reads_compressed(kv) && !out.used; ++q) {
            out.used = RowKeys(meta, q, kv.list_width).past(static_cast<int32_t>(kv.window));
        }
        if (!out.used) return true;
        out.table = host_block_table(bp, kv.block_va, out.stride);
        if (out.table == nullptr || out.stride < kv.read_blocks) return refuse(err, "missing host block_tables" + at);
        const size_t n = size_t(rows) * kv.list_width;
        if (r.cfg != nullptr && r.cfg->indexer) {
            std::string why;
            listed_.resize(n);
            if (!r.card.get(kv.mask_va, listed_.data(), n * sizeof(int32_t), why)) return refuse(err, "sparse list D2H failed" + at + ": " + why);
            out.listed = listed_.data();
        } else if (i < r.list_slice.size()) {
            const auto& sl = bp.slab->slice(r.list_slice[i]);
            if (sl.mask_bytes >= n * sizeof(int32_t)) out.listed = reinterpret_cast<const int32_t*>(bp.slab->data() + sl.mask_offset);
        }
        return true;
    }

    // The window's keys sit in the chat's ring, `ring` rows long, at their position.
    template <class Lists, class Kv>
    static bool ring_keys(const Kv& kv, const RowKeys& k, int32_t slot, Row& out) {
        const int32_t w = static_cast<int32_t>(kv.window), ring = static_cast<int32_t>(kv.ring);
        if (w <= 0 || ring <= 0 || slot < 0 || slot >= static_cast<int32_t>(kv.slots)) return true;
        const int32_t at_w = k.q_pos % w, at_ring = k.q_pos % ring;
        for (int32_t s = 0; s < std::min(w, k.listed); ++s) {
            int32_t e = at_w + 1 + s;
            if (e >= w) e -= w;
            if (e > k.q_pos || e >= k.held) continue;
            const int32_t back = at_w - e + (at_w < e ? w : 0);
            const int32_t row  = at_ring - back + (at_ring < back ? ring : 0);
            if (!out.add(Lists::ring_block(static_cast<uint32_t>(slot)), row)) return false;
        }
        return true;
    }

    template <class Kv>
    static bool pool_keys(const Kv& kv, const RowKeys& k, const Pool& pool, uint32_t q, Row& out) {
        const int32_t a_block = static_cast<int32_t>(read_block_rows(kv)), w = static_cast<int32_t>(kv.window);
        if (a_block <= 0) return true;
        const int32_t  blocks = static_cast<int32_t>(kv.pool_rows / static_cast<uint32_t>(a_block));
        const int32_t* table  = pool.table + size_t(q) * pool.stride;
        const int32_t* listed = pool.listed != nullptr ? pool.listed + size_t(q) * kv.list_width : nullptr;
        for (int32_t s = w; s < k.listed; ++s) {
            const int32_t e = listed != nullptr ? listed[s] : s;
            if (e < w || e >= k.held) continue;
            const int32_t key = e - w, b = key / a_block;
            if (b >= static_cast<int32_t>(kv.read_blocks)) continue;
            const int32_t held_by = table[b];
            if (held_by < 0 || held_by >= blocks) continue;
            if (!out.add(held_by, key - b * a_block)) return false;
        }
        return true;
    }

    std::vector<int32_t>  blocks_, rows_, listed_;
    std::vector<uint32_t> mask_;
};

}  // namespace banz::core::session
