// SPDX-License-Identifier: Apache-2.0
#pragma once
// The small tables one step reads, row by row: each sink layer's row counts and attention list, a padded row bucket's
// own views, the block tables pointed at each row's chat slot (only the rows that moved are written), and the step
// inputs of several rows merged into one launch's. No model: `R` is the caller's rank (chat_memory.hpp), `B` its bucket
// plan; what a row's counts and list hold comes from the caller (`rules`, below), the sizes are R::kChat.
//
// rules.row(kv, position, card_topk, seq, list, err)  one real row's counts and list of sink layer `kv`
#include "banz/activation_plan.hpp"
#include "banz/core/async_host_pipe.hpp"
#include "banz/core/attention/row_meta.hpp"
#include "banz/core/attention/window_ring.hpp"
#include "banz/core/ladder_carry.hpp"
#include "banz/core/pinned_host.hpp"
#include "banz/core/session/chat_memory.hpp"
#include "banz/core/session/launch_rows.hpp"
#include "banz/core/session/row_fill.hpp"
#include "banz/core/setup_watch.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace banz::core::session {

// One padded row bucket's step on a rank: its own driver compiled at the bucket's launch rows, its views (the rank's KV
// pool, index key pools, compressor tails and RoPE tables, with its own read and write tables, row counts, lists and
// candidates of the bucket's rows), its arena and the launch row slots its tables were last written for.
template <class Views, class Driver, class TableWrite>
struct BucketPlan {
    using Write = TableWrite;
    Views                     views;  // before the driver: its external provider points here, so it outlives it
    Driver                    driver;
    std::unique_ptr<MetaSlab> slab;   // each sink layer's {4, rows} row counts and own {list_width, rows} list
    uint64_t                  slab_dev_va = 0u;  // host mapping of slab->data() for zero copy H2D
    uint64_t                  meta_va     = 0u;
    uint64_t                  arena       = 0u;
    // BANZ_CORE_ASYNC_HOST_PIPE: a second slab, filled for the next step while the card runs this one (prepare_next_meta)
    // and swapped with `slab` when that step comes; the running step only ever reads `slab`. Null: off.
    std::unique_ptr<MetaSlab> spare;
    uint64_t                  spare_dev_va = 0u;
    bool                      meta_whole   = false;  // the last tables were one whole slab, sent at once, no tree
    // the copy left out: the caller's attention reads the host slab
    bool                      meta_h2d_deferred = false;
    std::vector<int32_t>      table_slots;  // a slot a launch row, -1 a padding row; empty before the first write
    std::vector<uint32_t>     slot_epochs;  // the shared pages' epoch of each slot when its rows were last written
    std::vector<TableWrite>   table_bufs;   // host staging buffers when no host memory can be mapped
    std::unordered_map<uint32_t, std::vector<TableWrite>> slot_tables_cache;  // a slot's one row table templates
    banz::core::PinnedHost    table_host;   // pinned host staging for all tables
    bool                      table_map_failed = false;
    bool                      host_stale = false;  // the card filled rows itself: the host copy lacks them (row_fill.hpp)
    std::vector<uint64_t>     table_vas;      // card address of each table
    std::vector<size_t>       table_offsets;  // 64 B aligned byte offset inside table_host of each table
    std::vector<size_t>       table_per_row;  // int32 entries a row of each table
    std::vector<size_t>       ladder_cuts;    // the plan's first op of a layer (0: none), SIZE_MAX unread
    // BANZ_CORE_LADDER_ROWS: what a launch brings here from the plan of {rows} at {layer}, by address; empty: refused
    std::map<std::pair<uint32_t, uint32_t>, std::vector<CarriedBuffer>> ladder_carries;

    BucketPlan() = default;
    BucketPlan(const BucketPlan&)            = delete;
    BucketPlan& operator=(const BucketPlan&) = delete;
    ~BucketPlan() { table_host.release(); }
};

// The largest bucket with a second slab: decode launches with their drafts; larger ones hold prompt pieces.
inline constexpr uint32_t kPrepMostRows = 96u;

// What a rank prepares behind its launch: the counts and lists of one bucket at these launch row positions.
struct NextMetaKey {
    const void*          bucket = nullptr;
    std::vector<int32_t> positions;
    bool operator==(const NextMetaKey&) const = default;
};
struct InSpare {};  // the tables themselves lie in the bucket's spare slab
using MetaPrep = pipe::NextPrep<NextMetaKey, InSpare>;

// The rank's host trace (BANZ_CORE_STEP_HOST_TRACE=1, R::host_trace); nullptr when off or the rank keeps none.
template <class R>
inline pipe::trace::StepHost* host_trace_of(R& r) noexcept {
    if constexpr (requires { r.host_trace; }) return pipe::trace::on() ? &r.host_trace : nullptr;
    return nullptr;
}

inline std::span<const uint8_t> int_bytes(const std::vector<int32_t>& v) {
    return {reinterpret_cast<const uint8_t*>(v.data()), v.size() * sizeof(int32_t)};
}

// Sink layer i's seq_meta into its slice and its list into the slice it reads (`lists`: a shared list's source's).
// Packed in layer order as the per-buffer copies land, the host slab holds the bytes those copies leave on the card.
inline bool pack_meta(MetaSlab& slab, const std::vector<size_t>& lists, size_t i,
                      const std::vector<int32_t>& seq, const std::vector<int32_t>& list) {
    return i < lists.size() && slab.pack(i, int_bytes(seq), {}) && slab.pack(lists[i], {}, int_bytes(list));
}

// Every sink layer's seq_meta and list at position `p`, packed into the host slab, then on the card in one H2D copy
// of the slab. The card's indexer writes the top-k part of its lists, so with it on (or `whole` off) each
// buffer is copied alone and the card's part is never overwritten.
template <class R, class Rules>
inline bool write_meta(R& r, int32_t p, bool whole, const Rules& rules, std::string& err) {
    if (r.meta_slab == nullptr || r.list_slice.size() != r.views.kv.size()) {
        return (err = "seq_meta and list slab: not set up", false);
    }
    pipe::trace::StepHost* const host = host_trace_of(r);
    const pipe::trace::Span      prep(host, pipe::trace::kPrep);
    std::vector<int32_t> seq, list;
    const std::vector<int32_t> empty_list;
    for (size_t i = 0; i < r.views.kv.size(); ++i) {
        const auto& kv = r.views.kv[i];
        seq.clear();
        list.clear();
        if (!rules.row(kv, p, r.cfg->indexer, seq, list, err)) {
            return (err = "layer " + std::to_string(kv.layer) + ": " + err, false);
        }
        const bool owns_list = r.list_slice[i] == i;
        if (whole && !pack_meta(*r.meta_slab, r.list_slice, i, seq, owns_list ? list : empty_list)) {
            return (err = "layer " + std::to_string(kv.layer) + ": seq_meta or list past its slab part", false);
        }
        if (whole) continue;
        const pipe::trace::Span h2d(host, pipe::trace::kH2d);
        if (!r.card.put(kv.meta_va, seq.data(), seq.size() * 4u, err) ||
            (owns_list && !r.card.put(kv.mask_va, list.data(), list.size() * 4u, err))) {
            return false;
        }
    }
    const pipe::trace::Span h2d(host, pipe::trace::kH2d);
    return !whole || r.card.put(r.meta_va, r.meta_slab->data(), r.meta_slab->size(), err);
}

// A new zeroed device buffer of `bytes` bytes; 0 on failure.
using TakeFn = std::function<uint64_t(uint64_t bytes)>;

// The bucket's sink layer views of `rows` launch rows: the rank's (b.views on entry) with their own read and write
// tables, and their seq_meta and lists in one slab (`lists`: the slab part each layer's list reads, list_slices).
template <class B>
inline bool bucket_kv(B& b, const std::vector<size_t>& lists, uint32_t rows, const TakeFn& take,
                      uint32_t meta_bytes, std::string& err) {
    if (lists.size() != b.views.kv.size()) return (err = "bucket views: no list slice a sink layer", false);
    std::vector<LayerBytes> parts;
    for (size_t i = 0; i < lists.size(); ++i) {
        const size_t list = lists[i] == i ? size_t(b.views.kv[i].list_width) * 4u * rows : 0u;
        parts.push_back({b.views.kv[i].layer, size_t(meta_bytes) * rows, list});
    }
    const auto new_slab = [&] {
        auto slab = std::make_unique<MetaSlab>(std::span<const LayerBytes>(parts));
        for (size_t i = 0; i < lists.size(); ++i) {
            const auto& sl = slab->slice(i);
            if (sl.mask_bytes > 0u) std::memset(slab->data() + sl.mask_offset, 0xFF, sl.mask_bytes);
        }
        return slab;
    };
    b.slab = new_slab();
    if (pipe::on() && rows > 1u && rows <= kPrepMostRows) b.spare = new_slab();
    b.meta_va = take(b.slab->size());
    for (size_t i = 0; i < lists.size() && b.meta_va != 0u; ++i) {
        auto& kv = b.views.kv[i];
        kv.table_rows     = rows;
        uint64_t shared_blk = 0u;
        if (kv.read_split && kv.list_width > 0u && kv.read_ratio > 0u) {
            for (size_t j = 0; j < i; ++j) {
                const auto& prev = b.views.kv[j];
                if (prev.read_split && prev.list_width > 0u && prev.kv_source == kv.kv_source &&
                    prev.read_ratio == kv.read_ratio && prev.read_blocks == kv.read_blocks && prev.slots == kv.slots) {
                    shared_blk = prev.block_va;
                    break;
                }
            }
        }
        kv.block_va       = shared_blk != 0u ? shared_blk : take(uint64_t(kv.read_blocks) * 4u * rows);
        const bool share_wt = kv.write_blocks > 0u && kv.read_split && kv.list_width > 0u &&
                              kv.write_blocks == kv.read_blocks && kv.kv_source == kv.layer &&
                                  kv.read_ratio == kv.ratio;
        kv.table_va       = kv.write_blocks == 0u ? 0u
            : (share_wt ? kv.block_va : take(uint64_t(kv.write_blocks) * 4u * rows));
        kv.meta_va        = b.meta_va + b.slab->slice(i).seq_meta_offset;
        kv.mask_va        = b.meta_va + b.slab->slice(lists[i]).mask_offset;
        if (kv.block_va == 0u || (kv.write_blocks > 0u && kv.table_va == 0u)) {
            return (err = "bucket tables of layer " + std::to_string(kv.layer) + ": " + err, false);
        }
    }
    return b.meta_va != 0u || (err = "bucket seq_meta and list slab: " + err, false);
}

// The bucket table of index source i's key source (an earlier owned key pool), 0 when none.
template <class Index>
inline uint64_t source_table(const std::vector<Index>& xs, size_t i) {
    for (size_t j = 0; j < i; ++j) {
        if (xs[j].layer == xs[i].key_source) return xs[j].table_va;
    }
    return 0u;
}

// The bucket's indexer views of `rows` launch rows: its own candidates and owned key pools' tables (readers share
// their source's), each list the bucket's own (its sink layer's), the rank's key pools.
template <class B>
inline bool bucket_indexer(B& b, uint32_t rows, const TakeFn& take, std::string& err) {
    uint64_t cand = 0u;
    for (size_t i = 0; i < b.views.indexer.size(); ++i) {
        auto& x = b.views.indexer[i];
        if (cand == 0u) cand = take(uint64_t(x.cand) * 4u * rows);
        x.table_rows = rows;
        x.cand_va    = cand;
        for (const auto& kv : b.views.kv) {
            if (kv.layer == x.layer) x.list_va = kv.mask_va;
        }
        x.table_va = x.key_source == x.layer ? take(uint64_t(x.blocks) * 4u * rows) : source_table(b.views.indexer, i);
        if (cand == 0u || x.table_va == 0u) {
            return (err = "bucket indexer views of layer " + std::to_string(x.layer) + ": " + err, false);
        }
    }
    return true;
}

// The views of a bucket of `rows` launch rows from the rank's one row views `one` (paged for its slots).
template <class Views, class B>
inline bool bucket_views(const Views& one, const std::vector<size_t>& lists, uint32_t rows,
                         const TakeFn& take, uint32_t meta_bytes, B& b, std::string& err) {
    if (rows == 0u) return (err = "a bucket of no rows", false);
    b.views = one;
    b.table_slots.clear();
    return bucket_kv(b, lists, rows, take, meta_bytes, err) && bucket_indexer(b, rows, take, err);
}

// Drops what bucket `b` keeps of every slot whose shared pages moved since it wrote them: the slot's table template,
// and the slot of its launch rows (-2: no slot, so the next launch writes them again).
template <class R, class B>
inline void expire_moved_slots(const R& r, B& b) {
    const auto* kp = r.cfg->kv_pages;
    if (kp == nullptr) return;
    b.slot_epochs.resize(slots_of(r), 0u);
    for (uint32_t s = 0u; s < slots_of(r); ++s) {
        if (b.slot_epochs[s] == kp->epoch(s)) continue;
        b.slot_epochs[s] = kp->epoch(s);
        b.slot_tables_cache.erase(s);
        std::replace(b.table_slots.begin(), b.table_slots.end(), static_cast<int32_t>(s), -2);
    }
}

// The rows of `runs` the host did not send (sent_rows(t, begin, end) of them stand on the card), copied on the card.
template <class R, class B, class Runs, class SentRows>
inline bool fill_runs(R& r, B& b, const Runs& runs, const SentRows& sent_rows, std::string& err) {
    size_t     copies = 0u, longest = 0u;
    const auto copy = [&](uint64_t to, uint64_t from, uint64_t bytes) {
        return (++copies, card_copy(r, b, to, from, bytes, err));
    };
    for (size_t t = 0u; t < b.table_vas.size(); ++t) {
        const size_t row_bytes = b.table_per_row[t] * sizeof(int32_t);
        for (const auto& run : runs) {
            const size_t rows = run.e - run.b, sent = sent_rows(t, run.b, run.e);
            if (sent == rows) continue;
            b.host_stale = true;
            longest      = std::max(longest, rows);
            if (!spread_rows(b.table_vas[t] + run.b * row_bytes, row_bytes, rows, sent, copy)) return false;
        }
    }
    if (copies > 0u && r.rank == 0u) say_row_fill(longest, kSeedRows, copies);
    return true;
}

// The bucket's tables pointed at each launch row's slot (padding rows reach no block), written
// only when the launch's slots change. Tracks dirty row ranges, caches per-slot 1-row templates, and stages directly
// into a persistent map_host() pinned THP buffer when available for zero-copy direct PDMA.
//
// card_copy(r, b, to, from, bytes, err)  the caller's exact copy on the card, ended when it returns (row_fill.hpp)
template <class R, class B>
inline bool point_batch_tables(R& r, B& b, const std::vector<int32_t>& slots, std::string& err) {
    using Writes = std::vector<typename B::Write>;
    const size_t nrows = slots.size();
    if (nrows == 0u) return (err = "batch tables: empty slot list", false);
    pipe::trace::StepHost* const host = host_trace_of(r);
    const pipe::trace::Span      prep(host, pipe::trace::kPrep);
    expire_moved_slots(r, b);

    const bool first_init = (b.table_slots.size() != nrows) || b.table_vas.empty();
    const auto t_setup    = std::chrono::steady_clock::now();
    if (!first_init) {
        bool all_match = true;
        for (size_t j = 0u; j < nrows; ++j) {
            if (slots[j] >= 0 && b.table_slots[j] != slots[j]) {
                all_match = false;
                break;
            }
        }
        if (all_match) return true;
    }

    int64_t last_sl = -1;
    const Writes* last_one = nullptr;
    auto get_slot_tpl = [&](uint32_t sl, const Writes*& ptr) -> bool {
        if (static_cast<int64_t>(sl) == last_sl && last_one != nullptr) {
            ptr = last_one;
            return true;
        }
        auto it = b.slot_tables_cache.find(sl);
        if (it == b.slot_tables_cache.end()) {
            Writes raw;
            if (!chat_tables(r, b.views, sl, raw, err)) return false;
            it = b.slot_tables_cache.emplace(sl, std::move(raw)).first;
        }
        last_sl  = static_cast<int64_t>(sl);
        last_one = &it->second;
        ptr      = last_one;
        return true;
    };

    if (first_init) {
        const Writes* tpl0 = nullptr;
        if (!get_slot_tpl(slots[0] < 0 ? 0u : static_cast<uint32_t>(slots[0]), tpl0)) return false;
        const size_t nt = tpl0->size();
        b.table_vas.resize(nt);
        b.table_per_row.resize(nt);
        b.table_offsets.resize(nt);
        size_t total_bytes = 0u;
        for (size_t t = 0u; t < nt; ++t) {
            b.table_vas[t]     = (*tpl0)[t].va;
            b.table_per_row[t] = (*tpl0)[t].values.size();
            b.table_offsets[t] = total_bytes;
            const size_t tbytes = b.table_per_row[t] * nrows * sizeof(int32_t);
            total_bytes         = (total_bytes + tbytes + 63u) & ~size_t(63u);
        }
        if (!b.table_map_failed && b.table_host.host == nullptr && total_bytes > 0u && r.card.dev().is_open()) {
            std::string merr;
            b.table_map_failed = !b.table_host.open(r.card.dev(), (total_bytes + 4095u) & ~size_t(4095u), 0xFFu,
                                                    banz::core::huge_hint(), merr,
                                                    "launch tables of " + std::to_string(nrows) + " rows, rank " +
                                                        std::to_string(r.rank));
        }
        if (!b.table_host.ready()) {
            b.table_bufs.resize(nt);
            for (size_t t = 0u; t < nt; ++t) {
                b.table_bufs[t].va = b.table_vas[t];
                b.table_bufs[t].values.assign(b.table_per_row[t] * nrows, -1);
            }
        }
    }

    const size_t nt = b.table_vas.size();
    const bool use_pinned = b.table_host.ready();

    const bool fill = !first_init && row_fill_on();

    // Collect dirty row runs [rb, re) coalescing small clean gaps (<= 16 rows) to avoid PDMA fragmentation.
    struct RowRun { size_t b = 0u, e = 0u; };
    std::vector<RowRun> runs;
    if (first_init) {
        runs.push_back(RowRun{0u, nrows});
    } else {
        // A clean row is sent again from the host copy, so only while that copy holds every row.
        const size_t kGapCoalesce = fill || b.host_stale ? 0u : 16u;
        for (size_t j = 0u; j < nrows; ++j) {
            if (slots[j] >= 0 && b.table_slots[j] != slots[j]) {
                if (!runs.empty() && j <= runs.back().e + kGapCoalesce) {
                    runs.back().e = j + 1u;
                } else {
                    runs.push_back(RowRun{j, j + 1u});
                }
            }
        }
    }

    auto tbl_dst_ptr = [&](size_t t, size_t row) noexcept -> int32_t* {
        if (use_pinned) {
            return reinterpret_cast<int32_t*>(static_cast<uint8_t*>(b.table_host.host) + b.table_offsets[t]) +
                   row * b.table_per_row[t];
        }
        return b.table_bufs[t].values.data() + row * b.table_per_row[t];
    };

    std::vector<int32_t> prev_slots = std::move(b.table_slots);
    b.table_slots.clear();  // fail-closed: a partial write leaves no slot pattern that would skip the rewrite

    // Build contiguous dirty sub-runs once and pre-resolve per-slot templates before any PDMA submission.
    struct DirtySubRun {
        size_t                             begin = 0u;
        size_t                             end   = 0u;
        int32_t                            slot  = -1;
        const Writes* tpl   = nullptr;
    };
    std::vector<DirtySubRun> sub_runs;
    sub_runs.reserve(runs.size() * 2u);
    for (const RowRun& run : runs) {
        for (size_t j = run.b; j < run.e;) {
            const int32_t sl = slots[j];
            if (sl < 0) {
                size_t sub_e = j + 1u;
                while (sub_e < run.e && slots[sub_e] < 0) ++sub_e;
                if (first_init) sub_runs.push_back(DirtySubRun{j, sub_e, -1, nullptr});
                j = sub_e;
                continue;
            }
            if (!first_init && prev_slots[j] == sl) {
                ++j;
                continue;
            }
            size_t sub_e = j + 1u;
            while (sub_e < run.e && slots[sub_e] == sl && (first_init || prev_slots[sub_e] != sl)) ++sub_e;
            const Writes* one = nullptr;
            if (!get_slot_tpl(static_cast<uint32_t>(sl), one)) return false;
            if (one->size() != nt) return (err = "batch tables: slot table count mismatch", false);
            sub_runs.push_back(DirtySubRun{j, sub_e, sl, one});
            if (!first_init) {
                for (size_t k = j; k < sub_e; ++k) prev_slots[k] = sl;
            }
            j = sub_e;
        }
    }

    // With the card's fill a run is one chat's rows, and the host sends each table's first ones only.
    if (fill) {
        runs.clear();
        for (const DirtySubRun& sr : sub_runs) runs.push_back(RowRun{sr.begin, sr.end});
    }
    const auto sent_rows = [&](size_t t, size_t begin, size_t end) {
        const size_t row_bytes = b.table_per_row[t] * sizeof(int32_t);
        return rows_sent(fill, b.table_vas[t] + begin * row_bytes, row_bytes, end - begin);
    };

    auto fill_table_rows = [&](size_t t) {
        const size_t per_row = b.table_per_row[t];
        if (per_row == 0u) return;
        const size_t row_bytes = per_row * sizeof(int32_t);
        for (const DirtySubRun& sr : sub_runs) {
            const size_t cnt = sent_rows(t, sr.begin, sr.end);
            int32_t*     dst = tbl_dst_ptr(t, sr.begin);
            if (sr.tpl == nullptr) {
                std::memset(dst, 0xFF, cnt * row_bytes);
                continue;
            }
            const auto& vals = (*sr.tpl)[t].values;
            // Power-of-2 doubling memcpy keeps large same-slot runs on L1/L2-warm wide ERMS copies.
            std::memcpy(dst, vals.data(), row_bytes);
            size_t copied = 1u;
            while (copied < cnt) {
                const size_t chunk = std::min(copied, cnt - copied);
                std::memcpy(dst + copied * per_row, dst, chunk * row_bytes);
                copied += chunk;
            }
        }
    };

    const pipe::trace::Span h2d(host, pipe::trace::kH2d);  // submits, waits and card fills; the CPU fill is prep
    if (use_pinned) {
        // Table-major pipelined fill + async H2D PDMA: overlaps PCIe transfer of table t with CPU fill of table t+1.
        auto&    dev         = r.card.dev();
        uint64_t last_target = 0ULL;
        bool     pending     = false;
        for (size_t t = 0u; t < nt; ++t) {
            const size_t per_row = b.table_per_row[t];
            if (per_row == 0u) continue;
            {
                const pipe::trace::Span fill_prep(host, pipe::trace::kPrep);
                fill_table_rows(t);
            }
            for (const RowRun& run : runs) {
                const size_t   rcnt      = sent_rows(t, run.b, run.e);
                const size_t   bytes     = rcnt * per_row * sizeof(int32_t);
                if (bytes == 0u) continue;
                const uint64_t row_off_b = static_cast<uint64_t>(run.b) * per_row * sizeof(int32_t);
                const uint64_t dst_va    = b.table_vas[t] + row_off_b;
                const uint64_t src_va    = b.table_host.dev_va + b.table_offsets[t] + row_off_b;
                if (!dev.submit_pdma_async(ge::kPdmaHost2Dev, dst_va, src_va, bytes, &last_target, &err)) {
                    if (pending) {
                        std::string drain_err;
                        (void)dev.wait_pdma_cg(ge::kPdmaHost2Dev, last_target, 5000.0, &drain_err);
                    }
                    return (err = "batch tables: " + err, false);
                }
                pending = true;
            }
        }
        if (pending && !dev.wait_pdma_cg(ge::kPdmaHost2Dev, last_target, 5000.0, &err)) {
            return (err = "batch tables: " + err, false);
        }
    } else {
        {
            const pipe::trace::Span fill_prep(host, pipe::trace::kPrep);
            for (size_t t = 0u; t < nt; ++t) fill_table_rows(t);
        }
        std::vector<Card::PutSlice> slices;
        slices.reserve(nt * runs.size());
        for (const RowRun& run : runs) {
            for (size_t t = 0u; t < nt; ++t) {
                const size_t rcnt    = sent_rows(t, run.b, run.e);
                const size_t per_row = b.table_per_row[t];
                const size_t bytes   = rcnt * per_row * sizeof(int32_t);
                if (bytes == 0u) continue;
                const uint64_t row_off_b = static_cast<uint64_t>(run.b) * per_row * sizeof(int32_t);
                const uint64_t dst_va    = b.table_vas[t] + row_off_b;
                slices.push_back(Card::PutSlice{dst_va, b.table_bufs[t].values.data() + run.b * per_row,
                                                    bytes, 0ULL});
            }
        }
        if (!r.card.put_batch(slices, err)) return (err = "batch tables: " + err, false);
    }
    if (first_init) b.host_stale = false;
    if (fill && !fill_runs(r, b, runs, sent_rows, err)) return (err = "batch tables: " + err, false);
    if (first_init) {
        b.table_slots = slots;
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_setup)
                              .count();
        (void)banz::core::note_setup("launch tables", nrows, ms, r.rank == 0u);
    } else {
        b.table_slots = std::move(prev_slots);
    }
    return true;
}

// One launch row's seq_meta and list of sink layer `kv`: a real row's at its position (rules.row), a padding row's
// {0, -1, 0, 0} with as many -1 entries as a real row's list.
template <class Rules, class Kv>
inline bool row_meta(const Rules& rules, const Kv& kv, int32_t p, bool card_topk, std::vector<int32_t>& seq,
                     std::vector<int32_t>& list, std::string& err) {
    if (p >= 0) return rules.row(kv, p, card_topk, seq, list, err);
    seq = {0, -1, 0, 0};
    list.assign(card_topk && reads_compressed(kv) ? kv.window : kv.list_width, -1);
    return true;
}

// Sink layer `kv`'s seq_meta {4, rows} and list {list_width, rows} over launch rows at `positions` (-1: padding),
// -1 past each row's entries; `host_len` gets the entries the host gives a row (with the card's top-k, its ring part).
template <class Rules, class Kv>
inline bool layer_meta(const Rules& rules, uint32_t top_k, const Kv& kv, const std::vector<int32_t>& positions,
                       bool card_topk,
                       std::vector<int32_t>& seq, std::vector<int32_t>& list, size_t& host_len, std::string& err,
                       bool need_list = true) {
    seq.assign(positions.size() * 4u, 0);
    if (need_list) list.assign(positions.size() * kv.list_width, -1);
    std::vector<int32_t> s, l;
    for (size_t j = 0; j < positions.size(); ++j) {
        if (!need_list) {
            const int32_t p = positions[j];
            if (p < 0) {
                seq[j * 4u + 1u] = -1;
            } else if (card_topk && reads_compressed(kv)) {
                const uint32_t groups = uint32_t(p + 1) / kv.read_ratio;
                write_row_meta(&seq[j * 4u], {static_cast<int32_t>(kv.window + groups), p, 0u,
                                              static_cast<int32_t>(kv.window + std::min(groups, top_k))});
            } else {
                const bool ok = row_meta(rules, kv, p, card_topk, s, l, err);
                if (!ok || s.size() != 4u) return false;
                std::copy(s.begin(), s.end(), seq.begin() + std::ptrdiff_t(j * 4u));
            }
            continue;
        }
        const bool ok = row_meta(rules, kv, positions[j], card_topk, s, l, err);
        if (!ok || s.size() != 4u || l.size() > kv.list_width) {
            const std::string why = ok ? "seq_meta or list off its shape" : err;
            return (err = "layer " + std::to_string(kv.layer) + ", launch row " + std::to_string(j) + ": " + why,
                    false);
        }
        std::copy(s.begin(), s.end(), seq.begin() + std::ptrdiff_t(j * 4u));
        std::copy(l.begin(), l.end(), list.begin() + std::ptrdiff_t(j * kv.list_width));
        host_len = l.size();
    }
    return true;
}

template <class R, class Kv>
inline bool put_lists(R& r, const Kv& kv, const std::vector<int32_t>& list, size_t host_len,
                      std::string& err) {
    const size_t rows = kv.list_width == 0u ? 0u : list.size() / kv.list_width;
    for (const auto& [at, n] : list_copies(kv.list_width, rows, host_len)) {
        if (!r.card.put(kv.mask_va + at * 4u, list.data() + at, n * 4u, err)) return false;
    }
    return true;
}

// The bucket's slab to the card in one copy.
template <class R, class B>
inline bool put_slab(R& r, B& b, std::string& err) {
    const pipe::trace::Span h2d(host_trace_of(r), pipe::trace::kH2d);
    if (b.slab_dev_va != 0ULL) return r.card.dev().memcpy_h2d(b.meta_va, b.slab_dev_va, b.slab->size(), nullptr, &err);
    return r.card.put(b.meta_va, b.slab->data(), b.slab->size(), err);
}

// The ring entries of every list the bucket's slab holds, for launch rows at `positions`.
template <class R, class B>
inline void fill_ring_lists(const R& r, B& b, const int32_t* positions, size_t nrows) {
    for (size_t i = 0u; i < b.views.kv.size(); ++i) {
        const auto& kv = b.views.kv[i];
        const auto& sl = b.slab->slice(i);
        if (i >= r.list_slice.size() || r.list_slice[i] != i || kv.window == 0u) continue;
        if (sl.mask_bytes < nrows * size_t(kv.list_width) * sizeof(int32_t)) continue;
        attention::write_ring_lists(reinterpret_cast<int32_t*>(b.slab->data() + sl.mask_offset), kv.list_width, kv.window,
                                    positions, nrows);
    }
}

// The slab copy write_batch_meta left for later (`defer_h2d`): sent now when the step `needs` it, its lists' ring
// entries first where the launch rows' `positions` are given (nullptr: nobody reads them from the card).
template <class R, class B>
inline bool put_deferred_meta(R& r, B& b, bool needs, const int32_t* positions, size_t nrows, std::string& err) {
    if (!std::exchange(b.meta_h2d_deferred, false) || !needs || b.slab == nullptr) return true;
    if (positions != nullptr) fill_ring_lists(r, b, positions, nrows);
    return put_slab(r, b, err);
}

// Every sink layer's seq_meta and own list at the launch rows' `positions`, into `slab`; reads nothing a step changes, so
// it may run for the next step's positions while this one is on the card. `lists` off: the seq_meta alone.
template <class R, class B>
inline bool fill_batch_meta(const R& r, const B& b, MetaSlab& slab, const std::vector<int32_t>& positions, bool lists,
                            const std::vector<uint32_t>* tree_metas, std::string& err) {
    const size_t nrows = positions.size();
    const int32_t* first_ring_mdst = nullptr;
    uint32_t       first_ring_w    = 0u;
    uint32_t       first_ring_lw   = 0u;
    for (size_t i = 0; i < b.views.kv.size(); ++i) {
        const auto& kv = b.views.kv[i];
        const auto& sl = slab.slice(i);
        if (sl.seq_meta_bytes < nrows * 16u) {
            return (err = "layer " + std::to_string(kv.layer) + ": batched seq_meta past its slab part", false);
        }
        int32_t* sdst = reinterpret_cast<int32_t*>(slab.data() + sl.seq_meta_offset);
        const bool comp = reads_compressed(kv);
        const uint32_t w = kv.window;
        for (size_t j = 0; j < nrows; ++j) {
            const int32_t  p  = positions[j];
            const uint32_t tm = (tree_metas != nullptr && j < tree_metas->size()) ? (*tree_metas)[j] : 0u;
            int32_t* sj = sdst + j * kRowMetaWords;
            if (p < 0) {
                write_row_meta(sj, empty_row_meta());
            } else if (comp) {
                const uint32_t groups = uint32_t(p + 1) / kv.read_ratio;
                write_row_meta(sj, {static_cast<int32_t>(w + groups), p, tm,
                                                 static_cast<int32_t>(w + std::min(groups, R::kChat.top_k))});
            } else {
                write_row_meta(sj, {static_cast<int32_t>(w), p, tm, static_cast<int32_t>(w)});
            }
        }
        const bool owns_list = r.list_slice[i] == i;
        if (lists && owns_list && w > 0u) {
            if (sl.mask_bytes < nrows * size_t(kv.list_width) * 4u) {
                return (err = "layer " + std::to_string(kv.layer) + ": batched list past its slab part", false);
            }
            int32_t* mdst = reinterpret_cast<int32_t*>(slab.data() + sl.mask_offset);
            if (first_ring_mdst != nullptr && first_ring_w == w) {
                const size_t w_bytes = size_t(w) * 4u;
                for (size_t j = 0; j < nrows; ++j) {
                    std::memcpy(mdst + j * kv.list_width, first_ring_mdst + j * first_ring_lw, w_bytes);
                }
            } else {
                attention::write_ring_lists(mdst, kv.list_width, w, positions.data(), nrows);
                if (first_ring_mdst == nullptr) {
                    first_ring_mdst = mdst;
                    first_ring_w    = w;
                    first_ring_lw   = kv.list_width;
                }
            }
        }
    }
    return true;
}

// The positions of the launch that follows when every chat goes on by one row; padding rows stay padding.
inline std::vector<int32_t> next_positions(std::vector<int32_t> positions) {
    for (int32_t& p : positions) p += p >= 0 ? 1 : 0;
    return positions;
}

// Right before the card runs a launch at `positions`: the bucket's spare slab filled for the launch after it, behind the
// caller (BANZ_CORE_ASYNC_HOST_PIPE). Only where this launch's tables went the way take_next_meta can hand over.
template <class R, class B>
inline void prepare_next_meta(R& r, B& b, const std::vector<int32_t>& positions) {
    if constexpr (requires { r.meta_prep; b.spare; }) {
        if (b.spare == nullptr || !b.meta_whole) return;
        if (r.meta_prep == nullptr) r.meta_prep = std::make_unique<MetaPrep>();
        r.meta_prep->start({&b, next_positions(positions)}, [&r, &b](const NextMetaKey& k, InSpare&) {
            std::string why;
            return fill_batch_meta(r, b, *b.spare, k.positions, true, nullptr, why);
        });
    }
}

// The tables prepared for exactly this bucket and these positions, now in b.slab; false: the caller fills it.
template <class R, class B>
inline bool take_next_meta(R& r, B& b, const std::vector<int32_t>& positions) {
    if constexpr (requires { r.meta_prep; b.spare; }) {
        if (r.meta_prep == nullptr || r.meta_prep->take({&b, positions}) == nullptr) return false;
        std::swap(b.slab, b.spare);
        std::swap(b.slab_dev_va, b.spare_dev_va);
        return true;
    }
    return false;
}

// Every sink layer's seq_meta and list at the launch rows' `positions` (write_meta a row each): one H2D copy of the
// bucket's slab, or with the card's indexer (or `whole` off) each buffer alone, the card's part untouched.
template <class R, class B, class Rules>
inline bool write_batch_meta(R& r, B& b, const std::vector<int32_t>& positions, bool whole, const Rules& rules,
                             std::string& err,
                             bool defer_h2d = false, const std::vector<uint32_t>* tree_metas = nullptr) {
    b.meta_h2d_deferred = false;
    b.meta_whole        = false;
    pipe::trace::StepHost* const host = host_trace_of(r);
    const pipe::trace::Span      prep(host, pipe::trace::kPrep);
    const bool card_topk = r.cfg->indexer;
    if (whole && card_topk && b.slab != nullptr && b.views.kv.size() == r.list_slice.size()) {
        const bool plain = !defer_h2d && tree_metas == nullptr;
        if (!(plain && take_next_meta(r, b, positions)) &&
            !fill_batch_meta(r, b, *b.slab, positions, !defer_h2d, tree_metas, err)) {
            return false;
        }
        b.meta_whole = plain;
        if (defer_h2d) {
            b.meta_h2d_deferred = true;
            return true;
        }
        return put_slab(r, b, err);
    }
    static const std::vector<int32_t> kEmptyList;
    std::vector<int32_t> seq, list;
    for (size_t i = 0; i < b.views.kv.size(); ++i) {
        const auto& kv = b.views.kv[i];
        seq.clear();
        list.clear();
        size_t               host_len = 0u;
        const bool owns_list = i < r.list_slice.size() && r.list_slice[i] == i;
        if (!layer_meta(rules, R::kChat.top_k, kv, positions, card_topk, seq, list, host_len, err,
                        owns_list)) return false;
        if (tree_metas != nullptr) {
            for (size_t j = 0; j < positions.size() && j < tree_metas->size(); ++j) {
                if (positions[j] >= 0) seq[j * 4u + 2u] = static_cast<int32_t>((*tree_metas)[j]);
            }
        }
        if (whole && !pack_meta(*b.slab, r.list_slice, i, seq, owns_list ? list : kEmptyList)) {
            return (err = "layer " + std::to_string(kv.layer) + ": batched seq_meta or list past its slab part", false);
        }
        if (whole) continue;
        const pipe::trace::Span h2d(host, pipe::trace::kH2d);
        if (!r.card.put(kv.meta_va, seq.data(), seq.size() * 4u, err) ||
            (owns_list && !put_lists(r, kv, list, host_len, err))) {
            return false;
        }
    }
    const pipe::trace::Span h2d(host, pipe::trace::kH2d);
    return !whole || r.card.put(b.meta_va, b.slab->data(), b.slab->size(), err);
}

// A padding launch row's step inputs shaped as `real` (one real row's): position -1 and chat slot `slots` (past every
// view's slots), which every KV, tail and index key writer leaves untouched and no attention reads a key for; the
// inputs named in `same` as a real row's; zeros elsewhere.
inline Inputs padding_row(const Inputs& real, uint32_t slots, std::span<const char* const> same) {
    Inputs pad;
    for (const auto& [name, bytes] : real) pad[name] = Bytes(bytes.size(), 0u);
    pad["step.positions"] = raw_bytes(std::vector<int32_t>{-1});
    pad["step.row_slots"] = raw_bytes(std::vector<int32_t>{static_cast<int32_t>(slots)});
    for (const char* name : same) {
        if (const auto it = real.find(name); it != real.end()) pad[name] = it->second;
    }
    return pad;
}

// `by_row` (`rows` rows of 4 byte values, one row after another) with the row fastest: value c of row j at
// c * rows + j.
inline Bytes rows_fastest(const Bytes& by_row, size_t rows) {
    const size_t per = rows == 0u ? 0u : by_row.size() / (rows * 4u);
    Bytes        out(by_row.size(), 0u);
    for (size_t j = 0; j < rows; ++j) {
        for (size_t c = 0; c < per; ++c) std::memcpy(&out[(c * rows + j) * 4u], &by_row[(j * per + c) * 4u], 4u);
    }
    return out;
}

// One launch's step inputs from its rows' (`per_row`, launch order, one row each): each step input `plan` holds, the
// rows' bytes in row order (row fastest where `row_fastest(name)` says so) when it holds a row each, or their common
// bytes when it holds one row's and every row agrees; refused naming the input otherwise.
template <class RowFastest>
inline bool merge_rows(const std::vector<Inputs>& per_row, const act::ActivationPlan& plan,
                       const RowFastest& row_fastest, Inputs& in,
                       std::string& err) {
    in.clear();
    if (per_row.empty()) return (err = "a launch of no rows", false);
    for (const act::PlannedBuffer& b : plan.buffers) {
        if (b.kind != act::Role::StepIn) continue;
        Bytes all;
        all.reserve(b.bytes);
        bool  same = true;
        for (const Inputs& row : per_row) {
            const auto it = row.find(b.name);
            if (it == row.end()) return (err = "no host bytes for step input " + b.name, false);
            same = same && it->second == per_row.front().at(b.name);
            all.insert(all.end(), it->second.begin(), it->second.end());
        }
        const Bytes& first = per_row.front().at(b.name);
        if (row_fastest(b.name) && first.size() % 4u != 0u) {
            return (err = b.name + ": a row of " + std::to_string(first.size()) + " B is not whole F32 values", false);
        }
        if (all.size() != b.bytes && (!same || first.size() != b.bytes)) {
            return (err = b.name + ": plan " + std::to_string(b.bytes) + " B, " + std::to_string(per_row.size()) +
                          " rows of " + std::to_string(first.size()) + " B",
                    false);
        }
        if (all.size() != b.bytes) {
            in[b.name] = first;
        } else {
            in[b.name] = row_fastest(b.name) ? rows_fastest(all, per_row.size()) : std::move(all);
        }
    }
    return true;
}

}  // namespace banz::core::session
