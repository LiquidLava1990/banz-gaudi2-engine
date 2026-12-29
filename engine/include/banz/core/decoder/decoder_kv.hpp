// SPDX-License-Identifier: Apache-2.0
// The key/value memory of the row decoder: every chat slot has a ring of key rows and one of value rows a layer, in 4 bit
// pages (kernels/common/banz_kv_fp4.h, key rows): a page holds 128 rows of one key/value head, FP4 codes and one
// 8 bit scale a 32 values, 4.25 bits a value. A layer with a sliding window keeps window + step rows - 1 rows
// (core/attention/window_ring.hpp), a full layer its whole context, both in whole blocks of 128 rows. Block b of a chat
// is ring block b % ring of its slot, and block x head is the page. The attention's window hides a block's rows that
// were overwritten: they are older than the window. Header only, model free.
#pragma once

#include "banz/core/attention/kv_page_fp4.hpp"
#include "banz/core/attention/ring_attn_plan.hpp"
#include "banz/core/attention/window_ring.hpp"
#include "banz/kernel_binders.hpp"
#include "banz/layer_graph.hpp"

#include <algorithm>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace banz::core::decoder {

inline constexpr uint32_t kKvBlockRows  = 128u;
inline constexpr uint32_t kKvPageLines  = attention::kvq_key_lines(kKvBlockRows);
inline constexpr uint64_t kKvPageBytes  = uint64_t(kKvPageLines) * attention::kKvqLine;  // 128 rows of a head

// One token of a step. A step's rows may come in any order: each carries its own chat slot and position.
struct StepRow {
    int32_t token    = 0;
    int32_t position = 0;
    int32_t slot     = 0;
};

// True when every row in a step owns a distinct (slot, ring_row) destination in both full and window KV rings.
// Rejects padded buckets (rows.size() != count), negative slot/position, duplicate (slot, position), and ring wrap
// collisions. Distinct positions for the same chat slot (e.g. speculative draft verify) are safe because
// kvq_st_key_vec uses per-row hardware byte enables.
inline bool distinct_decode_writes(std::span<const StepRow> rows, uint32_t count,
                                   uint32_t full_rows, uint32_t window_rows) noexcept {
    if (rows.size() != count) return false;
    for (size_t i = 0; i < rows.size(); ++i) {
        if (rows[i].slot < 0 || rows[i].position < 0) return false;
        const auto pos_i = static_cast<uint32_t>(rows[i].position);
        for (size_t j = 0; j < i; ++j) {
            if (rows[i].slot != rows[j].slot) continue;
            const auto pos_j = static_cast<uint32_t>(rows[j].position);
            if (pos_i == pos_j) return false;
            if (window_rows > 0u && (pos_i % window_rows) == (pos_j % window_rows)) return false;
            if (full_rows > 0u && (pos_i % full_rows) == (pos_j % full_rows)) return false;
        }
    }
    return true;
}

struct KvLayer {
    uint32_t layer     = 0u;
    bool     window    = false;
    uint64_t k_offset  = 0u;  // byte offsets in the KV region
    uint64_t v_offset  = 0u;
};

struct KvPlan {
    uint32_t             head_dim    = 0u;
    uint32_t             heads       = 0u;  // key/value heads on this rank
    uint32_t             slots       = 0u;
    uint32_t             window_rows = 0u;  // ring rows of a window layer (0: no window layer)
    uint32_t             full_rows   = 0u;  // ring rows of a full layer: the context in whole blocks
    uint32_t             spare_rows  = 0u;  // of window_rows: those only a chat that goes back needs (keep_rows)
    std::vector<KvLayer> layers;
    uint64_t             bytes       = 0u;

    uint32_t pages(bool window) const noexcept { return ring_rows(window) / kKvBlockRows * slots * heads; }
    uint32_t ring_rows(bool window) const noexcept { return window ? window_rows : full_rows; }
    uint32_t table_entries() const noexcept { return full_rows / kKvBlockRows; }
    const KvLayer* find(int32_t layer) const noexcept {
        const auto it = std::find_if(layers.begin(), layers.end(),
                                     [layer](const KvLayer& l) { return static_cast<int32_t>(l.layer) == layer; });
        return it == layers.end() ? nullptr : &*it;
    }
};

// The rows of a window ring from which a chat may go back `keep_rows` rows, and in `spare` those it has for that alone:
// the rows past the point it goes back to lie over older ones, which the window at that point still reads.
inline uint32_t window_ring_rows(uint32_t window, uint32_t step_rows, uint32_t keep_rows, uint32_t& spare) noexcept {
    const uint32_t least = attention::make_window_ring(window, step_rows, kKvBlockRows).ring_rows;
    const uint32_t all   = attention::make_window_ring(window, step_rows + keep_rows, kKvBlockRows).ring_rows;
    spare                = all - least;
    return all;
}

// The rings of a compiled graph for `slots` chats of `context` tokens when a step carries up to `step_rows` rows and a
// chat may go back `keep_rows` rows.
inline KvPlan make_kv_plan(const ge::LayerGraph& graph, uint32_t context, uint32_t slots, uint32_t step_rows,
                           uint32_t keep_rows = 0u) {
    const ge::AttentionSpec& a = graph.spec().attention;
    KvPlan                   p;
    p.head_dim    = a.head_dim;
    p.heads       = std::max(1u, (a.num_key_value_heads + graph.world_size() - 1u) / graph.world_size());
    p.slots       = slots;
    p.full_rows   = (context + kKvBlockRows - 1u) / kKvBlockRows * kKvBlockRows;
    p.window_rows = window_ring_rows(a.sliding_window_size, step_rows, keep_rows, p.spare_rows);
    for (const ge::LayerPlan& lp : graph.layers()) {
        const uint64_t ring = p.pages(lp.is_sliding) * kKvPageBytes;
        p.layers.push_back({lp.logical_layer_id, lp.is_sliding, p.bytes, p.bytes + ring});
        p.bytes += 2u * ring;
    }
    return p;
}

// One layer's key or value pages, as the write and the attention both see them.
inline binders::TensorArg page_view(const KvPlan& p, bool window, uint64_t va) noexcept {
    return binders::tensor_4d(va, ge::kTpcDtUint8, attention::kKvqLine, kKvPageLines, 1u, p.pages(window));
}

// How many parts the attention cuts a row's keys into over the cores: at least 2, its merge pass always runs.
inline uint32_t ring_splits(const KvPlan& p, bool window, uint32_t query_heads, uint32_t rows) noexcept {
    const uint32_t boxes = query_heads / attention::kRingAttnBoxHeads * rows;
    const uint32_t read  = p.ring_rows(window) - (window ? p.spare_rows : 0u);
    return std::max(2u, attention::ring_attn_splits(boxes, read / kKvBlockRows));
}

// What the KV write reads, {row inside the page, page} a step row and head.
inline std::vector<int32_t> page_rows(const KvPlan& p, bool window, std::span<const StepRow> rows) {
    std::vector<int32_t> out;
    const uint32_t       ring = p.ring_rows(window) / kKvBlockRows;
    for (const StepRow& r : rows) {
        const auto     pos   = static_cast<uint32_t>(r.position);
        const uint32_t block = static_cast<uint32_t>(r.slot) * ring + (ring > 0u ? pos / kKvBlockRows % ring : 0u);
        for (uint32_t h = 0u; h < p.heads; ++h) {
            out.insert(out.end(), {static_cast<int32_t>(pos % kKvBlockRows), static_cast<int32_t>(block * p.heads + h)});
        }
    }
    return out;
}

// The block table of every step row, {table_entries, rows}: -1 past the row's own block.
inline std::vector<int32_t> block_tables(const KvPlan& p, bool window, std::span<const StepRow> rows) {
    const uint32_t       entries = p.table_entries(), ring = p.ring_rows(window) / kKvBlockRows;
    std::vector<int32_t> t(size_t(entries) * rows.size(), -1);
    for (size_t r = 0u; r < rows.size() && ring > 0u; ++r) {
        const uint32_t used = static_cast<uint32_t>(rows[r].position) / kKvBlockRows + 1u;
        for (uint32_t b = 0u; b < std::min(used, entries); ++b) {
            t[r * entries + b] = static_cast<int32_t>(static_cast<uint32_t>(rows[r].slot) * ring + b % ring);
        }
    }
    return t;
}

// {keys, position, 0, 0} a row: a query reads every key up to its own position.
inline std::vector<int32_t> seq_meta(std::span<const StepRow> rows) {
    std::vector<int32_t> m;
    for (const StepRow& r : rows) m.insert(m.end(), {r.position + 1, r.position, 0, 0});
    return m;
}

// Why `rows` cannot run over `p`, else empty: a slot, position or repeated (slot, position) outside the rings.
inline std::string row_refusal(const KvPlan& p, std::span<const StepRow> rows) {
    std::vector<std::pair<int32_t, int32_t>> seen;
    for (const StepRow& r : rows) {
        if (r.slot < 0 || r.slot >= static_cast<int32_t>(p.slots) || r.position < 0 ||
            r.position >= static_cast<int32_t>(p.full_rows) || r.token < 0) {
            return "row with token " + std::to_string(r.token) + ", slot " + std::to_string(r.slot) + ", position " +
                   std::to_string(r.position) + " is outside " + std::to_string(p.slots) + " slots of " +
                   std::to_string(p.full_rows) + " tokens";
        }
        seen.emplace_back(r.slot, r.position);
    }
    std::sort(seen.begin(), seen.end());
    const bool twice = std::adjacent_find(seen.begin(), seen.end()) != seen.end();
    return twice ? "two rows of a step share a slot and a position" : "";
}

}  // namespace banz::core::decoder
