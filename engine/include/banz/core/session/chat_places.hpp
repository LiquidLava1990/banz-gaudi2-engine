// SPDX-License-Identifier: Apache-2.0
#pragma once
// Where one layer's rows of a chat slot sit in card memory: window ring, compressed rows, index keys, compressor tails.
// The prompt dump reads them (BANZ_CORE_PROMPT_DUMP).

#include <cstdint>
#include <vector>

namespace banz::core::session {

// Exact descriptor of one layer's KV and index views (populated directly from `r.views` and `r.pool`).
struct LayerKvTarget {
    int32_t              layer               = -1;
    int32_t              kv_source           = -1;
    uint32_t             kv_row              = 512u;
    uint32_t             window              = 128u;
    uint32_t             ring                = 128u;
    uint32_t             ratio               = 0u;   // >0 only on the layers that write compressed rows
    uint32_t             read_ratio          = 0u;
    uint32_t             pool_rows_per_slot  = 0u;   // Per-slot row stride `r.pool.rows` (NEVER `slots * r.pool.rows`)
    uint32_t             kv_block_tokens     = 128u; // tokens a pool block
    uint64_t             pool_va             = 0ULL; // r.views.kv[i].pool_va (slot 0 base)
    uint64_t             cache_va            = 0ULL; // r.views.kv[i].cache_va (slot 0 window ring)
    std::vector<int32_t> write_block_table;          // r.pool.write[i] (slot 0 physical block IDs)
    // Indexer key pool (populated on KV-source layers and inherited through `idx_key_source`):
    uint32_t             idx_head_dim        = 128u;
    uint32_t             idx_blocks_per_slot = 0u;
    uint64_t             idx_keys_va         = 0ULL; // r.views.indexer[k].keys_va (slot 0 base)
    // Compressor tails (populated on ratio-2 KV-source layers):
    uint32_t             tail_ring           = 0u;
    uint64_t             kv_state_va         = 0ULL;
    uint64_t             score_state_va      = 0ULL;
    // Multi-slot bounds & inherited index key metadata (0 / -1 preserve backwards compatibility):
    uint32_t             max_slots           = 0u;   // >0 enforces `slot_id < max_slots` fail-closed
    int32_t              idx_key_source      = -1;   // KV-source layer owning this layer's index key pool
    uint32_t             idx_ratio           = 0u;   // Index key ratio (0 falls back to `ratio`)
    // Pages every slot shares: `write_block_table` and `idx_block_table` are one slot's own
    // tables of whole pool blocks (the replay's), so no slot slice stride is added; -1: unmapped.
    bool                 tables_absolute     = false;
    std::vector<int32_t> idx_block_table;            // that slot's index key blocks (one a page); empty: dense slices

    // Normalizes `DenseKvVa::pool_rows` (which the views scale by `slots`) into per-slot rows.
    static constexpr uint32_t per_slot_pool_rows(uint32_t view_pool_rows, uint32_t view_slots) noexcept {
        return (view_slots > 1u) ? (view_pool_rows / view_slots) : view_pool_rows;
    }

    bool slot_valid(uint32_t slot_id) const noexcept {
        return (max_slots == 0u) || (slot_id < max_slots);
    }

    uint32_t effective_idx_ratio() const noexcept {
        return (idx_ratio > 0u) ? idx_ratio : ratio;
    }

    // Total index key rows allocated per chat slot (sources and readers alike).
    uint32_t index_key_rows_per_slot() const noexcept {
        const uint32_t r = effective_idx_ratio();
        if (r == 0u || idx_keys_va == 0ULL || idx_blocks_per_slot == 0u || kv_block_tokens == 0u ||
            (kv_block_tokens % r) != 0u) {
            return 0u;
        }
        return idx_blocks_per_slot * (kv_block_tokens / r);
    }

    // Base VA of `slot_id`'s KV pool slice (used by direct-chain attention for multi-slot offset binding).
    uint64_t slot_pool_base_va(uint32_t slot_id) const noexcept {
        if (pool_va == 0ULL || kv_row == 0u || !slot_valid(slot_id)) return 0ULL;
        if (slot_id > 0u && pool_rows_per_slot == 0u) return 0ULL;
        return pool_va + uint64_t(slot_id) * uint64_t(pool_rows_per_slot) * uint64_t(kv_row) * 2ULL;
    }

    // Exact HBM byte VA of window ring row for `(slot_id, pos)`.
    uint64_t window_ring_row_va(uint32_t slot_id, uint32_t pos) const noexcept {
        if (cache_va == 0ULL || ring == 0u || kv_row == 0u || !slot_valid(slot_id)) return 0ULL;
        if (slot_id > 0u && pool_rows_per_slot == 0u) return 0ULL;
        const uint64_t slot_off = uint64_t(slot_id) * uint64_t(pool_rows_per_slot) * uint64_t(kv_row) * 2ULL;
        const uint64_t row_off  = uint64_t(pos % ring) * uint64_t(kv_row) * 2ULL;
        return cache_va + slot_off + row_off;
    }

    // Exact HBM byte VA of compressed KV row `ci = pos / ratio`.
    uint64_t compressed_kv_row_va(uint32_t slot_id, uint32_t comp_idx) const noexcept {
        if (pool_va == 0ULL || ratio == 0u || kv_block_tokens == 0u || (kv_block_tokens % ratio) != 0u ||
            kv_row == 0u || write_block_table.empty() || !slot_valid(slot_id)) {
            return 0ULL;
        }
        const uint32_t block_rows = kv_block_tokens / ratio;
        if (block_rows == 0u) return 0ULL;
        if (!tables_absolute && slot_id > 0u &&
            (pool_rows_per_slot == 0u || (pool_rows_per_slot % block_rows) != 0u)) {
            return 0ULL;
        }
        const uint32_t lb     = comp_idx / block_rows;
        const uint32_t in_blk = comp_idx % block_rows;
        if (lb >= write_block_table.size() || write_block_table[lb] < 0) return 0ULL;
        const uint64_t slice_blk =
            tables_absolute ? 0ULL : uint64_t(slot_id) * (uint64_t(pool_rows_per_slot) / uint64_t(block_rows));
        const uint64_t phys_blk = static_cast<uint64_t>(write_block_table[lb]) + slice_blk;
        return pool_va + (phys_blk * uint64_t(block_rows) + uint64_t(in_blk)) * uint64_t(kv_row) * 2ULL;
    }

    // Exact HBM byte VA of indexer key row `ci = pos / ratio`.
    // Bounds-checked against `slot_rows` so `slot_id` can never overflow into `slot_id + 1`.
    uint64_t index_key_row_va(uint32_t slot_id, uint32_t comp_idx) const noexcept {
        const uint32_t r = effective_idx_ratio();
        if (r == 0u || idx_keys_va == 0ULL || idx_blocks_per_slot == 0u || kv_block_tokens == 0u ||
            (kv_block_tokens % r) != 0u || idx_head_dim == 0u || !slot_valid(slot_id)) {
            return 0ULL;
        }
        const uint32_t block_rows = kv_block_tokens / r;
        if (!idx_block_table.empty()) {
            const uint32_t b = comp_idx / block_rows;
            if (b >= idx_block_table.size() || idx_block_table[b] < 0) return 0ULL;
            const uint64_t row = uint64_t(idx_block_table[b]) * block_rows + comp_idx % block_rows;
            return idx_keys_va + row * uint64_t(idx_head_dim) * 2ULL;
        }
        const uint64_t slot_rows  = uint64_t(idx_blocks_per_slot) * uint64_t(block_rows);
        if (uint64_t(comp_idx) >= slot_rows) return 0ULL;
        return idx_keys_va + (uint64_t(slot_id) * slot_rows + uint64_t(comp_idx)) * uint64_t(idx_head_dim) * 2ULL;
    }

    // Exact HBM byte VA of compressor tail state slice for `slot_id`.
    uint64_t kv_state_slot_va(uint32_t slot_id) const noexcept {
        if (kv_state_va == 0ULL || kv_row == 0u || !slot_valid(slot_id)) return 0ULL;
        if (slot_id > 0u && tail_ring == 0u) return 0ULL;
        return kv_state_va + uint64_t(slot_id) * uint64_t(tail_ring) * uint64_t(kv_row) * sizeof(float);
    }
    uint64_t score_state_slot_va(uint32_t slot_id) const noexcept {
        if (score_state_va == 0ULL || kv_row == 0u || !slot_valid(slot_id)) return 0ULL;
        if (slot_id > 0u && tail_ring == 0u) return 0ULL;
        return score_state_va + uint64_t(slot_id) * uint64_t(tail_ring) * uint64_t(kv_row) * sizeof(float);
    }
};

}  // namespace banz::core::session
