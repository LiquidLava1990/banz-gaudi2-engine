// SPDX-License-Identifier: Apache-2.0
#pragma once
// Wide decode key search plan: which rows of a 6 to 144 row decode launch (1 to 24 chats of 6 rows) read the same
// keys (one group a chat run),
// how far each group reaches, the SRAM a matrix engine score needs beside the running work, and why a launch keeps
// today's per row TPC score. No model part in here: the index heads a card, key width, compress ratio and slot count
// come from the caller's spec and plan.
//
// Groups: a run of consecutive rows with the same slot and a position of 0 or more; a padding row (position below 0)
// ends a run and joins no group; a slot met again after another run starts its own group (same keys, read twice).
// Reach of a group: (largest position + 1) / ratio compressed rows, the count every row of the group may score.
// SRAM: banks sets (1, or 2 for ping-pong), each one gather tile of tile_keys x key_dim BF16 keys and one dot block of M x
// tile_keys FP32, M = rows of the widest span x heads a card, a span at most max_m / heads rows.
// Switch: BANZ_DECODE_IDX_MME_WIDE, exactly "1"; anything else is off, and off decides kOff before any other check.

#include "banz/core/switch_text.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace banz::core {

struct IdxWideRow {
    int32_t slot     = -1;  // chat slot of the row, below 0 for padding
    int32_t position = -1;  // token position, below 0 for padding
};

struct IdxWideGroup {
    int32_t  slot  = -1;
    uint32_t row0  = 0u;  // first row in the launch
    uint32_t rows  = 0u;  // rows in the run
    uint32_t reach = 0u;  // compressed rows the group may score
};

struct IdxWideShape {
    uint32_t heads_local = 0u;  // index heads on this card
    uint32_t key_dim     = 0u;  // values a key
    uint32_t tile_keys   = 0u;  // keys gathered a job
    uint32_t max_m       = 0u;  // largest matrix job M (span rows x heads)
    uint32_t banks       = 1u;  // gather tile and dot block sets (2 for ping-pong)
};

enum class IdxWideRefuse : uint8_t { kNone, kOff, kRows, kNoRealRows, kSlots, kShape, kSram, kExecutor };

inline const char* idx_wide_refuse_name(IdxWideRefuse r) noexcept {
    switch (r) {
        case IdxWideRefuse::kNone: return "taken";
        case IdxWideRefuse::kOff: return "switch off";
        case IdxWideRefuse::kRows: return "launch rows outside 6 to 144";
        case IdxWideRefuse::kNoRealRows: return "no real row";
        case IdxWideRefuse::kSlots: return "slots not a multiple of 128";
        case IdxWideRefuse::kShape: return "shape out of range";
        case IdxWideRefuse::kSram: return "SRAM room short";
        case IdxWideRefuse::kExecutor: return "no executor";
    }
    return "unknown";
}

inline constexpr uint32_t kIdxWideMinRows   = 6u;
inline constexpr uint32_t kIdxWideMaxRows   = 144u;
inline constexpr uint32_t kIdxWideSlotAlign = 128u;

// Read once per call; the hook caches it in a static so the off path costs one load.
inline bool idx_wide_switch_value() noexcept { return ::banz::core::sw::is_one("BANZ_DECODE_IDX_MME_WIDE"); }

inline std::vector<IdxWideGroup> idx_wide_groups(const std::vector<IdxWideRow>& rows, uint32_t ratio) {
    std::vector<IdxWideGroup> out;
    bool open = false;
    for (uint32_t r = 0u; r < rows.size(); ++r) {
        const IdxWideRow& row = rows[r];
        if (row.position < 0 || row.slot < 0) {
            open = false;
            continue;
        }
        if (!open || out.back().slot != row.slot) {
            out.push_back(IdxWideGroup{row.slot, r, 0u, 0u});
            open = true;
        }
        IdxWideGroup& g = out.back();
        ++g.rows;
        const uint32_t reach = ratio == 0u ? 0u : (static_cast<uint32_t>(row.position) + 1u) / ratio;
        g.reach = std::max(g.reach, reach);
    }
    return out;
}

// True when a bucket's host tables, written for `table_slots` (a slot a launch row), hold the step's `rows`: the same
// row count and, on every real row (position 0 or more), a slot of 0 or more equal to the table's. Padding rows are
// not compared: the serve gives them a padding slot past every chat slot while their table rows keep old content.
inline bool idx_wide_tables_hold(const std::vector<int32_t>& table_slots, const std::vector<IdxWideRow>& rows) {
    if (table_slots.size() != rows.size()) return false;
    for (size_t j = 0u; j < rows.size(); ++j) {
        if (rows[j].position >= 0 && (rows[j].slot < 0 || table_slots[j] != rows[j].slot)) return false;
    }
    return true;
}

inline uint64_t idx_wide_sram_bytes(const std::vector<IdxWideGroup>& groups, const IdxWideShape& s) {
    if (groups.empty() || s.heads_local == 0u) return 0u;
    const uint32_t span_rows = std::max(1u, s.max_m / s.heads_local);
    uint32_t widest = 0u;
    for (const IdxWideGroup& g : groups) widest = std::max(widest, std::min(g.rows, span_rows));
    const uint64_t gather = uint64_t(s.tile_keys) * s.key_dim * 2u;
    const uint64_t dots   = uint64_t(widest) * s.heads_local * s.tile_keys * 4u;
    return uint64_t(std::max(1u, s.banks)) * (gather + dots);
}

struct IdxWideInput {
    bool                           on             = false;
    const std::vector<IdxWideRow>* rows           = nullptr;  // every row of the launch, padding included
    uint32_t                       ratio          = 0u;
    uint32_t                       slots          = 0u;       // scored slots of the launch
    IdxWideShape                   shape{};
    uint64_t                       sram_free      = 0u;       // SRAM bytes free beside the running work
    bool                           executor_ready = false;
};

struct IdxWideDecision {
    IdxWideRefuse             why = IdxWideRefuse::kOff;
    std::vector<IdxWideGroup> groups;
    uint64_t                  sram_bytes = 0u;
};

inline bool idx_wide_shape_ok(const IdxWideInput& in) noexcept {
    const IdxWideShape& s = in.shape;
    return in.ratio != 0u && s.heads_local != 0u && s.key_dim != 0u && s.tile_keys != 0u &&
           s.max_m >= s.heads_local;
}

inline IdxWideDecision idx_wide_decide(const IdxWideInput& in) {
    IdxWideDecision d;
    if (!in.on) return d;
    const size_t n = in.rows == nullptr ? 0u : in.rows->size();
    if (n < kIdxWideMinRows || n > kIdxWideMaxRows) return (d.why = IdxWideRefuse::kRows, d);
    if (!idx_wide_shape_ok(in)) return (d.why = IdxWideRefuse::kShape, d);
    if (in.slots == 0u || in.slots % kIdxWideSlotAlign != 0u) return (d.why = IdxWideRefuse::kSlots, d);
    d.groups = idx_wide_groups(*in.rows, in.ratio);
    if (d.groups.empty()) return (d.why = IdxWideRefuse::kNoRealRows, d);
    d.sram_bytes = idx_wide_sram_bytes(d.groups, in.shape);
    if (d.sram_bytes > in.sram_free) return (d.why = IdxWideRefuse::kSram, d);
    d.why = in.executor_ready ? IdxWideRefuse::kNone : IdxWideRefuse::kExecutor;
    return d;
}

}  // namespace banz::core
