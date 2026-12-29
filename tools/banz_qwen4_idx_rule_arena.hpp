#pragma once
// Card memory of the attention index by the model's rule (BANZ_QWEN4_IDX_RULE). Group keys stay in Qwen4SparseIndexerArena::k_pool.
#include <algorithm>
#include <array>
#include <cstdint>
#include <string>

#include "banz/core/room_list.hpp"
#include "banz/hw_direct_scal.hpp"
#include "banz/qwen4_idx_rule.hpp"

namespace banz::qwen4 {

struct IdxRuleArena {
    ::ge::HbmAlloc memory{};
    std::array<uint64_t, idx_rule::kLayers> ring{};  // BF16 [128, 64, slots]: raw key of position p at p % 64
    uint64_t scores = 0ULL;                          // FP32 [lines, rows]
    uint64_t gt = 0ULL, eq = 0ULL;                   // U32 [lines / 32, rows]
    uint64_t tau = 0ULL;                             // I32 [4, rows]
    uint64_t table = 0ULL, seen = 0ULL;              // I32 [2112, rows], [rows]: for decode steps outside the one-chain path

    template <class Card>
    bool alloc(Card& card, uint32_t max_seq, uint32_t slots, uint32_t rows) {
        const uint64_t lines = idx_rule::score_width(max_seq), wide = std::max(slots, rows);
        ::banz::core::RoomList rooms;
        for (uint64_t& r : ring) rooms.add(uint64_t(slots) * idx_rule::kRing * idx_rule::kKeyBytes, r);
        rooms.add_all({{lines * wide * 4ULL, &scores}, {lines / 8ULL * wide, &gt}, {lines / 8ULL * wide, &eq}, {16ULL * wide, &tau},
                       {uint64_t(idx_rule::table_width(kBudget)) * wide * 4ULL, &table}, {4ULL * wide, &seen}});
        std::string err;
        memory = card.alloc_hbm(rooms.bytes(), &err);
        if (!memory.valid()) return false;
        rooms.place(memory.dev_va);
        return true;
    }

private:
    static constexpr uint32_t kBudget = 2048u;
};

}  // namespace banz::qwen4
