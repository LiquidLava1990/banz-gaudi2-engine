#pragma once
// Card memory for checked steps of chats in any slots (BANZ_QWEN4_BDF2_LONG=<n>any), see banz/qwen4_slot_table.hpp.
#include <cstdint>
#include <string>

#include "banz/hw_direct_scal.hpp"
#include "banz/qwen4_slot_table.hpp"
#include "banz_qwen4_layers.hpp"

namespace banz::qwen4 {

struct SlotBank {
    static constexpr uint32_t kLayers = kGdnLayers, kConvRows = 3u, kPleRows = 9u, kWidth = 8192u;
    static constexpr uint64_t kRowBytes = kWidth * 2ULL;
    // One copy launch spans this many layers. The engine's state arena puts about 150 MB between two layers, and a tensor of six stays
    // under the 1 GiB that the KV tensors already span.
    static constexpr uint32_t kLayersPerCopy = 6u;

    ::ge::HbmAlloc    memory{};
    slot_table::Bank at{};

    template <class Card>
    bool alloc(Card& card, uint32_t save_table_width) {
        constexpr uint64_t chats = slot_table::kMostChats, layer = chats * kConvRows * kRowBytes, ple = chats * kPleRows * kRowBytes;
        std::string err;
        memory = card.alloc_hbm(kLayers * layer + ple + chats * save_table_width * 4ULL, &err);
        if (!memory.valid()) return false;
        at = {memory.dev_va, layer, memory.dev_va + kLayers * layer, memory.dev_va + kLayers * layer + ple};
        return true;
    }
};

}  // namespace banz::qwen4
