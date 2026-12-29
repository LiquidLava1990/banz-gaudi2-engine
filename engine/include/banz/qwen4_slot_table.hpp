#pragma once
// Which slot each row of a checked step belongs to (BANZ_QWEN4_BDF2_LONG=<n>any). The one chain orders chats by row; attention, index,
// recurrent state and drafter already look the slot up in a table. The rest gets it here: keys and values go to absolute rows, saved
// convolution states to the chat's own spare rows, and the convolution states that a step reads are copied into a bank ordered by row.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace banz::qwen4::slot_table {

inline constexpr uint32_t kMostChats = 8u;  // rows of the bank

// Card addresses that a step reads by row instead of by slot; conv_va == 0: the chats sit in slots 0 to B-1 and read their state in place.
struct Bank {
    uint64_t conv_va = 0ULL, conv_layer_stride = 0ULL;  // BF16 [8192, 3, kMostChats] for each recurrent layer
    uint64_t ple_va = 0ULL;                             // BF16 [8192, 9, kMostChats]
    uint64_t conv_table_va = 0ULL;                      // INT32 [save table width, kMostChats]
    bool in_use() const noexcept { return conv_va != 0ULL; }
};

struct Copy { uint32_t slot, row; };

inline bool in_order(const std::vector<uint32_t>& slots) {
    for (size_t b = 0u; b < slots.size(); ++b)
        if (slots[b] != b) return false;
    return true;
}

inline std::vector<Copy> copies(const std::vector<uint32_t>& slots) {
    std::vector<Copy> out;
    for (size_t b = 0u; b < slots.size(); ++b) out.push_back({slots[b], static_cast<uint32_t>(b)});
    return out;
}

// Absolute row of every token of the step in the store of all slots.
inline std::vector<int32_t> kv_rows(const std::vector<uint32_t>& slots, const std::vector<uint32_t>& positions, uint32_t tokens, uint32_t max_seq) {
    std::vector<int32_t> out;
    for (size_t b = 0u; b < slots.size(); ++b)
        for (uint32_t t = 0u; t < tokens; ++t) out.push_back(static_cast<int32_t>(uint64_t(slots[b]) * max_seq + positions[b] + t));
    return out;
}

// Row b: the rows into which chat b saves its convolution state after each token; -1 past the ones it owns.
template <class First, class Owned>
std::vector<int32_t> conv_rows(const std::vector<uint32_t>& slots, uint32_t width, uint32_t tokens, First first, Owned owned) {
    std::vector<int32_t> out(slots.size() * width, -1);
    for (size_t b = 0u; b < slots.size(); ++b)
        for (uint32_t t = 0u; t < std::min({tokens, width, owned(slots[b])}); ++t) out[b * width + t] = static_cast<int32_t>(first(slots[b]) + t);
    return out;
}

}  // namespace banz::qwen4::slot_table
