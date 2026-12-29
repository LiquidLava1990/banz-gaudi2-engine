// Row meta block of the decode attention kernels (core, any model): four 32-bit words a row, the kernels' seq_meta.
//   [0] keys    keys in the row's list: the window plus the compressed groups the row reads
//   [1] q_pos   the row's position; -1 marks an empty row, whose other words are 0
//   [2] tree    0 for a row of a linear step. A row of a draft tree: bits 0 to 15 its ancestor mask over the step's
//               tree nodes (bit j set: node j is an ancestor of the row or the row itself), bits 16 to 19 its node
//               index, which is its offset from the tree base (the position of node 0)
//   [3] listed  entries of the list the kernels read: the window plus at most the top-k groups
// tree_sees is the kernels' visibility rule for a key of this step's tree. The model fills the numbers: its window,
// groups and top-k.
// Header only.
#pragma once

#include <cstdint>

namespace banz::core {

inline constexpr uint32_t kRowMetaWords = 4u;
inline constexpr uint32_t kTreeNodes    = 16u;  // nodes the ancestor mask covers

struct RowMeta {
    int32_t  keys   = 0;
    int32_t  q_pos  = -1;
    uint32_t tree   = 0u;
    int32_t  listed = 0;
};

constexpr uint32_t pack_tree_word(uint32_t node, uint16_t ancestors) noexcept {
    return ((node & 0xFu) << 16u) | static_cast<uint32_t>(ancestors);
}

constexpr uint16_t tree_ancestors(uint32_t tree) noexcept { return static_cast<uint16_t>(tree & 0xFFFFu); }

constexpr uint32_t tree_node(uint32_t tree) noexcept { return (tree >> 16u) & 0xFu; }

// Whether the row at `q_pos` with tree word `tree` sees the key at `key_pos` (at most q_pos): a row whose ancestor mask
// is 0 sees every key; a tree row hides the step's nodes that are not its ancestors, and sees every key before the
// tree base.
constexpr bool tree_sees(uint32_t tree, int32_t q_pos, int32_t key_pos) noexcept {
    const uint32_t mask = tree_ancestors(tree);
    if (mask == 0u) return true;
    const int64_t node = static_cast<int64_t>(key_pos) - (static_cast<int64_t>(q_pos) - tree_node(tree));
    return node < 0 || node >= static_cast<int64_t>(kTreeNodes) || ((mask >> node) & 1u) != 0u;
}

inline void write_row_meta(int32_t* row, const RowMeta& meta) noexcept {
    row[0] = meta.keys;
    row[1] = meta.q_pos;
    row[2] = static_cast<int32_t>(meta.tree);
    row[3] = meta.listed;
}

constexpr RowMeta empty_row_meta() noexcept { return RowMeta{0, -1, 0u, 0}; }

inline RowMeta read_row_meta(const int32_t* rows, uint32_t row) noexcept {
    const int32_t* m = rows + static_cast<uint64_t>(row) * kRowMetaWords;
    return RowMeta{m[0], m[1], static_cast<uint32_t>(m[2]), m[3]};
}

}  // namespace banz::core
