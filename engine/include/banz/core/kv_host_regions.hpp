// SPDX-License-Identifier: Apache-2.0
#pragma once
// A chat page of the host RAM tier (kv_host.hpp) in a model's card format where the page is not one run of bytes: one
// block in each of several paged regions (each kv source's compressed rows, each index key pool, ...). A region is laid
// out by slot slices: slice s starts `slice_stride` blocks after slice s - 1, and page j of a slice is block
// slice_table[j] of it (identity when the table is empty), the same rule the model's block tables use. A host frame
// holds one page: the region blocks back to back in region order, so a page goes out and comes back byte for byte.
#include "banz/core/kv_host.hpp"

#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace banz::core::kvhost {

struct PagedRegion {
    uint64_t             base_va      = 0u;  // card address of block 0
    uint64_t             block_bytes  = 0u;  // one page's bytes in this region
    uint32_t             slice_blocks = 0u;  // pages a slot slice holds
    uint64_t             slice_stride = 0u;  // blocks from one slice's first block to the next slice's
    std::vector<int32_t> slice_table;        // block of page j in slice 0; empty: block j
};

// Bytes a page takes over all regions: one host frame.
inline uint64_t page_bytes(std::span<const PagedRegion> regions) noexcept {
    uint64_t sum = 0u;
    for (const PagedRegion& g : regions) sum += g.block_bytes;
    return sum;
}

// Why the regions cannot address pages, empty when they can.
inline std::string regions_fault(std::span<const PagedRegion> regions) {
    if (regions.empty()) return "no paged regions";
    for (size_t i = 0u; i < regions.size(); ++i) {
        const PagedRegion& g   = regions[i];
        const std::string  tag = "paged region " + std::to_string(i);
        if (g.base_va == 0u || g.block_bytes == 0u || g.slice_blocks == 0u) return tag + " has no address, bytes or pages";
        if (!g.slice_table.empty() && g.slice_table.size() != g.slice_blocks) {
            return tag + " has a table of " + std::to_string(g.slice_table.size()) + " entries for " +
                   std::to_string(g.slice_blocks) + " pages";
        }
        for (const int32_t b : g.slice_table) {
            if (b < 0) return tag + " maps a page to no block";
        }
    }
    return {};
}

// Card address of page `page`'s block in region `g` (regions_fault(g) empty).
inline uint64_t block_va(const PagedRegion& g, uint32_t page) noexcept {
    const uint32_t j     = page % g.slice_blocks;
    const uint64_t first = g.slice_table.empty() ? uint64_t(j) : uint64_t(uint32_t(g.slice_table[j]));
    return g.base_va + (first + uint64_t(page / g.slice_blocks) * g.slice_stride) * g.block_bytes;
}

// The copies of card page `page` to or from the host frame at `frame_va`: one piece a region, in region order.
inline void page_pieces(std::span<const PagedRegion> regions, uint32_t page, uint64_t frame_va,
                        std::vector<Piece>& out) {
    uint64_t off = 0u;
    for (const PagedRegion& g : regions) {
        out.push_back({block_va(g, page), frame_va + off, g.block_bytes});
        off += g.block_bytes;
    }
}

} // namespace banz::core::kvhost
