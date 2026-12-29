// SPDX-License-Identifier: Apache-2.0
#pragma once
// Index layers of a step whose every compressed key fits their list: each key is taken whatever its score, so the
// search, its sum over the ranks and the select need not run and the host writes the list's tail (the keys behind the
// window) itself. The keys are written as always, for later steps. Nothing here names a model: the numbers come from the
// caller's spec, the lists from its views (layer, list_va, list_width).
#include <algorithm>
#include <cstdint>
#include <deque>
#include <utility>
#include <vector>

namespace banz::core::key_search {

constexpr bool has_layer(uint64_t layers, uint32_t li) noexcept { return li < 64u && ((layers >> li) & 1ULL) != 0ULL; }

// The layers (a bit each) that need no search when no row stands past `max_pos`. The layer that picks blocks for the
// ones behind it is left out only when every one of those is left out too: its block list is theirs to read.
template <class Spec, class Views>
uint64_t short_list_layers(const Spec& spec, const Views& views, uint32_t n_layers, int32_t max_pos) {
    const auto&    search = spec.attention.sparse_indexer;
    const uint32_t window = spec.attention.sliding_window_size;
    const uint32_t block  = std::max(1u, search.candidate_block_size);
    const int32_t  picker = search.candidate_source_layer;
    uint64_t       out    = 0ULL;
    if (search.topk_tokens == 0u) return out;
    for (const auto& ix : views) {
        if (ix.layer < 0 || ix.layer >= 64 || ix.list_va == 0ULL || ix.list_width <= window) continue;
        const uint32_t li = static_cast<uint32_t>(ix.layer);
        if (!spec.is_index_source_layer(li)) continue;
        const uint32_t keys = (max_pos < 0) ? 0u : static_cast<uint32_t>(max_pos + 1) / std::max(1u, spec.compress_ratio(li));
        const bool     fits = keys <= std::min(search.topk_tokens, ix.list_width - window);
        if (fits && (ix.layer != picker || (keys + block - 1u) / block <= search.candidate_topk_blocks)) out |= 1ULL << li;
    }
    if (picker < 0 || !has_layer(out, static_cast<uint32_t>(picker))) return out;
    for (uint32_t li = 0u; li < std::min(n_layers, 64u); ++li) {
        if (spec.is_index_source_layer(li) && spec.uses_candidates(li) && !has_layer(out, li)) {
            return out & ~(1ULL << static_cast<uint32_t>(picker));
        }
    }
    return out;
}

// The host's list tails of those layers, one block for the layers of one shape; it lives until the caller's copy ran.
class ShortListTails {
public:
    // `put(card address, words, bytes)` for every row in use: the keys [window, window + count), then -1.
    template <class Spec, class Views, class Put>
    void fill(const Spec& spec, const Views& views, uint64_t layers, const std::vector<int32_t>& positions, uint32_t rows,
              Put&& put) {
        const uint32_t window = spec.attention.sliding_window_size;
        for (const auto& ix : views) {
            if (ix.layer < 0 || !has_layer(layers, static_cast<uint32_t>(ix.layer))) continue;
            const uint32_t              len  = ix.list_width - window;
            const std::vector<int32_t>& tail = tail_of(std::max(1u, spec.compress_ratio(static_cast<uint32_t>(ix.layer))), len, window, positions, rows);
            for (uint32_t j = 0u; j < rows; ++j) {
                if (positions[j] < 0) continue;
                put(ix.list_va + (uint64_t(j) * ix.list_width + window) * sizeof(int32_t), tail.data() + size_t(j) * len,
                    uint64_t(len) * sizeof(int32_t));
            }
        }
    }

private:
    const std::vector<int32_t>& tail_of(uint32_t ratio, uint32_t len, uint32_t window, const std::vector<int32_t>& positions, uint32_t rows) {
        const uint64_t key = (uint64_t(ratio) << 32u) | len;
        for (const auto& t : tails_) if (t.first == key) return t.second;
        std::vector<int32_t>& out = tails_.emplace_back(key, std::vector<int32_t>(size_t(rows) * len, -1)).second;
        for (uint32_t j = 0u; j < rows; ++j) {
            if (positions[j] < 0) continue;
            const uint32_t n = std::min(len, static_cast<uint32_t>(positions[j] + 1) / ratio);
            for (uint32_t k = 0u; k < n; ++k) out[size_t(j) * len + k] = static_cast<int32_t>(window + k);
        }
        return out;
    }
    std::deque<std::pair<uint64_t, std::vector<int32_t>>> tails_;  // never moved: the copies point into it
};

}  // namespace banz::core::key_search
