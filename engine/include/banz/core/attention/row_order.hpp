// SPDX-License-Identifier: Apache-2.0
#pragma once
// An order of a prompt piece's rows in which the rows of a block share many keys (core, any model; host code).
//   Consecutive rows often look at different places of a long prompt. A block scores the union of its rows' keys, so
//   blocks of rows that look at the same places score far fewer. Greedy: a block starts with the first row left and takes
//   the row that shares most keys with the block, until it is full. The blocks are then put in order of their size, so
//   that a bundle (bundle_plan.hpp) stacks blocks of about one size and pads little.
// The answer is each row's own: the same keys in another order of summing. Rows must be put back after use.
#include "banz/core/attention/bundle_plan.hpp"

#include <numeric>
#include <utility>

namespace banz::core::attention {

class RowOrder {
public:
    // One key in `sample` (a power of two) is looked at, the same keys in every row. Keys read by more than `common` rows
    // tell rows apart badly and cost most to count: they are left out.
    RowOrder(std::span<const RowKeys> rows, uint32_t block, uint32_t sample = 1u, uint32_t common = 512u) : n_(uint32_t(rows.size())), block_(block) {
        index(rows, sample);
        drop_common(common);
    }

    std::vector<uint32_t> order() {
        std::vector<uint32_t> out, sizes;
        std::vector<int16_t>  left(padded(), 0);  // all bits for a row not yet placed, 0 for the others
        std::vector<uint32_t> seen(starts_.size(), 0u);
        std::fill_n(left.begin(), n_, int16_t(-1));
        for (uint32_t first = 0u; out.size() < n_;) {
            while (left[first] == 0) ++first;
            sizes.push_back(fill_block(first, uint32_t(sizes.size()) + 1u, left, seen, out));
        }
        return by_size(out, sizes);
    }

private:
    // Keys as dense numbers, the keys of each row and the rows of each key.
    void index(std::span<const RowKeys> rows, uint32_t sample) {
        std::vector<uint32_t> stored, ring;
        row_at_.assign(1u, 0u);
        for (const RowKeys& row : rows) {
            for (const int32_t key : row) {
                if ((uint32_t(key) * 2654435761u >> 16u & (sample - 1u)) != 0u) continue;
                std::vector<uint32_t>& table = key < 0 ? ring : stored;
                const size_t           at    = size_t(key < 0 ? ~key : key);
                if (at >= table.size()) table.resize(at + 1u, 0u);
                if (table[at] == 0u) counts_.push_back(0u), table[at] = uint32_t(counts_.size());
                ++counts_[table[at] - 1u];
                keys_.push_back(table[at] - 1u);
            }
            row_at_.push_back(uint32_t(keys_.size()));
        }
        starts_.assign(counts_.size() + 1u, 0u);
        std::partial_sum(counts_.begin(), counts_.end(), starts_.begin() + 1);
        readers_.resize(keys_.size());
        std::vector<uint32_t> at(starts_.begin(), starts_.end() - 1);
        for (uint32_t r = 0u; r < n_; ++r)
            for (uint32_t i = row_at_[r]; i < row_at_[r + 1u]; ++i) readers_[at[keys_[i]]++] = uint16_t(r);
    }

    void drop_common(uint32_t common) {
        for (uint32_t& c : counts_)
            if (c > common || c == 1u) c = 0u;  // a key of one row alone brings nobody closer
    }

    // Adds a block's rows to `out`; the number of keys it reads.
    uint32_t fill_block(uint32_t row, uint32_t stamp, std::vector<int16_t>& left, std::vector<uint32_t>& seen, std::vector<uint32_t>& out) const {
        std::vector<int16_t> shared(padded(), 1);  // 1 + the keys a row shares with the block
        uint32_t             keys = 0u;
        for (uint32_t i = 0u; i < block_ && out.size() < n_; ++i) {
            if (i != 0u) row = nearest(shared, left);
            left[row] = 0, out.push_back(row);
            for (uint32_t k = row_at_[row]; k < row_at_[row + 1u]; ++k) {
                const uint32_t key = keys_[k];
                if (std::exchange(seen[key], stamp) == stamp) continue;
                ++keys;
                for (uint32_t a = starts_[key], e = a + counts_[key]; a < e; ++a) ++shared[readers_[a]];
            }
        }
        return keys;
    }

    // The first row left that shares most. Steps of a fixed length, so that the compiler runs them on whole registers.
    uint32_t nearest(const std::vector<int16_t>& shared, const std::vector<int16_t>& left) const {
        int16_t  most = 0;
        uint32_t at   = 0u;
        for (uint32_t from = 0u; from < padded(); from += kStep) {
            const int16_t *a = shared.data() + from, *b = left.data() + from;
            int16_t        here = 0;
            for (uint32_t r = 0u; r < kStep; ++r) here = std::max(here, int16_t(a[r] & b[r]));
            if (here > most) most = here, at = from;
        }
        while (int16_t(shared[at] & left[at]) != most) ++at;
        return at;
    }

    static constexpr uint32_t kStep = 64u;
    uint32_t                  padded() const { return (n_ + kStep - 1u) / kStep * kStep; }

    std::vector<uint32_t> by_size(const std::vector<uint32_t>& rows, const std::vector<uint32_t>& sizes) const {
        std::vector<uint32_t> blocks(sizes.size()), out;
        std::iota(blocks.begin(), blocks.end(), 0u);
        std::stable_sort(blocks.begin(), blocks.end(), [&](uint32_t a, uint32_t b) { return sizes[a] > sizes[b]; });
        for (const uint32_t b : blocks) out.insert(out.end(), rows.begin() + b * block_, rows.begin() + std::min<size_t>(size_t(b + 1u) * block_, rows.size()));
        return out;
    }

    uint32_t              n_, block_;
    std::vector<uint32_t> keys_, row_at_;             // keys row by row
    std::vector<uint32_t> counts_, starts_;           // a key: its readers' number (0: left out) and place
    std::vector<uint16_t> readers_;
};

inline std::vector<uint32_t> order_rows(std::span<const RowKeys> rows, uint32_t block, uint32_t sample = 1u, uint32_t common = 512u) { return RowOrder(rows, block, sample, common).order(); }

// The cheap order: rows by the middle one of their stored keys. One pass and one sort; blocks are not put in order of size.
inline std::vector<uint32_t> order_rows_by_middle(std::span<const RowKeys> rows) {
    std::vector<std::pair<int32_t, uint32_t>> at;
    std::vector<int32_t>                      stored;
    for (uint32_t r = 0u; r < rows.size(); ++r) {
        stored.clear();
        for (const int32_t key : rows[r])
            if (key >= 0) stored.push_back(key);
        const auto middle = stored.begin() + std::ptrdiff_t(stored.size() / 2u);
        if (!stored.empty()) std::nth_element(stored.begin(), middle, stored.end());
        at.emplace_back(stored.empty() ? -1 : *middle, r);
    }
    std::sort(at.begin(), at.end());
    std::vector<uint32_t> out;
    for (const auto& [key, row] : at) out.push_back(row);
    return out;
}

}  // namespace banz::core::attention
