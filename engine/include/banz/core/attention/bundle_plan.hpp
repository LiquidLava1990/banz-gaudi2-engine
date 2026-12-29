// SPDX-License-Identifier: Apache-2.0
#pragma once
// Key tiles of prompt attention for bundles of small row blocks (core, any model; host code).
//   A block of consecutive rows scores every key any of its rows picked, so a tall block scores many keys most of its
//   rows never picked. Small blocks score far fewer, but one launch each would cost more launches. A BUNDLE stacks
//   `blocks` blocks of `block_rows` rows into one launch of the same height: the matrix jobs become batched products (a
//   batch a block, each with its own keys), the softmax and the merge see the same rows as before.
//   Layers that read the same stored keys (one key group) can share the gathered tiles: `store` tiles hold only stored
//   keys and are laid out one after the other, so one gather fills them for the whole group; each layer's own window rows
//   then stand in a tile of their own.
// One block a bundle with the window inside its tiles is the form without either (blocks = 1, own_window = false).
#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace banz::core::attention {

inline constexpr uint32_t                       kBundleTileKeys = 1024u;
inline constexpr uint32_t                       kBundleMaskWords = kBundleTileKeys / 32u;
inline constexpr std::array<uint32_t, 6>        kBundleTiers = {128u, 256u, 384u, 512u, 768u, 1024u};

struct BundleShape {
    uint32_t block_rows = 128u;   // rows that share one key set
    uint32_t blocks     = 1u;     // blocks a launch
    bool     own_window = false;  // window rows in a tile of their own (needed to share the others over layers)
    uint32_t tile_keys   = kBundleTileKeys;  // most keys of a tile, a tier
    bool     window_last = false;            // the window's own tile after the stored ones
    uint32_t rows() const noexcept { return block_rows * blocks; }
};

// One key: a stored slot (>= 0), a row of the layer's own window ring (~row), or kNoKey for padding.
inline constexpr int32_t kNoKey = INT32_MIN;

struct BundleTile {
    uint32_t bundle = 0u;      // its rows start at bundle * rows()
    uint32_t keys   = 0u;      // a block, a tier of kBundleTiers
    uint64_t first  = 0u;      // its first entry in the store or the window list; blocks * keys entries, block by block
    bool     window = false;   // entries are in the window list
    bool     start = false, end = false;  // the bundle's first and last tile
};

struct BundlePlan {
    BundleShape             shape;
    std::vector<BundleTile> tiles;    // bundle by bundle
    std::vector<int32_t>    store;    // entries of the stored key tiles (all entries when the window has no tile of its own)
    std::vector<int32_t>    window;   // entries of the window tiles
    std::vector<uint32_t>   mask;     // a tile: rows() x kBundleMaskWords bits, one a key
};

inline uint32_t bundle_tier(uint32_t keys) noexcept {
    for (const uint32_t t : kBundleTiers)
        if (keys <= t) return t;
    return kBundleTileKeys;
}

// A row's keys: window ring rows as ~row, stored slots as they are.
using RowKeys = std::vector<int32_t>;

class BundlePlanner {
public:
    BundlePlanner(std::span<const RowKeys> rows, const BundleShape& s) : rows_(rows) { plan_.shape = s; }

    BundlePlan plan() {
        for (uint32_t b = 0u; b < rows_.size() / plan_.shape.rows(); ++b) {
            const size_t first = plan_.tiles.size();
            const bool own = plan_.shape.own_window, last = plan_.shape.window_last;
            if (own && !last) add_tiles(b, true);
            add_tiles(b, false);
            if (own && last) add_tiles(b, true);
            plan_.tiles[first].start     = true;
            plan_.tiles.back().end       = true;
        }
        return std::move(plan_);
    }

private:
    struct Entry {
        int32_t key;
        std::array<uint64_t, 4> rows{};  // a bit a row of its block that reads it (blocks of at most 256 rows)
    };

    bool takes(int32_t key, bool window) const { return !plan_.shape.own_window || (key < 0) == window; }

    // The keys of one block in the order its rows first ask for them.
    std::vector<Entry> join(uint32_t first_row, bool window) {
        std::vector<Entry> all;
        for (uint32_t r = 0u; r < plan_.shape.block_rows; ++r)
            for (const int32_t key : rows_[first_row + r]) {
                if (!takes(key, window)) continue;
                uint32_t& place = place_of(key);
                if (place == 0u) {
                    all.push_back({key, {}});
                    place = uint32_t(all.size());
                }
                all[place - 1u].rows[r / 64u] |= uint64_t(1u) << (r % 64u);
            }
        for (const Entry& e : all) place_of(e.key) = 0u;
        return all;
    }

    // 1 + the key's place in the block at hand, 0 for none.
    uint32_t& place_of(int32_t key) {
        std::vector<uint32_t>& table = key < 0 ? ring_ : stored_;
        const size_t           at    = size_t(key < 0 ? ~key : key);
        if (at >= table.size()) table.resize(at + 1u, 0u);
        return table[at];
    }

    void add_tiles(uint32_t bundle, bool window) {
        const BundleShape&              s = plan_.shape;
        std::vector<std::vector<Entry>> blocks;
        size_t                          most = 0u;
        for (uint32_t i = 0u; i < s.blocks; ++i) {
            blocks.push_back(join(bundle * s.rows() + i * s.block_rows, window));
            most = std::max(most, blocks.back().size());
        }
        for (size_t from = 0u; from < most; from += s.tile_keys)
            add_tile(bundle, window, blocks, from, bundle_tier(uint32_t(std::min<size_t>(s.tile_keys, most - from))));
    }

    void add_tile(uint32_t bundle, bool window, const std::vector<std::vector<Entry>>& blocks, size_t from, uint32_t keys) {
        std::vector<int32_t>& list = window ? plan_.window : plan_.store;
        plan_.tiles.push_back({bundle, keys, list.size(), window, false, false});
        const size_t bits = plan_.mask.size();
        plan_.mask.resize(bits + size_t(plan_.shape.rows()) * kBundleMaskWords, 0u);
        for (size_t i = 0u; i < blocks.size(); ++i)
            for (uint32_t k = 0u; k < keys; ++k) {
                const bool have = from + k < blocks[i].size();
                list.push_back(have ? blocks[i][from + k].key : kNoKey);
                if (!have) continue;
                for (uint32_t w = 0u; w < 4u; ++w)
                    for (uint64_t left = blocks[i][from + k].rows[w]; left != 0u; left &= left - 1u)
                        plan_.mask[bits + (i * plan_.shape.block_rows + w * 64u + uint32_t(std::countr_zero(left))) * kBundleMaskWords + k / 32u] |= 1u << (k % 32u);
            }
    }

    std::span<const RowKeys> rows_;
    BundlePlan               plan_;
    std::vector<uint32_t>    stored_, ring_;
};

inline BundlePlan plan_bundles(std::span<const RowKeys> rows, const BundleShape& s) { return BundlePlanner(rows, s).plan(); }

// Whether the plan's tiles give every row each of its keys once and nothing else (for tests and dry runs).
inline bool bundle_plan_exact(std::span<const RowKeys> rows, const BundlePlan& p) {
    std::vector<RowKeys> got(rows.size());
    for (size_t t = 0u; t < p.tiles.size(); ++t) {
        const BundleTile& tile = p.tiles[t];
        const auto&       list = tile.window ? p.window : p.store;
        for (uint32_t r = 0u; r < p.shape.rows(); ++r)
            for (uint32_t k = 0u; k < kBundleTileKeys; ++k) {
                if ((p.mask[(t * p.shape.rows() + r) * kBundleMaskWords + k / 32u] >> (k % 32u) & 1u) == 0u) continue;
                if (k >= tile.keys) return false;
                got[tile.bundle * p.shape.rows() + r].push_back(list[tile.first + uint64_t(r / p.shape.block_rows) * tile.keys + k]);
            }
    }
    for (size_t r = 0u; r < rows.size(); ++r) {
        RowKeys want = rows[r];
        std::sort(want.begin(), want.end());
        std::sort(got[r].begin(), got[r].end());
        if (want != got[r]) return false;
    }
    return true;
}

}  // namespace banz::core::attention
