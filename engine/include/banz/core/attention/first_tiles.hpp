// The first attention tiles of a new key list go out before the rest is compiled (core, any model whose prompt
// attention plans its tiles from a key list on the host).
//
// A layer that makes its own key list has nothing on the card between the list and its first tile: the host reads the
// list, plans the tiles, compiles one chain for all of them and sends it. BANZ_CORE_FIRST_TILES=1 (off by default)
//   1. plans all row blocks of this rank's shard in one round, one thread a block, instead of two rounds;
//   2. sends the plan as a few chains that grow, cut between row blocks only: a small one first, the next ones are
//      compiled and copied while the card runs those before them.
// Same tiles, same order inside a row block, same launches; only the chain a tile stands in differs.
// The switch may take turns inside one start (banz/core/ab_turns.hpp).
#pragma once

#include "banz/core/ab_switch.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace banz::core::attention {

inline constexpr const char* kFirstTilesEnv = "BANZ_CORE_FIRST_TILES";

inline ab::Live<bool> g_first_tiles_turns{kFirstTilesEnv, ab::parse_01};

inline bool first_tiles_on() noexcept {
    static const bool own = [] {
        const char* v = std::getenv(kFirstTilesEnv);
        return v != nullptr && std::strcmp(v, "1") == 0;
    }();
    return g_first_tiles_turns.pick(own);
}

// The most tiles of chain `wave` of a layer whose card is idle. `wide`: 128 rows a block (else 64, half the work a tile).
// The ladder of a drained card, as it always was.
inline uint32_t drained_wave_cap(uint32_t wave, bool wide, uint32_t most) noexcept {
    const uint32_t caps[3] = {wide ? 8u : 16u, wide ? 64u : 80u, 224u};
    return std::min(wave < 3u ? caps[wave] : most, most);
}
// The ladder of the first tiles: three times the chain before. The host compiles a tile in a quarter to a half of the
// time the card runs it, so the next chain is there before the card is through the ones it has.
inline uint32_t first_wave_cap(uint32_t wave, bool wide, uint32_t most) noexcept {
    uint32_t cap = wide ? 8u : 16u;
    for (uint32_t i = 0u; i < wave && cap < most; ++i) cap *= 3u;
    return std::min(cap, most);
}

// How many of the tiles [beg, end) the next chain takes: whole row blocks up to `cap`, at least one block, and a small
// rest with them (4 tiles behind the first chain, 12 behind a later one) as long as `most` allows.
template <class Tile>
uint32_t wave_tiles(const Tile* tiles, size_t beg, size_t end, uint32_t wave, uint32_t cap, uint32_t most) noexcept {
    uint32_t n = 0u;
    while (beg + n < end) {
        uint32_t block = 1u;
        while (beg + n + block < end && tiles[beg + n + block].qc == tiles[beg + n].qc) ++block;
        if (n > 0u && n + block > cap) break;
        n += block;
        if (n >= cap) break;
    }
    const size_t rest = end - (beg + n);
    if (rest <= (wave == 0u ? 4u : 12u) && n + rest <= most) n += static_cast<uint32_t>(rest);
    return n;
}

// In how many parts a shard of `blocks` row blocks reads its list and plans it: one when every block has a thread.
constexpr uint32_t shard_read_parts(bool first_tiles, uint32_t blocks, uint32_t threads) noexcept {
    return first_tiles && blocks <= threads ? 1u : 2u;
}

// Lists sent in growing chains: a proof line on the first and then on every 256th.
class FirstTilesTally {
public:
    bool note(uint32_t chains) noexcept {
        chains_ += chains;
        return lists_++ % 256u == 0u;
    }
    uint64_t lists() const noexcept { return lists_; }
    uint64_t chains() const noexcept { return chains_; }

private:
    uint64_t lists_ = 0u, chains_ = 0u;
};

}  // namespace banz::core::attention
