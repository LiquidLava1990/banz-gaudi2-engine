// SPDX-License-Identifier: Apache-2.0
#pragma once
// Wide key tiles of the prompt key score (BANZ_CORE_KEY_TILE).
//   The score of a prompt piece runs one matrix job and one vector launch for every 256 rows and key tile. A launch costs
//   about 4 to 5 us before its first key (1.04 us between two launches, 3.4 us in a launch that writes nothing, both
//   measured), and every new key tile stood still for 16 us, because its keys were fetched behind the last vector launch
//   of the tile before it. A tile of 4,096 keys takes a quarter of the launches, and its keys are fetched one vector
//   launch earlier. Same kernels, same scalars but for the tile's width, same score bytes.
//   Two banks of keys and scores of 4,096 keys take 34 MiB of chip memory, inside the region the matrix attention of the
//   same layer overwrites; 8,192 would take 68 of 47 MiB. No room for wide tiles keeps today's tile and all its rows.
//   Values 2048 and 4096; unset or any other value: today's launches byte for byte.
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>

namespace banz::core::key_search {

// The switch text's tile in keys; 0 keeps today's.
inline uint32_t key_tile_value(const char* v) noexcept {
    if (v == nullptr) return 0u;
    if (std::strcmp(v, "2048") == 0) return 2048u;
    return std::strcmp(v, "4096") == 0 ? 4096u : 0u;
}

inline uint32_t key_tile() noexcept {
    static const uint32_t keys = key_tile_value(std::getenv("BANZ_CORE_KEY_TILE"));
    return keys;
}

// The start line of a set switch, said with the first score chain: the tile in use, or that today's stays. Empty when off.
inline std::string key_tile_line(uint32_t want, uint32_t used, uint32_t rows, uint64_t sram_bytes) {
    if (want == 0u) return {};
    const std::string at = " rows=" + std::to_string(rows) + " sram=" + std::to_string(sram_bytes >> 20u) + " MiB";
    if (used == want) return "[KEY_TILE] on keys=" + std::to_string(used) + at;
    return "[KEY_TILE] refused keys=" + std::to_string(want) + ", no room in chip memory, stays at " + std::to_string(used) + at;
}

}  // namespace banz::core::key_search
