// Frees the page cache of a pack's files once a card has read them, so a start does not push the host out of memory.
#pragma once

#include <cstdint>
#include <string>

namespace banz::load {

// As the environment gives them, null when unset. mode: "always", "off", else (auto) only while less than min_free_gib
// GiB (default 16) of the host's memory are available.
struct CacheRule {
    const char* mode         = nullptr;
    const char* min_free_gib = nullptr;
};

// The files of the first `world` ranks of `pack` (a pack folder, or one file). Rank 0 says what was decided.
void drop_pack_cache(const std::string& pack, uint32_t world, uint32_t rank, const CacheRule& rule);

} // namespace banz::load
