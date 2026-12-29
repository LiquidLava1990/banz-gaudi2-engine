// Core link probe: the smallest card test of the links between cards, with no reduce. For a group of 2 to 8 modules
// it opens the cards, connects every pair over the engine's own RoCE bring-up (RoceOrShmCollective), writes a small
// pattern from each card to each other card, reads it back, and closes. These are the host-testable parts: the group
// check, the pair order and the pattern. The card program is tools/banz_core_link_probe.cpp.
#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace banz::core {

inline constexpr uint32_t kLinkProbeMaxModules = 8u;

// Parses "4,5" into module ids. False with an error that names the whole group for: fewer than 2 or more than 8
// modules, a module of 8 or more, a module named twice, or text that is not a list of numbers.
bool parse_link_group(const std::string& list, std::vector<uint32_t>& out, std::string* err);

// Every ordered pair (from, to) of group ranks, from != to, in a fixed order: (0,1), (0,2), ..., (1,0), ...
std::vector<std::pair<uint32_t, uint32_t>> link_pairs(uint32_t ways);

// The bytes card `from` writes to card `to`: different for every pair and every offset, never all zero.
void fill_link_pattern(uint32_t from, uint32_t to, std::vector<uint8_t>& out);

// Offset of the first byte that differs from the pattern of (from, to), or -1 when all match.
int64_t first_link_mismatch(uint32_t from, uint32_t to, const std::vector<uint8_t>& got);

}  // namespace banz::core
