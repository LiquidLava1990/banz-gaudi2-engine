// SPDX-License-Identifier: Apache-2.0
#include "banz/core/player/place_names.hpp"


namespace banz::core::player {
namespace {
constexpr uint32_t kDepth = 64u;
}  // namespace

void PlaceNames::add(const std::string& name, uint64_t va, uint64_t bytes) {
    if (va == 0u || bytes == 0u) return;
    Place& p = at_[va];
    if (bytes > p.bytes) p = {name, bytes};
}

bool PlaceNames::name_of(uint64_t va, std::string& out) const {
    auto it = at_.upper_bound(va);
    for (uint32_t steps = 0u; it != at_.begin() && steps < kDepth; ++steps) {  // buffers in turns share memory: one may lie inside another
        --it;
        if (va - it->first >= it->second.bytes) continue;
        out = it->second.name + (va == it->first ? "" : "+" + std::to_string(va - it->first));
        return true;
    }
    return false;
}

LayerName layer_name(const std::string& full) {
    const std::string bare = full.substr(0u, full.find('+'));
    const size_t      dot  = bare.find('.');
    if (bare.size() < 3u || bare[0] != 'L' || dot == std::string::npos || dot < 2u) return {bare, -1};
    const std::string number = bare.substr(1u, dot - 1u);
    if (number.size() > 5u || number.find_first_not_of("0123456789") != std::string::npos) return {bare, -1};
    return {bare.substr(dot + 1u), std::stoi(number)};
}

}  // namespace banz::core::player
