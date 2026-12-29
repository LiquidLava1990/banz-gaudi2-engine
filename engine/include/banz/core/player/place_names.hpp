// SPDX-License-Identifier: Apache-2.0
// Names for the memory a recorded step touches, so that a launch can be written down without an address and found again in a
// fresh start (core/player/step_text.hpp). Core, any model: the bench says which names there are.
#pragma once

#include <cstdint>
#include <map>
#include <string>

namespace banz::core::player {

class PlaceNames {
public:
    // Of two places at one address the larger one stays.
    void add(const std::string& name, uint64_t va, uint64_t bytes);
    // "name" or "name+offset"; false when the address lies in no named place.
    bool name_of(uint64_t va, std::string& out) const;
    size_t size() const noexcept { return at_.size(); }

private:
    struct Place {
        std::string name;
        uint64_t    bytes = 0u;
    };
    std::map<uint64_t, Place> at_;
};

// "L12.attn_in+64" as {"attn_in", 12}: a buffer or weight a layer owns, by its name in every layer; layer -1 for all others.
struct LayerName {
    std::string name;
    int32_t     layer = -1;
};
LayerName layer_name(const std::string& full);

}  // namespace banz::core::player
