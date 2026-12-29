// SPDX-License-Identifier: Apache-2.0
// The batch loop's seat hook (BatchLoop::set_seat_hook). A model that carries a chat's picture rows itself is told
// which picture stage each seated chat reads. Model free. Unset: no call runs and every seat is as before.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace banz::core::serve {

// Chat `slot` reads the pictures of `stage_path` from now on (empty: none, a text chat). False with `err`: the request
// is refused and its seat given back.
using SeatFn = std::function<bool(int32_t slot, const std::string& stage_path, std::string* err)>;

namespace seat_hook {

inline constexpr size_t kKeyIds = 2u;  // front ids of a hooked chat's match key: 62 bits of its stage hash

// 64 bit FNV-1a over the stage path, then over every id of the prompt.
inline uint64_t stage_hash(std::string_view path, const std::vector<int32_t>& ids) noexcept {
    constexpr uint64_t kPrime = 0x100000001b3ull;
    uint64_t           h      = 0xcbf29ce484222325ull;
    for (const char c : path) h = (h ^ static_cast<uint8_t>(c)) * kPrime;
    for (const int32_t id : ids) {
        const auto word = static_cast<uint32_t>(id);
        for (uint32_t shift = 0u; shift < 32u; shift += 8u) h = (h ^ ((word >> shift) & 0xffu)) * kPrime;
    }
    return h;
}

// The ids a chat whose pictures the hook carries is matched by (prefix reuse, checkpoints, prefix stops, stores): its
// own ids with the first kKeyIds replaced by negative words of its stage hash. No prompt id is negative (refusal), so
// such a chat shares no prefix with a text chat or with a chat of another stage. The ids its steps feed stay its
// prompt ids.
inline std::vector<int32_t> stage_keyed(const std::vector<int32_t>& ids, std::string_view path) {
    std::vector<int32_t> out(ids);
    const uint64_t       h = stage_hash(path, ids);
    for (size_t i = 0u; i < out.size() && i < kKeyIds; ++i) {
        const uint32_t word = static_cast<uint32_t>(h >> (32u * i)) & 0x7fffffffu;
        out[i]              = -1 - static_cast<int32_t>(word);
    }
    return out;
}

}  // namespace seat_hook
}  // namespace banz::core::serve
