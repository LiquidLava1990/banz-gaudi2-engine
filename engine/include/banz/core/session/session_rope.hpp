// SPDX-License-Identifier: Apache-2.0
// The RoPE tables of a rank's step on its card, any model: one table a key its graph names, positions 0 up, and where
// each lies. The model names the keys and the row that holds a table's address. Header only, no switch.
#pragma once

#include "banz/core/session/host_card.hpp"
#include "banz/rope_table.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace banz::core::session {

// Table: {key, width, positions, va}. False with `err` when a table cannot be made or has no room on the card.
template <class C, class Table>
inline bool upload_rope(C& card, const std::vector<ge::RopeTableKey>& keys, uint32_t positions, std::vector<Table>& out,
                        std::string& err) {
    for (const ge::RopeTableKey& key : keys) {
        banz::rope::Table t;
        if (!banz::rope::build_table(key, positions, t, &err)) return false;
        const uint64_t va = put_new(card, raw_bytes(t.values), err);
        if (va == 0u) return false;
        out.push_back({key, t.width, t.positions, va});
    }
    return true;
}

}  // namespace banz::core::session
