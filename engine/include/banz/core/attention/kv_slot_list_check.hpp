// Check mode of the key list kernels, for card sessions only (core, any model): BANZ_KV_SLOT_LIST_CHECK=N makes the first N
// vector steps of every row count run the scalar kernel on the same inputs once more, into memory of its own, and compares
// what the attention read with it, byte for byte. A difference is told with its place: row, entry, and the row's place in
// its core's box (a fault that needs earlier rows in one launch shows there). 0 or unset: nothing is made or launched.
// Both kernels of BANZ_KV_SLOT_LIST_VECTOR must be loaded (by turns).
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

namespace banz::core {

inline constexpr const char* kSlotListCheckEnv = "BANZ_KV_SLOT_LIST_CHECK";

// "1" to "999"; anything else is off.
inline uint32_t slot_list_check_steps(const char* v) noexcept {
    const std::string s = v != nullptr ? v : "";
    if (s.empty() || s.size() > 3u || s.find_first_not_of("0123456789") != std::string::npos) return 0u;
    return static_cast<uint32_t>(std::strtoul(s.c_str(), nullptr, 10));
}

inline uint32_t slot_list_check_steps() noexcept {
    static const uint32_t n = slot_list_check_steps(std::getenv(kSlotListCheckEnv));
    return n;
}

// One launch's lists as read back: [keys, rows] pages and slots, [keys / 32, rows] mask words.
struct SlotLists {
    std::vector<int32_t>  page, slot;
    std::vector<uint32_t> mask;
    SlotLists() = default;
    SlotLists(uint32_t rows, uint32_t keys)
        : page(size_t(rows) * keys), slot(size_t(rows) * keys), mask(size_t(rows) * (keys / 32u)) {}
};

struct SlotListDiff {
    uint32_t              rows_wrong = 0u, entries = 0u, mask_words = 0u;
    uint32_t              row = 0u, entry = 0u;  // the first difference; entry = keys: only the mask differs
    int32_t               want_page = 0, got_page = 0, want_slot = 0, got_slot = 0;
    std::vector<uint32_t> wrong_at, rows_at;  // by the row's place in its core's box
    bool                  equal() const noexcept { return rows_wrong == 0u; }
};

namespace detail {
inline void slot_list_row(const SlotLists& want, const SlotLists& got, uint32_t r, uint32_t keys, SlotListDiff& d) {
    uint32_t first = keys, entries = 0u, words = 0u;
    for (uint32_t i = 0u; i < keys; ++i) {
        const size_t at = size_t(r) * keys + i;
        if (want.page[at] == got.page[at] && want.slot[at] == got.slot[at]) continue;
        first = std::min(first, i);
        ++entries;
    }
    for (uint32_t w = 0u; w < keys / 32u; ++w) {
        const size_t at = size_t(r) * (keys / 32u) + w;
        words += want.mask[at] != got.mask[at] ? 1u : 0u;
    }
    if (entries + words == 0u) return;
    if (d.rows_wrong++ == 0u) {
        d.row = r, d.entry = first;
        const size_t at = size_t(r) * keys + std::min(first, keys - 1u);
        d.want_page = want.page[at], d.got_page = got.page[at];
        d.want_slot = want.slot[at], d.got_slot = got.slot[at];
    }
    d.entries += entries, d.mask_words += words;
    ++d.wrong_at[r % d.wrong_at.size()];
}
}  // namespace detail

// `box`: rows a core runs in one launch.
inline SlotListDiff slot_list_diff(const SlotLists& want, const SlotLists& got, uint32_t rows, uint32_t keys, uint32_t box) {
    SlotListDiff d;
    d.wrong_at.assign(std::max(1u, box), 0u);
    d.rows_at = d.wrong_at;
    for (uint32_t r = 0u; r < rows; ++r) {
        ++d.rows_at[r % d.rows_at.size()];
        detail::slot_list_row(want, got, r, keys, d);
    }
    return d;
}

// What one kernel's lists of a check step gave, over the step's list launches; `line` says it in one log line.
struct SlotListTally {
    uint32_t     lists = 0u, lists_wrong = 0u;
    int32_t      layer = -1;  // of the first wrong list
    SlotListDiff first;

    void add(int32_t at_layer, const SlotListDiff& d) {
        ++lists;
        if (!d.equal() && lists_wrong++ == 0u) layer = at_layer, first = d;
    }
    std::string line(const std::string& kernel, uint32_t rank, uint32_t rows) const {
        std::string s = "[SLOT_LIST_CHECK] rank=" + std::to_string(rank) + " rows=" + std::to_string(rows) + " kernel=" + kernel +
                        " lists=" + std::to_string(lists) + " wrong=" + std::to_string(lists_wrong);
        if (lists_wrong == 0u) return s + " EQUAL";
        s += " DIFFER first: layer " + std::to_string(layer) + " row " + std::to_string(first.row) + " entry " +
             std::to_string(first.entry) + " page " + std::to_string(first.got_page) + " for " + std::to_string(first.want_page) +
             " slot " + std::to_string(first.got_slot) + " for " + std::to_string(first.want_slot) + "; entries " +
             std::to_string(first.entries) + " mask words " + std::to_string(first.mask_words) + "; wrong rows by place in the box";
        for (size_t p = 0u; p < first.wrong_at.size(); ++p) {
            s += " " + std::to_string(first.wrong_at[p]) + "/" + std::to_string(first.rows_at[p]);
        }
        return s;
    }
};

}  // namespace banz::core
