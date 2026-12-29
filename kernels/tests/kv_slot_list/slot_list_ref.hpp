// The decode attention's key list written plainly: the entries one query row reads, in order, cut at K. The reference of the
// simulator check beside it (both kernels must give these bytes) and of engine/tests/test_core_kv_slot_list.cpp (written
// out rows, the window rows against model.py).
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace slot_list {

struct Shape {
    uint32_t keys = 640u;                                              // K of the outputs
    int32_t  mode = 1, window = 128, ring = 128, chats = 24;           // mode 1: listed picks, 0: every kept row
    int32_t  page_rows = 64, pages = 512;
};

// One row's inputs. width 0: past the list tensor's rows; blocks 0: past the table's.
struct Input {
    int32_t        len = 0, q_pos = -1, listed = 0, chat = -1;
    const int32_t* list   = nullptr;
    uint32_t       width  = 0u;
    const int32_t* table  = nullptr;
    uint32_t       blocks = 0u;
};

struct Row {
    std::vector<int32_t> page, slot;
    void keep(uint32_t keys, int32_t p, int32_t s) {
        if (page.size() < keys) page.push_back(p), slot.push_back(s);
    }
};

inline bool shape_ok(const Shape& s) {
    return s.keys >= 128u && s.keys <= 8192u && s.keys % 128u == 0u && (s.mode == 0 || s.mode == 1);
}

// Window slot e of the row at q holds the position (q - e) mod W back, kept in that position's row of the ring.
inline void window_of(const Shape& s, const Input& in, int64_t listed, Row& row) {
    if (s.window <= 0 || s.ring <= 0 || in.chat < 0 || in.chat >= s.chats) return;
    const int64_t w = s.window, q = in.q_pos, n = s.mode == 0 ? w : std::min(w, listed);
    for (int64_t i = 0; i < n; ++i) {
        const int64_t e = (q % w + 1 + i) % w;  // oldest first
        if (e > q || e >= in.len) continue;
        const int64_t at = q % s.ring - ((q % w) - e + w) % w;
        row.keep(s.keys, ~in.chat, int32_t(at < 0 ? at + s.ring : at));
    }
}

inline void picks_of(const Shape& s, const Input& in, int64_t listed, Row& row) {
    if (s.page_rows <= 0 || in.blocks == 0u) return;
    const int64_t w = s.window, held = w + int64_t(in.blocks) * s.page_rows;
    for (int64_t i = w; i < (s.mode == 0 ? std::min(listed, held) : listed); ++i) {
        const int64_t e = s.mode == 0 ? i : in.list[size_t(i)];
        if (e < w || e >= std::min<int64_t>(in.len, held)) continue;
        const int32_t page = in.table[size_t((e - w) / s.page_rows)];
        if (page >= 0 && page < s.pages) row.keep(s.keys, page, int32_t((e - w) % s.page_rows));
    }
}

inline Row row_of(const Shape& s, const Input& in) {
    const int64_t listed = s.mode == 0 ? in.len : std::min<int64_t>(in.listed, in.width);
    Row           row;
    if (!shape_ok(s) || in.q_pos < 0 || in.len <= 0 || listed <= 0) return row;
    window_of(s, in, listed, row);
    picks_of(s, in, listed, row);
    return row;
}

}  // namespace slot_list
