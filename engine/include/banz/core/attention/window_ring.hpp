// SPDX-License-Identifier: Apache-2.0
#pragma once
// Slot math of a decode window ring for a plain grouped attention layer, any model: the window comes from the spec
// (attention.sliding_window_size on layer_schedule.sliding_attention_layers), the rows one step writes for a chat from
// the engine (1 for plain decode, 1 + drafts in a verify, the piece length in a prompt piece).
//
// A chat's windowed layer keeps its keys and values in its own ring of ring_rows rows; position p lands on row
// p % ring_rows. A query at position q reads the keys at positions max(0, q + 1 - window) .. q. Every query row of a
// step must still find all of its keys after the step wrote its rows, so ring_rows = window + step_rows - 1 (rounded
// up to the engine's row tile); the extra rows are ring_room, the rows a cut may go back (KvSlotPoolConfig::ring_room).
// The read is at most two spans of ring rows in position order (softmax does not care for the order; the spans let a
// kernel read rows as they lie, with no gather list). Full layers keep the context in pool pages as today.
//
// The ring of mme_attn.hpp (MmeAttnLayerPlan ring_rows, sliding_window) is a latent ring, one shared key head; this is
// the same rule for separate K and V heads.

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace banz::core::attention {

struct WindowRing {
    uint32_t window    = 0u;  // keys a query reads (the spec's sliding window)
    uint32_t ring_rows = 0u;  // rows a chat's ring holds a layer

    constexpr bool valid() const noexcept { return window > 0u && ring_rows >= window; }
};

// The ring for `window` keys when one step writes up to `step_rows` rows a chat, rounded up to `round_to` rows.
// Invalid (all zero) for a zero input or a ring past 32 bits.
constexpr WindowRing make_window_ring(uint32_t window, uint32_t step_rows, uint32_t round_to) noexcept {
    if (window == 0u || step_rows == 0u || round_to == 0u) return WindowRing{};
    const uint64_t need    = uint64_t(window) + step_rows - 1u;
    const uint64_t rounded = (need + round_to - 1u) / round_to * round_to;
    if (rounded > UINT32_MAX) return WindowRing{};
    return WindowRing{window, static_cast<uint32_t>(rounded)};
}

// Rows a cut may go back past the newest row and still leave every key of the window in the ring.
constexpr uint32_t ring_room(const WindowRing& r) noexcept { return r.valid() ? r.ring_rows - r.window : 0u; }

// The ring row of position `pos`.
constexpr uint32_t ring_row(const WindowRing& r, uint64_t pos) noexcept {
    return r.ring_rows > 0u ? static_cast<uint32_t>(pos % r.ring_rows) : 0u;
}

// True when, with rows up to `newest` written, the ring still holds every key a query at `q_pos` reads (at most
// ring_room rows back once the ring is full; any row of a chat shorter than the ring).
constexpr bool ring_holds(const WindowRing& r, uint64_t newest, uint64_t q_pos) noexcept {
    if (!r.valid() || q_pos > newest) return false;
    const uint64_t first_key   = q_pos + 1u > r.window ? q_pos + 1u - r.window : 0u;
    const uint64_t oldest_held = newest + 1u > r.ring_rows ? newest + 1u - r.ring_rows : 0u;
    return first_key >= oldest_held;
}

struct RingSpan {
    uint32_t first = 0u;  // first ring row
    uint32_t count = 0u;  // rows
};

struct RingRead {
    RingSpan span[2]{};
    uint32_t spans     = 0u;   // 1 or 2 (0 for an invalid ring)
    uint32_t keys      = 0u;   // rows read, min(q_pos + 1, window)
    uint64_t first_pos = 0u;   // position of the first key
};

// The ring rows a query at `q_pos` reads, in position order.
constexpr RingRead ring_read(const WindowRing& r, uint64_t q_pos) noexcept {
    RingRead rd{};
    if (!r.valid()) return rd;
    rd.first_pos         = q_pos + 1u > r.window ? q_pos + 1u - r.window : 0u;
    rd.keys              = static_cast<uint32_t>(q_pos + 1u - rd.first_pos);
    const uint32_t first = ring_row(r, rd.first_pos);
    const uint32_t tail  = r.ring_rows - first;  // rows from `first` to the ring's end
    rd.span[0]           = RingSpan{first, rd.keys < tail ? rd.keys : tail};
    rd.spans             = 1u;
    if (rd.keys > tail) {
        rd.span[1] = RingSpan{0u, rd.keys - tail};
        rd.spans   = 2u;
    }
    return rd;
}

// The key list entries of a ring of `window` rows for `n` query rows at `positions`, `row_step` values from row to row:
// the ring rows from the oldest position on, -1 where the chat is shorter than the ring; all -1 for a padding row.
inline void write_ring_lists(int32_t* rows, size_t row_step, uint32_t window, const int32_t* positions,
                             size_t n) noexcept {
    const bool     pow2 = (window & (window - 1u)) == 0u;
    const uint32_t mask = window - 1u;
    for (size_t j = 0u; j < n; ++j) {
        const int32_t p   = positions[j];
        int32_t*      row = rows + j * row_step;
        if (p < 0) {
            std::memset(row, 0xFF, size_t(window) * sizeof(int32_t));
            continue;
        }
        const uint32_t oldest = (pow2 ? (static_cast<uint32_t>(p) & mask) : (static_cast<uint32_t>(p) % window)) + 1u;
        for (uint32_t k = 0u; k < window; ++k) {
            uint32_t at = oldest + k;
            if (at >= window) at -= window;
            row[k] = static_cast<int32_t>(at) > p ? -1 : static_cast<int32_t>(at);
        }
    }
}

// Rows a chat holds for one layer: the ring rows (or fewer for a short chat) on a windowed layer, the context on a
// full one.
constexpr uint64_t chat_rows(const WindowRing& r, bool windowed, uint64_t context) noexcept {
    if (!windowed) return context;
    return context < r.ring_rows ? context : r.ring_rows;
}

// K and V bytes of one chat's ring on one card for one layer.
constexpr uint64_t ring_kv_bytes(const WindowRing& r, uint32_t kv_heads_card, uint32_t head_dim,
                                 uint32_t bytes_per_value) noexcept {
    return uint64_t(r.ring_rows) * 2u * kv_heads_card * head_dim * bytes_per_value;
}

}  // namespace banz::core::attention
