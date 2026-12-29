// SPDX-License-Identifier: Apache-2.0
#pragma once
// The rows of one step and the launches they run in: each chat's rows cut into pieces its rings and tails can take, the
// pieces packed into launches of padded row buckets. No model: window, buckets and rooms come from the caller, the
// views are read by their field names (tails: ratio, ring; kv: ring, window).
#include "banz/step_executor.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace banz::core::session {

// The smallest bucket of `all` (rising) holding `n` rows and the scheduler's `padded`, at most `cap`; 0 when none does.
inline uint32_t bucket_for(std::span<const uint32_t> all, size_t n, uint32_t padded, uint32_t cap) {
    const size_t want = std::max<size_t>(n, padded);
    if (want == 0u) return 0u;
    for (const uint32_t b : all) {
        if (b >= want && b <= cap) return b;
    }
    return 0u;
}

// The buckets of `all` a comma list names, rising, each once; words that are no bucket are passed over.
inline std::vector<uint32_t> named_buckets(const char* list, std::span<const uint32_t> all) {
    std::vector<uint32_t> out;
    for (const char* cur = list; cur != nullptr && *cur != '\0';) {
        char*               end = nullptr;
        const unsigned long v   = std::strtoul(cur, &end, 10);
        if (end == cur) {
            ++cur;
            continue;
        }
        const uint32_t u = static_cast<uint32_t>(v);
        if (v > 0ul && std::find(all.begin(), all.end(), u) != all.end()) out.push_back(u);
        cur = *end == ',' ? end + 1 : end;
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

// The largest padded row bucket at most `rows` (1 when none above 1 fits).
inline uint32_t bucket_at_most(uint32_t rows) {
    uint32_t out = 1u;
    for (const uint32_t b : banz::kPaddedRowBuckets) out = b <= rows ? b : out;
    return out;
}

// One row of a batched step (the scheduler's BatchRow): its chat slot, position, token and whether its logits come
// back.
struct BatchRow {
    uint32_t slot_id       = 0u;
    int32_t  position      = 0;
    int32_t  token         = 0;
    bool     want_logits   = false;
    bool     want_greedy   = false;
    bool     want_topk     = false;
    bool     want_tap      = true;
    int32_t  rope_position = -1;
    uint32_t tree_meta     = 0u;
    const uint16_t* embed  = nullptr; // optional BF16 [hidden] vision token override
    int32_t  ladder_end    = 0;  // prompt ladder: a row before it runs the layers below the ladder only (0: none)
    int32_t  ladder_from   = 0;  // the slot's ladder start before alignment (0: off)
};

// How many rows of one slot a launch may hold (a prefill chunk; one row always may):
//   chunk      the caller's prefill chunk, at most the largest padded row bucket;
//   tail_room  the compressor pool reads a group member from its slot's tail ring unless the launch holds it and must
//              not write a tail row it also reads, so a slot's rows run at most S - ratio + 1 positions past an
//              unaligned start (the tightest of the tails);
//   ring       the attention reads window keys from the slot's ring (row p mod ring) after the KV write landed every
//              launch row: rows that never reach position `ring` wrap nothing, and a chunk wrapping it overwrites no
//              key an earlier row reads while it holds at most ring_room = ring - window + 1 rows (the tightest
//              layer's);
//   launch     the rows of one launch at most, every slot's together, which also bounds the chunk.
struct ChunkLimits {
    uint32_t chunk     = 1u;
    uint32_t tail_room = 1u;
    uint32_t ring      = 1u;
    uint32_t ring_room = 1u;
    uint32_t launch    = 1u;
};

template <class Views>
inline ChunkLimits chunk_limits(const Views& v, uint32_t chunk, uint32_t launch, uint32_t window) {
    ChunkLimits l;
    l.launch    = bucket_at_most(std::clamp(launch, 1u, banz::kPaddedRowBuckets.back()));
    l.chunk     = std::clamp(chunk, 1u, l.launch);
    l.tail_room = l.chunk;
    for (const auto& t : v.tails) {
        if (t.ratio > 0u && t.ring >= t.ratio) l.tail_room = std::min(l.tail_room, t.ring - t.ratio + 1u);
    }
    l.ring      = v.kv.empty() ? window : std::numeric_limits<uint32_t>::max();
    l.ring_room = l.ring == window ? 1u : l.chunk;
    for (const auto& kv : v.kv) {
        l.ring      = std::min(l.ring, kv.ring);
        l.ring_room = std::min(l.ring_room, kv.ring > kv.window ? kv.ring - kv.window + 1u : 1u);
    }
    l.tail_room = std::max(1u, l.tail_room);
    return l;
}

// The rows of one slot's next launch from position `first` with `remaining` rows left: at most the chunk and the tail
// room, and at most the ring room once the rows reach position `ring` (rows wholly below it wrap nothing).
inline size_t piece_rows(const ChunkLimits& l, int32_t first, size_t remaining) {
    const size_t  n     = std::min<size_t>({remaining, l.chunk, l.tail_room});
    const int64_t below = int64_t(l.ring) - int64_t(first);
    const size_t  wraps = std::max<size_t>(l.ring_room, below > 0 ? size_t(below) : 0u);
    return std::max<size_t>(1u, std::min(n, wraps));
}

// Why one slot's rows `at` (launch order) may not run batched; empty when they may. Several rows are prefill chunks,
// exact only at consecutive positions in launch order; launches cuts them into pieces within ChunkLimits.
inline std::string chunk_refusal(const BatchRow* rows, const std::vector<size_t>& at) {
    for (size_t k = 1; k < at.size(); ++k) {
        if (rows[at[k]].position != rows[at[k - 1u]].position + 1) {
            return "rows at non consecutive positions (the compressor pool and the KV write pair launch rows by position)";
        }
    }
    return {};
}

// Every row on a chat slot below `slots` at a position from 0 below `positions` (the KV room); false naming the first
// that is not.
inline bool check_rows(const BatchRow* rows, size_t n, uint32_t slots, uint32_t positions, std::string& err) {
    for (size_t i = 0; i < n; ++i) {
        const BatchRow& w = rows[i];
        if (w.slot_id >= slots || w.position < 0 || uint32_t(w.position) >= positions) {
            return (err = "batched row " + std::to_string(i) + ": slot " + std::to_string(w.slot_id) + " of " +
                          std::to_string(slots) + ", position " + std::to_string(w.position) + " of " +
                          std::to_string(positions),
                    false);
        }
    }
    return true;
}

// A batched step's rows by exactness: `batched` (each slot's rows together in their order, slots in order of first
// appearance) for every slot whose rows may run batched (chunk_refusal), `serial` the rest in their order, `why` the
// first refusal.
struct BatchSplit {
    std::vector<size_t> batched, serial;
    std::string         why;
};

inline BatchSplit split_rows(const BatchRow* rows, size_t n, uint32_t slots) {
    std::vector<std::vector<size_t>> by_slot(slots);
    std::vector<uint32_t>            order;
    for (size_t i = 0; i < n; ++i) {
        if (rows[i].slot_id >= slots) continue;  // check_rows refuses these first
        if (by_slot[rows[i].slot_id].empty()) order.push_back(rows[i].slot_id);
        by_slot[rows[i].slot_id].push_back(i);
    }
    BatchSplit out;
    for (const uint32_t slot : order) {
        const std::string    why = chunk_refusal(rows, by_slot[slot]);
        std::vector<size_t>& to  = why.empty() ? out.batched : out.serial;
        to.insert(to.end(), by_slot[slot].begin(), by_slot[slot].end());
        if (!why.empty() && out.why.empty()) out.why = "slot " + std::to_string(slot) + ": " + why;
    }
    std::sort(out.serial.begin(), out.serial.end());
    return out;
}

// One launch: rows `at` (launch order) in a padded row bucket of `bucket` launch rows (1: the one row step).
struct Launch {
    std::vector<size_t> at;
    uint32_t            bucket = 0u;
    uint32_t            layers_run = 0u;  // prompt ladder: the layer the launch stops before, 0: all
};

// Whether a slot has more than `most` (at most 254) rows among rows[at]; asked every step, so nothing is allocated.
inline bool slot_has_more(const BatchRow* rows, const std::vector<size_t>& at, uint32_t most) noexcept {
    std::array<uint8_t, 256u> seen{};
    for (size_t i = 0u; i < at.size(); ++i) {
        const uint32_t slot = rows[at[i]].slot_id;
        const auto     same = [&](size_t j) { return rows[j].slot_id == slot; };
        const size_t   n    = slot < seen.size() ? ++seen[slot] : size_t(std::count_if(at.begin(), at.begin() + std::ptrdiff_t(i) + 1, same));
        if (n > most) return true;
    }
    return false;
}

// A slot's consecutive rows of one launch: batched[begin .. end).
struct Piece {
    size_t   begin = 0u, end = 0u;
    uint32_t slot  = 0u;
};

// `batched` (split_rows: each slot's rows together) cut into pieces of at most piece_rows rows, in order.
inline std::vector<Piece> pieces(const BatchRow* rows, const std::vector<size_t>& batched, const ChunkLimits& l) {
    std::vector<Piece> out;
    for (size_t k = 0; k < batched.size();) {
        const uint32_t slot = rows[batched[k]].slot_id;
        size_t         end  = k + 1u;
        while (end < batched.size() && rows[batched[end]].slot_id == slot) ++end;
        for (size_t at = k; at < end;) {
            const size_t n = piece_rows(l, rows[batched[at]].position, end - at);
            out.push_back({at, at + n, slot});
            at += n;
        }
        k = end;
    }
    return out;
}

// `batched` in launches of at most l.launch rows (the rank's largest bucket): each piece joins the first launch with
// room after its slot's previous piece (one piece a slot a launch, a slot's pieces in order); the first launch pads to
// the scheduler's `padded` (at most l.launch) when it holds its rows.
inline std::vector<Launch> launches(const BatchRow* rows, const std::vector<size_t>& batched, uint32_t padded,
                                    const ChunkLimits& l, std::span<const uint32_t> buckets) {
    const uint32_t                       cap = l.launch;
    std::vector<Launch>                  out;
    std::unordered_map<uint32_t, size_t> next;  // a slot's first launch its next piece may join
    for (const Piece& p : pieces(rows, batched, l)) {
        const auto it = next.find(p.slot);
        size_t     li = it == next.end() ? 0u : it->second;
        while (li < out.size() && out[li].at.size() + (p.end - p.begin) > cap) ++li;
        if (li == out.size()) out.emplace_back();
        std::vector<size_t>& at = out[li].at;
        at.insert(at.end(), batched.begin() + std::ptrdiff_t(p.begin), batched.begin() + std::ptrdiff_t(p.end));
        next[p.slot] = li + 1u;
    }
    for (size_t i = 0; i < out.size(); ++i) {
        out[i].bucket = bucket_for(buckets, out[i].at.size(), i == 0u ? std::min(padded, cap) : 0u, cap);
    }
    return out;
}

// Each launch row's chat slot (-1 for a padding row) or position (-1 for a padding row).
inline std::vector<int32_t> launch_slots(const BatchRow* rows, const Launch& l) {
    std::vector<int32_t> s(l.bucket, -1);
    for (size_t j = 0; j < l.at.size() && j < s.size(); ++j) s[j] = static_cast<int32_t>(rows[l.at[j]].slot_id);
    return s;
}

inline std::vector<int32_t> launch_positions(const BatchRow* rows, const Launch& l) {
    std::vector<int32_t> p(l.bucket, -1);
    for (size_t j = 0; j < l.at.size() && j < p.size(); ++j) p[j] = rows[l.at[j]].position;
    return p;
}

// Logical RoPE positions of launch `l` (`rope_position >= 0 ? rope_position : position`, `-1` for padding).
// Sets `out_differs = true` iff at least one real row has `rope_position >= 0 && rope_position != position`.
inline std::vector<int32_t> launch_rope_positions(const BatchRow* rows, const Launch& l, bool& out_differs) {
    out_differs = false;
    std::vector<int32_t> p(l.bucket, -1);
    for (size_t j = 0; j < l.at.size() && j < p.size(); ++j) {
        const BatchRow& w  = rows[l.at[j]];
        const int32_t   rp = (w.rope_position >= 0) ? w.rope_position : w.position;
        p[j]               = rp;
        if (rp != w.position) out_differs = true;
    }
    return p;
}

// The rows of the largest launch a rank planned for `max_rows` decode rows runs: a prefill chunk of `chunk` rows fills
// a launch of its own, so the larger of the two.
inline uint32_t launch_rows_max(uint32_t max_rows, uint32_t chunk) {
    return std::max({max_rows, chunk, 1u});
}

// The copies of a {width, rows} list the host makes: {first entry, entries} of each launch row's first `host_len`
// entries (the card's top-k writes the rest), or the whole list in one copy when the host gives every entry.
inline std::vector<std::pair<size_t, size_t>> list_copies(size_t width, size_t rows, size_t host_len) {
    if (host_len >= width) return {{0u, width * rows}};
    std::vector<std::pair<size_t, size_t>> out;
    for (size_t j = 0; j < rows; ++j) out.emplace_back(j * width, host_len);
    return out;
}

// Launch `i` of `count` as the error of a failing step names it: "launch 3 of 128 (16 rows in the 16 row bucket)".
inline std::string launch_label(const Launch& l, size_t i, size_t count) {
    return "launch " + std::to_string(i + 1u) + " of " + std::to_string(count) + " (" + std::to_string(l.at.size()) +
           " rows in the " + std::to_string(l.bucket) + " row bucket)";
}

}  // namespace banz::core::session
