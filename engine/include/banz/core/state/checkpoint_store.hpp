// SPDX-License-Identifier: Apache-2.0
// Saved chat states in host memory (chat_state.hpp), each with the tokens it was taken after. A new chat starts from the
// longest one that lies inside its prompt while the keys of those tokens still stand on the card: `live` says that, by
// the seat and the epoch the state was saved with (a seat's epoch changes when its keys are written over). An entry may
// carry the ring of a drafter that keeps rows of its own. The entry used longest ago goes first (stops::pick_oldest).
#pragma once

#include "banz/core/prefix_stops.hpp"
#include "banz/core/sampling/host_row.hpp"
#include "banz/core/state/chat_state.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace banz::core::state {

inline constexpr size_t   kMostCheckpoints       = 64u;
inline constexpr uint64_t kRunnerCheckpointIdTag = 1ULL << 63;  // ids the runner makes; a server's never have it

// A chat with a drafter ring starts from a state that has one, unless a state without is longer by at least this many
// tokens: then it keeps the long beginning and writes without the ring.
inline constexpr uint32_t kRingYieldMinGain = 4096u;
inline constexpr uint32_t kRingYieldNever   = 0xFFFFFFFFu;
inline constexpr bool ring_yields(uint32_t len_without, uint32_t len_with, uint32_t min_gain = kRingYieldMinGain) noexcept {
    return len_without > len_with && len_without - len_with >= min_gain;
}

struct TokenHash {
    uint64_t lo = 0u, hi = 0u;
    bool     operator==(const TokenHash&) const = default;
};
inline TokenHash token_hash(std::span<const int32_t> ids) noexcept {
    TokenHash h{14695981039346656037ULL ^ uint64_t(ids.size()), 0x9E3779B97F4A7C15ULL ^ (uint64_t(ids.size()) * 0xBF58476D1CE4E5B9ULL)};
    for (size_t i = 0u; i < ids.size(); ++i) {
        const uint64_t v = uint32_t(ids[i]);
        h.lo             = (h.lo ^ v) * 1099511628211ULL;
        h.hi             = rows::splitmix64_hash(h.hi ^ (v + (uint64_t(i) << 32)));
    }
    return h;
}

// A drafter's own rows of the chat.
struct DrafterRing {
    bool                 held   = false;
    uint32_t             pos    = 0u;
    uint32_t             blocks = 0u;
    std::vector<uint8_t> k, v;
};

struct Checkpoint {
    TokenHash             hash;
    uint64_t              epoch   = 0u;
    uint32_t              seat    = 0u;  // whose keys the state belongs to
    uint32_t              seq_len = 0u;
    std::vector<int32_t>  tokens;
    std::vector<uint64_t> shape;       // StateLayout::shape of the runner that saved it
    KeptParts             parts;
    std::vector<int64_t>  last_ids;    // raw tokens a layer looks back to by id
    std::vector<uint8_t>  index_tail;  // raw keys of a key index's unfinished group (empty: none)
    std::string           checkpoint_id;
    bool                  server_supplied_id = false;
    DrafterRing           ring;
    bool                  has_draft_kv  = false;  // a draft layer's keys, `draft_kv_len` rows
    uint32_t              draft_kv_len  = 0u;
    uint64_t              last_use_tick = 0u;

    bool whole() const noexcept {
        return seq_len > 0u && tokens.size() == size_t(seq_len) && !shape.empty() &&
               std::equal(shape.begin(), shape.end(), parts.begin(), parts.end(),
                          [](uint64_t want, const auto& p) { return want > 0u && p.size() == want; }) &&
               (!ring.held || ring.k.size() == ring.v.size());
    }
    size_t bytes() const noexcept {
        size_t n = tokens.size() * sizeof(int32_t) + last_ids.size() * sizeof(int64_t) + index_tail.size() +
                   ring.k.size() + ring.v.size();
        for (const auto& p : parts) n += p.size();
        return n;
    }
    // The keys the state belongs to still stand: the seat's epoch is the one it was saved with, and it holds the tokens.
    bool held_by(uint64_t now, std::span<const int32_t> held) const noexcept {
        return epoch == now && held.size() >= tokens.size() &&
               std::memcmp(held.data(), tokens.data(), tokens.size() * sizeof(int32_t)) == 0;
    }
    bool has_ring(uint32_t blocks) const noexcept { return ring.held && (blocks == 0u || ring.blocks == blocks); }
};

// What a prompt looks for: a state of its shape inside it that leaves at least one token to read.
struct Ask {
    std::span<const int32_t>  ids;
    std::span<const uint64_t> shape;
    size_t                    min_len     = 1u;
    std::string_view          hint        = {};     // of two as long, the one of this id
    bool                      ring        = false;  // only one with a drafter ring of `ring_blocks` blocks (0: any)
    uint32_t                  ring_blocks = 0u;
    int64_t                   not_seat    = -1;     // none saved on this seat
};

class CheckpointStore {
public:
    explicit CheckpointStore(size_t max_slots = 16u, size_t max_bytes = 2048ULL << 20) noexcept
        : max_slots_(max_slots), max_bytes_(max_bytes) {}

    void set_limits(size_t max_slots, size_t max_bytes) noexcept {
        max_slots_ = std::min(max_slots, kMostCheckpoints);
        max_bytes_ = max_bytes;
    }
    void configure_from_env() noexcept {
        const char* slots = set_env("BANZ_PREFIX_CACHE_SLOTS");
        const char* mib   = set_env("BANZ_PREFIX_CACHE_MAX_MIB");
        if (mib == nullptr) mib = set_env("BANZ_PREFIX_CACHE_MIB");
        set_limits(slots != nullptr ? size_t(std::strtoul(slots, nullptr, 10)) : max_slots_,
                   mib != nullptr ? size_t(std::strtoul(mib, nullptr, 10)) << 20 : max_bytes_);
    }

    // Keeps a whole state; false: nothing kept. One of the same id, or of the same tokens on the same epoch, goes.
    bool save(Checkpoint c) {
        if (max_slots_ == 0u || max_bytes_ == 0u || !c.whole()) return false;
        const size_t need = c.bytes();
        if (need > max_bytes_ || !replace_id(c)) return false;
        c.hash = token_hash(c.tokens);
        drop_first([&](const Checkpoint& e) { return e.epoch == c.epoch && e.hash == c.hash && e.tokens == c.tokens; });
        while (!entries_.empty() && (entries_.size() >= max_slots_ || total_bytes_ + need > max_bytes_)) {
            drop(stops::pick_oldest(entries_));
            ++evictions_;
        }
        c.last_use_tick = ++tick_;
        total_bytes_ += need;
        entries_.push_back(std::move(c));
        return true;
    }

    // The longest state for `ask` that live(checkpoint) still allows; nullptr: none. Counts it as used.
    template <class Live>
    const Checkpoint* find(const Ask& ask, Live&& live) {
        const size_t i = longest(ask, live);
        ++(i == entries_.size() ? misses_ : hits_);
        if (i == entries_.size()) return nullptr;
        entries_[i].last_use_tick = ++tick_;
        return &entries_[i];
    }
    // The same without counting (planning a seat).
    template <class Live>
    const Checkpoint* peek(const Ask& ask, Live&& live) const {
        const size_t i = longest(ask, live);
        return i == entries_.size() ? nullptr : &entries_[i];
    }

    // The idle seat (bit s of `idle`, below `seats`) whose live state holds the longest beginning of the prompt, -1 for
    // none; of equals the hinted one, then the lowest seat. ask.ring: a state with a ring first, by ring_yields.
    template <class Live>
    int32_t pick_seat(Ask ask, uint64_t idle, uint32_t seats, Live&& live, uint32_t yield_gain = kRingYieldNever) const {
        const bool prefer_ring = std::exchange(ask.ring, false);
        const Pick any         = best_seat(ask, idle, seats, live);
        if (!prefer_ring) return any.seat;
        ask.ring        = true;
        const Pick ring = best_seat(ask, idle, seats, live);
        return ring.seat < 0 || ring_yields(any.len, ring.len, yield_gain) ? any.seat : ring.seat;
    }

    // A state of exactly these tokens is kept for `epoch` (with a ring of `ring_blocks` blocks, 0: with or without).
    bool holds(std::span<const int32_t> ids, std::span<const uint64_t> shape, uint64_t epoch, uint32_t ring_blocks) const {
        if (ids.empty() || entries_.empty()) return false;
        const TokenHash h = token_hash(ids);
        return std::ranges::any_of(entries_, [&](const Checkpoint& e) {
            return e.epoch == epoch && e.hash == h && std::ranges::equal(e.shape, shape) &&
                   (ring_blocks == 0u || e.has_ring(ring_blocks)) && std::ranges::equal(e.tokens, ids);
        });
    }

    // Drops what `id` names; how many. No name drops nothing.
    size_t evict_by_id(std::string_view id) {
        if (id.empty()) return 0u;
        size_t n = 0u;
        while (drop_first([&](const Checkpoint& e) { return e.checkpoint_id == id; })) ++n;
        evictions_ += n;
        return n;
    }

    // The id of a new state: the asked one (0 when it carries the runner's tag), else a free one with the tag.
    uint64_t alloc_checkpoint_id(uint64_t asked) noexcept {
        if (asked != 0u) return (asked & kRunnerCheckpointIdTag) != 0u ? 0u : asked;
        for (size_t tries = 0u; tries <= entries_.size() + 1u; ++tries) {
            const uint64_t id = kRunnerCheckpointIdTag | next_;
            next_             = next_ + 1u >= kRunnerCheckpointIdTag ? 1u : next_ + 1u;
            const std::string name = std::to_string(id);
            if (std::ranges::none_of(entries_, [&](const Checkpoint& e) { return e.checkpoint_id == name; })) return id;
        }
        return 0u;
    }

    void clear() noexcept {
        entries_.clear();
        total_bytes_ = 0u;
    }
    size_t   size() const noexcept { return entries_.size(); }
    size_t   max_slots() const noexcept { return max_slots_; }
    size_t   max_bytes() const noexcept { return max_bytes_; }
    size_t   total_bytes() const noexcept { return total_bytes_; }
    uint64_t hits() const noexcept { return hits_; }
    uint64_t misses() const noexcept { return misses_; }
    uint64_t evictions() const noexcept { return evictions_; }

private:
    struct Pick {
        int32_t  seat = -1;
        uint32_t len  = 0u;
    };

    static const char* set_env(const char* name) noexcept {
        const char* v = std::getenv(name);
        return v != nullptr && v[0] != '\0' ? v : nullptr;
    }
    static bool begins_with(std::span<const int32_t> ids, const Checkpoint& e) noexcept {
        return std::memcmp(e.tokens.data(), ids.data(), size_t(e.seq_len) * sizeof(int32_t)) == 0;
    }
    static bool wanted(const Checkpoint& e, const Ask& ask) noexcept {
        return e.seq_len >= ask.min_len && size_t(e.seq_len) < ask.ids.size() && int64_t(e.seat) != ask.not_seat &&
               (!ask.ring || e.has_ring(ask.ring_blocks)) && std::ranges::equal(e.shape, ask.shape);
    }
    static bool hinted(const Checkpoint& e, const Ask& ask) noexcept {
        return !ask.hint.empty() && e.checkpoint_id == ask.hint;
    }

    void drop(size_t i) {
        total_bytes_ -= entries_[i].bytes();
        entries_.erase(entries_.begin() + std::ptrdiff_t(i));
    }
    template <class Same>
    bool drop_first(Same&& same) {
        const auto it = std::find_if(entries_.begin(), entries_.end(), same);
        if (it == entries_.end()) return false;
        drop(size_t(it - entries_.begin()));
        return true;
    }
    // An entry of the same id goes; false when it is the other side's id (a server's never takes over the runner's).
    bool replace_id(const Checkpoint& c) {
        if (c.checkpoint_id.empty()) return true;
        const auto named = [&](const Checkpoint& e) { return e.checkpoint_id == c.checkpoint_id; };
        const auto it    = std::find_if(entries_.begin(), entries_.end(), named);
        if (it != entries_.end() && it->server_supplied_id != c.server_supplied_id) return false;
        drop_first(named);
        return true;
    }

    template <class Live>
    size_t longest(const Ask& ask, Live& live) const {
        size_t   best = entries_.size();
        uint32_t len  = 0u;
        for (size_t i = 0u; i < entries_.size(); ++i) {
            const Checkpoint& e = entries_[i];
            if (e.seq_len < len || (e.seq_len == len && !hinted(e, ask)) || !wanted(e, ask)) continue;
            if (!begins_with(ask.ids, e) || !live(e)) continue;
            best = i;
            len  = e.seq_len;
        }
        return best;
    }

    static bool beats(const Checkpoint& e, bool hint, const Pick& best, bool best_hint) noexcept {
        if (best.seat < 0) return true;
        if (e.seq_len != best.len) return e.seq_len > best.len;
        return hint != best_hint ? hint : int32_t(e.seat) < best.seat;
    }
    template <class Live>
    Pick best_seat(const Ask& ask, uint64_t idle, uint32_t seats, Live& live) const {
        Pick best;
        bool best_hint = false;
        for (const Checkpoint& e : entries_) {
            if (e.seat >= seats || e.seat >= 64u || ((idle >> e.seat) & 1u) == 0u || !wanted(e, ask)) continue;
            const bool hint = hinted(e, ask);
            if (!beats(e, hint, best, best_hint) || !begins_with(ask.ids, e) || !live(e)) continue;
            best      = {int32_t(e.seat), e.seq_len};
            best_hint = hint;
        }
        return best;
    }

    size_t                  max_slots_, max_bytes_;
    size_t                  total_bytes_ = 0u;
    uint64_t                tick_ = 0u, next_ = 1u, hits_ = 0u, misses_ = 0u, evictions_ = 0u;
    std::vector<Checkpoint> entries_;
};

}  // namespace banz::core::state
