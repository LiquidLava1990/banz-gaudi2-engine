// SPDX-License-Identifier: Apache-2.0
#pragma once
// Second holder of the busiest experts: a fixed copy list read at start, and each step's choice of which of an
// expert's two holders runs it WHOLE. No model names; the owner of expert e on `cards` cards is e % cards (the stride
// placement of the expert loops).
//
// File (text): '#' starts a comment; first line "holders <layers> <experts> <cards>"; then "<layer> <expert> <extra>"
// lines, extra = the second card holding a Q4 copy. Lines of a layer keep their file order: that is the order in
// which the step's choice places them. Read only when its sha256 equals the digest given with it (no online guess).
//
// Choice of one layer (choose_holders), a pure function of the list and the routes, so every card gets the same
// result with no message: planned[c] = what card c runs that is not copied (present experts, or their rows for
// prompt pieces); then each present copied expert, in list order, goes whole to the holder (owner or extra) with less
// planned, ties to the owner, and adds itself there. A copied expert with no row is run by nobody.
// In paired mode start from the owners and minimize the peak over the eligible copies.

#include "banz/core/sha256.hpp"

#include <array>
#include <cstdint>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace banz::core::experts {

inline constexpr uint32_t kHolderMostCards = 8u;
inline constexpr uint32_t kHolderMostPerLayer = 16u;
inline constexpr uint32_t kHolderWholeList = 0xFFFFFFFFu;  // a depth: every copy of a layer takes part

struct HolderEntry {
    uint32_t layer  = 0u;
    uint32_t expert = 0u;
    uint32_t extra  = 0u;  // the second card that holds a copy
};

struct HolderList {
    uint32_t layers = 0u, experts = 0u, cards = 0u;
    std::vector<HolderEntry> entries;      // grouped by layer, file order inside a layer
    std::vector<uint32_t>    layer_begin;  // [layers + 1] offsets into entries
    std::vector<int32_t>     index_of;     // [layers * experts]: entry index, -1 when not copied
    std::vector<uint16_t>    slots;        // [layers * cards]: copies held as extra
    std::string              digest;       // sha256 of the file bytes, lower case hex

    int32_t copied_index(uint32_t layer, uint32_t expert) const noexcept {
        if (layer >= layers || expert >= experts) return -1;
        return index_of[size_t(layer) * experts + expert];
    }
    uint32_t slots_on(uint32_t layer, uint32_t card) const noexcept {
        return (layer < layers && card < cards) ? slots[size_t(layer) * cards + card] : 0u;
    }
    uint32_t most_slots() const noexcept {
        uint32_t most = 0u;
        for (uint16_t s : slots) most = s > most ? s : most;
        return most;
    }
};

enum class HolderLoad : uint8_t { kExperts, kRows, kPairedExperts };  // writing steps by experts present, prompt pieces by rows

struct HolderStep {
    std::vector<uint32_t> rows_of;  // [experts] rows routed to each expert this step
    std::vector<uint32_t> seen;     // [experts] the first `n_seen`: the experts with a row, each once
    std::vector<int8_t>   choice;   // [entries of the layer]: card that runs it, -1 when it has no row
    std::array<uint64_t, kHolderMostCards> planned{};
    uint32_t n_seen      = 0u;
    uint32_t layer       = 0u;
    uint32_t present     = 0u;  // copied experts of the layer with a row
    uint32_t moved       = 0u;  // of them, run off their owner
    uint64_t most_before = 0u;  // planned work of the busiest card with every expert on its owner
    uint64_t most_after  = 0u;  // the same after the choice
};

namespace holder_detail {

inline bool fail(std::string* err, const std::string& why) {
    if (err != nullptr) *err = "holder list: " + why;
    return false;
}

inline bool read_header(std::istringstream& in, HolderList& out, std::string* err) {
    std::string line, word;
    while (std::getline(in, line)) {
        const size_t hash = line.find('#');
        std::istringstream ls(line.substr(0, hash));
        if (!(ls >> word)) continue;
        if (word != "holders" || !(ls >> out.layers >> out.experts >> out.cards))
            return fail(err, "first line must be 'holders <layers> <experts> <cards>', got '" + line + "'");
        const uint32_t c = out.cards;
        if (out.layers == 0u || out.experts == 0u || !(c == 1u || c == 2u || c == 4u || c == 8u))
            return fail(err, "layers and experts above 0, cards 1, 2, 4 or 8, got '" + line + "'");
        return true;
    }
    return fail(err, "no 'holders' line");
}

inline bool check_entry(const HolderList& hl, const HolderEntry& e, uint32_t slot_cap, std::string* err) {
    const std::string at = std::to_string(e.layer) + " " + std::to_string(e.expert) + " " + std::to_string(e.extra);
    if (hl.cards == 1u) return fail(err, "1 card holds every expert once: no entry allowed ('" + at + "')");
    if (e.layer >= hl.layers || e.expert >= hl.experts) return fail(err, "layer or expert past the list: " + at);
    if (e.extra >= hl.cards || e.extra == e.expert % hl.cards)
        return fail(err, "extra card must be another card than the owner " + std::to_string(e.expert % hl.cards) +
                             ": " + at);
    if (hl.index_of[size_t(e.layer) * hl.experts + e.expert] >= 0) return fail(err, "expert listed twice: " + at);
    if (hl.slots[size_t(e.layer) * hl.cards + e.extra] >= slot_cap)
        return fail(err, "more than " + std::to_string(slot_cap) + " copies on card " + std::to_string(e.extra) +
                             " in layer " + std::to_string(e.layer));
    return true;
}

}  // namespace holder_detail

// A list of `from`'s shape and digest with these entries, grouped by layer: its offsets, index and slot counts made anew.
inline HolderList holder_list_of(const HolderList& from, std::vector<HolderEntry> entries) {
    HolderList out;
    out.layers  = from.layers;
    out.experts = from.experts;
    out.cards   = from.cards;
    out.digest  = from.digest;
    out.entries = std::move(entries);
    out.index_of.assign(size_t(out.layers) * out.experts, -1);
    out.slots.assign(size_t(out.layers) * out.cards, 0u);
    out.layer_begin.assign(size_t(out.layers) + 1u, 0u);
    for (size_t i = 0u; i < out.entries.size(); ++i) {
        const HolderEntry& e = out.entries[i];
        out.index_of[size_t(e.layer) * out.experts + e.expert] = static_cast<int32_t>(i);
        ++out.slots[size_t(e.layer) * out.cards + e.extra];
        ++out.layer_begin[e.layer + 1u];
    }
    for (uint32_t l = 0u; l < out.layers; ++l) out.layer_begin[l + 1u] += out.layer_begin[l];
    return out;
}

// Reads the list; false with the reason when the digest differs, a line is wrong, or a card and layer would hold
// more than slot_cap copies.
inline bool parse_holder_list(std::string_view text, std::string_view want_digest, uint32_t slot_cap, HolderList& out,
                              std::string* err) {
    out = HolderList{};
    banz::core::Sha256 h;
    h.update(text.data(), text.size());
    out.digest = h.hex();
    if (out.digest != want_digest) return holder_detail::fail(err, "digest " + out.digest + " is not the one given");
    std::istringstream in{std::string(text)};
    if (!holder_detail::read_header(in, out, err)) return false;
    out.index_of.assign(size_t(out.layers) * out.experts, -1);
    out.slots.assign(size_t(out.layers) * out.cards, 0u);
    std::vector<std::vector<HolderEntry>> by_layer(out.layers);
    std::string line;
    while (std::getline(in, line)) {
        std::istringstream ls(line.substr(0, line.find('#')));
        HolderEntry e;
        std::string extra_word;
        if (!(ls >> e.layer)) continue;
        if (!(ls >> e.expert >> e.extra) || (ls >> extra_word))
            return holder_detail::fail(err, "line must be '<layer> <expert> <extra>': '" + line + "'");
        if (!holder_detail::check_entry(out, e, slot_cap, err)) return false;
        out.index_of[size_t(e.layer) * out.experts + e.expert] = 0;  // marked; real index set below
        ++out.slots[size_t(e.layer) * out.cards + e.extra];
        by_layer[e.layer].push_back(e);
    }
    std::vector<HolderEntry> entries;
    for (const auto& layer : by_layer) entries.insert(entries.end(), layer.begin(), layer.end());
    out = holder_list_of(out, std::move(entries));
    return true;
}

// A layer's step in three parts (choose_holders runs all three): begin clears it, add_rows counts the rows of one
// stretch of routes (negative ids are padding; a prompt piece cut in chunks adds each chunk), decide places every
// present copied expert whole. Returns how many copied experts run off their owner.
inline void holder_begin(const HolderList& hl, uint32_t layer, HolderStep& st) {
    st.layer = layer;
    if (st.rows_of.size() == hl.experts) {
        for (uint32_t i = 0u; i < st.n_seen; ++i) st.rows_of[st.seen[i]] = 0u;
    } else {
        st.rows_of.assign(hl.experts, 0u);
        st.seen.assign(size_t(hl.experts) + 1u, 0u);  // one more: the loop writes before it counts
    }
    st.n_seen = 0u;
    st.planned.fill(0u);
    st.choice.clear();
    st.present = st.moved = 0u;
    st.most_before = st.most_after = 0u;
}

inline void holder_add_rows(const HolderList& hl, const int32_t* ids, uint32_t rows, uint32_t top_k, HolderStep& st) {
    if (ids == nullptr || st.rows_of.size() != hl.experts) return;
    uint32_t n_seen = st.n_seen;
    for (size_t i = 0, n = size_t(rows) * top_k; i < n; ++i) {
        const uint32_t e = static_cast<uint32_t>(ids[i]);  // padding ids are negative: past every expert
        if (e >= hl.experts) continue;
        st.seen[n_seen] = e;  // kept only when new: no branch on what the routes pick
        n_seen += st.rows_of[e]++ == 0u ? 1u : 0u;
    }
    st.n_seen = n_seen;
}

namespace holder_detail {

inline uint64_t most_of(const std::array<uint64_t, kHolderMostCards>& planned, uint32_t cards) noexcept {
    uint64_t most = 0u;
    for (uint32_t c = 0u; c < cards && c < kHolderMostCards; ++c) most = planned[c] > most ? planned[c] : most;
    return most;
}

// A pair costs 2 * 6.97 us. A lone last expert costs 8.58 us instead.
// Integer nanoseconds make the ordering independent of floating point settings.
inline constexpr uint64_t paired_service_ns(uint64_t n) noexcept {
    return (n / 2u) * 13940u + (n % 2u) * 8580u;
}

using HolderLoads = std::array<uint64_t, kHolderMostCards>;
using HolderChoices = std::array<int8_t, kHolderMostPerLayer>;

// Each active copy is an edge from its current card to its other legal card.
// Search from ALL peak cards. Reversing a path frees one peak slot without
// changing any intermediate load. A reverse edge can undo an earlier move.
inline bool relieve_peak(const HolderList& hl, uint32_t from, uint32_t count, uint64_t peak,
                         HolderLoads& loads, HolderChoices& choice) noexcept {
    std::array<uint32_t, kHolderMostCards> queue{}, parent{}, edge{};
    parent.fill(kHolderMostCards);
    uint32_t head = 0u, tail = 0u;
    for (uint32_t c = 0u; c < hl.cards; ++c) {
        if (loads[c] == peak) {
            parent[c] = c;
            queue[tail++] = c;
        }
    }
    while (head < tail) {
        const uint32_t end = tail;
        uint32_t best = kHolderMostCards;
        for (; head < end; ++head) {
            const uint32_t src = queue[head];
            std::array<uint32_t, kHolderMostCards> next;
            next.fill(count);
            for (uint32_t i = 0u; i < count; ++i) {
                if (choice[i] != static_cast<int8_t>(src)) continue;
                const auto& e = hl.entries[from + i];
                const uint32_t dst = src == e.extra ? e.expert % hl.cards : e.extra;
                if (parent[dst] != kHolderMostCards) continue;
                if (next[dst] == count || e.expert < hl.entries[from + next[dst]].expert) next[dst] = i;
            }
            for (uint32_t dst = 0u; dst < hl.cards; ++dst) {
                if (next[dst] == count) continue;
                parent[dst] = src;
                edge[dst] = next[dst];
                if (loads[dst] + 1u == peak) {
                    queue[tail++] = dst;
                    continue;
                }
                // Among equally short paths prefer completing a pair, then
                // the lighter destination, then lower rank. Sources are in BFS order.
                const auto marginal = [&](uint32_t c) {
                    return paired_service_ns(loads[c] + 1u) - paired_service_ns(loads[c]);
                };
                if (best == kHolderMostCards || marginal(dst) < marginal(best) ||
                    (marginal(dst) == marginal(best) &&
                     (loads[dst] < loads[best] || (loads[dst] == loads[best] && dst < best)))) best = dst;
            }
        }
        if (best == kHolderMostCards) continue;
        ++loads[best];
        while (parent[best] != best) {
            choice[edge[best]] = static_cast<int8_t>(best);
            best = parent[best];
        }
        --loads[best];
        return true;
    }
    return false;
}

// Paired service is strictly increasing, so lowering the maximum count
// minimizes peak service. If no path reaches spare capacity, the reachable
// ranks cannot shed any more load. Only commit a complete drop in the peak.
inline uint32_t balance_holders(const HolderList& hl, uint32_t from, uint32_t count, HolderStep& st) {
    st.most_after = st.most_before;
    if (count == 0u || count > kHolderMostPerLayer) return 0u;
    HolderChoices choice{};
    for (uint32_t i = 0u; i < count; ++i) {
        const auto& e = hl.entries[from + i];
        if (e.layer != st.layer || e.expert >= hl.experts || e.extra >= hl.cards ||
            e.extra == e.expert % hl.cards || hl.copied_index(st.layer, e.expert) != static_cast<int32_t>(from + i))
            return 0u;
        choice[i] = st.rows_of[e.expert] ? static_cast<int8_t>(e.expert % hl.cards) : -1;
    }
    st.choice.assign(choice.begin(), choice.begin() + count);
    for (int8_t c : st.choice) st.present += c >= 0;
    auto loads = st.planned;
    while (st.most_after > 0u && (st.most_after - 1u) * hl.cards >= st.n_seen) {
        const uint64_t peak = st.most_after;
        while (most_of(loads, hl.cards) == peak) {
            if (!relieve_peak(hl, from, count, peak, loads, choice)) return st.moved;
        }
        st.planned = loads;
        st.most_after = most_of(loads, hl.cards);
        st.moved = 0u;
        for (uint32_t i = 0u; i < count; ++i) {
            st.choice[i] = choice[i];
            st.moved += choice[i] == static_cast<int8_t>(hl.entries[from + i].extra);
        }
    }
    return st.moved;
}

}  // namespace holder_detail

// `depth`: only the first copies of the layer take part, the others run on their owners.
inline uint32_t holder_decide(const HolderList& hl, HolderLoad load, HolderStep& st, uint32_t depth = kHolderWholeList) {
    const uint32_t layer = st.layer;
    if (layer >= hl.layers || hl.cards < 2u || st.rows_of.size() != hl.experts) return 0u;
    auto cost = [&](uint32_t e) -> uint64_t { return load == HolderLoad::kRows ? st.rows_of[e] : 1u; };
    const uint32_t mask = hl.cards - 1u;  // 2, 4 or 8 cards
    const uint32_t from = hl.layer_begin[layer], all = hl.layer_begin[layer + 1u];
    const uint32_t to   = all - from > depth ? from + depth : all;
    for (uint32_t i = 0u; i < st.n_seen; ++i) st.planned[st.seen[i] & mask] += cost(st.seen[i]);
    st.most_before = holder_detail::most_of(st.planned, hl.cards);
    if (load == HolderLoad::kPairedExperts && (hl.cards == 4u || hl.cards == 8u))
        return holder_detail::balance_holders(hl, from, to - from, st);
    for (uint32_t i = from; i < to; ++i) {
        const uint32_t e = hl.entries[i].expert;
        if (st.rows_of[e] != 0u) st.planned[e & mask] -= cost(e);
    }
    for (uint32_t i = from; i < to; ++i) {
        const HolderEntry& en = hl.entries[i];
        if (st.rows_of[en.expert] == 0u) {
            st.choice.push_back(-1);
            continue;
        }
        const uint32_t owner = en.expert & mask;
        const uint32_t card  = st.planned[en.extra] < st.planned[owner] ? en.extra : owner;
        st.planned[card] += cost(en.expert);
        st.choice.push_back(static_cast<int8_t>(card));
        ++st.present;
        st.moved += card != owner ? 1u : 0u;
    }
    st.most_after  = holder_detail::most_of(st.planned, hl.cards);
    return st.moved;
}

// The step's choice for one layer: rows per expert from the routes, then the whole expert holder of every copied
// expert of the layer. Returns how many copied experts run off their owner.
inline uint32_t choose_holders(const HolderList& hl, uint32_t layer, const int32_t* ids, uint32_t rows,
                               uint32_t top_k, HolderLoad load, HolderStep& st, uint32_t depth = kHolderWholeList) {
    holder_begin(hl, layer, st);
    if (layer >= hl.layers || hl.cards < 2u || ids == nullptr) return 0u;
    holder_add_rows(hl, ids, rows, top_k, st);
    return holder_decide(hl, load, st, depth);
}

// Card that runs expert e this step (its owner unless copied and chosen elsewhere); call after choose_holders.
inline uint32_t card_of(const HolderList& hl, uint32_t layer, uint32_t expert, const HolderStep& st) noexcept {
    const int32_t idx = hl.copied_index(layer, expert);
    const uint32_t owner = hl.cards != 0u ? expert % hl.cards : 0u;
    if (idx < 0 || layer != st.layer) return owner;
    const size_t at = static_cast<size_t>(idx) - hl.layer_begin[layer];
    return (at < st.choice.size() && st.choice[at] >= 0) ? static_cast<uint32_t>(st.choice[at]) : owner;
}

}  // namespace banz::core::experts
