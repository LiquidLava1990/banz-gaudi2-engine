// SPDX-License-Identifier: Apache-2.0
#pragma once
// Second holder hook (banz/core/experts/holder_plan.hpp is the list and the choice): the copy list from the switch,
// the local slot each card runs an expert in, a layer's routing of (row, pick) pairs to their one card, and the
// counter behind the proof lines. No model names.
//
// BANZ_CORE_HOLDER_LIST=<file> turns it on; unset or empty is off and nothing here runs. BANZ_CORE_HOLDER_DIGEST
// carries the file's sha256; the file is refused (the start stops with the reason) when the digest is missing or
// differs, a line is wrong, its header's layers, experts or cards differ from the model's, a layer copies more than
// 16 experts or a card and layer holds more than 5 copies. On 1 card there is nothing to do: off with a reason line.
//
// Slots: the owner runs expert e in its own slot e / cards; the extra card runs its copy in slot n_local + k, k = the
// copy's place among that card's copies of the layer in list order (packed by layer and card, no fixed count).
//
// BANZ_CORE_HOLDER_ROUTE=0 leaves the copies in memory and runs every expert on its owner; unset or 1 routes by the list.
// A number N of 2 to 16 routes by the first N copies of every layer, the others stay on their owners.
// It may take turns inside one start (BANZ_CORE_AB="BANZ_CORE_HOLDER_ROUTE=0,1"): every card reads the same side in a step.

#include "banz/core/ab_switch.hpp"
#include "banz/core/experts/holder_plan.hpp"
#include "banz/core/experts/hot_budget.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace banz::core::experts {

inline constexpr const char* kHolderListEnv      = "BANZ_CORE_HOLDER_LIST";
inline constexpr const char* kHolderDigestEnv    = "BANZ_CORE_HOLDER_DIGEST";
inline constexpr uint32_t    kHolderSlotCap      = 5u;   // copies a card and layer (16 a layer on 4 cards: at most 5)
inline constexpr uint32_t    kHolderRowsLoad     = 256u;  // prompt pieces weigh rows; writing steps (24 chats: 144
                                                              // rows) weigh experts present, as the ec2 price does
inline constexpr uint64_t    kHolderLineEvery    = 64u;  // steps between counter lines
inline constexpr uint64_t    kHolderReadEvery    = 256u;  // steps between readings of the free card memory
inline constexpr uint32_t    kHolderNoSlot       = 0xFFFFFFFFu;

inline constexpr const char* kHolderRouteEnv = "BANZ_CORE_HOLDER_ROUTE";

// The switch as a depth: 0 no copy takes part, 1 the whole list, else the first copies of a layer.
inline bool parse_route_depth(const std::string& text, uint32_t& depth) {
    uint32_t n = 0u;
    if (!ab::parse_u32(text, n) || n > kHolderMostPerLayer) return false;
    return (depth = n == 1u ? kHolderWholeList : n), true;
}
inline ab::Live<uint32_t> g_holder_route_turns{kHolderRouteEnv, parse_route_depth};

// How many copies of a layer take part in this step; 0: every expert on its owner. A value it does not know is the whole list.
inline uint32_t holder_route_depth() noexcept {
    static const uint32_t own = [] {
        const char* v     = std::getenv(kHolderRouteEnv);
        uint32_t    depth = kHolderWholeList;
        return v != nullptr && parse_route_depth(v, depth) ? depth : kHolderWholeList;
    }();
    return g_holder_route_turns.pick(own);
}

// Startup opt-in. Keep the existing per-step route depth as the master override.
inline constexpr const char* kHolderSkewBalanceEnv = "BANZ_CORE_EP4_SKEW_BALANCE";
inline bool holder_skew_balance() noexcept {
    static const bool enabled = [] {
        const char* v = std::getenv(kHolderSkewBalanceEnv);
        return v != nullptr && std::strcmp(v, "1") == 0;
    }();
    return enabled;
}

struct HolderTable {
    HolderList            list;
    std::vector<uint16_t> extra_slot;  // [entries]: the copy's local slot on its extra card
    uint32_t              n_local = 0u;

    uint32_t most_per_layer() const noexcept {
        uint32_t most = 0u;
        for (uint32_t l = 0u; l < list.layers; ++l) {
            const uint32_t n = list.layer_begin[l + 1u] - list.layer_begin[l];
            most = n > most ? n : most;
        }
        return most;
    }
    uint32_t copies_on(uint32_t card) const noexcept {
        uint32_t n = 0u;
        for (uint32_t l = 0u; l < list.layers; ++l) n += list.slots_on(l, card);
        return n;
    }
    uint32_t most_copies_a_card() const noexcept {
        uint32_t most = 0u;
        for (uint32_t c = 0u; c < list.cards; ++c) most = copies_on(c) > most ? copies_on(c) : most;
        return most;
    }
};

// Check the common installed copy operations once, never a rank-local cache.
// Missing or stale bindings must not cause only one card to change its choice.
template <class Plan>
inline bool holder_bindings_ready(const HolderTable& t, const Plan& plan) noexcept {
    const auto& hl = t.list;
    if (!plan.active || (hl.cards != 4u && hl.cards != 8u) || !plan.geom.valid() ||
        plan.geom.world != hl.cards || plan.geom.num_layers != hl.layers ||
        plan.layer_rank_reps.size() != size_t(hl.layers) * hl.cards ||
        plan.geom.num_experts != hl.experts || plan.geom.n_local != t.n_local ||
        plan.copies.size() != hl.entries.size() || t.extra_slot.size() != hl.entries.size()) return false;
    std::array<uint32_t, kHolderMostCards> ordinal{};
    for (size_t i = 0u; i < hl.entries.size(); ++i) {
        const auto& e = hl.entries[i];
        if (e.layer >= hl.layers || e.extra >= hl.cards || e.expert >= hl.experts) return false;
        if (i == 0u || e.layer != hl.entries[i - 1u].layer) ordinal.fill(0u);
        const auto& op = plan.copies[i];
        if (op.layer_idx != e.layer || op.expert_id != e.expert || op.dst_rank != e.extra ||
            op.src_rank != e.expert % hl.cards || op.src_local_idx != e.expert / hl.cards ||
            op.dst_local_slot != t.extra_slot[i] || op.dst_local_slot != t.n_local + ordinal[e.extra]++ ||
            op.dst_local_slot - t.n_local >= plan.replicas_on_rank(e.layer, e.extra)) return false;
    }
    return true;
}

// kOtherSet: the list names another layer or expert count, so it belongs to another expert set of the process (a
// draft beside the main model): off for this set. The model's session refuses its start when its main set is that.
enum class HolderState : uint8_t { kOff, kOn, kRefused, kOtherSet };

inline bool holder_switch_set(const char* path) noexcept { return path != nullptr && path[0] != '\0'; }
inline bool holder_switch_set() noexcept { return holder_switch_set(std::getenv(kHolderListEnv)); }

inline HolderLoad holder_load_for(uint32_t rows) noexcept {
    if (rows >= kHolderRowsLoad) return HolderLoad::kRows;
    return holder_skew_balance() ? HolderLoad::kPairedExperts : HolderLoad::kExperts;
}

namespace holder_detail {

inline HolderState refuse(std::string& why, const std::string& text) {
    why = std::string(kHolderListEnv) + ": " + text;
    return HolderState::kRefused;
}

inline bool read_file(const char* path, std::string& out) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    out.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    return true;
}

inline std::string model_text(uint32_t layers, uint32_t experts, uint32_t cards) {
    return std::to_string(layers) + " layers, " + std::to_string(experts) + " experts, " + std::to_string(cards) +
           " cards";
}

// Local slots of the copies (list order inside a layer, one count per card).
inline void fill_slots(HolderTable& t) {
    const HolderList& hl = t.list;
    t.extra_slot.assign(hl.entries.size(), 0u);
    for (uint32_t l = 0u; l < hl.layers; ++l) {
        std::array<uint16_t, kHolderMostCards> next{};
        for (uint32_t i = hl.layer_begin[l]; i < hl.layer_begin[l + 1u]; ++i) {
            const uint32_t card = hl.entries[i].extra;
            t.extra_slot[i]     = static_cast<uint16_t>(t.n_local + next[card]++);
        }
    }
}

}  // namespace holder_detail

// The list in `text` for a model of `layers` x `experts` on `cards`; kRefused with the reason in `why`.
inline HolderState holder_table_from_text(const std::string& text, const std::string& digest, uint32_t layers,
                                          uint32_t experts, uint32_t cards, HolderTable& t, std::string& why) {
    t = HolderTable{};
    std::string err;
    if (!parse_holder_list(text, digest, kHolderSlotCap, t.list, &err)) return holder_detail::refuse(why, err);
    const HolderList& hl = t.list;
    if (hl.layers != layers || hl.experts != experts || hl.cards != cards) {
        const std::string list_is = holder_detail::model_text(hl.layers, hl.experts, hl.cards);
        const HolderState state   = holder_detail::refuse(
            why, "the list is for " + list_is + ", this expert set runs " + holder_detail::model_text(layers, experts, cards));
        return hl.cards == cards ? HolderState::kOtherSet : state;
    }
    if (t.most_per_layer() > kHolderMostPerLayer) {
        return holder_detail::refuse(why, "a layer copies " + std::to_string(t.most_per_layer()) +
                                              " experts, at most " + std::to_string(kHolderMostPerLayer));
    }
    t.n_local = experts / cards;
    holder_detail::fill_slots(t);
    return HolderState::kOn;
}

// The list the switch names (`path`, `digest`: the two values); kOff when the switch is unset or on 1 card.
inline HolderState holder_table_load(const char* path, const char* digest, uint32_t layers, uint32_t experts,
                                     uint32_t cards, HolderTable& t, std::string& why) {
    why.clear();
    if (!holder_switch_set(path)) return HolderState::kOff;
    if (cards < 2u) {
        why = std::string(kHolderListEnv) + ": 1 card holds every expert once, nothing to do; off";
        return HolderState::kOff;
    }
    if (!holder_switch_set(digest)) return holder_detail::refuse(why, std::string(kHolderDigestEnv) + " is not set");
    std::string text;
    if (!holder_detail::read_file(path, text)) return holder_detail::refuse(why, std::string("cannot read ") + path);
    return holder_table_from_text(text, digest, layers, experts, cards, t, why);
}

// One table a process for every card of it, read once from the environment.
inline std::shared_ptr<const HolderTable> shared_holder_table(uint32_t layers, uint32_t experts, uint32_t cards,
                                                              HolderState& state, std::string& why) {
    struct Cached {
        std::string                        key;
        HolderState                        state = HolderState::kOff;
        std::string                        why;
        std::shared_ptr<const HolderTable> table;
    };
    static std::mutex          mu;
    static std::vector<Cached> cache;
    const char*       path   = std::getenv(kHolderListEnv);
    const char*       digest = std::getenv(kHolderDigestEnv);
    const std::string key    = holder_detail::model_text(layers, experts, cards) + "|" + (path ? path : "") + "|" +
                            (digest ? digest : "");
    std::lock_guard<std::mutex> lk(mu);
    for (const Cached& c : cache) {
        if (c.key == key) return (state = c.state, why = c.why, c.table);
    }
    auto t = std::make_shared<HolderTable>();
    Cached c{key, holder_table_load(path, digest, layers, experts, cards, *t, why), why, nullptr};
    if (c.state == HolderState::kOn) c.table = std::move(t);
    cache.push_back(c);
    state = c.state;
    return c.table;
}

// Local slot of expert e on `card`: its own slot on the owner, the copy's slot on the extra card, else kHolderNoSlot.
inline uint32_t holder_slot(const HolderTable& t, uint32_t layer, uint32_t expert, uint32_t card) noexcept {
    const uint32_t cards = t.list.cards;
    if (cards == 0u) return kHolderNoSlot;
    if (card == expert % cards) return expert / cards;
    const int32_t idx = t.list.copied_index(layer, expert);
    if (idx < 0 || t.list.entries[static_cast<size_t>(idx)].extra != card) return kHolderNoSlot;
    return t.extra_slot[static_cast<size_t>(idx)];
}

// One card's local slot of every expert, -1 where another card runs it: the owners' slots, changed for a layer's copied
// experts while its rows are handed out, so a pair costs one look up.
class HolderSlots {
public:
    // The slots under the step's choice; holds until put_back.
    const int16_t* take(const HolderTable& t, const HolderStep& st, uint32_t rank) {
        if (rank != rank_ || of_.size() != size_t(t.list.experts) + 1u || cards_ != t.list.cards) fill(t, rank);
        each(t, st, [&](uint32_t e, uint32_t i, uint32_t owner) {
            const uint32_t card = static_cast<uint32_t>(st.choice[i - t.list.layer_begin[st.layer]]);
            if (card != owner) of_[e] = static_cast<int16_t>(card == rank_ ? t.extra_slot[i] : -1);
        });
        return of_.data();
    }
    void put_back(const HolderTable& t, const HolderStep& st) {
        each(t, st, [&](uint32_t e, uint32_t, uint32_t owner) { of_[e] = static_cast<int16_t>(owner == rank_ ? e / cards_ : -1); });
    }

private:
    void fill(const HolderTable& t, uint32_t rank) {
        rank_  = rank;
        cards_ = t.list.cards;
        of_.assign(size_t(t.list.experts) + 1u, -1);  // the last: no expert
        for (uint32_t e = 0u; e < t.list.experts; ++e) of_[e] = static_cast<int16_t>(e % cards_ == rank ? e / cards_ : -1);
    }
    template <class F>
    static void each(const HolderTable& t, const HolderStep& st, F&& f) {  // the copied experts with a choice
        const uint32_t from = t.list.layer_begin[st.layer];
        for (uint32_t k = 0u; k < st.choice.size(); ++k) {
            if (st.choice[k] < 0) continue;
            const uint32_t e = t.list.entries[from + k].expert;
            f(e, from + k, e % t.list.cards);
        }
    }

    std::vector<int16_t> of_;
    uint32_t             rank_ = kHolderNoSlot, cards_ = 0u;
};

// The (row, pick) pairs of one stretch of routes that `rank` runs under the step's choice: on_local(tk, tok, eid,
// local_slot, w), the form the expert loop takes. Every pair goes to exactly one card; a copied expert never
// splits. Returns the pairs given to `rank`.
template <typename EmitLocalFn>
inline uint32_t holder_route(const HolderTable& t, const HolderStep& st, HolderSlots& slots, uint32_t rank, const int32_t* ids,
                             const float* w, uint32_t rows, uint32_t top_k, EmitLocalFn&& on_local) {
    if (ids == nullptr || st.layer >= t.list.layers) return 0u;
    const int16_t* const slot_of = slots.take(t, st, rank);
    const uint32_t       none    = t.list.experts;  // its slot is -1
    std::array<uint32_t, 256u> mine;
    uint32_t                   given = 0u;
    for (uint32_t at = 0u, pairs = rows * top_k; at < pairs; at += 256u) {
        const uint32_t end = std::min(at + 256u, pairs);
        uint32_t       n   = 0u;
        for (uint32_t tk = at; tk < end; ++tk) {  // this card's pairs first: no branch on what the routes pick
            mine[n] = tk;
            n += slot_of[std::min(static_cast<uint32_t>(ids[tk]), none)] >= 0 ? 1u : 0u;  // padding ids are negative: `none`
        }
        for (uint32_t i = 0u; i < n; ++i) {
            const uint32_t tk = mine[i], e = static_cast<uint32_t>(ids[tk]);
            on_local(tk, tk / top_k, e, static_cast<uint32_t>(slot_of[e]), w ? w[tk] : 1.0f);
        }
        given += n;
    }
    slots.put_back(t, st);
    return given;
}

// The proof: a start line for the list, and per step the experts moved and the busiest card's planned work.
inline std::string holder_start_text(const HolderTable& t) {
    char buf[256];
    std::snprintf(buf, sizeof(buf), "list %.12s R=%u copies %zu (most %u a card), slots most %u a card and layer",
                  t.list.digest.c_str(), t.most_per_layer(), t.list.entries.size(), t.most_copies_a_card(),
                  t.list.most_slots());
    return buf;
}

// The start line once the copies are in: what went in (the bank's line), the chat floor the room check kept (0: no
// floor switch) and the hot FP8 slots, `k` a layer over `layers`.
inline std::string holder_on_text(const std::string& installed, uint64_t floor_tokens, uint32_t k, size_t layers) {
    const std::string floor = floor_tokens > 0u ? "chat floor " + std::to_string(floor_tokens) + " tokens kept"
                                                : std::string("no chat floor set");
    return "[core holder] on: " + installed + "; " + floor + "; hot FP8 slots " +
           std::to_string(uint64_t(k) * layers) + " (" + std::to_string(k) + " a layer x " + std::to_string(layers) +
           " layers)";
}

// What the start kept free past the copies (`keep`) against the largest free block now: the least that is still unused.
inline std::string holder_scratch_text(uint64_t step, uint32_t card, uint64_t free, uint64_t keep) {
    return "[core holder] step " + std::to_string(step) + ": card " + std::to_string(card) + " largest free block " + hot_budget::gib(free) + ", " +
           hot_budget::gib(keep) + " kept at the start";
}

struct HolderCounter {
    uint64_t steps = 0u, layers = 0u, moved = 0u, present = 0u, before = 0u, after = 0u;  // the open step
    uint64_t moved_total = 0u;

    void add(const HolderStep& st) noexcept {
        ++layers;
        moved += st.moved;
        present += st.present;
        before += st.most_before;
        after += st.most_after;
        moved_total += st.moved;
    }

    // Closes the open step; true with `line` on the first step that routed and every kHolderLineEvery steps.
    bool close_step(std::string& line) {
        if (layers == 0u) return false;
        ++steps;
        const bool due = steps == 1u || steps % kHolderLineEvery == 0u;
        if (due) {
            char buf[256];
            std::snprintf(buf, sizeof(buf),
                          "[core holder] step %llu: moved %llu of %llu copied experts present, busiest card planned "
                          "%llu before, %llu after (summed over %llu layers); %llu moved since start",
                          static_cast<unsigned long long>(steps), static_cast<unsigned long long>(moved),
                          static_cast<unsigned long long>(present), static_cast<unsigned long long>(before),
                          static_cast<unsigned long long>(after), static_cast<unsigned long long>(layers),
                          static_cast<unsigned long long>(moved_total));
            line = buf;
        }
        layers = moved = present = before = after = 0u;
        return due;
    }

    // Whether the free card memory is read beside this line: early once, then in every round of a few hundred steps.
    bool reading_due() const noexcept { return steps == kHolderLineEvery || (steps > 0u && steps % kHolderReadEvery == 0u); }
};

}  // namespace banz::core::experts
