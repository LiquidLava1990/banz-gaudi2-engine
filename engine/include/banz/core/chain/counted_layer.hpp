// Core step chain: a layer whose work the card counts and the host sends. One chain plans the work and publishes, in card
// memory, how many items each set of the layer has in each of two tiers; the host waits, reads the counts, refuses what no
// table can hold and sends the tiers as exact count chains (count_chains.hpp), or the empty chain when nothing was planned.
// The model gives its chains, its table sizes and the patch of a chunk. Header only, no switch.
#pragma once

#include "banz/core/chain/count_chains.hpp"
#include "banz/core/chain/step_walk.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <string>

namespace banz::core::chain {

inline constexpr uint32_t kCountedMaxSets      = 4u;
inline constexpr uint64_t kCountedSetBytes     = 16ULL;  // a set's published words, one set behind the other
inline constexpr size_t   kCountedPublishWords = 3u;     // small tier (or all), large tier, layout tag

// What the read must bring to the host once the planning chain finished.
struct CountedRead {
    bool     two_tier    = false;
    bool     need_tables = false;  // the item tables too, behind the counts
    uint32_t sets        = 1u;

    // Bytes of the counts alone.
    constexpr uint64_t count_bytes() const noexcept {
        return uint64_t(std::max(1u, sets) - 1u) * kCountedSetBytes + kCountedPublishWords * sizeof(int32_t);
    }
};

struct SetCounts {
    uint32_t small = 0u;  // negative as int32: the planner refused its launch
    uint32_t large = 0u;
    uint32_t tag   = 0u;
};
using LayerCounts = std::array<SetCounts, kCountedMaxSets>;

// The published words of `sets` sets out of the block the read brought; sets that did not publish stay as they are.
inline void parse_layer_counts(const uint8_t* block, uint32_t sets, LayerCounts& out) noexcept {
    for (uint32_t s = 0u; s < std::min(std::max(1u, sets), kCountedMaxSets); ++s) {
        uint32_t words[kCountedPublishWords] = {};
        std::memcpy(words, block + size_t(s) * kCountedSetBytes, sizeof(words));
        out[s] = SetCounts{words[0], words[1], words[2]};
    }
}

struct CountedLimits {
    const char* planner    = "";   // names the planning kernel in a refusal
    const char* needs      = "";   // what a planner without the two tier tag is told
    uint32_t    two_tier_tag = 0u;
    uint32_t    max_small  = 0u, max_large = 0u;  // items a tier's table holds
};

// A refused launch, counts past their table, or a two tier layer whose planner does not know tiers is a hard fault.
inline bool counts_ok(const CountedLimits& lim, bool two_tier, const SetCounts& c, uint32_t layer, uint32_t set, std::string* err) {
    const char* why = nullptr;
    if (static_cast<int32_t>(c.small) < 0) {
        why = "refused its launch (-2 invalid launch, -3 tile table overflow)";
    } else if (two_tier && c.tag != lim.two_tier_tag) {
        why = lim.needs;
    } else if (c.small > lim.max_small || (two_tier && c.large > lim.max_large)) {
        why = "published out-of-range tile counts";
    }
    if (why == nullptr) return true;
    if (err != nullptr) {
        *err = std::string(lim.planner) + " " + why + " (n_cap8=" + std::to_string(static_cast<int32_t>(c.small)) +
               ", n_cap32=" + std::to_string(static_cast<int32_t>(c.large)) + ") at L" + std::to_string(layer) +
               " route set " + std::to_string(set);
    }
    return false;
}

// What the counted layers of a step ran.
struct CountedStats {
    uint32_t reads = 0u, reuse_waits = 0u, chains = 0u;
    uint32_t min_items = 0u, max_items = 0u, sum_items = 0u;  // items of one layer

    void layer(uint32_t items) noexcept {
        min_items = (reads == 0u) ? items : std::min(min_items, items);
        max_items = std::max(max_items, items);
        sum_items += items;
        ++reads;
    }
};

namespace detail_counted_layer {

// What launch_count_tiers asks of a step, on the walk. More than one set runs through the same images, so an image a
// chain in flight still reads is waited for; one set repeats only the image its copies cover: nothing is noted.
template <typename Parts>
struct Sender {
    StepWalk&     w;
    Parts&        p;
    CountedStats& stats;
    uint32_t      li;
    bool          notes;
    std::string*  err;

    uint64_t last_kernel() const noexcept { return w.last_kernel(); }
    template <typename Chain>
    bool may_be_queued(const Chain& ch) const noexcept { return notes && w.is_queued(&ch); }
    bool wait_for_reuse() {
        if (!w.wait(err)) return false;
        ++stats.reuse_waits;
        return true;
    }
    template <typename Run, typename Chain>
    bool patch(const Run& r, Chain& ch, uint32_t first, uint32_t count) { return p.patch_items(li, r, ch, first, count, err); }
    template <typename Chain>
    bool launch(Chain& ch) {
        if (!w.launch(ch, err)) return false;
        if (notes) w.note_queued(&ch);
        ++stats.chains;
        return true;
    }
};

}  // namespace detail_counted_layer

// One counted layer. Parts:
//   const Chain& plan_chain(li)                                plans the work and publishes the counts
//   bool read_counts(const CountedRead&, LayerCounts&, err)
//   Run tier(set, large, items)                                a CountTierRun, with what patch_items needs
//   bool patch_items(li, const Run&, Chain&, first, count, err)
//   Chain* empty_chain(li, err)                                patched for a layer without work; nullptr: refused
template <typename Parts>
bool run_counted_layer(StepWalk& w, Parts& p, const CountedRead& rq, const CountedLimits& lim, uint32_t li,
                       CountedStats& stats, std::string* err) {
    LayerCounts counts{};
    if (!w.launch(p.plan_chain(li), err) || !w.wait(err) || !p.read_counts(rq, counts, err)) return false;
    using Run = decltype(p.tier(0u, false, 0u));
    std::array<Run, 2u * kCountedMaxSets> runs{};
    size_t   n = 0u;
    uint32_t items = 0u;
    for (uint32_t set = 0u; set < rq.sets; ++set) {
        const SetCounts& c = counts[set];
        if (!counts_ok(lim, rq.two_tier, c, li, set, err)) return false;
        runs[n++] = p.tier(set, false, c.small);
        runs[n++] = p.tier(set, true, rq.two_tier ? c.large : 0u);
        items += c.small + (rq.two_tier ? c.large : 0u);
    }
    stats.layer(items);
    detail_counted_layer::Sender<Parts> sender{w, p, stats, li, rq.sets > 1u, err};
    bool ran = false;
    if (!launch_count_tiers(runs.data(), n, sender, ran)) return false;
    if (ran) return true;
    auto* empty = p.empty_chain(li, err);
    if (empty == nullptr || !w.launch(*empty, err)) return false;
    ++stats.chains;
    return true;
}

}  // namespace banz::core::chain
