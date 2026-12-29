// Core step chain: exact count chains. Work whose size only the card knows (the experts a layer routed, say) is read by
// the host and sent as chains compiled for exactly 1..max_k items, back to back with no wait between them. A tier holds
// its chains: `fin[k]` runs k items and ends the layer, `mid[k]` runs k items with more to follow, `ring` holds further
// copies of the full mid chain, so a chain still queued is never patched again. A copy may enter warm (no instruction
// cache invalidate) when the chain runs one kernel on every TPC engine: the chunk before it left just that kernel there.
//   stage_count_tier    compiles the chains of a tier through the model's `stage`,
//   launch_count_tiers  sends a layer's tiers in order; only the last one that holds items ends the layer.
// Chain = a core PatchedHostChain with `uniform_isa` and `warm_entry`. The model gives the launches of k items, the
// patch values of a chunk and the sizes. Header only, no switch.
#pragma once

#include "banz/hw_direct_scal.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace banz::core::chain {

// Index space boxes of one TPC launch (`ceil(grid / box)` per dimension, as the chain compiler counts them).
inline uint64_t tpc_launch_boxes(const ::ge::TpcLaunchParams& tp) noexcept {
    uint64_t boxes = 1ULL;
    for (size_t dim = 0u; dim < 5u; ++dim) {
        const uint64_t grid = tp.grid_size[dim];
        const uint64_t box  = std::max<uint64_t>(1ULL, tp.box_size[dim]);
        if (grid > 1ULL) boxes *= (grid - 1ULL) / box + 1ULL;
    }
    return boxes;
}

// Kernel VA every TPC engine runs first and last in `ops`: non-zero only when all TPC ops share one kernel
// and each spans at least `num_tpc` boxes with the compiler's default placement (`assign_chain_tpc_engines`
// then occupies `min(boxes, num_tpc)` = every engine). Ops that pin a start engine, join a sibling group
// or balance rows across engines are refused: their engine coverage is not proven here. A chain like that
// may enter warm right behind another chain with the same value, and nowhere else: any other handoff
// leaves some engine holding a different kernel in its I-cache.
inline uint64_t uniform_kernel(const std::vector<::ge::ChainOpSpec>& ops, uint32_t num_tpc) noexcept {
    uint64_t isa = 0ULL;
    for (const ::ge::ChainOpSpec& op : ops) {
        if (op.engine_group != ::ge::kScalGroupTpc) continue;
        const uint64_t kva    = op.tpc.kernel_text_hbm_va;
        const bool     placed = (op.flags & (::ge::kChainOpExplicitTpcStart | ::ge::kChainOpSameGroupAsPrev)) != 0u;
        if (placed || op.row_balance.active()) return 0ULL;
        if (kva == 0ULL || (isa != 0ULL && kva != isa)) return 0ULL;
        if (tpc_launch_boxes(op.tpc) < static_cast<uint64_t>(std::max(1u, num_tpc))) return 0ULL;
        isa = kva;
    }
    return isa;
}

template <typename Chain>
struct CountTierChains {
    std::vector<Chain> fin;   // [1..max_k]
    std::vector<Chain> mid;   // [1..max_k]
    std::vector<Chain> ring;  // copies of mid[max_k]: the n-th full mid chunk of a layer runs from copy n - 1
};

struct CountTierShape {
    uint32_t max_k     = 0u;     // items one chain runs at most
    uint32_t max_items = 0u;     // items one layer can bring into the tier at most
    bool     followed  = false;  // more chains of the layer may run behind the tier (then every chunk may be a mid one)

    // Full mid chunks one layer can need.
    uint32_t full_mid_chunks() const noexcept {
        return (followed ? max_items : std::max(1u, max_items) - 1u) / max_k;
    }
};

// Compiles and stages a tier's chains: `stage(k, ends_layer, cold_entry, chain, err)`. Copies are optional (a missing
// one costs a wait), so they stop once `room(bytes)` says no.
template <typename Chain, typename Stage, typename Room>
bool stage_count_tier(const CountTierShape& s, Stage&& stage, Room&& room, CountTierChains<Chain>& out,
                      std::string* err) {
    out.fin.resize(s.max_k + 1u);
    out.mid.resize(s.max_k + 1u);
    for (uint32_t k = 1u; k <= s.max_k; ++k) {
        if (!stage(k, true, true, out.fin[k], err) || !stage(k, false, true, out.mid[k], err)) return false;
    }
    const Chain&   first = out.mid[s.max_k];
    const uint32_t n     = s.full_mid_chunks();
    for (uint32_t copy = 1u; copy < n && room(first.image_bytes()); ++copy) {
        Chain ch{};
        if (!stage(s.max_k, false, /*cold_entry=*/first.uniform_isa == 0ULL, ch, err)) return false;
        out.ring.push_back(std::move(ch));
    }
    return true;
}

// One tier of one layer's work. A model derives and adds what its patch needs.
template <typename Chain>
struct CountTierRun {
    CountTierChains<Chain>* chains = nullptr;
    uint32_t                items  = 0u;
    uint32_t                max_k  = 0u;
};

namespace detail_count_chains {

// The next full mid chunk's image, the only chunk size a layer can repeat. The first use takes the cold mid[max_k], each
// later one the next copy. A warm copy is legal only while every TPC engine still holds its kernel: the chunk just ahead
// of it is one of the same tier, and the comparison with `last_kernel()` keeps that a checked fact. Past the copies the
// queued chunks are waited for and mid[max_k] is used again. nullptr when that wait fails.
template <typename Chain, typename Engine>
Chain* next_full_mid(const CountTierRun<Chain>& run, uint32_t& uses, Engine& e) {
    if (uses >= 1u && uses <= run.chains->ring.size()) {
        Chain& copy = run.chains->ring[uses - 1u];
        if (copy.valid && (!copy.warm_entry || copy.uniform_isa == e.last_kernel())) {
            ++uses;
            return &copy;
        }
    }
    if (uses >= 1u && !e.wait_for_reuse()) return nullptr;
    uses = 1u;
    return &run.chains->mid[run.max_k];
}

template <typename Run, typename Engine>
bool launch_tier(const Run& run, bool ends_layer, Engine& e) {
    uint32_t uses = 0u;  // full mid chunks launched since the last wait
    for (uint32_t done = 0u; done < run.items;) {
        const uint32_t k   = std::min(run.items - done, run.max_k);
        const bool     fin = ends_layer && done + k == run.items;
        auto*          ch  = fin ? &run.chains->fin[k] : &run.chains->mid[k];
        if (!fin && k == run.max_k) ch = next_full_mid(run, uses, e);
        if (ch == nullptr) return false;
        if (e.may_be_queued(*ch) && !e.wait_for_reuse()) return false;
        if (!e.patch(run, *ch, done, k) || !e.launch(*ch)) return false;
        done += k;
    }
    return true;
}

}  // namespace detail_count_chains

// Sends the `n` tiers of a layer in order, each as chunks of at most max_k items. `ran` says whether any held an item.
// Engine:  uint64_t last_kernel()             the kernel every TPC engine ran last, 0 when unknown
//          bool wait_for_reuse()              waits for every chain in flight, before an image is patched again
//          bool may_be_queued(const Chain&)   whether a chain launched since the last wait may still read this image
//          bool patch(const Run&, Chain&, uint32_t first, uint32_t count)
//          bool launch(Chain&)
template <typename Run, typename Engine>
bool launch_count_tiers(const Run* runs, size_t n, Engine& e, bool& ran) {
    size_t last = n;
    for (size_t i = 0u; i < n; ++i) last = runs[i].items > 0u ? i : last;
    ran = last < n;
    for (size_t i = 0u; ran && i <= last; ++i) {
        if (!detail_count_chains::launch_tier(runs[i], i == last, e)) return false;
    }
    return true;
}

}  // namespace banz::core::chain
