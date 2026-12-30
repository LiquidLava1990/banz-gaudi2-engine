// SPDX-License-Identifier: Apache-2.0
#pragma once
// Hot expert FP8 set: budget switches, slot selection, refill and the per card cache.

#include "banz/core/switch_text.hpp"
#include "banz/core/experts/holder_bank.hpp"

namespace banz::core::experts {

inline constexpr uint32_t kHotExpertFp8BudgetAuto = 0xFFFFFFFFu;

// Opt-in per-card HBM budget (MiB) for caching pre-unpacked native `FP8_143` weights of the hottest
// local routed experts per layer (`BANZ_DSV41_HOT_EXPERT_FP8_MIB`, default 0 = OFF; `"auto"` sizes
// Backbone automatically to `free_hbm - 4.0 GiB` leaving headroom for `VmoeHotFp8` / `MtpHotFp8` /
// `b=2048` FP8 scratch, while explicit numeric MiB values `[1..65536]` are strictly respected).
// Each cached local expert uses `3 * hidden * inter` bytes (`33.75 MiB` at `5120 x 2304`), allowing
// MME to read native `FP8_143` weights directly from HBM (`mem_b = HBM`) with zero TPC unpack ops
// and zero SRAM slot contention.
inline uint32_t hot_expert_fp8_mib() noexcept {
    static const uint32_t mib = []() noexcept -> uint32_t {
        const char* v = std::getenv("BANZ_DSV41_HOT_EXPERT_FP8_MIB");
        if (v == nullptr || v[0] == '\0') return 0u;
        if (std::strcmp(v, "auto") == 0 || std::strcmp(v, "AUTO") == 0) return kHotExpertFp8BudgetAuto;
        char* endp = nullptr;
        const unsigned long parsed = std::strtoul(v, &endp, 10);
        if (endp == v || *endp != '\0' || parsed == 0ul) return 0u;
        return static_cast<uint32_t>(std::min<unsigned long>(parsed, 65536ul));
    }();
    return mib;
}

inline bool hot_expert_fp8_explicitly_disabled() noexcept {
    static const bool off = []() noexcept {
        const char* v = std::getenv("BANZ_DSV41_HOT_EXPERT_FP8_MIB");
        return v != nullptr && std::strcmp(v, "0") == 0;
    }();
    return off;
}

// Number of routing histogram warmup steps before populating the Hot-Expert FP8 HBM cache
// (`BANZ_DSV41_HOT_EXPERT_FP8_WARMUP`, default 1; 0 = static boot prefill of local experts 0..K-1).
inline uint32_t hot_expert_fp8_warmup_steps() noexcept {
    static const uint32_t v = ::banz::core::sw::clamped<uint32_t>("BANZ_DSV41_HOT_EXPERT_FP8_WARMUP", 0ul, 64ul, 1u);
    return v;
}

inline constexpr uint32_t kCompactMoeHotDefaultMinPct = 12u;

// Minimum hot-expert coverage percentage (`BANZ_DSV41_COMPACT_MOE_HOT_MIN_PCT`, default 12 -> 12%,
// matching `k * 8 >= n_local` for n_local=32/64/96/128) required before CompactMoE Tight-M splits
// into separate hot-HBM and cold-SRAM loops. Low-coverage shared banks (e.g. Backbone k=3/96 = 3.1%)
// regress Tight-M by +3..5 ms while Quad-SRAM ping-pong already hides 100% of cold unpacks, whereas
// high-coverage banks (e.g. MTP k=12/32 = 37.5%) stay enabled. Set 0 to allow any k > 0.
inline uint32_t compact_moe_hot_min_pct() noexcept {
    static const uint32_t v = ::banz::core::sw::clamped<uint32_t>("BANZ_DSV41_COMPACT_MOE_HOT_MIN_PCT", 0ul, 100ul,
        kCompactMoeHotDefaultMinPct);
    return v;
}

inline constexpr bool compact_moe_hot_coverage_ok(uint32_t k_per_layer,
                                                  uint32_t n_local,
                                                  uint32_t min_pct = kCompactMoeHotDefaultMinPct) noexcept {
    if (k_per_layer == 0u || n_local == 0u) return false;
    if (min_pct == 0u) return true;
    return static_cast<uint64_t>(k_per_layer) * 100ULL >=
           static_cast<uint64_t>(n_local) * static_cast<uint64_t>(min_pct);
}

// Per-card Hot-Expert Native `FP8_143` HBM Cache (`BANZ_DSV41_HOT_EXPERT_FP8_MIB > 0`).
// Unpacks the top-K hottest local experts per layer ONCE into contiguous HBM (`3 * hidden * inter`
// bytes = 33.75 MiB/expert at 5120 x 2304) using `banz_dsv4_mxfp4_unpack_sram_f8_pc.o` with the exact
// same per-channel PoT scales (`fp8_scales`) as the SRAM path -> 100% bit-exact MME output with zero
// runtime TPC unpack ops and zero SRAM slot contention for cached experts!
struct HotFp8ExpertSlot {
    int32_t  local_e = -1;
    uint64_t w1_va   = 0ULL;
    uint64_t w3_va   = 0ULL;
    uint64_t w2_va   = 0ULL;
};

struct HotFp8LayerState {
    int32_t                         layer_idx   = -1;
    const int32_t*                  ext_slot_of = nullptr; // non-null when attached to external bank (live-coherent!)
    std::vector<int16_t>            slot_of_expert; // [n_local], -1 if uncached else slot index
    std::vector<HotFp8ExpertSlot>   slots;          // [k_per_layer]
    std::vector<uint64_t>           hit_counts;     // [n_local] cumulative routed token counts
    std::vector<uint64_t>           decode_score;   // [n_local] step presence, halved per refresh (CM_HOT_DECODE)
    std::vector<uint8_t>            last_active;    // [n_local] had rows the step before (retention only)
};

// Direct read-only view of one layer inside an external pre-unpacked FP8_143 hot-expert bank
// (e.g., `VmoeCache::HotFp8Bank`), enabling 2-load O(1) live-coherent lookups across adaptive swaps
// with zero function-pointer overhead in CompactMoE's hot per-expert loop.
struct ExternalHotFp8LayerView {
    const int32_t* slot_of    = nullptr; // [n_local], slot index in [0..k_slots) or -1
    uint32_t       n_local    = 0u;
    uint32_t       k_slots    = 0u;
    uint64_t       w_va       = 0ULL;
    uint64_t       slot_bytes = 0ULL;
    uint64_t       mat_bytes  = 0ULL;

    bool valid() const noexcept {
        return slot_of != nullptr && n_local > 0u && k_slots > 0u && w_va != 0ULL &&
               mat_bytes > 0ULL && slot_bytes >= 3ULL * mat_bytes;
    }
};

// Non-owning zero-circular-include bridge connecting `CompactMoeCache::HotExpertFp8Cache` to an
// external shared FP8_143 hot-expert slab (zero duplicate HBM allocation).
struct ExternalHotFp8Provider {
    void* ctx = nullptr;

    // Optional: returns true if the external bank feature is enabled in configuration (even before lazy init).
    bool (*is_enabled)(const void* ctx) noexcept = nullptr;

    // Returns true if the external bank is currently resident and active in HBM.
    bool (*is_active)(const void* ctx) noexcept = nullptr;

    // Returns resident experts per layer (`k_slots`).
    uint32_t (*k_per_layer)(const void* ctx) noexcept = nullptr;

    // Optional lazy initializer for prefill-first boot ordering (allocates ONE shared slab before VMOE runs).
    // `driver` is the one ensure_initialized() was given, passed on as it is: only its giver and the provider know its type.
    bool (*ensure_ready)(void* ctx,
                         ::ge::DirectScalCard& dev,
                         void* driver,
                         const LiveStepBuffers& bufs,
                         const std::string& elfs_dir,
                         uint32_t rank,
                         uint32_t world,
                         std::string* err) = nullptr;

    // O(1) lookup filling `slot_out` (`local_e`, `w1_va`, `w3_va`, `w2_va`).
    bool (*lookup)(const void* ctx, int32_t lid, uint32_t local_e, HotFp8ExpertSlot* slot_out) noexcept = nullptr;

    // Optional direct per-layer view for zero-overhead live-coherent inner-loop lookups.
    bool (*layer_view)(const void* ctx, int32_t lid, ExternalHotFp8LayerView* view_out) noexcept = nullptr;

    // Feeds CompactMoE per-layer routed counts into the shared bank's adaptive histogram.
    void (*record_layer_counts)(void* ctx, int32_t lid, const uint32_t* counts, uint32_t n_local) noexcept = nullptr;

    // Notifies the shared bank that a CompactMoE step has completed.
    void (*on_step_complete)(void* ctx) noexcept = nullptr;

    // Optional step-boundary adaptive slot swap on the shared bank (drains GPU chain before writing HBM).
    bool (*maybe_adapt)(void* ctx, ::ge::DirectScalCard& dev, uint32_t rank, std::string* err) = nullptr;

    bool valid() const noexcept {
        return ctx != nullptr && is_active != nullptr && k_per_layer != nullptr && lookup != nullptr;
    }
};

// Pure-CPU top-K hot expert selector with hysteresis (1.25x threshold prevents slot thrashing).
// Returns the exact `(slot_idx, new_local_e)` replacements needed to update `cur_slots` from `counts`.
inline void select_hot_fp8_replacements(uint32_t n_local,
                                        uint32_t k_slots,
                                        const uint64_t* counts,
                                        const std::vector<HotFp8ExpertSlot>& cur_slots,
                                        bool force_fill_empty,
                                        std::vector<std::pair<uint32_t, uint32_t>>& out_updates) {
    out_updates.clear();
    if (n_local == 0u || k_slots == 0u || cur_slots.size() < k_slots) return;

    const uint32_t k = std::min(k_slots, n_local);
    std::vector<uint32_t> ranked(n_local);
    for (uint32_t e = 0u; e < n_local; ++e) ranked[e] = e;
    std::partial_sort(ranked.begin(), ranked.begin() + k, ranked.end(),
                      [&](uint32_t a, uint32_t b) noexcept {
                          const uint64_t ca = counts != nullptr ? counts[a] : 0ULL;
                          const uint64_t cb = counts != nullptr ? counts[b] : 0ULL;
                          if (ca != cb) return ca > cb;
                          return a < b;
                      });

    // Track which experts are already resident and which slots are empty/replaceable.
    std::vector<uint8_t> already_cached(n_local, 0u);
    std::vector<uint8_t> want_cached(n_local, 0u);
    for (uint32_t i = 0u; i < k; ++i) want_cached[ranked[i]] = 1u;
    for (uint32_t s = 0u; s < k; ++s) {
        const int32_t le = cur_slots[s].local_e;
        if (le >= 0 && static_cast<uint32_t>(le) < n_local) {
            already_cached[static_cast<uint32_t>(le)] = 1u;
        }
    }

    // Collect candidate incoming experts (in ranked hotness order) not currently resident.
    std::vector<uint32_t> incoming;
    incoming.reserve(k);
    for (uint32_t i = 0u; i < k; ++i) {
        const uint32_t e = ranked[i];
        if (!already_cached[e]) incoming.push_back(e);
    }
    if (incoming.empty()) return;

    // Collect empty slots first, then evictable slots (sorted coldest-first).
    std::vector<uint32_t> victims;
    victims.reserve(k);
    for (uint32_t s = 0u; s < k; ++s) {
        if (cur_slots[s].local_e < 0) victims.push_back(s);
    }
    std::vector<uint32_t> cold_slots;
    cold_slots.reserve(k);
    for (uint32_t s = 0u; s < k; ++s) {
        const int32_t le = cur_slots[s].local_e;
        if (le >= 0 && static_cast<uint32_t>(le) < n_local && !want_cached[static_cast<uint32_t>(le)]) {
            cold_slots.push_back(s);
        }
    }
    std::sort(cold_slots.begin(), cold_slots.end(), [&](uint32_t a, uint32_t b) noexcept {
        const uint64_t ca = counts != nullptr ? counts[cur_slots[a].local_e] : 0ULL;
        const uint64_t cb = counts != nullptr ? counts[cur_slots[b].local_e] : 0ULL;
        if (ca != cb) return ca < cb;
        return a < b;
    });
    for (uint32_t s : cold_slots) victims.push_back(s);

    const size_t n_pairs = std::min(incoming.size(), victims.size());
    for (size_t i = 0u; i < n_pairs; ++i) {
        const uint32_t slot_idx = victims[i];
        const uint32_t new_e    = incoming[i];
        const int32_t  old_e    = cur_slots[slot_idx].local_e;
        if (old_e < 0) {
            if (force_fill_empty || (counts != nullptr && counts[new_e] > 0ULL)) {
                out_updates.emplace_back(slot_idx, new_e);
            }
        } else if (counts != nullptr) {
            const uint64_t old_c = counts[static_cast<uint32_t>(old_e)];
            const uint64_t new_c = counts[new_e];
            // 1.25x hysteresis (new_c * 4 >= old_c * 5) prevents thrashing on nearly-tied experts.
            if (new_c > 0ULL && new_c * 4ULL >= old_c * 5ULL) {
                out_updates.emplace_back(slot_idx, new_e);
            }
        }
    }
}

// A hot slot whose copy is on its way; it takes its expert once the chain copying it completed.
struct HotFp8PendingSlot {
    HotFp8LayerState* st     = nullptr;
    uint32_t          slot   = 0u;
    uint32_t          expert = 0u;
};

// One refresh: slots published after their chain completed, slots left empty because their chain failed.
struct HotFp8RefillResult {
    bool     ok        = true;
    uint32_t published = 0u;
    uint32_t dropped   = 0u;
};

// Failed refreshes and the slots they left empty, over the life of a cache.
struct HotFp8RefillStats {
    uint64_t failures      = 0u;
    uint64_t dropped_slots = 0u;

    void note(const HotFp8RefillResult& r) noexcept {
        if (r.ok) return;
        ++failures;
        dropped_slots += r.dropped;
    }
};

// The selection scores of a layer: step presence when `decode` (BANZ_DSV41_CM_HOT_DECODE outside the initial fill)
// and the layer has them, routed token counts otherwise.
inline const uint64_t* hot_fp8_scores(const HotFp8LayerState& st, bool decode) noexcept {
    const bool presence = decode && st.decode_score.size() == st.hit_counts.size();
    return presence ? st.decode_score.data() : st.hit_counts.data();
}

// Takes the slot from its old expert before a copy overwrites its bytes; the cold path serves that expert.
inline void hot_fp8_unmap_slot(HotFp8LayerState& st, uint32_t slot) noexcept {
    HotFp8ExpertSlot& sl = st.slots[slot];
    if (sl.local_e >= 0 && static_cast<size_t>(sl.local_e) < st.slot_of_expert.size()) {
        st.slot_of_expert[static_cast<size_t>(sl.local_e)] = static_cast<int16_t>(-1);
    }
    sl.local_e = -1;
}

// Slots holding an expert over every layer.
inline uint64_t hot_fp8_populated(const std::vector<HotFp8LayerState>& layers) noexcept {
    uint64_t n = 0u;
    for (const HotFp8LayerState& st : layers) {
        for (const HotFp8ExpertSlot& sl : st.slots) n += sl.local_e >= 0 ? 1u : 0u;
    }
    return n;
}

// The copies of one refresh into the hot slots, launched by `launch` (bool(const std::vector<ChainOpSpec>&)) in
// chains of at most kBatchOps ops plus one expert. A slot leaves its old expert before its chain is launched and
// takes the new one only after that chain completed; a failed chain leaves its slots empty, so no step ever reads a
// slot whose copy was not seen to finish.
template <class Launch>
class HotFp8Refill {
public:
    static constexpr size_t kBatchOps = 36u;

    explicit HotFp8Refill(Launch& launch) noexcept : launch_(launch) {}

    // Queues the copy of expert `e` into `slot`; false when a full chain was launched and failed.
    bool add(HotFp8LayerState& st, const CompactMoeLayerPlan& lp, uint32_t slot, uint32_t e) {
        const bool fits = e < lp.n_local && 2u * e + 1u < lp.up_expands.size() &&
                          2u * e + 1u < lp.up_bank_vas.size() && e < lp.down_expands.size() &&
                          e < lp.down_bank_vas.size() && slot < st.slots.size() && e < st.slot_of_expert.size();
        if (!fits) return true;
        hot_fp8_unmap_slot(st, slot);
        const HotFp8ExpertSlot& sl = st.slots[slot];
        push(lp.up_expands[2u * e], lp.up_bank_vas[2u * e], sl.w1_va);
        push(lp.up_expands[2u * e + 1u], lp.up_bank_vas[2u * e + 1u], sl.w3_va);
        push(lp.down_expands[e], lp.down_bank_vas[e], sl.w2_va);
        pending_.push_back(HotFp8PendingSlot{&st, slot, e});
        return ops_.size() < kBatchOps || flush();
    }

    // Launches the queued chain; its slots are published when it completed, left empty when it failed.
    bool flush() {
        if (ops_.empty()) return true;
        const bool ok = launch_(std::as_const(ops_));
        ops_.clear();
        if (ok) {
            publish();
        } else {
            result_.ok = false;
            result_.dropped += static_cast<uint32_t>(pending_.size());
        }
        pending_.clear();
        return ok;
    }

    const HotFp8RefillResult& result() const noexcept { return result_; }

private:
    void publish() noexcept {
        for (const HotFp8PendingSlot& p : pending_) {
            p.st->slots[p.slot].local_e    = static_cast<int32_t>(p.expert);
            p.st->slot_of_expert[p.expert] = static_cast<int16_t>(p.slot);
            ++result_.published;
        }
    }

    // The expert's unpack launches with their SRAM destination moved to the slot's HBM.
    void push(const std::vector<::ge::TpcLaunchParams>& exps, uint64_t sram_va, uint64_t hbm_va) {
        for (const ::ge::TpcLaunchParams& ep : exps) {
            ::ge::ChainOpSpec cop{};
            cop.engine_group = ::ge::kScalGroupTpc;
            cop.wait_before  = ::ge::ChainBarrierMode::kNone;
            cop.tpc          = ep;
            for (::ge::BlockTpcTensor& bt : cop.tpc.tensors) {
                if (tpc_tensor_va(bt) != sram_va) continue;
                bt.base_addr_low  = static_cast<uint32_t>(hbm_va & 0xFFFFFFFFULL);
                bt.base_addr_high = static_cast<uint32_t>(hbm_va >> 32u);
            }
            ops_.push_back(std::move(cop));
        }
    }

    Launch&                        launch_;
    std::vector<::ge::ChainOpSpec> ops_;
    std::vector<HotFp8PendingSlot> pending_;
    HotFp8RefillResult             result_{};
};

// Re-chooses and copies the hot slots of every layer the plan has, `k` slots of `n_local` experts a layer; stops at
// the first failed chain.
template <class Launch>
inline HotFp8RefillResult hot_fp8_refill_layers(std::vector<HotFp8LayerState>& layers, const CompactMoePlanIndex& pi,
                                                uint32_t n_local, uint32_t k, bool force_fill, bool decode,
                                                Launch& launch) {
    HotFp8Refill<Launch>                       refill(launch);
    std::vector<std::pair<uint32_t, uint32_t>> updates;
    for (HotFp8LayerState& st : layers) {
        const auto it = pi.layers.find(st.layer_idx);
        if (it == pi.layers.end()) continue;
        select_hot_fp8_replacements(n_local, k, hot_fp8_scores(st, decode), st.slots, force_fill, updates);
        for (const auto& [slot, e] : updates) {
            if (!refill.add(st, it->second, slot, e)) return refill.result();
        }
    }
    (void)refill.flush();
    return refill.result();
}

// HBM the hot set leaves free under it: the drafter's 512 MiB, an explicit budget's 3.5 GiB, auto's 4 GiB or, under
// BANZ_DSV41_HOT_CHAT_FIRST, the chat memory owed to the floor plus the fixed scratch (`chat_guard`, 0 = off).
inline uint64_t hot_fp8_reserve_bytes(bool is_mtp, bool is_auto, uint64_t chat_guard) noexcept {
    constexpr uint64_t kMiB = 1024ULL * 1024ULL;
    if (is_mtp) return 512ULL * kMiB;
    if (!is_auto) return 3584ULL * kMiB;
    return chat_guard > 0u ? chat_guard : 4096ULL * kMiB;
}

// The card memory of one hot slot, the expert's three matrices in FP8.
inline uint64_t hot_fp8_slot_bytes(uint32_t hidden, uint32_t inter) noexcept {
    return 3ULL * detail::align_up_256(uint64_t(hidden) * uint64_t(inter));
}

// ---- Skewed slots (BANZ_CORE_HOT_SKEW_ALLOC=1, the choice in hot_decode.hpp) ----

// What the skewed set leaves free: the chat guard, which counts the free floor (hot_budget::card), or without one the
// reserve of even slots plus that floor. Never under the floor.
inline uint64_t hot_skew_reserve_bytes(bool is_auto, uint64_t chat_guard) noexcept {
    if (chat_guard == 0u) return hot_fp8_reserve_bytes(false, is_auto, 0u) + hot_budget::kSkewFreeFloor;
    return std::max(chat_guard, hot_budget::kSkewFreeFloor);
}

// Slots the budget pays for (auto: no budget but the reserve), at most kHotSkewMaxPerLayer in every layer.
inline uint32_t hot_skew_most_slots(uint32_t budget_mib, uint64_t slot_bytes, size_t n_layers, uint32_t n_local) noexcept {
    if (slot_bytes == 0u) return 0u;
    const uint64_t cap = static_cast<uint64_t>(n_layers) * std::min(kHotSkewMaxPerLayer, n_local);
    if (budget_mib == kHotExpertFp8BudgetAuto) return static_cast<uint32_t>(cap);
    return static_cast<uint32_t>(std::min(cap, uint64_t(budget_mib) * hot_budget::kMiB / slot_bytes));
}

// Places at most `most` slots in one slab while `reserve` bytes are held, so the card had that much left beside them.
// Returns the slots placed; 0 with the reason in `why` and nothing held.
template <class Dev>
inline uint32_t hot_skew_place(Dev& dev, uint64_t reserve, uint64_t slot_bytes, uint32_t most, ::ge::HbmAlloc& slab,
                               std::string& why) {
    if (slot_bytes == 0u || most == 0u) return (why = "the budget is under one slot", 0u);
    ::ge::HbmAlloc guard = dev.alloc_hbm(reserve, nullptr);
    if (!guard.valid()) return (why = "insufficient HBM headroom: " + hot_budget::gib(reserve) + " must stay free", 0u);
    uint32_t lo = 0u;
    uint32_t hi = most;
    while (lo < hi) {
        const uint32_t mid   = lo + (hi - lo + 1u) / 2u;
        ::ge::HbmAlloc probe = dev.alloc_hbm(mid * slot_bytes, nullptr);
        if (probe.valid()) {
            dev.free_hbm(probe);
            lo = mid;
        } else {
            hi = mid - 1u;
        }
    }
    if (lo > 0u) slab = dev.alloc_hbm(lo * slot_bytes, nullptr);
    dev.free_hbm(guard);
    if (slab.valid()) return lo;
    return (why = "no slot fits beside the " + hot_budget::gib(reserve) + " that must stay free", 0u);
}

// The list of busy experts (BANZ_CORE_HOLDER_LIST, hottest first in a layer) as this card's order: [layer][local expert],
// larger is busier, 0 for an expert the list does not name.
inline std::vector<std::vector<uint32_t>> hot_skew_prior(const HolderTable& t, const std::vector<HotFp8LayerState>& layers,
                                                         uint32_t rank, uint32_t n_local) {
    const HolderList&                  hl = t.list;
    std::vector<std::vector<uint32_t>> prior(layers.size(), std::vector<uint32_t>(n_local, 0u));
    if (hl.cards == 0u || rank >= hl.cards || t.n_local != n_local) return prior;
    for (size_t li = 0u; li < layers.size(); ++li) {
        const int32_t lid = layers[li].layer_idx;
        if (lid < 0 || static_cast<uint32_t>(lid) >= hl.layers) continue;
        const uint32_t end = hl.layer_begin[static_cast<size_t>(lid) + 1u];
        for (uint32_t i = hl.layer_begin[static_cast<size_t>(lid)]; i < end; ++i) {
            const uint32_t expert = hl.entries[i].expert;
            if (expert % hl.cards == rank && expert / hl.cards < n_local) prior[li][expert / hl.cards] = end - i;
        }
    }
    return prior;
}

struct HotSkewPool {
    uint32_t                           total = 0u;
    std::vector<HotFp8ExpertSlot>      free;   // slots no layer holds
    std::vector<std::vector<uint32_t>> prior;  // hot_skew_prior, empty without a list
};

// Cuts the slab into free slots, the lowest address given out first.
inline void hot_skew_cut(HotSkewPool& pool, uint64_t slab_va, uint32_t slots, uint64_t mat_bytes) {
    pool.total = slots;
    pool.free.clear();
    for (uint32_t s = slots; s-- > 0u;) {
        const uint64_t base = slab_va + uint64_t(s) * 3ULL * mat_bytes;
        pool.free.push_back(HotFp8ExpertSlot{-1, base, base + mat_bytes, base + 2ULL * mat_bytes});
    }
}

// Takes slot `slot` out of the layer. The layer's last slot moves to its place, so this runs before any copy is queued.
inline HotFp8ExpertSlot hot_skew_take(HotFp8LayerState& st, uint32_t slot) noexcept {
    hot_fp8_unmap_slot(st, slot);
    const HotFp8ExpertSlot out  = st.slots[slot];
    const HotFp8ExpertSlot last = st.slots.back();
    st.slots.pop_back();
    if (slot < st.slots.size()) {
        st.slots[slot] = last;
        if (last.local_e >= 0) st.slot_of_expert[static_cast<size_t>(last.local_e)] = static_cast<int16_t>(slot);
    }
    return out;
}

// Slots a failed copy left empty go back to the pool.
inline void hot_skew_reclaim(std::vector<HotFp8LayerState>& layers, HotSkewPool& pool) {
    for (HotFp8LayerState& st : layers) {
        for (uint32_t s = static_cast<uint32_t>(st.slots.size()); s-- > 0u;) {
            if (st.slots[s].local_e < 0) pool.free.push_back(hot_skew_take(st, s));
        }
    }
}

// hot_fp8_refill_layers for skewed slots: every slot that changes hands leaves its old layer first, then joins the new
// one empty and is copied and published by HotFp8Refill. After a failed chain the rest stays empty (cold path).
template <class Launch>
inline HotFp8RefillResult hot_skew_refill_layers(std::vector<HotFp8LayerState>& layers, HotSkewPool& pool,
                                                 const CompactMoePlanIndex& pi, uint32_t n_local, bool decode,
                                                 Launch& launch) {
    hot_skew_reclaim(layers, pool);
    std::vector<HotSkewLayer> views(layers.size());
    for (size_t li = 0u; li < layers.size(); ++li) {
        const HotFp8LayerState& st = layers[li];
        if (pi.layers.find(st.layer_idx) == pi.layers.end() || st.hit_counts.size() < n_local ||
            st.slot_of_expert.size() < n_local) {
            continue;
        }
        const uint32_t* prior = li < pool.prior.size() ? pool.prior[li].data() : nullptr;
        views[li]             = HotSkewLayer{hot_fp8_scores(st, decode), prior, st.slot_of_expert.data()};
    }
    const std::vector<HotSkewMove> moves =
        hot_skew_moves(views, n_local, pool.total, static_cast<uint32_t>(pool.free.size()));
    for (const HotSkewMove& m : moves) {
        if (!m.evicts) continue;
        HotFp8LayerState& st = layers[m.from.layer];
        pool.free.push_back(hot_skew_take(st, static_cast<uint32_t>(st.slot_of_expert[m.from.expert])));
    }
    std::vector<uint32_t> slot_at;
    for (const HotSkewMove& m : moves) {
        std::vector<HotFp8ExpertSlot>& slots = layers[m.to.layer].slots;
        slot_at.push_back(static_cast<uint32_t>(slots.size()));
        slots.push_back(pool.free.back());
        pool.free.pop_back();
    }
    HotFp8Refill<Launch> refill(launch);
    bool                 ok = true;
    for (size_t i = 0u; ok && i < moves.size(); ++i) {
        HotFp8LayerState& st = layers[moves[i].to.layer];
        ok = refill.add(st, pi.layers.find(st.layer_idx)->second, slot_at[i], moves[i].to.expert);
    }
    if (ok) (void)refill.flush();
    HotFp8RefillResult r = refill.result();
    if (!r.ok) r.dropped = static_cast<uint32_t>(moves.size()) - r.published;
    return r;
}

// "0:3 1:5 2:9 ...": how many layers hold how many slots.
inline std::string hot_skew_spread(const std::vector<HotFp8LayerState>& layers) {
    std::array<uint32_t, kHotSkewMaxPerLayer + 1u> n{};
    for (const HotFp8LayerState& st : layers) ++n[std::min<size_t>(st.slots.size(), kHotSkewMaxPerLayer)];
    std::string out;
    for (size_t k = 0u; k < n.size(); ++k) out += (k > 0u ? " " : "") + std::to_string(k) + ":" + std::to_string(n[k]);
    return out;
}

class HotExpertFp8Cache {
public:
    static constexpr uint64_t kRefreshIntervalSteps = 4096ULL;

    void attach_external(const ExternalHotFp8Provider& prov) noexcept {
        external_provider_ = prov;
        if (!initialized_) {
            init_attempted_ = false;
        }
    }

    bool has_external_provider() const noexcept { return external_provider_.valid(); }
    bool is_external() const noexcept { return using_external_; }

    bool want_hot_fp8() const noexcept {
        if (hot_expert_fp8_explicitly_disabled()) return false;
        if (hot_expert_fp8_mib() > 0u) return true;
        if (external_provider_.valid()) {
            if (external_provider_.is_active(external_provider_.ctx)) return true;
            if (external_provider_.is_enabled != nullptr && external_provider_.is_enabled(external_provider_.ctx)) {
                return true;
            }
        }
        return false;
    }

    bool coverage_ok_for(uint32_t n_local, uint32_t min_pct = compact_moe_hot_min_pct()) const noexcept {
        return active() && compact_moe_hot_coverage_ok(k_per_layer(), n_local, min_pct);
    }

    // Returns resident hot-FP8 slot count for a specific layer (supports skew-weighted variable k_L).
    uint32_t layer_k_slots(int32_t lid) const noexcept {
        const HotFp8LayerState* st = layer_state(lid);
        if (st != nullptr) {
            return static_cast<uint32_t>(st->slots.size());
        }
        return active() ? k_per_layer() : 0u;
    }

    // Per-layer hot-expert eligibility (`BANZ_DSV41_COMPACT_MOE_HOT_PER_LAYER=1`):
    // avoids the global all-or-nothing k/n_local < min_pct gate by checking whether THIS layer has
    // active routed hits in the hot bank (either an external skew-weighted provider hit, or per-layer
    // resident coverage >= min_pct, or per-layer hot routed traffic >= min_pct).
    bool layer_hot_eligible(int32_t lid,
                            uint32_t n_local,
                            const uint32_t* tm_counts,
                            uint32_t total_routed_tokens,
                            uint32_t min_pct = compact_moe_hot_min_pct()) const noexcept {
        if (!active() || n_local == 0u || tm_counts == nullptr || total_routed_tokens == 0u) {
            return false;
        }
        const HotFp8LayerState* st = layer_state(lid);
        const uint32_t k_l = layer_k_slots(lid);
        if (st != nullptr && k_l == 0u && !using_external_) return false;
        uint32_t hot_tokens = 0u;
        uint32_t hot_experts_hit = 0u;
        HotFp8ExpertSlot sl{};
        for (uint32_t e = 0u; e < n_local; ++e) {
            const uint32_t c = tm_counts[e];
            if (c == 0u) continue;
            if (lookup_in_layer_slot(st, lid, e, sl) &&
                sl.w1_va != 0ULL && sl.w3_va != 0ULL && sl.w2_va != 0ULL) {
                hot_tokens += c;
                ++hot_experts_hit;
            }
        }
        if (hot_experts_hit == 0u) return false;
        if (using_external_) return true;
        if (min_pct == 0u) return true;
        if (compact_moe_hot_coverage_ok(k_l, n_local, min_pct)) return true;
        return static_cast<uint64_t>(hot_tokens) * 100ULL >=
               static_cast<uint64_t>(total_routed_tokens) * static_cast<uint64_t>(min_pct);
    }

    bool want_hot_fp8_for_tight_m(uint32_t n_local, uint32_t min_pct = compact_moe_hot_min_pct()) const noexcept {
        if (!want_hot_fp8()) return false;
        if (compact_moe_hot_per_layer_on()) return true;
        if (active()) {
            return compact_moe_hot_coverage_ok(k_per_layer(), n_local, min_pct);
        }
        if (external_provider_.valid() && external_provider_.is_active(external_provider_.ctx)) {
            return compact_moe_hot_coverage_ok(external_provider_.k_per_layer(external_provider_.ctx),
                                               n_local, min_pct);
        }
        return true;
    }

    bool active() const noexcept {
        if (using_external_) {
            return initialized_ && external_provider_.valid() &&
                   external_provider_.is_active(external_provider_.ctx) &&
                   external_provider_.k_per_layer(external_provider_.ctx) > 0u;
        }
        return initialized_ && k_per_layer_ > 0u && slab_.valid();
    }

    uint32_t k_per_layer() const noexcept {
        if (using_external_ && external_provider_.valid()) {
            return external_provider_.k_per_layer(external_provider_.ctx);
        }
        return k_per_layer_;
    }

    uint64_t slab_bytes() const noexcept { return using_external_ ? 0ULL : slab_bytes_; }
    uint64_t slab_va() const noexcept { return using_external_ ? 0ULL : slab_.dev_va; }
    bool     using_external() const noexcept { return using_external_; }

    uint64_t populated_slots() const noexcept {
        if (using_external_) {
            return active() ? (static_cast<uint64_t>(layers_.size()) * static_cast<uint64_t>(k_per_layer())) : 0ULL;
        }
        return populated_slots_;
    }

    // Refreshes whose slot copy chain failed and the slots they left empty.
    const HotFp8RefillStats& refill_stats() const noexcept { return refill_stats_; }

    // BANZ_DSV41_HOT_CHAT_FIRST: what the auto hot set leaves free (chat owed plus fixed scratch); 0 keeps 4 GiB.
    // `floor_tokens`: the owner's chat floor that guard keeps, for the lines of later parts (0 where there is none).
    void set_chat_guard(uint64_t bytes, uint64_t floor_tokens = 0u) noexcept {
        chat_guard_        = bytes;
        chat_floor_tokens_ = floor_tokens;
    }
    // What the auto hot set leaves free under it (the chat guard, else auto's 4 GiB): what later parts must keep too.
    uint64_t kept_free() const noexcept {
        return skewed_ ? hot_skew_reserve_bytes(true, chat_guard_) : hot_fp8_reserve_bytes(false, true, chat_guard_);
    }
    uint64_t chat_floor_tokens() const noexcept { return chat_floor_tokens_; }

    // Why this card runs without the hot slots it was asked for, once it has tried to place them; empty: it has them, was
    // not asked, or has not tried yet. A start with second expert copies refuses on it.
    std::string slot_missing() const {
        if (!want_hot_fp8() || !init_attempted_ || active()) return "";
        return refused_.empty() ? "the hot expert set did not start" : refused_;
    }

    void clear(::ge::DirectScalCard& dev) noexcept {
        if (!using_external_ && slab_.valid() && dev.is_open()) {
            dev.free_hbm(slab_);
        }
        slab_            = ::ge::HbmAlloc{};
        slab_bytes_      = 0ULL;
        initialized_     = false;
        init_attempted_  = false;
        refused_.clear();
        using_external_  = false;
        n_local_         = 0u;
        hidden_          = 0u;
        inter_           = 0u;
        k_per_layer_     = 0u;
        steps_recorded_  = 0ULL;
        last_refresh_    = 0ULL;
        populated_slots_ = 0ULL;
        refill_stats_    = HotFp8RefillStats{};
        skewed_          = false;
        skew_pool_       = HotSkewPool{};
        layers_.clear();
        layer_idx_lut_.fill(-1);
    }

    // Slots shared between the layers by use (BANZ_CORE_HOT_SKEW_ALLOC=1); k_per_layer() is then their mean.
    bool     skewed() const noexcept { return skewed_; }
    uint32_t total_slots() const noexcept {
        return skewed_ ? skew_pool_.total : static_cast<uint32_t>(layers_.size()) * k_per_layer_;
    }

    bool ensure_initialized(::ge::DirectScalCard& dev,
                            const CompactMoePlanIndex& pi,
                            uint32_t hidden,
                            uint32_t inter,
                            uint32_t rank,
                            std::string* err) {
        return ensure_initialized(dev, nullptr, nullptr, std::string{}, pi, hidden, inter, rank, 0u, err);
    }

    bool ensure_initialized(::ge::DirectScalCard& dev,
                            void* driver_opt,
                            const LiveStepBuffers* bufs_opt,
                            const std::string& elfs_dir,
                            const CompactMoePlanIndex& pi,
                            uint32_t hidden,
                            uint32_t inter,
                            uint32_t rank,
                            uint32_t world,
                            std::string* err) {
        if (initialized_) return active();
        if (init_attempted_) return false;
        init_attempted_ = true;

        if (hot_expert_fp8_explicitly_disabled() || !pi.use_fp8 || pi.layers.empty() || pi.n_local == 0u ||
            hidden == 0u || inter == 0u) {
            return false;
        }

        const uint64_t mat_bytes = detail::align_up_256(uint64_t(hidden) * uint64_t(inter));
        const uint64_t exp_bytes = hot_fp8_slot_bytes(hidden, inter); // w1 + w3 + w2 in native FP8_143

        // Zero-duplicate shared-bank attachment path: reuse external `VmoeCache::HotFp8Bank` HBM slab!
        if (external_provider_.valid()) {
            if (!external_provider_.is_active(external_provider_.ctx) &&
                external_provider_.ensure_ready != nullptr &&
                driver_opt != nullptr && bufs_opt != nullptr && world > 0u &&
                (external_provider_.is_enabled == nullptr || external_provider_.is_enabled(external_provider_.ctx))) {
                std::string ext_err;
                (void)external_provider_.ensure_ready(external_provider_.ctx, dev, driver_opt, *bufs_opt,
                                                      elfs_dir, rank, world, &ext_err);
            }
            if (external_provider_.is_active(external_provider_.ctx)) {
                const uint32_t ext_k = external_provider_.k_per_layer(external_provider_.ctx);
                if (ext_k > 0u) {
                    std::vector<int32_t> lids;
                    lids.reserve(pi.layers.size());
                    for (const auto& kv : pi.layers) lids.push_back(kv.first);
                    std::sort(lids.begin(), lids.end());

                    std::vector<HotFp8LayerState> ext_layers(lids.size());
                    std::array<int32_t, 128>      ext_lut{};
                    ext_lut.fill(-1);
                    bool views_ok = true;
                    uint64_t ext_total_slots = 0ULL;
                    for (size_t li = 0u; li < lids.size(); ++li) {
                        const int32_t lid = lids[li];
                        HotFp8LayerState& st = ext_layers[li];
                        st.layer_idx = lid;
                        if (external_provider_.layer_view != nullptr) {
                            ExternalHotFp8LayerView view{};
                            const bool got_view = external_provider_.layer_view(external_provider_.ctx, lid, &view);
                            if (!got_view || view.n_local != pi.n_local || view.mat_bytes != mat_bytes) {
                                views_ok = false;
                                break;
                            }
                            if (view.k_slots == 0u) {
                                // Skew-weighted external bank may allocate 0 slots to uniform layers.
                                st.ext_slot_of = nullptr;
                                st.slots.clear();
                            } else {
                                if (!view.valid()) {
                                    views_ok = false;
                                    break;
                                }
                                st.ext_slot_of = view.slot_of;
                                st.slots.resize(view.k_slots);
                                for (uint32_t s = 0u; s < view.k_slots; ++s) {
                                    const uint64_t base = view.w_va + static_cast<uint64_t>(s) * view.slot_bytes;
                                    st.slots[s].local_e = -1;
                                    st.slots[s].w1_va   = base;
                                    st.slots[s].w3_va   = base + view.mat_bytes;
                                    st.slots[s].w2_va   = base + 2ULL * view.mat_bytes;
                                }
                                ext_total_slots += view.k_slots;
                            }
                        } else {
                            ext_total_slots += ext_k;
                        }
                        if (lid >= 0 && static_cast<size_t>(lid) < ext_lut.size()) {
                            ext_lut[static_cast<size_t>(lid)] = static_cast<int32_t>(li);
                        }
                    }
                    if (views_ok) {
                        n_local_         = pi.n_local;
                        hidden_          = hidden;
                        inter_           = inter;
                        k_per_layer_     = ext_k;
                        slab_bytes_      = 0ULL;
                        populated_slots_ = ext_total_slots;
                        layers_          = std::move(ext_layers);
                        layer_idx_lut_   = ext_lut;
                        using_external_  = true;
                        initialized_     = true;
                        if (rank == 0u) {
                            const uint32_t min_pct = compact_moe_hot_min_pct();
                            if (compact_moe_hot_per_layer_on()) {
                                std::fprintf(stderr,
                                             "[INFO] hot_expert_fp8_cache: attached to shared vmoe hot_fp8_bank "
                                             "(per-layer mode ON, total_slots=%llu, avg_k=%u/%u, min=%u%%, 0 MiB dup HBM)\n",
                                             static_cast<unsigned long long>(ext_total_slots), ext_k, n_local_, min_pct);
                            } else if (compact_moe_hot_coverage_ok(ext_k, n_local_, min_pct)) {
                                std::fprintf(stderr,
                                             "[INFO] hot_expert_fp8_cache: attached to shared vmoe hot_fp8_bank "
                                             "(k=%u/%u, min=%u%%, 0 MiB duplicate HBM)\n",
                                             ext_k, n_local_, min_pct);
                            } else {
                                std::fprintf(stderr,
                                             "[INFO] hot_expert_fp8_cache: attached to shared vmoe hot_fp8_bank "
                                             "(k=%u/%u < min=%u%%, Tight-M hot split bypassed, counts forwarded)\n",
                                             ext_k, n_local_, min_pct);
                            }
                        }
                        return true;
                    }
                }
            }
        }

        const uint32_t budget_mib = hot_expert_fp8_mib();
        if (budget_mib == 0u) {
            return false;
        }

        const uint32_t n_layers  = static_cast<uint32_t>(pi.layers.size());
        const bool     is_mtp    = (n_layers <= 8u);
        const bool     is_auto   = (budget_mib == kHotExpertFp8BudgetAuto);
        const uint64_t per_k_b   = exp_bytes * static_cast<uint64_t>(n_layers);
        if (per_k_b == 0ULL) return false;
        if (!is_mtp && skew_asked(rank)) return ensure_skewed(dev, pi, hidden, inter, rank, world, budget_mib, err);

        uint32_t eff_budget_mib = 0u;
        uint32_t k_max          = 0u;
        if (is_auto) {
            if (is_mtp) {
                eff_budget_mib = 1536u;
                const uint64_t budget_b = static_cast<uint64_t>(eff_budget_mib) * 1024ULL * 1024ULL;
                k_max = static_cast<uint32_t>(std::min<uint64_t>(budget_b / per_k_b, pi.n_local));
            } else {
                // Auto-size Backbone to `free_hbm - 4.0 GiB` (leaving strict headroom for VmoeHotFp8 /
                // MtpHotFp8 / b=2048 FP8 scratch / EPLB), capped at ~1/6 of local experts (min 16:
                // 16/96 on EP4, 64/384 on TP4-sharded at 1/4 width = identical HBM ceiling).
                k_max = std::min<uint32_t>(pi.n_local, std::max<uint32_t>(16u, pi.n_local / 6u));
                eff_budget_mib = static_cast<uint32_t>((static_cast<uint64_t>(k_max) * per_k_b) / (1024ULL * 1024ULL));
            }
        } else {
            eff_budget_mib = is_mtp ? std::min<uint32_t>(budget_mib, 1536u) : budget_mib;
            const uint64_t budget_b = static_cast<uint64_t>(eff_budget_mib) * 1024ULL * 1024ULL;
            k_max = static_cast<uint32_t>(std::min<uint64_t>(budget_b / per_k_b, pi.n_local));
        }
        if (k_max == 0u) return false;
        const uint32_t min_cov_pct = compact_moe_hot_per_layer_on() ? 0u : compact_moe_hot_min_pct();
        if (!compact_moe_hot_coverage_ok(k_max, pi.n_local, min_cov_pct)) {
            if (rank == 0u) {
                std::fprintf(stderr,
                             "[INFO] compact_moe: standalone hot_fp8 k_max=%u/%u below min=%u%%; skipped\n",
                             k_max, pi.n_local, min_cov_pct);
            }
            return false;
        }

        // Reserve an HBM safety floor before allocating the optional hot-expert FP8 cache so
        // large prefill buckets (b=2048 FP8 scratch), VmoeHotFp8/MtpHotFp8, and EPLB never OOM.
        // Auto backbone reserves 4.0 GiB (BANZ_DSV41_HOT_CHAT_FIRST: the chat owed plus the fixed scratch); explicit
        // numeric backbone reserves 3.5 GiB; MTP reserves 512 MiB.
        const uint64_t reserve_bytes = hot_fp8_reserve_bytes(is_mtp, is_auto, chat_guard_);
        ::ge::HbmAlloc reserve_guard = dev.alloc_hbm(reserve_bytes, nullptr);
        std::string aerr;
        uint32_t k = k_max;
        if (reserve_guard.valid()) {
            if (is_auto && !is_mtp && k_max > 2u) {
                // Binary search largest k in [1..k_max] fitting inside `free_hbm - 4.0 GiB`
                // (freeing each probe before the next so probing never fragments HBM).
                uint32_t lo = 1u, hi = k_max, best_k = 0u;
                while (lo <= hi) {
                    const uint32_t mid = lo + ((hi - lo) >> 1u);
                    ::ge::HbmAlloc probe = dev.alloc_hbm(static_cast<uint64_t>(mid) * per_k_b, nullptr);
                    if (probe.valid()) {
                        dev.free_hbm(probe);
                        best_k = mid;
                        lo     = mid + 1u;
                    } else {
                        if (mid <= 1u) break;
                        hi = mid - 1u;
                    }
                }
                k = best_k;
            }
            while (k > 0u && compact_moe_hot_coverage_ok(k, pi.n_local, min_cov_pct)) {
                const uint64_t bytes = static_cast<uint64_t>(k) * per_k_b;
                slab_ = dev.alloc_hbm(bytes, &aerr);
                if (slab_.valid()) {
                    slab_bytes_ = bytes;
                    break;
                }
                --k;
            }
            if (!slab_.valid() && k > 0u) {
                aerr = "coverage below BANZ_DSV41_COMPACT_MOE_HOT_MIN_PCT=" + std::to_string(min_cov_pct) + "%";
                k = 0u;
            }
            dev.free_hbm(reserve_guard);
        } else {
            aerr = is_mtp ? "insufficient HBM headroom (<512 MiB free for MTP hot_fp8)"
                          : (is_auto ? "insufficient HBM headroom (<4.0 GiB free for auto backbone hot_fp8)"
                                     : "insufficient HBM headroom (<3.5 GiB free for b=2048 FP8/EPLB)");
            if (is_auto && chat_guard_ > 0u) {
                aerr = "insufficient HBM headroom for the chat owed plus the fixed scratch";
            }
            k = 0u;
        }
        if (!slab_.valid() || k == 0u) {
            if (rank == 0u) {
                if (is_auto) {
                    std::fprintf(stderr,
                                 "[WARN] compact_moe: BANZ_DSV41_HOT_EXPERT_FP8_MIB=auto (layers=%u) HBM alloc failed (%s); disabled\n",
                                 n_layers, aerr.c_str());
                } else {
                    std::fprintf(stderr,
                                 "[WARN] compact_moe: BANZ_DSV41_HOT_EXPERT_FP8_MIB=%u (eff=%u, layers=%u) HBM alloc failed (%s); disabled\n",
                                 budget_mib, eff_budget_mib, n_layers, aerr.c_str());
                }
            }
            refused_ = aerr.empty() ? "no slot fits" : aerr;
            if (err != nullptr) *err = aerr;
            return false;
        }

        n_local_     = pi.n_local;
        hidden_      = hidden;
        inter_       = inter;
        k_per_layer_ = k;
        layer_idx_lut_.fill(-1);

        std::vector<int32_t> lids;
        lids.reserve(pi.layers.size());
        for (const auto& kv : pi.layers) lids.push_back(kv.first);
        std::sort(lids.begin(), lids.end());

        layers_.clear();
        layers_.resize(lids.size());
        uint64_t cur_va = slab_.dev_va;
        for (size_t li = 0u; li < lids.size(); ++li) {
            const int32_t lid = lids[li];
            HotFp8LayerState& st = layers_[li];
            st.layer_idx = lid;
            st.slot_of_expert.assign(n_local_, static_cast<int16_t>(-1));
            st.hit_counts.assign(n_local_, 0ULL);
            st.decode_score.assign(n_local_, 0ULL);
            st.slots.resize(k_per_layer_);
            for (uint32_t s = 0u; s < k_per_layer_; ++s) {
                st.slots[s].local_e = -1;
                st.slots[s].w1_va   = cur_va; cur_va += mat_bytes;
                st.slots[s].w3_va   = cur_va; cur_va += mat_bytes;
                st.slots[s].w2_va   = cur_va; cur_va += mat_bytes;
            }
            if (lid >= 0 && static_cast<size_t>(lid) < layer_idx_lut_.size()) {
                layer_idx_lut_[static_cast<size_t>(lid)] = static_cast<int32_t>(li);
            }
        }
        initialized_ = true;

        // If warmup == 0, pre-populate local experts 0..k-1 statically at boot.
        if (hot_expert_fp8_warmup_steps() == 0u) {
            std::string perr;
            if (!refresh_all_layers(dev, pi, /*force_fill_empty=*/true, rank, &perr) && rank == 0u) {
                std::fprintf(stderr, "[WARN] compact_moe: hot_fp8 boot prefill failed (%s)\n", perr.c_str());
            }
        }

        if (rank == 0u) {
            if (is_auto) {
                std::fprintf(stderr,
                             "[INFO] hot_expert_fp8_cache: enabled (budget=auto, alloc=%.1f MiB, "
                             "reserve=%.1f GiB, k=%u/%u experts/layer x %u layers = %u slots, warmup=%u steps)\n",
                             static_cast<double>(slab_bytes_) / (1024.0 * 1024.0),
                             static_cast<double>(reserve_bytes) / (1024.0 * 1024.0 * 1024.0),
                             k_per_layer_, n_local_, n_layers, k_per_layer_ * n_layers,
                             hot_expert_fp8_warmup_steps());
            } else {
                std::fprintf(stderr,
                             "[INFO] hot_expert_fp8_cache: enabled (budget=%u MiB, alloc=%.1f MiB, "
                             "k=%u/%u experts/layer x %u layers = %u slots, warmup=%u steps)\n",
                             eff_budget_mib, static_cast<double>(slab_bytes_) / (1024.0 * 1024.0),
                             k_per_layer_, n_local_, n_layers, k_per_layer_ * n_layers,
                             hot_expert_fp8_warmup_steps());
            }
        }
        return true;
    }

    // ensure_initialized with skewed slots, once a call: `Dev` is the card, or a stand in for host tests.
    template <class Dev>
    bool ensure_skewed(Dev& dev, const CompactMoePlanIndex& pi, uint32_t hidden, uint32_t inter, uint32_t rank,
                       uint32_t world, uint32_t budget_mib, std::string* err) {
        if (initialized_ || pi.layers.empty() || pi.n_local == 0u || hidden == 0u || inter == 0u) return active();
        init_attempted_           = true;
        const bool     is_auto    = budget_mib == kHotExpertFp8BudgetAuto;
        const uint64_t slot_bytes = hot_fp8_slot_bytes(hidden, inter);
        const uint64_t reserve    = hot_skew_reserve_bytes(is_auto, chat_guard_);
        const uint32_t most       = hot_skew_most_slots(budget_mib, slot_bytes, pi.layers.size(), pi.n_local);
        const uint32_t slots      = hot_skew_place(dev, reserve, slot_bytes, most, slab_, refused_);
        if (slots == 0u) {
            if (rank == 0u) std::fprintf(stderr, "[WARN] hot_expert_fp8_cache: skewed slots off: %s\n", refused_.c_str());
            if (err != nullptr) *err = refused_;
            return false;
        }
        slab_bytes_  = slots * slot_bytes;
        n_local_     = pi.n_local;
        hidden_      = hidden;
        inter_       = inter;
        k_per_layer_ = std::max<uint32_t>(1u, slots / static_cast<uint32_t>(pi.layers.size()));
        skewed_      = true;
        index_layers(pi);
        hot_skew_cut(skew_pool_, slab_.dev_va, slots, slot_bytes / 3ULL);
        load_skew_prior(rank, world);
        initialized_ = true;
        if (rank == 0u) {
            std::fprintf(stderr,
                         "[INFO] hot_expert_fp8_cache: enabled (skewed, budget=%s, alloc=%.1f MiB, reserve=%.2f GiB, %u "
                         "slots over %zu layers, 0 to %u a layer, list order %s, warmup=%u steps)\n",
                         is_auto ? "auto" : (std::to_string(budget_mib) + " MiB").c_str(),
                         static_cast<double>(slab_bytes_) / (1024.0 * 1024.0),
                         static_cast<double>(reserve) / (1024.0 * 1024.0 * 1024.0), slots, layers_.size(),
                         kHotSkewMaxPerLayer, skew_pool_.prior.empty() ? "off" : "on", hot_expert_fp8_warmup_steps());
        }
        std::string perr;
        if (hot_expert_fp8_warmup_steps() == 0u && !refresh_all_layers(dev, pi, true, rank, &perr) && rank == 0u) {
            std::fprintf(stderr, "[WARN] compact_moe: hot_fp8 boot prefill failed (%s)\n", perr.c_str());
        }
        return true;
    }

    inline const HotFp8LayerState* layer_state(int32_t lid) const noexcept {
        if (!active() || lid < 0 || static_cast<size_t>(lid) >= layer_idx_lut_.size()) {
            return nullptr;
        }
        const int32_t li = layer_idx_lut_[static_cast<size_t>(lid)];
        return (li >= 0) ? &layers_[static_cast<size_t>(li)] : nullptr;
    }

    inline const HotFp8ExpertSlot* lookup_in_layer(const HotFp8LayerState* st, uint32_t local_e) const noexcept {
        if (st == nullptr || local_e >= n_local_) return nullptr;
        if (st->ext_slot_of != nullptr) {
            const int32_t slot_idx = st->ext_slot_of[local_e];
            return (slot_idx >= 0 && static_cast<uint32_t>(slot_idx) < st->slots.size())
                       ? &st->slots[static_cast<size_t>(slot_idx)]
                       : nullptr;
        }
        if (local_e >= st->slot_of_expert.size()) return nullptr;
        const int16_t slot_idx = st->slot_of_expert[local_e];
        return (slot_idx >= 0 && static_cast<size_t>(slot_idx) < st->slots.size())
                   ? &st->slots[static_cast<size_t>(slot_idx)]
                   : nullptr;
    }

    inline const HotFp8ExpertSlot* lookup(int32_t lid, uint32_t local_e) const noexcept {
        return lookup_in_layer(layer_state(lid), local_e);
    }

    // By-value lookup supporting both zero-overhead direct `ext_slot_of` / standalone array indexing
    // and callback-only external providers without `layer_view`.
    inline bool lookup_in_layer_slot(const HotFp8LayerState* st, int32_t lid, uint32_t local_e,
                                     HotFp8ExpertSlot& out) const noexcept {
        if (local_e >= n_local_) return false;
        if (st != nullptr) {
            if (st->ext_slot_of != nullptr) {
                const int32_t slot_idx = st->ext_slot_of[local_e];
                if (slot_idx >= 0 && static_cast<uint32_t>(slot_idx) < st->slots.size()) {
                    out         = st->slots[static_cast<size_t>(slot_idx)];
                    out.local_e = static_cast<int32_t>(local_e);
                    return true;
                }
                return false;
            }
            if (!using_external_) {
                if (local_e >= st->slot_of_expert.size()) return false;
                const int16_t slot_idx = st->slot_of_expert[local_e];
                if (slot_idx >= 0 && static_cast<size_t>(slot_idx) < st->slots.size()) {
                    out = st->slots[static_cast<size_t>(slot_idx)];
                    return true;
                }
                return false;
            }
        }
        if (using_external_ && external_provider_.valid()) {
            return external_provider_.lookup(external_provider_.ctx, lid, local_e, &out);
        }
        return false;
    }

    inline bool lookup_slot(int32_t lid, uint32_t local_e, HotFp8ExpertSlot& out) const noexcept {
        return lookup_in_layer_slot(layer_state(lid), lid, local_e, out);
    }

    void record_layer_counts(int32_t lid, const uint32_t* counts, uint32_t n_local) noexcept {
        if (!initialized_ || counts == nullptr) return;
        if (using_external_) {
            if (active() && external_provider_.record_layer_counts != nullptr) {
                external_provider_.record_layer_counts(external_provider_.ctx, lid, counts, n_local);
            }
            return;
        }
        if (lid < 0 || static_cast<size_t>(lid) >= layer_idx_lut_.size()) {
            return;
        }
        const int32_t li = layer_idx_lut_[static_cast<size_t>(lid)];
        if (li < 0) return;
        HotFp8LayerState& st = layers_[static_cast<size_t>(li)];
        const uint32_t n = std::min(n_local, n_local_);
        for (uint32_t e = 0u; e < n; ++e) {
            st.hit_counts[e] += counts[e];
        }
        if (decode_interval() == 0u) return;
        if (!retain_) return add_hot_presence(st.decode_score.data(), counts, n);
        if (st.last_active.size() != n_local_) st.last_active.assign(n_local_, 0u);
        add_hot_retained(st.decode_score.data(), st.last_active.data(), counts, n);
    }

    void on_step_complete() noexcept {
        if (!initialized_) return;
        if (using_external_) {
            if (active() && external_provider_.on_step_complete != nullptr) {
                external_provider_.on_step_complete(external_provider_.ctx);
            }
            return;
        }
        ++steps_recorded_;
    }

    bool maybe_refresh_at_step_start(::ge::DirectScalCard& dev,
                                     const CompactMoePlanIndex& pi,
                                     uint32_t rank,
                                     std::string* err) {
        if (!initialized_) return true;
        if (using_external_) {
            if (!active()) return true;
            if (external_provider_.maybe_adapt != nullptr) {
                return external_provider_.maybe_adapt(external_provider_.ctx, dev, rank, err);
            }
            return true;
        }
        return refresh_if_due(dev, pi, rank, err);
    }

    // The refresh of this cache's own slots where one is due.
    template <class Dev>
    bool refresh_if_due(Dev& dev, const CompactMoePlanIndex& pi, uint32_t rank, std::string* err) {
        if (!initialized_ || using_external_) return true;
        const uint32_t warmup = hot_expert_fp8_warmup_steps();
        if (warmup == 0u && populated_slots_ > 0ULL &&
            (steps_recorded_ < last_refresh_ + refresh_interval())) {
            return true;
        }
        const bool need_initial = (populated_slots_ == 0ULL && steps_recorded_ >= warmup);
        const bool need_periodic = (populated_slots_ > 0ULL &&
                                    steps_recorded_ >= last_refresh_ + refresh_interval());
        if (!need_initial && !need_periodic) return true;
        last_refresh_ = steps_recorded_;
        return refresh_all_layers(dev, pi, /*force_fill_empty=*/need_initial, rank, err);
    }

    // Presence scores with the retention half unit (hot_decode.hpp); off, the scores and the interval of the flags.
    void set_retention(bool on) noexcept {
        retain_          = on;
        retain_interval_ = hot_retain_interval(cm_hot_decode_text(), cm_hot_decode_interval(), on);
    }
    bool     retention() const noexcept { return retain_; }
    uint32_t decode_interval() const noexcept { return retain_ ? retain_interval_ : cm_hot_decode_interval(); }

private:
    // Skewed slots need the per layer choice: with one choice for all layers their mean is what counts.
    static bool skew_asked(uint32_t rank) {
        if (!hot_budget::skew_on()) return false;
        if (compact_moe_hot_per_layer_on()) return true;
        if (rank == 0u) {
            std::fprintf(stderr, "[WARN] %s=1 needs the hot choice a layer (COMPACT_MOE_HOT_PER_LAYER=1); even slots stay\n",
                         hot_budget::kEnvSkew);
        }
        return false;
    }

    // Every layer of the plan in order, with no slots yet.
    void index_layers(const CompactMoePlanIndex& pi) {
        std::vector<int32_t> lids;
        lids.reserve(pi.layers.size());
        for (const auto& kv : pi.layers) lids.push_back(kv.first);
        std::sort(lids.begin(), lids.end());
        layer_idx_lut_.fill(-1);
        layers_.clear();
        layers_.resize(lids.size());
        for (size_t li = 0u; li < lids.size(); ++li) {
            HotFp8LayerState& st = layers_[li];
            st.layer_idx         = lids[li];
            st.slot_of_expert.assign(n_local_, static_cast<int16_t>(-1));
            st.hit_counts.assign(n_local_, 0ULL);
            st.decode_score.assign(n_local_, 0ULL);
            if (st.layer_idx >= 0 && static_cast<size_t>(st.layer_idx) < layer_idx_lut_.size()) {
                layer_idx_lut_[static_cast<size_t>(st.layer_idx)] = static_cast<int32_t>(li);
            }
        }
    }

    // The order of BANZ_CORE_HOLDER_LIST where it is loaded for this expert set.
    void load_skew_prior(uint32_t rank, uint32_t world) {
        HolderState state = HolderState::kOff;
        std::string why;
        const auto  table = world > 1u ? shared_holder_table(static_cast<uint32_t>(layers_.size()), n_local_ * world,
                                                             world, state, why)
                                       : nullptr;
        if (table != nullptr) skew_pool_.prior = hot_skew_prior(*table, layers_, rank, n_local_);
    }

    uint64_t refresh_interval() const noexcept { return hot_refresh_interval(decode_interval(), kRefreshIntervalSteps); }

    void halve_decode_scores() noexcept {
        if (decode_interval() == 0u) return;
        for (HotFp8LayerState& st : layers_) {
            halve_hot_scores(st.decode_score.data(), static_cast<uint32_t>(st.decode_score.size()));
        }
    }

    // Copies the chosen experts into their slots (hot_fp8_refill_layers): a slot is published only after the chain
    // copying it completed; a failed chain leaves its slots empty, is counted and fails the refresh.
    template <class Dev>
    bool refresh_all_layers(Dev& dev,
                            const CompactMoePlanIndex& pi,
                            bool force_fill_empty,
                            uint32_t rank,
                            std::string* err) {
        // Ensure all prior GPU work reading cached HBM slots has finished before overwriting any slot.
        if (populated_slots_ > 0ULL && !dev.wait_chain(err, 5000.0)) return false;

        const auto t0 = std::chrono::steady_clock::now();
        ::ge::ChainBuildOptions opts{};
        opts.in_chain_sob_reset           = true;
        opts.enable_qman_delta_compaction = false;
        opts.enable_qman_compaction       = true;
        auto launch = [&](const std::vector<::ge::ChainOpSpec>& ops) {
            return dev.launch_temp_chain_sync(ops, opts, err, 10000.0);
        };
        // Step presence when BANZ_DSV41_CM_HOT_DECODE is on; the initial fill keeps the warmup's token counts.
        const bool decode = decode_interval() != 0u && !force_fill_empty;
        const HotFp8RefillResult r =
            skewed_ ? hot_skew_refill_layers(layers_, skew_pool_, pi, n_local_, decode, launch)
                    : hot_fp8_refill_layers(layers_, pi, n_local_, k_per_layer_, force_fill_empty, decode, launch);
        populated_slots_ = hot_fp8_populated(layers_);
        refill_stats_.note(r);
        if (!r.ok) {
            if (rank == 0u) {
                std::fprintf(stderr,
                             "[WARN] hot_expert_fp8_cache: a slot copy chain failed; %u slots left empty (cold "
                             "path), %u published (failures=%llu, empty slots so far=%llu)\n",
                             r.dropped, r.published, static_cast<unsigned long long>(refill_stats_.failures),
                             static_cast<unsigned long long>(refill_stats_.dropped_slots));
            }
            return false;
        }
        halve_decode_scores();
        if (r.published > 0u && rank == 0u) {
            const double ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            std::fprintf(stderr,
                         "[INFO] hot_expert_fp8_cache: populated %u expert slots (%llu/%u active) in %.1f ms%s\n",
                         r.published, static_cast<unsigned long long>(populated_slots_), total_slots(), ms,
                         skewed_ ? (", layers by slots " + hot_skew_spread(layers_)).c_str() : "");
        }
        return true;
    }

    ::ge::HbmAlloc                slab_{};
    uint64_t                      slab_bytes_      = 0ULL;
    bool                          initialized_     = false;
    bool                          init_attempted_  = false;
    std::string                   refused_;  // why the slots were not placed
    bool                          using_external_  = false;
    ExternalHotFp8Provider        external_provider_{};
    uint32_t                      n_local_         = 0u;
    uint32_t                      hidden_          = 0u;
    uint32_t                      inter_           = 0u;
    uint32_t                      k_per_layer_     = 0u;
    uint64_t                      steps_recorded_  = 0ULL;
    uint64_t                      last_refresh_    = 0ULL;
    uint64_t                      populated_slots_ = 0ULL;
    HotFp8RefillStats             refill_stats_{};
    uint64_t                      chat_guard_      = 0ULL;
    uint64_t                      chat_floor_tokens_ = 0ULL;
    bool                          retain_          = false;
    uint32_t                      retain_interval_ = 0u;
    bool                          skewed_          = false;
    HotSkewPool                   skew_pool_;
    std::vector<HotFp8LayerState> layers_;
    std::array<int32_t, 128>      layer_idx_lut_{};
};

} // namespace banz::core::experts
