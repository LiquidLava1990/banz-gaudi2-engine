// Core step chain: the single chain sum. The layers of one decode step and the sums between the cards after each
// layer's attention and FFN run as one unbroken chain (or a few, split at host hooks), each sum as an in-chain op on
// TPC 0:
//   1. waits on the sublayer's last ops (the plan's producer SOB slot) through mon_tpc[0] and FENCE(3),
//   2. rings the NIC doorbells (2x32-bit QMAN MSG_LONG, dw0 then dw1),
//   3. arms mon_tpc[0] on the receive SOB of its ring bank and stalls on FENCE(3), then resets that SOB,
//   4. signals the plan's reduce SOB slot, after which banz_roce_reduce_bf16 sums the parts in rank order inside the
//      same chain and signals the done slot.
// Everything the chain depends on comes from a plan the caller hands in (SumChainPlan: card count, the sums of a
// step, the SOB slots, the buffers, the reduce kernel), the card's binding (SumChainCard: endpoints, ring SOBs,
// callbacks) and the model's layer breaks (SumChainLayer). Works for 2, 4 and 8 cards and refuses any other count;
// one card has no sum. The model builds its sublayer ops, rewrites its own sentinels and keeps its chain. Header only.
#pragma once

#include "banz/core/chain/ecb_scan.hpp"
#include "banz/direct_roce_nic.hpp"
#include "banz/hw_direct_scal.hpp"
#include "banz/roce_inchain_doorbell.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace banz::core::chain {

inline constexpr uint32_t kSumChainMaxCards     = ::ge::kMaxWorldSize;                  // 8
inline constexpr uint32_t kSumChainRingBanks    = 128u;                                 // receive SOB banks a card has
inline constexpr uint32_t kSumChainMaxDoorbells = ::ge::RoceInChainArOpSpec::kMaxDoorbells;
inline constexpr uint32_t kSumChainTpcSobSlots  = 16u;                                  // ChainSyncConfig::tpc_sobs
inline constexpr uint32_t kSumChainMaxSlots     = 128u;                                 // sums in one chain at most

// True for the card counts the chain sums for. One card has no sum; other counts are refused.
inline constexpr bool sum_chain_cards_ok(uint32_t cards) noexcept {
    return cards == 2u || cards == 4u || cards == 8u;
}

// The chain's explicit TPC SOB slots the sums use; the caller picks them clear of its own sublayers' slots.
struct SumChainSobs {
    int32_t ar_wait = -1;  // the sum op signals it, the reduce kernel waits on it
    int32_t done    = -1;  // the sum is ready: wakes the next sublayer
    int32_t prod    = -1;  // a sublayer's last TPC ops signal it; the sum op waits on it

    bool valid(std::string* err) const noexcept {
        const auto in_range = [](int32_t s) { return s >= 0 && s < static_cast<int32_t>(kSumChainTpcSobSlots); };
        if (!in_range(ar_wait) || !in_range(done) || !in_range(prod)) {
            if (err != nullptr) *err = "sum chain: every SOB slot of the plan must be in 0..15";
            return false;
        }
        if (ar_wait == done || ar_wait == prod || done == prod) {
            if (err != nullptr) *err = "sum chain: the plan's three SOB slots must differ";
            return false;
        }
        return true;
    }
    uint32_t bit(int32_t slot) const noexcept { return 1u << static_cast<uint32_t>(slot); }
};

// Where one sum reads its part and writes the total on this card.
struct SumChainBuffer {
    uint64_t src_va = 0ULL;
    uint64_t dst_va = 0ULL;
};

// The resident banz_roce_reduce_bf16 kernel.
struct SumChainReduceKernel {
    uint64_t hbm_va    = 0ULL;
    uint64_t code_hash = 0ULL;
    bool     small_vlm = false;
    bool     valid() const noexcept { return hbm_va != 0ULL; }
};

// The plan the model's spec or caller hands in. Two sums a layer: after the attention (point 0) and after the
// FFN (point 1).
struct SumChainPlan {
    uint32_t                      world_size    = 0u;  // cards: 2, 4 or 8
    uint32_t                      sums_per_step = 0u;  // the sums of one step, all layers
    uint32_t                      max_rows      = 0u;  // rows a step at most
    uint32_t                      ring_banks    = 0u;  // receive SOB banks the sums cycle through (<= 128)
    uint32_t                      max_sum_bytes = 0u;  // wire bytes of one sum at most (the ring slot)
    uint32_t                      sum_elems     = 0u;  // BF16 values one sum moves (rows x width)
    uint32_t                      num_tpc       = 0u;  // TPC engines the reduce kernel spans
    SumChainSobs                  sobs{};
    std::array<SumChainBuffer, 2> point{};
    SumChainReduceKernel          reduce{};

    bool valid(std::string* err) const noexcept {
        if (!sum_chain_cards_ok(world_size)) {
            if (err != nullptr) {
                *err = "sum chain: " + std::to_string(world_size) +
                       " cards; the chain sums for 2, 4 or 8 cards (one card has no sum)";
            }
            return false;
        }
        if (sums_per_step == 0u || max_rows == 0u || ring_banks == 0u || ring_banks > kSumChainRingBanks ||
            max_sum_bytes == 0u) {
            if (err != nullptr) *err = "sum chain: the plan needs sums, rows, 1..128 ring banks and a slot size";
            return false;
        }
        return sobs.valid(err);
    }
};

// What the card side fills in for one rank before the chain is built.
struct SumChainSlotPatch {
    uint32_t                                     bank          = 0u;
    uint16_t                                     rx_sob_id     = 0u;
    uint16_t                                     wait_target   = 0u;
    uint64_t                                     rx_sob_lbw64  = 0ULL;
    uint32_t                                     num_doorbells = 0u;
    std::array<uint32_t, kSumChainMaxDoorbells>  dw0{};
    std::array<uint64_t, kSumChainMaxCards>      rank_rx_va{};
};

// The card's binding: endpoints, the receive SOB ring and the callbacks that stage the sends each step.
struct SumChainCard {
    uint32_t rank                    = 0u;
    uint32_t world_size              = 0u;
    uint32_t sm_dcore                = 1u;
    uint32_t provisioned_links       = 0u;
    uint32_t single_link_bytes       = 65536u;
    bool     small_ring128_ready     = false;
    bool     tx_sync_cfg             = true;
    bool     has_rwq                 = false;
    uint32_t num_endpoints           = 0u;
    uint32_t min_fifo_usable_credits = 0u;  // > 0: caps each chain at this many sums
    std::array<uint64_t, kSumChainMaxDoorbells> ep_db_fifo_lbw64{};
    std::array<uint32_t, kSumChainMaxDoorbells> ep_db_dw1{};
    std::array<uint16_t, kSumChainRingBanks>    small_sob_id{};
    std::array<uint64_t, kSumChainRingBanks>    small_sob_lbw64{};
    uint64_t small_rx_peer_stride_bytes = 65536ULL;

    // Stages the sends of `num_ars` sums and returns their patches.
    using PrepareBatchFn = std::function<bool(const uint64_t* src_vas, const uint64_t* dst_vas, uint32_t num_ars,
                                              size_t elems_bf16, std::vector<SumChainSlotPatch>& out_patches, std::string* err)>;
    // Records the submitted chain's target for the banks it used (optional).
    using CommitTargetFn = std::function<void(const std::vector<SumChainSlotPatch>& patches)>;
    // Tells the peers at once when a launch fails (optional).
    using AbortCollectiveFn = std::function<void(const std::string& reason)>;

    PrepareBatchFn    prepare_batch_fn;
    CommitTargetFn    commit_target_fn;
    AbortCollectiveFn abort_collective_fn;

    bool valid(std::string* err = nullptr) const noexcept {
        if (!small_ring128_ready) {
            if (err != nullptr) *err = "sum chain: requires small_ring128_ready";
            return false;
        }
        if (!sum_chain_cards_ok(world_size) || rank >= world_size) {
            if (err != nullptr) *err = "sum chain: requires 2, 4 or 8 cards and a rank below the card count";
            return false;
        }
        const uint32_t peers = world_size - 1u;
        if (provisioned_links == 0u || num_endpoints < peers || num_endpoints > kSumChainMaxDoorbells) {
            if (err != nullptr) *err = "sum chain: invalid provisioned_links or num_endpoints";
            return false;
        }
        if (!prepare_batch_fn) {
            if (err != nullptr) *err = "sum chain: missing prepare_batch_fn callback";
            return false;
        }
        for (uint32_t i = 0u; i < peers; ++i) {
            if (ep_db_fifo_lbw64[i] == 0ULL || ep_db_dw1[i] == 0u) {
                if (err != nullptr) *err = "sum chain: missing endpoint LBW doorbell or dw1";
                return false;
            }
        }
        return true;
    }
};

// ---------------------------------------------------------------------------
// Sentinel addresses the chain's ops carry until the step patches them (bands above the per expert sentinels):
//   layer A and B (64 layers each), one reduce slot a sum and rank (128 x cards).
// ---------------------------------------------------------------------------
inline constexpr uint64_t kSumChainSentinelStride    = 0x0000000001000000ULL;  // 16 MiB
inline constexpr uint64_t kSumChainSentinelMaxDelta  = 0x0000000000400000ULL;  // 4 MiB addend window
inline constexpr uint64_t kSumChainLayerASentinel    = 0x0000D58000000000ULL;
inline constexpr uint64_t kSumChainLayerBSentinel    = 0x0000D58400000000ULL;
inline constexpr uint64_t kSumChainReduceSentinel    = 0x0000D59000000000ULL;
inline constexpr uint32_t kSumChainLayerBand         = 64u;

inline constexpr uint64_t make_sum_layer_a_sentinel(uint32_t layer) noexcept {
    return kSumChainLayerASentinel + static_cast<uint64_t>(layer) * kSumChainSentinelStride;
}
inline constexpr uint64_t make_sum_layer_b_sentinel(uint32_t layer) noexcept {
    return kSumChainLayerBSentinel + static_cast<uint64_t>(layer) * kSumChainSentinelStride;
}
inline constexpr uint64_t make_sum_reduce_sentinel(uint32_t slot, uint32_t rank, uint32_t world_size) noexcept {
    const uint64_t idx = static_cast<uint64_t>(slot) * world_size + rank;
    return kSumChainReduceSentinel + idx * kSumChainSentinelStride;
}

enum class SumChainPatchKind : uint8_t {
    kLayerA   = 0u,  // per layer address A (`index` = layer)
    kLayerB   = 1u,  // per layer address B (`index` = layer)
    kArReduce = 3u,  // per sum reduce slot (`index` = slot, `sub` = rank)
};

struct SumChainVaSite {
    SumChainPatchKind kind      = SumChainPatchKind::kLayerA;
    uint32_t          offset_lo = kChainInvalidOffset;
    uint32_t          offset_hi = kChainInvalidOffset;
    int64_t           addend    = 0LL;
    uint16_t          index     = 0u;
    uint8_t           sub       = 0u;
};

// Sentinel codec for the core image scanner: TPC tensor addresses in the three bands; no SRF sites.
struct SumChainCodec {
    using Site = SumChainVaSite;
    uint32_t world_size = 0u;

    bool srf(uint32_t, uint32_t, Site&) const noexcept { return false; }

    bool va(uint64_t va, uint32_t off_lo, uint32_t off_hi, Site& out) const noexcept {
        if (band(va, kSumChainLayerASentinel, kSumChainLayerBand, SumChainPatchKind::kLayerA, 1u, out) ||
            band(va, kSumChainLayerBSentinel, kSumChainLayerBand, SumChainPatchKind::kLayerB, 1u, out) ||
            band(va, kSumChainReduceSentinel, kSumChainMaxSlots * world_size, SumChainPatchKind::kArReduce,
                 world_size, out)) {
            out.offset_lo = off_lo;
            out.offset_hi = off_hi;
            return true;
        }
        return false;
    }

  private:
    static bool band(uint64_t va, uint64_t base, uint32_t count, SumChainPatchKind kind, uint32_t per_index,
                     Site& out) noexcept {
        if (va < base || per_index == 0u) return false;
        const uint64_t idx = (va - base) / kSumChainSentinelStride;
        const uint64_t rem = (va - base) % kSumChainSentinelStride;
        if (idx >= count || rem > kSumChainSentinelMaxDelta) return false;
        out.kind   = kind;
        out.addend = static_cast<int64_t>(rem);
        out.index  = static_cast<uint16_t>(idx / per_index);
        out.sub    = static_cast<uint8_t>(idx % per_index);
        return true;
    }
};

// Every sentinel site of a compiled TPC image (core scanner, sum chain codec).
inline bool scan_sum_chain_sites(const std::vector<uint8_t>& img, uint16_t stat_chunks, uint16_t eng_off_chunks,
                                 uint32_t num_engines, uint32_t world_size, std::vector<SumChainVaSite>& out_sites,
                                 std::string* err = nullptr) {
    const SumChainCodec codec{world_size};
    return scan_ecb_image_for_patches(img, stat_chunks, eng_off_chunks, num_engines, /*is_mme=*/false, codec,
                                      out_sites, err);
}

// ---------------------------------------------------------------------------
// The steps of a chain and their segments
// ---------------------------------------------------------------------------
enum class SumChainStepKind : uint8_t {
    kAttnFull    = 0u,  // the layer's attention in one piece
    kAttnPre     = 1u,  // the half before a host hook
    kAttnPost    = 2u,  // the half after it
    kAttnAr      = 3u,  // the sum after the attention
    kFfn         = 4u,  // the layer's FFN
    kFfnAr       = 5u,  // the sum after the FFN
};

struct SumChainStepEntry {
    SumChainStepKind kind     = SumChainStepKind::kAttnFull;
    uint32_t         layer_id = 0u;
    uint32_t         ar_slot  = 0u;  // sums: index inside the segment
};

// Host work between two segments.
enum class SumChainHookKind : uint8_t {
    kNone       = 0u,
    kLayerStart = 1u,  // before the layer starts
    kAfterAttn  = 2u,  // after the layer's attention (or its first half)
    kAfterSum   = 3u,  // after the attention sum, before the FFN
};

struct SumChainHookEvent {
    SumChainHookKind kind     = SumChainHookKind::kNone;
    uint32_t         layer_id = 0u;
};

// Where a layer breaks the chain, from the model's topology.
struct SumChainLayer {
    bool starts_segment  = false;  // a kLayerStart hook runs before it
    bool split_attn      = false;  // its attention runs in two halves around a host hook
    bool hook_after_attn = false;  // a kAfterAttn hook runs after its attention
    bool hook_after_sum  = false;  // a kAfterSum hook runs after its attention sum
};

struct SumChainPlannedSegment {
    std::vector<SumChainHookEvent> pre_hooks;
    std::vector<SumChainStepEntry> steps;
};

// The sites that hold a layer's address, first in va_sites (gather_layer_sites). A layer seldom moves, so a step that
// brings the addresses `image` already has writes the sums' sites only. Ungathered: every site is written every step.
struct SumChainLayerSites {
    struct Layer {
        SumChainPatchKind kind  = SumChainPatchKind::kLayerA;
        uint32_t          index = 0u;
        uint64_t          va    = 0ULL;
    };
    std::vector<Layer> layers;
    size_t             sites = 0u;
    const uint8_t*     image = nullptr;  // holds `layers` as they are here
};

// One compiled segment's sum facts (the model's segment adds its chain and counters).
struct SumChainSegment {
    std::vector<SumChainHookEvent>                  pre_hooks;
    std::vector<SumChainStepEntry>                  steps;
    std::vector<uint64_t>                           ar_src_vas;
    std::vector<uint64_t>                           ar_dst_vas;
    std::vector<::ge::CompiledRoceInChainArBinding> ar_bindings;
    std::vector<SumChainVaSite>                     va_sites;
    SumChainLayerSites                              layer_sites;
};

inline bool is_layer_site(const SumChainVaSite& s) noexcept {
    return s.kind == SumChainPatchKind::kLayerA || s.kind == SumChainPatchKind::kLayerB;
}

// Once, when a segment's sites are found.
inline void gather_layer_sites(SumChainSegment& seg) {
    const auto end  = std::stable_partition(seg.va_sites.begin(), seg.va_sites.end(), is_layer_site);
    seg.layer_sites = {};
    seg.layer_sites.sites = static_cast<size_t>(end - seg.va_sites.begin());
    auto& layers = seg.layer_sites.layers;
    for (auto s = seg.va_sites.begin(); s != end; ++s) {
        const auto same = [&](const SumChainLayerSites::Layer& l) { return l.kind == s->kind && l.index == s->index; };
        if (std::none_of(layers.begin(), layers.end(), same)) layers.push_back({s->kind, s->index, 0ULL});
    }
}

namespace detail_sum_chain {

class SegmentPlanner {
  public:
    explicit SegmentPlanner(uint32_t layer_cap) : layer_cap_(layer_cap) {}

    void layer(uint32_t li, const SumChainLayer& l) {
        open_layer(li, l);
        attention(li, l);
        sums_and_ffn(li, l);
    }

    std::vector<SumChainPlannedSegment> finish() {
        flush();
        return std::move(segs_);
    }

  private:
    void flush() {
        if (cur_.steps.empty()) return;
        segs_.push_back(std::move(cur_));
        cur_        = SumChainPlannedSegment{};
        cur_layers_ = 0u;
        cur_slot_   = 0u;
    }
    void hook_break(SumChainHookKind kind, uint32_t li) {
        flush();
        cur_.pre_hooks.push_back(SumChainHookEvent{kind, li});
    }
    void step(SumChainStepKind kind, uint32_t li, uint32_t slot = 0u) {
        cur_.steps.push_back(SumChainStepEntry{kind, li, slot});
    }
    void open_layer(uint32_t li, const SumChainLayer& l) {
        if (l.starts_segment) {
            hook_break(SumChainHookKind::kLayerStart, li);
        } else if (cur_layers_ >= layer_cap_ && !cur_.steps.empty()) {
            flush();
        }
    }
    void attention(uint32_t li, const SumChainLayer& l) {
        if (!l.split_attn) {
            step(SumChainStepKind::kAttnFull, li);
            if (l.hook_after_attn) hook_break(SumChainHookKind::kAfterAttn, li);
            return;
        }
        step(SumChainStepKind::kAttnPre, li);
        flush();
        if (l.hook_after_attn) cur_.pre_hooks.push_back(SumChainHookEvent{SumChainHookKind::kAfterAttn, li});
        step(SumChainStepKind::kAttnPost, li);
    }
    void sums_and_ffn(uint32_t li, const SumChainLayer& l) {
        step(SumChainStepKind::kAttnAr, li, cur_slot_++);
        if (l.hook_after_sum) hook_break(SumChainHookKind::kAfterSum, li);
        step(SumChainStepKind::kFfn, li);
        step(SumChainStepKind::kFfnAr, li, cur_slot_++);
        ++cur_layers_;
    }

    uint32_t                            layer_cap_;
    std::vector<SumChainPlannedSegment> segs_;
    SumChainPlannedSegment              cur_{};
    uint32_t                            cur_layers_ = 0u;
    uint32_t                            cur_slot_   = 0u;
};

}  // namespace detail_sum_chain

// The fewest unbroken segments over `layers` given their hook breaks and `max_layers_per_chain`.
inline std::vector<SumChainPlannedSegment> plan_sum_chain_segments(const std::vector<SumChainLayer>& layers,
                                                                   uint32_t max_layers_per_chain) {
    const uint32_t n = static_cast<uint32_t>(layers.size());
    detail_sum_chain::SegmentPlanner planner(std::max(1u, std::min(n, max_layers_per_chain)));
    for (uint32_t li = 0u; li < n; ++li) planner.layer(li, layers[li]);
    return planner.finish();
}

// Moves `sub_ops` into `dst_ops`: with `wait_prior_ar` every entry op that waits on nothing waits on the done slot;
// with `signal_for_ar` every TPC op that signals nothing signals the producer slot. Returns the SOB mask the next
// sum must wait on: the producer slot plus every slot signalled here and not waited on here.
inline uint32_t stitch_into_sum_chain(std::vector<::ge::ChainOpSpec>& dst_ops, std::vector<::ge::ChainOpSpec>& sub_ops,
                                      bool wait_prior_ar, bool signal_for_ar, const SumChainSobs& sobs) noexcept {
    const uint32_t done_bit = sobs.bit(sobs.done);
    const uint32_t prod_bit = sobs.bit(sobs.prod);
    uint32_t       produced = 0u;
    uint32_t       consumed = 0u;
    for (auto& op : sub_ops) {
        op.flags |= ::ge::kChainOpExplicitSobSlots;
        if (wait_prior_ar && op.wait_sob_mask == 0u) op.wait_sob_mask |= done_bit;
        consumed |= op.wait_sob_mask;
        if (signal_for_ar && !op.signal_after && op.engine_group == ::ge::kScalGroupTpc) {
            op.signal_after    = true;
            op.signal_sob_slot = static_cast<uint8_t>(sobs.prod);
        }
        if (op.signal_after) {
            const uint32_t shift = (op.engine_group == ::ge::kScalGroupMme) ? 16u : 0u;
            produced |= 1u << (shift + static_cast<uint32_t>(op.signal_sob_slot));
        }
        dst_ops.push_back(std::move(op));
    }
    const uint32_t unconsumed = produced & ~consumed;
    return (unconsumed != 0u) ? (unconsumed | (produced & prod_bit)) : (produced & prod_bit);
}

namespace detail_sum_chain {

inline bool refuse(std::string* err, const char* why) {
    if (err != nullptr) *err = std::string("sum chain: ") + why;
    return false;
}

// The banz_roce_reduce_bf16 op after a sum: rank order FP32 sum, one BF16 round, inside the chain.
inline bool append_reduce_op(std::vector<::ge::ChainOpSpec>& dst_ops, const SumChainCard& card,
                             const SumChainPlan& plan, uint32_t slot, uint64_t src_va, uint64_t dst_va,
                             std::string* err) {
    banz::DeterministicReduceDesc desc{};
    desc.world_size = card.world_size;
    desc.local_rank = card.rank;
    desc.numel      = plan.sum_elems;
    desc.elem_bytes = sizeof(uint16_t);
    desc.dst_hbm_va = dst_va;
    desc.algorithm  = banz::DeterministicArAlgorithm::DirectFullMesh;
    for (uint32_t r = 0u; r < card.world_size; ++r) {
        desc.slot_hbm_vas[r] = (r == card.rank) ? src_va : make_sum_reduce_sentinel(slot, r, card.world_size);
    }
    ::ge::TpcLaunchParams tp{};
    if (!banz::build_roce_reduce_tpc_params(banz::RoceReduceKernelKind::BanzRoceReduceBf16, plan.reduce.hbm_va,
                                            plan.reduce.code_hash, desc, tp, 0ULL, plan.num_tpc, err)) {
        return false;
    }
    tp.small_vlm = plan.reduce.small_vlm;
    ::ge::ChainOpSpec red_op{};
    red_op.engine_group    = ::ge::kScalGroupTpc;
    red_op.kind            = ::ge::ChainOpKind::kNormal;
    red_op.wait_before     = ::ge::ChainBarrierMode::kNone;
    red_op.flags           = ::ge::kChainOpExplicitSobSlots;
    red_op.wait_sob_mask   = plan.sobs.bit(plan.sobs.ar_wait);
    red_op.signal_after    = true;
    red_op.signal_sob_slot = static_cast<uint8_t>(plan.sobs.done);
    red_op.tpc             = std::move(tp);
    dst_ops.push_back(std::move(red_op));
    return true;
}

// Doorbells one sum rings: (cards - 1) x links, the links capped so a sum stays within the op's doorbell limit.
inline uint32_t sum_doorbells(const SumChainCard& card, uint64_t wire_bytes) noexcept {
    const uint32_t peers = card.world_size - 1u;
    const uint32_t links = banz::inchain_roce::select_adaptive_links_per_peer(
        static_cast<uint32_t>(wire_bytes), card.provisioned_links, card.single_link_bytes);
    return peers * std::min(links, std::max(1u, kSumChainMaxDoorbells / peers));
}

}  // namespace detail_sum_chain

// Appends one sum: a ChainOpKind::kRoceInChainAr op waiting on `prod_wait_mask`, and the reduce op. The op points into `spec_storage`: reserve it so it never moves before the chain is compiled.
inline bool append_chain_sum(std::vector<::ge::ChainOpSpec>& dst_ops,
                             std::vector<::ge::RoceInChainArOpSpec>& spec_storage, const SumChainCard& card,
                             const SumChainPlan& plan, uint32_t slot, uint64_t src_va, uint64_t dst_va,
                             uint32_t prod_wait_mask, std::string* err) {
    using detail_sum_chain::refuse;
    if (!sum_chain_cards_ok(card.world_size) || plan.ring_banks == 0u) return refuse(err, "plan or card count");
    const uint64_t wire_bytes = static_cast<uint64_t>(plan.sum_elems) * sizeof(uint16_t);
    if (wire_bytes == 0ULL || wire_bytes > plan.max_sum_bytes) return refuse(err, "BF16 sum payload exceeds the slot");
    const uint32_t n_eps = detail_sum_chain::sum_doorbells(card, wire_bytes);
    if (n_eps == 0u || n_eps > card.num_endpoints || n_eps > kSumChainMaxDoorbells) {
        return refuse(err, "active endpoint count exceeds binding");
    }
    bool eff_tx_sync = false;
    if (!banz::inchain_roce::resolve_ksob_effective_tx_sync(card.tx_sync_cfg, card.has_rwq, src_va, dst_va, wire_bytes,
                                                            eff_tx_sync, err)) {
        return false;
    }
    if (!plan.reduce.valid()) return refuse(err, "the reduce kernel is required");
    ::ge::RoceInChainArOpSpec rs{};
    rs.ar_index      = slot;
    rs.num_doorbells = n_eps;
    rs.sm_dcore      = card.sm_dcore;
    rs.rx_sob_id     = card.small_sob_id[slot % plan.ring_banks];
    rs.wait_target   = static_cast<uint16_t>(eff_tx_sync ? (2u * n_eps) : n_eps);
    rs.dw0_sentinel  = ::ge::RoceInChainArOpSpec::kDefaultDw0Sentinel;
    for (uint32_t di = 0u; di < n_eps; ++di) {
        rs.db_fifo_lbw64[di] = card.ep_db_fifo_lbw64[di];
        rs.db_dw1[di]        = card.ep_db_dw1[di];
    }
    spec_storage.push_back(rs);
    ::ge::ChainOpSpec ar_op{};
    ar_op.engine_group    = ::ge::kScalGroupTpc;
    ar_op.kind            = ::ge::ChainOpKind::kRoceInChainAr;
    ar_op.wait_before     = ::ge::ChainBarrierMode::kNone;
    ar_op.flags           = ::ge::kChainOpExplicitSobSlots;
    ar_op.wait_sob_mask   = prod_wait_mask;
    ar_op.signal_after    = true;
    ar_op.signal_sob_slot = static_cast<uint8_t>(plan.sobs.ar_wait);
    ar_op.roce_inchain_ar = &spec_storage.back();
    dst_ops.push_back(ar_op);
    return detail_sum_chain::append_reduce_op(dst_ops, card, plan, slot, src_va, dst_va, err);
}

namespace detail_sum_chain {

inline void put_u32(uint8_t* img, uint32_t off, uint32_t v) noexcept { std::memcpy(img + off, &v, sizeof(v)); }

// dw0 of every doorbell, MON_ARM(rx_sob_id, wait_target) and the SOB reset address of every sum.
inline bool patch_sum_ops(const SumChainSegment& seg, uint8_t* tpc, size_t bytes,
                          const std::vector<SumChainSlotPatch>& patches, std::string* err) noexcept {
    for (size_t ai = 0u; ai < seg.ar_bindings.size(); ++ai) {
        const auto& b = seg.ar_bindings[ai];
        const auto& p = patches[ai];
        if (p.num_doorbells != b.num_doorbells || p.wait_target != b.wait_target || p.rx_sob_lbw64 == 0ULL) {
            return refuse(err, "sum binding geometry or wait target mismatch");
        }
        for (uint32_t di = 0u; di < b.num_doorbells; ++di) {
            if (static_cast<size_t>(b.dw0_value_offsets[di]) + sizeof(uint32_t) > bytes) {
                return refuse(err, "dw0 patch offset out of bounds");
            }
            put_u32(tpc, b.dw0_value_offsets[di], p.dw0[di]);
        }
        if (static_cast<size_t>(b.mon_arm_value_offset) + sizeof(uint32_t) > bytes ||
            static_cast<size_t>(b.sob_reset_addr_offset) + sizeof(uint64_t) > bytes) {
            return refuse(err, "MON_ARM or SOB_RESET patch offset out of bounds");
        }
        put_u32(tpc, b.mon_arm_value_offset, ::ge::make_g2_mon_arm(p.rx_sob_id, p.wait_target, /*equal=*/false));
        std::memcpy(tpc + b.sob_reset_addr_offset, &p.rx_sob_lbw64, sizeof(uint64_t));
    }
    return true;
}

// The base address of one site: a layer address from the caller, or a sum's reduce slot.
template <typename LayerVa>
bool site_base_va(const SumChainVaSite& s, const std::vector<SumChainSlotPatch>& patches, LayerVa& layer_va, uint64_t& out, std::string* err) {
    if (is_layer_site(s)) {
        return layer_va(s.kind, static_cast<uint32_t>(s.index), out) || refuse(err, "no layer address for a site");
    }
    if (s.index >= patches.size() || s.sub >= kSumChainMaxCards) return refuse(err, "reduce site out of range");
    out = patches[s.index].rank_rx_va[s.sub];
    return out != 0ULL || refuse(err, "missing in-chain reduce peer VA");
}

// Whether `tpc` holds the step's layer addresses already; takes the step's when not.
template <typename LayerVa>
bool keeps_layers(SumChainLayerSites& at, const uint8_t* tpc, LayerVa& layer_va) noexcept {
    bool same = at.image == tpc;
    for (SumChainLayerSites::Layer& l : at.layers) {
        uint64_t va = 0ULL;
        if (!layer_va(l.kind, l.index, va)) return at.image = nullptr, false;
        same = same && va == l.va;
        l.va = va;
    }
    if (!same) at.image = nullptr;
    return same;
}

}  // namespace detail_sum_chain

// Applies one step's patches to a staged segment's CPU writable TPC image: every sum op, then every sentinel site
// (the layers' only when they moved).
// `layer_va(kind, layer, out)` gives a layer's address A or B and returns false when it has none.
template <typename LayerVa>
bool patch_sum_chain_segment(SumChainSegment& seg, uint8_t* tpc, size_t tpc_bytes,
                             const std::vector<SumChainSlotPatch>& patches, LayerVa&& layer_va, std::string* err = nullptr) noexcept {
    using detail_sum_chain::refuse;
    if (tpc == nullptr) return refuse(err, "chain TPC image is not CPU-writable Host-ECB");
    if (patches.size() != seg.ar_bindings.size()) return refuse(err, "patch count mismatch vs compiled sums");
    if (!detail_sum_chain::patch_sum_ops(seg, tpc, tpc_bytes, patches, err)) return false;
    SumChainLayerSites& kept = seg.layer_sites;
    const bool          same = detail_sum_chain::keeps_layers(kept, tpc, layer_va);
    for (size_t i = same ? kept.sites : 0u; i < seg.va_sites.size(); ++i) {
        const SumChainVaSite& s = seg.va_sites[i];
        if (i == kept.sites) kept.image = tpc;
        uint64_t base_va = 0ULL;
        if (!detail_sum_chain::site_base_va(s, patches, layer_va, base_va, err)) return false;
        if (static_cast<size_t>(s.offset_lo) + 4u > tpc_bytes || static_cast<size_t>(s.offset_hi) + 4u > tpc_bytes) {
            return refuse(err, "VA patch offset out of bounds");
        }
        const uint64_t va = static_cast<uint64_t>(static_cast<int64_t>(base_va) + s.addend);
        detail_sum_chain::put_u32(tpc, s.offset_lo, static_cast<uint32_t>(va & 0xFFFFFFFFULL));
        detail_sum_chain::put_u32(tpc, s.offset_hi, static_cast<uint32_t>(va >> 32u));
    }
    kept.image = tpc;
    std::atomic_thread_fence(std::memory_order_release);
    return true;
}

}  // namespace banz::core::chain
