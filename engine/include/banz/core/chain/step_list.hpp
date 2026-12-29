// Core step chain: a step list. A model hands in one step as ordered pieces; a piece is a list of launch groups (the
// launches of a group may run side by side, the barrier group form a command buffer step has) and says whether a sum
// across the cards follows it. Each launch carries what it reads and writes (or "unknown"). The list becomes chains:
//   - every launch keeps its parameters and its place and signals a TPC or MME slot;
//   - barrier order: a group waits on every slot signalled before it in its chain, a group's later launches wait on
//     the group's entry (kChainOpSameGroupAsPrev): the order of today's barriers;
//   - dependency order: a launch waits only on earlier launches and sums whose memory it conflicts with (read after
//     write, write after read, write after write; an unknown footprint conflicts with everything), slots handed out
//     round robin (a wait on a slot also waits on every earlier signal of that slot: never less than needed);
//   - after a piece with a sum: the core sum chain's sum op (append_chain_sum) and its reduce op, whose done slot the
//     launches after it wait on (barrier order: all of them; dependency order: those that touch the sum's buffer).
// A sum larger than one ring slot is split into equal parts (whole 128 value blocks), each its own sum at its own
// buffer offset; a chain holds at most the cap of sums (core limit, ring banks, doorbell credits, the caller's cap)
// and the next chain takes the rest (chains run in launch order). One card has no sum: a list without sums needs no
// plan or card. Model free, header only; the caller owns the switch.
#pragma once

#include "banz/core/chain/chain_ops.hpp"
#include "banz/core/chain/launch_deps.hpp"
#include "banz/core/chain/sum_chain.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace banz::core::chain {

struct StepListOp {
    ::ge::ChainOpSpec          op{};  // a plain TPC or MME launch, no slots set
    std::vector<StepListRange> reads;
    std::vector<StepListRange> writes;
    bool                       known = false;  // false: conflicts with every launch and sum
};

struct StepListPiece {
    std::vector<std::vector<StepListOp>> groups;
    bool                                 sum_after = false;
    uint32_t                             sum_point = 0u;  // plan.point the sum reads and writes (0 or 1)
};

enum class StepListOrder : uint8_t {
    kBarrier = 0u,  // today's barrier order
    kDeps    = 1u,  // memory dependencies only
};

// Barrier order: the slots every launch signals (TPC 0..15, MME 0..7).
struct StepListSlots {
    int32_t tpc = 0;
    int32_t mme = 0;
};

struct StepListOptions {
    StepListOrder order          = StepListOrder::kBarrier;
    StepListSlots slots{};
    uint32_t      sums_per_chain = 0u;  // 0: as many as the core, the ring and the credits allow
    uint32_t      launches_per_chain = 0u;  // 0: no cap; a group stays whole, the ordered queue parts two chains
};

// One chain of a step. `ops` point into `sum_specs`: move the whole object, never copy it.
struct StepListChain {
    std::vector<::ge::ChainOpSpec>         ops;
    std::vector<::ge::RoceInChainArOpSpec> sum_specs;
    std::vector<uint64_t>                  ar_src_vas;  // per sum, for the card's prepare_batch_fn
    std::vector<uint64_t>                  ar_dst_vas;
    uint32_t                               launches  = 0u;
    uint32_t                               sums      = 0u;
    uint32_t                               sum_elems = 0u;  // BF16 values of each sum (part)

    StepListChain()                                = default;
    StepListChain(StepListChain&&)                 = default;
    StepListChain& operator=(StepListChain&&)      = default;
    StepListChain(const StepListChain&)            = delete;
    StepListChain& operator=(const StepListChain&) = delete;
};

// True when two launches run the same kernel or matrix op on the same addresses with the same grid and values.
inline bool launch_equal(const ::ge::ChainOpSpec& a, const ::ge::ChainOpSpec& b) noexcept {
    if (a.engine_group != b.engine_group || a.kind != b.kind) return false;
    if (a.engine_group == ::ge::kScalGroupMme) {
        return a.mme_tmpl == b.mme_tmpl && a.mme_addr_a == b.mme_addr_a && a.mme_addr_b == b.mme_addr_b &&
               a.mme_addr_c == b.mme_addr_c && a.mme_addr_cout1 == b.mme_addr_cout1;
    }
    const ::ge::TpcLaunchParams& x = a.tpc;
    const ::ge::TpcLaunchParams& y = b.tpc;
    return x.kernel_text_hbm_va == y.kernel_text_hbm_va && x.code_hash == y.code_hash && x.small_vlm == y.small_vlm &&
           std::memcmp(x.grid_size, y.grid_size, sizeof(x.grid_size)) == 0 &&
           std::memcmp(x.box_size, y.box_size, sizeof(x.box_size)) == 0 && x.srfs == y.srfs &&
           x.tensors.size() == y.tensors.size() &&
           (x.tensors.empty() ||
            std::memcmp(x.tensors.data(), y.tensors.data(), x.tensors.size() * sizeof(::ge::BlockTpcTensor)) == 0);
}

inline constexpr uint32_t kStepListSplitBlock = 128u;  // a split part is whole blocks of 128 values

// The fewest equal parts of `elems` BF16 values that each fit `slot_bytes` (1 when it fits); 0 when none exists.
inline uint32_t step_list_sum_parts(uint32_t elems, uint32_t slot_bytes) noexcept {
    if (elems == 0u || slot_bytes < 2u) return 0u;
    const uint64_t bytes = static_cast<uint64_t>(elems) * 2ULL;
    if (bytes <= slot_bytes) return 1u;
    const uint32_t first = static_cast<uint32_t>((bytes + slot_bytes - 1u) / slot_bytes);
    for (uint32_t p = first; p <= elems / kStepListSplitBlock; ++p) {
        if (elems % p == 0u && (elems / p) % kStepListSplitBlock == 0u) return p;
    }
    return 0u;
}

namespace detail_step_list {

inline bool refuse(std::string* err, const std::string& why) {
    if (err != nullptr) *err = "step list: " + why;
    return false;
}

inline bool plain_launch(const ::ge::ChainOpSpec& op) noexcept {
    return op.kind == ::ge::ChainOpKind::kNormal &&
           (op.engine_group == ::ge::kScalGroupTpc || op.engine_group == ::ge::kScalGroupMme);
}

inline uint32_t count_sums(const std::vector<StepListPiece>& pieces) noexcept {
    uint32_t n = 0u;
    for (const auto& p : pieces) n += p.sum_after ? 1u : 0u;
    return n;
}

inline bool slots_ok(const StepListSlots& sl, bool sums, const SumChainPlan& plan, std::string* err) {
    if (sl.tpc < 0 || sl.tpc >= static_cast<int32_t>(kSumChainTpcSobSlots) || sl.mme < 0 || sl.mme >= 8) {
        return refuse(err, "launch slots must be TPC 0..15 and MME 0..7");
    }
    if (sums && (sl.tpc == plan.sobs.ar_wait || sl.tpc == plan.sobs.done || sl.tpc == plan.sobs.prod)) {
        return refuse(err, "the launch TPC slot clashes with a slot of the sum plan");
    }
    return true;
}

// The sums a chain may hold: the core's sentinel bands, the ring banks, the doorbell credits and the caller's cap.
inline uint32_t chain_cap(const SumChainPlan& plan, const SumChainCard& card, uint32_t caller_cap) noexcept {
    uint32_t cap = std::min(kSumChainMaxSlots, plan.ring_banks);
    if (card.min_fifo_usable_credits > 0u) cap = std::min(cap, card.min_fifo_usable_credits);
    if (caller_cap > 0u) cap = std::min(cap, caller_cap);
    return cap;
}

inline bool sums_ok(const std::vector<StepListPiece>& pieces, uint32_t sums, uint32_t parts, const SumChainPlan& plan,
                    const SumChainCard& card, std::string* err) {
    if (sums == 0u) return true;
    if (!plan.valid(err) || !card.valid(err)) return false;
    if (card.world_size != plan.world_size) return refuse(err, "the card and the plan name different card counts");
    if (parts == 0u) {
        return refuse(err, "a sum of " + std::to_string(plan.sum_elems) + " values does not split into equal parts " +
                               "of whole 128 value blocks within the " + std::to_string(plan.max_sum_bytes) +
                               " byte slot");
    }
    if (sums * parts > plan.sums_per_step) {
        return refuse(err, std::to_string(sums * parts) + " sums exceed the plan's " +
                               std::to_string(plan.sums_per_step));
    }
    for (const auto& p : pieces) {
        if (p.sum_after && p.sum_point > 1u) return refuse(err, "a sum point is 0 or 1");
    }
    return true;
}

class Builder {
  public:
    Builder(const SumChainPlan& plan, const SumChainCard& card, const StepListOptions& opts, uint32_t parts,
            std::vector<StepListChain>& out)
        : plan_(plan), card_(card), opts_(opts), parts_(parts), out_(out) {
        cap_            = chain_cap(plan, card, opts.sums_per_chain);
        plan_.sum_elems = (parts > 0u) ? plan.sum_elems / parts : plan.sum_elems;
        for (uint32_t s = 0u; s < kSumChainTpcSobSlots; ++s) {
            const auto si = static_cast<int32_t>(s);
            if (si != plan.sobs.ar_wait && si != plan.sobs.done && si != plan.sobs.prod) tpc_pool_.push_back(s);
        }
        start_chain();
    }

    bool piece(const StepListPiece& p, std::string* err) {
        bool first = true;
        for (const auto& group : p.groups) {
            if (group.empty()) return refuse(err, "an empty launch group");
            if (!this->group(group, first, err)) return false;
            first = false;
        }
        return !p.sum_after || sum(p.sum_point, err);
    }

  private:
    bool deps() const noexcept { return opts_.order == StepListOrder::kDeps; }
    uint32_t done_bit() const noexcept { return (plan_.sobs.done >= 0) ? plan_.sobs.bit(plan_.sobs.done) : 0u; }

    void start_chain() {
        out_.emplace_back();
        out_.back().sum_elems = plan_.sum_elems;
        out_.back().sum_specs.reserve(cap_);  // the sum ops point into it
        nodes_.clear();
        signalled_ = 0u;
    }

    uint32_t next_slot(bool mme) noexcept {
        if (mme) return (mme_rr_++) % 8u;
        return tpc_pool_[(tpc_rr_++) % tpc_pool_.size()];
    }

    bool group(const std::vector<StepListOp>& g, bool first, std::string* err) {
        if (opts_.launches_per_chain > 0u && out_.back().launches > 0u &&
            out_.back().launches + g.size() > opts_.launches_per_chain) {
            start_chain();
            after_sum_ = false;
        }
        const uint32_t entry = (first && after_sum_) ? done_bit() : signalled_;
        uint32_t       mine  = 0u;
        for (size_t i = 0u; i < g.size(); ++i) {
            if (!plain_launch(g[i].op)) return refuse(err, "a launch that is not a plain TPC or MME op");
            ::ge::ChainOpSpec op  = g[i].op;
            const bool        mme = op.engine_group == ::ge::kScalGroupMme;
            const uint32_t    slot =
                deps() ? next_slot(mme) : static_cast<uint32_t>(mme ? opts_.slots.mme : opts_.slots.tpc);
            const bool sibling = !deps() && i > 0u;
            op.wait_before     = ::ge::ChainBarrierMode::kNone;
            op.flags           = static_cast<uint8_t>(op.flags | ::ge::kChainOpExplicitSobSlots |
                                                      (sibling ? ::ge::kChainOpSameGroupAsPrev : 0u));
            const uint32_t bit = mme ? mme_sob_bit(slot) : tpc_sob_bit(slot);
            // Slots are counters: in dependency order a launch also waits for its own slot's earlier signals, so the
            // slot's count only moves in program order and no later launch satisfies an earlier one's waiter.
            op.wait_sob_mask   = deps() ? (wait_mask(nodes_, g[i].reads, g[i].writes, g[i].known) | ((signalled_ | mine) & bit))
                                        : entry;
            op.signal_after    = true;
            op.signal_sob_slot = static_cast<uint8_t>(slot);
            mine |= bit;
            nodes_.push_back(LaunchTouch{g[i].reads, g[i].writes, g[i].known, bit});
            out_.back().ops.push_back(std::move(op));
            ++out_.back().launches;
        }
        signalled_ |= mine;
        after_sum_ = false;
        return true;
    }

    bool sum(uint32_t point, std::string* err) {
        const SumChainBuffer& buf       = plan_.point[point];
        const uint64_t        part_bytes = static_cast<uint64_t>(plan_.sum_elems) * 2ULL;
        for (uint32_t k = 0u; k < parts_; ++k) {
            if (out_.back().sums >= cap_) start_chain();
            StepListChain&                   ch  = out_.back();
            const uint64_t                   src = buf.src_va + k * part_bytes;
            const uint64_t                   dst = buf.dst_va + k * part_bytes;
            const std::vector<StepListRange> r{{src, src + part_bytes}};
            const std::vector<StepListRange> w{{dst, dst + part_bytes}};
            // A later part also waits for the earlier part's done signal (the sum slots are counters too).
            const uint32_t wait = deps() ? (wait_mask(nodes_, r, w, true) | (ch.sums > 0u ? done_bit() : 0u)) : signalled_;
            if (!append_chain_sum(ch.ops, ch.sum_specs, card_, plan_, ch.sums, src, dst, wait, err)) {
                return false;
            }
            ch.ar_src_vas.push_back(src);
            ch.ar_dst_vas.push_back(dst);
            ++ch.sums;
            nodes_.push_back(LaunchTouch{r, w, true, done_bit()});
        }
        after_sum_ = true;
        return true;
    }

    SumChainPlan                plan_;
    const SumChainCard&         card_;
    const StepListOptions&      opts_;
    uint32_t                    parts_;
    std::vector<StepListChain>& out_;
    uint32_t                    cap_       = 0u;
    std::vector<uint32_t>       tpc_pool_;
    std::vector<LaunchTouch>    nodes_;
    uint32_t                    signalled_ = 0u;
    uint32_t                    tpc_rr_    = 0u;
    uint32_t                    mme_rr_    = 0u;
    bool                        after_sum_ = false;
};

}  // namespace detail_step_list

// Builds the chains of a step from its pieces. Sums need a valid plan and card of the same card count (2, 4 or 8); a
// list without sums takes neither.
inline bool build_step_list_chains(const std::vector<StepListPiece>& pieces, const SumChainPlan& plan,
                                   const SumChainCard& card, const StepListOptions& opts,
                                   std::vector<StepListChain>& out, std::string* err = nullptr) {
    out.clear();
    const uint32_t sums  = detail_step_list::count_sums(pieces);
    const uint32_t parts = (sums > 0u) ? step_list_sum_parts(plan.sum_elems, plan.max_sum_bytes) : 1u;
    if (!detail_step_list::slots_ok(opts.slots, sums > 0u, plan, err) ||
        !detail_step_list::sums_ok(pieces, sums, parts, plan, card, err)) {
        return false;
    }
    detail_step_list::Builder b(plan, card, opts, parts, out);
    for (const auto& piece : pieces) {
        if (!b.piece(piece, err)) {
            out.clear();
            return false;
        }
    }
    return true;
}

}  // namespace banz::core::chain
