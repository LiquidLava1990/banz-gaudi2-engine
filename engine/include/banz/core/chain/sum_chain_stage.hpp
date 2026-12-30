// Core step chain: a planned chain with sums put together, staged and launched, one text for every model.
//   build_sum_segment    walks a planned segment (sum_chain.hpp): the model gives the launches of each sublayer, the
//                        core stitches them between the sums and appends the sums,
//   stage_sum_segment    compiles it, checks its sums against the doorbell credits, finds the patch sites and stages
//                        the images (a host patched TPC image in the Host-ECB arena),
//   stage_sum_chain      does both for every segment of a plan and gives back what it staged when one refuses,
//   launch_sum_segment   one step of one segment: stage the sends, patch, launch, commit.
// The model hands in a small object with its own parts (all of them called in chain order):
//   bool sublayer(Segment&, const SumChainStepEntry&, std::vector<ChainOpSpec>& ops, std::string* err)
//   ChainBuildOptions options(const Segment&)
//   bool compile(Segment&, const std::vector<ChainOpSpec>&, const ChainBuildOptions&, CompiledChainImages&, err)
//   bool scan(Segment&, CompiledChainImages&, std::string* err)        fills Segment::va_sites
// stage_sum_segment needs the last three only. Segment = a SumChainSegment with a `chain`. Header only, no switch.
#pragma once

#include "banz/core/chain/chain_backend.hpp"
#include "banz/core/chain/chain_stage.hpp"
#include "banz/core/chain/host_ecb_arena.hpp"
#include "banz/core/chain/sum_chain.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace banz::core::chain {

inline constexpr uint32_t kSumsPerLayer = 2u;  // after the attention and after the FFN

inline bool is_sum_step(SumChainStepKind k) noexcept {
    return k == SumChainStepKind::kAttnAr || k == SumChainStepKind::kFfnAr;
}

// The most layers one chain may hold: the wanted number, capped so its sums never ring more doorbells at once than the
// NIC's credit window takes (0 credits: no cap).
inline uint32_t sum_chain_layer_cap(uint32_t wanted, uint32_t credits) noexcept {
    const uint32_t w = std::max(1u, wanted);
    return (credits > 0u) ? std::min(w, std::max(1u, credits / kSumsPerLayer)) : w;
}

// Calls `fn(address, is_mme)` on every address a sublayer's launches carry; fn may rewrite it.
template <typename Fn>
void for_each_launch_address(std::vector<::ge::ChainOpSpec>& ops, Fn&& fn) {
    for (::ge::ChainOpSpec& op : ops) {
        if (op.kind != ::ge::ChainOpKind::kNormal) continue;
        if (op.engine_group == ::ge::kScalGroupTpc) {
            for (auto& t : op.tpc.tensors) {
                uint64_t va = static_cast<uint64_t>(t.base_addr_low) | (static_cast<uint64_t>(t.base_addr_high) << 32u);
                fn(va, /*is_mme=*/false);
                t.base_addr_low  = static_cast<uint32_t>(va & 0xFFFFFFFFULL);
                t.base_addr_high = static_cast<uint32_t>(va >> 32u);
            }
        } else if (op.engine_group == ::ge::kScalGroupMme) {
            for (uint64_t* va : {&op.mme_addr_a, &op.mme_addr_b, &op.mme_addr_c, &op.mme_addr_cout1}) {
                fn(*va, /*is_mme=*/true);
            }
        }
    }
}

// The launches of one segment. The sum ops point into `sum_specs`: move the whole object, never copy it.
struct SumSegmentOps {
    std::vector<::ge::ChainOpSpec>         ops;
    std::vector<::ge::RoceInChainArOpSpec> sum_specs;

    SumSegmentOps()                                = default;
    SumSegmentOps(SumSegmentOps&&)                 = default;
    SumSegmentOps& operator=(SumSegmentOps&&)      = default;
    SumSegmentOps(const SumSegmentOps&)            = delete;
    SumSegmentOps& operator=(const SumSegmentOps&) = delete;
};

template <typename Segment, typename Model>
bool build_sum_segment(const SumChainPlannedSegment& planned, const SumChainPlan& plan, const SumChainCard& card,
                       Model& model, SumSegmentOps& out, Segment& seg, std::string* err) {
    seg.pre_hooks = planned.pre_hooks;
    seg.steps     = planned.steps;
    out.sum_specs.reserve(planned.steps.size());
    out.ops.reserve(planned.steps.size() * 32u);
    uint32_t producers = 0u;  // what the next sum waits on
    bool     after_sum = false;
    for (size_t i = 0u; i < planned.steps.size(); ++i) {
        const SumChainStepEntry& st = planned.steps[i];
        if (is_sum_step(st.kind)) {
            const SumChainBuffer& buf = plan.point[(st.kind == SumChainStepKind::kFfnAr) ? 1u : 0u];
            if (!append_chain_sum(out.ops, out.sum_specs, card, plan, st.ar_slot, buf.src_va, buf.dst_va, producers, err)) {
                return false;
            }
            seg.ar_src_vas.push_back(buf.src_va);
            seg.ar_dst_vas.push_back(buf.dst_va);
            after_sum = true;
            producers = 0u;
            continue;
        }
        std::vector<::ge::ChainOpSpec> sub;
        if (!model.sublayer(seg, st, sub, err)) return false;
        const bool sum_next = i + 1u < planned.steps.size() && is_sum_step(planned.steps[i + 1u].kind);
        producers           = stitch_into_sum_chain(out.ops, sub, after_sum, sum_next, plan.sobs);
    }
    return true;
}

namespace detail_sum_chain {

inline bool sums_fit(size_t sums, size_t compiled, uint32_t credits, std::string* err) {
    if (credits > 0u && sums > credits) {
        if (err != nullptr) {
            *err = "sum chain: " + std::to_string(sums) + " sums in one chain exceed the " + std::to_string(credits) +
                   " doorbell credits";
        }
        return false;
    }
    if (compiled != sums) {
        if (err != nullptr) {
            *err = "sum chain: " + std::to_string(compiled) + " compiled sum bindings for " + std::to_string(sums) +
                   " sums";
        }
        return false;
    }
    return true;
}

}  // namespace detail_sum_chain

// Compiles and stages one segment's launches (seg.ar_src_vas names its sums). A refusal leaves nothing staged on the card.
template <typename Segment, typename Model>
bool stage_sum_segment(const std::vector<::ge::ChainOpSpec>& ops, uint32_t credits, const ChainBackend& b,
                       ::banz::core::HostEcbArena& arena, Model& model, Segment& seg, std::string* err) {
    using detail_sum_chain::refuse;
    ::ge::CompiledChainImages img{};
    if (!model.compile(seg, ops, model.options(seg), img, err)) return false;
    const size_t sums = seg.ar_src_vas.size();
    if (!detail_sum_chain::sums_fit(sums, img.roce_inchain_ar_bindings.size(), credits, err)) return false;
    if (!model.scan(seg, img, err)) return false;
    gather_layer_sites(seg);
    const bool patched = sums > 0u || !seg.va_sites.empty();
    if (patched && (img.dyn_hbm_tpc_count != 0u || img.tpc_rw_qman_hbm_va != 0ULL)) {
        return refuse(err, "a chain with sums needs a host patched TPC image (no dynamic HBM TPC ops)");
    }
    take_compiled_header(img, b, seg.chain);
    if (!stage_compiled_images(img, b, arena, seg.chain, err)) return false;
    seg.chain.valid = seg.chain.prepared.valid();
    if (!seg.chain.valid || (patched && seg.chain.tpc_mutable_ptr() == nullptr)) {
        release_hbm_images(b, seg.chain);
        release_host_images(arena, seg.chain);
        seg.chain.valid = false;
        return refuse(err, "the staged chain is empty or its TPC image is not host patched");
    }
    seg.ar_bindings = std::move(img.roce_inchain_ar_bindings);
    return true;
}

// Gives back the card images of every segment and drops them.
template <typename Segment>
void release_sum_chain(const ChainBackend& b, std::vector<Segment>& segments) noexcept {
    for (Segment& s : segments) release_hbm_images(b, s.chain);
    segments.clear();
}

// Every segment of a plan, built and staged into `out`. On a refusal the segments staged so far are given back.
template <typename Segment, typename Model>
bool stage_sum_chain(const std::vector<SumChainPlannedSegment>& planned, const SumChainPlan& plan,
                     const SumChainCard& card, const ChainBackend& b, ::banz::core::HostEcbArena& arena, Model& model,
                     std::vector<Segment>& out, std::string* err) {
    out.reserve(planned.size());
    for (const SumChainPlannedSegment& ps : planned) {
        SumSegmentOps ops;
        Segment       seg{};
        if (!build_sum_segment(ps, plan, card, model, ops, seg, err) ||
            !stage_sum_segment(ops.ops, card.min_fifo_usable_credits, b, arena, model, seg, err)) {
            for (Segment& old : out) release_host_images(arena, old.chain);
            release_sum_chain(b, out);
            return false;
        }
        out.push_back(std::move(seg));
    }
    return true;
}

// The sums a staged chain holds, and the bytes of its images: patched by the host each step, or resident on the card.
struct SumChainTotals {
    uint32_t sums       = 0u;
    size_t   host_bytes = 0u;
    size_t   card_bytes = 0u;
};

template <typename Segment>
SumChainTotals sum_chain_totals(const std::vector<Segment>& segments) noexcept {
    SumChainTotals t{};
    for (const Segment& s : segments) {
        const ::ge::PreparedChain& p = s.chain.prepared;
        t.sums += static_cast<uint32_t>(s.ar_bindings.size());
        t.host_bytes += p.tpc_image_bytes;
        if (p.dyn_hbm_qman_count > 0u || p.mme_rw_qman_hbm_va != 0ULL) t.card_bytes += p.mme_image_bytes;
    }
    return t;
}

// Tells the peers that this card stops (`fallback` when the refusal left no text). Always false.
inline bool abort_sum_chain(const SumChainCard& card, const std::string* err, const std::string& fallback) {
    if (card.abort_collective_fn) card.abort_collective_fn((err != nullptr && !err->empty()) ? *err : fallback);
    return false;
}

// One step of one staged segment: stages the sends of its sums (`sum_elems` BF16 values each), patches the image
// through `patch(patches, err)`, launches through `launch(err)` and commits the target. Returns nullptr, or the part
// that refused; the caller then aborts (abort_sum_chain). `patches` is the caller's scratch, kept between segments.
template <typename Segment, typename Patch, typename Launch>
const char* launch_sum_segment(const Segment& seg, const SumChainCard& card, uint32_t sum_elems,
                               std::vector<SumChainSlotPatch>& patches, Patch&& patch, Launch&& launch,
                               std::string* err) {
    patches.clear();
    if (!seg.ar_src_vas.empty() &&
        (!card.prepare_batch_fn ||
         !card.prepare_batch_fn(seg.ar_src_vas.data(), seg.ar_dst_vas.data(),
                                static_cast<uint32_t>(seg.ar_src_vas.size()), sum_elems, patches, err))) {
        return "send stage failed";
    }
    if (!patch(patches, err)) return "patch failed";
    if (!launch(err)) return "launch failed";
    if (!patches.empty() && card.commit_target_fn) card.commit_target_fn(patches);
    return nullptr;
}

}  // namespace banz::core::chain
