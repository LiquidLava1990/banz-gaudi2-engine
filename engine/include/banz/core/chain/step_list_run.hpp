// Core step chain: a step list's chains staged and run. Each chain is compiled once, its TPC image staged in a
// Host-ECB arena (host patched) with its sum bindings and sum sites; each step stages the sends of a chain's sums
// through the card's prepare_batch_fn, writes the patches into the image (patch_sum_chain_segment), launches the chain
// on the step's walk and commits its target (stage: sum_chain_stage.hpp, step: step_walk.hpp). A refusal calls the card's abort so the peers stop too. The switch
// BANZ_CORE_TP_STEP_CHAIN (0 off, 1 barrier order, 2 dependency order, 3 dependency order with ordered host items:
// work whose bytes are fixed before the step goes on the same ordered queue with no drain) is read here; the caller
// decides where it applies. Model free, header only.
#pragma once

#include "banz/core/chain/chain_backend.hpp"
#include "banz/core/chain/chain_stage.hpp"
#include "banz/core/chain/host_ecb_arena.hpp"
#include "banz/core/chain/patched_chain.hpp"
#include "banz/core/chain/step_list.hpp"
#include "banz/core/chain/step_walk.hpp"
#include "banz/core/chain/sum_chain_stage.hpp"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace banz::core::chain {

enum class StepListMode : uint8_t {
    kOff         = 0u,
    kBarrier     = 1u,
    kDeps        = 2u,
    kDepsOrdered = 3u,
};

// BANZ_CORE_TP_STEP_CHAIN: "1" barrier order, "2" dependency order, "3" dependency order with ordered host items,
// anything else off.
inline StepListMode tp_step_chain_mode() noexcept {
    const char* v = std::getenv("BANZ_CORE_TP_STEP_CHAIN");
    if (v == nullptr) return StepListMode::kOff;
    if (std::strcmp(v, "1") == 0) return StepListMode::kBarrier;
    if (std::strcmp(v, "2") == 0) return StepListMode::kDeps;
    if (std::strcmp(v, "3") == 0) return StepListMode::kDepsOrdered;
    return StepListMode::kOff;
}

// The wait order inside the chains of a mode.
inline StepListOrder step_list_order_of(StepListMode m) noexcept {
    return (m == StepListMode::kDeps || m == StepListMode::kDepsOrdered) ? StepListOrder::kDeps : StepListOrder::kBarrier;
}

// Whether host items with fixed bytes go on the ordered queue (no drain before them).
inline bool step_list_ordered_hosts(StepListMode m) noexcept { return m == StepListMode::kDepsOrdered; }

// A step list chain has no model patch table: its only patches are the sums' (sum_chain.hpp).
struct StepListNoPatch {
    std::vector<uint32_t> tpc_sites;
    std::vector<uint32_t> mme_sites;
};

struct StepListStaged : SumChainSegment {
    PatchedHostChain<StepListNoPatch, uint32_t> chain{};
    uint32_t                                    sum_elems = 0u;
    std::vector<uint32_t>                       last_banks;  // ring slots of the sum parts of the last launch
};

namespace detail_step_list_run {

// A step list chain's parts of the core chain stage: the backend's own compile, and the sites of its sums.
struct StageParts {
    const ChainBackend&            b;
    const ::ge::ChainBuildOptions& opts;
    uint32_t                       world_size;

    const ::ge::ChainBuildOptions& options(const StepListStaged&) const noexcept { return opts; }
    bool compile(StepListStaged&, const std::vector<::ge::ChainOpSpec>& ops, const ::ge::ChainBuildOptions& o,
                 ::ge::CompiledChainImages& out, std::string* err) const {
        if (b.compile_fn) return b.compile_fn(ops, o, out, err);
        if (err != nullptr) *err = "step list run: the backend has no compile call";
        return false;
    }
    bool scan(StepListStaged& s, const ::ge::CompiledChainImages& img, std::string* err) const {
        return s.ar_src_vas.empty() || scan_sum_chain_sites(img.tpc_img, img.tpc_stat_chunks, img.tpc_eng_off_chunks,
                                                            b.num_tpc, world_size, s.va_sites, err);
    }
};

// Its parts of the core walk: no hook, and the sums' own patches only.
struct WalkParts {
    uint32_t    sum_elems(const StepListStaged& s) const noexcept { return s.sum_elems; }
    void        before_segment(uint32_t) const noexcept {}
    void        after_hooks() const noexcept {}
    void        segment_ran(const StepListStaged&, uint32_t) const noexcept {}
    bool        hook(StepWalk&, const SumChainHookEvent&, std::string*) const noexcept { return true; }
    std::string refusal(const char* why) const { return std::string("step list: ") + why; }

    bool patch_segment(StepListStaged& s, const std::vector<SumChainSlotPatch>& ar, std::string* err) const {
        if (s.ar_src_vas.empty()) return true;
        s.last_banks.clear();
        for (const auto& p : ar) s.last_banks.push_back(p.bank);
        const auto no_layer = [](SumChainPatchKind, uint32_t, uint64_t&) noexcept { return false; };
        return patch_sum_chain_segment(s, s.chain.tpc_mutable_ptr(), s.chain.tpc_bytes(), ar, no_layer, err);
    }
};

}  // namespace detail_step_list_run

// Compiles and stages every chain of a step; on a refusal the chains staged so far are given back.
inline bool stage_step_list_chains(const std::vector<StepListChain>& chains, const ChainBackend& b,
                                   ::banz::core::HostEcbArena& arena, const ::ge::ChainBuildOptions& opts,
                                   uint32_t world_size, std::vector<StepListStaged>& out, std::string* err = nullptr) {
    out.clear();
    out.reserve(chains.size());
    detail_step_list_run::StageParts parts{b, opts, world_size};
    for (const StepListChain& c : chains) {
        StepListStaged s{};
        s.ar_src_vas = c.ar_src_vas;
        s.ar_dst_vas = c.ar_dst_vas;
        s.sum_elems  = c.sum_elems;
        if (!stage_sum_segment(c.ops, /*credits=*/0u, b, arena, parts, s, err)) {
            for (StepListStaged& old : out) release_host_images(arena, old.chain);
            release_sum_chain(b, out);
            return false;
        }
        out.push_back(std::move(s));
    }
    return true;
}

// `n` staged chains of a step in order: stage the sends, patch, launch, commit. A refusal aborts the collective; the caller
// gives the step up.
inline bool launch_step_list_chains(StepListStaged* chains, size_t n, const SumChainCard& card, StepWalk& w,
                                    std::string* err = nullptr) {
    std::vector<SumChainSlotPatch>  patches;
    detail_step_list_run::WalkParts parts{};
    return walk_segments(w, parts, chains, n, card, patches, err);
}

}  // namespace banz::core::chain
