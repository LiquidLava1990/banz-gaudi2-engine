// SPDX-License-Identifier: Apache-2.0
#pragma once
// Wide key search, the run: per rank state (kernels, SRAM, the bound arrays' HBM ring, templates, prepared chains) and
// one launch's score in the switched form (wide_sets.hpp: plain, sets or batches), a prepared chain a
// (layer, records, form, bound arrays slot), launched where idx_score was. Refusals keep today's TPC score; a card
// error after the bounds upload fails the step.
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "banz/hw_direct_scal.hpp"
#include "banz/core/key_search/idx_score_mme.hpp"
#include "banz/core/key_search/idx_score_mme_jobs.hpp"
#include "banz/core/key_search/wide_exec.hpp"
#include "banz/core/key_search/wide_launch.hpp"
#include "banz/core/key_search/wide_sets.hpp"

namespace banz::core::idx_wide {

struct ChainEntry {
    std::vector<::ge::MmeDescriptorTemplate> tmpls;  // the matrix ops' templates, alive with the chain
    ::ge::PreparedChain                      ch{};
    uint64_t                                 last_use  = 0ULL;
    uint64_t                                 last_step = 0ULL;  // the step that last launched it
};

// Writes `bytes` from host `src` to card `va` and returns once the card holds them.
using Upload = std::function<bool(uint64_t va, const void* src, size_t bytes, std::string& err)>;

struct RankState {
    bool                                     tried = false;  // resources looked up once
    bool                                     ready = false;
    std::string                              why;            // why not ready
    ExecRes                                  res;
    ::ge::HbmAlloc                           ring_hbm{};
    std::optional<BoundsRing>                ring;
    TmplCache                                tmpl;
    std::unordered_map<uint64_t, ChainEntry> chains;
    uint64_t                                 tick = 0ULL;

    bool open_ring(::ge::DirectScalCard& dev, std::string& err) {
        const uint64_t bytes = 2u * kBoundSlots * kBoundSlotBytes;
        ring_hbm             = dev.alloc_hbm(bytes, &err);
        if (!ring_hbm.valid()) return false;
        ring.emplace(ring_hbm.dev_va, kBoundSlotBytes, kBoundSlots);
        return true;
    }

    void clear(::ge::DirectScalCard& dev) noexcept {
        if (dev.is_open()) {
            for (auto& kv : chains) dev.free_prepared_chain(kv.second.ch);
            if (ring_hbm.valid()) dev.free_hbm(ring_hbm);
        }
        chains.clear();
        tmpl.clear();
        ring.reset();
        ring_hbm = {};
        ready = tried = false;
    }
};

enum class Took { kRefused, kTaken, kError };

// What a launch needs from the session: the card, the rank's state, the upload, the step, the form and the chain
// options.
struct Exec {
    ::ge::DirectScalCard*   dev   = nullptr;
    RankState*              st    = nullptr;
    Upload                  upload;
    uint64_t                step  = 0ULL;
    bool                    async = false;
    Form                    form  = Form::kPlain;
    ::ge::ChainBuildOptions opts{};
};

// Steps a chain stays possibly in flight after its last launch: the bound arrays ring's own rule (a step's launches
// may still run while the next step's are written, never two steps on).
inline constexpr uint64_t kChainBusySteps = 2u;

struct Victim {
    uint64_t key   = 0u;
    bool     found = false;
    bool     drain = false;  // the card must finish its chains before the victim is freed
};

// The chain to free: the least recently used one idle by the ring's rule (last launched kChainBusySteps or more steps
// ago), freed without a drain; when every chain is that recent, the least recently used one, after a drain (ks4: a
// drain at each eviction of a full cache stopped the rank's lead on the card).
inline Victim pick_victim(const std::unordered_map<uint64_t, ChainEntry>& chains, uint64_t step) noexcept {
    Victim idle, any;
    uint64_t idle_use = UINT64_MAX, any_use = UINT64_MAX;
    for (const auto& [key, e] : chains) {
        if (e.last_use < any_use) any = {key, true, true}, any_use = e.last_use;
        if (e.last_step + kChainBusySteps <= step && e.last_use < idle_use) idle = {key, true, false}, idle_use = e.last_use;
    }
    return idle.found ? idle : any;
}

// Frees one chain (pick_victim), draining the card first only when the victim may be in flight.
inline bool evict_one(Exec& x, std::string& err) {
    RankState&   st = *x.st;
    const Victim v  = pick_victim(st.chains, x.step);
    if (!v.found) return true;
    if (v.drain && x.dev->has_async_chain() && !x.dev->wait_chain(&err, 5000.0)) return false;
    const auto it = st.chains.find(v.key);
    x.dev->free_prepared_chain(it->second.ch);
    st.chains.erase(it);
    return true;
}

// The prepared chain of a launch, built on a miss; null with the reason (refusal) or `err` (card error).
inline const ::ge::PreparedChain* chain_for(Exec& x, uint64_t key, const banz::IdxMmeLaunch& l,
                                            const banz::IdxMmeJobs& j, const ::ge::TpcLaunchParams& bound,
                                            uint64_t bounds_va, std::string& why, std::string& err) {
    RankState& st = *x.st;
    if (auto it = st.chains.find(key); it != st.chains.end()) {
        it->second.last_use  = ++st.tick;
        it->second.last_step = x.step;
        return &it->second.ch;
    }
    if (st.chains.size() >= kMaxChains && !evict_one(x, err)) return nullptr;
    ChainEntry                     e;
    std::vector<::ge::ChainOpSpec> ops;
    if (!form_ops(x.form, l, j, bound, st.res, bounds_va, st.tmpl, e.tmpls, ops, why)) return nullptr;
    std::string pe;
    if (!x.dev->prepare_chain(ops, e.ch, x.opts, &pe)) {
        why = "chain prepare: " + pe;
        return nullptr;
    }
    e.last_use  = ++st.tick;
    e.last_step = x.step;
    return &st.chains.emplace(key, std::move(e)).first->second.ch;
}

// Runs the score of one launch: bound arrays placed and uploaded at once (once a step a content: the ring holds the
// content from here on), the chain found or prepared, then launched where idx_score was. kRefused with `why` keeps
// the TPC score; kError with `err` fails the step.
inline Took run_score(const banz::IdxMmeLaunch& l, const banz::IdxMmeJobs& j, const ::ge::TpcLaunchParams& bound,
                      uint32_t layer, Exec& x, std::string& why, std::string& err) {
    RankState&     st     = *x.st;
    bool           upload = false;
    const uint64_t bva    = st.ring ? st.ring->place(x.step, j.bounds, upload) : 0ULL;
    if (bva == 0ULL) {
        why = "bound arrays room full";
        return Took::kRefused;
    }
    if (upload && !x.upload(bva, j.bounds.data(), j.bounds.size() * sizeof(int32_t), err)) return Took::kError;
    const uint64_t tag[2] = {bva, static_cast<uint64_t>(x.form)};
    const uint64_t key    = fnv(jobs_key(j, bound, layer, x.dev->kernel_epoch()), tag, sizeof(tag));
    const ::ge::PreparedChain* ch = chain_for(x, key, l, j, bound, bva, why, err);
    if (ch == nullptr) return err.empty() ? Took::kRefused : Took::kError;
    const bool ok = (x.async && x.dev->has_async_chain()) ? x.dev->launch_chain_async(*ch, &err)
                                                          : x.dev->launch_chain_sync(*ch, nullptr, &err);
    return ok ? Took::kTaken : Took::kError;
}

}  // namespace banz::core::idx_wide
