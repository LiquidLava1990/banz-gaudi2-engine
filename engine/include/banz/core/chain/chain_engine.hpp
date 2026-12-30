// SPDX-License-Identifier: Apache-2.0
// Core chain step engine: what every engine that runs a step as its own compiled chains holds and does around a model's
// op builders. It keeps the card side, the Host-ECB arena, the optional chain route, the matrix templates a row count
// and the prepared state of each bucket; it compiles and stages a chain, prepares buckets, attaches a part to every
// bucket that takes it (all or nothing), and stamps a new kernel epoch on every staged chain. The model derives from it
// and gives the state of a bucket, its templates, its sentinel codec and its op builders. Header only, no switch.
#pragma once

#include "banz/core/chain/chain_queue.hpp"
#include "banz/core/chain/chain_stage.hpp"
#include "banz/core/chain_route.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace banz::core::chain {

// `return fail("why")`: sets the error and is false.
struct Refusal {
    std::string* err;
    bool operator()(std::string why) const {
        if (err != nullptr) *err = std::move(why);
        return false;
    }
};
inline Refusal refusal(std::string* err) noexcept { return Refusal{err}; }

// The engine's Host-ECB arena: slabs of `slab_bytes`, at most `max_bytes`; the made up addresses are a host test's.
struct ChainArenaRoom {
    size_t   slab_bytes        = 0u;
    size_t   max_bytes         = 0u;
    uint64_t made_up_dev_va    = 0ULL;
    uint32_t made_up_core_addr = 0u;
};

// The launches of one layer in two chains: `first`, and `rest` behind it (empty: the layer is one chain).
struct LayerHalves {
    std::vector<::ge::ChainOpSpec> first, rest;
};

// Two chains a layer: `ops_of(layer, halves)` gives the launches, `stage(ops, chain, err)` makes a staged chain and
// `first_staged(layer, ops)` runs between a layer's two. False on the first refusal; the caller drops both lists then.
template <typename Chain, typename OpsOf, typename Stage, typename FirstStaged>
bool stage_layer_halves(uint32_t layers, OpsOf&& ops_of, Stage&& stage, FirstStaged&& first_staged,
                        std::vector<Chain>& first, std::vector<Chain>& rest, std::string* err) {
    first = std::vector<Chain>(layers);
    rest  = std::vector<Chain>(layers);
    LayerHalves ops;
    for (uint32_t li = 0u; li < layers; ++li) {
        ops_of(li, ops);
        if (!stage(ops.first, first[li], err)) return false;
        first_staged(li, ops.first);
        if (!ops.rest.empty() && !stage(ops.rest, rest[li], err)) return false;
    }
    return true;
}

// What a bucket says when a part is attached to all of them.
enum class Attached : uint8_t { kSkipped, kDone, kRefused };

// Model: State (a bucket: `rows`, `ready`; each_chain(fn) and each_sum_chain(fn) when it stamps epochs), Templates (the
// matrix templates of a row count), Backend (a ChainBackend), Chain (a PatchedHostChain) and Codec (its sentinels).
template <typename Model>
class ChainEngine {
public:
    using State     = typename Model::State;
    using Templates = typename Model::Templates;
    using Backend   = typename Model::Backend;
    using Chain     = typename Model::Chain;
    using Ops       = std::vector<::ge::ChainOpSpec>;

    ChainEngine()                              = default;
    ChainEngine(const ChainEngine&)            = delete;
    ChainEngine& operator=(const ChainEngine&) = delete;

    virtual void clear() noexcept = 0;

    // The state of a bucket's key, its templates by rows; nullptr when there are none.
    const State* bucket_state(uint32_t key) const noexcept {
        const auto it = buckets_.find(key);
        return it != buckets_.end() ? it->second.get() : nullptr;
    }
    const Templates* mme_bank(uint32_t rows) const noexcept {
        const auto it = mme_banks_.find(rows);
        return it != mme_banks_.end() ? &it->second : nullptr;
    }
    size_t host_ecb_used_bytes() const noexcept { return host_ecb_.used_bytes(); }

    // The chain route when the engine has one, else nullptr; chains handed over through it (0 without).
    const ::banz::core::ChainRoute* step_route() const noexcept { return step_route_.get(); }
    uint64_t step_route_handoffs() const noexcept { return step_route_ != nullptr ? step_route_->handoffs() : 0u; }

    // Stamps `epoch` on every staged chain: kernels loaded later (a boot's prewarm) move the card's epoch, the engine's
    // own stay as they are. An epoch the engine knows is only put on the sum chains, which may be attached since.
    void sync_kernel_epoch(uint64_t epoch) noexcept {
        if (epoch == 0ULL) return;
        const bool known      = epoch == backend_.kernel_epoch;
        backend_.kernel_epoch = epoch;
        const auto stamp      = [epoch](Chain& ch) noexcept {
            if (ch.valid) ch.prepared.kernel_epoch = epoch;
        };
        for (auto& kv : buckets_) {
            if (!kv.second) continue;
            if (!known) kv.second->each_chain(stamp);
            kv.second->each_sum_chain(stamp);
        }
    }
    void sync_live_epoch() noexcept {
        if (backend_.live_kernel_epoch_fn) sync_kernel_epoch(backend_.live_kernel_epoch_fn());
    }

protected:
    ~ChainEngine() = default;

    // The chain route over `setup`'s spec, with the card's own numbers; none when it names no spec. A spec that does not
    // load is a refusal that names it.
    bool open_route(::banz::core::ChainRouteSetup setup, std::string* err) {
        step_route_.reset();
        if (setup.spec_path.empty()) return true;
        setup.num_tpc   = backend_.num_tpc;
        setup.sram_base = backend_.sram_base;
        step_route_     = ::banz::core::ChainRoute::make(setup, err);
        return step_route_ != nullptr;
    }

    bool open_arena(const ChainArenaRoom& room, ::banz::core::ChainPoolBudget* budget, std::string* err) {
        host_ecb_.set_budget(budget);
        return backend_.use_scal_host_ecb
                   ? host_ecb_.init_scal(backend_.owner_scal, room.slab_bytes, err, room.max_bytes)
                   : host_ecb_.init_cpu(room.slab_bytes, room.made_up_dev_va, room.made_up_core_addr, room.max_bytes);
    }

    // `stage` on the final op list and build options, as a whole step of the route when there is one.
    bool through_route(const Ops& ops, const ::ge::ChainBuildOptions& opts, const ::banz::core::ChainStageFn& stage,
                       std::string* err) {
        return step_route_ != nullptr ? step_route_->build(ops, opts, stage, err) : stage(ops, opts, err);
    }
    bool compile_chain(const Ops& ops, const ::ge::ChainBuildOptions& opts, ::ge::CompiledChainImages& out,
                       std::string* err) {
        if (step_route_ == nullptr) return backend_.compile_fn(ops, opts, out, err);
        return through_route(ops, opts, [&](const Ops& o, const ::ge::ChainBuildOptions& b, std::string* e) {
            return backend_.compile_fn(o, b, out, e);
        }, err);
    }

    // The images scanned for the model's patch sites and staged; `ch` brings what the caller knows of the chain.
    bool stage_compiled(const ::ge::CompiledChainImages& compiled, Chain ch, Chain& out, std::string* err) {
        if constexpr (requires { ch.wave_op9_count; }) ch.wave_op9_count = compiled.wave_op9_count;
        if (!stage_scanned_chain(compiled, backend_, host_ecb_, typename Model::Codec{}, ch, err)) return false;
        out = std::move(ch);
        return out.valid;
    }

    // Every bucket of `rows`, each with its templates (`usable(templates)`, else `missing` and the row count) through
    // `prepare(rows, templates, err)`. A refusal clears the engine. True once a bucket stands.
    template <typename Usable, typename Prepare>
    bool prepare_buckets(const std::vector<uint32_t>& rows, const char* missing, Usable&& usable, Prepare&& prepare,
                         std::string* err) {
        for (uint32_t r : rows) {
            const Templates* t  = mme_bank(r);
            const bool       ok = t != nullptr && usable(*t);
            if (!ok) refusal(err)(missing + std::to_string(r));
            if (ok && prepare(r, *t, err)) continue;
            clear();
            return false;
        }
        initialized_ = !buckets_.empty();
        return initialized_;
    }
    void keep_bucket(uint32_t key, std::unique_ptr<State> state) {
        state->ready = true;
        if (step_route_ != nullptr) step_route_->bucket_built(state->rows);
        buckets_[key] = std::move(state);
    }
    // A model's clear() ends with this one.
    void drop_buckets() noexcept {
        buckets_.clear();
        mme_banks_.clear();
        host_ecb_.reset();
        initialized_ = false;
    }

    // `attach(state)` on every bucket, all or nothing: the first refusal runs `undo()`. No bucket that took it is a
    // refusal too (`none`).
    template <typename Attach, typename Undo>
    bool attach_each(Attach&& attach, Undo&& undo, const char* none, std::string* err) {
        bool any = false;
        for (auto& kv : buckets_) {
            const Attached a = attach(*kv.second);
            if (a == Attached::kRefused) {
                undo();
                return false;
            }
            any = any || a == Attached::kDone;
        }
        return any || refusal(err)(none);
    }
    template <typename Fn>
    void each_bucket(Fn&& fn) noexcept {
        for (auto& kv : buckets_)
            if (kv.second) fn(*kv.second);
    }

    // Gives the card and host-arena images of staged chains back and forgets the chains.
    void release_chains(std::vector<Chain>& chains) noexcept {
        for (Chain& ch : chains) {
            release_hbm_images(backend_, ch);
            release_host_images(host_ecb_, ch);
        }
        chains.clear();
    }

    Backend                                   backend_{};
    std::unique_ptr<::banz::core::ChainRoute> step_route_;
    std::unordered_map<uint32_t, Templates>   mme_banks_;
    ::banz::core::HostEcbArena                host_ecb_;
    BucketMap<uint32_t, State>                buckets_;
    bool                                      initialized_ = false;
};

}  // namespace banz::core::chain
