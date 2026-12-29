// SPDX-License-Identifier: Apache-2.0
// The direct decode engine: a step of few rows as compiled chains of its own, one or two a layer, or the whole step in one
// chain with its sums inside. Images are compiled once a row count and patched in place each step; an image is patched
// again only behind a wait that follows its last launch. Attention: paged on the cores or batched on the matrix engine.
// Routed experts: inline on the card, ping pong tiles, or tiles counted by the card and sent by the host (one or two
// tiers). A bucket, kernel, weight or step it cannot run is declined and the caller's planned step takes it. The model
// gives its facts (Model below); rows, layouts, patch marks and banks are this folder's.
#pragma once

#include "banz/core/attention/kv_group_keys.hpp"
#include "banz/core/chain/chain_engine.hpp"
#include "banz/core/chain/dual_microbatch.hpp"
#include "banz/core/chain/counted_layer.hpp"
#include "banz/core/chain/count_chains.hpp"
#include "banz/core/chain/made_up_card.hpp"
#include "banz/core/chain/single_chain_admit.hpp"
#include "banz/core/chain/step_chain_opts.hpp"
#include "banz/core/chain/step_walk.hpp"
#include "banz/core/direct/double_buffer_experts.hpp"
#include "banz/core/direct/ffn_rows.hpp"
#include "banz/core/direct/whole_chain.hpp"
#include "banz/core/slack_probe.hpp"
#include "banz/core/steer/steer_session.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <optional>
#include <iterator>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace banz::core::direct {

// The chains of a bucket that differ while a step is steered (BANZ_CORE_STEER; empty while it is off): the attention
// chains whose first launch ends a steered layer, and the whole single chain. The others are the bucket's own.
struct DirectDecodeSteeredSet {
    std::vector<PatchedHostEcbChain> attn_chains;  // [num_layers], valid only where the plain chain is not taken
    SingleChainBucketPlan            single_chain_plan{};
    bool                             ready = false;
};

template <typename PingPong>
struct StepBucketState {
    uint32_t                               rows = 0u;
    DirectDecodeAttnSramLayout             attn_sram{};
    DirectDecodeRmwSramLayout              rmw_sram{};
    std::vector<PatchedHostEcbChain>       attn_chains;        // [num_layers] unbroken attention chains (or pre-idx split)
    std::vector<PatchedHostEcbChain>       attn_post_chains;   // [num_layers] post-idx attention chains (split layers only)
    std::vector<PatchedHostEcbChain>       short_mla_chains;   // lazy, alternate attention halves only
    std::vector<PatchedHostEcbChain>       ffn_prep_chains;    // [num_layers] unbroken ffn_prep chains
    // Exact count expert chains of a tier (`banz/core/chain/count_chains.hpp`): `fin[k]` ends with the Mode 2 direct BF16
    // store, `mid[k]` leaves FP32 in comm_acc, `ring` holds the warm copies of the full mid chain.
    ::banz::core::chain::CountTierChains<PatchedHostEcbChain> rmw_cap8;
    ::banz::core::chain::CountTierChains<PatchedHostEcbChain> rmw_cap32;  // rows >= 24
    PatchedHostEcbChain                    zero_expert_send;   // 1-op fallback when n_used == 0
    std::vector<PatchedHostEcbChain>              vmoe_chains;          // [num_layers] FFN stage + inline Vector-MoE (rows <= 16)
    std::vector<PatchedHostEcbChain>              ep4_pp_chains;        // [num_layers] FFN stage + EP4 SRAM Ping-Pong MoE (rows <= 6)
    std::vector<PatchedHostEcbChain>              ep4_pp_fallback_chains; // [num_layers] wider k_sram fallback EP4 Ping-Pong
    DdMmeAttnPlan                                 mme_attn_plan{};      // Active batched MME paged-attn plan
    std::vector<std::vector<DdMmeAttnPatchSite>>  mme_attn_patch_sites; // [num_layers] recorded Host-ECB patch sites
    uint64_t                                      mme_attn_layer_mask    = 0ULL; // bit `li` set => layer `li` uses batched MME attn
    uint32_t                                      mme_attn_keys_per_row  = 0u;   // Planned K (256 or 640) for this bucket
    uint32_t                                      mme_attn_keylist_mode  = 0u;   // 0=dense (K<=256), 1=sparse (K>256)
    bool                                          mme_attn_active        = false;
    bool                                          mme_attn_ondev_keylist = false; // true => on-device kv_keylist (0 host drains)
    bool                                          vmoe_ready          = false; // true => `run_ffn` launches `vmoe_chains`
    bool                                          ep4_pp_ready        = false; // true => `run_ffn` launches `ep4_pp_chains`
    bool                                          ep4_pp_fallback_ready = false; // true => overflow-safe wider k_sram tier staged
    bool                                          ep4_pp_using_fallback = false; // true => promoted to wider k_sram tier after spike
    bool                                          two_tier_route      = false; // true => cap=8 tier A + cap=32 tier B route
    bool                                          use_per_expert_fp4  = false; // true => real .bnzw per-expert VA Host-ECB patching
    std::vector<DirectDecodePagedAttnLayer>       paged_attn_layers;
    PingPong                                      ep4_pp_binding{};
    bool                                          has_ep4_pp_binding  = false;
    SingleChainBucketPlan                         single_chain_plan{};
    bool                                          single_chain_ready  = false;
    DirectDecodeSteeredSet                        steered{};
    bool                                          paged_attn_attached = false;
    bool                                          ready               = false;

    // The staged chains of a step layer by layer, and those of the whole step with its sums inside.
    template <typename Fn>
    void each_chain(Fn&& fn) {
        for (auto* set : {&attn_chains, &attn_post_chains, &short_mla_chains, &ffn_prep_chains, &rmw_cap8.mid, &rmw_cap8.fin, &rmw_cap8.ring,
                          &rmw_cap32.mid, &rmw_cap32.fin, &rmw_cap32.ring, &vmoe_chains, &ep4_pp_chains,
                          &ep4_pp_fallback_chains, &steered.attn_chains}) {
            for (PatchedHostEcbChain& ch : *set) fn(ch);
        }
        fn(zero_expert_send);
    }
    template <typename Fn>
    void each_sum_chain(Fn&& fn) {
        for (SingleChainBucketPlan* plan : single_chain_plans())
            for (auto& seg : plan->segments) fn(seg.chain);
    }
    // Every whole step chain the bucket keeps.
    std::array<SingleChainBucketPlan*, 2> single_chain_plans() noexcept {
        return {&single_chain_plan, &steered.single_chain_plan};
    }
};

// Compiler + launcher adapter allowing zero-overhead live `ge::DirectScalCard` binding AND
// 100% deterministic standalone CPU testing without linking `libhl-thunk.so` / `libscal.so`.
struct DirectDecodeBackend : ::banz::core::chain::ChainBackend {
    // The route read brings what the route kernel published for a layer: a route set's words are its cap=8
    // tiles, its cap=32 tiles (two tier buckets) and the ABI tag of a kernel that knows tiers; `need_tables`: every tile's
    // `local_eid` for per-expert FP4 patching.
    using ReadRouteMetaFn = std::function<bool(const ::banz::core::chain::CountedRead& rq, ::banz::core::chain::LayerCounts& out, std::string* err)>;
    // The card side (facts, compile, launch, wait, HBM staging, kernel epoch) is the core ChainBackend.
    // The RoCE AllReduce callback orders its own doorbells behind every chain already submitted on this
    // card (hardware pre-signal fence or its own host wait), so the engine need not drain ahead of it.
    bool            collective_orders_after_chains = false;
    ReadRouteMetaFn read_route_meta_fn;
    std::function<chain::dual_mb::Result(const DirectDecodeStepRequest&, uint32_t, uint32_t,
                                         DirectDecodeStepStats&, std::string*, bool)> dual_microbatch_fn;

    // Template binder for real `ge::DirectScalCard` (instantiated only when linked with `banz_f1`).
    template <typename CardT>
    static DirectDecodeBackend from_direct_scal_card(CardT& card) {
        DirectDecodeBackend b{};
        ::banz::core::chain::bind_direct_scal_card(card, b);
        return b;
    }

    // Standalone CPU backend for unit/parity tests (uses real Gaudi 2 QMAN/ECB binary image layout).
    static DirectDecodeBackend make_cpu_mock(LaunchAsyncFn on_launch = {}, WaitChainFn on_wait = {}) {
        DirectDecodeBackend b{};
        ::banz::core::chain::bind_made_up_card(b, std::move(on_launch), std::move(on_wait));
        b.compile_fn = [](const std::vector<::ge::ChainOpSpec>& ops, const ::ge::ChainBuildOptions& opts,
                          ::ge::CompiledChainImages& out, std::string* err) {
            return image_marks::build_synthetic_chain_ecb(ops, out, err, opts.mme_rw_qman_hbm_va, opts.tpc_rw_qman_hbm_va);
        };
        b.read_route_meta_fn = [](const ::banz::core::chain::CountedRead&, ::banz::core::chain::LayerCounts& out, std::string*) {
            out = {};
            return true;
        };
        return b;
    }
};

// What the core's chain step engine (banz/core/chain/chain_engine.hpp) holds for this one.
template <typename Model>
struct DirectDecodeChains {
    using State     = StepBucketState<typename Model::PingPong>;
    using Templates = DirectDecodeMmeBank;
    using Backend   = DirectDecodeBackend;
    using Chain     = PatchedHostEcbChain;
    using Codec     = image_marks::EcbSentinelCodec;
};

// Model: kWorld, is_bucket(rows, max_rows), kRouteLimits, its ping pong experts (PingPong, kPingPongMaxRows, ping_pong_blocker,
// ping_pong_layer, ping_pong_ops) and the names its messages say.
template <typename Model>
class StepEngine final : public ::banz::core::chain::ChainEngine<DirectDecodeChains<Model>> {
    using Base = ::banz::core::chain::ChainEngine<DirectDecodeChains<Model>>;
    using Base::attach_each, Base::backend_, Base::buckets_, Base::compile_chain, Base::drop_buckets, Base::each_bucket;
    using Base::host_ecb_, Base::initialized_, Base::keep_bucket, Base::mme_banks_, Base::open_arena, Base::open_route;
    using Base::prepare_buckets, Base::release_chains, Base::stage_compiled;

public:
    using State    = typename Base::State;
    using Ops      = typename Base::Ops;
    using PingPong = typename Model::PingPong;
    using Base::bucket_state, Base::mme_bank, Base::sync_live_epoch;

    StepEngine() = default;
    ~StepEngine() { clear(); }

    // Single-MME-bank convenience initializer (used by single-bucket callers & CPU unit tests).
    bool init(const DirectDecodeSwitches& cfg,
              const Dims& dims,
              const DirectDecodeBackend& backend,
              const DirectDecodeKernelBank& kernels,
              const DirectDecodeMmeBank& mme_bank,
              const std::vector<DirectDecodeLayerWeights>& layers,
              const DirectDecodeWorkspaceVas& ws,
              DirectDecodeRoceArFn roce_ar_fn,
              const std::vector<uint32_t>& buckets_to_prepare,
              std::string* err = nullptr,
              uint32_t rank = 0u) {
        std::unordered_map<uint32_t, DirectDecodeMmeBank> per_bucket;
        for (uint32_t rows : buckets_to_prepare) {
            per_bucket.emplace(rows, mme_bank);
        }
        return init_multi_bucket(cfg, dims, backend, kernels, per_bucket, layers, ws, std::move(roce_ar_fn), buckets_to_prepare, rank, err);
    }

    // Multi-bucket initializer: pre-compiles unbroken Attention, FFN-prep, and exact-K 45 MiB
    // SRAM RMW-MoE chains for every requested bucket using each bucket's exact MME templates.
    // Fails closed cleanly on any missing weight, missing kernel, SRAM overflow, or world != 4.
    bool init_multi_bucket(const DirectDecodeSwitches& cfg,
                           const Dims& dims,
                           const DirectDecodeBackend& backend,
                           const DirectDecodeKernelBank& kernels,
                           const std::unordered_map<uint32_t, DirectDecodeMmeBank>& mme_banks,
                           const std::vector<DirectDecodeLayerWeights>& layers,
                           const DirectDecodeWorkspaceVas& ws,
                           DirectDecodeRoceArFn roce_ar_fn,
                           const std::vector<uint32_t>& buckets_to_prepare,
                           uint32_t rank = 0u,
                           std::string* err = nullptr) {
        clear();
        cfg_       = cfg;
        dims_      = dims;
        backend_   = backend;
        kernels_   = kernels;
        mme_banks_ = mme_banks;
        layers_    = layers;
        ws_        = ws;
        roce_ar_   = std::move(roce_ar_fn);
        rank_      = rank;

        if (!cfg_.enabled) {
            return true; // Disabled by env: cleanly stay inactive (fail-closed fallback in try_step)
        }
        if (!inputs_ok(err) || !make_step_route(err)) return false;
        if (!open_arena(kArenaRoom, backend_.chain_pool_budget, err)) return false;

        std::vector<uint32_t> rows;
        std::copy_if(buckets_to_prepare.begin(), buckets_to_prepare.end(), std::back_inserter(rows),
                     [this](uint32_t r) { return Model::is_bucket(r, cfg_.max_rows); });
        const auto usable  = [](const DirectDecodeMmeBank& mb) { return mb.attn_ready() && mb.moe_cap8_ready(); };
        const auto prepare = [this](uint32_t r, const DirectDecodeMmeBank& mb, std::string* e) {
            if (!roce_ar_ || ws_.comm_tx_hbm_va == 0ULL || ws_.comm_rx_hbm_va == 0ULL) {
                return refusal(e)("DirectDecodeEngine HBM-only AllReduce requires valid RoceKsobCollective + HBM comm buffers");
            }
            return prepare_bucket(r, mb, e);
        };
        return prepare_buckets(rows, "DirectDecodeEngine missing required MME templates for bucket ", usable, prepare, err);
    }

    void clear() noexcept override {
        detach_single_chain_ar();
        detach_ep4_pingpong();
        drop_buckets();
    }

    bool ready() const noexcept { return initialized_ && cfg_.enabled; }

    bool supports_bucket(uint32_t rows) const noexcept {
        return ready() && Model::is_bucket(rows, cfg_.max_rows) &&
               buckets_.find(rows) != buckets_.end();
    }

    const DirectDecodeWorkspaceVas& workspace() const noexcept { return ws_; }
    const DirectDecodeKernelBank&   kernels() const noexcept { return kernels_; }
    const Dims&         dims() const noexcept { return dims_; }
    const DirectDecodeSwitches&       config() const noexcept { return cfg_; }
    bool backend_collective_orders_after_chains() const noexcept { return backend_.collective_orders_after_chains; }
    const DirectDecodeLayerWeights* layer_weights(uint32_t li) const noexcept {
        return (li < layers_.size()) ? &layers_[li] : nullptr;
    }

    // Optional steering (BANZ_CORE_STEER): `card` holds the plan, the tables and the steered stage kernel and must
    // outlive the engine's buckets. Bound before the paged attach; without it no steered chain is ever built.
    void bind_steer(const ::banz::core::steer::Card* card) noexcept {
        steer_ = (card != nullptr && card->on()) ? card : nullptr;
    }

    // True when a steered step of `rows` rows runs here (its chains hold the steering), not in the planned step.
    bool steers_bucket(uint32_t rows) const noexcept {
        const State* bs = bucket_state(rows);
        return bs != nullptr && bs->steered.ready;
    }

    // Upgrades a prepared bucket's Attention chains to embed live multi-slot paged/sparse
    // attention and its fused KV launch.
    bool attach_paged_bucket(uint32_t rows,
                             const std::vector<DirectDecodePagedAttnLayer>& paged_layers,
                             std::string* err = nullptr) {
        State* bs = paged_bucket(rows, paged_layers, err);
        if (bs == nullptr) return false;
        const DirectDecodeMmeBank& mb = *mme_bank(rows);
        PagedAttach                at{};
        at.matrix = plan_matrix_attn(*bs, mb, at.plan);
        if (at.matrix && kernels_.dd_kv_keylist.valid() && ::banz::core::attn_group_keys_on()) {
            at.groups              = launches::dd_kv_group_plan(paged_layers);
            at.plan.keylist_source = at.groups.source;
        }
        at.made_list.resize(dims_.num_layers, 0u);
        at.sites.resize(dims_.num_layers);
        at.steered.ready = steer_ != nullptr;
        at.steered.attn_chains.resize(at.steered.ready ? dims_.num_layers : 0u);
        const auto ops_of = [&](uint32_t li, ::banz::core::chain::LayerHalves& ops) {
            paged_layer_ops(at, *bs, mb, li, paged_layers[li], ops);
        };
        const auto steer = [&](uint32_t li, Ops& ops) {
            if (!at.steered.ready || !steers_head(li)) return;
            at.steered.ready = steer_head(li, rows, ops, &at.steer_why) &&
                               compile_and_stage_chain(ops, at.steered.attn_chains[li], &at.steer_why);
        };
        std::vector<PatchedHostEcbChain> pre, post;
        if (!stage_halves(ops_of, steer, pre, post, err)) return false;
        if (steer_ != nullptr) log_steered_set(rows, at.steered.ready, at.steer_why);
        bs->steered           = at.steered.ready ? std::move(at.steered) : DirectDecodeSteeredSet{};
        bs->attn_chains       = std::move(pre);
        bs->attn_post_chains  = std::move(post);
        if (!bs->short_mla_chains.empty()) {
            release_chains(bs->short_mla_chains);
            bs->short_mla_chains.clear();
        }
        bs->paged_attn_layers = paged_layers;
        if (!at.plan.keylist_source.empty()) log_group_keys(rows, at.groups, at.plan.keylist_source, at.group_restarts);
        take_matrix_attn(*bs, at);
        bs->paged_attn_attached = true;
        return true;
    }

    // Attaches the inline on-card Vector-MoE to every prepared bucket of at most 16
    // rows: their FFN stage then runs as one chain a layer, with no route read and no host drain inside it.
    // False with the reason in `err` when the flag is off, the loaded ELFs or the weights cannot run
    // `b.layout`, or the scratch slab is short; every bucket then keeps the RMW-MoE path.
    bool attach_vmoe(const DirectDecodeVmoeBinding& b, std::string* err = nullptr) {
        const auto fail = refusal(err);
        if (!ready()) return fail("DirectDecodeEngine not initialized");
        if (!cfg_.inline_vmoe) return fail(std::string(Model::kInlineSwitch) + " is off");
        if (!b.kernels_loaded()) return fail(std::string("vmoe: ") + Model::kInlineKernels + " not loaded");
        if (b.layers.size() != dims_.num_layers) return fail("vmoe: layer weight count mismatch");
        if (const char* why = launches::dd_vmoe_layout_blocker(b.layout, dims_, b.weights_swz, b.f8_k_tail64)) {
            return fail(std::string("vmoe: ") + why);
        }
        for (uint32_t li = 0u; li < dims_.num_layers; ++li) {
            if (!b.layers[li].valid()) return fail("vmoe: missing expert weight window on layer " + std::to_string(li));
        }
        // All or nothing: the caller frees the scratch slab on a refusal, so no bucket may keep a chain on it.
        const auto attach = [&](State& bs) {
            if (!bs.ready || bs.rows > launches::kDdVmoeMaxRows || bs.ep4_pp_ready) return Attached::kSkipped;
            return attach_vmoe_bucket(bs, b, err) ? Attached::kDone : Attached::kRefused;
        };
        if (!attach_each(attach, [this] { detach_vmoe(); }, "vmoe: no prepared bucket of at most 16 rows", err)) return false;
        vmoe_layout_ = b.layout;
        return true;
    }

    // Puts every bucket back on the RMW-MoE path (their staged inline images stay in the Host-ECB arena).
    void detach_vmoe() noexcept {
        for (auto& kv : buckets_) {
            kv.second->vmoe_ready = false;
            kv.second->vmoe_chains.clear();
        }
    }

    bool vmoe_active(uint32_t rows) const noexcept {
        const State* bs = bucket_state(rows);
        return bs != nullptr && bs->vmoe_ready;
    }
    const char* vmoe_layout_name() const noexcept { return vmoe_layout_.name(); }

    // Attaches the SRAM ping pong experts with their queue made on the card
    // to prepared buckets of at most kPingPongMaxRows rows. Strictly disjoint from `inline_vmoe` and `rmw_moe`,
    // supports both live 4D-strided EP4 `.bnzw` packs and contiguous `w1||w3` EP4 packs,
    // enforces HBM-only `recipe_base[1]` (`validate_dyn_hbm_qman_pair` + HostEcbArena non-overlap),
    // and fails closed cleanly on any invariant violation.
    bool attach_ep4_pingpong(const PingPong& b, std::string* err = nullptr) {
        const auto fail = refusal(err);
        if (!ready()) return fail("DirectDecodeEngine not initialized");
        if (!cfg_.ep4_pingpong) return fail(std::string(Model::kPingPongSwitch) + " is off");
        if (const char* why = Model::ping_pong_blocker(dims_)) return fail(std::string("ep4_pingpong: ") + why);
        if (!ep4_binding_ok("ep4_pingpong", b, err)) return false;
        const auto attach = [&](State& bs) {
            if (!bs.ready || bs.rows > Model::kPingPongMaxRows || bs.vmoe_ready) return Attached::kSkipped;
            if (!stage_ep4_pingpong_chains(bs, b, err)) return Attached::kRefused;
            bs.ep4_pp_binding     = b;
            bs.has_ep4_pp_binding = true;
            return Attached::kDone;
        };
        return attach_each(attach, [this] { detach_ep4_pingpong(); },
                           "ep4_pingpong: no eligible prepared bucket with rows <= 6", err);
    }

    void detach_ep4_pingpong() noexcept {
        each_bucket([this](State& bs) {
            release_chains(bs.ep4_pp_chains);
            bs.ep4_pp_ready = false;
            drop_ep4_fallback(bs);
            bs.ep4_pp_binding     = PingPong{};
            bs.has_ep4_pp_binding = false;
        });
    }

    bool attach_ep4_pingpong_fallback(const PingPong& b, std::string* err = nullptr) {
        const auto fail = refusal(err);
        if (!ready()) return fail("DirectDecodeEngine not initialized");
        if (!cfg_.ep4_pingpong) return fail(std::string(Model::kPingPongSwitch) + " is off");
        if (!ep4_binding_ok("ep4_pingpong_fallback", b, err)) return false;
        const auto attach = [&](State& bs) {
            if (!bs.ready || !bs.ep4_pp_ready || bs.rows > Model::kPingPongMaxRows) return Attached::kSkipped;
            if (!stage_ep4_pingpong_chains_into(bs, b, bs.ep4_pp_fallback_chains, err)) return Attached::kRefused;
            bs.ep4_pp_fallback_ready = true;
            return Attached::kDone;
        };
        const auto undo = [this] { each_bucket([this](State& bs) { drop_ep4_fallback(bs); }); };
        return attach_each(attach, undo, "ep4_pingpong_fallback: no active primary EP4 Ping-Pong bucket", err);
    }

    bool promote_ep4_pingpong_to_fallback(uint32_t rows) noexcept {
        auto it = buckets_.find(rows);
        if (it == buckets_.end() || !it->second || !it->second->ep4_pp_fallback_ready) return false;
        detach_single_chain_ar_bucket(*it->second);
        it->second->ep4_pp_using_fallback = true;
        return true;
    }

    // Attaches unbroken Single-Chain In-Chain RoCEv2 AllReduce mega-chains
    // to eligible `rows <= 6` buckets (or a single bucket when `target_rows != 0`).
    // Collapses per-layer Attention + RoCE AR + EP4 Ping-Pong FFN + RoCE AR into 1..N mega-chains
    // with all 80 RoCEv2 AllReduces executed in-chain via `ge::ChainOpKind::kRoceInChainAr`.
    bool attach_single_chain_ar(const DirectDecodeSingleChainArBinding& bind,
                                std::string* err = nullptr,
                                uint32_t target_rows = 0u) {
        const auto fail = refusal(err);
        if (!ready()) return fail("DirectDecodeEngine not initialized");
        if (!cfg_.single_chain_ar) return fail(std::string(Model::kWholeStepSwitch) + " is off");
        if (!bind.valid(err)) return false;
        if (bind.rank != rank_ || bind.world_size != dims_.world_size) {
            return fail("single_chain_ar: rank/world_size mismatch");
        }
        sync_live_epoch();
        const auto attach = [&](State& bs) { return attach_single_chain_ar_bucket(bs, bind, target_rows, err); };
        return attach_each(attach, [] {}, "single_chain_ar: no eligible prepared EP4 Ping-Pong bucket with rows <= 6", err);
    }

    void detach_single_chain_ar_bucket(State& bs) noexcept {
        for (SingleChainBucketPlan* plan : bs.single_chain_plans()) {
            ::banz::core::chain::release_sum_chain(backend_, plan->segments);
            *plan = SingleChainBucketPlan{};
        }
        bs.single_chain_ready = false;
    }

    void detach_single_chain_ar() noexcept {
        each_bucket([this](State& bs) { detach_single_chain_ar_bucket(bs); });
    }

    bool single_chain_ar_active(uint32_t rows) const noexcept {
        const State* bs = bucket_state(rows);
        return bs != nullptr && bs->single_chain_ready && bs->single_chain_plan.valid();
    }

    uint32_t single_chain_segment_count(uint32_t rows) const noexcept {
        const State* bs = bucket_state(rows);
        return (bs != nullptr && bs->single_chain_ready)
                   ? static_cast<uint32_t>(bs->single_chain_plan.segments.size())
                   : 0u;
    }

    size_t single_chain_mme_hbm_bytes(uint32_t rows) const noexcept {
        const State* bs = bucket_state(rows);
        return (bs != nullptr && bs->single_chain_ready) ? bs->single_chain_plan.totals.card_bytes : 0u;
    }

    size_t single_chain_tpc_host_bytes(uint32_t rows) const noexcept {
        const State* bs = bucket_state(rows);
        return (bs != nullptr && bs->single_chain_ready) ? bs->single_chain_plan.totals.host_bytes : 0u;
    }

    bool ep4_pingpong_using_fallback(uint32_t rows) const noexcept {
        const State* bs = bucket_state(rows);
        return bs != nullptr && bs->ep4_pp_using_fallback;
    }

    bool ep4_pingpong_active(uint32_t rows) const noexcept {
        const State* bs = bucket_state(rows);
        return bs != nullptr && bs->ep4_pp_ready;
    }

    // The wide image is never replaced or edited here. Build the complete
    // alternate half once, using the same query, index split, waits and send.
    // Only the current request may select it, after its own list DMA succeeds.
    std::optional<bool> prepare_short_mla(const State& expected, uint32_t li, DdShortMlaStep& live, std::string* err) {
        State* bs = ::banz::core::chain::find_bucket(buckets_, expected.rows, bucket_ready);
        if (bs != &expected || li >= dims_.num_layers || li >= bs->paged_attn_layers.size() ||
            bs->single_chain_ready || bs->mme_attn_ondev_keylist || !bs->mme_attn_plan.keylist_source.empty())
            return std::nullopt;
        const auto& pa = bs->paged_attn_layers[li];
        const auto& lw = layers_[li];
        const bool split = pa.split_for_idx;
        if (split != (li < bs->attn_post_chains.size() && bs->attn_post_chains[li].valid)) return std::nullopt;
        auto& images = bs->short_mla_chains;
        if (images.empty()) images.resize(dims_.num_layers);
        auto& image = images[li];
        auto& lists = live.lists;
        if (!live.exact_image_verified || !live.plain_dense_sink || !live.producers_ready ||
            !live.list_generation || live.list_generation != live.page_generation ||
            !live.k_cache_va || !live.win_cache_va || !live.sink_va) return std::nullopt;
        if (!image.valid) {
            // The paged builder substitutes these exact two sentinels before
            // checking live bindings. The request admits no VA overrides.
            if (live.k_cache_va && live.k_cache_va == lw.comp_kv_base_va) live.k_cache_va = make_ecb_sentinel_va(EcbPatchTag::kCompKvAddr);
            if (live.win_cache_va && live.win_cache_va == lw.win_kv_base_va) live.win_cache_va = make_ecb_sentinel_va(EcbPatchTag::kWinKvAddr);
            Ops pre, post;
            std::vector<DdMmeAttnPatchSite> sites;
            bool matrix = false, device = false, compact = false;
            launches::build_paged_attn_chain_ops(li, bs->rows, dims_, cfg_, bs->attn_sram, kernels_, *mme_bank(bs->rows),
                lw, ws_, pa, ws_.comm_rx_hbm_va, ws_.comm_tx_hbm_va, pre, post, &bs->mme_attn_plan,
                &sites, &matrix, &device, &live, &compact);
            if (!compact && lists.keys_per_row == 640u) return std::nullopt;
            const auto& ops = split ? post : pre;
            if (!matrix || device || !compact || lists.keys_per_row != 128u || sites.empty() ||
                !compile_and_stage_chain(ops, image, err)) {
                if (err && err->empty()) *err = "short MLA chain staging failed";
                return false;
            }
        } else {
            // The session has just revalidated all 3840 entries against this
            // attachment. Preserve holes and duplicates at their original columns.
            if (lists.keys_per_row != 640u || lists.rows != 6u) return std::nullopt;
            for (size_t q = 1; q < 6u; ++q) {
                std::memmove(lists.pb + q * 128, lists.pb + q * 640, 128 * sizeof(*lists.pb));
                std::memmove(lists.sl + q * 128, lists.sl + q * 640, 128 * sizeof(*lists.sl));
                std::memmove(lists.mask + q * 4, lists.mask + q * 20, 4 * sizeof(*lists.mask));
            }
            lists.keys_per_row = 128u;
        }
        EcbPatchValues pv{};
        pv.set_va(EcbPatchTag::kWinKvAddr, lw.win_kv_base_va);
        pv.set_va(EcbPatchTag::kCompKvAddr, lw.comp_kv_base_va);
        pv.set_va(EcbPatchTag::kFinDstAddr, ws_.comm_tx_hbm_va);
        size_t count = 0;
        if (!image.patch(pv, &count)) {
            if (err) *err = "short MLA Host-ECB patch failed";
            return false;
        }
        return true;
    }

    bool try_short_mla_step(const DirectDecodeStepRequest& req, DirectDecodeStepStats* stats, std::string* err,
                            const uint64_t& selected, uint64_t& submitted) {
        return try_step_impl<true>(req, stats, err, &selected, &submitted);
    }


    // Fail-closed eligibility gate + the whole step's unbroken-chain decode execution.
    // Returns `false` with empty `err` when declining (caller falls back cleanly to standard `step_launch`).
    // Returns `false` with non-empty `err` ONLY on a real runtime hardware/collective fault.
    //
    // Host drains: the host blocks on in-flight chains only where it touches what they wrote itself (a hook,
    // the route read, the step end). Ahead of a RoCE AllReduce the drain is skipped
    // when the collective orders its doorbells behind in-flight chains (`collective_orders_after_chains`).
    // Host-ECB reuse stays race-free: an image is re-patched only behind a drain point that follows its last
    // launch (attention images once per step; RMW-MoE images after the next layer's route read, which drains).
    bool try_step(const DirectDecodeStepRequest& req,
                  DirectDecodeStepStats* out_stats = nullptr,
                  std::string* err = nullptr) {
        return try_step_impl<false>(req, out_stats, err, nullptr, nullptr);
    }

private:
    template<bool Short>
    bool try_step_impl(const DirectDecodeStepRequest& req, DirectDecodeStepStats* out_stats, std::string* err,
                       const uint64_t* selected, uint64_t* submitted) {
        if (!can_handle_request(req)) {
            return false; // Clean decline -> standard step_launch fallback
        }
        State* bucket = ::banz::core::chain::find_bucket(buckets_, req.bucket_rows, bucket_ready);
        if (bucket == nullptr) {
            return false;
        }
        const bool ordered = backend_.collective_orders_after_chains && !cfg_.drain_before_roce_ar;
        ::banz::core::chain::StepWalkRules rules{};
        rules.timeout_ms    = cfg_.chain_timeout_ms;
        rules.sums_ordered  = ordered;
        rules.hooks_ordered = ordered && cfg_.async_ordered_hooks && req.hooks.async_ordered_hooks &&
                              (!bucket->mme_attn_active || bucket->mme_attn_ondev_keylist);
        rules.timed         = req.profile_timing;
        StepRun run(req, *bucket, backend_, rules, err);
        if (ws_.comm_tx_hbm_va == 0ULL) {
            if (err != nullptr) *err = "DirectDecodeEngine null comm_tx_va (DMAR guard)";
            return false;
        }

        const auto t_step0 = StepClock::now();
        StepParts  parts{*this, run};
        const auto body = [&](std::string* e) {
            if (backend_.dual_microbatch_fn && chain::dual_mb::enabled()) {
                const bool eligible = !req.steered && !req.has_tree_meta && !rules.hooks_ordered &&
                    !req.hooks.engram_layer_fn && !req.hooks.kv_source_layer_fn && !req.hooks.target_tap_fn;
                const auto result = backend_.dual_microbatch_fn(req, dims_.num_layers, dims_.hidden_size,
                                                                run.stats, e, eligible);
                if (result == chain::dual_mb::Result::failed) return false;
                run.dual_completed = result == chain::dual_mb::Result::completed;
                if (run.dual_completed) return true;
            }
            if constexpr (Short) {
                ShortParts live{parts, *selected, *submitted};
                return ::banz::core::chain::walk_layers(run.walk, live, dims_.num_layers, e);
            }
            return can_run_single_chain_ar(run) ? walk_single_chain(run, parts, e)
                                                : ::banz::core::chain::walk_layers(run.walk, parts, dims_.num_layers, e);
        };
        if (!::banz::core::chain::walk_step(run.walk, req.hooks.before_layers_fn, body, req.hooks.after_layers_fn, err)) return false;
        run.stats.step_us = us_since(t_step0);
        if (out_stats != nullptr) *out_stats = run.all_stats();
        return true;
    }

public:
    bool can_handle_request(const DirectDecodeStepRequest& req) const noexcept {
        if (!ready()) return false;
        if (req.world_size != 0u && req.world_size != Model::kWorld) return false;
        if (req.is_mtp_graph) return false;
        // A masked flat batch has no per-path ownership for source writes.
        // Private direct-chain rows enter as ordinary contiguous sequences.
        if (req.has_tree_meta && (req.has_kv_sources || req.has_index_sources)) return false;
        if (req.has_custom_rope_pos && (ws_.kv_pos_va == 0ULL || ws_.kv_pos_va == ws_.rope_pos_va)) return false;
        if (req.active_rows == 0u || req.active_rows > req.bucket_rows) return false;
        if (!Model::is_bucket(req.bucket_rows, cfg_.max_rows)) return false;
        const State* bucket = ::banz::core::chain::find_bucket(buckets_, req.bucket_rows, bucket_ready);
        if (bucket == nullptr) return false;
        if (req.has_tree_meta && (!bucket->paged_attn_attached || bucket->mme_attn_active)) return false;
        if (req.steered && !bucket->steered.ready) return false;
        if (req.require_full_step_hooks) {
            if (!req.hooks.before_layers_fn || !req.hooks.after_layers_fn) return false;
            if (req.has_engram && !req.hooks.engram_layer_fn) return false;
            if (req.has_kv_sources && !req.hooks.kv_source_layer_fn) return false;
            if (req.has_target_taps && !req.hooks.target_tap_fn) return false;
        }
        return true;
    }

private:
    using StepClock = std::chrono::steady_clock;

    using Attached = ::banz::core::chain::Attached;

    static constexpr size_t kHostEcbMaxBytes = 960u * 1024u * 1024u;  // inside host_shared, a slab of 32 MiB at a time
    static constexpr ::banz::core::chain::ChainArenaRoom kArenaRoom{32u * 1024u * 1024u, kHostEcbMaxBytes, 0x0000100080000000ULL,
                                                                    0x50000000u};
    // Ring copies are optional (a missing copy costs one drain), so they never take the arena's second half
    // away from the mandatory chains of later buckets and paged-attention attaches.
    static constexpr size_t kHostEcbRingBudgetBytes = kHostEcbMaxBytes / 2u;

    static ::banz::core::chain::Refusal refusal(std::string* err) noexcept { return ::banz::core::chain::refusal(err); }

    // What init was handed, checked before anything is built.
    bool inputs_ok(std::string* err) const {
        const auto fail = refusal(err);
        if (dims_.world_size != Model::kWorld) return fail("DirectDecodeEngine requires world_size == " + std::to_string(Model::kWorld));
        if (rank_ >= Model::kWorld) return fail("DirectDecodeEngine rank out of range [0.." + std::to_string(Model::kWorld - 1u) + "]");
        if (layers_.size() != dims_.num_layers || layers_.empty()) return fail("DirectDecodeEngine layer weight count mismatch");
        for (size_t li = 0u; li < layers_.size(); ++li) {
            if (!layers_[li].valid()) return fail("DirectDecodeEngine missing required weight VA on layer " + std::to_string(li));
            // The route kernel writes one cap=8 tile per local expert of a route set into a fixed [9, 96] table.
            if (route_set_experts_ok(layers_[li].local_n_experts)) continue;
            return fail("DirectDecodeEngine local expert count outside [1, 96] a route set on layer " + std::to_string(li));
        }
        if (const std::string why = moe_geometry_blocker(); !why.empty()) return fail("DirectDecodeEngine " + why);
        if (!kernels_.core_complete()) return fail("DirectDecodeEngine missing required decode TPC kernel ELFs");
        if (!ws_.valid()) return fail("DirectDecodeEngine missing required workspace VA");
        if (backend_.compile_fn && backend_.launch_async_fn && backend_.wait_chain_fn) return true;
        return fail("DirectDecodeEngine backend callbacks incomplete");
    }

    // A paged attach as it is planned and staged: the matrix attention's form, who makes and who reads a key list, and
    // what the layers' launches turned out to use.
    struct PagedAttach {
        DdMmeAttnPlan                                plan{};
        bool                                         matrix = false;
        ::banz::core::KvGroupPlan                    groups{};
        uint32_t                                     group_restarts = 0u;
        std::vector<uint8_t>                         made_list;
        std::vector<std::vector<DdMmeAttnPatchSite>> sites;
        uint64_t                                     layer_mask    = 0ULL;
        bool                                         all_on_device = true;
        DirectDecodeSteeredSet                       steered{};
        std::string                                  steer_why;
    };

    // The prepared bucket whose layers `paged_layers` can take, else nullptr with the reason.
    State* paged_bucket(uint32_t rows, const std::vector<DirectDecodePagedAttnLayer>& paged_layers, std::string* err) const {
        const auto fail = [err](std::string why) -> State* { return refusal(err)("DirectDecodeEngine " + why), nullptr; };
        if (!ready()) return fail("not initialized");
        State* bs = ::banz::core::chain::find_bucket(buckets_, rows, bucket_ready);
        if (bs == nullptr || mme_bank(rows) == nullptr) return fail("bucket " + std::to_string(rows) + " not prepared");
        if (paged_layers.size() != dims_.num_layers) return fail("paged attention layer count mismatch");
        if (!kernels_.kv_prep_fused_bf16.valid()) return fail(std::string("missing ") + Model::kKvPrepKernel + " ELF");
        for (uint32_t li = 0u; li < dims_.num_layers; ++li) {
            if (!paged_layers[li].valid()) return fail("invalid paged attention params at L" + std::to_string(li));
        }
        return bs;
    }

    // Opt-in batched MME paged attention (batched_mme_attn): fail-closed
    // to TPC `mla_dsa_attn_decode_sink_bf16` whenever any kernel, BGEMM template, workspace buffer or SRAM tile fails.
    bool plan_matrix_attn(const State& bs, const DirectDecodeMmeBank& mb, DdMmeAttnPlan& plan) const {
        const uint32_t keys = mb.dd_mme_attn_keys;
        if (!cfg_.batched_mme_attn || bs.rows < kDdMmeAttnMinRows || !DdMmeAttnShape::is_bucket(bs.rows) ||
            !kernels_.mme_attn_complete() || !mb.dd_mme_attn_ready() || ws_.dd_mme_attn_pb_va == 0ULL ||
            ws_.dd_mme_attn_sl_va == 0ULL || ws_.dd_mme_attn_mask_va == 0ULL || keys > ws_.dd_mme_attn_max_keys) {
            return false;
        }
        if (!DdMmeAttnShape::plan(dims_.mme_attn, bs.rows, keys, DdMmeAttnSramLayout::free_after(bs.attn_sram), plan.shape) ||
            !DdMmeAttnSramLayout::build_after(bs.attn_sram, plan.shape, plan.sram) ||
            plan.sram.combined_bytes() > kDirectDecodeMaxSramBytes) {
            return false;
        }
        plan.kernels      = DdMmeAttnKernels{kernels_.kv_gather_bf16, kernels_.mme_dsa_softmax_bf16, kernels_.mme_prefill_flash_sink, kernels_.kv_gather_vectors};
        plan.qk_tmpl      = &mb.dd_mme_attn_qk;
        plan.pv_tmpl      = &mb.dd_mme_attn_pv;
        plan.gather_pb_va = make_ecb_sentinel_va(EcbPatchTag::kDdAttnGatherPbAddr);
        plan.gather_sl_va = make_ecb_sentinel_va(EcbPatchTag::kDdAttnGatherSlAddr);
        plan.mask_va      = make_ecb_sentinel_va(EcbPatchTag::kDdAttnMaskAddr);
        return true;
    }

    // Layer `li` of a paged attach: its launches, and what they use kept in `at`.
    void paged_layer_ops(PagedAttach& at, const State& bs, const DirectDecodeMmeBank& mb, uint32_t li,
                         const DirectDecodePagedAttnLayer& pa, ::banz::core::chain::LayerHalves& ops) const {
        auto& source = at.plan.keylist_source;
        if (::banz::core::kv_group_reads_list(source, li) && at.made_list[source[li]] == 0u) {
            ::banz::core::kv_group_restart(source, li);  // its maker fell back: this one makes them
            ++at.group_restarts;
        }
        bool used_mme = false, used_list = false;
        launches::build_paged_attn_chain_ops(li, bs.rows, dims_, cfg_, bs.attn_sram, kernels_, mb, layers_[li], ws_, pa,
                                               ws_.comm_rx_hbm_va, ws_.comm_tx_hbm_va, ops.first, ops.rest,
                                               at.matrix ? &at.plan : nullptr, &at.sites[li], &used_mme, &used_list);
        at.made_list[li] = used_mme && used_list && !::banz::core::kv_group_reads_list(source, li) ? 1u : 0u;
        if (used_mme && li < 64u) at.layer_mask |= 1ULL << li;
        if (used_mme && !used_list) at.all_on_device = false;
    }

    // The bucket's matrix attention as the attach left it: the plan at the workspace's own lists, or none.
    void take_matrix_attn(State& bs, PagedAttach& at) const {
        bs.mme_attn_patch_sites = std::move(at.sites);
        bs.mme_attn_layer_mask  = at.layer_mask;
        bs.mme_attn_active      = at.layer_mask != 0ULL;
        const bool     on       = bs.mme_attn_active;
        const uint32_t keys     = on ? at.plan.shape.keys_per_row : 0u;
        at.plan.gather_pb_va    = ws_.dd_mme_attn_pb_va;
        at.plan.gather_sl_va    = ws_.dd_mme_attn_sl_va;
        at.plan.mask_va         = ws_.dd_mme_attn_mask_va;
        bs.mme_attn_plan          = on ? at.plan : DdMmeAttnPlan{};
        bs.mme_attn_ondev_keylist = on && at.all_on_device;
        bs.mme_attn_keys_per_row  = keys;
        bs.mme_attn_keylist_mode  = !on ? 0u : keys <= kDdMmeAttnShortKeys ? kDdKvKeylistModeDense : kDdKvKeylistModeSparse;
    }

    // One bucket's share of attach_single_chain_ar: the whole step's chains, and their steered form when it has one.
    Attached attach_single_chain_ar_bucket(State& bs, const DirectDecodeSingleChainArBinding& bind,
                                           uint32_t target_rows, std::string* err) {
        if (!bs.ready || bs.rows > whole_chain::max_rows(dims_) || (target_rows != 0u && bs.rows != target_rows)) return Attached::kSkipped;
        if (!bs.ep4_pp_ready || !bs.has_ep4_pp_binding || bs.ep4_pp_using_fallback) return Attached::kSkipped;
        const std::string mme_why = ::banz::core::chain::join_refusal(
            "batched MME paged attn", bs.mme_attn_active && !bs.mme_attn_ondev_keylist,
            std::string("load ") + Model::kKeyListKernel + " for on-card key lists");
        if (!mme_why.empty() && target_rows == 0u) return Attached::kSkipped;
        if (!mme_why.empty()) return refusal(err)("single_chain_ar: " + mme_why), Attached::kRefused;
        if (!stage_single_chain_ar_bucket(bs, bind, ScSet::kOwn, err)) {
            detach_single_chain_ar_bucket(bs);
            return Attached::kRefused;
        }
        std::string steer_why;
        if (bs.steered.ready && !stage_single_chain_ar_bucket(bs, bind, ScSet::kSteered, &steer_why)) {
            std::fprintf(stderr, "[WARN] direct decode rows=%u: steered steps run layer by layer: %s\n", bs.rows, steer_why.c_str());
        }
        return Attached::kDone;
    }

    // Where the sums of a bucket's step land and where their parts leave from.
    struct CommVas {
        uint64_t rx, tx;
    };
    CommVas comm_vas() const noexcept { return {ws_.comm_rx_hbm_va, ws_.comm_tx_hbm_va}; }

    static double us_since(StepClock::time_point t0) noexcept {
        return std::chrono::duration<double, std::micro>(StepClock::now() - t0).count();
    }

    // One step: the walk over its chains and what it counts.
    struct StepRun {
        StepRun(const DirectDecodeStepRequest& r, State& b, const DirectDecodeBackend& card,
                const ::banz::core::chain::StepWalkRules& rules, std::string* e) noexcept
            : req(r), bs(b), err(e), walk(card, queue, rules) {}

        const DirectDecodeStepRequest&     req;
        State&           bs;
        std::string*                       err;
        DirectDecodeStepStats              stats{};
        ::banz::core::chain::CountedStats  counted{};
        ::banz::core::chain::ChainQueue    queue{};
        ::banz::core::chain::StepWalk      walk;
        bool dual_completed = false;

        // The step's numbers with the core walk's.
        DirectDecodeStepStats all_stats() const noexcept {
            DirectDecodeStepStats                      s = stats;
            const ::banz::core::chain::StepWalkCounts& w = walk.counts;
            if (dual_completed) {
                s.host_drains += w.waits;
                s.hooks_us    += w.hooks_us;
                return s;
            }
            s.layers_executed      += w.layers;
            s.roce_ksob_calls      += w.sums;
            s.roce_pl_reduce_calls += w.sums;
            s.host_drains           = w.waits;
            s.warm_entry_chains     = w.warm;
            s.hooks_us              = w.hooks_us;
            s.attn_us               = w.attention_us;
            s.moe_us                = w.feed_us;
            s.ar_us                 = w.sums_us;
            s.route_reads           = counted.reads;
            s.rmw_mid_drains        = counted.reuse_waits;
            s.rmw_moe_chains_run    = counted.chains;
            s.n_used_min            = counted.min_items;
            s.n_used_max            = counted.max_items;
            s.n_used_sum            = counted.sum_items;
            return s;
        }
    };

    // One routed-expert tier of a layer's RMW-MoE dispatch: a route set's tiles of `cap` rows.
    struct RmwRun : ::banz::core::chain::CountTierRun<PatchedHostEcbChain> {
        uint32_t                set           = 0u;  // Route set whose experts and tables it runs
        uint32_t                cap           = 0u;
        uint64_t                meta_base     = 0ULL;
        uint64_t                wt_base       = 0ULL;
        const volatile int32_t* host_meta_ptr = nullptr;
    };

    // Compile-time shape of one RMW-MoE tier for `prepare_bucket`.
    struct RmwTierBuild {
        uint32_t                            cap   = 0u;
        uint32_t                            slots = 0u;
        ::banz::core::chain::CountTierShape shape{};
        const ::ge::MmeDescriptorTemplate*  w13   = nullptr;
        const ::ge::MmeDescriptorTemplate*  w2    = nullptr;
    };

    // The chains this step runs: the bucket's own, or its steered ones where they differ.
    static PatchedHostEcbChain& attn_chain_of(const StepRun& run, uint32_t li) noexcept {
        std::vector<PatchedHostEcbChain>& st = run.bs.steered.attn_chains;
        return (run.req.steered && li < st.size() && st[li].valid) ? st[li] : run.bs.attn_chains[li];
    }
    static SingleChainBucketPlan& single_chain_of(const StepRun& run) noexcept {
        return run.req.steered ? run.bs.steered.single_chain_plan : run.bs.single_chain_plan;
    }

    // Whether the attention chain of layer `li` opens with the launch that ends a steered layer.
    bool steers_head(uint32_t li) const noexcept {
        return steer_ != nullptr && li > 0u && dims_.layers.fuses_head(li) && steer_->steers(li - 1u);
    }

    // `ops`, the attention ops of layer `li`, with that launch steered; unchanged for a layer steers_head leaves out.
    bool steer_head(uint32_t li, uint32_t rows, std::vector<::ge::ChainOpSpec>& ops, std::string* why) const {
        if (!steers_head(li)) return true;
        if (ops.empty() || !kernels_.hc_stage_q32.valid() ||
            ops.front().tpc.kernel_text_hbm_va != kernels_.hc_stage_q32.hbm_va) {
            return ::banz::core::steer::steer_fail(why, "the attention of layer " + std::to_string(li) +
                                                            " does not open with the stage kernel (" + Model::kFusedOpsSwitch + ")");
        }
        return steer_->steer_stage(li - 1u, rows, ops.front().tpc, why);
    }

    // The bucket's one line on steering: its steered steps run here, or why the planned step takes them.
    void log_steered_set(uint32_t rows, bool ready, const std::string& why) const {
        if (rank_ != 0u) return;
        if (ready) std::fprintf(stderr, "[STEER] direct decode rows=%u: steered chains ready\n", rows);
        else std::fprintf(stderr, "[STEER] direct decode rows=%u: steered steps take the planned step (%s)\n", rows, why.c_str());
    }

    bool can_run_single_chain_ar(const StepRun& run) const noexcept {
        const State& bs = run.bs;
        const SingleChainBucketPlan& sp = single_chain_of(run);
        if (!bs.single_chain_ready || !sp.valid()) return false;
        if (bs.ep4_pp_using_fallback) return false;
        const bool req_engram  = run.req.has_engram && static_cast<bool>(run.req.hooks.engram_layer_fn);
        const bool req_kv_src  = run.req.has_kv_sources && static_cast<bool>(run.req.hooks.kv_source_layer_fn);
        const bool req_idx_src = req_kv_src && run.req.has_index_sources;
        const bool req_taps    = run.req.has_target_taps && static_cast<bool>(run.req.hooks.target_tap_fn);
        if (req_engram != sp.has_engram || req_kv_src != sp.has_kv_sources ||
            req_idx_src != sp.has_index_sources || req_taps != sp.has_target_taps) {
            return false;
        }
        if (!sp.paged_attn_mode) {
            // Non-paged MME ops baked lw.win_kv_base_va / lw.comp_kv_base_va into immutable hbm_shared.
            for (uint32_t li = 0u; li < dims_.num_layers; ++li) {
                if (!::banz::core::chain::keeps_baked(run.req.layer_win_kv_va, li, layers_[li].win_kv_base_va) ||
                    !::banz::core::chain::keeps_baked(run.req.layer_comp_kv_va, li, layers_[li].comp_kv_base_va)) {
                    return false;
                }
            }
        }
        return sc_mme_lists_at_workspace(run.req, sp.mme_attn_layer_mask);
    }

    // Proof line of key lists once a KV group, once a bucket attach: groups, layers reading a group's lists, refusals
    // (first one named) and readers whose maker fell back.
    static void log_group_keys(uint32_t rows, const ::banz::core::KvGroupPlan& p, const std::vector<uint32_t>& source,
                               uint32_t restarts) {
        uint32_t reading = 0u;
        for (uint32_t l = 0u; l < source.size(); ++l) reading += ::banz::core::kv_group_reads_list(source, l) ? 1u : 0u;
        std::string first;
        for (size_t l = 0u; l < p.why.size() && first.empty(); ++l) {
            if (p.role[l] == ::banz::core::KvGroupRole::kRefused) {
                first = " first_refused=L" + std::to_string(l) + ":" + ::banz::core::kv_group_refusal_name(p.why[l]);
            }
        }
        std::fprintf(stderr, "[GROUP_KEYS] rows=%u groups=%u reuse=%u refused=%u restarts=%u%s\n", rows, p.groups,
                     reading, p.refused, restarts, first.c_str());
    }

    // The key list, list slots and mask addresses a step names for layer `li` (the workspace's unless it moves them).
    std::array<uint64_t, 3> dd_attn_list_vas(const DirectDecodeStepRequest& req, uint32_t li) const noexcept {
        const auto at = [li](const std::vector<uint64_t>& v, uint64_t ws) {
            return (li < v.size() && v[li] != 0ULL) ? v[li] : ws;
        };
        return {at(req.layer_dd_attn_pb_va, ws_.dd_mme_attn_pb_va), at(req.layer_dd_attn_sl_va, ws_.dd_mme_attn_sl_va),
                at(req.layer_dd_attn_mask_va, ws_.dd_mme_attn_mask_va)};
    }

    // The single chain bakes the matrix attention's key lists and mask at their workspace VAs; a step that moves
    // them for one of `layer_mask`'s layers runs the per-layer chains, which patch them.
    bool sc_mme_lists_at_workspace(const DirectDecodeStepRequest& req, uint64_t layer_mask) const noexcept {
        namespace cc = ::banz::core::chain;
        return cc::keeps_baked_all(req.layer_dd_attn_pb_va, layer_mask, ws_.dd_mme_attn_pb_va) &&
               cc::keeps_baked_all(req.layer_dd_attn_sl_va, layer_mask, ws_.dd_mme_attn_sl_va) &&
               cc::keeps_baked_all(req.layer_dd_attn_mask_va, layer_mask, ws_.dd_mme_attn_mask_va);
    }

    // The step's parts of the core walk (banz/core/chain/step_walk.hpp, counted_layer.hpp).
    struct StepParts {
        StepEngine& e;
        StepRun&            run;
        using Walk = ::banz::core::chain::StepWalk;

        ::banz::core::chain::SumChainLayer layer(uint32_t li) const {
            const DirectDecodeStepHooks& h    = run.req.hooks;
            const auto&                  post = run.bs.attn_post_chains;
            return whole_chain::layer_breaks(
                e.dims_.layers, li, static_cast<bool>(h.engram_layer_fn), static_cast<bool>(h.kv_source_layer_fn), run.req.has_index_sources,
                static_cast<bool>(h.target_tap_fn), li < post.size() && post[li].valid);
        }

        // Layer start = table lookup, after attention = KV source and indexer (split layers: between the halves, so the sparse
        // half reads what it wrote), after the attention's sum = drafter's tap (`ws_.x_res_va` then holds the layer before's
        // finished rows until this layer's feed forward changes them).
        bool hook(Walk& w, const SingleChainHookEvent& hk, std::string* err) {
            const DirectDecodeStepHooks& h = run.req.hooks;
            switch (hk.kind) {
                case SingleChainHookKind::kLayerStart: return counted(w, h.engram_layer_fn, hk.layer_id, run.stats.engram_hooks_run, err);
                case SingleChainHookKind::kAfterAttn: return counted(w, h.kv_source_layer_fn, hk.layer_id, run.stats.kv_source_hooks_run, err);
                case SingleChainHookKind::kAfterSum: return counted(w, h.target_tap_fn, hk.layer_id, run.stats.target_tap_hooks_run, err);
                case SingleChainHookKind::kNone: break;
            }
            return true;
        }
        static bool counted(Walk& w, const DirectDecodeStepHooks::LayerHookFn& fn, uint32_t li, uint32_t& count, std::string* err) {
            if (!fn) return true;
            if (!w.hook(fn, err, li)) return false;
            ++count;
            return true;
        }

        bool patch_attention(uint32_t li, bool split, std::string*) { return e.patch_attention(run, li, split); }
        PatchedHostEcbChain& attention(uint32_t li) { return attn_chain_of(run, li); }
        PatchedHostEcbChain& attention_rest(uint32_t li) { return run.bs.attn_post_chains[li]; }
        void attention_ran(uint32_t li) noexcept {
            ++run.stats.attn_chains_run;
            if (li < 64u && (run.bs.mme_attn_layer_mask & (1ULL << li)) != 0ULL) ++run.stats.mme_attn_layers;
        }

        // The routed experts as one chain a layer (the card plans them, no count read), else counted by the card and
        // sent by the host.
        bool feed_forward(Walk& w, uint32_t li, std::string* err) {
            State& bs = run.bs;
            ++run.stats.ffn_prep_chains_run;
            if (bs.ep4_pp_ready) {
                ++run.stats.ep4_pp_layers;
                return w.launch((bs.ep4_pp_using_fallback && bs.ep4_pp_fallback_ready ? bs.ep4_pp_fallback_chains : bs.ep4_pp_chains)[li], err);
            }
            if (bs.vmoe_ready) {
                ++run.stats.vmoe_layers;
                return w.launch(bs.vmoe_chains[li], err);
            }
            const ::banz::core::chain::CountedRead rq{bs.two_tier_route, bs.use_per_expert_fp4, e.dims_.route_sets()};
            return ::banz::core::chain::run_counted_layer(w, *this, rq, Model::kRouteLimits, li, run.counted, err);
        }

        bool sum(std::string* err) {
            return e.roce_ar_(e.ws_.comm_tx_hbm_va, e.ws_.comm_rx_hbm_va, size_t(run.bs.rows) * size_t(e.dims_.hidden_size), err);
        }

        // A counted layer: `ffn_prep` ends with the route, its tile counts choose the RMW-MoE chains.
        PatchedHostEcbChain& plan_chain(uint32_t li) { return run.bs.ffn_prep_chains[li]; }
        bool read_counts(const ::banz::core::chain::CountedRead& rq, ::banz::core::chain::LayerCounts& out, std::string* err) {
            return e.backend_.read_route_meta_fn(rq, out, err);
        }
        RmwRun tier(uint32_t set, bool large, uint32_t tiles) { return e.rmw_run(run.bs, set, large, tiles); }
        bool   patch_items(uint32_t li, const RmwRun& r, PatchedHostEcbChain& ch, uint32_t first, uint32_t count, std::string*) {
            return e.patch_rmw_chunk(run, li, r, ch, first, count);
        }
        PatchedHostEcbChain* empty_chain(uint32_t li, std::string*) { return e.patch_zero_expert_send(run, li); }

        // The single chain's segments. BANZ_CORE_SLACK_PROBE_US (off) sleeps before one segment's hooks a step; a hook may
        // have loaded a kernel, so the epoch is read again behind them.
        int32_t probe_segment = -1;
        uint32_t sum_elems(const SingleChainCompiledSegment&) const noexcept { return run.bs.rows * e.dims_.hidden_size; }
        static std::string refusal(const char*) { return "single_chain_ar segment failure"; }
        void before_segment(uint32_t i) { ::banz::core::slack_probe::before_segment(probe_segment, i); }
        void after_hooks() { e.sync_live_epoch(); }
        bool patch_segment(SingleChainCompiledSegment& seg, const std::vector<SingleChainArSlotPatch>& ar, std::string* err) {
            const auto t0 = StepClock::now();
            if (!whole_chain::patch_single_chain_segment(seg, e.layers_, run.req, ar, err)) return false;
            run.stats.attn_patch_us += us_since(t0);
            return true;
        }
        void segment_ran(const SingleChainCompiledSegment& seg, uint32_t sums) noexcept {
            DirectDecodeStepStats& s = run.stats;
            ++s.single_chain_segments_run;
            s.single_chain_inchain_ars += sums;
            s.roce_ksob_calls          += sums;
            s.roce_pl_reduce_calls     += sums;
            s.attn_chains_run          += seg.attn_count;
            s.mme_attn_layers          += seg.mme_attn_count;
            s.ffn_prep_chains_run      += seg.ffn_count;
            s.ep4_pp_layers            += seg.ffn_count;
            s.layers_executed          += seg.layers_completed;
        }
    };

    // The host-list hook runs before the consuming launch. A split layer
    // always executes its original pre-index half, even when its post is short.
    struct ShortParts : StepParts {
        const uint64_t& selected;
        uint64_t& submitted;
        PatchedHostEcbChain& pick(uint32_t li, bool post, PatchedHostEcbChain& wide) {
            auto& bs = this->run.bs;
            if (li >= 64u || !(selected & (1ULL << li)) || bs.paged_attn_layers[li].split_for_idx != post)
                return wide;
            submitted |= 1ULL << li;
            return bs.short_mla_chains[li];
        }
        PatchedHostEcbChain& attention(uint32_t li) { return pick(li, false, StepParts::attention(li)); }
        PatchedHostEcbChain& attention_rest(uint32_t li) { return pick(li, true, StepParts::attention_rest(li)); }
    };

    bool walk_single_chain(StepRun& run, StepParts& parts, std::string* err) {
        SingleChainBucketPlan& sp = single_chain_of(run);
        const auto             t0 = run.walk.now();
        sync_live_epoch();
        if (run.req.rank == 0u && sp.mme_attn_layer_mask != 0ULL) {
            slot_list_proof_.step(run.bs.rows, ::banz::core::slot_list_vector());
        }
        parts.probe_segment = ::banz::core::slack_probe::begin_step(run.req.rank, !run.req.is_mtp_graph);
        std::vector<SingleChainArSlotPatch> patches;
        if (!::banz::core::chain::walk_segments(run.walk, parts, sp.segments.data(), sp.segments.size(), sp.card, patches, err)) {
            return false;
        }
        run.walk.counts.attention_us += run.walk.since(t0);
        return true;
    }

    bool patch_attention(StepRun& run, uint32_t li, bool is_split) {
        const DirectDecodeLayerWeights& lw  = layers_[li];
        const DirectDecodeStepRequest&  req = run.req;
        const auto tp0 = StepClock::now();
        const uint64_t win_va  = (li < req.layer_win_kv_va.size() && req.layer_win_kv_va[li] != 0ULL)
                                     ? req.layer_win_kv_va[li]
                                     : lw.win_kv_base_va;
        const uint64_t comp_va = (li < req.layer_comp_kv_va.size() && req.layer_comp_kv_va[li] != 0ULL)
                                     ? req.layer_comp_kv_va[li]
                                     : lw.comp_kv_base_va;
        if (win_va == 0ULL) {
            if (run.err != nullptr) {
                *run.err = "DirectDecodeEngine null win_va at L" + std::to_string(li) + " (DMAR guard)";
            }
            return false;
        }
        EcbPatchValues pv{};
        pv.set_va(EcbPatchTag::kWinKvAddr, win_va);
        pv.set_va(EcbPatchTag::kCompKvAddr, comp_va);
        pv.set_va(EcbPatchTag::kFinDstAddr, ws_.comm_tx_hbm_va);
        if (li < 64u && (run.bs.mme_attn_layer_mask & (1ULL << li)) != 0ULL) {
            const std::array<uint64_t, 3> vas = dd_attn_list_vas(req, li);
            const uint64_t pb_va = vas[0], sl_va = vas[1], mk_va = vas[2];
            if (pb_va == 0ULL || sl_va == 0ULL || mk_va == 0ULL) {
                if (run.err != nullptr) {
                    *run.err = "DirectDecodeEngine null batched MME attn list/mask VA at L" + std::to_string(li);
                }
                return false;
            }
            const std::vector<uint32_t>& group_src = run.bs.mme_attn_plan.keylist_source;
            if (::banz::core::kv_group_reads_list(group_src, li) && dd_attn_list_vas(req, group_src[li]) != vas) {
                if (run.err != nullptr) {
                    *run.err = "DirectDecodeEngine L" + std::to_string(li) + " reads the key lists of L" +
                               std::to_string(group_src[li]) + " but the step moved them; unset BANZ_ATTN_GROUP_KEYS";
                }
                return false;
            }
            pv.set_va(EcbPatchTag::kDdAttnGatherPbAddr, pb_va);
            pv.set_va(EcbPatchTag::kDdAttnGatherSlAddr, sl_va);
            pv.set_va(EcbPatchTag::kDdAttnMaskAddr, mk_va);
        }
        size_t n_pat = 0u;
        if (!attn_chain_of(run, li).patch(pv, &n_pat) ||
            (is_split && !run.bs.attn_post_chains[li].patch(pv, &n_pat))) {
            if (run.err != nullptr) {
                *run.err = "DirectDecodeEngine Attention Host-ECB patch failed at L" + std::to_string(li);
            }
            return false;
        }
        run.stats.total_patches += n_pat;
        run.stats.attn_patch_us += us_since(tp0);
        return true;
    }

    static uint32_t load_mailbox_u32(const volatile uint32_t* ptr) noexcept {
#if defined(__GNUC__) || defined(__clang__)
        return __atomic_load_n(ptr, __ATOMIC_ACQUIRE);
#else
        const uint32_t v = *ptr;
        std::atomic_thread_fence(std::memory_order_acquire);
        return v;
#endif
    }

    void drop_ep4_fallback(State& bs) noexcept {
        release_chains(bs.ep4_pp_fallback_chains);
        bs.ep4_pp_fallback_ready = false;
        bs.ep4_pp_using_fallback = false;
    }

    // The ping pong binding `who` attaches: whole, and its card memory clear of the chains' arena.
    bool ep4_binding_ok(const char* who, const PingPong& b, std::string* err) const {
        if (!b.valid(err)) return false;
        return !(host_ecb_.overlaps_dev_va(b.ws.slab_base_va, b.ws.slab_bytes) ||
                 host_ecb_.overlaps_dev_va(b.ws.qman_hbm_va, b.ws.qman_hbm_bytes)) ||
               refusal(err)(std::string(who) + ": workspace or qman_hbm overlaps HostEcbArena (forbidden)");
    }

    // Compiles `ops` into one Host-ECB chain. `cold_entry` invalidates each TPC engine's I-cache on its first
    // op, which is required whenever the engine cannot prove what that engine ran last; a warm entry is only
    // accepted for a chain whose every TPC engine starts and ends on one kernel (`uniform_isa`), and is only
    // launched behind a chain with the same `uniform_isa`.
    // The chain route of cfg_.step_route_spec; none when it is empty. A spec that does not load stops init naming it.
    bool make_step_route(std::string* err) {
        ::banz::core::ChainRouteSetup setup;
        setup.spec_path = cfg_.step_route_spec;
        setup.part_name = Model::kRoutePart;
        setup.world     = dims_.world_size;
        setup.rank      = rank_;
        setup.max_rows  = cfg_.max_rows;
        return open_route(std::move(setup), err);
    }

    // Compiles `ops` into one Host-ECB chain. `cold_entry` invalidates each TPC engine's I-cache on its first
    // op, which is required whenever the engine cannot prove what that engine ran last; a warm entry is only
    // accepted for a chain whose every TPC engine starts and ends on one kernel (`uniform_isa`), and is only
    // launched behind a chain with the same `uniform_isa`.
    bool compile_and_stage_chain(const std::vector<::ge::ChainOpSpec>& ops,
                                 PatchedHostEcbChain& out,
                                 std::string* err,
                                 bool cold_entry = true,
                                 uint64_t mme_rw_qman_hbm_va = 0ULL) {
        const uint64_t uniform_isa = ::banz::core::chain::uniform_kernel(ops, backend_.num_tpc);
        if (!cold_entry && uniform_isa == 0ULL) {
            return refusal(err)("DirectDecodeEngine refuses a warm-entry chain that mixes kernels or skips a TPC engine");
        }
        ::banz::core::chain::StepChainChoices choice{};
        choice.cold_entry         = cold_entry;
        choice.smart_cache_inv    = cfg_.smart_cache_inv;
        choice.mme_rw_qman_hbm_va = mme_rw_qman_hbm_va;
        ::ge::CompiledChainImages compiled{};
        if (!compile_chain(ops, ::banz::core::chain::step_chain_options(choice), compiled, err)) return false;

        PatchedHostEcbChain ch{};
        ch.uniform_isa = uniform_isa;
        ch.warm_entry  = !cold_entry;
        return stage_compiled(compiled, std::move(ch), out, err);
    }

    bool prepare_bucket(uint32_t rows, const DirectDecodeMmeBank& mb, std::string* err) {
        auto bs  = std::make_unique<State>();
        bs->rows = rows;

        const bool vmoe_bucket = cfg_.inline_vmoe && rows <= launches::kDdVmoeMaxRows;
        if (!DirectDecodeAttnSramLayout::build(backend_.sram_base, backend_.sram_bytes, rows, dims_,
                                               bs->attn_sram, err, /*with_ffn_x_q32=*/vmoe_bucket)) {
            return false;
        }
        const uint32_t cap_max = (rows >= kDirectDecodeTwoTierMinRows) ? kDirectDecodeCapLarge
                                                                       : kDirectDecodeCapSmall;
        if (!DirectDecodeRmwSramLayout::build(backend_.sram_base, backend_.sram_bytes, cap_max, dims_,
                                              bs->rmw_sram, err)) {
            return false;
        }
        if (!resolve_route_mode(*bs, mb, err)) return false;
        if (!stage_layer_chains(*bs, mb, err)) return false;
        if (!stage_rmw_chains(*bs, mb, err)) return false;

        // 1-op fallback for `n_used == 0` (Mode 2 epilogue with sc_slot = -1)
        const auto zero_ops = launches::build_zero_expert_send_ops(rows, dims_, bs->rmw_sram, kernels_, ws_,
                                                                     adds_shared_expert());
        if (!compile_and_stage_chain(zero_ops, bs->zero_expert_send, err)) return false;

        keep_bucket(rows, std::move(bs));
        return true;
    }

    // Every card holds the whole shared expert; rank 0 adds it once.
    bool adds_shared_expert() const noexcept { return rank_ == 0u; }

    // Ranks 1..3 skip the replicated shared expert unless bisect disables it; TP4-sharded runs on all ranks.
    bool runs_shared_expert() const noexcept { return adds_shared_expert() || !cfg_.shared_rank0_only; }

    // One bucket's share of `attach_vmoe`: its MME bank, enough scratch for its rows, then its 40 chains.
    bool attach_vmoe_bucket(State& bs, const DirectDecodeVmoeBinding& b, std::string* err) {
        const auto fail = refusal(err);
        const auto mit = mme_banks_.find(bs.rows);
        if (mit == mme_banks_.end()) return fail("vmoe: no MME bank for bucket " + std::to_string(bs.rows));
        if (b.scratch_va == 0ULL ||
            b.scratch_bytes < launches::dd_vmoe_scratch_bytes(b.layout, bs.rows, dims_.topk)) {
            return fail("vmoe: scratch slab too small for the " + std::to_string(bs.rows) + " row bucket");
        }
        return stage_vmoe_chains(bs, mit->second, b, err);
    }

    // One FFN chain a layer from `ops_of` (all or nothing).
    template <typename OpsOf>
    bool stage_ffn_chains(OpsOf&& ops_of, std::vector<PatchedHostEcbChain>& out, std::string* err,
                          uint64_t mme_rw_qman_hbm_va = 0ULL) {
        const auto stage = [&](const std::vector<::ge::ChainOpSpec>& ops, PatchedHostEcbChain& ch, std::string* e) {
            return compile_and_stage_chain(ops, ch, e, /*cold_entry=*/true, mme_rw_qman_hbm_va);
        };
        return ::banz::core::chain::stage_per_layer(dims_.num_layers, backend_, ops_of, stage, out, err);
    }

    // Compiles the inline Vector-MoE chains of one bucket; the bucket only switches over once all 40 staged.
    bool stage_vmoe_chains(State& bs, const DirectDecodeMmeBank& mb,
                           const DirectDecodeVmoeBinding& b, std::string* err) {
        const auto [comm_rx_va, comm_tx_va] = comm_vas();
        const auto ops_of = [&, rx = comm_rx_va, tx = comm_tx_va](uint32_t li, std::vector<::ge::ChainOpSpec>& ops, std::string* e) {
            ops = launches::build_ffn_vmoe_chain_ops(
                bs.rows, rank_, dims_, cfg_, bs.attn_sram, bs.rmw_sram, kernels_, mb, layers_[li], ws_, b, b.layers[li],
                rx, tx, runs_shared_expert(), adds_shared_expert(), backend_.num_tpc);
            return !ops.empty() || refusal(e)(std::string("DirectDecodeEngine vmoe: the FFN stage cannot write act_quant rows (needs ") +
                                              Model::kNormKernel + ", ffn_x_scale as plane 1 of ffn_x_fp8, and the flag on "
                                              "when the bucket was prepared)");
        };
        if (!stage_ffn_chains(ops_of, bs.vmoe_chains, err)) return false;
        bs.vmoe_ready = true;
        return true;
    }

    bool stage_ep4_pingpong_chains_into(State& bs,
                                        const PingPong& b,
                                        std::vector<PatchedHostEcbChain>& dst_chains,
                                        std::string* err) {
        const auto mit = mme_banks_.find(bs.rows);
        if (mit == mme_banks_.end()) {
            if (err != nullptr) *err = "ep4_pingpong: no MME bank for bucket " + std::to_string(bs.rows);
            return false;
        }
        const auto [comm_rx_va, comm_tx_va] = comm_vas();
        PingPong layer_scratch{};  // a layer's config copy with stage counts on
        const auto ops_of = [&, rx = comm_rx_va, tx = comm_tx_va](uint32_t li, std::vector<::ge::ChainOpSpec>& ops, std::string* e) {
            std::string why;
            ops = Model::ping_pong_ops(
                bs.rows, rank_, dims_, cfg_, bs.attn_sram, kernels_, mit->second, layers_[li], ws_,
                Model::ping_pong_layer(b, li, layer_scratch), rx, tx, runs_shared_expert(), adds_shared_expert(), &why);
            if (!ops.empty()) return true;
            const std::string at = "L" + std::to_string(li);
            return refusal(e)("ep4_pingpong: " + (why.empty() ? "failed to build chain ops at " + at : at + ": " + why));
        };
        return stage_ffn_chains(ops_of, dst_chains, err, b.ws.qman_hbm_va);
    }

    bool stage_ep4_pingpong_chains(State& bs,
                                   const PingPong& b,
                                   std::string* err) {
        if (!stage_ep4_pingpong_chains_into(bs, b, bs.ep4_pp_chains, err)) return false;
        bs.ep4_pp_ready = true;
        return true;
    }

    // One paged attention sublayer of the single chain. With the bucket's matrix attention attached its block runs
    // here too: key lists and mask at their workspace VAs (the chain has no host write between layers; a step that
    // moves them runs the per-layer chains, see can_run_single_chain_ar) and TPC slots below the in-chain AR's
    // (kDdScTpcArWaitSob). False when a layer that runs the block in its own chain cannot run it here.
    bool build_sc_paged_attn_ops(const State& bs, const SingleChainStepEntry& st,
                                 const DirectDecodeMmeBank& mb, uint64_t comm_rx_va, uint64_t comm_tx_va,
                                 std::vector<::ge::ChainOpSpec>& sub_ops, bool& out_mme, std::string* err) const {
        const uint32_t li   = st.layer_id;
        DdMmeAttnPlan  plan = bs.mme_attn_plan;
        plan.tpc_slot_end   = static_cast<uint32_t>(kDdScTpcArWaitSob);
        std::vector<::ge::ChainOpSpec> pre_ops, post_ops;
        bool                           used_mme = false, used_kl = false;
        launches::build_paged_attn_chain_ops(li, bs.rows, dims_, cfg_, bs.attn_sram, kernels_, mb, layers_[li],
                                               ws_, bs.paged_attn_layers[li], comm_rx_va, comm_tx_va, pre_ops,
                                               post_ops, bs.mme_attn_active ? &plan : nullptr, nullptr, &used_mme,
                                               &used_kl);
        const bool holds_attn = (st.kind != SingleChainStepKind::kAttnPre);
        out_mme = holds_attn && li < 64u && ((bs.mme_attn_layer_mask >> li) & 1ULL) != 0ULL;
        if (holds_attn && !::banz::core::chain::joined_as_planned(out_mme, used_mme, used_kl)) {
            if (err != nullptr) {
                *err = "single_chain_ar: the matrix attention of L" + std::to_string(li) +
                       " does not fit the mega-chain (TPC slots 10 to 12 and an on-card key list)";
            }
            return false;
        }
        sub_ops = (st.kind == SingleChainStepKind::kAttnPost) ? std::move(post_ops) : std::move(pre_ops);
        return true;
    }

    // While the key list kernels take turns (BANZ_KV_SLOT_LIST_VECTOR in BANZ_CORE_AB): the same ops with the vector kernel
    // are compiled once more and the words that differ kept; a step writes its side's with its patches.
    bool slot_list_sides(std::vector<::ge::ChainOpSpec> ops, const ::ge::ChainBuildOptions& opts,
                         const ::ge::CompiledChainImages& scalar, ::banz::core::chain::ImageSides& out, std::string* err) {
        const DirectDecodeKernelEntry& to = kernels_.dd_kv_keylist_turn;
        if (!to.valid()) return true;
        const auto refuse = [err](const std::string& why) {
            if (err != nullptr) *err = std::string("single_chain_ar: ") + ::banz::core::kSlotListVectorEnv + " by turns: " + why;
            return false;
        };
        uint32_t lists = 0u;
        for (::ge::ChainOpSpec& op : ops) {
            if (op.tpc.kernel_text_hbm_va != kernels_.dd_kv_keylist.hbm_va) continue;
            ::banz::core::chain::put_kernel(op.tpc, to.hbm_va, to.code_hash, to.small_vlm);
            ++lists;
        }
        if (lists == 0u) return true;
        ::ge::CompiledChainImages vector{};
        std::string               why;
        if (!compile_chain(ops, opts, vector, err)) return false;
        if (vector.mme_img != scalar.mme_img || vector.tpc_eng_off_chunks != scalar.tpc_eng_off_chunks) {
            return refuse("the matrix image or the engine offsets differ");
        }
        return ::banz::core::chain::ImageSides::between(scalar.tpc_img, vector.tpc_img, out, why) ||
               refuse(why + " (the kernels must load alike: BANZ_TPC_CODE_LOAD_SKIP)");
    }

    // One FFN sublayer of the single chain: the layer's FFN stage and its EP4 experts.
    bool build_sc_ffn_ops(const State& bs, uint32_t li, const DirectDecodeMmeBank& mb,
                          std::vector<::ge::ChainOpSpec>& ops, std::string* err) const {
        std::string                    why;
        PingPong layer_scratch{};  // the layer's config copy with stage counts on
        ops = Model::ping_pong_ops(
            bs.rows, rank_, dims_, cfg_, bs.attn_sram, kernels_, mb, layers_[li], ws_,
            Model::ping_pong_layer(bs.ep4_pp_binding, li, layer_scratch), ws_.comm_rx_hbm_va, ws_.comm_tx_hbm_va,
            runs_shared_expert(), adds_shared_expert(), &why);
        if (!ops.empty()) return true;
        if (err != nullptr) *err = "single_chain_ar: " + (why.empty() ? "empty ep4_pp ops at L" + std::to_string(li) : why);
        return false;
    }

    // The whole step chains of a bucket: its own and the steered one.
    enum class ScSet : uint8_t { kOwn, kSteered };

    static SingleChainBucketPlan& plan_of(State& bs, ScSet set) noexcept {
        return set == ScSet::kSteered ? bs.steered.single_chain_plan : bs.single_chain_plan;
    }

    // The decode chain's parts of the core chain stage (banz/core/chain/sum_chain_stage.hpp).
    struct SingleChainParts {
        StepEngine&          e;
        State&     bs;
        const DirectDecodeMmeBank&   mb;
        const SingleChainBucketPlan& plan;
        ScSet                        set;
        using Ops = std::vector<::ge::ChainOpSpec>;

        bool attention(SingleChainCompiledSegment& seg, const SingleChainStepEntry& st, Ops& ops, std::string* err) {
            const uint32_t li = st.layer_id;
            const uint64_t rx = e.ws_.comm_rx_hbm_va, tx = e.ws_.comm_tx_hbm_va;
            if (plan.paged_attn_mode) {
                bool mme = false;
                if (!e.build_sc_paged_attn_ops(bs, st, mb, rx, tx, ops, mme, err)) return false;
                if (set == ScSet::kSteered && st.kind != SingleChainStepKind::kAttnPost && !e.steer_head(li, bs.rows, ops, err)) return false;
                if (mme) ++seg.mme_attn_count;
            } else {
                ops = launches::build_attn_chain_ops(li, bs.rows, e.dims_, e.cfg_, bs.attn_sram, e.kernels_, mb,
                                                       e.layers_[li], e.ws_, rx, tx);
            }
            if (ops.empty() && err != nullptr) *err = "single_chain_ar: empty attn ops at L" + std::to_string(li);
            return !ops.empty();
        }

        bool sublayer(SingleChainCompiledSegment& seg, const SingleChainStepEntry& st, Ops& ops, std::string* err) {
            const uint32_t li  = st.layer_id;
            const bool     ffn = st.kind == SingleChainStepKind::kFfn;
            if (!(ffn ? e.build_sc_ffn_ops(bs, li, mb, ops, err) : attention(seg, st, ops, err))) return false;
            whole_chain::rewrite_sublayer_sentinels(ops, li, e.layers_[li], e.ws_.comm_tx_hbm_va,
                                                            /*bake_mme_kv=*/ffn || !plan.paged_attn_mode);
            if (ffn) ++seg.ffn_count, ++seg.layers_completed;
            else if (st.kind != SingleChainStepKind::kAttnPre) ++seg.attn_count;
            return true;
        }

        ::ge::ChainBuildOptions options(const SingleChainCompiledSegment& seg) const {
            ::banz::core::chain::StepChainChoices choice{};
            choice.smart_cache_inv    = e.cfg_.smart_cache_inv;
            choice.mme_rw_qman_hbm_va = seg.ffn_count > 0u ? bs.ep4_pp_binding.ws.qman_hbm_va : 0ULL;  // TPC image stays CPU writable
            return ::banz::core::chain::step_chain_options(choice);
        }

        bool compile(SingleChainCompiledSegment& seg, const Ops& ops, const ::ge::ChainBuildOptions& opts,
                     ::ge::CompiledChainImages& out, std::string* err) {
            return e.compile_chain(ops, opts, out, err) && e.slot_list_sides(ops, opts, out, seg.slot_lists, err);
        }

        bool scan(SingleChainCompiledSegment& seg, ::ge::CompiledChainImages& img, std::string* err) {
            return ::banz::core::chain::scan_sum_chain_sites(img.tpc_img, img.tpc_stat_chunks, img.tpc_eng_off_chunks,
                                                             e.backend_.num_tpc, plan.sum.world_size, seg.va_sites, err);
        }
    };

    // The bucket's plan before a chain is staged: the decode chain's sum numbers, this bucket's buffers and kernel, the
    // hook profile and the card's callbacks.
    bool plan_single_chain(const State& bs, const DirectDecodeSingleChainArBinding& bind,
                           SingleChainBucketPlan& plan, std::string* err) const {
        ::banz::core::chain::SumChainPlan& sum = plan.sum;
        sum           = whole_chain::sum_plan(dims_);
        sum.sum_elems = bs.rows * dims_.hidden_size;
        sum.num_tpc   = backend_.num_tpc;
        sum.reduce    = whole_chain::reduce_kernel_of(bind.bf16_reduce_kernel);
        sum.point[0]  = sum.point[1] = {ws_.comm_tx_hbm_va, ws_.comm_rx_hbm_va};
        if (!sum.valid(err)) return false;
        plan.rows                = bs.rows;
        plan.has_engram          = bind.has_engram;
        plan.has_kv_sources      = bind.has_kv_sources;
        plan.has_index_sources   = bind.has_index_sources;
        plan.has_target_taps     = bind.has_target_taps;
        plan.paged_attn_mode     = bs.paged_attn_attached && bs.paged_attn_layers.size() == dims_.num_layers;
        plan.mme_attn_layer_mask = (plan.paged_attn_mode && bs.mme_attn_active) ? bs.mme_attn_layer_mask : 0ULL;
        plan.card                = bind;
        return true;
    }

    bool stage_single_chain_ar_bucket(State& bs, const DirectDecodeSingleChainArBinding& bind,
                                      ScSet set, std::string* err) {
        SingleChainBucketPlan plan{};
        if (!build_single_chain(bs, bind, set, plan, err)) return false;
        plan_of(bs, set)      = std::move(plan);
        bs.single_chain_ready = true;
        return true;
    }

    // One set of the bucket's whole step chain into `plan`; the bucket's own set first gives back what was staged before.
    bool build_single_chain(State& bs, const DirectDecodeSingleChainArBinding& bind, ScSet set,
                            SingleChainBucketPlan& plan, std::string* err) {
        namespace cc = ::banz::core::chain;
        const auto fail = [err](std::string why) {
            if (err != nullptr) *err = "single_chain_ar: " + std::move(why);
            return false;
        };
        const auto mit = mme_banks_.find(bs.rows);
        if (mit == mme_banks_.end()) return fail("no MME bank for bucket " + std::to_string(bs.rows));
        if (!bind.bf16_reduce_kernel.valid()) return fail("requires a resident bf16_reduce_kernel");
        if (!plan_single_chain(bs, bind, plan, err)) return false;

        std::vector<bool> split_mask(dims_.num_layers, false);
        for (uint32_t li = 0u; plan.paged_attn_mode && li < dims_.num_layers; ++li) {
            split_mask[li] = bs.paged_attn_layers[li].split_for_idx;
        }
        const uint32_t max_layers = cc::sum_chain_layer_cap(
            std::min(cfg_.single_chain_max_layers, bind.max_layers_per_chain), bind.min_fifo_usable_credits);
        const auto planned = whole_chain::plan_segments(
            dims_, bind.has_engram, bind.has_kv_sources, bind.has_index_sources, bind.has_target_taps,
            plan.paged_attn_mode, split_mask, max_layers);
        if (planned.empty()) return fail("segment planner produced 0 segments");

        if (set == ScSet::kOwn) detach_single_chain_ar_bucket(bs);
        SingleChainParts parts{*this, bs, mit->second, plan, set};
        if (!cc::stage_sum_chain(planned, plan.sum, plan.card, backend_, host_ecb_, parts, plan.segments, err)) return false;
        plan.totals = cc::sum_chain_totals(plan.segments);
        return true;
    }

    // Picks the bucket's route layout and fails closed when a table it needs is missing.
    // Buckets of >= 24 rows route two tiers: a single cap=8 tier could overflow its 96 tiles there, and a
    // single cap=32 tier pads every expert to M=32.
    bool resolve_route_mode(State& bs, const DirectDecodeMmeBank& mb, std::string* err) const {
        auto fail = [err](const char* why) {
            if (err != nullptr) *err = why;
            return false;
        };
        bs.two_tier_route = (bs.rows >= kDirectDecodeTwoTierMinRows);
        if (bs.two_tier_route &&
            (!mb.moe_cap32_ready() || ws_.rmw_meta_cap32_va == 0ULL || ws_.rmw_w_cap32_va == 0ULL)) {
            return fail("DirectDecodeEngine rows >= 24 require cap=32 MME templates and rmw_meta_cap32 / rmw_w_cap32");
        }
        bs.use_per_expert_fp4 = std::any_of(layers_.begin(), layers_.end(), [](const DirectDecodeLayerWeights& lw) {
            return !lw.fp4_contiguous_w13;
        });
        if (bs.use_per_expert_fp4 && ws_.host_rmw_meta_cap8_ptr == nullptr) {
            return fail("Non-contiguous .bnzw FP4 requires PCIe host_rmw_meta_cap8_ptr");
        }
        if (bs.use_per_expert_fp4 && bs.two_tier_route && ws_.host_rmw_meta_cap32_ptr == nullptr) {
            return fail("Non-contiguous .bnzw FP4 on R>=24 requires PCIe host_rmw_meta_cap32_ptr");
        }
        // A TP4-sharded rank plans four route sets: their windows are byte offsets into one contiguous expert
        // grid.
        if (dims_.route_sets() > 1u && bs.use_per_expert_fp4) {
            const std::string why_ = std::string("DirectDecodeEngine TP4-sharded experts must be contiguous w1||w3 with one expert stride (") +
                   Model::kShardedRepackTool + ")";
            return fail(why_.c_str());
        }
        return true;
    }

    // A layer's experts split into whole route sets of at most 96 (one cap=8 tile table a set).
    bool route_set_experts_ok(uint32_t local_n_experts) const noexcept {
        const uint32_t sets = dims_.route_sets();
        if (sets == 0u || local_n_experts == 0u || (local_n_experts % sets) != 0u) return false;
        const uint32_t a_set = local_n_experts / sets;
        // The sets of a TP4-sharded rank are addressed as `set * dims_.local_experts` experts into the grid.
        return a_set <= kDirectDecodeMaxM8Slots && (sets == 1u || a_set == dims_.local_experts);
    }

    // Why the loaded kernels cannot run the routed expert geometry of `dims_`, empty when they can.
    std::string moe_geometry_blocker() const {
        if (dims_.route_sets() == 0u || dims_.route_sets() > kDirectDecodeMaxRouteSets) {
            return "routed experts do not split into 1..4 route sets of local_experts";
        }
        const uint32_t tail = dims_.rank_moe_inter() % 256u;
        if (dims_.rank_moe_inter() == 0u || (tail != 0u && tail != 64u)) {
            return "routed expert intermediate a rank must be n x 256 or n x 256 + 64";
        }
        if (tail == 64u && !kernels_.rmw_inter_tail64) {
            return std::string("routed expert intermediate ends in a 64 wide tail and the loaded ") + Model::kExpertsKernel +
                   " does not take one (DirectDecodeKernelBank::rmw_inter_tail64)";
        }
        return {};
    }

    bool stage_layer_chains(State& bs, const DirectDecodeMmeBank& mb, std::string* err) {
        const auto [comm_rx_va, comm_tx_va] = comm_vas();

        const auto ops_of = [&, rx = comm_rx_va, tx = comm_tx_va](uint32_t li, ::banz::core::chain::LayerHalves& ops) {
            ops.first = launches::build_attn_chain_ops(li, bs.rows, dims_, cfg_, bs.attn_sram, kernels_, mb, layers_[li], ws_,
                                                         rx, tx);
            ops.rest  = launches::build_ffn_prep_chain_ops(li, bs.rows, rank_, dims_, cfg_, bs.attn_sram, kernels_, mb,
                                                             layers_[li], ws_, rx, bs.two_tier_route, runs_shared_expert());
        };
        return stage_halves(ops_of, [](uint32_t, const auto&) {}, bs.attn_chains, bs.ffn_prep_chains, err);
    }

    template <typename OpsOf, typename FirstStaged>
    bool stage_halves(OpsOf&& ops_of, FirstStaged&& first_staged, std::vector<PatchedHostEcbChain>& first,
                      std::vector<PatchedHostEcbChain>& rest, std::string* err) {
        const auto stage = [this](const Ops& ops, PatchedHostEcbChain& ch, std::string* e) { return compile_and_stage_chain(ops, ch, e); };
        return ::banz::core::chain::stage_layer_halves(dims_.num_layers, ops_of, stage, first_staged, first, rest, err);
    }

    // Pre-compiles the exact-K 45 MiB SRAM RMW-MoE chains: the cap=8 tier for every bucket, plus the cap=32
    // tier behind it on 2-tier buckets (experts routed more than 8 rows, at most `picks / 9` tiles).
    bool stage_rmw_chains(State& bs, const DirectDecodeMmeBank& mb, std::string* err) {
        const uint32_t picks     = bs.rows * dims_.topk;
        const bool     more_sets = dims_.route_sets() > 1u;  // a later tier or a later route set may run behind a tier
        const RmwTierBuild small{kDirectDecodeCapSmall, kDirectDecodeMaxM8Slots,
                                 {kDirectDecodeMaxExactKSmall, std::min(kDirectDecodeMaxM8Slots, picks),
                                  bs.two_tier_route || more_sets},
                                 &mb.moe_w13_cap8, &mb.moe_w2_cap8};
        if (!stage_rmw_tier(bs, small, bs.rmw_cap8, err)) return false;
        if (!bs.two_tier_route) return true;
        const RmwTierBuild large{kDirectDecodeCapLarge, kDirectDecodeMaxM32Slots,
                                 {kDirectDecodeMaxExactKLarge,
                                  std::min(kDirectDecodeMaxM32Slots, picks / (kDirectDecodeCapSmall + 1u)), more_sets},
                                 &mb.moe_w13_cap32, &mb.moe_w2_cap32};
        return stage_rmw_tier(bs, large, bs.rmw_cap32, err);
    }

    std::vector<::ge::ChainOpSpec> rmw_tier_ops(const State& bs,
                                                const RmwTierBuild& tier,
                                                uint32_t k,
                                                bool emit_final_bf16) const {
        const DirectDecodeLayerWeights& l0 = layers_[0];
        if (cfg_.rmw_double_buf) {
            auto ops = emit_double_buf_rmw_chunk(k, tier.cap, tier.slots, 0u, bs.rows, emit_final_bf16, dims_,
                                                 bs.rmw_sram, kernels_, tier.w13, tier.w2, ws_, l0.fp4_w13_stride,
                                                 l0.fp4_s13_stride, l0.fp4_w2_stride, l0.fp4_s2_stride,
                                                 bs.use_per_expert_fp4, adds_shared_expert());
            if (!ops.empty()) return ops;
        }
        return launches::build_rmw_moe_chain_ops(
            k, tier.cap, tier.slots, 0u, bs.rows, emit_final_bf16, cfg_.use_3op_rmw_moe, dims_, bs.rmw_sram,
            kernels_, tier.w13, tier.w2, ws_,
            l0.fp4_w13_stride, l0.fp4_s13_stride, l0.fp4_w2_stride, l0.fp4_s2_stride,
            bs.use_per_expert_fp4, adds_shared_expert());
    }

    bool stage_rmw_tier(State& bs, const RmwTierBuild& tier,
                        ::banz::core::chain::CountTierChains<PatchedHostEcbChain>& out, std::string* err) {
        const auto stage = [&](uint32_t k, bool ends_layer, bool cold, PatchedHostEcbChain& ch, std::string* e) {
            return compile_and_stage_chain(rmw_tier_ops(bs, tier, k, ends_layer), ch, e, cold);
        };
        const auto room = [this](size_t bytes) { return host_ecb_.used_bytes() + bytes <= kHostEcbRingBudgetBytes; };
        return ::banz::core::chain::stage_count_tier(tier.shape, stage, room, out, err);
    }

    // A route set's cap=8 tier and its cap=32 tier.
    RmwRun rmw_run(State& bs, uint32_t set, bool large, uint32_t tiles) const noexcept {
        RmwRun r{};
        r.chains        = large ? &bs.rmw_cap32 : &bs.rmw_cap8;
        r.items         = tiles;
        r.max_k         = large ? kDirectDecodeMaxExactKLarge : kDirectDecodeMaxExactKSmall;
        r.set           = set;
        r.cap           = large ? kDirectDecodeCapLarge : kDirectDecodeCapSmall;
        r.meta_base     = large ? ws_.set_meta_cap32_va(set) : ws_.set_meta_cap8_va(set);
        r.wt_base       = large ? ws_.set_w_cap32_va(set) : ws_.set_w_cap8_va(set);
        r.host_meta_ptr = large ? ws_.host_rmw_meta_cap32_ptr : ws_.host_rmw_meta_cap8_ptr;
        return r;
    }

    // The 1-op chain of a layer without a routed tile, with its addresses; nullptr when the patch is refused.
    PatchedHostEcbChain* patch_zero_expert_send(StepRun& run, uint32_t li) const {
        EcbPatchValues pv{};
        pv.set_va(EcbPatchTag::kSharedDownScaleAddr, layers_[li].shared_down_s_va);
        pv.set_va(EcbPatchTag::kFinDstAddr, ws_.comm_tx_hbm_va);
        size_t n_pat = 0u;
        if (!run.bs.zero_expert_send.patch(pv, &n_pat)) {
            if (run.err != nullptr) *run.err = "Zero-expert send Host-ECB patch failed";
            return nullptr;
        }
        run.stats.total_patches += n_pat;
        return &run.bs.zero_expert_send;
    }

    bool patch_rmw_chunk(StepRun& run,
                         uint32_t li,
                         const RmwRun& tier,
                         PatchedHostEcbChain& ch,
                         uint32_t done,
                         uint32_t chunk) {
        const DirectDecodeLayerWeights& lw = layers_[li];
        const launches::DdRouteSetBases at = launches::dd_route_set_bases(lw, dims_, tier.set);
        const auto tp0 = StepClock::now();
        EcbPatchValues pv{};
        if (run.bs.use_per_expert_fp4) {
            if (!load_chunk_eids(run, li, tier, done, chunk, pv)) return false;
        } else {
            pv.set_va(EcbPatchTag::kFp4Pk13Addr, at.pk13);
            pv.set_va(EcbPatchTag::kFp4St13Addr, at.st13);
            pv.set_va(EcbPatchTag::kFp4Pk2Addr, at.pk2);
            pv.set_va(EcbPatchTag::kFp4St2Addr, at.st2);
        }
        const uint64_t meta_row_bytes = static_cast<uint64_t>(tier.cap + 1u) * 4ULL;
        const uint64_t wt_row_bytes   = static_cast<uint64_t>(tier.cap) * 4ULL;
        pv.set_va(EcbPatchTag::kFp4Cc13Addr, at.cc13);
        pv.set_va(EcbPatchTag::kFp4Cs13Addr, at.cs13);
        pv.set_va(EcbPatchTag::kFp4Cc2Addr, at.cc2);
        pv.set_va(EcbPatchTag::kFp4Cs2Addr, at.cs2);
        pv.set_va(EcbPatchTag::kSharedDownScaleAddr, lw.shared_down_s_va);
        pv.set_va(EcbPatchTag::kRmwMetaAddr, tier.meta_base + static_cast<uint64_t>(done) * meta_row_bytes);
        pv.set_va(EcbPatchTag::kRmwWeightAddr, tier.wt_base + static_cast<uint64_t>(done) * wt_row_bytes);
        pv.set_va(EcbPatchTag::kFinDstAddr, ws_.comm_tx_hbm_va);
        size_t n_pat = 0u;
        if (!ch.patch(pv, &n_pat)) {
            if (run.err != nullptr) *run.err = "RMW-MoE Host-ECB patch failed at L" + std::to_string(li);
            return false;
        }
        run.stats.total_patches += n_pat;
        run.stats.moe_patch_us  += us_since(tp0);
        return true;
    }

    // Reads the chunk's `local_eid` per tile from the host view of the route table for per-expert FP4 patching.
    bool load_chunk_eids(StepRun& run,
                         uint32_t li,
                         const RmwRun& tier,
                         uint32_t done,
                         uint32_t chunk,
                         EcbPatchValues& pv) const {
        const DirectDecodeLayerWeights& lw = layers_[li];
        if (tier.host_meta_ptr == nullptr) {
            if (run.err != nullptr) *run.err = "Missing PCIe host_meta_ptr for per-expert FP4 VA patching";
            return false;
        }
        pv.set_per_expert_tables(lw.w1_pk_va.data(), lw.w1_st_va.data(),
                                 lw.w3_pk_va.data(), lw.w3_st_va.data(),
                                 lw.w2_pk_va.data(), lw.w2_st_va.data(),
                                 lw.local_n_experts);
        pv.num_slot_eids = chunk;
        for (uint32_t s = 0u; s < chunk; ++s) {
            const int32_t eid = static_cast<int32_t>(
                load_mailbox_u32(reinterpret_cast<const volatile uint32_t*>(
                    tier.host_meta_ptr + static_cast<size_t>(done + s) * (tier.cap + 1u))));
            if (eid < 0 || static_cast<uint32_t>(eid) >= lw.local_n_experts) {
                if (run.err != nullptr) {
                    *run.err = "Invalid routed local_eid=" + std::to_string(eid) +
                               " at L" + std::to_string(li) + " slot=" + std::to_string(done + s);
                }
                return false;
            }
            pv.slot_eids[s] = eid;
        }
        return true;
    }

    DirectDecodeSwitches                                                     cfg_{};
    Dims                                                       dims_{};
    DirectDecodeKernelBank                                                 kernels_{};
    const ::banz::core::steer::Card*                                       steer_ = nullptr;  // BANZ_CORE_STEER; off: null
    std::vector<DirectDecodeLayerWeights>                                  layers_;
    DirectDecodeWorkspaceVas                                               ws_{};
    DirectDecodeRoceArFn                                                   roce_ar_;
    ::banz::core::SlotListProof                                            slot_list_proof_{"direct_decode"};
    static bool bucket_ready(const State& b) noexcept { return b.ready; }
    uint32_t                                                               rank_                          = 0u;
    DdVmoeLayout                                                           vmoe_layout_{};
};

}  // namespace banz::core::direct
