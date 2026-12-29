// SPDX-License-Identifier: Apache-2.0
#pragma once
// Small chains a step launches between its large ones (hooks): the op list is built from planned records, compiled once
// into a kept card image and launched again whenever the same list comes back. A hook with a key of its own skips the
// building too. No model: records, buffers and kernels come from the caller, the card is any type with
// DirectScalCard's calls.
#include "banz/core/chain/launch_fields.hpp"
#include "banz/core/chain/tpc_tensor.hpp"
#include "banz/core/key_search/list_form.hpp"
#include "banz/core/mme_template_find.hpp"
#include "banz/direct_scal.hpp"
#include "banz/step_executor.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace banz::core::session {

inline constexpr double kHookChainTimeoutMs = 10000.0;

using MmeTemplates = std::unordered_map<uint64_t, ::ge::MmeDescriptorTemplate>;

// One staged hook chain: the exact op list it was compiled from and its persistent chain image. A hook re-launches the
// image whenever it builds the same op list again, so the per-step chain compile + ECB staging is paid once per
// distinct chain.
struct StagedChain {
    std::vector<::ge::ChainOpSpec>           ops;       // Compared field by field on a hit (never by hash alone)
    std::deque<::ge::MmeDescriptorTemplate>  templates; // Owned copies `ops[i].mme_tmpl` points into
    ::ge::PreparedChain                      chain{};
    uint64_t                                 last_use = 0ULL;
};

struct HookKey {
    uint64_t bind_key    = 0ULL;
    uint64_t extra_va    = 0ULL;
    uint32_t bucket_rows = 0u;
    uint32_t layer_idx   = 0u;
    uint32_t s_act       = 0u;
    uint8_t  kind        = 0u;
    uint8_t  flags       = 0u;
    uint64_t idx_sig     = 0ULL;  // the signature of records bound another way; 0: the planned ones

    bool operator==(const HookKey& o) const noexcept {
        return bind_key == o.bind_key && extra_va == o.extra_va &&
               bucket_rows == o.bucket_rows && layer_idx == o.layer_idx &&
               s_act == o.s_act && kind == o.kind && flags == o.flags && idx_sig == o.idx_sig;
    }
};

struct HookKeyHash {
    size_t operator()(const HookKey& k) const noexcept {
        uint64_t h = 14695981039346656037ULL;
        auto mix = [&](uint64_t v) noexcept {
            h ^= v;
            h *= 1099511628211ULL;
        };
        mix(k.bind_key);
        mix(k.extra_va);
        mix((uint64_t(k.bucket_rows) << 32u) | uint64_t(k.layer_idx));
        mix((uint64_t(k.s_act) << 16u) | (uint64_t(k.kind) << 8u) | uint64_t(k.flags));
        mix(k.idx_sig);
        return static_cast<size_t>(h);
    }
};

struct HookChains {
    static constexpr size_t kMaxChains = 256u; // ~20 chains per bucket step; LRU beyond that

    std::unordered_map<uint64_t, StagedChain>                        chains;      // Keyed by op-list hash
    std::unordered_map<HookKey, StagedChain*, HookKeyHash> direct_map; // O(1) per-hook lookup
    uint64_t                                        epoch       = 0ULL; // Kernel epoch the images were built for
    uint64_t                                        tick        = 0ULL;
    uint64_t                                        hits        = 0ULL;
    uint64_t                                        misses      = 0ULL;
    bool                                            pool_closed = false; // A prepare failed: stay on temp chains

    template <class Card>
    void clear(Card& dev) noexcept {
        if (dev.is_open()) {
            for (auto& kv : chains) dev.free_prepared_chain(kv.second.chain);
        }
        direct_map.clear();
        chains.clear();
        pool_closed = false;
    }
};

inline void set_tensor_va(::ge::BlockTpcTensor& t, uint64_t va) noexcept {
    t.base_addr_low  = static_cast<uint32_t>(va & 0xFFFFFFFFULL);
    t.base_addr_high = static_cast<uint32_t>(va >> 32u);
}

inline ::ge::ChainBarrierMode wait_mode_after(uint8_t prev_group) noexcept {
    if (prev_group == 0xFFu) return ::ge::ChainBarrierMode::kNone;
    if (prev_group == ::ge::kScalGroupTpc) return ::ge::ChainBarrierMode::kWaitTpc;
    if (prev_group == ::ge::kScalGroupMme) return ::ge::ChainBarrierMode::kWaitMme;
    return ::ge::ChainBarrierMode::kWaitAll;
}

template <class Driver>
inline bool bind_tpc_op(Driver& drv, const banz::LiveStepBuffers& bufs,
                           const banz::OpDispatchRecord& rec, ::ge::TpcLaunchParams& out_p,
                           std::string* err = nullptr) {
    if (!bufs.tpc_params_cb) {
        if (err != nullptr) *err = "direct_decode: missing tpc_params_cb for " + rec.op_name;
        return false;
    }
    const ::ge::TpcKernelSlot* slot = ::banz::core::key_search::list_slot(drv.registry(), rec.tpc_kernel_name);
    if (slot == nullptr || !slot->loaded || slot->hbm_va == 0ULL) {
        if (err != nullptr) *err = "direct_decode: kernel not loaded: " + rec.tpc_kernel_name;
        return false;
    }
    out_p                    = {};
    ::banz::core::chain::put_kernel(out_p, *slot);
    out_p.grid_size[0] = rec.tpc_grid_x;
    out_p.box_size[0] = 1u;
    return bufs.tpc_params_cb(rec, out_p, err);
}

inline uint64_t mme_weight_va(const banz::LiveStepBuffers& bufs,
                                         const banz::OpDispatchRecord& rec) noexcept {
    if (rec.layer_idx >= 0) {
        const std::string scoped = "L" + std::to_string(rec.layer_idx) + "." + rec.op_name;
        if (const auto it = bufs.op_weight_vas.find(scoped); it != bufs.op_weight_vas.end() && it->second != 0ULL) {
            return it->second;
        }
        if (bufs.weights != nullptr) {
            if (const auto* tv = bufs.weights->find(scoped); tv != nullptr && tv->valid()) {
                return tv->addr;
            }
        }
    }
    if (const auto it = bufs.op_weight_vas.find(rec.op_name); it != bufs.op_weight_vas.end() && it->second != 0ULL) {
        return it->second;
    }
    if (bufs.weights != nullptr) {
        if (const auto* tv = bufs.weights->find(rec.op_name); tv != nullptr && tv->valid()) {
            return tv->addr;
        }
    }
    return 0ULL;
}

inline const ::ge::MmeDescriptorTemplate* kept_mme_template(MmeTemplates& cache, const ::ge::MmeShapeKey& shape,
                                                               std::string* err = nullptr) {
    uint64_t key = 14695981039346656037ULL;
    auto mix = [&](uint64_t v) noexcept {
        key ^= v;
        key *= 1099511628211ULL;
    };
    mix(shape.m);
    mix(shape.k);
    mix(shape.n);
    mix(shape.batch);
    mix(static_cast<uint64_t>(shape.dtype));
    mix(static_cast<uint64_t>(shape.out_dtype));
    mix((static_cast<uint64_t>(shape.trans_a) << 8u) | static_cast<uint64_t>(shape.trans_b));
    if (const auto it = cache.find(key); it != cache.end()) {
        return &it->second;
    }
    std::string why;
    auto        made = banz::core::mme::build_template(shape, {}, &why);
    if (made.has_value()) return &cache.emplace(key, std::move(*made)).first->second;
    if (err != nullptr) *err = "direct_decode: MME compile failed: " + why;
    return nullptr;
}

inline void append_tpc_op(std::vector<::ge::ChainOpSpec>& ops, uint8_t& last_group,
                             ::ge::TpcLaunchParams tp) {
    ::ge::ChainOpSpec cop{};
    cop.engine_group = ::ge::kScalGroupTpc;
    cop.wait_before  = wait_mode_after(last_group);
    cop.signal_after = true;
    cop.tpc          = std::move(tp);
    ops.push_back(std::move(cop));
    last_group = ::ge::kScalGroupTpc;
}

inline bool append_mme_op(MmeTemplates& cache, const banz::LiveStepBuffers& bufs,
                                  const banz::OpDispatchRecord& rec,
                                  std::vector<::ge::ChainOpSpec>& ops, uint8_t& last_group,
                                  std::string* err = nullptr) {
    if (!bufs.mme_addrs_cb) {
        if (err != nullptr) *err = "direct_decode: missing mme_addrs_cb for " + rec.op_name;
        return false;
    }
    uint64_t a_va = 0ULL;
    uint64_t c_va = 0ULL;
    if (!bufs.mme_addrs_cb(rec, a_va, c_va, err)) return false;
    const uint64_t b_va = mme_weight_va(bufs, rec);
    if (a_va == 0ULL || b_va == 0ULL || c_va == 0ULL) {
        if (err != nullptr) *err = "direct_decode: zero MME VA for " + rec.op_name;
        return false;
    }
    const ::ge::MmeDescriptorTemplate* tmpl = kept_mme_template(cache, rec.mme_shape, err);
    if (tmpl == nullptr) return false;
    ::ge::ChainOpSpec cop{};
    cop.engine_group = ::ge::kScalGroupMme;
    cop.wait_before  = wait_mode_after(last_group);
    cop.signal_after = true;
    cop.mme_tmpl     = tmpl;
    cop.mme_addr_a   = a_va;
    cop.mme_addr_b   = b_va;
    cop.mme_addr_c   = c_va;
    ops.push_back(std::move(cop));
    last_group = ::ge::kScalGroupMme;
    return true;
}

inline ::ge::ChainBuildOptions hook_chain_options() noexcept {
    ::ge::ChainBuildOptions copts{};
    copts.in_chain_sob_reset           = true;
    copts.enable_qman_delta_compaction = false;
    copts.enable_qman_compaction       = true;
    return copts;
}

// `BlockTpcTensor` descriptors are compared as raw bytes below, which is exact only without padding.
static_assert(std::has_unique_object_representations_v<::ge::BlockTpcTensor>,
              "BlockTpcTensor must have no padding for byte-wise hook chain matching");

inline bool same_tpc_params(const ::ge::TpcLaunchParams& a, const ::ge::TpcLaunchParams& b) noexcept {
    return a.kernel_text_hbm_va == b.kernel_text_hbm_va && a.code_hash == b.code_hash &&
           a.small_vlm == b.small_vlm && a.wr_rate_limit_rst_token == b.wr_rate_limit_rst_token &&
           a.rd_rate_limit_rst_token == b.rd_rate_limit_rst_token && a.srfs == b.srfs &&
           std::equal(std::begin(a.base_cord), std::end(a.base_cord), std::begin(b.base_cord)) &&
           std::equal(std::begin(a.grid_size), std::end(a.grid_size), std::begin(b.grid_size)) &&
           std::equal(std::begin(a.box_size), std::end(a.box_size), std::begin(b.box_size)) &&
           a.tensors.size() == b.tensors.size() &&
           (a.tensors.empty() ||
            std::memcmp(a.tensors.data(), b.tensors.data(), a.tensors.size() * sizeof(::ge::BlockTpcTensor)) == 0);
}

inline bool same_mme_params(const ::ge::ChainOpSpec& a, const ::ge::ChainOpSpec& b) noexcept {
    auto same_ranges = [](const std::array<::ge::ChainOpSpec::MmeVaRange, 4>& x,
                          const std::array<::ge::ChainOpSpec::MmeVaRange, 4>& y) noexcept {
        return std::equal(x.begin(), x.end(), y.begin(), [](const auto& p, const auto& q) noexcept {
            return p.lo == q.lo && p.hi == q.hi;
        });
    };
    const bool same_tmpl = (a.mme_tmpl == nullptr || b.mme_tmpl == nullptr) ? (a.mme_tmpl == b.mme_tmpl)
                                                                            : (*a.mme_tmpl == *b.mme_tmpl);
    return same_tmpl && a.mme_addr_a == b.mme_addr_a && a.mme_addr_b == b.mme_addr_b &&
           a.mme_addr_c == b.mme_addr_c && a.mme_addr_cout1 == b.mme_addr_cout1 &&
           a.mme_b2b_footprint_valid == b.mme_b2b_footprint_valid &&
           a.mme_b2b_read_count == b.mme_b2b_read_count && a.mme_b2b_write_count == b.mme_b2b_write_count &&
           same_ranges(a.mme_b2b_reads, b.mme_b2b_reads) && same_ranges(a.mme_b2b_writes, b.mme_b2b_writes);
}

// True when the chain compiler would emit the same image for both ops: every field it reads is compared,
// with the MME descriptor template compared by content (the staged side owns its own copy).
inline bool same_chain_op(const ::ge::ChainOpSpec& a, const ::ge::ChainOpSpec& b) noexcept {
    return a.engine_group == b.engine_group && a.wait_before == b.wait_before &&
           a.signal_after == b.signal_after && a.tpc_start_engine == b.tpc_start_engine &&
           a.flags == b.flags && a.kind == b.kind && a.signal_sob_slot == b.signal_sob_slot &&
           a.wait_sob_mask == b.wait_sob_mask && a.wave_op9 == b.wave_op9 &&
           a.row_balance.lane == b.row_balance.lane && a.row_balance.peer_rows == b.row_balance.peer_rows &&
           a.row_balance.mode == b.row_balance.mode && same_tpc_params(a.tpc, b.tpc) &&
           same_mme_params(a, b);
}

// FNV-1a over the fields that tell hook chains apart (bucket key only; `same_chain_op` decides a hit).
inline uint64_t chain_hash(const std::vector<::ge::ChainOpSpec>& ops) noexcept {
    uint64_t h = 14695981039346656037ULL;
    auto mix = [&h](uint64_t v) noexcept {
        h ^= v;
        h *= 1099511628211ULL;
    };
    mix(ops.size());
    for (const ::ge::ChainOpSpec& op : ops) {
        mix((uint64_t(op.engine_group) << 16u) | (uint64_t(op.flags) << 8u) | uint64_t(op.wait_before));
        mix(op.tpc.kernel_text_hbm_va);
        mix((uint64_t(op.tpc.grid_size[0]) << 32u) | uint64_t(op.tpc.grid_size[1]));
        for (const ::ge::BlockTpcTensor& t : op.tpc.tensors) {
            mix(::banz::core::chain::tpc_tensor_va(t));
            mix((uint64_t(t.dim_0_size) << 32u) | uint64_t(t.dim_1_size));
        }
        for (uint32_t s : op.tpc.srfs) mix(s);
        mix(op.mme_addr_a);
        mix(op.mme_addr_b);
        mix(op.mme_addr_c);
        if (op.mme_tmpl != nullptr) {
            mix((uint64_t(op.mme_tmpl->key.m) << 32u) | uint64_t(op.mme_tmpl->key.k));
            mix(op.mme_tmpl->key.n);
        }
    }
    return h;
}

inline StagedChain* find_staged(HookChains& cache, uint64_t key,
                                                    const std::vector<::ge::ChainOpSpec>& ops) {
    const auto it = cache.chains.find(key);
    if (it == cache.chains.end()) return nullptr;
    const std::vector<::ge::ChainOpSpec>& have = it->second.ops;
    const bool same = have.size() == ops.size() && std::equal(have.begin(), have.end(), ops.begin(), same_chain_op);
    return same ? &it->second : nullptr;
}

// Frees the slot `key` needs: a colliding image under the same key, or the least recently used one when full.
template <class Card>
inline void make_room(Card& dev, HookChains& cache, uint64_t key) {
    auto victim = cache.chains.find(key);
    if (victim == cache.chains.end() && cache.chains.size() >= HookChains::kMaxChains) {
        victim = std::min_element(cache.chains.begin(), cache.chains.end(), [](const auto& x, const auto& y) {
            return x.second.last_use < y.second.last_use;
        });
    }
    if (victim == cache.chains.end()) return;
    if (dev.has_async_chain()) (void)dev.wait_chain(nullptr, 10000.0);
    StagedChain* const victim_ptr = &victim->second;
    for (auto dit = cache.direct_map.begin(); dit != cache.direct_map.end();) {
        if (dit->second == victim_ptr) dit = cache.direct_map.erase(dit);
        else ++dit;
    }
    dev.free_prepared_chain(victim->second.chain);
    cache.chains.erase(victim);
}

template <class Card>
inline void sync_epoch(Card& dev, HookChains& cache,
                                     double timeout_ms = 10000.0) noexcept {
    if (cache.epoch != dev.kernel_epoch()) { // Images of an older kernel epoch can never launch again
        if (dev.has_async_chain()) (void)dev.wait_chain(nullptr, timeout_ms);
        cache.clear(dev);
        cache.epoch = dev.kernel_epoch();
    }
}

// Fast O(1) lookup & launch of a previously staged hook chain without re-binding TPC/MME params or hashing ops.
template <class Card>
inline bool try_launch_kept(Card& dev, HookChains& cache, bool stage_on, const HookKey& dkey, bool async,
                                    bool& launch_ok, std::string* err = nullptr) {
    sync_epoch(dev, cache, kHookChainTimeoutMs);
    if (!stage_on || cache.pool_closed) return false;
    const auto it = cache.direct_map.find(dkey);
    if (it == cache.direct_map.end() || it->second == nullptr) return false;
    StagedChain* staged = it->second;
    ++cache.hits;
    staged->last_use = ++cache.tick;
    if (async && dev.has_async_chain()) {
        launch_ok = dev.launch_chain_async(staged->chain, err);
    } else {
        launch_ok = dev.launch_chain_sync(staged->chain, nullptr, err, kHookChainTimeoutMs);
    }
    return true;
}

// Compiles `ops` once into a persistent chain image. Returns nullptr when the card cannot stage it.
template <class Card>
inline StagedChain* stage_chain(Card& dev, HookChains& cache, uint64_t key, const std::vector<::ge::ChainOpSpec>& ops,
                                              std::string* err) {
    make_room(dev, cache, key);
    StagedChain staged{};
    staged.ops = ops;
    for (::ge::ChainOpSpec& op : staged.ops) {
        if (op.mme_tmpl == nullptr) continue;
        staged.templates.push_back(*op.mme_tmpl);
        op.mme_tmpl = &staged.templates.back();
    }
    if (!dev.prepare_chain(staged.ops, staged.chain, hook_chain_options(), err)) return nullptr;
    return &cache.chains.emplace(key, std::move(staged)).first->second;
}

// Runs one hook chain (synchronously or async on force-ordered `compute0`). The op list a hook
// builds is the same from step to step (the trace binds fixed arena, workspace and weight VAs; per-step values
// travel as tensor contents), so its compiled image is staged once and re-launched on an exact op-list match
// with no chain compile and no ECB staging. Anything that changes an op (a kernel reload, a wider trimmed index
// window) simply stages one more image. Should the card refuse to stage or lack async chain support, the chain
// falls back cleanly to the synchronous path.
template <class Card>
inline bool launch_hook_chain(Card& dev, HookChains& cache, bool stage_on, uint32_t rank,
                              const std::vector<::ge::ChainOpSpec>& ops, bool async,
                               std::string* err = nullptr, const HookKey* dkey = nullptr) {
    if (ops.empty()) return true;
    sync_epoch(dev, cache, kHookChainTimeoutMs);
    // `stage_on` off keeps every hook on the transient compile path (silicon A/B).
    const bool stageable = stage_on && !cache.pool_closed &&
                           std::none_of(ops.begin(), ops.end(), [](const ::ge::ChainOpSpec& op) {
                               return op.wave_op9 != nullptr;
                           });
    if (stageable) {
        const uint64_t     key    = chain_hash(ops);
        StagedChain* staged = find_staged(cache, key, ops);
        std::string        stage_err;
        if (staged != nullptr) {
            ++cache.hits;
        } else {
            ++cache.misses;
            staged = stage_chain(dev, cache, key, ops, &stage_err);
        }
        if (staged != nullptr) {
            if (dkey != nullptr) cache.direct_map[*dkey] = staged;
            staged->last_use = ++cache.tick;
            if (async && dev.has_async_chain()) {
                return dev.launch_chain_async(staged->chain, err);
            }
            return dev.launch_chain_sync(staged->chain, nullptr, err, kHookChainTimeoutMs);
        }
        cache.pool_closed = true;
        if (rank == 0u) {
            std::fprintf(stderr, "[WARN] rank 0 direct_decode hook chain staging off for this kernel epoch (%s); "
                                 "hooks compile transient chains\n", stage_err.c_str());
        }
    }
    return dev.launch_temp_chain_sync(ops, hook_chain_options(), err, kHookChainTimeoutMs);
}

// One hook chain by its key: the kept image, else `build(ops, last_group, err)` compiled, kept under the key (which the
// build may still change) and launched.
template <class Card, class Build>
inline bool run_hook_chain(Card& dev, HookChains& cache, bool stage_on, uint32_t rank, const HookKey& key, bool async, Build&& build,
                           std::string* err) {
    bool ok = false;
    if (try_launch_kept(dev, cache, stage_on, key, async, ok, err)) return ok;
    std::vector<::ge::ChainOpSpec> ops;
    uint8_t                        last_group = 0xFFu;
    return build(ops, last_group, err) && launch_hook_chain(dev, cache, stage_on, rank, ops, async, err, &key);
}

template <class Card, class Wide>
inline bool copy_through_host(Card& dev, Wide& wide, uint64_t dst_va, uint64_t src_va, uint64_t bytes,
                        std::string* err = nullptr) {
    if (bytes == 0ULL || dst_va == src_va) return true;
    if (wide.ensure(dev) && bytes <= wide.bytes) {
        if (!dev.memcpy_d2h(wide.dev_va, src_va, bytes, nullptr, err)) return false;
        return dev.memcpy_h2d(dst_va, wide.dev_va, bytes, nullptr, err);
    }
    const uint64_t sc_va    = dev.scratch_dev_va();
    const uint64_t sc_bytes = dev.scratch_bytes();
    if (sc_va == 0ULL || sc_bytes == 0ULL) {
        if (err != nullptr) *err = "direct_decode: no staging buffer for HBM copy";
        return false;
    }
    uint64_t done = 0ULL;
    while (done < bytes) {
        const uint64_t chunk = std::min(bytes - done, sc_bytes);
        if (!dev.memcpy_d2h(sc_va, src_va + done, chunk, nullptr, err)) return false;
        if (!dev.memcpy_h2d(dst_va + done, sc_va, chunk, nullptr, err)) return false;
        done += chunk;
    }
    return true;
}

}  // namespace banz::core::session
