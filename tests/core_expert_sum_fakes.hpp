// SPDX-License-Identifier: Apache-2.0
#pragma once
// A made up rank, card and step driver for the experts' sum of a step (banz/core/session/expert_sum_hooks.hpp): the
// calls go to the log of core_key_index_fakes.hpp, what each answers is set by the scenario, and walk takes the plan's
// records through the hooks the way the executor does.
#include "banz/core/session/expert_sum_hooks.hpp"
#include "banz/core/session/layer_hooks.hpp"
#include "core_key_index_fakes.hpp"

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace expert_sum_fakes {

namespace cs  = ::banz::core::session;
namespace act = ::banz::act;
using key_index_fakes::ev;
using key_index_fakes::events;
using key_index_fakes::trouble;
using Rec = banz::OpDispatchRecord;

struct Knobs {
    bool     open = true, roce = true, bf16_hook = true, fp32_hook = true, direct = true, reduce = true;
    bool     chain = true, chain_busy = false, fused = false, staged = true, second_hop = false, batch_diff = false;
    bool     chain_bf16_wire = true, bind = true, temp = false;
    bool     lose_buffer = false;  // the mesh says a sum came from another place than it was started from
    uint32_t world = 4u, rank = 0u, rows = 8u, hidden = 256u;
    size_t   chain_takes = 1u << 30u, defers_to = 1u << 30u;  // the largest sum the chain exchange takes, and may defer
    int32_t  bf16_layer = -1;                                 // a layer whose expert sum is BF16
    uint64_t epoch = 7u;
};
inline Knobs& knobs() {
    static Knobs k;
    return k;
}

inline uint64_t hash_of(const std::vector<::ge::ChainOpSpec>& ops, const ::ge::ChainBuildOptions& o) {
    uint64_t h = ops.size() * 8u + (o.in_chain_sob_reset ? 1u : 0u) + (o.enable_qman_compaction ? 2u : 0u) +
                 (o.enable_qman_delta_compaction ? 4u : 0u);
    for (const auto& op : ops) {
        h = h * 1099511628211ULL ^ ::banz::core::part_ops::hash_tpc_launch(op.engine_group, op.tpc, ::banz::core::part_ops::mix_sizes_3d);
        h = h * 31u + static_cast<uint64_t>(op.wait_before) * 2u + (op.signal_after ? 1u : 0u);
        for (const auto& t : op.tpc.tensors) h = h * 1099511628211ULL ^ t.padding_value ^ (uint64_t(t.tensor_config) << 32u);
    }
    return h;
}

struct Dev {
    uint64_t target = 100u, made = 0u;
    bool     is_open() const noexcept { return knobs().open; }
    bool     poisoned() const noexcept { return false; }
    uint64_t kernel_epoch() const noexcept { return knobs().epoch; }
    uint64_t compute_cg_target() const noexcept { return target; }
    bool     wait_compute_cg(uint64_t t, double, std::string* e) { return ev("wait_cg", t), trouble().ok(e, "wait"); }
    const banz::core::ChainPoolBudget*           chain_pool_budget() const { return nullptr; }
    std::shared_ptr<banz::core::ChainPoolBudget> chain_pool_budget_shared() const { return nullptr; }
    void free_prepared_chain(::ge::PreparedChain& ch) noexcept { ev("free_chain"), ch = {}; }
    bool prepare_chain_or_temp(const std::vector<::ge::ChainOpSpec>& ops, ::ge::PreparedChain&, const ::ge::ChainBuildOptions& o,
                               bool async, bool& ran_temp, std::string* e) {
        ran_temp = knobs().temp;
        return ev("prepare_chain", hash_of(ops, o), async), trouble().ok(e, "prepare");
    }
    bool launch_chain_async(const ::ge::PreparedChain&, std::string* e) { return ev("launch_chain", ++target), trouble().ok(e, "launch"); }
};
struct Card {
    Dev  d;
    Dev& dev() noexcept { return d; }
};

struct Roce {
    bool                  has_deterministic_reduce_hook() const { return knobs().bf16_hook; }
    bool                  has_deterministic_reduce_fp32_hook() const { return knobs().fp32_hook; }
    banz::RoceBackendKind active_backend() const {
        return knobs().direct ? banz::RoceBackendKind::DirectHblRoce : banz::RoceBackendKind::FastArShmFallback;
    }
    static bool kick(const char* what, uint32_t rank, uint64_t a, uint64_t b, size_t n, banz::AsyncFp32ArHandle* h, std::string* e) {
        ev(what, rank, a, b, n);
        h->src_va = a + (knobs().lose_buffer ? 0x100u : 0u), h->count = n;
        return h->active = trouble().ok(e, "kick");
    }
    static bool end(const char* what, banz::AsyncFp32ArHandle& h, std::string* e) {
        h.active = false;
        return ev(what), trouble().ok(e, "finish");
    }
    bool kick_allreduce_device_fp32_deterministic_rank(uint32_t rank, uint64_t a, uint64_t b, size_t n, double,
                                                       banz::AsyncFp32ArHandle* h, std::string* e) {
        return kick("mesh.kick32", rank, a, b, n, h, e);
    }
    bool kick_allreduce_device_bf16_deterministic_rank(uint32_t rank, uint64_t a, uint64_t b, size_t n, double,
                                                       banz::AsyncFp32ArHandle* h, std::string* e) {
        return kick("mesh.kick16", rank, a, b, n, h, e);
    }
    bool finish_allreduce_device_fp32_deterministic_rank(banz::AsyncFp32ArHandle& h, std::string* e) { return end("mesh.finish32", h, e); }
    bool finish_allreduce_device_bf16_deterministic_rank(banz::AsyncFp32ArHandle& h, std::string* e) { return end("mesh.finish16", h, e); }
    void abort_inflight_fp32_deterministic_rank(banz::AsyncFp32ArHandle& h) { h.active = false, ev("mesh.abort32"); }
    void abort_inflight_bf16_deterministic_rank(banz::AsyncFp32ArHandle& h) { h.active = false, ev("mesh.abort16"); }
    bool allreduce_device_bf16_deterministic_rank(uint32_t rank, uint64_t a, uint64_t b, size_t n, double, std::string* e) {
        return ev("mesh.sum16", rank, a, b, n), trouble().ok(e, "sum");
    }
};

struct Token {
    bool active = false, is_deferred_reduce = false, is_fp32 = false;
    void reset() { *this = {}; }
};
struct Parts {
    bool     active = false, is_bf16 = false;
    uint32_t world = 0u, bank = 0u;
    uint64_t rank_va[8]{};
    void     reset() { *this = {}; }
};

// The chain exchange. Its banks take turns, so a reader finds its parts at one of three places.
template <class Token, class Parts>
struct ChainExchange {
    mutable uint32_t bank = 0u;
    bool ready() const { return knobs().chain; }
    bool bf16_wire_ready() const { return knobs().chain_bf16_wire; }
    bool fused_reduce_enabled() const { return knobs().fused; }
    bool supports_payload(size_t bytes) const { return ready() && bytes != 0u && bytes <= knobs().chain_takes; }
    bool supports_op(std::string_view, uint32_t, size_t bytes) const { return supports_payload(bytes); }
    bool can_defer_reduce(bool, size_t numel, const Parts* out) const { return out != nullptr && numel <= knobs().defers_to; }
    bool deferred_wire_staged(bool, size_t) const { return knobs().staged; }
    bool sends_second_hop_early(bool fp32, size_t) const { return fp32 && knobs().second_hop; }
    bool has_inflight() const { return knobs().chain_busy; }
    bool wait_inflight(double, std::string* e) { return ev("chain.wait"), trouble().ok(e, "wait"); }
    void abort_split_inflight() { ev("chain.abort"); }
    void fill(Parts* out, bool fp32, uint64_t va) const {
        if (out == nullptr) return;
        out->active = true, out->world = 4u, out->bank = bank = (bank + 1u) % 3u, out->is_bf16 = fp32 && knobs().chain_bf16_wire;
        out->rank_va[0] = va;
        for (uint32_t i = 1u; i < 4u; ++i) out->rank_va[i] = 0x700000000u + bank * 0x10000u + i * 0x1000u;
    }
    bool kick_allreduce_async_maybe_defer(uint64_t a, uint64_t b, size_t bytes, bool fp32, bool leave, Token& t, std::string* e, double) {
        ev("chain.kick", a, b, bytes, fp32, leave);
        t.reset();
        t.is_deferred_reduce = leave, t.is_fp32 = fp32;
        return t.active = trouble().ok(e, "kick");
    }
    bool send_second_hop_async(const Token& t, std::string* e, double) { return ev("chain.hop2", t.active), trouble().ok(e, "hop"); }
    bool finish_allreduce_async_maybe_defer(const Token& t, Parts* out, std::string* e, double) {
        ev("chain.finish", t.is_deferred_reduce, out != nullptr);
        if (t.is_deferred_reduce) fill(out, t.is_fp32, 0x600000000u);
        return trouble().ok(e, "finish");
    }
    bool allreduce_bf16(uint64_t a, uint64_t b, size_t n, double, std::string* e) { return ev("chain.sum16", a, b, n), trouble().ok(e, "sum"); }
    bool allreduce_bf16_maybe_defer(uint64_t a, uint64_t b, size_t n, double, Parts* out, std::string* e) {
        return ev("chain.sum16d", a, b, n, out != nullptr), fill(out, false, a), trouble().ok(e, "sum");
    }
    bool allreduce_fp32_maybe_defer(uint64_t a, uint64_t b, size_t n, double, Parts* out, std::string* e) {
        return ev("chain.sum32d", a, b, n, out != nullptr), fill(out, true, a), trouble().ok(e, "sum");
    }
};

struct SumCast {
    ::ge::HbmAlloc bf16_buf{};
    bool           logged_active = false;
    bool ensure_buffers(Card&, size_t bytes, uint32_t rows, std::string* e) {
        bf16_buf.dev_va = 0x500000u;
        return ev("cast.room", bytes, rows), trouble().ok(e, "room");
    }
    bool run_cast(Dev&, const ::ge::TpcKernelSlot& k, uint64_t va, uint32_t hidden, uint32_t rows, bool to_bf16, std::string* e) {
        return ev("cast.run", k.hbm_va, va, hidden, rows, to_bf16), trouble().ok(e, "cast");
    }
};
struct Reduce {
    void abort() { ev("reduce.abort"); }
};

template <class Token, class Parts>
struct RankOf {
    struct Cfg { uint32_t world = 4u; };
    uint32_t                                        rank = 0u;
    std::unique_ptr<Cfg>                            cfg  = std::make_unique<Cfg>();
    Card                                            card;
    std::unique_ptr<Roce>                           roce = std::make_unique<Roce>();
    ChainExchange<Token, Parts>                     roce_ksob;
    std::unique_ptr<Reduce>                         reduce = std::make_unique<Reduce>();
    SumCast                                         sum_cast;
    cs::SumPairs                                    sum_pairs;
    std::unordered_map<uint64_t, cs::ExpertSumPlan> expert_sum_plans;
    banz::core::chain::KeptChains                   reader_chains;

    void set() {
        const Knobs& k = knobs();
        rank = k.rank, cfg->world = k.world;
        if (!k.roce) roce.reset();
        if (!k.reduce) reduce.reset();
    }
};

struct Registry {
    std::map<std::string, ::ge::TpcKernelSlot> slots;
    const ::ge::TpcKernelSlot* find(const std::string& n) const {
        const auto it = slots.find(n);
        return it == slots.end() ? nullptr : &it->second;
    }
};
struct Driver {
    struct Executor {
        const Registry* r;
        const Registry& tpc_registry() const { return *r; }
    };
    banz::StepExecTrace t;
    uint64_t            gen = 1u;  // of the plan: every change of its records moves it
    act::ActivationPlan plan;
    Registry            reg;

    const banz::StepExecTrace& trace() const { return t; }
    uint64_t                   plan_gen() const { return gen; }
    const act::ActivationPlan& activation_plan() const { return plan; }
    const Registry&            registry() const { return reg; }
    Executor                   executor() const { return {&reg}; }
    uint32_t                   rows() const { return knobs().rows; }
    bool                       traces_batch_diff() const { return knobs().batch_diff; }

    // An op of layer `l`; a sum gets a planned buffer of `bytes`.
    void add(int32_t l, const std::string& op, size_t bytes = 0u, ::ge::TpcTensorDataType type = ::ge::kTpcDtFp32) {
        Rec r;
        r.dispatch_idx    = static_cast<uint32_t>(t.ops.size());
        r.layer_idx       = l;
        r.op_name         = op;
        r.tpc_kernel_name = "k_" + op;
        r.rows            = knobs().rows;
        r.op_kind         = bytes != 0u ? banz::StepOpKind::ALLREDUCE_NIC : banz::StepOpKind::TPC;
        plan.records.emplace_back();
        if (bytes != 0u) {
            act::PlannedBuffer b;
            b.bytes = bytes, b.dtype = type, b.offset = (plan.buffers.size() + 1u) * 0x100000u;
            act::ParamBinding x;
            x.param = "X", x.buffer = static_cast<uint32_t>(plan.buffers.size());
            plan.buffers.push_back(b);
            plan.records.back().params.push_back(x);
        }
        ::ge::TpcKernelSlot k;
        k.loaded = true, k.hbm_va = 0x9000u + reg.slots.size() * 256u, k.code_hash = 77u + reg.slots.size();
        reg.slots.emplace(r.tpc_kernel_name, k);
        t.ops.push_back(std::move(r));
        ++gen;
    }
};

inline constexpr uint64_t kArena = 0x100000000ull;

// The launch of a record: `tensors` rows wide ones and three words.
inline bool bind(const Rec& rec, ::ge::TpcLaunchParams& p, uint32_t tensors, std::string* e) {
    for (uint32_t i = 0u; i < tensors; ++i) {
        p.tensors.push_back(::ge::make_tpc_tensor_2d(0x10000u * (i + 1u) + uint64_t(rec.dispatch_idx) * 0x100u,
                                                     i % 2u != 0u ? ::ge::kTpcDtFp32 : ::ge::kTpcDtBf16, 64u * (i + 1u), rec.rows));
        p.tensors.back().padding_value = i;
    }
    p.srfs = {0x101u + static_cast<uint32_t>(rec.layer_idx), 5u, 6u};
    return trouble().ok(e, "bind");
}

// The plan's records through the hooks as the executor takes them; every hook's answer goes to the log.
inline bool walk(const Driver& d, const banz::LiveStepBuffers& b, const cs::CollectiveCb& cb, std::string* e) {
    const banz::StepOpHooks& h   = b.op_hooks;
    const auto               ask = [](const auto& hook, const Rec& rec) { return hook && hook(rec); };
    for (const Rec& rec : d.t.ops) {
        const bool skip = ask(h.skip, rec), sync = ask(h.sync_after, rec), async = ask(h.async_after, rec);
        const bool own = ask(h.replace_pred, rec);
        ev(rec.op_name.c_str(), rec.layer_idx, skip, sync, async, own, ask(h.replace_async_pred, rec), ask(h.expand_pred, rec),
           ask(h.async_collective_pred, rec));
        if (skip) continue;
        if (rec.op_kind != banz::StepOpKind::TPC) {
            if (!cb(rec, 0x1000u + rec.dispatch_idx, e)) return false;
            continue;
        }
        if (own && !h.replace_fn(rec, e)) return false;
        if ((sync || async) && h.after && !h.after(rec, e)) return false;
    }
    return true;
}

}  // namespace expert_sum_fakes
