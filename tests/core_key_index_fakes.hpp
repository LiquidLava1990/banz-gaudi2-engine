// SPDX-License-Identifier: Apache-2.0
#pragma once
// A made up rank, card and step driver for the key index of a step (banz/core/session/key_index_hooks.hpp): every call
// the index makes is written to one log, in order, and what each call answers is set by the scenario. run_step walks
// the plan's records through the hooks the way the executor does.
#include "banz/core/key_search/list_need.hpp"
#include "banz/core/session/key_index_hooks.hpp"

#include <array>
#include <cstdint>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace key_index_fakes {

namespace ks = ::banz::core::key_search;
namespace cs = ::banz::core::session;
namespace act = ::banz::act;
using Rec    = banz::OpDispatchRecord;

inline std::vector<std::string>& events() {
    static std::vector<std::string> log;
    return log;
}
// Off: nothing is written, for a run that is timed.
inline bool& logging() {
    static bool on = true;
    return on;
}
template <class... A>
void ev(const char* what, const A&... a) {
    if (!logging()) return;
    std::string s = what;
    ((s += " " + std::to_string(a)), ...);
    events().push_back(std::move(s));
}

// The n-th call that may fail does (0: none).
struct Trouble {
    uint32_t fail_at = 0u;
    uint32_t calls   = 0u;
    bool     ok(std::string* e, const char* who) {
        if (fail_at == 0u || ++calls != fail_at) return true;
        if (e != nullptr) *e = std::string("made to fail: ") + who;
        ev("FAIL");
        return false;
    }
};
inline Trouble& trouble() {
    static Trouble t;
    return t;
}

struct Knobs {
    bool     open = true, roce = true, bf16_hook = true, direct = true, indexer = true, cut = true;
    bool     chain = false, chain_async = true, step_times = false, chain_busy = false, chain_supports = true;
    bool     shm = false, drafter = false, mi = false, mmi = false, mmi_takes = true, mi_takes = true, slow = false;
    bool     early_rows = false, async_chain = true, stuck = false, wproj_1 = false, goes_on = false;
    uint32_t world = 4u, rank = 0u, made = 0u, rows = 8u, slow_rows = 1u;
    size_t   shm_max = 0u, chain_min = 0u, scratch = 0u, room = 1000u;
    std::array<uint8_t, 128> split{};
};
inline Knobs& knobs() {
    static Knobs k;
    return k;
}

inline uint64_t hash_of(const ::ge::TpcLaunchParams& p) {
    uint64_t h = ks::launch_key(p, 1u);
    return h;
}

struct Dev {
    uint64_t             made = 0u, target = 100u;
    size_t               kept = 0u;
    std::vector<uint8_t> host = std::vector<uint8_t>(64u);

    bool     is_open() const noexcept { return knobs().open; }
    uint64_t kernel_epoch() const noexcept { return 7u; }
    void*    scratch_host_ptr() noexcept { return knobs().scratch != 0u ? host.data() : nullptr; }
    uint64_t scratch_bytes() const noexcept { return knobs().scratch; }
    uint64_t scratch_dev_va() const noexcept { return 0x5000u; }
    bool     has_async_chain() const noexcept { return knobs().async_chain; }
    bool     compute_busy() const noexcept { return false; }
    uint64_t last_async_chain_target() const noexcept { return target; }
    bool     wait_chain(std::string* e, double) { return ev("wait_chain"), trouble().ok(e, "wait"); }
    void     free_prepared_launch(::ge::PreparedLaunch& pl) noexcept {
        ev("free", pl.exec_dev_va);
        pl = {};
        --kept;
    }
    bool prepare_tpc_launch(const ::ge::TpcLaunchParams& p, ::ge::PreparedLaunch& pl, std::string*, bool inval) {
        ev("prepare", hash_of(p), inval);
        if (kept >= knobs().room) return false;
        ++kept;
        pl.exec_dev_va = ++made;
        pl.image_bytes = 256u;
        pl.code_hash   = p.code_hash;
        return true;
    }
    bool launch_prepared_async(const ::ge::PreparedLaunch& pl, std::string* e, uint64_t h) {
        return ev("launch_async", pl.exec_dev_va, h, ++target), trouble().ok(e, "launch");
    }
    bool launch_prepared_sync(const ::ge::PreparedLaunch& pl, void*, std::string* e, uint64_t h) {
        return ev("launch_sync", pl.exec_dev_va, h), trouble().ok(e, "launch");
    }
    bool launch_tpc_sync(const ::ge::TpcLaunchParams& p, void*, std::string* e) {
        return ev("launch_tpc", hash_of(p)), trouble().ok(e, "launch");
    }
    bool launch_mme_sync(const ::ge::MmeDescriptorTemplate&, uint64_t a, uint64_t b, uint64_t c, void*, std::string* e) {
        return ev("launch_mme", a, b, c), trouble().ok(e, "launch");
    }
    bool memcpy_d2h(uint64_t to, uint64_t from, size_t n, void*, std::string* e) {
        return ev("d2h", to, from, n), trouble().ok(e, "copy");
    }
    bool memcpy_h2d(uint64_t to, uint64_t from, size_t n, void*, std::string* e) {
        return ev("h2d", to, from, n), trouble().ok(e, "copy");
    }
};
struct Card {
    Dev  d;
    Dev& dev() noexcept { return d; }
};

struct Cfg {
    uint32_t                                       world   = 4u;
    bool                                           indexer = true;
    std::vector<std::pair<std::string, std::string>> elfs;
};

struct MmeIdx {
    ks::MmeIdxPlanIndex plan{};
    template <class D, class E>
    ks::MmeIdxPlanIndex* plan_for(Dev&, D&, uint64_t arena, const banz::LiveStepBuffers&, const E&, uint32_t rank) {
        ev("mi.plan", arena, rank);
        return knobs().mi ? &plan : nullptr;
    }
    void begin_step() { ev("mi.begin"); }
    void set_host_row_slots(const int32_t* p, size_t n) { ev("mi.row_slots", n, n != 0u ? p[0] : -9); }
    void drain_async(Dev&) { ev("mi.drain"); }
    bool run_layer(Dev&, const ks::MmeIdxPlanIndex&, int32_t l, uint32_t s, uint32_t rows, std::string* why, bool async,
                   bool hint, bool fuse) {
        ev("mi.run", l, s, rows, async, hint, fuse);
        return trouble().ok(why, "mi") && knobs().mi_takes;
    }
    bool launch_cached_or_temp(Dev& d, uint64_t key, const std::vector<::ge::ChainOpSpec>& ops, std::string* e) {
        return ev("mi.chain", key, ops.size(), ++d.target), trouble().ok(e, "chain");
    }
    bool run_post_ar_emit(Dev& d, const ks::MmeIdxPlanIndex&, int32_t l, uint32_t s, std::string* e, bool async_launch) {
        return ev("mi.post", l, s, async_launch, ++d.target), trouble().ok(e, "post");
    }
    bool run_post_ar_emit_early(Dev& d, const ks::MmeIdxPlanIndex&, int32_t l, uint32_t s, ks::RowSpan own, uint64_t& t,
                                std::string* e) {
        t = ++d.target;
        return ev("mi.post_early", l, s, own.r0, own.r1, ++d.target), trouble().ok(e, "post");
    }
};

struct MmeIndexer {
    ks::MmeIndexerPlanIndex plan{};
    template <class D, class E>
    ks::MmeIndexerPlanIndex* plan_for(Dev&, D&, uint64_t arena, const banz::LiveStepBuffers&, const E&, ks::small_matrix::Step = {}) {
        ev("mmi.plan", arena);
        return knobs().mmi ? &plan : nullptr;
    }
    void begin_step() { ev("mmi.begin"); }
    bool run_layer(Dev&, const ks::MmeIndexerPlanIndex&, int32_t l, uint32_t s, uint32_t rows, const int32_t* slots,
                   size_t slots_n, const int32_t* pos, size_t pos_n, uint32_t rank, std::string* why, bool async,
                   std::vector<ks::RowRun>* slow) {
        ev("mmi.run", l, s, rows, slots_n, slots_n != 0u ? slots[0] : -9, pos_n, pos_n != 0u ? pos[0] : -9, rank, async);
        if (!trouble().ok(why, "mmi")) return false;
        if (knobs().mmi_takes && knobs().slow) {
            slow->push_back({0u, knobs().slow_rows});
            slow->push_back({4u, 2u});
        }
        return knobs().mmi_takes;
    }
    void drop_cand_check(int32_t l, uint32_t rank, const char* why) { ev(why, l, rank); }
    bool finish_cand_check(Dev&, int32_t l, uint32_t s, bool past, uint32_t rank, std::string* e) {
        return ev("mmi.check", l, s, past, rank), trouble().ok(e, "check");
    }
    bool prebuild_layer(Dev&, const ks::MmeIndexerPlanIndex&, int32_t l, uint32_t s, uint32_t rows, const int32_t*, size_t a,
                        const int32_t*, size_t b, uint32_t rank) {
        return ev("mmi.prebuild", l, s, rows, a, b, rank), true;
    }
};

struct MmeAttn {
    ks::NeedTally need_tally;
    ks::EmitTally emit_tally;
    ks::RowSpan list_rows_made(int32_t l) const { return knobs().made != 0u && l == 1 ? ks::RowSpan{0u, knobs().made} : ks::RowSpan{}; }
    bool        early_shard_rows(ks::RowSpan& own) const {
        own = {1u, 2u};
        return knobs().early_rows;
    }
    void record_mask_ready_target(int32_t l, uint64_t t, bool emit) { ev("attn.ready", l, t, emit); }
    void record_early_target(int32_t l, uint64_t t, ks::RowSpan own) { ev("attn.early", l, t, own.r0, own.r1); }
};

struct Roce {
    bool                  has_deterministic_reduce_hook() const { return knobs().bf16_hook; }
    banz::RoceBackendKind active_backend() const {
        return knobs().direct ? banz::RoceBackendKind::DirectHblRoce : banz::RoceBackendKind::FastArShmFallback;
    }
    bool kick_allreduce_device_bf16_deterministic_rank(uint32_t rank, uint64_t a, uint64_t b, size_t n, double,
                                                       banz::AsyncFp32ArHandle* h, std::string* e) {
        ev("mesh.kick", rank, a, b, n);
        return h->active = trouble().ok(e, "kick");
    }
    bool finish_allreduce_device_bf16_deterministic_rank(banz::AsyncFp32ArHandle& h, std::string* e) {
        h.active = false;
        return ev("mesh.finish"), trouble().ok(e, "finish");
    }
    void abort_inflight_bf16_deterministic_rank(banz::AsyncFp32ArHandle& h) {
        h.active = false;
        ev("mesh.abort");
    }
    bool allreduce_device_bf16_deterministic_rank(uint32_t rank, uint64_t a, uint64_t b, size_t n, double, std::string* e) {
        return ev("mesh.sum", rank, a, b, n), trouble().ok(e, "sum");
    }
};

struct ChainToken {
    bool active = false;
    void reset() { active = false; }
};
struct ChainSum {
    bool ready() const { return true; }
    bool supports_op(std::string_view op, ::ge::TpcTensorDataType, size_t bytes) const {
        return op == "idx_allreduce" && knobs().chain_supports && bytes != 0u;
    }
    bool has_inflight() const { return knobs().chain_busy; }
    bool wait_inflight(double, std::string* e) { return ev("chain.wait"), trouble().ok(e, "wait"); }
    void abort_split_inflight() { ev("chain.abort"); }
    bool kick_allreduce_async(uint64_t a, uint64_t b, size_t bytes, bool f32, ChainToken& t, std::string* e, double) {
        ev("chain.kick", a, b, bytes, f32);
        return t.active = trouble().ok(e, "kick");
    }
    bool finish_allreduce_async(ChainToken&, std::string* e, double) { return ev("chain.finish"), trouble().ok(e, "finish"); }
    bool allreduce_bf16(uint64_t a, uint64_t b, size_t n, double, std::string* e) {
        return ev("chain.sum", a, b, n), trouble().ok(e, "sum");
    }
};
struct Reduce {
    void abort() { ev("reduce.abort"); }
    bool all_reduce(uint32_t rank, void*, size_t n, banz::ReduceDtype, std::string* e) {
        return ev("reduce.sum", rank, n), trouble().ok(e, "sum");
    }
};
struct RouteWait {
    std::function<void(int32_t)> on_route_wait;
};

// The wide key search reads a real card: here it takes no launch.
struct NoWide {
    template <class R, class Entry>
    static bool read_lists(R&, const Entry&, int32_t, std::string*) { return true; }
    template <class R, class D, class Entry>
    static bool take(R&, D&, const ks::ActiveIdxLayerOps&, const ks::SlotAsk&, const Entry&, bool&, std::string*) { return true; }
};

template <class Kept>
struct RankOf {
    uint32_t                 rank = 0u;
    std::unique_ptr<Cfg>     cfg  = std::make_unique<Cfg>();
    Card                     card;
    MmeIdx                   mme_idx;
    MmeIndexer               mme_indexer;
    MmeAttn                  mme_attn;
    RouteWait                compact_moe;
    std::unique_ptr<Roce>    roce = std::make_unique<Roce>();
    ChainSum                 roce_ksob;
    std::unique_ptr<Reduce>  reduce = std::make_unique<Reduce>();
    Kept                     active_idx;
};
// The shared memory sum, by name before the core's own template.
template <class Kept>
bool shm_sum_ready(const RankOf<Kept>&) noexcept { return knobs().shm; }
template <class Kept>
bool shm_all_reduce(RankOf<Kept>& r, uint64_t va, size_t bytes, banz::ReduceDtype, std::string* e) {
    return ev("shm.sum", r.rank, va, bytes), trouble().ok(e, "shm");
}

// Three index layers: 1 searches in the block list, 2 and 3 do not; 3 has no work between score and sum in the plan.
struct Spec {
    struct { struct { uint32_t candidate_topk_blocks = 64u, num_heads = 4u, head_dim = 128u; } sparse_indexer; } attention;
    bool     is_index_source_layer(uint32_t l) const { return l >= 1u && l <= 3u; }
    bool     uses_candidates(uint32_t l) const { return l == 1u; }
    uint32_t compress_ratio(uint32_t l) const { return l == 3u ? 1u : 4u; }
};
struct Driver {
    struct Graph {
        Spec s;
        struct Options {
            ::ge::DsparkGraph dspark_graph = ::ge::DsparkGraph::Backbone;
        } o;
        const Spec& spec() const { return s; }
        Options     options() const {
            return {knobs().drafter ? ::ge::DsparkGraph::MtpDraft : ::ge::DsparkGraph::Backbone};
        }
    } g;
    struct Trace { std::vector<Rec> ops; } t;
    struct Registry {
        std::map<std::string, ::ge::TpcKernelSlot> slots;
        const ::ge::TpcKernelSlot* find(const std::string& n) const {
            const auto it = slots.find(n);
            return it == slots.end() ? nullptr : &it->second;
        }
    } reg;
    struct Executor {
        const Registry* r;
        const Registry& tpc_registry() const { return *r; }
    };
    act::ActivationPlan plan;
    size_t              range_end = 0u;

    const Graph&               graph() const { return g; }
    const Trace&               trace() const { return t; }
    const act::ActivationPlan& activation_plan() const { return plan; }
    Executor                   executor() const { return {&reg}; }
    const Registry&            registry() const { return reg; }
    size_t                     step_op_range_end() const { return range_end; }
    bool                       step_goes_on() const { return knobs().goes_on; }
};

inline constexpr uint32_t kSlots = 4096u;
inline constexpr uint64_t kArena = 0x100000000ull;

inline Rec record(int32_t layer, const char* op, uint32_t at) {
    Rec r;
    r.dispatch_idx    = at;
    r.layer_idx       = layer;
    r.op_kind         = std::string(op) == "idx_allreduce" ? banz::StepOpKind::ALLREDUCE_NIC : banz::StepOpKind::TPC;
    r.op_name         = op;
    r.tpc_kernel_name = std::string(op) == "idx_emit" ? std::string(::ge::kKeyListEmitKernel) : std::string("k_") + op;
    r.tpc_grid_x      = 24u;
    r.rows            = knobs().rows;
    return r;
}

inline void build_plan(Driver& d) {
    auto add = [&d](int32_t l, const char* op) {
        d.t.ops.push_back(record(l, op, static_cast<uint32_t>(d.t.ops.size())));
        const std::string name = d.t.ops.back().tpc_kernel_name;
        ::ge::TpcKernelSlot s;
        s.loaded = true, s.hbm_va = 0x9000u + d.reg.slots.size() * 256u, s.code_hash = 77u + d.reg.slots.size();
        d.reg.slots.emplace(name, s);
        if (name == ::ge::kKeyListEmitKernel) d.reg.slots.emplace(::ge::kKeyListSqueezeKernel, (s.hbm_va += 64u, s));
    };
    for (int32_t l = 0; l < 5; ++l) {
        add(l, "norm");
        if (l < 1 || l > 3) continue;
        for (const char* op : {"idx_wproj", "idx_score"}) add(l, op);
        if (l != 3) add(l, "q_rope");
        add(l, "idx_allreduce");
        if (l == 1) add(l, "idx_cand_select"), add(l, "idx_cand_emit");
        for (const char* op : {"idx_select", "idx_emit", "ffn"}) add(l, op);
    }
    d.plan.records.resize(d.t.ops.size());
    for (uint32_t l = 1u; l <= 3u; ++l) {
        act::PlannedBuffer b;
        b.bytes  = uint64_t(knobs().rows) * kSlots * 2u;
        b.offset = l * 0x100000u;
        d.plan.buffers.push_back(b);
    }
    for (const Rec& r : d.t.ops) {
        if (r.op_name != "idx_allreduce") continue;
        act::ParamBinding p;
        p.param  = "X";
        p.buffer = static_cast<uint32_t>(r.layer_idx - 1);
        d.plan.records[r.dispatch_idx].params.push_back(p);
    }
}

// The launch of a record: for a score its seven tensors (the scores last), else the scores and a row tensor. `stuck`: a
// score with a tensor that is not one member a row.
inline bool bind(const Rec& rec, ::ge::TpcLaunchParams& p, std::string* e) {
    if (!trouble().ok(e, "bind")) return false;
    const uint32_t kRows  = knobs().rows;
    const uint64_t scores = kArena + uint64_t(rec.layer_idx) * 0x100000u;
    auto two = [&p](uint64_t va, uint32_t a, uint32_t b) {
        p.tensors.push_back(::ge::make_tpc_tensor_2d(va, ::ge::kTpcDtBf16, a, b));
    };
    if (rec.op_name == "idx_score") {
        ::ge::BlockTpcTensor q = ::ge::make_tpc_tensor_2d(0x1000u, ::ge::kTpcDtBf16, 128u, 4u);
        q.dim_2_size           = kRows;
        p.tensors.push_back(q);
        two(0x2000u, 4u, knobs().stuck ? 3u : kRows), two(0x3000u, kRows, 1u), two(0x4000u, 16u, kRows), two(0x5000u, 128u, 8u),
            two(0x6000u, 64u, kRows);
    }
    two(scores, kSlots, kRows);
    p.tensors.back().padding_value = 3u;
    p.tensors.back().tensor_config |= 0x100u;
    if (rec.op_name == "idx_emit") p.grid_size[0] = 1u;
    if (rec.op_name != "idx_score") two(0x7000u, 16u, kRows);
    p.grid_size[1] = kRows;
    p.srfs         = {static_cast<uint32_t>(rec.layer_idx), 5u};
    return true;
}

using Inputs = std::map<std::string, std::vector<uint8_t>>;
inline std::vector<uint8_t> ints(const std::vector<int32_t>& v) {
    std::vector<uint8_t> b(v.size() * 4u);
    if (!v.empty()) std::memcpy(b.data(), v.data(), b.size());
    return b;
}

template <class Kept>
void set_rank(RankOf<Kept>& r) {
    const Knobs& k = knobs();
    r.rank         = k.rank;
    r.cfg->world   = k.world;
    r.cfg->indexer = k.indexer;
    if (!k.roce) r.roce.reset();
    ks::MmeIdxPlanIndex& mi = r.mme_idx.plan;
    mi.usable = mi.has_wproj_tmpl = true;
    mi.rows                       = 6u;
    for (int32_t l : {1, 2}) {
        mi.layer_mask[static_cast<size_t>(l)] = 1u;
        ks::MmeIdxLayerPlan lp;
        lp.layer_idx = l, lp.rows = k.rows, lp.has_wproj = l == 2 || k.wproj_1;
        lp.wproj_a_va = 0xa0u, lp.wproj_b_va = 0xb0u, lp.wproj_c_va = 0xc0u;
        lp.has_select = lp.has_emit = lp.has_cand_select = lp.has_cand_emit = true;
        mi.layers.emplace(l, lp);
    }
    ks::MmeIndexerPlanIndex& mmi = r.mme_indexer.plan;
    mmi.usable                   = true;
    mmi.rows                     = 7u;
    for (int32_t l : {1, 3}) {
        mmi.layer_mask[static_cast<size_t>(l)] = 1u;
        ks::MmeIndexerLayerPlan lp;
        lp.use_cand = l == 1 ? 1u : 0u;
        mmi.layers.emplace(l, lp);
    }
}

// The records through the hooks as the executor takes them.
inline bool walk(const Driver& d, const banz::LiveStepBuffers& b, const cs::CollectiveCb& cb, std::string* e) {
    const banz::StepOpHooks& h = b.op_hooks;
    for (const Rec& rec : d.t.ops) {
        ev(rec.op_name.c_str(), rec.layer_idx, h.skip && h.skip(rec), h.sync_after && h.sync_after(rec),
           h.async_after && h.async_after(rec), h.replace_pred && h.replace_pred(rec));
        if (h.skip && h.skip(rec)) continue;
        if (rec.op_name == "idx_allreduce") {
            if (!cb(rec, 0x1000u + rec.dispatch_idx, e)) return false;
            continue;
        }
        if (h.replace_pred && h.replace_pred(rec) && !h.replace_fn(rec, e)) return false;
        if (((h.sync_after && h.sync_after(rec)) || (h.async_after && h.async_after(rec))) && h.after && !h.after(rec, e)) {
            return false;
        }
    }
    return true;
}

}  // namespace key_index_fakes
