// SPDX-License-Identifier: Apache-2.0
#pragma once
// How the ranks of a crew add the experts' output in one step, hung on the executor's hooks for that step alone: the sum
// starts right behind the experts (over the mesh, or in the card's chain exchange) while the shared expert runs, and is
// finished at its own record; large prompt pieces may go at half the wire bytes; or it ends at the wire and its reader
// adds the parts (deferred_sums.hpp). No model: `R` is the caller's rank and `D` its step driver, read by field names,
// the ops' names and what the caller's switches say come in as fields.
// An ExpertSumStep lives as long as its step: the hooks and the collective point at it, and the caller puts the buffers'
// own hooks back before it goes.
#include "banz/core/exchange_early.hpp"
#include "banz/core/session/deferred_sums.hpp"
#include "banz/core/session/rank_sums.hpp"
#include "banz/core/session/step_hooks.hpp"
#include "banz/direct_roce_nic.hpp"
#include "banz/step_executor.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>

namespace banz::core::session {

// The plan's names of a layer's experts, in the order they run.
struct ExpertOps {
    std::string_view route;       // picks each row's experts; the last op where the experts run in a launch of their own
    std::string_view combine;     // adds a row's experts
    std::string_view send_after;  // the shared expert's op the second hop may follow
    std::string_view sum;         // over the ranks
};

struct ExpertSumFacts {
    size_t chain_min      = 0u;     // sums from it on the card's in chain exchange
    size_t shm_max        = 0u;     // sums up to it over the shared memory arena; 0: none
    size_t mesh_min       = 0u;     // smaller sums stay off the mesh
    size_t early_min      = 0u;     // sums from it may start behind the experts on the mesh
    bool   early          = false;  // the mesh may sum behind the experts
    bool   by_wire        = false;  // sums go from card to card at all
    bool   chain_async    = false;  // the chain exchange's launches need no drain before them
    bool   index_by_chain = false;  // it takes the key index's sums too
    bool   step_times     = false;  // each op of the step is timed: no sum overlaps another op
    void (*say_halved)(uint32_t rows, uint32_t hidden, size_t elems, bool early) = nullptr;  // once a rank 0
};

// Where each layer's sum starts early, worked out once a plan.
struct ExpertSumPlan {
    std::array<uint64_t, 128> va{};
    std::array<size_t, 128>   count{};       // elements on the mesh, bytes in the chain exchange
    std::array<uint32_t, 128> hidden{};      // the row width of a sum at half the wire bytes, 0: whole
    std::array<uint8_t, 128>  bf16{};
    std::array<uint32_t, 128> send_after{};  // the launch its second hop goes out behind, kExchangeNoSend: the finish
    bool                      any = false;

    ExpertSumPlan() { send_after.fill(kExchangeNoSend); }
    static bool at(const banz::OpDispatchRecord& rec, size_t& l) noexcept {
        l = static_cast<size_t>(rec.layer_idx);
        return rec.layer_idx >= 0 && l < 128u;
    }
    bool starts_behind(std::string_view op, const banz::OpDispatchRecord& rec) const noexcept {
        size_t l = 0u;
        return at(rec, l) && rec.op_name == op && va[l] != 0ULL;
    }
    bool sends_behind(std::string_view op, const banz::OpDispatchRecord& rec) const noexcept {
        size_t l = 0u;
        return at(rec, l) && rec.op_name == op && send_after[l] == rec.dispatch_idx;
    }
};

template <class R, class D, class Token, class Deferred>
struct ExpertSumStep {
    using Rec = banz::OpDispatchRecord;

    R&                         r;
    D&                         d;
    uint64_t                   arena;
    ExpertOps                  ops;
    ExpertSumFacts             facts;
    const ::ge::TpcKernelSlot* halver = nullptr;  // the two way cast of sums at half the wire bytes, nullptr: whole ones
    DeferredSums<R, D, Deferred> rx;              // lane kMixer is another sum of the layer, lane kExperts this one
    static constexpr size_t kMixer = 0u, kExperts = 1u;

    ExpertSumStep(R& rank, D& driver, uint64_t at, const ExpertOps& names, const ExpertSumFacts& f, DeferredLane mixer,
                  std::string_view reader)
        : r(rank), d(driver), arena(at), ops(names), facts(f),
          rx{rank, driver, at, f.chain_min, {mixer, DeferredLane{names.sum, {reader, {}}, true, true}}} {}
    ExpertSumStep(const ExpertSumStep&)            = delete;
    ExpertSumStep& operator=(const ExpertSumStep&) = delete;

    // The experts' sum of this plan ends at the wire, as far as is known before the step's parts are planned.
    bool reader_adds(const banz::LiveStepBuffers& bufs) const { return may_defer(bufs) && rx.fits(kExperts, true); }

    // Sums at half the wire bytes where they stand in the plan.
    void halve(CollectiveCb& cb) {
        if (halver == nullptr) return;
        cb = [this, inner = std::move(cb)](const Rec& rec, uint64_t token, std::string* e) {
            const act::PlannedBuffer* x = rec.op_name == ops.sum ? planned(rec) : nullptr;
            const uint32_t hidden = x != nullptr && is_floats(*x, facts.mesh_min) ? halved_width(x->bytes / 4u) : 0u;
            return hidden != 0u ? sum_halved(arena + x->offset, hidden, x->bytes / 4u, e) : inner(rec, token, e);
        };
    }

    // The sums the chain exchange takes need no drain before them. `index_mode`, `index_handled`: how the step's key
    // index sums a layer's scores (KeyIndexStep's chain_mode and handled).
    void sum_undrained(banz::LiveStepBuffers& bufs, const std::array<uint8_t, 128>& index_mode,
                       const std::array<uint8_t, 128>& index_handled, banz::StepOpHooks& saved, bool& wrapped) {
        if (!chain_ready()) return;
        keep_hooks(bufs, saved, wrapped);
        auto& pred = bufs.op_hooks.async_collective_pred;
        pred = [this, &index_mode, &index_handled, orig = std::move(pred)](const Rec& rec) {
            if (orig && orig(rec)) return true;
            if (rec.op_kind != banz::StepOpKind::ALLREDUCE_SHM && rec.op_kind != banz::StepOpKind::ALLREDUCE_NIC) return false;
            if (halver != nullptr && rec.op_name == ops.sum) return false;
            size_t l = 0u;
            if (rec.op_name == "idx_allreduce") {
                if (!facts.index_by_chain) return false;
                if (ExpertSumPlan::at(rec, l) && index_mode[l] != 0u) return true;
                if (ExpertSumPlan::at(rec, l) && index_handled[l] != 0u) return false;
            }
            const act::PlannedBuffer* x = planned(rec);
            return x != nullptr && x->bytes >= facts.chain_min && r.roce_ksob.supports_op(rec.op_name, x->dtype, x->bytes);
        };
    }

    // The sums that start right behind the experts. `moved`: the shared expert runs before them, nothing to overlap with
    // on the mesh; `split`: the chain exchange starts them early; `by_route`: the experts run in a launch behind the route.
    void start_early(banz::LiveStepBuffers& bufs, CollectiveCb& cb, bool moved, bool split, bool by_route,
                     banz::StepOpHooks& saved, bool& wrapped) {
        if (!moved && mesh_may_start()) start_on_mesh(bufs, cb, saved, wrapped);
        rx.last = last_allreduce(d.trace(), ops.sum);
        if (halver == nullptr && may_defer(bufs)) {
            for (const size_t lane : {kMixer, kExperts}) rx.on[lane] = rx.fits(lane, false);
        }
        kick = by_route ? ops.route : ops.combine;
        if (split && halver == nullptr && !facts.step_times && chain_ready()) start_on_chain(bufs, cb, by_route, saved, wrapped);
    }

    // The sums that end at the wire and the launches that read them (DeferredSums::hang_readers).
    template <class Readers>
    void leave_to_readers(banz::LiveStepBuffers& bufs, CollectiveCb& cb, Readers readers, banz::StepOpHooks& saved,
                          bool& wrapped) {
        if (!rx.on[kMixer] && !rx.on[kExperts]) return;
        keep_hooks(bufs, saved, wrapped);
        cb = [this, inner = std::move(cb)](const Rec& rec, uint64_t token, std::string* e) {
            const std::optional<bool> done = rx.sum(rec, /*busy=*/chain_sum.active, e);
            return done.has_value() ? *done : inner(rec, token, e);
        };
        rx.hang_readers(bufs, std::move(readers));
    }

    // After the step: a sum nobody finished is given up. False: there was one.
    bool end_chain_sum() {
        if (!chain_sum.active) return true;
        drop_chain_sum();
        return false;
    }
    bool end_mesh_sum() {
        if (!mesh_sum.handle.active || r.roce == nullptr) return true;
        drop_mesh_sum();
        return false;
    }

private:
    struct MeshSum {
        banz::AsyncFp32ArHandle handle{};
        int32_t                 layer  = -1;
        uint64_t                va     = 0ULL;
        uint32_t                hidden = 0u;  // 0: whole
    };
    MeshSum              mesh_sum{};
    Token                chain_sum{};
    const ExpertSumPlan* on_mesh  = nullptr;
    const ExpertSumPlan* on_chain = nullptr;
    std::string_view     kick;  // the op a chain sum starts behind

    static bool fail(std::string* e, const char* why) {
        if (e != nullptr) *e = why;
        return false;
    }
    bool give_up() {
        if (r.reduce != nullptr) r.reduce->abort();
        return false;
    }
    const act::PlannedBuffer* planned(const Rec& rec) const { return chain::collective_buffer(d.activation_plan(), rec); }
    static bool is_floats(const act::PlannedBuffer& x, size_t least) noexcept {
        return x.dtype == ::ge::kTpcDtFp32 && x.bytes >= least && x.bytes > 0u && x.bytes % sizeof(float) == 0u;
    }
    bool chain_ready() const { return r.roce_ksob.ready() && facts.chain_async && facts.by_wire; }
    bool chain_idle(std::string* e) { return !r.roce_ksob.has_inflight() || r.roce_ksob.wait_inflight(kMeshSumTimeoutMs, e); }
    bool may_defer(const banz::LiveStepBuffers& bufs) const { return rx.allowed(bufs, facts.by_wire && !facts.step_times); }

    // Plans are kept by the step driver, its arena and the caller's `kind`.
    template <class Takes>
    const ExpertSumPlan& plan_for(uint64_t kind, std::string_view behind, const Takes& takes) {
        const uint64_t key = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&d)) ^ arena ^ kind;
        const auto     it  = r.expert_sum_plans.find(key);
        if (it != r.expert_sum_plans.end()) return it->second;
        ExpertSumPlan            p;
        std::array<uint8_t, 128> seen{};
        for (const Rec& op : d.trace().ops) {
            size_t l = 0u;
            if (!ExpertSumPlan::at(op, l)) continue;
            if (op.op_name == behind) seen[l] = 1u;
            if (op.op_name != ops.sum || seen[l] == 0u) continue;
            const act::PlannedBuffer* x = planned(op);
            if (x == nullptr || !takes(op, *x, l, p)) continue;
            p.va[l] = arena + x->offset;
            p.any   = true;
        }
        return r.expert_sum_plans.emplace(key, std::move(p)).first->second;
    }

    // ---- At half the wire bytes: FP32 rows cast to a BF16 staging buffer, summed there, cast back ----

    uint32_t halved_width(size_t elems) const {
        const uint32_t rows = d.rows();
        if (rows == 0u || elems % rows != 0u) return 0u;
        const uint32_t hidden = static_cast<uint32_t>(elems / rows);
        return hidden >= 128u && hidden % 128u == 0u ? hidden : 0u;
    }
    bool cast(uint64_t va, uint32_t hidden, bool to_bf16, std::string* e) {
        return r.sum_cast.run_cast(r.card.dev(), *halver, va, hidden, d.rows(), to_bf16, e) || give_up();
    }
    bool cast_out(uint64_t va, uint32_t hidden, size_t elems, bool early, std::string* e) {
        if (!r.sum_cast.ensure_buffers(r.card, elems * sizeof(uint16_t), d.rows(), e)) return give_up();
        if (r.rank == 0u && !r.sum_cast.logged_active) {
            r.sum_cast.logged_active = true;
            if (facts.say_halved != nullptr) facts.say_halved(d.rows(), hidden, elems, early);
        }
        return cast(va, hidden, /*to_bf16=*/true, e) && chain_idle(e);
    }
    bool sum_halved(uint64_t va, uint32_t hidden, size_t elems, std::string* e) {
        if (!cast_out(va, hidden, elems, /*early=*/false, e)) return false;
        const uint64_t half = r.sum_cast.bf16_buf.dev_va;
        const bool     ok =
            r.roce_ksob.ready() && r.roce_ksob.supports_payload(elems * sizeof(uint16_t))
                ? r.roce_ksob.allreduce_bf16(half, half, elems, kMeshSumTimeoutMs, e)
                : r.roce->allreduce_device_bf16_deterministic_rank(r.rank, half, half, elems, kMeshSumTimeoutMs, e);
        return ok && cast(va, hidden, /*to_bf16=*/false, e);
    }

    // ---- On the mesh ----

    bool mesh_may_start() const {
        return facts.early && facts.by_wire && r.roce != nullptr && r.cfg != nullptr && r.cfg->world > 1u &&
               r.roce->active_backend() == banz::RoceBackendKind::DirectHblRoce &&
               (halver != nullptr ? r.roce->has_deterministic_reduce_hook() : r.roce->has_deterministic_reduce_fp32_hook());
    }
    void start_on_mesh(banz::LiveStepBuffers& bufs, CollectiveCb& cb, banz::StepOpHooks& saved, bool& wrapped) {
        const size_t floor = facts.shm_max > 0u ? facts.shm_max + 1u : 0u;
        const size_t least = std::max({facts.early_min, facts.mesh_min, floor});
        const uint64_t kind = static_cast<uint64_t>(facts.shm_max) ^ (halver != nullptr ? 0x1000000000000000ULL : 0ULL) ^
                              (r.roce_ksob.ready() ? 0x2000000000000000ULL : 0ULL);
        on_mesh = &plan_for(kind, ops.combine, [&](const Rec&, const act::PlannedBuffer& x, size_t l, ExpertSumPlan& p) {
            if (!is_floats(x, least)) return false;
            p.count[l]  = x.bytes / sizeof(float);
            p.hidden[l] = halver != nullptr ? halved_width(p.count[l]) : 0u;
            if (halver != nullptr) return p.hidden[l] != 0u;
            return x.bytes < facts.chain_min || !r.roce_ksob.supports_op(ops.sum, ::ge::kTpcDtFp32, x.bytes);
        });
        if (!on_mesh->any) return;
        keep_hooks(bufs, saved, wrapped);
        auto& h      = bufs.op_hooks;
        h.sync_after = [this, orig = std::move(h.sync_after)](const Rec& rec) {
            return (orig && orig(rec)) || on_mesh->starts_behind(ops.combine, rec);
        };
        h.after = [this, orig = std::move(h.after)](const Rec& rec, std::string* e) {
            return (!orig || orig(rec, e)) && (!on_mesh->starts_behind(ops.combine, rec) || start_mesh_sum(rec.layer_idx, e));
        };
        cb = [this, inner = std::move(cb)](const Rec& rec, uint64_t token, std::string* e) {
            const bool mine = mesh_sum.handle.active && rec.op_name == ops.sum && rec.layer_idx == mesh_sum.layer;
            return mine ? finish_mesh_sum(e) : inner(rec, token, e);
        };
    }
    bool start_mesh_sum(int32_t lid, std::string* e) {
        if (mesh_sum.handle.active) {
            drop_mesh_sum();
            return fail(e, "async ffn_allreduce: overlapping inflight handle");
        }
        const size_t l = static_cast<size_t>(lid), n = on_mesh->count[l];
        const MeshSum next{{}, lid, on_mesh->va[l], on_mesh->hidden[l]};
        if (next.hidden != 0u ? !cast_out(next.va, next.hidden, n, /*early=*/true, e) : !chain_idle(e)) return false;
        mesh_sum = next;
        if (next.hidden == 0u) {
            return r.roce->kick_allreduce_device_fp32_deterministic_rank(r.rank, next.va, next.va, n, kMeshSumTimeoutMs,
                                                                         &mesh_sum.handle, e);
        }
        const uint64_t half = r.sum_cast.bf16_buf.dev_va;
        return r.roce->kick_allreduce_device_bf16_deterministic_rank(r.rank, half, half, n, kMeshSumTimeoutMs,
                                                                     &mesh_sum.handle, e);
    }
    bool finish_mesh_sum(std::string* e) {
        const size_t   l     = static_cast<size_t>(mesh_sum.layer);
        const bool     whole = mesh_sum.hidden == 0u;
        const uint64_t src   = whole ? mesh_sum.va : r.sum_cast.bf16_buf.dev_va;
        if (on_mesh->va[l] != mesh_sum.va || src != mesh_sum.handle.src_va || on_mesh->count[l] != mesh_sum.handle.count) {
            drop_mesh_sum();
            return fail(e, whole ? "async ffn_allreduce: VA/count mismatch at finish"
                                 : "async ffn_allreduce (bf16): VA/count mismatch at finish");
        }
        if (whole) return r.roce->finish_allreduce_device_fp32_deterministic_rank(mesh_sum.handle, e);
        return r.roce->finish_allreduce_device_bf16_deterministic_rank(mesh_sum.handle, e) &&
               cast(mesh_sum.va, mesh_sum.hidden, /*to_bf16=*/false, e);
    }
    void drop_mesh_sum() {
        if (mesh_sum.hidden != 0u) return r.roce->abort_inflight_bf16_deterministic_rank(mesh_sum.handle);
        r.roce->abort_inflight_fp32_deterministic_rank(mesh_sum.handle);
    }

    // ---- In the chain exchange ----

    void start_on_chain(banz::LiveStepBuffers& bufs, CollectiveCb& cb, bool by_route, banz::StepOpHooks& saved,
                        bool& wrapped) {
        const uint64_t kind = static_cast<uint64_t>(facts.chain_min) ^ (by_route ? 0x4000000000000000ULL : 0x8000000000000000ULL);
        on_chain = &plan_for(kind, kick, [&](const Rec& op, const act::PlannedBuffer& x, size_t l, ExpertSumPlan& p) {
            const bool fp32 = x.dtype == ::ge::kTpcDtFp32;
            if ((!fp32 && x.dtype != ::ge::kTpcDtBf16) || x.bytes < facts.chain_min ||
                !r.roce_ksob.supports_op(ops.sum, x.dtype, x.bytes)) {
                return false;
            }
            p.count[l] = x.bytes;
            p.bf16[l]  = fp32 ? 0u : 1u;
            if (!rx.on[kExperts] && r.roce_ksob.sends_second_hop_early(fp32, x.bytes)) {
                p.send_after[l] = exchange_send_after(d.trace().ops, op.layer_idx, kick, ops.send_after, ops.sum);
            }
            return true;
        });
        if (!on_chain->any) return;
        keep_hooks(bufs, saved, wrapped);
        auto& h       = bufs.op_hooks;
        h.async_after = [this, orig = std::move(h.async_after)](const Rec& rec) {
            return (orig && orig(rec)) || on_chain->sends_behind(ops.send_after, rec) || on_chain->starts_behind(kick, rec);
        };
        h.after = [this, orig = std::move(h.after)](const Rec& rec, std::string* e) {
            if (orig && !orig(rec, e)) return false;
            if (on_chain->sends_behind(ops.send_after, rec)) {
                return r.roce_ksob.send_second_hop_async(chain_sum, e, kMeshSumTimeoutMs);
            }
            return !on_chain->starts_behind(kick, rec) || start_chain_sum(rec.layer_idx, e);
        };
        cb = [this, inner = std::move(cb)](const Rec& rec, uint64_t token, std::string* e) {
            if (!chain_sum.active || !on_chain->starts_behind(ops.sum, rec)) return inner(rec, token, e);
            Deferred*  out = rx.on[kExperts] ? &rx.parts[kExperts] : nullptr;
            const bool ok  = r.roce_ksob.finish_allreduce_async_maybe_defer(chain_sum, out, e, kMeshSumTimeoutMs);
            chain_sum.reset();
            return ok;
        };
    }
    bool start_chain_sum(int32_t lid, std::string* e) {
        if (chain_sum.active) {
            drop_chain_sum();
            return fail(e, "ksob split ffn_allreduce: overlapping inflight token");
        }
        const size_t   l       = static_cast<size_t>(lid);
        const uint64_t va      = on_chain->va[l];
        const bool     fp32    = on_chain->bf16[l] == 0u;
        const bool     is_last = lid == rx.last.ffn_layer;
        bool           staged  = false;
        const bool     leave   = rx.may_leave(is_last, true, on_chain->count[l] / sizeof(float), staged) &&
                                 rx.on[kExperts] && fp32;
        const bool ok = r.roce_ksob.kick_allreduce_async_maybe_defer(va, va, on_chain->count[l], fp32, leave, chain_sum, e,
                                                                     kMeshSumTimeoutMs);
        if (is_last) rx.last_count.note(chain_sum.is_deferred_reduce, staged);
        return ok;
    }
    void drop_chain_sum() {
        r.roce_ksob.abort_split_inflight();
        chain_sum.reset();
    }
};

}  // namespace banz::core::session
