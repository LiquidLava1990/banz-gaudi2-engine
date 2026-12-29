// SPDX-License-Identifier: Apache-2.0
#pragma once
// The launches around a dense FP8 GEMM taken into its neighbours, any model: a TPC op before the GEMM that writes its
// output as FP8 rows with scales at once (no quant launch), or one behind it that rescales while it reads (no rescale
// launch). The model's planner finds the pairs and builds the neighbours' launches; this keeps them by dispatch index,
// answers for them in the step's hooks and tells each GEMM what to leave out. Header only, no switch.
#include "banz/core/chain/act_readers.hpp"
#include "banz/core/chain/hook_part.hpp"
#include "banz/core/chain/part_ops.hpp"
#include "banz/core/ffn/dense_fp8_gemms.hpp"
#include "banz/step_executor.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace banz::core::ffn {

// A TPC op whose launch the plan replaces; `absorb`: its work moved into the op before, it runs no launch at all.
struct SkipQuantProducer {
    bool                  active       = false;
    bool                  absorb       = false;
    int32_t               layer_idx    = -1;
    uint64_t              op_name_hash = 0ULL;
    uint64_t              sig          = 0ULL;
    ::ge::TpcLaunchParams tpc{};
};

// A GEMM that leaves out its quant, its rescale or both.
struct SkipQuantConsumer {
    bool     active            = false;
    bool     skip_input_quant  = false;
    bool     skip_post_rescale = false;
    int32_t  layer_idx         = -1;
    uint64_t op_name_hash      = 0ULL;
    uint64_t a_f8_va           = 0ULL;
    uint64_t row_scale_va      = 0ULL;
};

struct QuantSkipPlan {
    bool                           attempted       = false;
    bool                           usable          = false;
    uint64_t                       epoch           = 0ULL;  // the card's kernels
    uint64_t                       df8_epoch       = 0ULL;  // the FP8 weights
    uint32_t                       rows            = 0u;
    uint32_t                       fused_consumers = 0u;    // quant launches left out
    ::ge::DirectScalCard*          dev             = nullptr;
    std::vector<SkipQuantProducer> producers;  // by dispatch index
    std::vector<SkipQuantConsumer> consumers;

    static uint64_t hash_name(std::string_view s) noexcept { return part_ops::hash_text(s); }

    void size_for(size_t dispatches) {
        producers.resize(dispatches);
        consumers.resize(dispatches);
    }

    const SkipQuantProducer* find_producer(const OpDispatchRecord& rec) const noexcept { return held(producers, rec); }
    const SkipQuantConsumer* find_consumer(const OpDispatchRecord& rec) const noexcept { return held(consumers, rec); }

    // `rec` runs `tpc` instead of its own launch. `tag` tells the kinds of replacement apart in the chain's signature.
    void produce(const OpDispatchRecord& rec, uint64_t tag, ::ge::TpcLaunchParams tpc) {
        SkipQuantProducer p{true, false, rec.layer_idx, hash_name(rec.op_name), 0ULL, {}};
        p.sig = part_ops::hash_tpc_launch(part_ops::mix_u64(tag, rec.dispatch_idx), tpc, part_ops::mix_sizes_3d);
        p.tpc = std::move(tpc);
        producers[rec.dispatch_idx] = std::move(p);
    }

    // `rec` runs nothing: the op before it did its work.
    void absorb(const OpDispatchRecord& rec, uint64_t tag) {
        producers[rec.dispatch_idx] = {true, true, rec.layer_idx, hash_name(rec.op_name),
                                       part_ops::mix_u64(tag, rec.dispatch_idx), {}};
    }

    // `rec` reads its input as FP8 rows at `a_f8_va` with their scales: no quant launch of its own.
    void feed(const OpDispatchRecord& rec, uint64_t a_f8_va, uint64_t row_scale_va) {
        consumers[rec.dispatch_idx] = {true, true, false, rec.layer_idx, hash_name(rec.op_name), a_f8_va, row_scale_va};
        ++fused_consumers;
    }

    // The op behind `rec` rescales; without a fed input its own quant writes the scales to `row_scale_va`.
    void leave_rescale(const OpDispatchRecord& rec, uint64_t row_scale_va) {
        SkipQuantConsumer& c = consumers[rec.dispatch_idx];
        if (!c.active) c = {true, false, false, rec.layer_idx, hash_name(rec.op_name), 0ULL, row_scale_va};
        c.skip_post_rescale = true;
    }

    // Tells the GEMM `rec` what to leave out.
    bool apply_to_dispatch(const OpDispatchRecord& rec, DenseFp8Gemms::DispatchArgs& da) const noexcept {
        const SkipQuantConsumer* c = find_consumer(rec);
        if (c == nullptr) return false;
        if (c->skip_input_quant) {
            da.skip_input_quant = true;
            da.a_f8_va          = c->a_f8_va;
        }
        if (c->skip_input_quant || c->row_scale_va != 0ULL) da.row_scale_va = c->row_scale_va;
        if (c->skip_post_rescale) da.skip_post_rescale = true;
        return true;
    }

private:
    template <class Held>
    const Held* held(const std::vector<Held>& all, const OpDispatchRecord& rec) const noexcept {
        if (!usable || rec.dispatch_idx >= all.size()) return nullptr;
        const Held& h = all[rec.dispatch_idx];
        return h.active && h.layer_idx == rec.layer_idx && h.op_name_hash == hash_name(rec.op_name) ? &h : nullptr;
    }
};

// A producer's readers, asked before its output becomes FP8 rows of width `k` in [f8_va, f8_va + f8_bytes).
struct ReaderCheck {
    uint64_t a_va     = 0ULL;  // where they read today
    uint32_t k        = 0u;
    uint64_t f8_va    = 0ULL;
    uint64_t f8_bytes = 0ULL;
};

// The first reader's weight when every op of `readers` is a dense FP8 GEMM on the whole step that nobody claims or
// feeds yet and whose output does not lie on the FP8 rows; else null. `claimed(rec)`: another part runs it.
template <class Ops, class Addrs, class Claimed>
const DenseWeightEntry* readers_take_fp8(const DenseFp8Weights& weights, const QuantSkipPlan& plan, const Ops& ops,
                                         const std::vector<size_t>& readers, const ReaderCheck& want,
                                         const Addrs& mme_addrs, const Claimed& claimed) {
    const DenseWeightEntry* first = nullptr;
    for (size_t r : readers) {
        const OpDispatchRecord& rec = ops[r];
        if (rec.op_kind != StepOpKind::MME || rec.rmw_fused || rec.layer_idx < 0 || claimed(rec)) return nullptr;
        if (rec.dispatch_idx >= plan.consumers.size() || plan.consumers[rec.dispatch_idx].active) return nullptr;
        const DenseWeightEntry* we = weights.find(rec.layer_idx, rec.op_name);
        if (we == nullptr || we->k != want.k) return nullptr;
        if (rec.mme_shape.m > 0u && rec.mme_shape.m != plan.rows) return nullptr;
        uint64_t    a_va = 0ULL, c_va = 0ULL;
        std::string err;
        if (!mme_addrs(rec, a_va, c_va, &err) || a_va != want.a_va || c_va == 0ULL) return nullptr;
        const uint64_t c_bytes = uint64_t(plan.rows) * uint64_t(we->n) * sizeof(uint16_t);
        if (part_ops::ranges_overlap(c_va, c_bytes, want.f8_va, want.f8_bytes)) return nullptr;
        if (first == nullptr) first = we;
    }
    return first;
}

// Puts the plan's producers into the step's hooks, in the chain or alone. Before the hooks of the GEMMs themselves, so
// that a producer never breaks the chain. The plan must outlive the step.
inline void install_quant_skip_hooks(StepOpHooks& hooks, const QuantSkipPlan& plan, StepOpHooks& saved, bool& wrapped) {
    if (!plan.usable) return;
    save_hooks_once(hooks, saved, wrapped);
    const QuantSkipPlan* p = &plan;
    add_part_hooks<HookOrder::kPartFirst>(
        hooks, "dense_fp8 skip_in_quant", [p](const OpDispatchRecord& rec) { return p->find_producer(rec); },
        [](const SkipQuantProducer* prod, const OpDispatchRecord&, const HookChainOut& out, std::string*) {
            if (prod->absorb) {
                out.last_group = out.prev_group;
                out.seg_sig    = part_ops::mix_u64(out.seg_sig, prod->sig);
            } else {
                part_ops::add_tpc_op(prod->tpc, prod->sig, out.prev_group, out.ops, out.seg_sig, out.last_group);
            }
            return true;
        },
        [p](const SkipQuantProducer* prod, const OpDispatchRecord&, std::string* err) {
            if (prod->absorb) return true;
            if (p->dev == nullptr || !p->dev->is_open()) {
                if (err != nullptr) *err = "dense_fp8 skip_in_quant: device unavailable for replace_fn";
                return false;
            }
            return p->dev->launch_tpc_sync(prod->tpc, nullptr, err);
        });
}

}  // namespace banz::core::ffn
