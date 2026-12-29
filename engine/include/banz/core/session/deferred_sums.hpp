// SPDX-License-Identifier: Apache-2.0
#pragma once
// Sums of a step that end at the wire: the ranks' parts stay where the exchange put them and the op that reads the sum
// adds them in its own launch. A lane is one sum of the plan with its readers. No model: names and the readers' launches
// are the caller's, `R` is its rank and `D` its step driver, read by field names; `Deferred` is what the exchange says
// of parts it left (active, bank, is_bf16, rank_va).
#include "banz/core/chain/collective_buffer.hpp"
#include "banz/core/chain/kept_chains.hpp"
#include "banz/core/chain/launch_fields.hpp"
#include "banz/core/chain/part_ops.hpp"
#include "banz/core/last_sum.hpp"
#include "banz/core/session/rank_sums.hpp"
#include "banz/core/session/staged_chains.hpp"
#include "banz/core/session/step_hooks.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace banz::core::session {

// One sum and the ops that may read its parts; `alone`: a sum already under way or not read yet is left to the
// collective behind, else its parts are forgotten.
struct DeferredLane {
    std::string_view                sum;
    std::array<std::string_view, 2> readers{};
    bool                            fp32  = false;
    bool                            alone = false;

    bool read_by(std::string_view op) const noexcept { return !op.empty() && (op == readers[0] || op == readers[1]); }
    size_t elems(size_t bytes) const noexcept { return bytes / (fp32 ? sizeof(float) : sizeof(uint16_t)); }
};

// Where a plan has a lane's sum with its reader right behind it, in plan order: found once a plan and kept by the rank,
// because every step asks before its first launch and a plan of 48 rows has 24,482 records.
class SumPairs {
public:
    template <class D>
    const std::vector<uint32_t>& of(const D& d, const DeferredLane& lane) {
        const auto& ops = d.trace().ops;
        Kept&       k   = kept_[{&d, lane.sum}];
        if (k.ops == ops.data() && k.count == ops.size() && k.plan_gen == d.plan_gen()) return k.at;
        k = Kept{ops.data(), ops.size(), d.plan_gen(), {}};
        for (size_t o = 0u; o + 1u < ops.size(); ++o) {
            if (ops[o].op_name == lane.sum && lane.read_by(ops[o + 1u].op_name)) k.at.push_back(static_cast<uint32_t>(o));
        }
        return k.at;
    }

private:
    struct Kept {
        const banz::OpDispatchRecord* ops      = nullptr;
        size_t                        count    = 0u;
        uint64_t                      plan_gen = 0u;
        std::vector<uint32_t>         at;
    };
    std::map<std::pair<const void*, std::string_view>, Kept> kept_;
};

// What a reader's kept chain was built for: the plan and its arena, the layer, the lane, the bank its parts lie in (none:
// the whole sum) and the caller's form. The row buckets of a rank share one arena, so only the plan's address tells
// them apart: each part has bits of its own and is mixed in alone. XORed over one another, a layer's bit made up for a
// bit of the address and a bucket launched another bucket's chain.
struct ReaderChain {
    const void* plan  = nullptr;
    uint64_t    arena = 0u;
    int32_t     layer = 0;
    size_t      lane  = 0u;
    uint32_t    bank  = 0u;
    bool        parts = false, bf16 = false;
    uint64_t    form  = 0u;

    uint64_t key() const noexcept {
        const uint64_t place = (static_cast<uint64_t>(static_cast<uint32_t>(layer)) << 32u) | (static_cast<uint64_t>(lane) << 24u) |
                               (parts ? (1ULL << 17u) | bank : 0ULL) | (bf16 ? 1ULL << 16u : 0ULL);
        uint64_t       h     = part_ops::kSigSeed;
        for (const uint64_t v : {static_cast<uint64_t>(reinterpret_cast<uintptr_t>(plan)), arena, place, form}) {
            h = part_ops::mix_u64(h, v);
            h ^= h >> 32u;  // the high bits reach the low ones before the next part
        }
        return h;
    }
};

// The parts of ranks 1 to 3 behind a launch's tensors, each like `like`, which reads rank 0's.
template <class Deferred>
inline void add_rank_parts(::ge::TpcLaunchParams& tp, const ::ge::BlockTpcTensor& like, const Deferred& info) {
    for (uint32_t rank = 1u; rank < 4u; ++rank) {
        tp.tensors.push_back(like);
        set_tensor_va(tp.tensors.back(), info.rank_va[rank]);
    }
}

template <class R, class D, class Deferred>
struct DeferredSums {
    using Rec = banz::OpDispatchRecord;
    static constexpr size_t kLanes = 2u;

    R&                              r;
    D&                              d;
    uint64_t                        arena     = 0u;
    size_t                          chain_min = 0u;
    std::array<DeferredLane, kLanes> lanes{};
    std::array<Deferred, kLanes>    parts{};
    std::array<bool, kLanes>        on{};
    LastAllreduce                   last{};
    LastArCount                     last_count{};
    uint64_t                        reader_sizes = ~0ULL;  // bit n: a reader's name may be n long (mod 64)

    // Whether the crew and the plan let a sum end at the wire at all; `wanted`: what the caller's switches say.
    bool allowed(const banz::LiveStepBuffers& bufs, bool wanted) const {
        return wanted && r.roce_ksob.fused_reduce_enabled() && r.roce_ksob.ready() && !d.traces_batch_diff() &&
               r.cfg != nullptr && r.cfg->world == 4u && r.card.dev().is_open() && bufs.tpc_params_cb;
    }
    // A sum of lane `i` with its reader right behind it that the exchange can leave in parts. `first_only`: the plan's
    // first such pair answers for all.
    bool fits(size_t i, bool first_only) const {
        const auto& ops  = d.trace().ops;
        const auto& lane = lanes[i];
        for (const uint32_t o : r.sum_pairs.of(d, lane)) {
            const act::PlannedBuffer* x = buffer_of(lane, ops[o]);
            if (x != nullptr && r.roce_ksob.can_defer_reduce(lane.fp32, lane.elems(x->bytes), &parts[i])) return true;
            if (first_only) return false;
        }
        return false;
    }

    // Whether the sum of `elems` at the plan's end or before it may leave its parts; `staged`: its wire is a copy.
    bool may_leave(bool is_last, bool fp32, size_t elems, bool& staged) const {
        staged = r.roce_ksob.deferred_wire_staged(fp32, elems);
        return ksob_may_defer(is_last, staged);
    }

    // The step's collective: a lane's sum runs here; no value: it is none of theirs. `busy`: a sum of a lane that runs
    // alone is under way elsewhere.
    std::optional<bool> sum(const Rec& rec, bool busy, std::string* e) {
        for (size_t i = 0u; i < kLanes; ++i) {
            const DeferredLane& lane = lanes[i];
            if (!on[i] || rec.op_name != lane.sum || (lane.alone && (busy || parts[i].active))) continue;
            const act::PlannedBuffer* x = buffer_of(lane, rec);
            if (x == nullptr) continue;
            const size_t   n       = lane.elems(x->bytes);
            const uint64_t va      = arena + x->offset;
            const bool     is_last = rec.dispatch_idx == last.idx;
            bool           staged  = false;
            Deferred*      out     = may_leave(is_last, lane.fp32, n, staged) ? &parts[i] : nullptr;
            parts[i].reset();
            const bool ok = lane.fp32 ? r.roce_ksob.allreduce_fp32_maybe_defer(va, va, n, kMeshSumTimeoutMs, out, e)
                                      : r.roce_ksob.allreduce_bf16_maybe_defer(va, va, n, kMeshSumTimeoutMs, out, e);
            if (is_last) last_count.note(parts[i].active, staged);
            return ok;
        }
        return std::nullopt;
    }

    // The lane whose parts `rec` reads, kLanes: none.
    size_t lane_read(const Rec& rec) const noexcept {
        if (((reader_sizes >> (rec.op_name.size() % 64u)) & 1u) == 0u) return kLanes;  // most ops end here
        if (rec.op_kind != banz::StepOpKind::TPC) return kLanes;
        for (size_t i = 0u; i < kLanes; ++i) {
            if (on[i] && lanes[i].read_by(rec.op_name)) return i;
        }
        return kLanes;
    }
    bool reads(const Rec& rec) const noexcept { return lane_read(rec) < kLanes; }

    // Hangs the readers' own launches on `bufs`: they run in place of the planned op, never inside a chain. `Readers`:
    //   Form form(rec, lane, parts)            what else the launch depends on, with `key` its bits of the kept chain's key
    //   const TpcLaunchParams* whole(form)     a launch built elsewhere, nullptr: the record's own
    //   void aim(rec, lane, parts, form, tp)   the launch as it reads the parts
    template <class Readers>
    void hang_readers(banz::LiveStepBuffers& bufs, Readers readers) {
        reader_sizes = 0u;
        for (size_t i = 0u; i < kLanes; ++i) {
            if (!on[i]) continue;
            for (const std::string_view name : lanes[i].readers) reader_sizes |= 1ULL << (name.size() % 64u);
        }
        auto& h = bufs.op_hooks;
        if (h.expand_pred) {
            h.expand_pred = [this, orig = std::move(h.expand_pred)](const Rec& rec) { return !reads(rec) && orig(rec); };
        }
        h.replace_async_pred = [this, pred = h.replace_pred, orig = std::move(h.replace_async_pred)](const Rec& rec) {
            return reads(rec) || (pred && pred(rec) && orig && orig(rec));
        };
        h.replace_fn = [this, &bufs, readers = std::move(readers), pred = h.replace_pred,
                        orig = std::move(h.replace_fn)](const Rec& rec, std::string* e) -> bool {
            const size_t lane = lane_read(rec);
            if (lane == kLanes) return pred && orig && orig(rec, e);
            return launch_reader(rec, lane, bufs, readers, e);
        };
        h.replace_pred = [this, orig = std::move(h.replace_pred)](const Rec& rec) { return reads(rec) || (orig && orig(rec)); };
    }

private:
    const act::PlannedBuffer* buffer_of(const DeferredLane& lane, const Rec& rec) const {
        const act::PlannedBuffer* x = chain::collective_buffer(d.activation_plan(), rec);
        const bool fits = x != nullptr && x->dtype == (lane.fp32 ? ::ge::kTpcDtFp32 : ::ge::kTpcDtBf16) &&
                          x->bytes >= chain_min && r.roce_ksob.supports_op(rec.op_name, x->dtype, x->bytes);
        return fits ? x : nullptr;
    }

    uint64_t reader_key(const Rec& rec, size_t lane, const Deferred& info, uint64_t form) const noexcept {
        return ReaderChain{&d, arena, rec.layer_idx, lane, info.bank, info.active, info.is_bf16, form}.key();
    }

    template <class Readers>
    bool launch_reader(const Rec& rec, size_t lane, const banz::LiveStepBuffers& bufs, const Readers& readers,
                       std::string* e) {
        auto& dev  = r.card.dev();
        auto& kept = r.reader_chains;
        kept.follow_kernels(dev);
        const Deferred info = std::exchange(parts[lane], Deferred{});
        const auto     form = readers.form(rec, lane, info);
        const uint64_t key  = reader_key(rec, lane, info, form.key);
        if (const auto it = kept.chains.find(key); it != kept.chains.end()) return kept.launch_kept(dev, it->second, e);
        const ::ge::TpcKernelSlot* k = d.registry().find(rec.tpc_kernel_name);
        if (k == nullptr || !k->loaded || k->hbm_va == 0ULL) {
            if (e != nullptr) *e = "direct_rx: missing loaded kernel slot for " + rec.tpc_kernel_name;
            return false;
        }
        std::vector<::ge::ChainOpSpec> ops(1u);
        ::ge::TpcLaunchParams&         tp = ops[0].tpc;
        if (const ::ge::TpcLaunchParams* whole = readers.whole(form); whole != nullptr) {
            tp = *whole;
        } else {
            chain::put_kernel(tp, *k);
            if (!bufs.tpc_params_cb(rec, tp, e)) return false;
        }
        readers.aim(rec, lane, info, form, tp);
        ops[0].engine_group = ::ge::kScalGroupTpc;
        ops[0].wait_before  = ::ge::ChainBarrierMode::kNone;
        ops[0].signal_after = true;
        ::ge::ChainBuildOptions opts{};
        opts.in_chain_sob_reset           = true;
        opts.enable_qman_delta_compaction = false;
        opts.enable_qman_compaction       = true;
        return kept.prepare_and_launch(dev, key, ops, opts, e);
    }
};

}  // namespace banz::core::session
