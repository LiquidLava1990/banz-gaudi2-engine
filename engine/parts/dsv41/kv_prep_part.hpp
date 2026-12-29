// DeepSeek's fused KV prep overlay as a registered per record part (step 9 of the common step builder). The fused
// plan (KvPrepFusedCache::plan_for, addons/dsv41/runner/banz_dsv41_kv_prep_fused.hpp) stays the module's; this part only stands in
// for its hand hook: it claims the records the bound plan of each rank fuses or absorbs (PartClaim::per_record and
// select), and builds each record's op with the hook's own emitter (RopeQuantAction::emit), so the step holds
// the same chain ops. Every rank's executor shares the part; each rank binds its own plan. The part sets no chain
// build options of its own.
#pragma once

#include "banz/core/parts_registry.hpp"
#include "banz/step_executor.hpp"
#include "banz_dsv41_kv_prep_fused.hpp"

#include <cstdint>
#include <limits>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

namespace banz::parts::dsv41 {

class KvPrepFusedPart final : public ::banz::core::ChainPart {
public:
    static constexpr const char* kName = "dsv41_kv_prep_fused";

    // The op names the fused plan may take: the KV triple and the attention output pair.
    static std::vector<std::string> op_names() {
        namespace d = ::banz::dsv41;
        return {d::kKvPrepNormOpName, d::kKvPrepRopeOpName, d::kKvPrepQuantOpName, d::kAttnORopeInvOpName,
                d::kAttnOQuantOpName};
    }

    std::string_view       name() const override { return kName; }
    ::banz::core::PartBounds bounds() const override { return {}; }

    ::banz::core::Refusal refuse(const ::banz::core::StepShape& shape) const override {
        if (plan_of(shape.layout.rank) == nullptr) {
            return {"no fused KV prep plan bound for rank " + std::to_string(shape.layout.rank)};
        }
        return {};
    }

    bool build(const ::banz::core::StepShape& shape, std::vector<::ge::ChainOpSpec>& out, std::string* err) override {
        const ::banz::dsv41::KvPrepFusedPlanIndex* plan = plan_of(shape.layout.rank);
        const ::banz::dsv41::KvPrepAction*         act =
            plan != nullptr && shape.record != nullptr ? plan->find(*shape.record) : nullptr;
        if (act == nullptr) {
            if (err != nullptr) *err = "no fused KV prep action for this record on rank " +
                                       std::to_string(shape.layout.rank);
            return false;
        }
        uint64_t sig  = 0u;  // StepExecutor mixes the ops this part builds into the segment signature itself
        uint8_t  last = 0u;
        act->emit(shape.prev_group, out, sig, last);
        return true;
    }

    // `plan` (kept by the caller while steps run, nullptr to unbind) for `rank`'s steps from now on.
    void bind(uint32_t rank, const ::banz::dsv41::KvPrepFusedPlanIndex* plan) {
        const std::lock_guard<std::mutex> lock(use_lock());
        if (plans_.size() <= rank) plans_.resize(static_cast<size_t>(rank) + 1u, nullptr);
        plans_[rank] = plan;
    }

    // Whether `rank`'s bound plan fuses or absorbs `rec`.
    bool holds(uint32_t rank, const ::banz::OpDispatchRecord& rec) const {
        const std::lock_guard<std::mutex> lock(use_lock());
        const ::banz::dsv41::KvPrepFusedPlanIndex* plan = plan_of(rank);
        return plan != nullptr && plan->find(rec) != nullptr;
    }

    // `rank`'s claim: each record its bound plan takes, one run a record, over every layer.
    ::banz::core::PartClaim claim(uint32_t rank) const {
        ::banz::core::PartClaim c;
        c.layer_begin = 0;
        c.layer_end   = std::numeric_limits<int32_t>::max();
        c.op_names    = op_names();
        c.per_record  = true;
        c.select      = [this, rank](const ::banz::OpDispatchRecord& rec) { return holds(rank, rec); };
        return c;
    }

private:
    // Callers hold use_lock (StepExecutor holds it around refuse and build).
    const ::banz::dsv41::KvPrepFusedPlanIndex* plan_of(uint32_t rank) const noexcept {
        return rank < plans_.size() ? plans_[rank] : nullptr;
    }

    std::vector<const ::banz::dsv41::KvPrepFusedPlanIndex*> plans_;
};

}  // namespace banz::parts::dsv41
