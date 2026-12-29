// Hook points of the serve loop's scheduler calls (BatchLoop, banz/core/serve/batch_loop.hpp): a second scheduler
// sees every call the loop makes on its BatchScheduler and may hand back the plan the step runs. The loop holds a
// pointer; nullptr (the default) is off and every chain and decision stays as before the hooks existed. A runner's
// core switch (BANZ_CORE_SCHED) is the implementation; this header carries no scheduler code, so the serve loop and
// every tool that includes it link nothing new.
#pragma once

#include "banz/core/serve/batch_sched.hpp"

#include <cstdint>
#include <vector>

namespace banz::core::serve {

// One writing chat's rows this step: the anchor and the drafts the loop reserves for it.
struct WriterRows {
    uint32_t slot = 0u;
    uint32_t rows = 1u;
};

struct AdmitCall {
    uint64_t           req    = 0u;
    uint32_t           prompt = 0u;
    uint32_t           max    = 0u;
    uint32_t           hint   = 0u;
    int32_t            aff    = -1;
    uint32_t           resume = 0u;
    sched::AdmitStatus status = sched::AdmitStatus::kOk;
    uint32_t           slot   = 0u;  // valid for kOk
};

class SchedHooks {
public:
    virtual ~SchedHooks() = default;
    virtual void on_admit(const AdmitCall& call)                  = 0;
    virtual void on_cancel(uint64_t req, bool ok)                 = 0;
    virtual void on_release(uint32_t slot)                        = 0;
    virtual void on_decode(uint32_t slot)                         = 0;
    virtual void on_piece(uint32_t slot, uint32_t tokens)         = 0;
    virtual void on_token(uint32_t slot, bool eos, sched::FinishKind finish) = 0;
    // The loop's own plan and its writers' rows; returns the plan the step runs (the same one unless the hooks
    // decide). `table` is the loop's slot table after the plan.
    virtual sched::StepPlan on_plan(sched::StepPlan plan, const std::vector<WriterRows>& writers,
                                    const sched::BatchScheduler& table) = 0;
};

}  // namespace banz::core::serve
