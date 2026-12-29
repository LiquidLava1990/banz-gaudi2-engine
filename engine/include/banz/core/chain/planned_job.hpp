// Core step chain: one job of a step planned from the model's spec, as launches of an engine's own chain. LayerGraph
// lowers the spec, StepExecutor plans the step over it, the activation plan names what every launch of the job reads
// and writes and the binder rules fill its tensors, values and index space. The engine gives addresses, kernels,
// matrix templates and slots (JobPorts); the waits follow from the memory each launch touches (launch_deps.hpp), so
// launches that do not depend on each other run side by side, as in a hand written chain. Model free: a job is a list
// of record names and a route table (JobSpec).
#pragma once

#include "banz/activation_plan.hpp"
#include "banz/core/chain/chain_ops.hpp"
#include "banz/core/chain/launch_deps.hpp"
#include "banz/layer_graph.hpp"

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace banz::core::chain {

struct JobSpec {
    std::string              name;
    uint32_t                 rows     = 0u;                       // live rows of the step
    uint32_t                 cards    = 1u;                       // a card count the spec supports; rank 0 is planned
    ::ge::LayerJob           lowering = ::ge::LayerJob::kWhole;   // the graph the records come from
    std::vector<std::string> ops;                                 // the job's records of one layer, by name
    act::RouteTable          routes;
    std::vector<std::string> entry;                               // buffers filled before the job starts
};

// Slot bits by buffer name: the launches a reader of that buffer waits for.
using JobWaits = std::map<std::string, uint32_t, std::less<>>;

// One layer's side of a job. An address of 0, a missing kernel or a missing template refuses the job by name.
struct JobPorts {
    std::function<uint64_t(std::string_view buffer)>                             buffer;
    std::function<uint64_t(std::string_view op, std::string_view param)>         weight;  // "B" of a matrix launch
    std::function<const ::ge::MmeDescriptorTemplate*(std::string_view op)>       gemm;    // rows may be padded
    std::function<TpcKernelRef(std::string_view kernel)>                         kernel;
    std::function<int32_t(bool mme)>                                             slot;    // the chain's next slot
    JobWaits                                                                     ready;   // every entry buffer's waits
    uint64_t                                                                     sentinel_va_base = 0ULL;
};

class PlannedJob {
public:
    // Plans `job` over the first layer of `spec` that has all its records; nullptr with the reason in `err`.
    static std::unique_ptr<PlannedJob> make(const ::ge::ModelGraphSpec& spec, const JobSpec& job, std::string* err);

    PlannedJob(const PlannedJob&)            = delete;
    PlannedJob& operator=(const PlannedJob&) = delete;

    // Appends the job's launches for one layer to `ops` and puts what the job made into `made`. False with the reason
    // in `err`: `ops` and `made` stay as they were.
    bool emit(const JobPorts& ports, std::vector<::ge::ChainOpSpec>& ops, JobWaits& made, std::string* err) const;

    size_t launches() const noexcept { return trace_.ops.size(); }

private:
    struct Emission;

    PlannedJob() = default;
    bool plan(const ::ge::ModelGraphSpec& spec, const JobSpec& job, std::string* err);
    bool select(const StepExecTrace& step, const JobSpec& job, std::string* err);
    bool place(const JobPorts& ports, Emission& e, std::string* err) const;
    bool add_gemm(const OpDispatchRecord& rec, Emission& e, std::string* err) const;
    bool add_tpc(const OpDispatchRecord& rec, Emission& e, std::string* err) const;

    std::string              name_;
    std::vector<std::string> entry_;
    ::ge::LayerGraph         graph_;
    StepExecTrace            trace_;  // the job's records only
    act::ActivationPlan      plan_;
};

}  // namespace banz::core::chain
