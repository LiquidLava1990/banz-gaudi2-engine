// The front of every Qwen4 MoE FFN (router scores, expert pick, shared expert, input quant) planned from the graph spec
// by the core's planned job (banz/core/chain/planned_job.hpp). BANZ_QWEN4_PLANNED_MOE_FRONT names the spec; unset or
// empty: the hand written launches of banz_qwen4_direct_decode.hpp, unchanged.
#pragma once

#include "banz/core/chain/moe_front_job.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <string>

namespace banz::qwen4 {

inline std::string qwen4_planned_moe_front_env() {
    const char* v = std::getenv("BANZ_QWEN4_PLANNED_MOE_FRONT");
    return v != nullptr ? std::string(v) : std::string();
}

// The numbers the engine built its weights, templates and SRAM layout with.
struct Qwen4FrontDims {
    uint32_t hidden       = 0u;
    uint32_t experts      = 0u;
    uint32_t top_k        = 0u;
    uint32_t shared_inter = 0u;
    float    routed_scale = 1.0f;
};

// The two forms at one row count: split, and joined for a layer whose router and shared gate/up weights are adjacent.
struct Qwen4FrontJobs {
    std::unique_ptr<core::chain::PlannedJob> split;
    std::unique_ptr<core::chain::PlannedJob> joined;
    uint64_t                                 launches = 0u;  // planned launches put into chains
};

class Qwen4PlannedFront {
public:
    // False with the reason when the spec does not load or is not the engine's model.
    bool load(const std::string& path, const Qwen4FrontDims& d, std::string* err) {
        std::string why;
        if (!::ge::ModelGraphSpec::load_file(path, spec_, &why)) return refuse(path, why, err);
        const ::ge::MoeSpec& moe = spec_.ffn.moe;
        if (spec_.hidden_size != d.hidden) return refuse(path, differ("hidden size", spec_.hidden_size, d.hidden), err);
        if (moe.n_routed_experts != d.experts) return refuse(path, differ("experts", moe.n_routed_experts, d.experts), err);
        if (moe.num_experts_per_tok != d.top_k) return refuse(path, differ("top k", moe.num_experts_per_tok, d.top_k), err);
        const uint32_t shared = ::ge::moe_shared_width(moe);
        if (shared != d.shared_inter) return refuse(path, differ("shared width", shared, d.shared_inter), err);
        if (std::fabs(moe.routed_scaling_factor - static_cast<double>(d.routed_scale)) > 1e-6) {
            return refuse(path, "another routed scale", err);
        }
        std::fprintf(stderr, "[PLANNED_JOB] on: moe_front from %s, model %s\n", path.c_str(), spec_.model_id.c_str());
        return true;
    }

    // The jobs at `rows` live rows, planned once; nullptr with the reason when the plan refuses.
    Qwen4FrontJobs* at(uint32_t rows, std::string* err) {
        const auto it = by_rows_.find(rows);
        if (it != by_rows_.end()) return &it->second;
        Qwen4FrontJobs jobs;
        jobs.split  = plan(rows, false, err);
        jobs.joined = jobs.split != nullptr ? plan(rows, true, err) : nullptr;
        if (jobs.joined == nullptr) return nullptr;
        return &by_rows_.emplace(rows, std::move(jobs)).first->second;
    }

    uint64_t launches() const noexcept {
        uint64_t n = 0u;
        for (const auto& [rows, jobs] : by_rows_) n += jobs.launches;
        return n;
    }

private:
    static bool refuse(const std::string& path, const std::string& why, std::string* err) {
        if (err != nullptr) *err = "planned MoE front (" + path + "): " + why;
        return false;
    }
    static std::string differ(const char* what, uint32_t spec, uint32_t engine) {
        return std::string(what) + " " + std::to_string(spec) + " in the spec, " + std::to_string(engine) + " in the engine";
    }
    std::unique_ptr<core::chain::PlannedJob> plan(uint32_t rows, bool joined, std::string* err) const {
        core::chain::JobSpec job;
        if (!core::chain::moe_front_job(spec_, rows, joined, job, err)) return nullptr;
        return core::chain::PlannedJob::make(spec_, job, err);
    }

    ::ge::ModelGraphSpec               spec_{};
    std::map<uint32_t, Qwen4FrontJobs> by_rows_;
};

}  // namespace banz::qwen4
