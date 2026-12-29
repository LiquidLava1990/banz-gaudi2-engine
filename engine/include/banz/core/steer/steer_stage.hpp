// Common core: steering inside the launch that ends a layer (BANZ_CORE_STEER). A step that runs as prepared chains
// starts the next layer with one stage launch: the block's summed output scattered into the four streams, their mean
// square, the collapse and the norm. Steering belongs between the scatter and all the rest, so the stage kernel has a
// steered build (kStageKernelName) that takes the direction, the gate row, the flags and the strength as well: no
// launch is added, and a row whose gate is 0 keeps the bytes of the plain stage (kernels/tests/steer_stage).
//
// It carries one rule a layer without a probe, on four streams of at most kStageMaxHidden values. Any other plan
// answers with the reason (stage_refusal) and the caller keeps the step form that takes launches of their own.
#pragma once

#include "banz/core/steer/steer_hook.hpp"

#include <string>

namespace banz::core::steer {

inline constexpr const char* kStageKernelName = "banz_hc_stage_steer_q32_bf16";
inline constexpr uint32_t    kStageMaxHidden  = 5120u;
inline constexpr size_t      kStageTensors    = 10u;  // the plain stage without peer rows; those are its 11th
inline constexpr size_t      kStageScalars    = 3u;

// Why a stage launch cannot carry the rules of `layer`, or empty.
inline std::string stage_refusal(const Plan& plan, uint32_t layer) {
    const ModelShape& s  = plan.shape();
    const std::string at = "layer " + std::to_string(layer) + ": ";
    if (plan.rules(layer).size() != 1u) return at + std::to_string(plan.rules(layer).size()) + " rules, the stage launch takes one";
    if ((plan.rules(layer).front().k.flags & (kFlagProbe | kFlagRamp)) != 0u) return at + "a probe has no stage form";
    if (s.hc_streams != 4u || s.hidden > kStageMaxHidden || s.hidden % 256u != 0u)
        return at + std::to_string(s.hc_streams) + " streams of " + std::to_string(s.hidden) + " values do not fit the stage kernel";
    return {};
}

// `stage`, the plain stage launch that scatters the output of `layer` for `groups` rows, as its steered build. The
// launch is left alone when this returns false.
inline bool steer_stage(const part_launch::KernelRef& kernel, const Plan& plan, const CardTables& t, uint32_t layer,
                        uint32_t groups, ::ge::TpcLaunchParams& stage, std::string* err) {
    using namespace banz::core::chain;
    if (!kernel.valid()) return steer_fail(err, std::string("kernel ") + kStageKernelName + " is not loaded");
    if (const std::string no = stage_refusal(plan, layer); !no.empty()) return steer_fail(err, no);
    const ModelShape& s = plan.shape();
    if (groups == 0u || groups > s.max_groups) return steer_fail(err, std::to_string(groups) + " row groups");
    const bool peers = stage.tensors.size() == kStageTensors + 1u;
    if ((!peers && stage.tensors.size() != kStageTensors) || stage.srfs.size() != kStageScalars)
        return steer_fail(err, "layer " + std::to_string(layer) + " does not end in a stage launch");
    const Rule& r = plan.rules(layer).front();
    if (!peers) stage.tensors.push_back(::ge::BlockTpcTensor(stage.tensors[1]));  // the peers' place, not read
    stage.tensors.push_back(tpc_tensor_1d(t.dirs + uint64_t(r.vec_row) * s.hidden * 2u, ::ge::kTpcDtBf16, s.hidden));
    stage.tensors.push_back(tpc_tensor_1d(t.gates + uint64_t(r.table) * s.max_groups * 4u, ::ge::kTpcDtFp32, groups));
    stage.srfs.push_back(r.k.flags);
    stage.srfs.push_back(f32_bits(r.k.strength));
    stage.kernel_text_hbm_va = kernel.text_va;
    stage.small_vlm          = kernel.small_vlm;
    stage.code_hash          = kernel.code_hash;
    return true;
}

}  // namespace banz::core::steer
