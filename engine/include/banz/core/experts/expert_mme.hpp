// SPDX-License-Identifier: Apache-2.0
#pragma once
// One builder of an expert layer's matrix job templates (MME descriptors), any model. The model gives only numbers:
// the shape key (rows a slot, widths, batch, strides), the number kinds in and out, the weight layout (trans_b) and
// the compiler options (memory of each operand, FP8 exponent biases, one engine or two). Compile and check are shared.
#include "banz/mme_cache.hpp"
#include "banz/native_mme_desc.hpp"

#include <optional>
#include <string>
#include <utility>

namespace banz::core::experts {

struct ExpertMmeJob {
    ::ge::MmeShapeKey      key{};
    ::ge::NativeMmeOptions opts{};
    bool                   need_engine_descs = true;   // refuse a template that came back without engine descriptors
    const char*            what              = "mme";  // head of the error words
};

// The checked template of one job, or nothing with the reason in err.
inline std::optional<::ge::MmeDescriptorTemplate> compile_expert_mme(const ExpertMmeJob& job,
                                                                     std::string* err = nullptr) {
    ::ge::NativeMmeCompileResult res = ::ge::compile_gaudi2_mme_descriptor(job.key, job.opts);
    if (!res.ok || (job.need_engine_descs && res.tmpl.descs.empty())) {
        if (err != nullptr) *err = std::string(job.what) + " compile failed: " + res.error;
        return std::nullopt;
    }
    std::string verr;
    if (!::ge::validate_gaudi2_mme_desc(res.tmpl, &verr, job.opts.single_engine_independent)) {
        if (err != nullptr) *err = std::string(job.what) + " validate failed: " + verr;
        return std::nullopt;
    }
    return std::move(res.tmpl);
}

}  // namespace banz::core::experts
