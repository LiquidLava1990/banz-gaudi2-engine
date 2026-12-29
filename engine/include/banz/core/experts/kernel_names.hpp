// SPDX-License-Identifier: Apache-2.0
#pragma once
// The kernel and op names the expert loop looks up, as an interface: the model registers its names (TPC registry
// names, ELF files, the op name prefixes of its routed expert matrix ops). Unregistered fields stay empty, so a
// lookup finds nothing and a prefix test matches nothing.

#include <string_view>

namespace banz::core::experts {

struct ExpertKernelNames {
    const char* unpack_main      = ""; // the FP8 unpack kernel the loop borrows from the registry
    const char* unpack_permuted  = ""; // the permuted-nibble unpack the on-card route path must not run beside
    const char* swiglu           = ""; // the SwiGLU kernel of the mid body
    const char* up_op_prefix     = ""; // op name prefix of the up (w1 and w3) matrix ops in the step trace
    const char* down_op_prefix   = ""; // op name prefix of the down (w2) matrix ops

    bool ready() const noexcept {
        for (const char* p : {unpack_main, unpack_permuted, swiglu, up_op_prefix, down_op_prefix}) {
            if (p == nullptr || *p == '\0') return false;
        }
        return true;
    }
};

inline ExpertKernelNames& expert_kernel_names() noexcept {
    static ExpertKernelNames names{};
    return names;
}

// Registers the model's names; returns true so a model header can do it in a namespace scope initializer.
inline bool register_expert_kernel_names(const ExpertKernelNames& names) noexcept {
    expert_kernel_names() = names;
    return true;
}

// True when `name` starts with `prefix`; an empty (unregistered) prefix matches nothing.
inline bool op_has_prefix(std::string_view name, const char* prefix) noexcept {
    if (prefix == nullptr || *prefix == '\0') return false;
    return name.substr(0, std::string_view(prefix).size()) == prefix;
}

}  // namespace banz::core::experts
