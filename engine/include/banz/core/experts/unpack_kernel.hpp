// SPDX-License-Identifier: Apache-2.0
#pragma once
// The unpack kernel the expert loop needs, as an interface: one packed expert matrix to FP8 in a bank, and the w1 and
// w3 pair in one launch. The model side registers the form its weights are stored in (unpack_kernel_form()); a second
// form, for example a channel order layout, registers the same two calls and says how the matrix jobs read its output.

#include "banz/hw_direct_scal.hpp"

#include <cstdint>
#include <string>

namespace banz::core::experts {

// The loaded unpack kernel.
struct UnpackKernelRef {
    uint64_t va        = 0ULL;
    uint64_t hash      = 0ULL;
    bool     small_vlm = false;
    bool     fast_f8   = false;  // the build of make_fp8_unpack_fast_params (4 tensors, ready codes)
};

// One packed expert matrix in card memory: codes, block scales, and the per channel code and scale of its FP8 form.
struct UnpackSource {
    uint64_t packed_va  = 0ULL;
    uint64_t scale_va   = 0ULL;
    uint64_t c_code_va  = 0ULL;
    uint64_t c_scale_va = 0ULL;
    bool     swizzled   = false;
};

using UnpackOneFn  = ::ge::TpcLaunchParams (*)(const UnpackKernelRef& kernel, const UnpackSource& src,
                                               uint64_t dst_va, uint32_t k_dim, uint32_t n_dim);
using UnpackPairFn = ::ge::TpcLaunchParams (*)(const UnpackKernelRef& kernel, const UnpackSource& w1,
                                               uint64_t w1_dst_va, const UnpackSource& w3, uint64_t w3_dst_va,
                                               uint32_t k_dim, uint32_t n_dim);

// A kernel form: its name (for refusals), how matrix jobs read its FP8 output ([C][K] with trans_b 1, or [K][C]),
// and the two launch builders.
struct UnpackKernelForm {
    const char*  name    = nullptr;
    bool         trans_b = true;
    UnpackOneFn  one     = nullptr;
    UnpackPairFn pair    = nullptr;

    bool ready() const noexcept { return name != nullptr && one != nullptr && pair != nullptr; }
};

// The form the expert loop builds its unpack launches with; the model side sets it once before the first plan.
inline UnpackKernelForm& unpack_kernel_form() noexcept {
    static UnpackKernelForm form{};
    return form;
}

// Registers `form`; returns true so a model header can do it in a namespace scope initializer.
inline bool register_unpack_kernel_form(const UnpackKernelForm& form) noexcept {
    unpack_kernel_form() = form;
    return true;
}

// True when a form is registered; else names what is missing in `err`, and the plan keeps its other path.
inline bool unpack_kernel_form_ok(std::string* err) {
    if (unpack_kernel_form().ready()) return true;
    if (err != nullptr) {
        *err = "no expert unpack kernel form registered (the model side registers one: "
               "banz/core/experts/unpack_kernel.hpp register_unpack_kernel_form)";
    }
    return false;
}

// One matrix of [k_dim, n_dim] to FP8 at `dst_va`; an empty launch when no form is registered (plans check
// unpack_kernel_form_ok() first).
inline ::ge::TpcLaunchParams unpack_one(const UnpackKernelRef& kernel, const UnpackSource& src, uint64_t dst_va,
                                        uint32_t k_dim, uint32_t n_dim) {
    const UnpackKernelForm& form = unpack_kernel_form();
    return form.ready() ? form.one(kernel, src, dst_va, k_dim, n_dim) : ::ge::TpcLaunchParams{};
}

// The w1 and w3 matrices of one expert (or two experts' halves) in one launch.
inline ::ge::TpcLaunchParams unpack_pair(const UnpackKernelRef& kernel, const UnpackSource& w1, uint64_t w1_dst_va,
                                         const UnpackSource& w3, uint64_t w3_dst_va, uint32_t k_dim,
                                         uint32_t n_dim) {
    const UnpackKernelForm& form = unpack_kernel_form();
    return form.ready() ? form.pair(kernel, w1, w1_dst_va, w3, w3_dst_va, k_dim, n_dim) : ::ge::TpcLaunchParams{};
}

}  // namespace banz::core::experts
