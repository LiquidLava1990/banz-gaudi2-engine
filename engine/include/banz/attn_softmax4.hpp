// SPDX-License-Identifier: Apache-2.0
// Switch of the bitmask softmax of the MME attention: kernels/src/banz_mme_dsa_softmax_quad_bf16.c (4 heads a pass)
// has the ABI and the output bytes of banz_mme_dsa_softmax_bf16 and is faster on partial key masks. BANZ_ATTN_SOFTMAX4
// set to exactly "1" picks it; unset or any other value keeps the live kernel (default).
//
// This header is the one place that names either kernel for loading. Every loader asks it:
//   engine/include/banz/core/attention/mme_attn.hpp     MmeAttnCache::ensure_resources (DeepSeek prompt attention)   attn_softmax_elf()
//   tools/banz_dsv41_session.hpp      init_direct_decode kernel bank (DeepSeek batched MME attn)    attn_softmax_kernel()
//   tools/banz_glm53_runner.cpp       optional kernel table feeding the shared prompt dispatch      attn_softmax_elf()
//   tools/banz_unified_runner.cpp     layer plan of a sparse MLA indexer                            attn_softmax_kernel()
// The shared prompt dispatch (core/attention/prefill_flash_dispatch.hpp, also Qwen4's prompt path) takes the kernel
// by VA from its runner and the direct decode takes the session bank, so both follow with no name of their own; the
// CP4 direct chain loads no softmax (its session bank starts empty). Their old name constants are deleted, and
// engine/tests/test_attn_softmax4.cpp fails on any other string literal of the live name under tools/.
// With the switch on, a start whose ELF folder lacks the quad file stops with attn_softmax4_ready()'s reason.
#pragma once

#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <system_error>

namespace banz {

inline constexpr const char* kAttnSoftmaxEnv  = "BANZ_ATTN_SOFTMAX4";
inline constexpr const char* kAttnSoftmaxLive = "banz_mme_dsa_softmax_bf16";
inline constexpr const char* kAttnSoftmaxQuad = "banz_mme_dsa_softmax_quad_bf16";

// True only for the switch value "1".
inline bool attn_softmax4_on(const char* env) noexcept {
    return env != nullptr && std::strcmp(env, "1") == 0;
}

// Switch of this process, read once.
inline bool attn_softmax4_on() noexcept {
    static const bool on = attn_softmax4_on(std::getenv(kAttnSoftmaxEnv));
    return on;
}

// Kernel name (also the ELF file name without ".o") for a given switch value.
inline const char* attn_softmax_kernel(const char* env) noexcept {
    return attn_softmax4_on(env) ? kAttnSoftmaxQuad : kAttnSoftmaxLive;
}

// Kernel name for this process.
inline const char* attn_softmax_kernel() noexcept {
    return attn_softmax4_on() ? kAttnSoftmaxQuad : kAttnSoftmaxLive;
}

// ELF file name ("<kernel>.o") for this process.
inline const char* attn_softmax_elf() {
    static const std::string file = std::string(attn_softmax_kernel()) + ".o";
    return file.c_str();
}

// Start check: true when the switch is off or <elfs_dir>/<quad>.o is a regular file; otherwise false and err names
// the switch, the missing path and the two ways out.
inline bool attn_softmax4_ready(const std::string& elfs_dir, const char* env, std::string& err) {
    if (!attn_softmax4_on(env)) return true;
    const std::filesystem::path elf = std::filesystem::path(elfs_dir) / (std::string(kAttnSoftmaxQuad) + ".o");
    std::error_code ec;
    if (std::filesystem::is_regular_file(elf, ec)) return true;
    err = std::string(kAttnSoftmaxEnv) + "=1 but " + elf.string() +
          " is missing; build it (kernels/src/banz_mme_dsa_softmax_quad_bf16.c) or unset " + kAttnSoftmaxEnv;
    return false;
}

inline bool attn_softmax4_ready(const std::string& elfs_dir, std::string& err) {
    return attn_softmax4_ready(elfs_dir, std::getenv(kAttnSoftmaxEnv), err);
}

}  // namespace banz
