// SPDX-License-Identifier: Apache-2.0
#pragma once
// How a step's chains are built: the options every part starts from, and whether a chain of one use compiles fast.
#include "banz/hw_direct_scal.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace banz::core::chain {

inline ::ge::ChainBuildOptions step_chain_opts() noexcept {
    static const ::ge::ChainBuildOptions cached = []() noexcept {
        ::ge::ChainBuildOptions opts{};
        opts.in_chain_sob_reset = true;
        const char* ci = std::getenv("BANZ_DSV41_COLD_ICACHE");
        opts.initial_cold_icache = (ci != nullptr && ci[0] == '1');
        const char* dc = std::getenv("BANZ_CHAIN_DELTA_COMPACTION");
        opts.enable_qman_delta_compaction = (dc == nullptr || dc[0] != '0');
        const char* tb = std::getenv("BANZ_CHAIN_TURBO");
        if (tb != nullptr && tb[0] == '1') {
            opts.enable_tpc_shadow_preload_fix = true;
            opts.enable_mme_hw_autosignal      = true;
            opts.enable_qman_compaction        = true;
        }
        const char* b2b = std::getenv("BANZ_CHAIN_MME_B2B");
        if (b2b != nullptr && b2b[0] == '1') {
            opts.enable_mme_b2b_no_eb = true;
        }
        return opts;
    }();
    return cached;
}

// Fast temp-chain ECB compilation toggle (`BANZ_TEMP_ECB_FAST_COMPILE`, default ON; set "0" for A/B).
// Compatible with both host-direct (`BANZ_TEMP_ECB_HOST_DIRECT=1`) and HBM temp rings
// (`BANZ_TEMP_ECB_HOST_DIRECT=0`, e.g. 16 MiB HBM ring) whenever `BANZ_TEMP_ECB_MIB >= 8`.
// Fail-closed guard: `hw_direct_scal.cpp` disables `use_fast_broadcast` when `BANZ_INLINE_FIRST_BOX=1`
// and disables `fast_1box_shadow` when `BANZ_GROUP_EQUAL_WAITS=1`; turning off delta compaction under
// those flags falls back to the unshared 24-TPC plain stream (8.5x-9x larger ECB: 3.25 MiB vs 384 KiB),
// so only disable delta compaction when `fast_1box_shadow` can actually engage.
inline bool compact_moe_temp_ecb_fast_compile_on() noexcept {
    static const bool on = []() noexcept {
        const char* v = std::getenv("BANZ_TEMP_ECB_FAST_COMPILE");
        if (v != nullptr && v[0] == '0') return false;
        const char* ib = std::getenv("BANZ_INLINE_FIRST_BOX");
        if (ib != nullptr && std::strcmp(ib, "1") == 0) return false;
        const char* gw = std::getenv("BANZ_GROUP_EQUAL_WAITS");
        if (gw != nullptr && std::strcmp(gw, "1") == 0) return false;
        uint32_t mib = 16u;
        if (const char* env_mib = std::getenv("BANZ_TEMP_ECB_MIB")) {
            if (env_mib[0] != '\0') {
                char* endp = nullptr;
                const unsigned long parsed = std::strtoul(env_mib, &endp, 10);
                if (endp != env_mib && *endp == '\0' && parsed >= 4ul) {
                    mib = static_cast<uint32_t>(std::min<unsigned long>(parsed, 64ul));
                }
            }
        }
        return mib >= 8u;
    }();
    return on;
}

}  // namespace banz::core::chain
