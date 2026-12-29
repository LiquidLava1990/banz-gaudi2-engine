// SPDX-License-Identifier: Apache-2.0
#pragma once
// The gather of a chat's stored rows into BF16 key tiles in more than one build: tensors, arguments and output bytes are
// the same, the index space is not. The plain build takes one index point a row; a build of `vectors` points a row lets
// several cores share a row, and runs best when a core's box holds whole groups of four rows.
// BANZ_CORE_KV_UNPACK_FP4_FAST=1 (off by default) takes core_kv_unpack_fp4_fast where the stored pages hold FP4 codes.
// Its identity twin (core_kv_unpack_fp4_identity) reads no key list: it is right only for pages 0, 1, .. from slot 0 with
// no window row and no empty slot. A built chain is kept and its list address patched for the next step's lists, and the
// writing step's lists are made on the card, so no launch here can prove that for its lifetime: it is never taken.
#include "banz/core/chain/kernel_text.hpp"
#include "banz/core/switch_text.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <string>

namespace banz::core::attention {

struct GatherBuild {
    KernelFile kernel{nullptr, nullptr};
    uint32_t   vectors = 1u;  // index points a row

    constexpr bool named() const noexcept { return kernel.name != nullptr && kernel.file != nullptr; }
};

inline constexpr GatherBuild kKvUnpackFp4Fast{{"core_kv_unpack_fp4_fast", "core_kv_unpack_fp4_fast.o"}, 4u};

inline bool kv_unpack_fp4_fast_on() noexcept {
    static const bool on = ::banz::core::sw::is_one("BANZ_CORE_KV_UNPACK_FP4_FAST");
    return on;
}

// The fast build to try first: none with the switch off, none (and why, once) where the pages hold BF16 rows.
inline GatherBuild fast_gather_for(bool on, bool fp4_pages) noexcept {
    if (!on) return {};
    if (fp4_pages) return kKvUnpackFp4Fast;
    static std::atomic<bool> said{false};
    if (!said.exchange(true)) {
        std::fprintf(stderr, "[WARN] BANZ_CORE_KV_UNPACK_FP4_FAST: the stored pages hold BF16 rows, not FP4 codes; the plain "
                             "key gather stays\n");
    }
    return {};
}

constexpr uint32_t gather_grid(uint32_t rows, uint32_t vectors) noexcept { return rows * vectors; }

// Index points a core takes of `rows` rows over `cores` cores.
constexpr uint32_t gather_box(uint32_t rows, uint32_t vectors, uint32_t cores) noexcept {
    const uint32_t each = (rows + cores - 1u) / cores;
    return vectors <= 1u ? each : std::max(1u, (each + 3u) / 4u) * 4u * vectors;
}

// Loads `fast` where one is named, else, or with a warning when it does not load, `plain`. `vectors` is the loaded
// build's. load(kernel, err) loads one kernel into the caller's place. Each line is printed once a process.
template <class Load>
bool load_gather(const KernelFile& plain, const GatherBuild& fast, uint32_t& vectors, const Load& load, std::string* err) {
    vectors = 1u;
    if (fast.named()) {
        static std::atomic<bool> said_on{false}, said_off{false};
        std::string why;
        if (load(fast.kernel, &why)) {
            vectors = fast.vectors;
            if (!said_on.exchange(true)) {
                std::fprintf(stderr, "[INFO] BANZ_CORE_KV_UNPACK_FP4_FAST: key gather runs %s, %u index points a row, in place of %s\n",
                             fast.kernel.name, fast.vectors, plain.name);
            }
            return true;
        }
        if (!said_off.exchange(true)) {
            std::fprintf(stderr, "[WARN] BANZ_CORE_KV_UNPACK_FP4_FAST: %s did not load (%s); key gather stays on %s\n",
                         fast.kernel.file, why.empty() ? "no reason given" : why.c_str(), plain.name);
        }
    }
    return load(plain, err);
}

}  // namespace banz::core::attention
