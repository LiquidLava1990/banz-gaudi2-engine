// SPDX-License-Identifier: Apache-2.0
#pragma once
// What a model writes once to run the direct decode engine (banz/core/direct/step_engine.hpp) from its own switches and
// kernel files: the switches read under the model's names, the row buckets, the stage kernel's builds with their fallback
// and the key list kernels. The model gives names and numbers. Header only, no switch of its own.
#include "banz/core/attention/kv_slot_list.hpp"
#include "banz/core/direct/bank.hpp"
#include "banz/core/direct/step_request.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace banz::core::direct {

// A "0"/"1" bisect flag: `fallback` when unset or anything but a leading '0' or '1'.
inline bool env_flag(const char* name, bool fallback) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || (v[0] != '0' && v[0] != '1')) return fallback;
    return v[0] == '1';
}

template <class Buckets>
constexpr bool in_buckets(const Buckets& buckets, uint32_t rows, uint32_t max_rows) noexcept {
    if (rows == 0u || rows > max_rows) return false;
    for (uint32_t b : buckets) {
        if (b == rows) return true;
    }
    return false;
}

// ---- the switches of the step under the model's names ----

struct DirectSwitchNames {
    const char *shared_rank0_only, *attn_compact, *inline_vmoe, *rmw_double_buf, *batched_mme_attn, *ep4_pingpong;
    const char *async_ordered_hooks, *disjoint_tpc_cores, *smart_cache_inv, *fused_tpc_ops, *fused_sinkhorn, *late_shared;
    const char *single_chain_ar, *single_chain_r0_taps, *step_route, *single_chain_max_layers;
};

// Fills `c`: the first two and the ordered hooks are on unless "0", the rest off unless "1"; the fused softmax and the late
// shared expert follow the fused ops. A layer limit that is no number from 1 to `layers` leaves the one in `c`.
inline void read_direct_switches(const DirectSwitchNames& n, uint32_t layers, DirectDecodeSwitches& c) {
    c.shared_rank0_only    = env_flag(n.shared_rank0_only, true);
    c.attn_compact         = env_flag(n.attn_compact, true);
    c.inline_vmoe          = env_flag(n.inline_vmoe, false);
    c.rmw_double_buf       = env_flag(n.rmw_double_buf, false);
    c.batched_mme_attn     = env_flag(n.batched_mme_attn, false);
    c.ep4_pingpong         = env_flag(n.ep4_pingpong, false);
    c.async_ordered_hooks  = env_flag(n.async_ordered_hooks, true);
    c.disjoint_tpc_cores   = env_flag(n.disjoint_tpc_cores, false);
    c.smart_cache_inv      = env_flag(n.smart_cache_inv, false);
    c.fused_tpc_ops        = env_flag(n.fused_tpc_ops, false);
    c.fused_sinkhorn       = env_flag(n.fused_sinkhorn, c.fused_tpc_ops);
    c.late_shared          = env_flag(n.late_shared, c.fused_tpc_ops);
    c.single_chain_ar      = env_flag(n.single_chain_ar, false);
    c.single_chain_r0_taps = env_flag(n.single_chain_r0_taps, false);
    if (const char* route = std::getenv(n.step_route); route != nullptr) c.step_route_spec = route;
    if (const char* v = std::getenv(n.single_chain_max_layers); v != nullptr && v[0] >= '1' && v[0] <= '9') {
        char*               end    = nullptr;
        const unsigned long parsed = std::strtoul(v, &end, 10);
        if (*end == '\0' && parsed <= layers) c.single_chain_max_layers = static_cast<uint32_t>(parsed);
    }
}

// Whether a whole step chain staged now carries the hooks of the drafter's hidden rows. The runner binds rank 0's sink only
// after boot has staged the plan, so a plan keyed on the bound sink alone has none while every serving step asks for them;
// the hook check then sends rank 0 to a chain a layer with host posted sums on every drafting step.
// `rank0_tap_expected`: this is rank 0 of a run that drafts, whose sink the runner binds after setup.
inline bool plans_target_taps(bool sink_bound, bool rank0_tap_expected, const DirectDecodeSwitches& cfg) noexcept {
    return sink_bound || (cfg.single_chain_r0_taps && rank0_tap_expected);
}

// ---- kernels with builds to choose from ----

// The stage kernel's builds, all with the live launch and the live bits: the live one, a fast one, the fast one with
// prefetch. `switch_name` picks by "0", "1" or "2".
struct StageBuilds {
    const char* switch_name;
    const char* tag;    // of the log lines
    const char* what;   // the kernel's short name
    const char* files[3];
};

// The build `raw` asks for; anything but 0, 1 or 2 gives 0 and says why.
inline uint32_t parse_stage_build(const StageBuilds& b, const char* raw, std::string* why) {
    if (raw == nullptr || raw[0] == '\0' || std::strcmp(raw, "0") == 0) return 0u;
    if (std::strcmp(raw, "1") == 0) return 1u;
    if (std::strcmp(raw, "2") == 0) return 2u;
    if (why != nullptr) *why = std::string(b.switch_name) + "=" + raw + " is not 0, 1 or 2; using the live " + b.what;
    return 0u;
}

// Loads the build the switch names, else (or when that file does not load) the live one. Returns the name loaded, nullptr
// when none did; `log` prints the choice, a bad value and any fallback.
template <typename LoadKern>
const char* load_stage_build(const StageBuilds& b, LoadKern& load_kern, DirectDecodeKernelEntry& dst, bool log) {
    std::string    why;
    const uint32_t mode = parse_stage_build(b, std::getenv(b.switch_name), &why);
    if (log && !why.empty()) std::fprintf(stderr, "[WARN] %s %s\n", b.tag, why.c_str());
    const char *live = b.files[0], *name = b.files[mode];
    if (mode != 0u) {
        if (load_kern(name, dst, false)) {
            if (log) std::fprintf(stderr, "[%s] %s: %s.o (%s=%u)\n", b.tag, b.what, name, b.switch_name, mode);
            return name;
        }
        if (log) std::fprintf(stderr, "[WARN] %s %s=%u: %s.o not loadable, using %s\n", b.tag, b.switch_name, mode, name, live);
    }
    return load_kern(live, dst, false) ? live : nullptr;
}

// The key list kernel of this start: the scalar one (`scalar_name`), optional as ever; with BANZ_KV_SLOT_LIST_VECTOR the
// vector one in its place, by turns beside it. A start that asks for the vector kernel and cannot load it is refused.
template <typename LoadKern>
bool load_slot_lists(const char* scalar_name, LoadKern& load_kern, DirectDecodeKernelBank& kb) {
    const bool vector = ::banz::core::slot_list_needs(true), scalar = ::banz::core::slot_list_needs(false);
    if (scalar && !load_kern(scalar_name, kb.dd_kv_keylist, vector)) return !vector;
    return !vector || load_kern(::banz::core::kSlotListVectorKernel, scalar ? kb.dd_kv_keylist_turn : kb.dd_kv_keylist, true);
}

}  // namespace banz::core::direct
