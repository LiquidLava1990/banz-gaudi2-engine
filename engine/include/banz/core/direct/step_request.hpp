// SPDX-License-Identifier: Apache-2.0
// One step of the direct decode engine as the caller asks for it: rows, hooks, the layers' addresses; and its numbers.
#pragma once

#include "banz/core/direct/dims.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace banz::core::direct {

// The engine's switches; a model's own names set them.
struct DirectDecodeSwitches : ChainSwitches {
    bool     enabled            = false;
    uint32_t max_rows           = 0u;
    bool     use_3op_rmw_moe    = true;  // 3-OP overlapped 4-slot SRAM RMW-MoE schedule
    bool     drain_before_roce_ar = false; // Host drain ahead of every RoCE AllReduce
    // Floor cuts, each with a "0" bisect flag:
    bool     shared_rank0_only  = true;  // ranks 1..3 skip the shared expert they never add
    bool     inline_vmoe        = false; // rows <= 16 run the routed MoE on card, no route read
    bool     rmw_double_buf     = false; // rows >= 24 double-buffer the w13 SRAM tile
    bool     batched_mme_attn   = false; // rows >= 24 run paged attention via batched MME
    bool     ep4_pingpong       = false; // EP4 SRAM Ping-Pong MoE + Device QMAN (rows <= 6)
    bool     async_ordered_hooks = true; // elide pre-hook drains when hooks order on compute0
    bool     late_shared        = false; // defer rank-0 shared_mid+shared_down after W13 loop (default = fused_tpc_ops)
    bool     single_chain_ar    = false; // collapse per-layer Attn+AR+FFN+AR into unbroken mega-chain(s)
    bool     single_chain_r0_taps = false; // stage rank 0's taps at boot, before the drafter binds its sink
    uint32_t single_chain_max_layers = 0u;     // layers a chain of the whole step holds at most
    std::string step_route_spec;  // graph spec of the chain route (core/chain_route.hpp); empty: off
    double   chain_timeout_ms   = 5000.0;
};

// What the caller runs at a step's borders and at the layers with more than attention and feed forward (LayerKinds).
struct DirectDecodeStepHooks {
    using StepHookFn   = std::function<bool(std::string* err)>;
    using LayerHookFn  = std::function<bool(uint32_t layer_id, std::string* err)>;

    StepHookFn   before_layers_fn;  // Embedding, the first layer's inputs, masks and positions
    LayerHookFn  kv_source_layer_fn;// Compressed KV write and index at the source layers
    LayerHookFn  engram_layer_fn;   // Table lookup ahead of a layer (LayerKinds::starts_chain)
    LayerHookFn  target_tap_fn;     // Hidden rows kept for a drafter (LayerKinds::tapped)
    StepHookFn   after_layers_fn;   // The last layer's end, final norm, head -> logits
    // Caller-certified: every bound hook orders its device work on force-ordered `compute0` with no
    // mid-step PDMA readback of in-flight compute outputs, allowing the engine to elide pre-hook drains.
    bool         async_ordered_hooks = false;
};

// Dynamic per-step metadata passed into `try_step(...)` (updated via Host-ECB in < 0.2 us/layer).
struct DirectDecodeStepRequest {
    uint32_t bucket_rows            = 0u;
    uint32_t active_rows            = 0u;
    uint32_t world_size             = 0u;  // 0: the engine's own
    uint32_t rank                   = 0u;
    uint32_t kv_pos                 = 0u;
    uint32_t seq_len                = 0u;
    uint32_t kv_ring                = 128u;
    bool     has_tree_meta          = false;
    bool     has_custom_rope_pos    = false;
    bool     is_mtp_graph           = false;
    // Live-session fail-closed coherence gates: when `require_full_step_hooks` is true,
    // `try_step` declines cleanly (returns false with empty err -> StepExecutor fallback)
    // unless every active model stage has its live callback attached in `hooks`.
    bool     require_full_step_hooks = false;
    bool     has_engram              = true;
    bool     has_kv_sources          = true;
    bool     has_index_sources       = false; // true => invoke kv_source_layer_fn on the index source layers too
    bool     has_target_taps         = false;
    bool     profile_timing          = false; // true => collect per-phase attn/moe/ar/hooks microsecond breakdown
    bool     steered                 = false; // true => some row is steered: runs the bucket's steered chains
    DirectDecodeStepHooks hooks{};
    // Optional per-layer KV slot address overrides (when non-empty, size == num_layers).
    std::vector<uint64_t> layer_win_kv_va;
    std::vector<uint64_t> layer_comp_kv_va;
    // Optional per-layer batched MME attention key-list & mask overrides (empty => workspace buffers).
    std::vector<uint64_t> layer_dd_attn_pb_va;
    std::vector<uint64_t> layer_dd_attn_sl_va;
    std::vector<uint64_t> layer_dd_attn_mask_va;
};

struct DirectDecodeStepStats {
    uint32_t layers_executed     = 0u;
    uint32_t attn_chains_run     = 0u;
    uint32_t ffn_prep_chains_run = 0u;
    uint32_t rmw_moe_chains_run  = 0u;
    uint32_t roce_ksob_calls      = 0u;
    uint32_t roce_pl_reduce_calls = 0u; // RoCE kSob ARs that executed CCB2 pl_reduce
    uint32_t engram_hooks_run    = 0u;
    uint32_t kv_source_hooks_run = 0u;
    uint32_t target_tap_hooks_run= 0u;
    uint32_t host_drains         = 0u; // Blocking host waits on in-flight chains
    uint32_t rmw_mid_drains      = 0u; // Drains forced by re-patching a full-size mid chunk (0 with a full ring)
    uint32_t warm_entry_chains   = 0u; // Chains launched without a first-op I-cache invalidate
    uint32_t route_reads         = 0u; // Per-layer route counts brought to the host
    uint32_t vmoe_layers         = 0u; // Layers whose routed MoE ran as the inline on-card Vector-MoE chain
    uint32_t ep4_pp_layers       = 0u; // Layers whose routed MoE ran via EP4 SRAM Ping-Pong + Device QMAN
    uint32_t mme_attn_layers     = 0u; // Layers whose paged attention ran via batched MME attention
    uint32_t single_chain_segments_run = 0u; // Mega-chain PreparedChain launches when single_chain_ar is active
    uint32_t single_chain_inchain_ars  = 0u; // In-chain kRoceInChainAr ops executed inside mega-chain(s)
    // Routed tiles this rank ran per layer over the layers that read their route (0 layers: all three stay 0).
    uint32_t n_used_min          = 0u;
    uint32_t n_used_max          = 0u;
    uint32_t n_used_sum          = 0u;
    uint64_t total_patches       = 0ULL;
    double   attn_patch_us       = 0.0;
    double   moe_patch_us        = 0.0;
    double   attn_us             = 0.0;
    double   moe_us              = 0.0;
    double   ar_us               = 0.0;
    double   hooks_us            = 0.0;
    double   step_us             = 0.0;
};

// The sum over the cards of `num_bf16_elems` BF16 numbers, sent behind every chain already launched.
using DirectDecodeRoceArFn = std::function<bool(uint64_t src_va,
                                                uint64_t dst_va,
                                                size_t num_bf16_elems,
                                                std::string* err)>;

}  // namespace banz::core::direct
