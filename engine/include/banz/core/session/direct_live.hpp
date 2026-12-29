// SPDX-License-Identifier: Apache-2.0
#pragma once
// A rank's direct decode between its start (direct_start.hpp) and its end: kernels, workspace, host mailbox, the expert
// tiers' memory and the hooks' chains.
#include "banz/core/chain/kernel_text.hpp"
#include "banz/core/chain/pingpong_bank.hpp"
#include "banz/core/direct/pingpong_counts.hpp"
#include "banz/core/pinned_host.hpp"
#include "banz/core/session/host_key_lists.hpp"
#include "banz/core/session/staged_chains.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace banz::core::session {

// Gives back what a direct chain runtime holds on the card: the kernels it loaded itself and its workspace.
inline void free_kernels_and_slab(::ge::DirectScalCard& dev, std::vector<KernelText>& kernels,
                                  ::ge::HbmAlloc& slab) noexcept {
    if (dev.is_open()) {
        if (slab.valid()) dev.free_hbm(slab);
        for (auto& k : kernels) {
            if (k.text_alloc.valid()) dev.free_hbm(k.text_alloc);
        }
    }
    slab = {};
    kernels.clear();
}

// What a rank's direct decode holds on the card and on the host. `Scales`: the experts' scale table; `HookIndex`: a
// bucket's hook places.
template <class Card, class Scales, class HookIndex>
struct DirectLive {
    bool                              ready               = false;
    ::ge::HbmAlloc                    ws_slab{};
    PinnedHost            mailbox;
    std::vector<KernelText>           loaded_kernels;
    Scales                            fp8_scales;
    std::string                       keep_refusal;  // a decline that must stop the start; setup refuses
    MmeTemplates                  aux_bf16_tmpls;
    std::unordered_map<uint32_t, uint64_t>                    paged_bucket_epoch;
    HookChains                    hook_chains;
    std::unordered_map<uint32_t, HookIndex>                   bucket_hook_indices;
    std::vector<typename Card::PutSlice>                      hook_put_slices;
    uint64_t                          route_abi_epoch     = 0ULL; // Kernel epoch `dev_route_meta[2]` was cleared for
    ::ge::HbmAlloc                    vmoe_scratch{};                 // Inline Vector-MoE plan + `mid` slab
    bool                              vmoe_on             = false;    // attached to a bucket
    bool                              vmoe_logged         = false;    // `[DIRECT] vmoe=on` printed for its first launch
    chain::PingPongRoom   ep4_pp_room{};                  // EP4 SRAM Ping-Pong MoE: workspace tensors (~7.43 MiB) and the 192 KiB stage queue
    uint64_t                          ep4_pp_tok_active_va    = 0ULL;    // I32 [6] per-step active-token mask in HBM
    uint64_t                          ep4_pp_overflow_flag_va = 0ULL;    // I32 [64] sticky overflow latch (1 if any layer n_act > k_sram)
    bool                              ep4_pp_on               = false;   // the expert ping pong is attached
    bool                              ep4_pp_logged           = false;   // `[DIRECT] ep4_pingpong=on` printed once
    chain::PingPongRoom   ep4_pp_fb_room{};               // Optional wider k_sram fallback: its cfg_u32[256] (4 KiB) and stage queue
    bool                              ep4_pp_fb_on             = false;
    ::ge::HbmAlloc                    ep4_copy_slab{};                   // second expert copies: the pack's words, a layer after the other
    std::vector<uint32_t>             ep4_copy_words;                    // what they hold,
    uint32_t                          ep4_copy_depth = 0u;               // for this many copies a layer
    ::ge::HbmAlloc                    ep4_counts_slab{};                 // stage counts: config copies + count rows
    direct::PingPongCounts               ep4_counts{};                      // the stage counts binding (off by default)
    uint32_t                          mme_attn_keys_per_row = 0u;     // Planned keys_per_row of the matrix attention
    HostKeyLists                  host_key_lists;                 // The matrix attention's lists when the card does not make them

    template <class Engine>
    void clear(::ge::DirectScalCard& dev, Engine& eng) noexcept {
        eng.clear();
        hook_chains.clear(dev);
        bucket_hook_indices.clear();
        hook_put_slices.clear();
        route_abi_epoch = 0ULL;
        keep_refusal.clear();
        fp8_scales.clear(dev);
        aux_bf16_tmpls.clear();
        paged_bucket_epoch.clear();
        mme_attn_keys_per_row = 0u;
        host_key_lists.clear();
        if (dev.is_open() && vmoe_scratch.valid()) dev.free_hbm(vmoe_scratch);
        vmoe_scratch = {};
        vmoe_on      = false;
        vmoe_logged  = false;
        ep4_pp_room.give_back(dev);
        ep4_pp_fb_room.give_back(dev);
        if (dev.is_open() && ep4_counts_slab.valid()) dev.free_hbm(ep4_counts_slab);
        if (dev.is_open() && ep4_copy_slab.valid()) dev.free_hbm(ep4_copy_slab);
        ep4_copy_slab           = {};
        ep4_counts_slab         = {};
        ep4_counts              = {};
        ep4_pp_tok_active_va    = 0ULL;
        ep4_pp_overflow_flag_va = 0ULL;
        ep4_pp_on               = false;
        ep4_pp_logged           = false;
        ep4_pp_fb_on            = false;
        free_kernels_and_slab(dev, loaded_kernels, ws_slab);
        mailbox.close(dev);
        ready              = false;
    }
};

}  // namespace banz::core::session
