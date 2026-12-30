// Core step chain: a compiled chain staged for launch, the same for every model. take_compiled_header copies the
// counts and the prepared chain header (card owner, kernel epoch, op counts, dynamic HBM QMAN facts, SOB use) from a
// compiled chain; stage_compiled_images puts each image where it runs: host_shared through the Host-ECB arena, or
// hbm_shared through the backend when the chain has dynamic HBM QMAN ops (such an image is never host patched, its
// patch sites are dropped). step_chain_options is the one option set of a direct step chain (a model gives its
// choices), stage_scanned_chain scans both images with the model's sentinel codec and stages them. Header only, no
// switch. Chain = a core PatchedHostChain or a model chain derived from it.
#pragma once

#include "banz/core/chain/chain_backend.hpp"
#include "banz/core/chain/ecb_scan.hpp"
#include "banz/core/chain/host_ecb_arena.hpp"

#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace banz::core::chain {

// Copies one compiled chain image into the PCIe mapped Host-ECB arena; `kind` names the image in the refusal.
inline bool stage_host_image(::banz::core::HostEcbArena& arena, const std::vector<uint8_t>& img, const char* kind,
                             ::banz::core::HostEcbSlice& out, std::string* err) {
    out = arena.alloc(img.size());
    if (out.valid()) {
        std::memcpy(out.host_ptr, img.data(), img.size());
        return true;
    }
    if (err != nullptr) {
        *err = std::string("HostEcbArena exhausted staging ") + kind + " chain image (req=" +
               std::to_string(img.size()) + " used=" + std::to_string(arena.used_bytes()) +
               " cap=" + std::to_string(arena.capacity_bytes()) +
               " slabs=" + std::to_string(arena.slab_count()) + ")" +
               (arena.last_refusal().empty() ? std::string() : ": " + arena.last_refusal());
    }
    return false;
}

// The card owner part of a chain header: the card, its instance and the kernel epoch the chain was compiled against.
// Backend: a ChainBackend or any backend form with those three fields.
template <typename Backend>
void take_card_owner(const Backend& b, ::ge::PreparedChain& p) noexcept {
    p.owner_scal        = b.owner_scal;
    p.owner_instance_id = b.owner_instance_id;
    p.kernel_epoch      = b.kernel_epoch;
}

template <typename Chain>
void take_compiled_header(const ::ge::CompiledChainImages& c, const ChainBackend& b, Chain& ch) noexcept {
    ch.op_count                    = c.op_count;
    ch.tpc_op_count                = c.tpc_op_count;
    ch.mme_op_count                = c.mme_op_count;
    ch.barrier_count               = c.barrier_count;
    take_card_owner(b, ch.prepared);
    ch.prepared.op_count           = c.op_count;
    ch.prepared.tpc_op_count       = c.tpc_op_count;
    ch.prepared.mme_op_count       = c.mme_op_count;
    ch.prepared.wave_op9_count     = c.wave_op9_count;
    ch.prepared.barrier_count      = c.barrier_count;
    ch.prepared.dyn_hbm_qman_count = c.dyn_hbm_qman_count;
    ch.prepared.mme_rw_qman_hbm_va = c.mme_rw_qman_hbm_va;
    ch.prepared.dyn_hbm_tpc_count  = c.dyn_hbm_tpc_count;
    ch.prepared.tpc_rw_qman_hbm_va = c.tpc_rw_qman_hbm_va;
    ch.prepared.in_chain_sob_reset = c.in_chain_sob_reset;
    ch.prepared.used_sobs          = c.used_sobs;
}

// Gives back the hbm_shared images of a chain (no-op for a host staged chain or a backend without HBM staging).
template <typename Chain>
void release_hbm_images(const ChainBackend& b, Chain& ch) noexcept {
    if (b.free_hbm_chain_fn &&
        (ch.prepared.mme_scal_buf != nullptr || ch.prepared.mme_slab_block.valid() ||
         ch.prepared.tpc_scal_buf != nullptr || ch.prepared.tpc_slab_block.valid())) {
        b.free_hbm_chain_fn(ch.prepared);
    }
}

template <typename Chain>
void release_host_images(::banz::core::HostEcbArena& arena, Chain& ch) noexcept {
    if (ch.tpc_host_slice.valid()) {
        arena.release(ch.tpc_host_slice);
        ch.tpc_host_slice = {};
        ch.tpc_host_ptr   = nullptr;
    }
    if (ch.mme_host_slice.valid()) {
        arena.release(ch.mme_host_slice);
        ch.mme_host_slice = {};
        ch.mme_host_ptr   = nullptr;
    }
}

namespace chain_stage_detail {

template <typename Chain>
bool stage_tpc_image(const ::ge::CompiledChainImages& c, const ChainBackend& b, ::banz::core::HostEcbArena& arena,
                     Chain& ch, std::string* err) {
    ch.prepared.tpc_stat_chunks    = c.tpc_stat_chunks;
    ch.prepared.tpc_eng_off_chunks = c.tpc_eng_off_chunks;
    ch.prepared.tpc_single_static  = c.tpc_single_static;
    ch.prepared.tpc_image_bytes    = static_cast<uint32_t>(c.tpc_img.size());
    if (c.dyn_hbm_tpc_count == 0u && c.tpc_rw_qman_hbm_va == 0ULL) {
        ::banz::core::HostEcbSlice s{};
        if (!stage_host_image(arena, c.tpc_img, "TPC", s, err)) return false;
        ch.tpc_host_slice             = s;
        ch.tpc_host_ptr               = s.host_ptr;
        ch.prepared.tpc_exec_dev_va   = s.dev_va;
        ch.prepared.tpc_dyn_core_addr = s.core_addr;
        return true;
    }
    if (!b.stage_hbm_tpc_fn) {
        if (err != nullptr) {
            *err = "step chain: kChainOpDynHbmTpcTrigger requires stage_hbm_tpc_fn "
                   "(TPC image must reside in hbm_shared, not HostEcbArena)";
        }
        return false;
    }
    ch.tpc_host_ptr = nullptr;
    if (!b.stage_hbm_tpc_fn(c.tpc_img, ch.prepared, err)) return false;
    if (!::ge::validate_dyn_hbm_qman_pair(ch.prepared.tpc_exec_dev_va, ch.prepared.tpc_rw_qman_hbm_va, err)) {
        release_hbm_images(b, ch);
        return false;
    }
    ch.patches.tpc_sites.clear();  // an hbm_shared TPC image is never host patched
    return true;
}

template <typename Chain>
bool stage_mme_image(const ::ge::CompiledChainImages& c, const ChainBackend& b, ::banz::core::HostEcbArena& arena,
                     Chain& ch, std::string* err) {
    if (c.dyn_hbm_qman_count == 0u && c.mme_rw_qman_hbm_va == 0ULL) {
        ::banz::core::HostEcbSlice s{};
        if (!stage_host_image(arena, c.mme_img, "MME", s, err)) return false;
        ch.mme_host_slice             = s;
        ch.mme_host_ptr               = s.host_ptr;
        ch.prepared.mme_exec_dev_va   = s.dev_va;
        ch.prepared.mme_dyn_core_addr = s.core_addr;
    } else {
        if (!b.stage_hbm_mme_fn) {
            if (err != nullptr) {
                *err = "step chain: kDynHbmQmanMme requires stage_hbm_mme_fn "
                       "(MME image must reside in hbm_shared, not HostEcbArena)";
            }
            return false;
        }
        ch.mme_host_ptr                = nullptr;
        ch.prepared.mme_stat_chunks    = c.mme_stat_chunks;
        ch.prepared.mme_eng_off_chunks = c.mme_eng_off_chunks;
        ch.prepared.mme_single_static  = c.mme_single_static;
        ch.prepared.mme_image_bytes    = static_cast<uint32_t>(c.mme_img.size());
        if (!b.stage_hbm_mme_fn(c.mme_img, ch.prepared, err)) return false;
        if (!::ge::validate_dyn_hbm_qman_pair(ch.prepared.mme_exec_dev_va, ch.prepared.mme_rw_qman_hbm_va, err)) {
            return false;
        }
        ch.patches.mme_sites.clear();  // an hbm_shared MME image is never host patched
        return true;
    }
    ch.prepared.mme_stat_chunks    = c.mme_stat_chunks;
    ch.prepared.mme_eng_off_chunks = c.mme_eng_off_chunks;
    ch.prepared.mme_single_static  = c.mme_single_static;
    ch.prepared.mme_image_bytes    = static_cast<uint32_t>(c.mme_img.size());
    return true;
}

}  // namespace chain_stage_detail

// Stages the TPC and then the MME image of `c` into `ch`; on a refusal every hbm_shared and host-arena image staged
// so far is given back and `err` names the image.
template <typename Chain>
bool stage_compiled_images(const ::ge::CompiledChainImages& c, const ChainBackend& b,
                           ::banz::core::HostEcbArena& arena, Chain& ch, std::string* err) {
    if (!c.tpc_img.empty() && !chain_stage_detail::stage_tpc_image(c, b, arena, ch, err)) return false;
    if (!c.mme_img.empty() && !chain_stage_detail::stage_mme_image(c, b, arena, ch, err)) {
        release_hbm_images(b, ch);
        release_host_images(arena, ch);
        return false;
    }
    return true;
}

// The build options of a direct step chain: one fixed set for every model; only the model's choices differ.
struct StepChainChoices {
    bool     cold_entry         = true;   // invalidate each TPC engine's I-cache on its first op
    bool     smart_cache_inv    = false;  // honor the per op data cache invalidate skips
    bool     mme_b2b_no_eb      = false;  // omit the MME EB between ops whose footprints the planner checked disjoint
    uint64_t mme_rw_qman_hbm_va = 0ULL;   // recipe base 1 of the dynamic HBM QMAN MME stages (0: none)
    uint64_t tpc_rw_qman_hbm_va = 0ULL;   // recipe base 1 of the dynamic HBM QMAN TPC triggers (0: none)
};

inline ::ge::ChainBuildOptions step_chain_options(const StepChainChoices& c) noexcept {
    ::ge::ChainBuildOptions o{};
    o.use_tpc_auto_signal           = true;
    o.enable_shadow_preload         = true;
    o.omit_mme_qman_delay           = true;
    o.in_chain_sob_reset            = true;
    o.initial_cold_icache           = c.cold_entry;
    o.enable_tpc_shadow_preload_fix = true;
    o.enable_mme_hw_autosignal      = true;
    o.enable_mme_b2b_no_eb          = c.mme_b2b_no_eb;
    o.enable_qman_compaction        = true;
    o.enable_qman_delta_compaction  = false;  // explicit tensor and MME base packets: a host patch site is one write
    o.enable_smart_cache_inv        = c.smart_cache_inv;
    o.mme_rw_qman_hbm_va            = c.mme_rw_qman_hbm_va;
    o.tpc_rw_qman_hbm_va            = c.tpc_rw_qman_hbm_va;
    return o;
}

// A compiled step chain made ready for launch: the patch sites of both images through `codec` (the model's sentinel
// numbers; a recipe base 1 block of a dynamic HBM QMAN image is skipped), the header, the staged images, and
// ch.valid from the prepared chain. False only on a scan or staging refusal (`err` names it); a staged chain whose
// prepared form is not valid returns true with ch.valid false. The model sets its own chain facts around the call.
template <typename Chain, typename Codec>
bool stage_scanned_chain(const ::ge::CompiledChainImages& c, const ChainBackend& b, ::banz::core::HostEcbArena& arena,
                         const Codec& codec, Chain& ch, std::string* err) {
    if (!c.tpc_img.empty() &&
        !::banz::core::scan_ecb_image_for_patches(c.tpc_img, c.tpc_stat_chunks, c.tpc_eng_off_chunks, b.num_tpc,
                                                  /*is_mme=*/false, codec, ch.patches.tpc_sites, err,
                                                  c.dyn_hbm_tpc_count > 0u)) {
        return false;
    }
    if (!c.mme_img.empty() &&
        !::banz::core::scan_ecb_image_for_patches(c.mme_img, c.mme_stat_chunks, c.mme_eng_off_chunks, b.num_mme,
                                                  /*is_mme=*/true, codec, ch.patches.mme_sites, err,
                                                  c.dyn_hbm_qman_count > 0u)) {
        return false;
    }
    take_compiled_header(c, b, ch);
    if (!stage_compiled_images(c, b, arena, ch, err)) return false;
    ch.valid = ch.prepared.valid();
    return true;
}

// One chain a layer, all or nothing: `ops_of(layer, ops, err)` gives a layer's launches, `stage(ops, chain, err)` makes
// the staged chain. On a refusal the card images of the layers before it are given back and `out` stays as it was.
template <typename Chain, typename OpsOf, typename Stage>
bool stage_per_layer(uint32_t layers, const ChainBackend& b, OpsOf&& ops_of, Stage&& stage, std::vector<Chain>& out,
                     std::string* err) {
    std::vector<Chain> chains(layers);
    for (uint32_t li = 0u; li < layers; ++li) {
        std::vector<::ge::ChainOpSpec> ops;
        if (ops_of(li, ops, err) && stage(ops, chains[li], err)) continue;
        for (uint32_t k = 0u; k < li; ++k) release_hbm_images(b, chains[k]);
        return false;
    }
    out = std::move(chains);
    return true;
}

}  // namespace banz::core::chain
