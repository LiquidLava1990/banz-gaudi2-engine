// Core step chain: the card side of a step chain engine (compile, launch, wait, HBM staging of an image, the card's
// facts), the same for every model. A model's backend derives from it and adds only what its own engine reads.
// Header only, no switch. bind_direct_scal_card fills it from a real card; a card type that lacks a call leaves that
// call to the synchronous form (launch, wait) or unset (HBM staging, kernel epoch, chain pool budget).
#pragma once

#include "banz/core/chain_pool_budget.hpp"
#include "banz/hw_direct_scal.hpp"

#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace banz::core::chain {

inline constexpr uint32_t kChainBackendDefaultTpcCores = 24u;
inline constexpr uint64_t kChainBackendDefaultSramBase = 0x1000FFFFFD000000ULL;
inline constexpr uint64_t kChainBackendG2SramBytes     = 50329600ULL;  // Live Gaudi 2 usable SRAM

struct ChainBackend {
    using CompileFn = std::function<bool(const std::vector<::ge::ChainOpSpec>& ops,
                                         const ::ge::ChainBuildOptions& opts,
                                         ::ge::CompiledChainImages& out,
                                         std::string* err)>;
    using LaunchSyncFn  = std::function<bool(const ::ge::PreparedChain& ch, double timeout_ms, std::string* err)>;
    using LaunchAsyncFn = std::function<bool(const ::ge::PreparedChain& ch, std::string* err)>;
    using WaitChainFn   = std::function<bool(double timeout_ms, std::string* err)>;
    using StageHbmMmeFn =
        std::function<bool(const std::vector<uint8_t>& mme_img, ::ge::PreparedChain& io_chain, std::string* err)>;
    using StageHbmTpcFn =
        std::function<bool(const std::vector<uint8_t>& tpc_img, ::ge::PreparedChain& io_chain, std::string* err)>;
    using FreeHbmChainFn    = std::function<void(::ge::PreparedChain& ch)>;
    using LiveKernelEpochFn = std::function<uint64_t()>;
    // A ready command buffer on the ordered compute queue (its completion target out), and a wait for a target.
    using SubmitCcbFn  = std::function<bool(const std::vector<uint8_t>& pkt, uint64_t* target, std::string* err)>;
    using WaitTargetFn = std::function<bool(uint64_t target, double timeout_ms, std::string* err)>;

    void*    owner_scal        = nullptr;
    uint64_t owner_instance_id = 0ULL;
    uint64_t kernel_epoch      = 1ULL;
    uint32_t num_tpc           = kChainBackendDefaultTpcCores;
    uint32_t num_mme           = 2u;
    uint64_t sram_base         = kChainBackendDefaultSramBase;
    uint64_t sram_bytes        = kChainBackendG2SramBytes;
    bool     use_scal_host_ecb = false;
    bool     ordered_async     = false;  // the card launches chains asynchronously, in submission order
    // The card's chain pool budget (nullptr when off): the Host-ECB arenas place their slabs through it.
    ::banz::core::ChainPoolBudget* chain_pool_budget = nullptr;
    CompileFn         compile_fn;
    LaunchSyncFn      launch_sync_fn;
    LaunchAsyncFn     launch_async_fn;
    WaitChainFn       wait_chain_fn;
    StageHbmMmeFn     stage_hbm_mme_fn;
    StageHbmTpcFn     stage_hbm_tpc_fn;
    FreeHbmChainFn    free_hbm_chain_fn;
    LiveKernelEpochFn live_kernel_epoch_fn;
    SubmitCcbFn       submit_ccb_fn;   // unset: the card takes no ordered command buffer
    WaitTargetFn      wait_target_fn;
};

namespace chain_backend_detail {

template <typename CardT>
void bind_card_compile(CardT& card, ChainBackend& b) {
    b.compile_fn = [&card](const std::vector<::ge::ChainOpSpec>& ops, const ::ge::ChainBuildOptions& opts,
                           ::ge::CompiledChainImages& out, std::string* err) -> bool {
        if constexpr (requires { card.compile_chain_images(ops, opts, out, err); }) {
            return card.compile_chain_images(ops, opts, out, err);
        } else {
            ::ge::ChainSyncConfig sync_cfg{};
            if (!card.get_chain_sync_config(sync_cfg, err)) return false;
            return ::ge::compile_chain_images(ops, sync_cfg, opts, out, err);
        }
    };
}

template <typename CardT>
void bind_card_launch(CardT& card, ChainBackend& b) {
    b.launch_sync_fn = [&card](const ::ge::PreparedChain& ch, double timeout_ms, std::string* err) -> bool {
        return card.launch_chain_sync(ch, nullptr, err, timeout_ms);
    };
    b.launch_async_fn = [&card](const ::ge::PreparedChain& ch, std::string* err) -> bool {
        if constexpr (requires { card.has_async_chain(); card.launch_chain_async(ch, err); }) {
            return card.has_async_chain() ? card.launch_chain_async(ch, err)
                                          : card.launch_chain_sync(ch, nullptr, err, 5000.0);
        } else {
            return card.launch_chain_sync(ch, nullptr, err, 5000.0);
        }
    };
    b.wait_chain_fn = [&card](double timeout_ms, std::string* err) -> bool {
        if constexpr (requires { card.wait_chain(err, timeout_ms); }) {
            return card.wait_chain(err, timeout_ms);
        } else {
            (void)timeout_ms;
            (void)err;
            return true;
        }
    };
    std::string probe;
    if constexpr (requires {
                      card.has_async_chain();
                      card.launch_chain_async(std::declval<const ::ge::PreparedChain&>(), &probe);
                      card.wait_chain(&probe, 5000.0);
                  }) {
        b.ordered_async = card.has_async_chain();
    }
    if constexpr (requires(const std::vector<uint8_t>& pkt, uint64_t* t, std::string* e) {
                      card.submit_compute_ccb(pkt, t, nullptr, e);
                      card.wait_compute_cg(uint64_t{0}, 5000.0, e);
                  }) {
        b.submit_ccb_fn = [&card](const std::vector<uint8_t>& pkt, uint64_t* target, std::string* err) -> bool {
            return card.submit_compute_ccb(pkt, target, nullptr, err);
        };
        b.wait_target_fn = [&card](uint64_t target, double timeout_ms, std::string* err) -> bool {
            return card.wait_compute_cg(target, timeout_ms, err);
        };
    }
}

template <typename CardT>
void bind_card_hbm(CardT& card, ChainBackend& b) {
    if constexpr (requires(const std::vector<uint8_t>& img, ::ge::PreparedChain& io, std::string* e) {
                      card.stage_hbm_mme_chain_image(img, io, e);
                      card.stage_hbm_tpc_chain_image(img, io, e);
                      card.free_prepared_chain(io);
                  }) {
        b.stage_hbm_mme_fn = [&card](const std::vector<uint8_t>& mme_img, ::ge::PreparedChain& io_chain,
                                     std::string* err) -> bool {
            return card.stage_hbm_mme_chain_image(mme_img, io_chain, err);
        };
        b.stage_hbm_tpc_fn = [&card](const std::vector<uint8_t>& tpc_img, ::ge::PreparedChain& io_chain,
                                     std::string* err) -> bool {
            return card.stage_hbm_tpc_chain_image(tpc_img, io_chain, err);
        };
        b.free_hbm_chain_fn = [&card](::ge::PreparedChain& ch) noexcept { card.free_prepared_chain(ch); };
    }
}

}  // namespace chain_backend_detail

// Fills the card part of `b` from a real `ge::DirectScalCard` (instantiated only when linked with banz_f1).
template <typename CardT>
void bind_direct_scal_card(CardT& card, ChainBackend& b) {
    std::string init_err;
    (void)card.init_chain_sync(&init_err);
    b.owner_scal        = card.scal_handle();
    b.owner_instance_id = card.scal_instance_id();
    b.kernel_epoch      = card.kernel_epoch();
    b.num_tpc           = card.chain_num_tpc();
    b.num_mme           = card.chain_num_mme();
    b.sram_base         = card.sram_base_addr();
    b.sram_bytes        = card.sram_size_bytes();
    b.use_scal_host_ecb = true;
    if constexpr (requires { card.chain_pool_budget(); }) b.chain_pool_budget = card.chain_pool_budget();
    b.live_kernel_epoch_fn = [&card]() noexcept -> uint64_t { return card.kernel_epoch(); };
    chain_backend_detail::bind_card_compile(card, b);
    chain_backend_detail::bind_card_launch(card, b);
    chain_backend_detail::bind_card_hbm(card, b);
}

}  // namespace banz::core::chain
