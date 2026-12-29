// Core step chain: a made up card for host tests and dry runs of a step chain engine: launches and waits that cost
// nothing (or go to the caller), and card memory that hands out rising addresses. The caller sets the compile call.
// Header only; no real card takes this path.
#pragma once

#include "banz/core/chain/chain_backend.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace banz::core::chain {

inline constexpr uint32_t kMadeUpHbmBase  = 0x02000000u;
inline constexpr uint32_t kMadeUpCoreBase = 0x41000000u;

// Card memory of a chain image: the next free place, in the 4 GiB window of the image's recipe base 1 block.
inline bool place_made_up_image(uint32_t& next, uint64_t rw_qman_va, size_t bytes, uint64_t& exec_va,
                                uint32_t& core_addr, uint32_t& image_bytes, std::string* err) {
    if (!::ge::validate_dyn_hbm_qman_va(rw_qman_va, err)) return false;
    const size_t align = ::ge::kDynHbmQmanOffsetAlignBytes;
    exec_va            = (rw_qman_va & 0xFFFFFFFF00000000ULL) | next;
    core_addr          = kMadeUpCoreBase + (next - kMadeUpHbmBase);
    image_bytes        = static_cast<uint32_t>(bytes);
    next += static_cast<uint32_t>((bytes + align - 1u) / align * align);
    return true;
}

inline void bind_made_up_card(ChainBackend& b, ChainBackend::LaunchAsyncFn launch = {}, ChainBackend::WaitChainFn wait = {}) {
    b.use_scal_host_ecb = false;
    b.launch_async_fn   = launch ? std::move(launch) : [](const ::ge::PreparedChain&, std::string*) { return true; };
    b.launch_sync_fn    = [la = b.launch_async_fn](const ::ge::PreparedChain& ch, double, std::string* err) { return la(ch, err); };
    b.wait_chain_fn     = wait ? std::move(wait) : [](double, std::string*) { return true; };
    auto next           = std::make_shared<uint32_t>(kMadeUpHbmBase);
    b.stage_hbm_mme_fn  = [next](const std::vector<uint8_t>& img, ::ge::PreparedChain& io, std::string* err) {
        return place_made_up_image(*next, io.mme_rw_qman_hbm_va, img.size(), io.mme_exec_dev_va, io.mme_dyn_core_addr,
                                   io.mme_image_bytes, err);
    };
    b.stage_hbm_tpc_fn = [next](const std::vector<uint8_t>& img, ::ge::PreparedChain& io, std::string* err) {
        return place_made_up_image(*next, io.tpc_rw_qman_hbm_va, img.size(), io.tpc_exec_dev_va, io.tpc_dyn_core_addr,
                                   io.tpc_image_bytes, err);
    };
}

}  // namespace banz::core::chain
