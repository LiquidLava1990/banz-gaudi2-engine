// SPDX-License-Identifier: Apache-2.0
// The card side of the core sum chain without a card, for the host tests of step list chains: endpoints, a receive SOB
// ring and the send stage's patches made up, what a test asks for counted in a CardLog, and the sync numbers a chain
// is compiled with.
#pragma once

#include "banz/core/chain/step_list_run.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace banz::testing {

namespace sc  = ::banz::core::chain;
namespace icr = ::banz::inchain_roce;

inline constexpr uint64_t kHbm    = 0x1001000100000000ull;
inline constexpr uint32_t kNumTpc = 24u;

struct CardLog {
    uint32_t    prepared  = 0u;
    uint32_t    committed = 0u;
    uint32_t    aborted   = 0u;
    bool        fail_prep = false;
    std::string last_abort;
};

inline sc::SumChainCard make_card(uint32_t cards, uint32_t rank, CardLog& log) {
    sc::SumChainCard c{};
    c.rank                = rank;
    c.world_size          = cards;
    c.provisioned_links   = 3u;
    c.single_link_bytes   = 0u;
    c.small_ring128_ready = true;
    c.has_rwq             = true;
    c.num_endpoints       = std::min<uint32_t>(sc::kSumChainMaxDoorbells, (cards - 1u) * 3u);
    for (uint32_t i = 0u; i < c.num_endpoints; ++i) {
        c.ep_db_fifo_lbw64[i] = icr::kG2Nic0Umr0Doorbell0Base + i * icr::kG2NicUmrPageStride;
        c.ep_db_dw1[i]        = (i << 24u) | (3000u + i);
    }
    for (uint32_t k = 0u; k < sc::kSumChainRingBanks; ++k) c.small_sob_id[k] = static_cast<uint16_t>(2100u + k);
    const uint32_t eps = c.num_endpoints;
    c.prepare_batch_fn = [&log, cards, eps](const uint64_t* src, const uint64_t* dst, uint32_t n, size_t elems,
                                            std::vector<sc::SumChainSlotPatch>& out, std::string* err) {
        if (log.fail_prep) {
            if (err != nullptr) *err = "send stage refused";
            return false;
        }
        out.assign(n, sc::SumChainSlotPatch{});
        for (uint32_t k = 0u; k < n; ++k) {
            auto& p         = out[k];
            p.bank          = log.prepared + k;
            p.rx_sob_id     = static_cast<uint16_t>(2100u + ((log.prepared + k) % 128u));
            p.rx_sob_lbw64  = 0x7000000000ull + (log.prepared + k) * 4u;
            p.num_doorbells = std::min<uint32_t>(eps, (cards - 1u) * std::max(1u, sc::kSumChainMaxDoorbells / (cards - 1u)));
            p.num_doorbells = std::min<uint32_t>(p.num_doorbells, (cards - 1u) * 3u);
            bool tx_sync    = false;
            if (!icr::resolve_ksob_effective_tx_sync(true, true, src[k], dst[k], elems * 2u, tx_sync, err)) return false;
            p.wait_target = static_cast<uint16_t>(tx_sync ? 2u * p.num_doorbells : p.num_doorbells);
            for (uint32_t d = 0u; d < p.num_doorbells; ++d) p.dw0[d] = 0xAB000000u | d;
            for (uint32_t r = 0u; r < cards; ++r) p.rank_rx_va[r] = kHbm + 0x8000000ull + r * 0x100000ull;
        }
        log.prepared += n;
        return true;
    };
    c.commit_target_fn    = [&log](const std::vector<sc::SumChainSlotPatch>& p) { log.committed += p.size(); };
    c.abort_collective_fn = [&log](const std::string& why) {
        ++log.aborted;
        log.last_abort = why;
    };
    return c;
}

inline ge::ChainSyncConfig sm1_sync() {
    ge::ChainSyncConfig cfg{};
    cfg.num_tpc      = kNumTpc;
    cfg.num_mme      = 2u;
    cfg.sm_index     = 1u;
    cfg.sm_base_addr = icr::kG2Dcore0SmObjsBase + icr::kG2DcoreStride;
    for (uint32_t k = 0u; k < 16u; ++k) cfg.tpc_sobs[k] = static_cast<uint16_t>(2544u + k);
    for (uint32_t k = 0u; k < 8u; ++k) cfg.mme_sobs[k] = static_cast<uint16_t>(2536u + k);
    for (uint32_t i = 0u; i < 24u; ++i) cfg.mon_tpc[i] = static_cast<uint16_t>(384u + i);
    for (uint32_t j = 0u; j < 2u; ++j) cfg.mon_mme[j] = static_cast<uint16_t>(408u + j);
    return cfg;
}

}  // namespace banz::testing
