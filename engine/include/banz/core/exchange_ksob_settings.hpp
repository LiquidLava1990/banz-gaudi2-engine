// SPDX-License-Identifier: Apache-2.0
#pragma once
// The numbers of the in-chain kSob exchange (banz/core/exchange_ksob.hpp) in one parameter block. A model fills it
// (from its own switches or its spec) and passes it to init; the exchange reads no switch of its own. The defaults
// are the values with no switch set, except `on`, which a caller turns on.

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace banz::core {

// Core switch `BANZ_CORE_KSOB_SUMS=1` (default off): a model whose sums over 2 or 4 cards run on its own host driven path
// takes this exchange for them instead (only "1" turns it on).
inline bool ksob_sums_on() noexcept {
    const char* v = std::getenv("BANZ_CORE_KSOB_SUMS");
    return v != nullptr && std::strcmp(v, "1") == 0;
}

struct KsobSettings {
    bool     on                     = false;                    // master switch; off is refused by init
    bool     two_cards              = false;                    // two cards may sum too; off: four only
    bool     tx_sync                = true;                     // wait for the own sends too (in place safe)
    bool     async_submit           = false;                    // kick now, finish later
    bool     no_host_wait           = true;                     // card fence before the doorbells, no host wait
    size_t   no_host_wait_max_bytes = 64u * 1024u * 1024u;      // largest payload without a host wait
    bool     rs_ag                  = true;                     // two phase reduce scatter plus all gather
    size_t   rs_ag_min_bytes        = 262144u;                  // smallest payload that goes two phase
    bool     rs_ag_dst_cache        = true;                     // keep the peer target addresses of RS+AG
    bool     tx_stage               = true;                     // copy the source to a send bank first
    size_t   tx_stage_max_bytes     = 524288u;                  // largest payload staged
    bool     fused_reduce           = true;                     // the reader sums the peer slots itself
    size_t   fused_reduce_max_bytes = 524288u;                  // largest payload summed by its reader
    bool     bf16_wire              = true;                     // FP32 sums travel as BF16
    bool     warm_icache            = true;                     // warm the reduce kernel code before use
    bool     small_ring128          = false;                    // 128 bank ring for payloads up to 64 KiB
    size_t   min_bytes              = 4096u;                    // smallest payload taken
    uint32_t single_link_bytes      = 65536u;                   // up to this size a call uses one link a peer
    size_t   slot_bytes             = 3u * 1024u * 1024u;       // receive slot a peer and bank
    size_t   max_bytes              = 64u * 1024u * 1024u;      // largest payload taken (0: the slot size)
};

}  // namespace banz::core
