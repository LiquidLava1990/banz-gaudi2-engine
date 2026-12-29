#pragma once
// Core exchange between cards: the signal counter (SOB) slice of a second receive ring inside a card's SOB pool, for
// any bank count. Layout from the pool base: `low_guard` SOBs of other users, then the first ring (`first_ring_banks`
// receive SOBs, one pre SOB, `first_ring_banks` second phase SOBs), then this ring (`NBanks` receive SOBs and one pre
// SOB of its own), and `top_guard` SOBs of other users at the top of the pool. Each bank has one receive SOB whatever
// the card count (every peer's writes count into it), so the slice is the same on TP1, TP2, TP4 and TP8. Pure and
// fail closed: a pool too small, an ID above the card's limit, a slice across a 2048 SOB monitor group, an invalid
// remote offset or the forbidden address refuse with a reason.

#include "banz/roce_inchain_doorbell.hpp"

#include <array>
#include <cstdint>

namespace banz::core {

// Where the slice sits in the pool.
struct ExchangeSobPool {
    uint32_t low_guard        = 0u;  // SOBs below the first ring
    uint32_t first_ring_banks = 0u;  // the first ring holds 2 x banks + 1 SOBs
    uint32_t top_guard        = 0u;  // SOBs at the top of the pool
    uint32_t forbidden_lbu32  = 0u;  // an address no SOB of the slice may have
};

// The smallest pool that holds the guards, the first ring and a ring of `banks` banks.
constexpr uint32_t exchange_sob_pool_min(const ExchangeSobPool& p, uint32_t banks) noexcept {
    return p.low_guard + p.top_guard + p.first_ring_banks + 1u + p.first_ring_banks + banks + 1u;
}

template <uint32_t NBanks>
struct ExchangeRingSobs {
    bool                          valid          = false;
    uint32_t                      min_pool_sobs  = 0u;
    uint32_t                      ring_sob_first = 0u;
    uint32_t                      ring_sob_last  = 0u;
    uint32_t                      ring_pre_sob   = 0u;
    std::array<uint16_t, NBanks>  sob_id{};
    std::array<uint64_t, NBanks>  sob_lbw64{};
    std::array<uint32_t, NBanks>  sob_lbw27{};
    std::array<uint32_t, NBanks>  sob_lbu32{};
    uint16_t                      pre_sob_id     = 0u;
    uint64_t                      pre_sob_lbw64  = 0u;
    uint32_t                      pre_sob_lbw27  = 0u;
    uint32_t                      pre_sob_lbu32  = 0u;
    const char*                   reject_reason  = nullptr;
};

namespace exchange_sobs_detail {

template <uint32_t NBanks>
bool refuse(ExchangeRingSobs<NBanks>& out, uint32_t min_pool, const char* why) noexcept {
    out               = ExchangeRingSobs<NBanks>{};
    out.min_pool_sobs = min_pool;
    out.reject_reason = why;
    return false;
}

// The three addresses of SOB `id` on `sm_dcore`, checked as a remote target and against the forbidden address.
inline bool sob_addrs(uint32_t sm_dcore, uint16_t id, uint32_t forbidden, uint64_t& lbw64, uint32_t& lbw27,
                      uint32_t& lbu32) noexcept {
    return inchain_roce::compute_sm_sob_addrs(sm_dcore, id, lbw64, lbw27, lbu32) &&
           inchain_roce::validate_remote_sob_lbw27(lbw27) && lbu32 != forbidden;
}

}  // namespace exchange_sobs_detail

// Plans the slice of a ring of NBanks banks in the pool [pool_base, pool_base + pool_size) of SM `sm_dcore`.
template <uint32_t NBanks>
bool plan_exchange_ring_sobs(uint32_t sm_dcore, uint32_t pool_base, uint32_t pool_size, const ExchangeSobPool& p,
                             ExchangeRingSobs<NBanks>& out) noexcept {
    namespace d          = exchange_sobs_detail;
    const uint32_t min_p = exchange_sob_pool_min(p, NBanks);
    out                  = ExchangeRingSobs<NBanks>{};
    out.min_pool_sobs    = min_p;
    if (sm_dcore > inchain_roce::kG2MaxDcoreIndex) return d::refuse(out, min_p, "sm_dcore exceeds Gaudi 2 DCORE limit");
    if (pool_size < min_p) return d::refuse(out, min_p, "SOB pool smaller than the guards and both rings need");
    if (pool_base > inchain_roce::kG2MaxSobId) {
        return d::refuse(out, min_p, "pool base exceeds Gaudi 2 SOB ID limit (8191)");
    }
    const uint32_t first_ring = pool_base + p.low_guard;
    const uint32_t ring_first = first_ring + 2u * p.first_ring_banks + 1u;
    const uint32_t ring_last  = ring_first + (NBanks - 1u);
    const uint32_t ring_pre   = ring_last + 1u;
    if (ring_pre >= pool_base + (pool_size - p.top_guard)) {
        return d::refuse(out, min_p, "ring SOB slice overlaps the top guard");
    }
    if (ring_pre > inchain_roce::kG2MaxSobId) {
        return d::refuse(out, min_p, "ring SOB index exceeds Gaudi 2 SOB ID limit");
    }
    if ((first_ring >> inchain_roce::kG2SobBankGroupShift) != (ring_pre >> inchain_roce::kG2SobBankGroupShift)) {
        return d::refuse(out, min_p, "ring SOBs cross a 2048 SOB monitor group boundary");
    }
    for (uint32_t b = 0u; b < NBanks; ++b) {
        out.sob_id[b] = static_cast<uint16_t>(ring_first + b);
        if (!d::sob_addrs(sm_dcore, out.sob_id[b], p.forbidden_lbu32, out.sob_lbw64[b], out.sob_lbw27[b],
                          out.sob_lbu32[b])) {
            return d::refuse(out, min_p, "invalid or forbidden ring receive SOB address");
        }
    }
    out.pre_sob_id = static_cast<uint16_t>(ring_pre);
    if (!d::sob_addrs(sm_dcore, out.pre_sob_id, p.forbidden_lbu32, out.pre_sob_lbw64, out.pre_sob_lbw27,
                      out.pre_sob_lbu32)) {
        return d::refuse(out, min_p, "invalid or forbidden ring pre SOB address");
    }
    out.ring_sob_first = ring_first;
    out.ring_sob_last  = ring_last;
    out.ring_pre_sob   = ring_pre;
    out.valid          = true;
    return true;
}

}  // namespace banz::core
