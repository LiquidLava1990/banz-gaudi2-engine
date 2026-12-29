// SPDX-License-Identifier: Apache-2.0
// Card part of the check mode of decode scoring on the matrix engine (BANZ_DECODE_IDX_MME_CHECK=1, card sessions
// only; off by default). One call after phase 1 of a decode index layer: idx_mme_check_launch waits for the chain,
// reads the bound idx_score launch's q and the keys its rows read (banz/core/key_search/idx_score_mme_readback.hpp) and counts the
// launch (banz/core/key_search/idx_score_mme_check.hpp). BANZ_DECODE_IDX_MME_CHECK_EVERY=N checks every Nth call of a layer on a rank
// (unset or 0: every call). Prints, per rank, "[IDX_MME_CHECK] launches=.. over_10=.. off_grid=..
// max_spread=.. rank=.. layer=.. q=.. k=.." on its first launch, on every launch past the limit or off the grid,
// and every 512th launch.
#pragma once

#include "banz/hw_direct_scal.hpp"
#include "banz/core/key_search/idx_score_mme_readback.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace banz {

inline uint32_t idx_mme_check_every() noexcept {
    static const uint32_t n = [] {
        const char*         v = std::getenv("BANZ_DECODE_IDX_MME_CHECK_EVERY");
        const unsigned long e = v == nullptr ? 0ul : std::strtoul(v, nullptr, 10);
        return e == 0ul ? 1u : static_cast<uint32_t>(e);
    }();
    return n;
}

// True on every Nth call of layer li on this thread (each rank has its own thread).
inline bool idx_mme_check_due(uint32_t li) noexcept {
    thread_local std::array<uint32_t, 128> calls{};
    if (li >= calls.size()) return true;
    return calls[li]++ % idx_mme_check_every() == 0u;
}

// D2H through the card's scratch buffer, a scratch at a time.
inline bool idx_mme_read_card(::ge::DirectScalCard& dev, uint64_t va, void* dst, uint64_t bytes, std::string* err) {
    const uint64_t cap = dev.scratch_bytes();
    if (cap == 0u || dev.scratch_host_ptr() == nullptr) return idx_mme_refuse(err, "no scratch buffer for D2H");
    auto* out = static_cast<uint8_t*>(dst);
    for (uint64_t off = 0u; off < bytes; off += cap) {
        const uint64_t n = std::min<uint64_t>(cap, bytes - off);
        if (!dev.memcpy_d2h(dev.scratch_dev_va(), va + off, n, nullptr, err)) return false;
        std::memcpy(out + off, dev.scratch_host_ptr(), static_cast<size_t>(n));
    }
    return true;
}

// Checks one bound idx_score launch; true when off, not due, or counted. False with *err on a refused launch or a
// failed read.
inline bool idx_mme_check_launch(::ge::DirectScalCard& dev, uint32_t rank, uint32_t li,
                                 const ::ge::TpcLaunchParams& score_tp, uint64_t (*va_of)(const ::ge::BlockTpcTensor&),
                                 std::string* err) {
    if (!idx_score_mme_check_on() || !idx_mme_check_due(li)) return true;
    if (!dev.wait_chain(err, 5000.0)) return false;
    const IdxMmeRead read = [&dev](uint64_t va, void* dst, uint64_t bytes, std::string* e) {
        return idx_mme_read_card(dev, va, dst, bytes, e);
    };
    IdxMmeSpread s;
    if (!idx_mme_check_spread(score_tp.tensors, score_tp.srfs, va_of, read, s, err)) return false;
    thread_local IdxMmeCheckCounts counts;
    counts.add(s);
    if (counts.launches == 1u || !s.ok() || counts.launches % 512u == 0u) {
        std::fprintf(stderr, "%s rank=%u layer=%u q=%d k=%d\n", counts.line().c_str(), rank, li, s.q, s.k);
    }
    return true;
}

}  // namespace banz
