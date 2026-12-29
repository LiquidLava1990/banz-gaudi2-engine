// SPDX-License-Identifier: Apache-2.0
// core_moe_route_bucket_oncard as host code, written from its contract (MOE_ONCARD_ROUTE_ABI.md) and from nothing the
// host planner uses: what the card's kernel has to write, word by word, from the launch it is given.
#pragma once

#include "banz/core/chain/route_bucket.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <vector>

namespace route_bucket_reference {

namespace ch = banz::core::chain;

inline uint64_t tensor_va(const ::ge::BlockTpcTensor& t) { return (uint64_t(t.base_addr_high) << 32u) | t.base_addr_low; }

// `at(va)`: the word at a card address.
template <class At>
void run(const ::ge::TpcLaunchParams& p, At at) {
    const auto word = [&](uint32_t tensor, size_t i) -> uint32_t& { return *at(tensor_va(p.tensors[tensor]) + i * 4u); };
    const uint32_t rows = p.srfs[0], top_k = p.srfs[1], n_local = p.srfs[2], rank = p.srfs[3], world = p.srfs[4], cap = p.srfs[5],
                   heights = p.srfs[6], seq = p.srfs[7];
    const uint32_t bucket_rows = p.tensors[0].dim_1_size, line = p.tensors[3].dim_0_size;
    enum { kIds, kW, kLast, kPlan, kTok, kRw, kExp, kRow };
    const auto plan = [&](uint32_t l, uint32_t i) -> uint32_t& { return word(kPlan, size_t(l) * line + i); };

    ch::RouteBucketHead h;
    h.magic = ch::kRouteBucketMagic, h.status = ch::kRouteOk, h.seq = seq;
    std::vector<uint32_t> cnt(n_local, 0u), total(n_local, 0u), first(n_local, 0u), off(n_local, 0u), order;
    const auto            local = [&](uint32_t pick) -> int32_t {
        const int32_t e = static_cast<int32_t>(word(kIds, pick));
        if (e < 0 || uint32_t(e) % world != rank || uint32_t(e) / world >= n_local) return -1;
        return static_cast<int32_t>(uint32_t(e) / world);
    };
    for (uint32_t r = 0u; r < rows; ++r) {
        bool bad = false;
        for (uint32_t k = 0u; k < top_k; ++k) {
            const uint32_t i = r * top_k + k;
            bad              = bad || (word(kW, i) & 0x7F800000u) == 0x7F800000u;
            if (const int32_t e = local(i); e >= 0) ++cnt[uint32_t(e)], ++h.routed;
        }
        if (bad && h.bad_rows++ == 0u) h.first_bad_row = static_cast<int32_t>(r);
    }
    uint32_t top = 0u;
    for (uint32_t b = 0u; b < 7u; ++b) top = (heights >> b & 1u) != 0u ? 4u << b : top;
    const auto fit = [&](uint32_t n) {
        for (uint32_t b = 0u; b < 7u; ++b) {
            if ((heights >> b & 1u) != 0u && n <= (4u << b)) return 4u << b;
        }
        return top;
    };
    for (uint32_t e = 0u; e < n_local; ++e) {
        if (cnt[e] == 0u) { ++h.skipped; continue; }
        const uint32_t rest = cnt[e] % top;
        first[e]            = cnt[e] > top ? top : fit(cnt[e]);
        total[e]            = cnt[e] > top ? cnt[e] / top * top + (rest != 0u ? fit(rest) : 0u) : first[e];
        h.total_rows += total[e];
        order.push_back(e);
    }
    h.active = static_cast<uint32_t>(order.size());
    std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        return first[a] != first[b] ? first[a] > first[b] : total[a] > total[b];
    });
    uint32_t next = 0u;
    for (uint32_t e : order) {
        off[e] = next, next += total[e];
        h.layout_sum += ch::route_bucket_layout_term(e, off[e]);
    }
    if (h.total_rows > cap) h.status = ch::kRouteOverCap;

    for (uint32_t i = 0u; i < line; ++i) {
        const bool in = i < n_local, on = in && cnt[i] != 0u;
        const bool kept             = on && word(kLast, i) != 0u;
        plan(ch::kRouteCounts, i)   = on ? cnt[i] : 0u;
        plan(ch::kRouteRowOff, i)   = on ? off[i] : 0xFFFFFFFFu;
        plan(ch::kRouteSkip, i)     = on ? 0u : 1u;
        plan(ch::kRouteKeep, i)     = on ? (kept ? 3u : 1u) : 0u;
        plan(ch::kRouteHead, i)     = 0u;
        word(kLast, i)              = on ? 1u : 0u;
        h.kept += kept ? 1u : 0u;
    }
    if (h.status == ch::kRouteOk) {
        for (uint32_t i = 0u; i < bucket_rows * top_k; ++i) word(kRow, i) = 0xFFFFFFFFu;
        for (uint32_t e : order) {
            for (uint32_t r = off[e] + cnt[e]; r < off[e] + total[e]; ++r) word(kTok, r) = word(kExp, r) = 0xFFFFFFFFu, word(kRw, r) = 0u;
        }
        for (uint32_t i = 0u; i < rows * top_k; ++i) {
            const int32_t e = local(i);
            if (e < 0) continue;
            const uint32_t r = off[uint32_t(e)]++;
            word(kTok, r) = i / top_k, word(kRw, r) = word(kW, i), word(kExp, r) = uint32_t(e), word(kRow, i) = r;
        }
    }
    uint32_t words[sizeof(h) / 4u];
    std::memcpy(words, static_cast<const void*>(&h), sizeof(h));
    for (size_t i = 0u; i < std::size(words); ++i) plan(ch::kRouteHead, uint32_t(i)) = words[i];
}

}  // namespace route_bucket_reference
