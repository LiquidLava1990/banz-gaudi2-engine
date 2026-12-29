// SPDX-License-Identifier: Apache-2.0
// Made up cards for the ranks' sums (banz/core/session/card_sums.hpp): card memory is host memory, a copy packet holds
// its transfer and runs when it is submitted, the mesh and the in chain exchange add on the host. Every call of a rank
// is one line of its log, addresses relative to the arena or to the card's memory, so two builds can be compared.
#pragma once

#include "banz/core/exchange_host_sum.hpp"
#include "banz/direct_roce_nic.hpp"

#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace toy_sums {

inline constexpr uint32_t kCards     = 8u;
inline constexpr size_t   kCardBytes = 4u << 20;
inline constexpr uint64_t kSramAt    = 3u << 20;  // the card's memory from here on answers as SRAM

struct Card {
    std::vector<uint8_t>     mem = std::vector<uint8_t>(kCardBytes);
    std::vector<std::string> log;
    const uint8_t*           arena       = nullptr;
    size_t                   arena_bytes = 0u;
    int                      calls = 0, fail_at = -1;  // the call that fails, counted over all calls of the rank

    uint64_t base() const { return reinterpret_cast<uint64_t>(mem.data()); }
    uint64_t sram_base_addr() const { return base() + kSramAt; }
    uint64_t sram_size_bytes() const { return kCardBytes - kSramAt; }
    std::string at(uint64_t va) const {
        const auto a = reinterpret_cast<uint64_t>(arena);
        return va >= a && va < a + arena_bytes ? "arena+" + std::to_string(va - a) : "card+" + std::to_string(va - base());
    }
    bool note(const std::string& what, uint64_t dst, uint64_t src, uint64_t n) {
        const bool ok = calls++ != fail_at;
        log.push_back(what + " " + at(dst) + " from " + at(src) + " bytes " + std::to_string(n) + (ok ? "" : " fails"));
        return ok;
    }
    bool copy(const std::string& what, uint64_t dst, uint64_t src, uint64_t n) {
        if (!note(what, dst, src, n)) return false;
        std::memcpy(reinterpret_cast<void*>(dst), reinterpret_cast<const void*>(src), n);
        return true;
    }
    bool memcpy_d2h(uint64_t dst, uint64_t src, uint64_t n, std::nullptr_t, std::string*) { return copy("out", dst, src, n); }
    bool memcpy_h2d(uint64_t dst, uint64_t src, uint64_t n, std::nullptr_t, std::string*) { return copy("back", dst, src, n); }
};

// The runner's own copy streams: a packet is one transfer's words.
struct Own {
    struct Ring {
        const char* name;
        uint64_t    done = 0u;
    };
    Card* card  = nullptr;
    bool  ready = true;
    Ring  tx{"tx"}, rx{"rx"};

    std::vector<uint8_t> build_xfer_pkt(ge::SchedPdmaDir dir, uint64_t dst, uint64_t src, uint32_t bytes, uint8_t kind,
                                        ge::PdmaReductionOpt red) const {
        const uint64_t       w[6] = {uint64_t(dir), dst, src, bytes, kind, red.enabled ? 1u + red.reduction_op + 16u * red.reduction_dtype : 0u};
        std::vector<uint8_t> p(sizeof(w));
        std::memcpy(p.data(), w, sizeof(w));
        return p;
    }
    bool submit_pkt(Ring& ring, const uint8_t* pkt, uint32_t len, uint64_t& target) {
        uint64_t w[6];
        if (len != sizeof(w)) return false;
        std::memcpy(w, pkt, sizeof(w));
        const std::string what = std::string(ring.name) + " dir " + std::to_string(w[0]) + " kind " + std::to_string(w[4]) + " red " + std::to_string(w[5]);
        target                 = ++ring.done;
        if (w[5] == 0u) return card->copy(what, w[1], w[2], w[3]);
        if (!card->note(what, w[1], w[2], w[3])) return false;
        auto* const           to       = reinterpret_cast<uint16_t*>(w[1]);
        const uint16_t* const parts[2] = {to, reinterpret_cast<const uint16_t*>(w[2])};
        return banz::core::host_sum_bf16(parts, 2u, w[3] / 2u, to);
    }
    bool wait_tgt(Ring& ring, uint64_t target, double ms) {
        card->log.push_back(std::string("wait ") + ring.name + " " + std::to_string(target) + " ms " + std::to_string(int(ms)));
        return target <= ring.done;
    }
};

// What the ranks of one mesh call share: the last to arrive adds, all leave together.
struct Meet {
    banz::AtomicSpinBarrier in, out;
    std::array<uint64_t, kCards> src{}, dst{};
    uint32_t world = 1u;
    void     reset(uint32_t n) {
        world = n;
        in.reset(n);
        out.reset(n);
    }
    void add(uint32_t r, uint64_t from, uint64_t to, size_t numel) {
        src[r] = from;
        dst[r] = to;
        in.arrive_and_wait();
        const uint16_t* parts[kCards]{};
        for (uint32_t k = 0u; k < world; ++k) parts[k] = reinterpret_cast<const uint16_t*>(src[k]);
        std::vector<uint16_t> sum(numel);
        banz::core::host_sum_bf16(parts, world, numel, sum.data());
        out.arrive_and_wait();
        std::memcpy(reinterpret_cast<void*>(to), sum.data(), numel * 2u);
        out.arrive_and_wait();
    }
};

struct Mesh {
    Meet  meet;
    Card* cards = nullptr;
    bool  ordered = false, poisoned = false;
    int   fail_rank = -1;
    bool  deterministic_fixed_order_enabled() const { return ordered; }
    bool  is_deterministic_poisoned() const { return poisoned; }
    void  set_deterministic_fixed_order(bool on, banz::DeterministicArAlgorithm = {}, size_t = 0u, bool = false) { ordered = on; }
    void  shutdown() {}
    bool  allreduce_device_bf16_rank(uint32_t r, uint64_t src, size_t numel, bool own_add, double ms, std::string* err, const uint64_t* dst) {
        const bool ok = int(r) != fail_rank;
        cards[r].log.push_back("mesh " + cards[r].at(src) + " to " + cards[r].at(dst[r]) + " n " + std::to_string(numel) +
                               (own_add ? " network add" : " in order") + " ms " + std::to_string(int(ms)) + (ok ? "" : " fails"));
        meet.add(r, src, dst[r], numel);
        if (!ok && err != nullptr) *err = "toy";
        return ok;
    }
};

struct Chain {
    Meet*    meet = nullptr;
    Card*    cards = nullptr;
    uint32_t rank = 0u;
    size_t   floor = 4096u;
    int      fail_rank = -1;
    void     clear() { meet = nullptr; }
    bool     supports_payload(size_t bytes) const { return meet != nullptr && bytes >= floor; }
    bool     allreduce_bf16(uint64_t src, uint64_t dst, size_t numel, double ms, std::string* err) {
        const bool ok = int(rank) != fail_rank;
        cards[rank].log.push_back("chain " + cards[rank].at(src) + " to " + cards[rank].at(dst) + " n " + std::to_string(numel) + " ms " +
                                  std::to_string(int(ms)) + (ok ? "" : " fails"));
        meet->add(rank, src, dst, numel);
        if (!ok && err != nullptr) *err = "toy";
        return ok;
    }
};

// The pinned arena on plain memory, its device addresses the host's own.
struct Arena {
    std::vector<uint8_t> mem;
    size_t               slot = 0u;
    uint32_t             world = 0u;
    bool                 refuse_huge = false;
    int                  inits = 0;
    bool init(uint32_t cards, size_t bytes, int, bool huge, std::string* err) {
        ++inits;
        if (huge && refuse_huge) return (err != nullptr ? void(*err = "no huge pages") : void()), false;
        world = cards;
        slot  = bytes;
        mem.assign(bytes * (cards + 1u), 0u);
        return true;
    }
    uint8_t* rank_in_ptr(uint32_t r) { return mem.data() + r * slot; }
    uint8_t* out_ptr() { return mem.data() + world * slot; }
    uint64_t rank_in_dev_va(uint32_t, uint32_t r) { return reinterpret_cast<uint64_t>(rank_in_ptr(r)); }
    uint64_t out_dev_va(uint32_t) { return reinterpret_cast<uint64_t>(out_ptr()); }
};

}  // namespace toy_sums
