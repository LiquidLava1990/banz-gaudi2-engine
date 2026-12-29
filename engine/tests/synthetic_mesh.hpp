// Host rank threads over the CPU synthetic RoCE mesh (RoceOrShmCollective::init_synthetic_mesh_for_cpu_test): every
// posted WQE is a host copy plus its two completions, or (Wire::kDropWrite) the first write from rank 0 to rank 1 is
// lost with both of its completions. Host pointers stand for card addresses; host copy and the canonical rank order
// BF16 sum stand for the card's copy and sum kernels. Shared by the swap form tests.
#pragma once

#include "banz/direct_roce_nic.hpp"

#include <atomic>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace synth {

using Bytes = std::vector<uint8_t>;

enum class Wire { kClean, kDropWrite };

struct Mesh {
    banz::RoceOrShmCollective coll;
    std::mutex                wire_mu;
    Wire                      wire = Wire::kClean;
    std::atomic<bool>         fault_done{false};
};

inline void wire_write(Mesh& m, uint32_t src_r, uint32_t dst_r, uint32_t src_nic, uint32_t dst_nic, uint32_t src_qpn,
                       uint32_t dst_qpn, const banz::G2NicSqWqe& wqe) {
    std::lock_guard<std::mutex> l(m.wire_mu);
    if (m.wire == Wire::kDropWrite && !m.fault_done && src_r == 0u && dst_r == 1u) return (void)(m.fault_done = true);
    const uint64_t lva = (uint64_t(wqe.local_address_hi) << 32) | wqe.local_address_lo;
    const uint64_t rva = (uint64_t(wqe.remote_address_hi) << 32) | wqe.remote_address_lo;
    std::memcpy(reinterpret_cast<void*>(rva), reinterpret_cast<const void*>(lva), wqe.size);
    banz::G2NicCqeRaw rcqe{}, tcqe{};
    rcqe.data[0] = (1u << 24) | (src_qpn & 0x00FFFFFFu);
    rcqe.data[1] = static_cast<uint32_t>(wqe.wqe_index);
    rcqe.data[3] = static_cast<uint32_t>(wqe.size);
    tcqe.data[0] = (dst_qpn & 0x00FFFFFFu);
    tcqe.data[2] = wqe.tag;
    tcqe.data[3] = static_cast<uint32_t>(wqe.size);
    (void)m.coll.roce_card(src_r)->push_synthetic_cqe_for_test(src_nic, rcqe);
    (void)m.coll.roce_card(dst_r)->push_synthetic_cqe_for_test(dst_nic, tcqe);
}

// A mesh of `ways` ranks with three links a peer; nullptr with the reason in `err` when it will not come up.
inline std::unique_ptr<Mesh> make_mesh(uint32_t ways, Wire wire, std::string* err) {
    auto m  = std::make_unique<Mesh>();
    m->wire = wire;
    banz::RoceCollectiveConfig cfg{};
    cfg.roce_scratch_bytes = 65536u;
    cfg.links_per_peer     = 3u;
    Mesh* raw              = m.get();
    auto  fn = [raw](uint32_t s, uint32_t d, uint32_t, uint32_t sn, uint32_t dn, uint32_t sq, uint32_t dq,
                    const banz::G2NicSqWqe& w) { wire_write(*raw, s, d, sn, dn, sq, dq, w); };
    return m->coll.init_synthetic_mesh_for_cpu_test(cfg, ways, fn, nullptr, nullptr, err) ? std::move(m) : nullptr;
}

inline uint64_t va(Bytes& b) { return reinterpret_cast<uint64_t>(b.data()); }

inline bool host_copy(uint32_t, uint64_t dst, uint64_t src, uint64_t bytes, std::string*) {
    std::memcpy(reinterpret_cast<void*>(dst), reinterpret_cast<const void*>(src), bytes);
    return true;
}

// The canonical rank order BF16 sum of `ways` slots of `elems` elements into `dst` (FP32 adds, BF16 RNE).
inline void rank_order_sum(const uint64_t* slots, uint32_t ways, size_t elems, uint64_t dst) {
    const uint16_t* ptrs[ge::kMaxWorldSize]{};
    for (uint32_t s = 0u; s < ways; ++s) ptrs[s] = reinterpret_cast<const uint16_t*>(slots[s]);
    banz::deterministic_reduce_bf16_canonical(ptrs, ways, elems, reinterpret_cast<uint16_t*>(dst), nullptr);
}

inline bool host_reduce(const banz::DeterministicReduceDesc& d, std::string*) {
    rank_order_sum(d.slot_hbm_vas, d.world_size, d.numel, d.dst_hbm_va);
    return true;
}

inline Bytes pattern(size_t n, uint32_t seed) {
    Bytes    b(n);
    uint32_t x = seed * 2654435761u + 12345u;
    for (size_t i = 0u; i < n; ++i) {
        x    = x * 1103515245u + 12345u;
        b[i] = static_cast<uint8_t>(x >> 16);
    }
    return b;
}

// BF16 values of moderate size (finite, both signs), so a rank order sum rounds the way a card sum does.
inline Bytes bf16_pattern(size_t elems, uint32_t seed) {
    Bytes    b(elems * 2u);
    uint32_t x = seed * 747796405u + 1u;
    for (size_t i = 0u; i < elems; ++i) {
        x                = x * 1103515245u + 12345u;
        const uint16_t v = static_cast<uint16_t>(0x3C00u + ((x >> 16) & 0x07FFu)) ^ ((x >> 30) ? 0x8000u : 0u);
        std::memcpy(&b[i * 2u], &v, 2u);
    }
    return b;
}

// Runs `fn(rank, err)` on `ways` threads at once; true when every rank returned true. `errs` takes each rank's error.
template <typename Fn>
bool on_ranks(uint32_t ways, Fn fn, std::vector<std::string>* errs = nullptr) {
    std::vector<std::thread> t;
    std::vector<int>         ok(ways, 0);
    std::vector<std::string> e(ways);
    for (uint32_t r = 0u; r < ways; ++r) t.emplace_back([&, r] { ok[r] = fn(r, &e[r]) ? 1 : 0; });
    for (auto& th : t) th.join();
    if (errs != nullptr) *errs = e;
    bool all = true;
    for (uint32_t r = 0u; r < ways; ++r) all = all && ok[r] == 1;
    return all;
}

}  // namespace synth
