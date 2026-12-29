// SPDX-License-Identifier: Apache-2.0
#pragma once
// How the ranks of a crew add their partial results: a shared memory arena for small payloads of four ranks
// (host_sums.hpp adds them), the card to card mesh all ranks open together after two votes, and the choice
// between them and the host's rank order sum for each planned collective. No model: `R` is the caller's rank, read by
// its field names; `SumRoute` holds what its switches say.
#include "banz/activation_plan.hpp"
#include "banz/core/chain/collective_buffer.hpp"
#include "banz/core/host_pages.hpp"
#include "banz/core/session/host_card.hpp"
#include "banz/core/session/host_sums.hpp"
#include "banz/core/session/rank_mesh.hpp"
#include "banz/rank_reduce.hpp"
#include "banz/direct_roce_nic.hpp"
#include "banz/step_executor.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>
#if defined(__linux__)
#include <sys/mman.h>
#endif

namespace banz::core::session {

using CollectiveCb = std::function<bool(const OpDispatchRecord&, uint64_t, std::string*)>;

// Which way a collective goes, from the caller's switches.
struct SumRoute {
    size_t      shm_max   = 0u;  // payloads up to it on the shared memory arena; 0: none
    size_t      chain_min = 0u;  // payloads from it on the card's in chain exchange
    size_t      mesh_min  = 0u;  // smaller payloads on the host
    const char* no_mesh   = "the card to card mesh is not ready";  // what the error of a missing mesh says
    bool (*chain_takes)(const std::string& op) = nullptr;  // false keeps `op` off the in chain exchange; nullptr: none
};

// The card to card collective the ranks of one crew share: every
// rank brings its card and setup verdict, the last to arrive opens the collective over all cards when every verdict is
// yes, then each rank loads its FP32 sum kernel on its own thread and votes again. A rank takes the collective only
// when every rank's second vote is yes, so no rank ever waits at an RDMA barrier a peer will not reach.
struct CardMesh {
    std::mutex                                 mu;
    std::condition_variable                    cv;
    std::vector<ge::DirectScalCard*>           cards;               // by rank
    uint32_t                                   arrived = 0u;
    uint32_t                                   voted   = 0u;
    bool                                       all_set    = true;   // every setup verdict so far was yes
    bool                                       all_hooked = true;   // every kernel load so far succeeded
    bool                                       opened     = false;  // the last arrival tried the open
    std::string                                why;                 // the first failure
    std::unique_ptr<banz::RoceOrShmCollective> coll;                // nullptr unless Direct-RoCE came up
    std::shared_ptr<RankMesh>              rank_mesh;           // the ranks' vote (a step's overflow latch)
};

// The crew's arena for small payloads: a slot for each of four ranks and one for the sum on one 2 MiB huge page, every
// rank's card with an address of its own for it.
inline constexpr size_t kShmSlotBytes = 384u * 1024u;

class ShmArena {
public:
    static constexpr uint32_t kRanks = 4u;
    static constexpr size_t   kBytes = 2u * 1024u * 1024u;
    static_assert((kRanks + 1u) * kShmSlotBytes <= kBytes);

    ShmArena() : mem_(static_cast<uint8_t*>(map_host_pages(kBytes, 0u, huge_hint(), "the sum arena"))) {}
    ~ShmArena() {
#if defined(__linux__)
        if (mem_ != nullptr) ::munmap(mem_, kBytes);
#endif
    }
    ShmArena(const ShmArena&)            = delete;
    ShmArena& operator=(const ShmArena&) = delete;

    bool there() const noexcept { return mem_ != nullptr; }
    template <class Dev>
    bool map(uint32_t r, Dev& dev, std::string* err) {
        return (va_[r] = dev.map_host(static_cast<void*>(mem_), kBytes, err)) != 0u;
    }
    template <class Dev>
    void unmap(uint32_t r, Dev& dev) {
        if (va_[r] != 0u) dev.unmap_host(std::exchange(va_[r], 0u));
    }
    uint8_t* rank_in_ptr(uint32_t k) noexcept { return mem_ + k * kShmSlotBytes; }
    uint8_t* out_ptr() noexcept { return rank_in_ptr(kRanks); }
    uint64_t rank_in_dev_va(uint32_t r, uint32_t k) const noexcept { return va_[r] + k * kShmSlotBytes; }
    uint64_t out_dev_va(uint32_t r) const noexcept { return rank_in_dev_va(r, kRanks); }

private:
    uint8_t* mem_ = nullptr;
    uint64_t va_[kRanks]{};
};

// A crew's sums through it (host_sums.hpp): on once every rank's card has it, off for good when one cannot map it.
struct ShmSums : HostSums<ShmArena> {
    std::atomic<uint32_t> mapped{0u};
    std::atomic<bool>     refused{false};
    ShmSums() {
        world_size = ShmArena::kRanks;
        bar.reset(world_size);
    }
    bool ready() const noexcept { return mapped.load() == ShmArena::kRanks && !refused.load() && !bar.aborted(); }
};

// How long a rank waits at either RoCE vote for its peers before it gives up (and every peer with it).
inline constexpr std::chrono::seconds kMeshWait{600};

template <class R>
inline bool shm_sum_ready(const R& r) noexcept {
    return r.shm_sums != nullptr && r.shm_sums->ready();
}

// This rank's place in its crew's arena, mapped to its card: nothing without a crew of the arena's size; a card that
// cannot map it turns the arena off for every rank. `cap` and `direct` are for rank 0's line.
template <class R>
inline void shm_sum_attach(R& r, size_t cap, bool direct) {
    if (r.shm_sums != nullptr || r.cfg == nullptr || r.cfg->world != ShmArena::kRanks || r.rank >= ShmArena::kRanks || r.reduce == nullptr) return;
    auto sums = shared_by_crew<ShmSums>(r.reduce, [] { return std::make_shared<ShmSums>(); });
    if (!sums->arena.there()) return;
    if (std::string why; !sums->arena.map(r.rank, r.card.dev(), &why)) {
        sums->refused.store(true);
        if (r.rank == 0u) std::fprintf(stderr, "[WARN] fast_shm_ar: map_host failed (%s); falling back\n", why.c_str());
        return;
    }
    r.shm_sums = std::move(sums);
    r.shm_sums->mapped.fetch_add(1u);
    if (r.rank != 0u) return;
    std::fprintf(stderr,
                 "[INFO] fast_shm_ar: enabled (2 MiB shared THP PCIe-SHM AVX-512/AVX2 Fast-AR, "
                 "world=%u, max_bytes=%zu, direct_decode=%d, slot_bytes=%zu)\n",
                 ShmArena::kRanks, cap, direct ? 1 : 0, kShmSlotBytes);
}

// The arena given back: this card's mapping and the rank's hold on it. The crew's other ranks sum elsewhere from now on.
template <class R>
inline void shm_sum_detach(R& r) {
    if (r.shm_sums == nullptr) return;
    r.shm_sums->mapped.fetch_sub(1u);
    if (r.card.dev().is_open()) r.shm_sums->arena.unmap(r.rank, r.card.dev());
    r.shm_sums.reset();
}

// A payload of up to a slot summed over the ranks in place, in rank order. A failure ends the arena for the crew.
template <class R>
inline bool shm_all_reduce(R& r, uint64_t va, size_t bytes, banz::ReduceDtype dtype, std::string* err) {
    const size_t value = dtype == banz::ReduceDtype::Bf16 ? sizeof(uint16_t) : sizeof(float);
    if (!shm_sum_ready(r) || bytes > kShmSlotBytes || bytes % value != 0u) {
        if (err != nullptr) *err = "fast_shm_ar: invalid state or payload size";
        return false;
    }
    if (r.shm_sums->by_card_copies(r.rank, r.card.dev(), va, bytes, dtype, nullptr, err)) return true;
    r.reduce->abort();
    return false;
}

// The mesh every rank of crew `key` shares, made by the first rank to ask; alive while a rank holds it.
inline std::shared_ptr<CardMesh> card_mesh_of(const void* key, uint32_t world) {
    return shared_by_crew<CardMesh>(key, [world] {
        auto mesh = std::make_shared<CardMesh>();
        mesh->cards.assign(std::max(1u, world), nullptr);
        if (world == kMeshRanks) mesh->rank_mesh = std::make_shared<RankMesh>(kMeshRanks);
        return mesh;
    });
}

// `all` turned false by a no vote, the first failure's reason kept (under the mesh lock).
inline void mesh_note(CardMesh& m, bool& all, bool yes, const std::string& why) {
    if (yes) return;
    all = false;
    if (m.why.empty()) m.why = why;
}

// The collective of `cfg` over `cards` when it comes up on Direct-RoCE, else nullptr with the reason in `why` (its own
// fallback over the host is refused: the callers have theirs). It maps each card's receive slots and opens the NIC ports
// of those cards only.
template <class Mesh = banz::RoceOrShmCollective>
inline std::unique_ptr<Mesh> open_mesh(const std::vector<ge::DirectScalCard*>& cards, banz::RoceCollectiveConfig cfg,
                                       std::string& why) {
    cfg.module_ids.clear();
    for (const ge::DirectScalCard* c : cards) cfg.module_ids.push_back(c->module_id());
    cfg.prefer_direct_roce = true;
    auto        coll = std::make_unique<Mesh>();
    std::string ierr;
    if (!coll->init(cfg, cards, &ierr)) {
        why = "RoceOrShmCollective::init failed: " + ierr;
        return nullptr;
    }
    if (coll->active_backend() != banz::RoceBackendKind::DirectHblRoce) {
        why = "no Direct-RoCE mesh, the collective fell back (" + coll->fallback_reason() + ")";
        coll->shutdown();
        return nullptr;
    }
    return coll;
}

// The mesh of a crew's FP32 sums. Called on the last rank to arrive, after every card is open.
inline std::unique_ptr<banz::RoceOrShmCollective> open_mesh(const std::vector<ge::DirectScalCard*>& cards,
                                                                 bool in_chain, std::string& why) {
    banz::RoceCollectiveConfig cfg{};
    cfg.roce_scratch_bytes = 16u * 1024u * 1024u;
    if (in_chain) cfg.provision_ksob_qps = true;
    return open_mesh(cards, std::move(cfg), why);
}

// Vote 1: rank `rank`'s card and verdict `yes`; the last of the world opens the collective when every verdict is yes.
// True once the open was tried (then m.coll is the collective or nullptr); false when the peers never all arrived.
inline bool mesh_arrive(CardMesh& m, uint32_t rank, ge::DirectScalCard* card, bool yes,
                        bool in_chain) {
    std::unique_lock<std::mutex> lock(m.mu);
    m.cards[rank] = card;
    mesh_note(m, m.all_set, yes, "rank " + std::to_string(rank) + " is not ready (setup failed or world != 4)");
    if (++m.arrived == m.cards.size()) {
        if (m.all_set) m.coll = open_mesh(m.cards, in_chain, m.why);
        m.opened = true;
        m.cv.notify_all();
    }
    if (m.cv.wait_for(lock, kMeshWait, [&m] { return m.opened; })) return true;
    mesh_note(m, m.all_set, false, "rank " + std::to_string(rank) + " timed out waiting for its peers to arrive");
    return false;
}

// Vote 2: whether this rank's FP32 kernel and hook are in; true only when every rank's vote is yes. `why` gets the
// first failure otherwise.
inline bool mesh_vote(CardMesh& m, uint32_t rank, bool yes, std::string& why) {
    std::unique_lock<std::mutex> lock(m.mu);
    mesh_note(m, m.all_hooked, yes, why.empty() ? "rank " + std::to_string(rank) + " has no collective" : why);
    if (++m.voted == m.cards.size()) m.cv.notify_all();
    const bool all = m.cv.wait_for(lock, kMeshWait, [&m] { return m.voted == m.cards.size(); });
    mesh_note(m, m.all_hooked, all, "rank " + std::to_string(rank) + " timed out waiting for its peers' votes");
    why = m.why;
    return m.all_hooked && m.all_set && m.coll != nullptr;
}

// The vote of the ranks of crew `key`, one a crew.
inline std::shared_ptr<RankMesh> rank_mesh_of(const void* key, uint32_t world) {
    if (key == nullptr) return nullptr;
    if (auto rm = card_mesh_of(key, world); rm != nullptr && rm->rank_mesh != nullptr) {
        return rm->rank_mesh;
    }
    return shared_by_crew<RankMesh>(key, [] { return std::make_shared<RankMesh>(kMeshRanks); });
}

// Direct-RoCE's wait for one FP32 collective (its entry barrier, each chunk's peers and the exit barrier).
inline constexpr double kMeshSumTimeoutMs = 30000.0;

// `host` with every FP32 collective record of `plan` at `arena` moved to the rank's Direct-RoCE: each rank's partial
// RDMA written to every peer's receive slot, then summed on the card as ((r0 + r1) + r2) + r3 in place (the host rank
// order reduce's order and dtype). BF16 records stay on `host`. A rank with no Direct-RoCE fails the FP32 record
// closed (the step fails and aborts the reduce); it never falls back to the host.
template <class R>
inline CollectiveCb mesh_collective(R& r, const act::ActivationPlan& plan, uint64_t arena, const SumRoute& route,
                                    CollectiveCb host) {
    const act::ActivationPlan* p              = &plan;
    return [&r, p, arena, route, host = std::move(host)](
               const banz::OpDispatchRecord& rec, uint64_t token, std::string* err) mutable {
        const act::PlannedBuffer* x = chain::collective_buffer(*p, rec);
        if (x == nullptr) return host(rec, token, err);
        if (route.shm_max > 0u && x->bytes <= route.shm_max &&
            (x->dtype == ge::kTpcDtBf16 || x->dtype == ge::kTpcDtFp32)) {
            if (r.roce_ksob.has_inflight() && !r.roce_ksob.wait_inflight(kMeshSumTimeoutMs, err)) {
                return false;
            }
            return host(rec, token, err);
        }
        if (x->bytes >= route.chain_min &&
            (route.chain_takes == nullptr || route.chain_takes(rec.op_name)) &&
            r.roce_ksob.supports_op(rec.op_name, x->dtype, x->bytes)) {
            const uint64_t va = arena + x->offset;
            if (x->dtype == ge::kTpcDtBf16) {
                return r.roce_ksob.allreduce_bf16(va, va, x->bytes / sizeof(uint16_t), kMeshSumTimeoutMs, err);
            }
            if (x->dtype == ge::kTpcDtFp32) {
                return r.roce_ksob.allreduce_fp32(va, va, x->bytes / sizeof(float), kMeshSumTimeoutMs, err);
            }
        }
        if (r.roce_ksob.has_inflight() && !r.roce_ksob.wait_inflight(kMeshSumTimeoutMs, err)) {
            return false;
        }
        if (x->bytes < route.mesh_min) return host(rec, token, err);
        if (x->dtype == ge::kTpcDtBf16) {
            if (r.roce != nullptr && r.roce->has_deterministic_reduce_hook() &&
                x->bytes > 0u && (x->bytes % sizeof(uint16_t)) == 0u) {
                const uint64_t va = arena + x->offset;
                return r.roce->allreduce_device_bf16_deterministic_rank(
                    r.rank, va, va, x->bytes / sizeof(uint16_t), kMeshSumTimeoutMs, err);
            }
            return host(rec, token, err);
        }
        if (x->dtype != ge::kTpcDtFp32) return host(rec, token, err);
        if (r.roce == nullptr || x->bytes == 0u || x->bytes % sizeof(float) != 0u) {
            if (err != nullptr) {
                *err = "collective " + rec.op_name +
                       ": " + route.no_mesh + " on rank " + std::to_string(r.rank) +
                       " (its setup [WARN] says why; unset it for the host reduce)";
            }
            return false;
        }
        const uint64_t va = arena + x->offset;
        return r.roce->allreduce_device_fp32_deterministic_rank(r.rank, va, va, x->bytes / sizeof(float),
                                                                kMeshSumTimeoutMs, err);
    };
}

// Whether the card's chain exchange takes a BF16 sum of `bytes` bytes (it orders itself behind the chains in flight), and
// whether any path sums BF16 on the cards.
template <class R>
inline bool chain_sums_bf16(const R& r, size_t bytes) {
    return r.roce_ksob.ready() && r.roce_ksob.bf16_wire_ready() && r.roce_ksob.supports_payload(bytes);
}
template <class R>
inline bool mesh_sums_bf16(const R& r) {
    return r.roce != nullptr && r.roce->has_deterministic_reduce_hook() &&
           r.roce->active_backend() == banz::RoceBackendKind::DirectHblRoce;
}
template <class R>
inline bool card_sums_bf16(const R& r) {
    return (r.roce_ksob.ready() && r.roce_ksob.bf16_wire_ready()) || mesh_sums_bf16(r);
}

// `values` BF16 values at `va` summed over the ranks in place, in rank order: in the chain exchange, on the mesh, else
// through the host's sum over the card's scratch or, past it, the caller's `wide` buffer.
template <class R, class Wide>
inline bool sum_bf16(R& r, uint64_t va, size_t values, Wide& wide, std::string* err) {
    if (r.cfg == nullptr || r.cfg->world <= 1u || values == 0u) return true;
    const size_t bytes = values * sizeof(uint16_t);
    if (chain_sums_bf16(r, bytes)) return r.roce_ksob.allreduce_bf16(va, va, values, kMeshSumTimeoutMs, err);
    if (mesh_sums_bf16(r)) return r.roce->allreduce_device_bf16_deterministic_rank(r.rank, va, va, values, kMeshSumTimeoutMs, err);
    const auto refuse = [err](const char* why) {
        if (err != nullptr) *err = why;
        return false;
    };
    if (r.reduce == nullptr) return refuse("direct_decode: idx_allreduce missing collective backend");
    auto&      dev      = r.card.dev();
    const auto stop     = [&r] { return r.reduce->abort(), false; };
    const auto by_host  = [&](uint64_t host_va, void* host) {
        if (!dev.memcpy_d2h(host_va, va, bytes, nullptr, err)) return stop();
        if (!r.reduce->all_reduce(r.rank, host, bytes, banz::ReduceDtype::Bf16, err)) return false;
        return dev.memcpy_h2d(va, host_va, bytes, nullptr, err) || stop();
    };
    if (dev.scratch_host_ptr() != nullptr && bytes <= dev.scratch_bytes()) return by_host(dev.scratch_dev_va(), dev.scratch_host_ptr());
    if (wide.ensure(dev) && bytes <= wide.bytes) return by_host(wide.dev_va, wide.host);
    return refuse("direct_decode: idx_allreduce payload exceeds host staging buffer");
}

// The collective of `plan` at `arena` through the host: summed in rank order over the shared memory arena or the card's
// staging buffer, `fallback` where neither holds the payload.
template <class R>
inline CollectiveCb host_collective(R& r, const act::ActivationPlan& plan, uint64_t arena, const SumRoute& route,
                                    CollectiveCb fallback) {
    const act::ActivationPlan* p = &plan;
    return [&r, p, arena, route, fallback = std::move(fallback)](
                                const banz::OpDispatchRecord& rec, uint64_t token, std::string* err) mutable {
        const act::PlannedBuffer* x = chain::collective_buffer(*p, rec);
        auto& dev = r.card.dev();
        if (x == nullptr || (x->dtype != ge::kTpcDtBf16 && x->dtype != ge::kTpcDtFp32) || !dev.is_open()) {
            return fallback(rec, token, err);
        }
        const uint64_t va = arena + x->offset;
        const banz::ReduceDtype dt = x->dtype == ge::kTpcDtBf16 ? banz::ReduceDtype::Bf16 : banz::ReduceDtype::Fp32;
        if (route.shm_max > 0u && x->bytes <= route.shm_max && shm_sum_ready(r)) {
            return shm_all_reduce(r, va, x->bytes, dt, err);
        }
        const bool use_wb = r.wb_ar.ready() && x->bytes <= r.wb_ar.bytes;
        if (!use_wb && (x->bytes > dev.scratch_bytes() || dev.scratch_host_ptr() == nullptr)) {
            return fallback(rec, token, err);
        }
        const uint64_t dst_dev_va = use_wb ? r.wb_ar.dev_va : dev.scratch_dev_va();
        void* const    host_ptr   = use_wb ? r.wb_ar.host : dev.scratch_host_ptr();
        if (!dev.memcpy_d2h(dst_dev_va, va, x->bytes, nullptr, err)) {
            r.reduce->abort();
            return false;
        }
        if (!r.reduce->all_reduce(r.rank, host_ptr, x->bytes, dt, err)) return false;
        return dev.memcpy_h2d(va, dst_dev_va, x->bytes, nullptr, err);
    };
}

}  // namespace banz::core::session
