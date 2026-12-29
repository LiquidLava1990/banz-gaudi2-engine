// SPDX-License-Identifier: Apache-2.0
#pragma once
// A crew of 1 to 8 cards, one thread a rank, sums one BF16 block in place on every card. Two ways:
//   the mesh     a payload from the caller's floor on, when every rank votes yes: card to card, checked by a second vote,
//                so a fault on one rank sends every rank over the host with its block untouched
//   the host     each rank copies its part into its slot of one pinned arena, the ranks add a stripe each with the card's
//                own arithmetic (exchange_host_sum.hpp), each copies the sum back; whole, or in two overlapping halves
// Two cards can also let the copy back add the peer's part. No model: the caller says in SumWays which ways it allows.
// `Chain` is the in chain exchange of a rank (exchange_ksob.hpp); `Arena` and `Mesh` are the engine's, a test's its own.
#include "banz/core/chain/own_pdma_stream.hpp"
#include "banz/core/exchange_ksob_settings.hpp"
#include "banz/core/session/host_sums.hpp"
#include "banz/core/session/rank_sums.hpp"
#include "banz/direct_roce_nic.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

namespace banz::core::session {

// Which ways a sum may take.
struct SumWays {
    bool     add_in_copy = false;  // two cards: the copy back adds the peer's part
    bool     halves      = false;  // from halves_min bytes on, in two overlapping halves
    uint32_t halves_min  = 256u * 1024u;
    bool     mesh        = false;
    uint32_t mesh_min    = 524288u;  // the smallest payload for the mesh
    bool     ordered     = false;    // over the mesh only in rank order (the reduce hook), never the network's own add
};

// Card to card copy on the rank's own card: destination, source, bytes.
using CardCopy = std::function<bool(uint64_t, uint64_t, uint32_t)>;

template <class Chain, class Arena = FastArShmArena, class Mesh = RoceOrShmCollective>
class CardSums : public HostSums<Arena> {
    using Host = HostSums<Arena>;

public:
    using Host::arena, Host::bar, Host::kMaxCards, Host::world_size;
    static constexpr uint64_t kMaxChunkBytes = 512ULL * 1024ULL;          // a rank's slot of the arena
    static constexpr uint64_t kMaxRoceBytes  = 16ULL * 1024ULL * 1024ULL;  // the largest sum over the mesh
    static constexpr double   kMeshMs = 2000.0, kCopyMs = 5000.0;

    bool                  rank_ok[kMaxCards]{};
    std::atomic<bool>     pdma_add_probe_ok{false};  // the add in the copy gave the exact sum on every card
    std::unique_ptr<Mesh> roce_coll;
    bool                  roce_active              = false;
    bool                  roce_det_hook_registered = false;  // the mesh has the rank order reduce kernel
    std::atomic<bool>     roce_runtime_failed{false};        // a sum over the mesh failed: the host from now on
    uint64_t              roce_dst_vas[kMaxCards]{};         // each card's room for the mesh's result
    uint64_t              roce_src_vas[kMaxCards]{};         // and for a part that lies in SRAM
    Chain                 ksob[kMaxCards];                   // the in chain exchange, ready on all ranks or none
    bool                  ksob_ready = false;

    // The arena of `cards` slots and the sum's, pinned near `numa_node`; a huge page arena that fails becomes a plain one.
    bool init_arena(uint32_t cards, int numa_node, bool huge_pages, std::string* err) {
        world_size = cards;
        bar.reset(cards);
        return (huge_pages && arena.init(cards, kMaxChunkBytes, numa_node, true, err)) ||
               arena.init(cards, kMaxChunkBytes, numa_node, false, err);
    }

    // Every rank's yes or no; `all`: every rank said yes. False when a rank gave up.
    bool vote(uint32_t r, bool yes, bool& all) noexcept {
        rank_ok[r] = yes;
        if (!bar.wait(r)) return false;
        all = std::all_of(rank_ok, rank_ok + world_size, [](bool ok) { return ok; });
        return bar.wait(r);
    }

    // The rank order reduce of the mesh, on or off; on only with its hook in.
    void sync_deterministic_mode(bool ordered) noexcept {
        if (!roce_active || !roce_coll || (ordered && !roce_det_hook_registered)) return;
        if (ordered) {
            roce_coll->set_deterministic_fixed_order(true, DeterministicArAlgorithm::Auto, kG2DefaultScatterGatherMinBytes, false);
        } else {
            roce_coll->set_deterministic_fixed_order(false);
        }
    }

    // The mesh over `cards`, in rank order from the start when `ordered`; false with the reason in `why`: the host sums.
    bool open_mesh_for_sums(const std::vector<::ge::DirectScalCard*>& cards, int numa_node, bool huge_pages, bool ordered,
                            std::string& why) {
        RoceCollectiveConfig cfg{};
        cfg.shm_slot_bytes            = size_t(kMaxChunkBytes);
        cfg.roce_scratch_bytes        = size_t(kMaxRoceBytes);
        cfg.numa_node                 = numa_node;
        cfg.enable_madv_hugepage      = huge_pages;
        cfg.use_hw_bf16_add           = !ordered;
        cfg.deterministic_fixed_order = ordered;
        cfg.stage_local_self_slot     = false;  // the reduce kernel reads the card's own part where it lies
        cfg.provision_ksob_qps        = ksob_sums_on() && cards.size() == kMeshRanks;
        roce_coll                     = open_mesh<Mesh>(cards, std::move(cfg), why);
        roce_active                   = roce_coll != nullptr;
        if (roce_active) roce_runtime_failed.store(false, std::memory_order_relaxed);
        return roce_active;
    }

    void shutdown_ksob() noexcept {
        ksob_ready = false;
        for (auto& k : ksob) k.clear();
    }

    void shutdown_direct_roce() noexcept {
        shutdown_ksob();
        if (roce_coll) roce_coll->shutdown();
        roce_coll.reset();
        roce_active = roce_det_hook_registered = false;
    }

    // True when a sum of `numel` elements takes the mesh through its rank order reduce hook, so a caller can ask ahead.
    template <class Card>
    bool det_hook_route(uint32_t r, Card& card, uint64_t va, size_t numel, uint32_t mesh_min) noexcept {
        SumWays w;
        w.mesh        = true;
        w.mesh_min    = mesh_min;
        const Route t = route(r, card, va, numel, w);
        return t.mesh && !t.chain && t.hook && numel * 2u <= t.room &&
               !roce_runtime_failed.load(std::memory_order_acquire) && roce_dst_vas[r] != 0ULL;
    }

    // The sum of the ranks' `numel` BF16 values at `va` of each card, into the same place. False: the crew gave up.
    template <class Card, class Stream>
    bool allreduce_bf16(uint32_t r, Card& card, Stream& own, uint64_t va, size_t numel, const SumWays& w,
                        SumTimes* times = nullptr, const CardCopy* copy = nullptr) noexcept {
        if (world_size <= 1u || numel == 0u) return true;
        if (const Route t = route(r, card, va, numel, w); t.mesh) {
            const Done d = over_mesh(r, t, va, numel, w, times, copy);
            if (d != Done::Not) return d == Done::Yes;
        }
        constexpr size_t kMost = kMaxChunkBytes / 2u;
        for (size_t off = 0u; off < numel; off += kMost) {
            if (!over_host(r, card, own, va + off * 2u, static_cast<uint32_t>(std::min(kMost, numel - off) * 2u), w, times)) {
                return false;
            }
        }
        return true;
    }

private:
    using Host::give_up;

    enum class Done { Yes, Not, Stop };  // Not: failed or refused alike on every rank, the block is as it was

    // The way of one sum, the same on every rank.
    struct Route {
        uint64_t src   = 0ULL;  // what the mesh reads: the block itself, or its copy when it lies in SRAM
        size_t   room  = 0u;
        bool     sram  = false;
        bool     hook  = false;
        bool     chain = false;
        bool     mesh  = false;
    };

    // The copy packets of one rank's last block, built again only when the block or the way changes.
    struct Packets {
        uint64_t             va    = 0ULL;
        uint32_t             bytes = 0u, first = 0u;  // `first`: the bytes of the first half, all of them when whole
        bool                 add = false, split = false;
        std::vector<uint8_t> out[2], back[2];
    };

    template <class Card>
    Route route(uint32_t r, Card& card, uint64_t va, size_t numel, const SumWays& w) noexcept {
        Route          t;
        const size_t   bytes = numel * 2u;
        const uint64_t base = card.sram_base_addr(), size = card.sram_size_bytes();
        t.sram  = base != 0ULL && size != 0ULL && va >= base && va < base + size;
        t.src   = t.sram ? roce_src_vas[r] : va;
        t.room  = size_t(t.sram ? kMaxChunkBytes : kMaxRoceBytes);
        t.hook  = roce_det_hook_registered && roce_coll && roce_coll->deterministic_fixed_order_enabled() &&
                 !roce_coll->is_deterministic_poisoned();
        const bool fits = w.mesh && bytes <= size_t(kMaxRoceBytes);
        t.chain = fits && ksob_ready && ksob[r].supports_payload(bytes);
        t.mesh  = t.chain || (fits && roce_active && roce_coll && bytes >= size_t(w.mesh_min));
        return t;
    }

    // The network's own add runs on a copy of the block in the result's room; a rank order sum writes there plainly.
    bool ready_for_mesh(uint32_t r, const Route& t, uint64_t va, uint32_t bytes, bool in_order, const SumWays& w,
                        const CardCopy* copy) noexcept {
        const uint64_t dst = roce_dst_vas[r];
        const bool     can = !roce_runtime_failed.load(std::memory_order_acquire) && dst != 0ULL && t.src != 0ULL && dst != va &&
                         dst != t.src && bytes <= t.room && copy != nullptr && *copy && (!w.ordered || t.hook || t.chain);
        return can && (in_order || (*copy)(dst, va, bytes)) && (!t.sram || (*copy)(t.src, va, bytes));
    }

    Done over_mesh(uint32_t r, const Route& t, uint64_t va, size_t numel, const SumWays& w, SumTimes* times,
                   const CardCopy* copy) noexcept {
        const auto  bytes    = static_cast<uint32_t>(numel * 2u);
        const bool  in_order = t.chain || (w.ordered && t.hook);
        SumLap         lap(times);
        std::string why;
        bool        all = false;
        const bool  can = ready_for_mesh(r, t, va, bytes, in_order, w, copy);
        if (!vote(r, can, all)) return Done::Stop;
        if (!all) {
            if (!can && !roce_runtime_failed.exchange(true, std::memory_order_acq_rel)) {
                std::fprintf(stderr, "[ROCE] R%u pre-RoCE staging/readiness failed -> unanimous FastArShm fallback\n", r);
            }
            return Done::Not;
        }
        const bool summed = t.chain ? ksob[r].allreduce_bf16(t.src, roce_dst_vas[r], numel, kMeshMs, &why)
                                    : roce_coll->allreduce_device_bf16_rank(r, t.src, numel, /*use_hw_bf16_add=*/!in_order,
                                                                            kMeshMs, &why, roce_dst_vas);
        if (!vote(r, summed, all)) return Done::Stop;
        if (!all) {
            if (!roce_runtime_failed.exchange(true, std::memory_order_acq_rel) && !summed) {
                std::fprintf(stderr, "[ROCE] R%u %s runtime fallback -> FastArShm: %s\n", r,
                             t.chain ? "core kSob" : in_order ? "deterministic fixed-order" : "HW BF16 ADD", why.c_str());
            }
            return Done::Not;
        }
        // From here on a rank's block may hold the sum, so a failed copy ends the crew instead of a second way.
        if (!vote(r, (*copy)(va, roce_dst_vas[r], bytes), all)) return Done::Stop;
        if (!all) {
            std::fprintf(stderr, "[ROCE] R%u post-reduce writeback failed -> aborting collective\n", r);
            bar.abort();
            return Done::Stop;
        }
        lap.done(true);
        return Done::Yes;
    }

    template <class Card, class Stream>
    bool over_host(uint32_t r, Card& card, Stream& own, uint64_t va, uint32_t bytes, const SumWays& w, SumTimes* times) noexcept {
        if (!own.ready) {  // no copy streams of the runner's own: the card's
            std::string err;
            return Host::by_card_copies(r, card, va, bytes, ReduceDtype::Bf16, times, &err);
        }
        const bool add   = w.add_in_copy && world_size == 2u && pdma_add_probe_ok.load(std::memory_order_relaxed);
        const bool split = w.halves && bytes >= std::max(512u, w.halves_min) && (bytes & 511u) == 0u;
        Packets&   p     = packets_[r];
        if (p.va != va || p.bytes != bytes || p.add != add || p.split != split) build(p, r, own, va, bytes, add, split);
        return split ? in_halves(r, own, p, times) : whole(r, own, p, times);
    }

    template <class Stream>
    void build(Packets& p, uint32_t r, Stream& own, uint64_t va, uint32_t bytes, bool add, bool split) {
        p.va    = va;
        p.bytes = bytes;
        p.add   = add;
        p.split = split;
        p.first = split ? (bytes / 2u) & ~255u : bytes;
        ::ge::PdmaReductionOpt red{};
        if (add) red = {true, 0u /*ADD*/, 0x6u /*BF16*/};
        const uint64_t in = arena.rank_in_dev_va(r, r), sum = add ? arena.rank_in_dev_va(r, 1u - r) : arena.out_dev_va(r);
        const uint32_t at[2] = {0u, p.first}, size[2] = {p.first, bytes - p.first};
        for (uint32_t h = 0u; h < (split ? 2u : 1u); ++h) {
            p.out[h]  = own.build_xfer_pkt(::ge::kPdmaDev2Host, in + at[h], va + at[h], size[h], 1u, {});
            p.back[h] = own.build_xfer_pkt(::ge::kPdmaHost2Dev, va + at[h], sum + at[h], size[h], 1u, red);
        }
    }

    template <class Stream, class Ring>
    static bool send(Stream& own, Ring& ring, const std::vector<uint8_t>& pkt, uint64_t& target) noexcept {
        return own.submit_pkt(ring, pkt.data(), static_cast<uint32_t>(pkt.size()), target);
    }

    template <class Stream>
    bool whole(uint32_t r, Stream& own, Packets& p, SumTimes* times) noexcept {
        uint64_t out = 0u, back = 0u;
        SumLap      lap(times);
        if (!send(own, own.rx, p.out[0], out) || !own.wait_tgt(own.rx, out, kCopyMs)) return give_up();
        lap(&SumTimes::ar_d2h_us);
        if (!bar.wait(r)) return false;
        lap(&SumTimes::ar_bar1_us);
        if (!p.add) {
            this->template add_stripe<uint16_t>(r, 0u, p.bytes / 2u);
            lap(&SumTimes::ar_red_us);
            if (!bar.wait(r)) return false;
            lap(&SumTimes::ar_bar2_us);
        }
        if (!send(own, own.tx, p.back[0], back) || !own.wait_tgt(own.tx, back, kCopyMs)) return give_up();
        if (p.add && !bar.wait(r)) return false;  // the peer has read this rank's slot
        lap(&SumTimes::ar_h2d_us);
        return lap.done(false);
    }

    // Both halves out at once; the first is added while the second still comes, and goes back while the second is added.
    template <class Stream>
    bool in_halves(uint32_t r, Stream& own, Packets& p, SumTimes* times) noexcept {
        uint64_t     out[2]{}, back[2]{};
        const size_t first = p.first / 2u, rest = (p.bytes - p.first) / 2u;
        const auto   sum = [&](size_t at, size_t n) noexcept { return p.add || (this->template add_stripe<uint16_t>(r, at, n), bar.wait(r)); };
        SumLap          lap(times);
        if (!send(own, own.rx, p.out[0], out[0]) || !send(own, own.rx, p.out[1], out[1])) return give_up();
        if (!own.wait_tgt(own.rx, out[0], kCopyMs)) return give_up();
        lap(&SumTimes::ar_d2h_us);
        if (!bar.wait(r)) return false;
        lap(&SumTimes::ar_bar1_us);
        if (!sum(0u, first)) return false;
        lap(&SumTimes::ar_red_us);
        if (!send(own, own.tx, p.back[0], back[0])) return give_up();
        if (!own.wait_tgt(own.rx, out[1], kCopyMs)) return give_up();
        if (!bar.wait(r)) return false;
        lap(nullptr);
        if (!sum(first, rest)) return false;
        lap(&SumTimes::ar_red_us);
        if (!send(own, own.tx, p.back[1], back[1]) || !own.wait_tgt(own.tx, back[1], kCopyMs)) return give_up();
        if (p.add && !bar.wait(r)) return false;
        lap(&SumTimes::ar_h2d_us);
        return lap.done(false);
    }

    Packets packets_[kMaxCards]{};
};

}  // namespace banz::core::session
