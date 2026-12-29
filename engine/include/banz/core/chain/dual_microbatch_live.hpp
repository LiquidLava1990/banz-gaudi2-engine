// SPDX-License-Identifier: Apache-2.0
// Live two-queue hardware port for DualMicrobatchEncoder, binding Gaudi 2 compute0 (DirectScalCard)
// and compute1 (OwnComputeStream). Stays inert unless BANZ_CORE_DUAL_MICROBATCH=1 and a caller supplies
// half-bucket per-slice work emitters (slice_work_fn) plus all-rank vote consensus.
#pragma once

#include "banz/core/chain/dual_microbatch_encoder.hpp"
#include "banz/core/chain/own_stream.hpp"
#include "banz/hw_direct_scal.hpp"
#include "banz/roce_inchain_doorbell.hpp"
#include "banz/scal_packets.hpp"

#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace banz::core::chain::dual_mb {

// Resolves the four LBW/LBU addresses of a dual-microbatch SOB quartet, rejecting the forbidden
// SCAL long-monitor WA SOB (0xFC107FE0) and any out-of-range or cross-bank-group ID.
inline bool resolve_quartet_lbu(const Fences& sob,
                                uint32_t sm_dcore,
                                std::array<uint32_t, 4>& out_lbu,
                                std::string* err = nullptr) noexcept {
    if (!validate_quartet(sob, sm_dcore)) {
        if (err != nullptr) *err = "dual_mb live: invalid SOB quartet";
        return false;
    }
    const std::array<uint32_t, 4> ids{
        sob.SOB_A_MME_DONE,
        sob.SOB_A_ROCE_DONE,
        sob.SOB_B_MME_DONE,
        sob.SOB_B_ROCE_DONE,
    };
    for (size_t i = 0; i < 4; ++i) {
        uint64_t lbw64 = 0ULL;
        uint32_t lbw27 = 0u;
        uint32_t lbu32 = 0u;
        if (!banz::inchain_roce::compute_sm_sob_addrs(sm_dcore, static_cast<uint16_t>(ids[i]),
                                                      lbw64, lbw27, lbu32) ||
            lbu32 == kForbiddenSobLbu) {
            if (err != nullptr) *err = "dual_mb live: forbidden or invalid SOB LBW address";
            return false;
        }
        out_lbu[i] = lbu32;
    }
    return true;
}

// Encodes the prior-drain SOB zero packet for compute0 so all four scheduler SOBs start at 0
// behind a full engine-group barrier before either queue launches.
inline bool build_zero_sobs_ccb(uint8_t cg_index,
                                uint16_t target_all,
                                uint32_t cmd_align,
                                const std::array<uint32_t, 4>& lbu_addrs,
                                std::vector<uint8_t>& out_pkt,
                                std::string* err = nullptr) {
    const uint8_t groups[4] = {
        ::ge::kScalGroupMme,
        ::ge::kScalGroupTpc,
        ::ge::kScalGroupEdma,
        ::ge::kScalGroupRtr,
    };
    ::ge::CommandStreamBuilder cb;
    cb.set_command_alignment(cmd_align);
    cb.emit_alloc_barrier_v2(cg_index, target_all, groups, 4u, true, true, 1u);
    for (uint32_t lbu : lbu_addrs) cb.emit_lbw_write(lbu, 0u);
    cb.emit_dispatch_barrier(groups, 4u);
    cb.pad_to_256();
    if (cb.bytes().empty() || (cb.size() % 256u) != 0u) {
        if (err != nullptr) *err = "dual_mb live: failed to build SOB zero CCB packet";
        return false;
    }
    out_pkt = cb.bytes();
    return true;
}

// Hardware port pairing primary compute0 (DirectScalCard) and secondary compute1 (OwnComputeStream).
// Fails closed to Admission::single whenever slice_work_fn, compute1, or free_sram_fn is absent,
// preventing any replay of full-bucket layer chains at half-bucket offset addresses.
template <class Request, class Stats>
class DualMbLivePort {
public:
    using FreeSramFn = std::function<Arena()>;
    using VoteFn = std::function<Admission(const Request&, bool local_ok, const Plan&, std::string* err)>;
    using BuildQueuesFn = std::function<bool(const QueueBuffers&,
                                             const Plan&,
                                             const std::array<uint32_t, 4>& lbu_addrs,
                                             std::vector<uint8_t>& out_q0_pkt,
                                             uint32_t& out_q0_bars,
                                             std::vector<uint8_t>& out_q1_pkt,
                                             uint32_t& out_q1_bars,
                                             Stats& stats,
                                             std::string* err)>;

    DualMbLivePort(::ge::DirectScalCard& primary,
                   OwnComputeStream* secondary = nullptr,
                   double timeout_ms = 5000.0) noexcept
        : primary_(primary), secondary_(secondary), timeout_ms_(timeout_ms) {}

    void set_free_sram_fn(FreeSramFn fn) { free_sram_fn_ = std::move(fn); }
    void set_vote_fn(VoteFn fn) { vote_fn_ = std::move(fn); }
    void set_build_queues_fn(BuildQueuesFn fn) { build_queues_fn_ = std::move(fn); }

    Arena free_sram() const noexcept {
        if (!free_sram_fn_) return {};
        const Arena a = free_sram_fn_();
        return (a.va && (a.va % 256ULL) == 0ULL && a.bytes > 0ULL) ? a : Arena{};
    }

    Admission all_rank_vote(const Request& req, bool local_ok, const Plan& p, std::string* err) {
        const bool hw_ready = primary_.is_open() &&
                              secondary_ != nullptr &&
                              secondary_->ready &&
                              !secondary_->poisoned &&
                              static_cast<bool>(build_queues_fn_);
        std::array<uint32_t, 4> lbu{};
        const bool sobs_ok = p ? resolve_quartet_lbu(p.sob, p.sm_dcore, lbu, nullptr) : false;
        const bool admit = local_ok && hw_ready && sobs_ok;
        if (!vote_fn_) return admit ? Admission::dual : Admission::single;
        return vote_fn_(req, admit, p, err);
    }

    bool drain_both(std::string* err) {
        if (!primary_.is_open()) {
            if (err != nullptr) *err = "dual_mb live: primary card not open";
            return false;
        }
        if (!primary_.wait_chain(err, timeout_ms_)) return false;
        if (secondary_ != nullptr && secondary_->ready) {
            if (!secondary_->wait_cg(secondary_->cg_target, timeout_ms_)) {
                if (err != nullptr) *err = "dual_mb live: secondary compute1 drain timed out";
                return false;
            }
        }
        return true;
    }

    bool zero_sobs(const Fences& sob, uint32_t sm_dcore, std::string* err) {
        if (!resolve_quartet_lbu(sob, sm_dcore, lbu_addrs_, err)) return false;
        std::vector<uint8_t> pkt;
        if (!build_zero_sobs_ccb(static_cast<uint8_t>(primary_.compute_cg_index()),
                                 primary_.compute_barrier_target_all(),
                                 primary_.compute_cmd_align(),
                                 lbu_addrs_, pkt, err)) {
            return false;
        }
        uint64_t target = 0ULL;
        if (!primary_.submit_compute_ccb(pkt, &target, nullptr, err)) return false;
        return primary_.wait_compute_cg(target, timeout_ms_, err);
    }

    bool submit_and_wait(const QueueBuffers& q, const Plan& p, Stats& stats, std::string* err) {
        if (!build_queues_fn_ || secondary_ == nullptr || !secondary_->ready || secondary_->poisoned) {
            if (err != nullptr) *err = "dual_mb live: dual queues not ready for submit";
            return false;
        }
        std::vector<uint8_t> q0_pkt, q1_pkt;
        uint32_t q0_bars = 0u, q1_bars = 0u;
        if (!build_queues_fn_(q, p, lbu_addrs_, q0_pkt, q0_bars, q1_pkt, q1_bars, stats, err)) {
            return false;
        }
        uint64_t t0 = 0ULL, t1 = 0ULL;
        const bool ok0 = primary_.submit_compute_ccb(q0_pkt, &t0, nullptr, err);
        const bool ok1 = ok0 && secondary_->submit_prebuilt_async(q1_pkt, q1_bars, &t1, /*allow_inflight=*/true);
        const bool w0 = ok0 ? primary_.wait_compute_cg(t0, timeout_ms_, err) : false;
        const bool w1 = ok1 ? secondary_->wait_cg(t1, timeout_ms_) : false;
        if (!ok0 || !ok1 || !w0 || !w1) {
            if (err != nullptr && err->empty()) *err = "dual_mb live: queue submit or completion wait failed";
            return false;
        }
        (void)q0_bars;
        return true;
    }

    void abort_and_drain() noexcept {
        std::string ignored;
        if (primary_.is_open()) (void)primary_.wait_chain(&ignored, timeout_ms_);
        if (secondary_ != nullptr && secondary_->ready && !secondary_->poisoned) {
            (void)secondary_->wait_cg(secondary_->cg_target, timeout_ms_);
        }
    }

private:
    ::ge::DirectScalCard& primary_;
    OwnComputeStream* secondary_ = nullptr;
    double timeout_ms_ = 5000.0;
    std::array<uint32_t, 4> lbu_addrs_{};
    FreeSramFn free_sram_fn_;
    VoteFn vote_fn_;
    BuildQueuesFn build_queues_fn_;
};

}  // namespace banz::core::chain::dual_mb
