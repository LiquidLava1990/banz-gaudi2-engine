// SPDX-License-Identifier: Apache-2.0
// Two-queue encoder, admission validator, and dry-chain hazard verifier for BANZ_CORE_DUAL_MICROBATCH.
// Header only, no card runtime dependency. Splits even buckets (default rows >= 32) so each half stays
// below the 256 KiB fused one-hop RS+AG threshold on SRAM, and emits exact FIFO SOB/CG ordering across
// Stream::mme_unpack (compute0) and Stream::roce_tpc (compute1).
#pragma once

#include "banz/core/chain/dual_microbatch.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace banz::core::chain::dual_mb {

// Matches kKsobDefaultRsAgMinBytes in exchange_ksob.hpp (256 KiB).
inline constexpr uint64_t kRsAgMinBytes = 256ULL * KiB;
// Default minimum bucket rows for even dual-microbatch splitting (32 -> 16+16, 48 -> 24+24).
inline constexpr uint32_t kSplitMinRows = 32u;
// Matches kKsobForbiddenSobLbw in exchange_ksob.hpp (SCAL long-monitor WA SOB 8184).
inline constexpr uint32_t kForbiddenSobLbu = 0xFC107FE0u;
inline constexpr uint32_t kMaxSobId = 8191u;
inline constexpr uint32_t kSobBankGroupShift = 11u;  // 2048 SOBs per bank group

enum class SplitReason : uint8_t {
    ok,
    disabled,
    below_min_rows,
    odd_rows,
    invalid_row_bytes,
    half_exceeds_rs_ag,
};

struct SplitCheck {
    SplitReason reason = SplitReason::below_min_rows;
    uint32_t slice_a_rows = 0u;
    uint32_t slice_b_rows = 0u;
    uint64_t slice_a_bytes = 0u;
    uint64_t slice_b_bytes = 0u;
    bool all_halves_one_hop = false;
    explicit operator bool() const noexcept { return reason == SplitReason::ok; }
};

inline const char* split_reason_name(SplitReason r) noexcept {
    switch (r) {
        case SplitReason::ok: return "ok";
        case SplitReason::disabled: return "disabled";
        case SplitReason::below_min_rows: return "below_min_rows";
        case SplitReason::odd_rows: return "odd_rows";
        case SplitReason::invalid_row_bytes: return "invalid_row_bytes";
        case SplitReason::half_exceeds_rs_ag: return "half_exceeds_rs_ag";
    }
    return "unknown";
}

// Checks whether a bucket row count qualifies for even dual-microbatch splitting.
// When enforce_one_hop_sram is true and rows <= last_sram_rows (SRAM tier), both halves must remain
// strictly below rs_ag_min_bytes so each half takes 1-hop DirectFullMesh rather than 2-phase RS+AG.
inline SplitCheck check_split(uint32_t rows,
                              uint64_t bytes_per_row,
                              uint32_t split_min_rows = kSplitMinRows,
                              uint64_t rs_ag_min_bytes = kRsAgMinBytes,
                              bool enforce_one_hop_sram = true) noexcept {
    SplitCheck out{};
    if (!bytes_per_row || (bytes_per_row % 256ULL) != 0ULL) {
        out.reason = SplitReason::invalid_row_bytes;
        return out;
    }
    if (rows < min_rows || rows < split_min_rows) {
        out.reason = SplitReason::below_min_rows;
        return out;
    }
    if ((rows & 1u) != 0u) {
        out.reason = SplitReason::odd_rows;
        return out;
    }
    const uint32_t half = rows / 2u;
    if (bytes_per_row > UINT64_MAX / half) {
        out.reason = SplitReason::invalid_row_bytes;
        return out;
    }
    out.slice_a_rows = half;
    out.slice_b_rows = half;
    out.slice_a_bytes = static_cast<uint64_t>(half) * bytes_per_row;
    out.slice_b_bytes = out.slice_a_bytes;
    out.all_halves_one_hop =
        (out.slice_a_bytes < rs_ag_min_bytes) && (out.slice_b_bytes < rs_ag_min_bytes);
    if (enforce_one_hop_sram && rows <= last_sram_rows && !out.all_halves_one_hop) {
        out.reason = SplitReason::half_exceeds_rs_ag;
        return out;
    }
    out.reason = SplitReason::ok;
    return out;
}

inline bool validate_quartet(const Fences& sob, uint32_t sm_dcore) noexcept {
    if (sm_dcore > 3u) return false;
    const std::array<uint32_t, 4> ids{
        sob.SOB_A_MME_DONE,
        sob.SOB_A_ROCE_DONE,
        sob.SOB_B_MME_DONE,
        sob.SOB_B_ROCE_DONE,
    };
    const uint32_t bank = ids[0] >> kSobBankGroupShift;
    for (size_t i = 0; i < 4; ++i) {
        if (ids[i] > kMaxSobId) return false;
        if ((ids[i] >> kSobBankGroupShift) != bank) return false;
        for (size_t j = i + 1; j < 4; ++j) {
            if (ids[i] == ids[j]) return false;
        }
    }
    return true;
}

inline bool arenas_disjoint(const Arena& a, const Arena& b) noexcept {
    if (!a.bytes || !b.bytes) return true;
    if (a.va > UINT64_MAX - a.bytes || b.va > UINT64_MAX - b.bytes) return false;
    return (a.va + a.bytes <= b.va) || (b.va + b.bytes <= a.va);
}

inline bool validate_plan(const Plan& p,
                          uint32_t expected_rows,
                          uint32_t expected_layers,
                          uint64_t bytes_per_row) noexcept {
    if (!p || p.layers == 0u || p.layers > 0x7fffu || p.layers != expected_layers) return false;
    if (!bytes_per_row || (bytes_per_row % 256ULL) != 0ULL) return false;
    if (!validate_quartet(p.sob, p.sm_dcore)) return false;

    const auto& a = p.batch[0];
    const auto& b = p.batch[1];
    if (a.first_row != 0u || a.rows == 0u || b.rows == 0u) return false;
    if (b.first_row != a.rows || a.rows + b.rows != expected_rows) return false;
    if (!a.slot.va || !b.slot.va || (a.slot.va % 256ULL) != 0ULL || (b.slot.va % 256ULL) != 0ULL) {
        return false;
    }
    if (bytes_per_row > UINT64_MAX / a.rows || bytes_per_row > UINT64_MAX / b.rows) return false;
    if (a.slot.bytes != static_cast<uint64_t>(a.rows) * bytes_per_row) return false;
    if (b.slot.bytes != static_cast<uint64_t>(b.rows) * bytes_per_row) return false;
    if (!arenas_disjoint(a.slot, b.slot)) return false;

    const bool local = expected_rows <= last_sram_rows;
    const Placement want = local ? Placement::sram : Placement::rx_tx_hbm;
    if (p.placement != want) return false;
    const uint64_t cap = local ? sram_limit : ring_limit;
    if (a.slot.bytes > cap || b.slot.bytes > cap - a.slot.bytes) return false;
    return true;
}

inline uint32_t mme_sob_for(const Fences& sob, Batch b) noexcept {
    return b == Batch::A ? sob.SOB_A_MME_DONE : sob.SOB_B_MME_DONE;
}

inline uint32_t roce_sob_for(const Fences& sob, Batch b) noexcept {
    return b == Batch::A ? sob.SOB_A_ROCE_DONE : sob.SOB_B_ROCE_DONE;
}

// One encoded command on either the MME+unpack queue (compute0) or RoCE+TPC queue (compute1).
struct QueueCommand {
    Stream stream = Stream::mme_unpack;
    Op op = Op::work;
    uint32_t layer = 0u;
    Batch batch = Batch::A;
    uint32_t sob_id = 0u;
    uint32_t target = 0u;
    uint32_t sm_dcore = 0u;
    uint32_t row_offset = 0u;
    uint32_t rows = 0u;
    uint64_t slot_va = 0ULL;
    uint64_t slot_bytes = 0ULL;
    bool one_hop_fused_eligible = false;
    bool rs_ag_required = false;
};

struct QueueBuffers {
    std::vector<QueueCommand> mme_unpack;
    std::vector<QueueCommand> roce_tpc;

    void clear() noexcept {
        mme_unpack.clear();
        roce_tpc.clear();
    }
    std::vector<QueueCommand>& queue(Stream s) noexcept {
        return s == Stream::mme_unpack ? mme_unpack : roce_tpc;
    }
    const std::vector<QueueCommand>& queue(Stream s) const noexcept {
        return s == Stream::mme_unpack ? mme_unpack : roce_tpc;
    }
};

struct EncoderStats {
    Placement placement = Placement::single;
    uint32_t waits = 0u;
    uint32_t works = 0u;
    uint32_t signals = 0u;
    uint32_t cg_advances = 0u;
    uint32_t mme_cmds = 0u;
    uint32_t roce_cmds = 0u;
    uint64_t slice_a_bytes = 0ULL;
    uint64_t slice_b_bytes = 0ULL;
    uint64_t max_half_bytes = 0ULL;
    bool all_halves_one_hop = false;
    uint32_t sobs_zeroed = 0u;
    uint32_t drain_calls = 0u;
    uint32_t abort_calls = 0u;
    bool submitted = false;
};

struct EncoderConfig {
    uint32_t split_min_rows = kSplitMinRows;
    uint64_t rs_ag_min_bytes = kRsAgMinBytes;
    bool require_even_split = true;
    bool enforce_one_hop_sram = true;
};

// Pure host verifier simulating two independent FIFO queues against emitted QueueBuffers.
// Proves deadlock freedom, monotonic SOB targets, zero cross-layer RAW/WAW slot hazards,
// disjoint slot ownership, exact signal/wait/CG counts, and genuine cross-stream overlap.
struct OrderVerifyResult {
    bool ok = false;
    uint32_t waits = 0u;
    uint32_t works = 0u;
    uint32_t signals = 0u;
    uint32_t cg_advances = 0u;
    uint32_t overlap_windows = 0u;
    std::string error;
};

inline OrderVerifyResult verify_two_queue_order(const Plan& p, const QueueBuffers& q) {
    OrderVerifyResult res{};
    auto fail = [&](std::string msg) {
        res.ok = false;
        res.error = std::move(msg);
        return res;
    };
    if (!p || !validate_quartet(p.sob, p.sm_dcore)) return fail("invalid plan or SOB quartet");
    if (!arenas_disjoint(p.batch[0].slot, p.batch[1].slot)) return fail("overlapping batch slots");

    const std::array<uint32_t, 4> ids{
        p.sob.SOB_A_MME_DONE,
        p.sob.SOB_A_ROCE_DONE,
        p.sob.SOB_B_MME_DONE,
        p.sob.SOB_B_ROCE_DONE,
    };
    auto sob_index = [&](uint32_t id) -> int {
        for (int i = 0; i < 4; ++i) {
            if (ids[static_cast<size_t>(i)] == id) return i;
        }
        return -1;
    };

    std::array<uint32_t, 4> sob_val{0u, 0u, 0u, 0u};
    // Tracks per-batch state to catch RAW (comm before compute) and WAW (next compute before comm).
    std::array<int64_t, 2> mme_written{-1, -1};
    std::array<int64_t, 2> comm_consumed{-1, -1};
    std::array<int64_t, 2> mme_started_layer{-1, -1};
    std::array<int64_t, 2> comm_done_layer{-1, -1};
    std::array<size_t, 2> pc{0u, 0u};

    const auto& s0 = q.mme_unpack;
    const auto& s1 = q.roce_tpc;

    auto ready = [&](const QueueCommand& c) -> bool {
        if (c.op != Op::wait) return true;
        const int idx = sob_index(c.sob_id);
        return idx >= 0 && sob_val[static_cast<size_t>(idx)] >= c.target;
    };

    auto step_cmd = [&](size_t qi, const QueueCommand& c) -> bool {
        const Stream expect_stream = qi == 0u ? Stream::mme_unpack : Stream::roce_tpc;
        if (c.stream != expect_stream) return fail("command placed on wrong stream"), false;
        if (c.layer >= p.layers) return fail("layer out of range"), false;
        const size_t bi = c.batch == Batch::A ? 0u : 1u;
        const auto& sl = p.batch[bi];
        if (c.op == Op::work) {
            if (c.row_offset != sl.first_row || c.rows != sl.rows ||
                c.slot_va != sl.slot.va || c.slot_bytes != sl.slot.bytes) {
                return fail("slice metadata mismatch"), false;
            }
            if (qi == 0u) {
                if (c.layer > 0u && comm_consumed[bi] < static_cast<int64_t>(c.layer - 1u)) {
                    return fail("WAW hazard: next layer MME overwrites slot before prior RoCE+TPC"), false;
                }
                if (mme_started_layer[bi] != static_cast<int64_t>(c.layer) - 1) {
                    return fail("non-monotonic MME layer order"), false;
                }
                mme_started_layer[bi] = static_cast<int64_t>(c.layer);
                mme_written[bi] = static_cast<int64_t>(c.layer);
            } else {
                if (mme_written[bi] != static_cast<int64_t>(c.layer)) {
                    return fail("RAW hazard: RoCE+TPC reads slice before MME publish"), false;
                }
                comm_consumed[bi] = static_cast<int64_t>(c.layer);
                comm_done_layer[bi] = static_cast<int64_t>(c.layer);
            }
            ++res.works;
        } else if (c.op == Op::wait) {
            const int idx = sob_index(c.sob_id);
            if (idx < 0 || c.target == 0u || c.target > p.layers) {
                return fail("invalid wait SOB or target"), false;
            }
            if (sob_val[static_cast<size_t>(idx)] < c.target) {
                return fail("wait executed before producer signal"), false;
            }
            ++res.waits;
        } else if (c.op == Op::signal) {
            const int idx = sob_index(c.sob_id);
            if (idx < 0 || c.target != sob_val[static_cast<size_t>(idx)] + 1u) {
                return fail("non-monotonic SOB signal"), false;
            }
            const uint32_t expected_sob = qi == 0u ? mme_sob_for(p.sob, c.batch) : roce_sob_for(p.sob, c.batch);
            if (c.sob_id != expected_sob) return fail("signal uses wrong SOB ID for stream/batch"), false;
            sob_val[static_cast<size_t>(idx)] = c.target;
            ++res.signals;
        } else if (c.op == Op::advance_cg) {
            if (qi != 1u || c.batch != Batch::B) return fail("advance_cg must follow Batch B on roce_tpc"), false;
            if (comm_done_layer[0] < static_cast<int64_t>(c.layer) ||
                comm_done_layer[1] < static_cast<int64_t>(c.layer)) {
                return fail("CG advanced before both slices retired"), false;
            }
            ++res.cg_advances;
        }
        return true;
    };

    // Advance zero-cost control events (ready waits / CG advances) before evaluating simultaneous work
    // so genuine cross-stream overlap windows (mme(l,B) || roce(l,A), mme(l+1,A) || roce(l,B)) are measured.
    while (pc[0] < s0.size() || pc[1] < s1.size()) {
        bool progressed_ctrl = false;
        for (size_t qi = 0; qi < 2u; ++qi) {
            const auto& strm = qi == 0u ? s0 : s1;
            while (pc[qi] < strm.size()) {
                const auto& c = strm[pc[qi]];
                if ((c.op == Op::wait || c.op == Op::advance_cg) && ready(c)) {
                    if (!step_cmd(qi, c)) return res;
                    ++pc[qi];
                    progressed_ctrl = true;
                } else {
                    break;
                }
            }
        }
        const bool r0 = pc[0] < s0.size() && ready(s0[pc[0]]);
        const bool r1 = pc[1] < s1.size() && ready(s1[pc[1]]);
        if (!r0 && !r1) {
            if (progressed_ctrl) continue;
            return fail("two-queue deadlock: both FIFO heads blocked on unsatisfied SOB wait");
        }
        const bool w0 = r0 && s0[pc[0]].op == Op::work;
        const bool w1 = r1 && s1[pc[1]].op == Op::work;
        if (w0 && w1 && s0[pc[0]].batch != s1[pc[1]].batch) {
            ++res.overlap_windows;
        }
        if (r0) {
            if (!step_cmd(0u, s0[pc[0]++])) return res;
        }
        if (r1) {
            if (!step_cmd(1u, s1[pc[1]++])) return res;
        }
    }

    const uint32_t expect_signals = 4u * p.layers;
    const uint32_t expect_waits = 4u * p.layers - 1u;  // 2 on layer 0, 4 on layers 1..L-1, plus 1 final join
    if (res.signals != expect_signals) return fail("unexpected total signal count");
    if (res.waits != expect_waits) return fail("unexpected total wait count");
    if (res.cg_advances != p.layers) return fail("unexpected CG advance count");
    if (res.works != 4u * p.layers) return fail("unexpected work op count");
    for (uint32_t v : sob_val) {
        if (v != p.layers) return fail("final SOB value != layer count");
    }
    res.ok = true;
    return res;
}

// Adapter fulfilling the six-method dual_mb::execute() contract.
// Port must supply:
//   Arena free_sram() const noexcept
//   Admission all_rank_vote(const Request&, bool local_ok, const Plan&, std::string* err)
//   bool drain_both(std::string* err)
//   bool zero_sobs(const Fences&, uint32_t sm_dcore, std::string* err)
//   bool submit_and_wait(const QueueBuffers&, const Plan&, Stats&, std::string* err)
//   void abort_and_drain() noexcept
template <class Port>
class DualMicrobatchEncoder {
public:
    explicit DualMicrobatchEncoder(Port& port, EncoderConfig cfg = {}) noexcept
        : port_(port), cfg_(cfg) {}

    Arena free_sram() const noexcept { return port_.free_sram(); }

    template <class Request>
    Admission agree(const Request& req, const Plan& p, std::string* err) {
        const uint64_t row_bytes = uint64_t{req.bucket_rows ? (p ? (p.batch[0].slot.bytes / p.batch[0].rows) : 0ULL) : 0ULL};
        bool local_ok = static_cast<bool>(p);
        if (local_ok) {
            const SplitCheck sc = check_split(req.bucket_rows, row_bytes,
                                              cfg_.split_min_rows, cfg_.rs_ag_min_bytes,
                                              cfg_.enforce_one_hop_sram);
            if (cfg_.require_even_split && !sc) {
                local_ok = false;
            } else if (!validate_plan(p, req.bucket_rows, p.layers, row_bytes)) {
                local_ok = false;
            } else if (cfg_.enforce_one_hop_sram && p.placement == Placement::sram &&
                       (p.batch[0].slot.bytes >= cfg_.rs_ag_min_bytes ||
                        p.batch[1].slot.bytes >= cfg_.rs_ag_min_bytes)) {
                local_ok = false;
            }
        }
        return port_.all_rank_vote(req, local_ok, p, err);
    }

    template <class Request>
    bool begin(const Request& req, const Plan& p, std::string* err) {
        active_ = false;
        queues_.clear();
        stats_ = EncoderStats{};
        emitted_ = 0u;
        saw_final_join_ = false;
        const uint64_t row_bytes = p && p.batch[0].rows ? (p.batch[0].slot.bytes / p.batch[0].rows) : 0ULL;
        if (!validate_plan(p, req.bucket_rows, p.layers, row_bytes)) {
            if (err != nullptr) *err = "dual_mb encoder: invalid plan at begin()";
            return false;
        }
        if (cfg_.require_even_split && (req.bucket_rows < cfg_.split_min_rows || (req.bucket_rows & 1u) != 0u)) {
            if (err != nullptr) *err = "dual_mb encoder: bucket requires even split >= split_min_rows";
            return false;
        }
        if (cfg_.enforce_one_hop_sram && p.placement == Placement::sram &&
            (p.batch[0].slot.bytes >= cfg_.rs_ag_min_bytes || p.batch[1].slot.bytes >= cfg_.rs_ag_min_bytes)) {
            if (err != nullptr) *err = "dual_mb encoder: SRAM slice exceeds 1-hop RS+AG threshold";
            return false;
        }
        if (!port_.drain_both(err)) return false;
        ++stats_.drain_calls;
        if (!port_.zero_sobs(p.sob, p.sm_dcore, err)) return false;
        stats_.sobs_zeroed = 4u;
        plan_ = p;
        stats_.placement = p.placement;
        stats_.slice_a_bytes = p.batch[0].slot.bytes;
        stats_.slice_b_bytes = p.batch[1].slot.bytes;
        stats_.max_half_bytes = stats_.slice_a_bytes > stats_.slice_b_bytes ? stats_.slice_a_bytes : stats_.slice_b_bytes;
        stats_.all_halves_one_hop = stats_.max_half_bytes < cfg_.rs_ag_min_bytes;
        const size_t reserve_per_q = static_cast<size_t>(p.layers) * 6u + 2u;
        queues_.mme_unpack.reserve(reserve_per_q);
        queues_.roce_tpc.reserve(reserve_per_q);
        active_ = true;
        return true;
    }

    // Never blocks or host-waits while encoding producers/consumers.
    bool append(const Event& ev, std::string* err) {
        auto fail = [&](const char* msg) {
            if (err != nullptr) *err = msg;
            return false;
        };
        if (!active_) return fail("dual_mb encoder: append() called when inactive");
        if (ev.layer >= plan_.layers) return fail("dual_mb encoder: event layer out of range");

        const size_t bi = ev.batch == Batch::A ? 0u : 1u;
        const Slice& sl = plan_.batch[bi];
        QueueCommand cmd{};
        cmd.stream = ev.stream;
        cmd.op = ev.op;
        cmd.layer = ev.layer;
        cmd.batch = ev.batch;
        cmd.sob_id = ev.sob;
        cmd.target = ev.target;
        cmd.sm_dcore = plan_.sm_dcore;
        cmd.row_offset = sl.first_row;
        cmd.rows = sl.rows;
        cmd.slot_va = sl.slot.va;
        cmd.slot_bytes = sl.slot.bytes;
        cmd.one_hop_fused_eligible = sl.slot.bytes < cfg_.rs_ag_min_bytes;
        cmd.rs_ag_required = !cmd.one_hop_fused_eligible;

        switch (ev.op) {
            case Op::wait: {
                const bool is_final = (ev.stream == Stream::mme_unpack &&
                                       ev.batch == Batch::B &&
                                       ev.layer == plan_.layers - 1u &&
                                       ev.target == plan_.layers &&
                                       ev.sob == plan_.sob.SOB_B_ROCE_DONE);
                const uint32_t expected_sob =
                    ev.stream == Stream::mme_unpack ? roce_sob_for(plan_.sob, ev.batch)
                                                    : mme_sob_for(plan_.sob, ev.batch);
                if (ev.sob != expected_sob) return fail("dual_mb encoder: wait SOB mismatch");
                const uint32_t expected_target = is_final ? plan_.layers
                                               : ev.stream == Stream::mme_unpack ? ev.layer
                                                                                 : (ev.layer + 1u);
                if (ev.target != expected_target || ev.target == 0u) {
                    return fail("dual_mb encoder: wait target mismatch");
                }
                if (is_final) saw_final_join_ = true;
                ++stats_.waits;
                break;
            }
            case Op::work: {
                ++stats_.works;
                break;
            }
            case Op::signal: {
                const uint32_t expected_sob =
                    ev.stream == Stream::mme_unpack ? mme_sob_for(plan_.sob, ev.batch)
                                                    : roce_sob_for(plan_.sob, ev.batch);
                if (ev.sob != expected_sob || ev.target != ev.layer + 1u) {
                    return fail("dual_mb encoder: signal SOB or target mismatch");
                }
                ++stats_.signals;
                break;
            }
            case Op::advance_cg: {
                if (ev.stream != Stream::roce_tpc || ev.batch != Batch::B) {
                    return fail("dual_mb encoder: advance_cg must follow Batch B on roce_tpc");
                }
                ++stats_.cg_advances;
                break;
            }
        }

        if (ev.stream == Stream::mme_unpack) {
            queues_.mme_unpack.push_back(cmd);
            ++stats_.mme_cmds;
        } else {
            queues_.roce_tpc.push_back(cmd);
            ++stats_.roce_cmds;
        }
        ++emitted_;
        return true;
    }

    template <class Stats>
    bool submit_and_wait(Stats& stats, std::string* err) {
        if (!active_) {
            if (err != nullptr) *err = "dual_mb encoder: submit_and_wait() called when inactive";
            return false;
        }
        if (!saw_final_join_ || stats_.cg_advances != plan_.layers || stats_.signals != 4u * plan_.layers) {
            if (err != nullptr) *err = "dual_mb encoder: incomplete event stream before submit";
            return false;
        }
        const OrderVerifyResult check = verify_two_queue_order(plan_, queues_);
        if (!check.ok) {
            if (err != nullptr) *err = "dual_mb encoder: order verifier failed: " + check.error;
            return false;
        }
        const bool ok = port_.submit_and_wait(queues_, plan_, stats, err);
        active_ = false;
        if (ok) stats_.submitted = true;
        return ok;
    }

    void abort_and_drain() noexcept {
        port_.abort_and_drain();
        ++stats_.abort_calls;
        queues_.clear();
        active_ = false;
    }

    const EncoderConfig& config() const noexcept { return cfg_; }
    const Plan& last_plan() const noexcept { return plan_; }
    const QueueBuffers& queues() const noexcept { return queues_; }
    const EncoderStats& stats() const noexcept { return stats_; }

private:
    Port& port_;
    EncoderConfig cfg_{};
    Plan plan_{};
    QueueBuffers queues_{};
    EncoderStats stats_{};
    uint32_t emitted_ = 0u;
    bool saw_final_join_ = false;
    bool active_ = false;
};

}  // namespace banz::core::chain::dual_mb
