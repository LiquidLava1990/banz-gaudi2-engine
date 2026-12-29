// Core step chain: a side job of a stage taken off the step's path (BANZ_CORE_LATE_MIX, off unless 1 or on).
//
// A stage with a residual mix runs [scatter TPC] [mix matrix job] [norm TPC with the mix's weights work] [matrix job]
// ... one behind the other, though the norm reads nothing the mix makes: the mix's weights are first read by the next
// scatter. Late form, same launches' arithmetic, other order:
//   - the norm joins the mix's barrier group (join_lead), so both start behind the scatter,
//   - the weights work leaves the norm and is tucked behind the matrix job that follows (tuck_behind_matrix): it waits
//     for all that ran before that matrix job (the group's entry counts), and runs while the TPC cores have nothing
//     to do. The next TPC job queues behind it on core 0 and every later wait for the TPCs counts it. That matrix job
//     waits for all before it too: the engines of a group share one counter, so without it one engine done with both
//     jobs would look like both engines done with the mix.
// Nothing here knows a model; the caller names the ops and proves the buffers (disjoint, alive until the side job ran).
#pragma once

#include "banz/core/ab_switch.hpp"
#include "banz/hw_direct_scal.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

namespace banz::core::chain {

inline constexpr size_t kNoLead = static_cast<size_t>(-1);

inline bool parse_late_mix(const char* v) noexcept {
    return v != nullptr && (std::strcmp(v, "1") == 0 || std::strcmp(v, "on") == 0);
}

inline constexpr const char* kLateMixEnv = "BANZ_CORE_LATE_MIX";
inline ab::Live<bool> g_late_mix_turns{kLateMixEnv, ab::parse_01};

// Read once a process, or this block's side when the two forms take turns (BANZ_CORE_AB).
inline bool late_mix_on() noexcept {
    static const bool own = parse_late_mix(std::getenv(kLateMixEnv));
    return g_late_mix_turns.pick(own);
}

inline bool is_sibling(const ::ge::ChainOpSpec& op) noexcept {
    return (op.flags & ::ge::kChainOpSameGroupAsPrev) != 0u;
}

// `op`, placed right behind the group of `lead`, waits for what the lead waited for and not for the lead.
inline void join_lead(::ge::ChainOpSpec& op, const ::ge::ChainOpSpec& lead) noexcept {
    op.wait_before = lead.wait_before;
    op.flags       = static_cast<uint8_t>(op.flags | ::ge::kChainOpSameGroupAsPrev);
}

// The lead of the matrix group the chain ends with, kNoLead when its last op is no matrix job.
inline size_t last_matrix_lead(const std::vector<::ge::ChainOpSpec>& ops) noexcept {
    size_t i = ops.size();
    while (i > 0u && ops[i - 1u].engine_group == ::ge::kScalGroupMme) {
        --i;
        if (!is_sibling(ops[i])) return i;
    }
    return kNoLead;
}

// Puts `side` (one TPC box, core 0) behind the first matrix job at or after `from` and its matrix siblings; `at` is its
// place. False, chain untouched: no matrix job there, or one whose group entry the side job cannot wait on (a sibling
// of an op before `from`, or a job on explicit signal slots).
inline bool tuck_behind_matrix(std::vector<::ge::ChainOpSpec>& ops, size_t from, ::ge::ChainOpSpec side, size_t& at) {
    size_t i = from;
    while (i < ops.size() && ops[i].engine_group != ::ge::kScalGroupMme) ++i;
    if (i >= ops.size() || is_sibling(ops[i]) || (ops[i].flags & ::ge::kChainOpExplicitSobSlots) != 0u) return false;
    ops[i].wait_before = ::ge::ChainBarrierMode::kWaitAll;
    for (++i; i < ops.size() && ops[i].engine_group == ::ge::kScalGroupMme && is_sibling(ops[i]); ++i) {
        ops[i].wait_before = ::ge::ChainBarrierMode::kWaitAll;
    }
    side.wait_before      = ::ge::ChainBarrierMode::kWaitAll;
    side.signal_after     = true;
    side.tpc_start_engine = 0u;
    side.flags = static_cast<uint8_t>(side.flags | ::ge::kChainOpSameGroupAsPrev | ::ge::kChainOpExplicitTpcStart);
    ops.insert(ops.begin() + static_cast<std::ptrdiff_t>(i), std::move(side));
    at = i;
    return true;
}

// The side job a step still owes. A stage opens it when its norm went out without the side work and the host op settles
// it; a second open before that, or a settle of another one, is refused, so a lost side job fails the step loudly and
// never runs on weights of the step before.
class LateLedger {
public:
    bool open(uint32_t id) noexcept {
        if (owed_) return false;
        owed_ = true;
        id_   = id;
        return true;
    }
    bool settle(uint32_t id) noexcept {
        if (!owed_ || id_ != id) return false;
        owed_ = false;
        return true;
    }
    bool idle() const noexcept { return !owed_; }
    void reset() noexcept { owed_ = false; }

private:
    bool     owed_ = false;
    uint32_t id_   = 0u;
};

}  // namespace banz::core::chain
