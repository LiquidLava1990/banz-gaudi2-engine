// Chain ops of weight windows (banz/core/weight_windows.hpp): the expansions on the vector engines and the matrix
// jobs that read them, in one chain, with a signal slot a bank and side. Used for any model's bucketed matrix jobs.
#pragma once

#include "banz/core/weight_windows.hpp"
#include "banz/hw_direct_scal.hpp"
#include "banz/mme_job_range.hpp"

#include <string>
#include <utility>
#include <vector>

namespace banz {

static_assert(core::kWindowMaxBanks < ge::ChainSyncConfig::kNumMmeSobs, "a signal slot a bank, slot 0 for the others");

// One matrix job. It names its part itself, so any order of the jobs is safe.
struct WindowJob {
    const ge::MmeDescriptorTemplate* tmpl = nullptr;
    uint64_t                         a    = 0ULL;
    uint64_t                         c    = 0ULL;
    uint32_t                         part = 0u;
};

// Jobs with their window: `order` lists them window by window (the given order kept inside one), window w's are
// `start[w]` .. `start[w + 1]`.
struct WindowJobs {
    std::vector<WindowJob> jobs;
    std::vector<uint32_t>  order;
    std::vector<uint32_t>  start;
};

// Empty, or the refusal.
[[nodiscard]] inline std::string sort_jobs(const core::WindowPlan& p, std::vector<WindowJob> jobs, WindowJobs& out) {
    out.jobs = std::move(jobs);
    out.start.assign(size_t(p.windows()) + 1u, 0u);
    out.order.resize(out.jobs.size());
    for (const WindowJob& j : out.jobs) {
        if (j.part >= p.parts || j.tmpl == nullptr) return "weight windows: a job names no part";
        ++out.start[p.window_of(j.part) + 1u];
    }
    for (size_t w = 1u; w < out.start.size(); ++w) out.start[w] += out.start[w - 1u];
    std::vector<uint32_t> at(out.start.begin(), out.start.end() - 1);
    for (uint32_t i = 0u; i < out.jobs.size(); ++i) out.order[at[p.window_of(out.jobs[i].part)]++] = i;
    return {};
}

namespace window_detail {

inline ge::ChainOpSpec slot_op(uint8_t group, uint32_t slot, uint32_t wait_mask) {
    ge::ChainOpSpec op{};
    op.engine_group    = group;
    op.wait_before     = ge::ChainBarrierMode::kNone;
    op.flags           = ge::kChainOpExplicitSobSlots;
    op.signal_sob_slot = static_cast<uint8_t>(slot);
    op.wait_sob_mask   = wait_mask;
    return op;
}

} // namespace window_detail

// Appends the windows `span` of `plan` to `ops`, one chain's worth. `before`: slots an earlier op of this chain signals and the first
// expansions wait for (0: none). `expand(w, dst_va)` gives the launch that writes window w's parts to dst_va.
// The return is empty, or the reason of the refusal; `ops` is then unusable.
template <class Expand>
[[nodiscard]] std::string append_windows(const core::WindowPlan& plan, core::WindowSpan span, const WindowJobs& sorted,
                                         uint32_t before, Expand expand, std::vector<ge::ChainOpSpec>& ops) {
    const std::vector<core::WindowStep> steps = core::window_steps(plan, span);
    if (std::string why = core::check_window_steps(plan, span, steps); !why.empty()) return why;
    const std::vector<uint32_t>& start = sorted.start;
    for (const core::WindowStep& s : steps) {
        const uint32_t vector_bit = 1u << s.slot;
        const uint32_t matrix_bit = 1u << (ge::ChainSyncConfig::kNumTpcSobs + s.slot);
        if (s.produce) {
            ops.push_back(window_detail::slot_op(ge::kScalGroupTpc, s.slot, s.waits ? matrix_bit : before));
            ops.back().tpc = expand(s.window, plan.bank_va(s.window));
            continue;
        }
        const uint32_t end = start[s.window + 1u];
        if (start[s.window] == end) return "weight windows: window " + std::to_string(s.window) + " has no job";
        for (uint32_t i = start[s.window]; i < end; ++i) {
            const WindowJob& j = sorted.jobs[sorted.order[i]];
            ge::ChainOpSpec  op =
                window_detail::slot_op(ge::kScalGroupMme, s.slot, i == start[s.window] ? vector_bit : 0u);
            op.signal_after = i + 1u == end;
            op.mme_tmpl     = j.tmpl;
            op.mme_addr_a   = j.a;
            op.mme_addr_b   = plan.part_va(j.part);
            op.mme_addr_c   = j.c;
            stamp_mme_job_range(op, mme_job_range(*j.tmpl));
            if (!op.mme_b2b_footprint_valid) return "weight windows: a job shape without a known range";
            const auto& b = op.mme_b2b_reads[1];
            if (!plan.holds(s.window, b.lo, b.hi - b.lo))
                return "weight windows: a job of window " + std::to_string(s.window) + " reads outside its bank";
            ops.push_back(std::move(op));
        }
    }
    return {};
}

// Slots all windows of a chain signal on the matrix side: an op after the windows waits for these.
inline uint32_t window_matrix_mask(const core::WindowPlan& p) noexcept {
    return ((1u << p.banks) - 1u) << (ge::ChainSyncConfig::kNumTpcSobs + 1u);
}

} // namespace banz
