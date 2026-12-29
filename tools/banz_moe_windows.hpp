// Expert part of a prompt piece with on-chip weight windows (banz/window_chain.hpp): the weights are expanded into
// banks of the chip's own memory and the matrix jobs read them there, never from card memory. Off by default.
//
//   gather | expand up and matrix up, window by window | activation | expand down and matrix down | scatter
//
// The part is cut into chains that run in order on one stream. The host builds a chain while the one before it runs, so
// a chain is short: about kChainJobs matrix jobs. Every bank is free at a cut.
#pragma once

#include "banz/core/piece_run.hpp"
#include "banz/window_chain.hpp"
#include "banz/core/experts/mme_dispatch.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <functional>
#include <stdexcept>

namespace banz_moe_windows {

// BANZ_MOE_WINDOWS: off (default), on, or <up>x<down>[x<banks>] experts a window. Anything else stops the start.
inline banz::core::WindowSwitch switch_from_env() {
    const char* const        raw = std::getenv("BANZ_MOE_WINDOWS");
    banz::core::WindowSwitch out;
    if (const std::string why = banz::core::parse_window_switch(raw == nullptr ? "" : raw, out); !why.empty())
        throw std::invalid_argument("BANZ_MOE_WINDOWS: " + why);
    const char* const dedup = std::getenv("BANZ_MOE_DEDUP_DEQ");
    if (out.on && (dedup == nullptr || dedup[0] != '1'))
        throw std::invalid_argument("BANZ_MOE_WINDOWS needs BANZ_MOE_DEDUP_DEQ=1: a window holds each expert once");
    return out;
}

// The launch that expands `count` experts, named by the ids at `ids_va`, to `dst_va`.
using Expand = std::function<ge::TpcLaunchParams(uint64_t dst_va, uint64_t ids_va, uint32_t count)>;

// One direction (up or down): its bank plan and where its window id lists start in the shared id table.
struct Side {
    banz::core::WindowPlan plan;
    Expand                 expand;
    uint64_t               ids_off = 0ULL; // entries

    static constexpr uint32_t kLine = 16u; // ids a 64 byte line: every list starts on its own line
    uint32_t stride() const noexcept { return (plan.per_window + kLine - 1u) / kLine * kLine; }
    ge::TpcLaunchParams launch(uint64_t ids_va, uint32_t w, uint64_t dst_va) const {
        return expand(dst_va, ids_va + (ids_off + uint64_t(w) * stride()) * 4ULL, plan.count(w));
    }
};

struct Region {
    uint64_t va    = 0ULL;
    uint64_t bytes = 0ULL;
};

// Most ids the two lists of `parts` experts can take, for the caller's allocation.
inline uint64_t max_id_bytes(uint32_t parts) noexcept { return uint64_t(parts) * 2ULL * Side::kLine * 4ULL; }

// Plans one side. The window size follows the launch's own cut over the engines. Empty, or the refusal.
[[nodiscard]] inline std::string plan_side(const Region& r, uint64_t part_bytes, uint32_t parts, uint32_t banks,
                                           uint32_t per_window, Side& s) {
    const auto box_items = [&](uint32_t n) {
        const ge::TpcLaunchParams t = s.expand(r.va, r.va, n);
        return uint64_t(t.box_size[0]) * t.box_size[1] * t.box_size[2];
    };
    const ge::TpcLaunchParams one = s.expand(r.va, r.va, 1u);
    return banz::core::plan_windows({r.va, r.bytes, part_bytes, parts, banks, per_window},
                                    uint64_t(one.grid_size[0]) * one.grid_size[1], box_items, s.plan);
}

// Replaces the plain list of expert ids by the lists of every window, up first. Unused entries repeat id 0's expert.
inline void pack_ids(Side& up, Side& down, std::vector<int32_t>& ids) {
    const std::vector<int32_t> plain = ids;
    ids.clear();
    for (Side* s : {&up, &down}) {
        s->ids_off = ids.size();
        ids.resize(ids.size() + size_t(s->plan.windows()) * s->stride(), plain.front());
        for (uint32_t p = 0u; p < plain.size(); ++p) {
            const uint32_t w = s->plan.window_of(p);
            ids[size_t(s->ids_off) + size_t(w) * s->stride() + (p - s->plan.first(w))] = plain[p];
        }
    }
}

// Jobs of a list laid out as `weights_va + part * part_bytes`: the part comes from the job's own address, so the list
// may be in any order.
inline std::vector<banz::WindowJob> jobs_of(const std::vector<banz_moe_mme::MmeOpItem>& ops, uint64_t weights_va,
                                            uint64_t part_bytes) {
    std::vector<banz::WindowJob> jobs;
    jobs.reserve(ops.size());
    for (const auto& o : ops)
        jobs.push_back({o.tmpl, o.addr_a, o.addr_c, static_cast<uint32_t>((o.addr_b - weights_va) / part_bytes)});
    return jobs;
}

struct Piece {
    const Side&                  up;
    const Side&                  down;
    std::vector<banz::WindowJob> up_jobs;
    std::vector<banz::WindowJob> down_jobs;
    uint64_t                     ids_va;
    ge::TpcLaunchParams          gather;
    ge::TpcLaunchParams          activation;
    ge::TpcLaunchParams          scatter;
};

inline constexpr uint32_t kChainJobs = 64u; // matrix jobs a chain: its build is shorter than the run of the one before

namespace detail {

inline ge::ChainOpSpec plain_op(const ge::TpcLaunchParams& t, uint32_t wait_mask) {
    ge::ChainOpSpec op = banz::window_detail::slot_op(ge::kScalGroupTpc, 0u, wait_mask);
    op.tpc             = t;
    return op;
}

// One side with its jobs sorted and the windows a chain of it takes.
struct Lane {
    const Side*      side = nullptr;
    banz::WindowJobs jobs;
    uint32_t         length = 1u;

    uint32_t               chains() const noexcept { return (side->plan.windows() + length - 1u) / length; }
    banz::core::WindowSpan span(uint32_t i) const noexcept {
        return {i * length, std::min(side->plan.windows(), (i + 1u) * length)};
    }
    std::string set(const Side& s, std::vector<banz::WindowJob>&& list) {
        side                 = &s;
        const uint64_t count = std::max<size_t>(1u, list.size());
        length = std::max(s.plan.banks, static_cast<uint32_t>(uint64_t(s.plan.windows()) * kChainJobs / count));
        return banz::sort_jobs(s.plan, std::move(list), jobs);
    }
    std::string append(uint32_t i, uint64_t ids_va, uint32_t before, std::vector<ge::ChainOpSpec>& ops) const {
        const auto expand = [&](uint32_t w, uint64_t dst) { return side->launch(ids_va, w, dst); };
        return banz::append_windows(side->plan, span(i), jobs, before, expand, ops);
    }
};

} // namespace detail

// The chains of a piece, in their order.
class Chains {
public:
    // Empty, or the refusal.
    [[nodiscard]] std::string set(Piece&& p) {
        ids_va_         = p.ids_va;
        plain_          = {std::move(p.gather), std::move(p.activation), std::move(p.scatter)};
        std::string why = up_.set(p.up, std::move(p.up_jobs));
        return why.empty() ? down_.set(p.down, std::move(p.down_jobs)) : why;
    }
    uint32_t size() const noexcept { return 1u + up_.chains() + down_.chains(); }
    // Writes chain i to `ops`. Empty, or the refusal.
    [[nodiscard]] std::string build(uint32_t i, std::vector<ge::ChainOpSpec>& ops) const {
        ops.clear();
        if (i == 0u) ops.push_back(detail::plain_op(plain_[0], 0u));
        if (i == 0u) return {};
        if (i <= up_.chains()) return up_.append(i - 1u, ids_va_, 0u, ops);
        const uint32_t down = i - 1u - up_.chains();
        if (down == 0u) ops.push_back(detail::plain_op(plain_[1], 0u));
        const uint32_t activation_slot = down == 0u ? 1u : 0u; // vector slot 0
        std::string    why             = down_.append(down, ids_va_, activation_slot, ops);
        if (down + 1u == down_.chains())
            ops.push_back(detail::plain_op(plain_[2], banz::window_matrix_mask(down_.side->plan)));
        return why;
    }

private:
    detail::Lane                       up_, down_;
    std::array<ge::TpcLaunchParams, 3> plain_{};
    uint64_t                           ids_va_ = 0ULL;
};

inline ge::ChainBuildOptions build_options() noexcept {
    ge::ChainBuildOptions o{};
    o.in_chain_sob_reset   = true;
    o.enable_mme_b2b_no_eb = true; // jobs of one window have disjoint outputs, proven by their ranges
    return o;
}

// Runs the piece and waits for it. `build_ms` adds the host time of chain building and submission. kNoWindows, with the
// reason in `why`, when a chain was refused and the ones before it have ended: only the last chain writes the piece's
// output, so the same rows can run again on another path. kFailed when the card did not end a chain.
[[nodiscard]] inline banz::core::PieceEnd run(ge::DirectScalCard& card, Piece&& p, double& build_ms, std::string& why) {
    static thread_local std::vector<ge::ChainOpSpec> ops;
    const auto                                       opts = build_options();
    const auto                                       t0   = std::chrono::steady_clock::now();
    Chains                                           chains;
    why = chains.set(std::move(p));
    for (uint32_t i = 0u; why.empty() && i < chains.size(); ++i) {
        why = chains.build(i, ops);
        if (why.empty() && !card.launch_temp_chain_async(ops, opts, &why) && why.empty()) why = "a chain did not start";
    }
    build_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::string wait_err;
    if (!card.wait_chain(&wait_err, 15000.0)) { // also after a refusal: earlier chains may still run
        why += " wait: " + wait_err;
        return banz::core::PieceEnd::kFailed;
    }
    return why.empty() ? banz::core::PieceEnd::kRan : banz::core::PieceEnd::kNoWindows;
}

} // namespace banz_moe_windows
