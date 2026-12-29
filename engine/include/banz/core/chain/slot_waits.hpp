// SPDX-License-Identifier: Apache-2.0
#pragma once
// Core step chain: explicit slot waits for a block of vector and matrix launches, derived from the buffers they touch.
//
// Model, the PreparedChain compiler's explicit slot semantics: a launch runs on every engine of its group, each engine
// runs its group's launches in chain order, and a wait on a slot holds a launch until every earlier launch that signals
// the slot is complete on all engines. So launch `a` is complete before launch `b` starts when b waits for a, or waits
// for a later launch of a's group, or comes after a launch of its own group for which that holds. Two launches of one
// group need no such proof on a buffer they are both lane local on (each engine touches the same bytes in both, so its
// own order is enough).
// For every launch the planner finds the launches it must not overlap (the last writer of what it touches and, for what
// it writes, the readers since), waits for the latest of them in the other group, and then requires the completion
// proof for all of them. A missing proof, or a wait whose slot was reused in between, refuses the launch. The model
// needs every launch to run on all engines of its group: every vector core, both matrix engines (grid_covers_all_cores,
// runs_on_both_engines). Header only, no switch.
#include "banz/core/chain/chain_ops.hpp"
#include "banz/core/scalar.hpp"
#include "banz/direct_roce_nic.hpp"


#include <algorithm>
#include <array>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace banz::core::chain {

inline constexpr bool grid_covers_all_cores(uint32_t grid0) noexcept {
    const uint32_t box = scalar::ceil_div_or_0(grid0, ::banz::kG2DefaultTpcCores);
    return grid0 > 0u && scalar::ceil_div_or_0(grid0, box) == ::banz::kG2DefaultTpcCores;
}

inline bool runs_on_both_engines(const ::ge::MmeDescriptorTemplate& t) noexcept {
    bool seen[2] = {t.descs.empty(), t.descs.empty()};
    for (const ::ge::MmeEngineDesc& d : t.descs) {
        if (d.engine_id < 2u) seen[d.engine_id] = true;
    }
    return seen[0] && seen[1];
}

class SlotWaitPlanner {
public:
    static constexpr uint32_t kMaxBuffers = 64u;

    struct Launch {
        bool     is_mme             = false;
        uint64_t reads              = 0ULL; // one bit a buffer
        uint64_t writes             = 0ULL;
        uint64_t lane_local         = 0ULL; // buffers split across the group's engines the same way every time
        uint32_t extra_wait_mask    = 0u;   // waits on launches ahead of the planned block
        int32_t  forced_signal_slot = -1;   // signal this slot instead of the next pooled one
    };
    struct Slots {
        uint32_t wait_mask   = 0u;
        int32_t  signal_slot = -1;
    };

    static std::vector<uint8_t> slot_range(uint32_t first, uint32_t count) {
        std::vector<uint8_t> out(count);
        for (uint32_t i = 0u; i < count; ++i) out[i] = static_cast<uint8_t>(first + i);
        return out;
    }

    SlotWaitPlanner(std::vector<uint8_t> tpc_pool, std::vector<uint8_t> mme_pool)
        : pool_{std::move(tpc_pool), std::move(mme_pool)} {
        last_writer_.fill(-1);
    }

    size_t size() const noexcept { return nodes_.size(); }

    // True when launch `a` is proven complete on every engine before launch `b` starts on any.
    bool done_before(size_t a, size_t b) const noexcept {
        return a < b && b < nodes_.size() && test(nodes_[b].done, a);
    }

    // Appends the next launch in chain order. `signals` gives it the next pooled slot of its group.
    bool add(const Launch& l, bool signals, Slots& out, std::string* err = nullptr) {
        Node                 node{};
        std::vector<int32_t> must_be_done;
        uint32_t             wait_mask    = l.extra_wait_mask;
        int32_t              latest_other = -1; // complete only once every earlier launch of its group is
        node.launch = l;
        for (int32_t r : requirements(l)) {
            const Node& other = nodes_[static_cast<size_t>(r)];
            if (other.launch.is_mme == l.is_mme && lane_local_pair(other.launch, l)) continue;
            must_be_done.push_back(r);
            if (other.launch.is_mme != l.is_mme) latest_other = std::max(latest_other, r);
        }
        if (latest_other >= 0 && !wait_bit(nodes_[static_cast<size_t>(latest_other)], wait_mask)) {
            return refuse(err, "a wait reaches past the SOB slot reuse window");
        }
        node.done = done_set(l.is_mme, wait_mask);
        for (int32_t r : must_be_done) {
            if (!test(node.done, static_cast<size_t>(r))) {
                return refuse(err, "two launches share a buffer and no wait proves the first complete");
            }
        }
        assign_slot(node, signals);
        track(l, static_cast<int32_t>(nodes_.size()));
        out.wait_mask   = wait_mask;
        out.signal_slot = node.slot;
        nodes_.push_back(std::move(node));
        return true;
    }

private:
    struct Node {
        Launch                launch{};
        int32_t               slot         = -1;
        uint32_t              signal_index = 0u;
        bool                  pooled       = false;
        std::vector<uint64_t> done; // launches complete before this one starts, one bit each
    };

    static bool refuse(std::string* err, const char* why) {
        if (err != nullptr) *err = why;
        return false;
    }
    static bool test(const std::vector<uint64_t>& bits, size_t i) noexcept {
        return (i / 64u) < bits.size() && ((bits[i / 64u] >> (i % 64u)) & 1ULL) != 0ULL;
    }
    static void merge(std::vector<uint64_t>& into, const std::vector<uint64_t>& from) noexcept {
        for (size_t w = 0u; w < std::min(into.size(), from.size()); ++w) into[w] |= from[w];
    }
    static uint32_t slot_bit(const Node& n) noexcept {
        return n.launch.is_mme ? mme_sob_bit(static_cast<uint32_t>(n.slot))
                               : tpc_sob_bit(static_cast<uint32_t>(n.slot));
    }
    static bool lane_local_pair(const Launch& a, const Launch& b) noexcept {
        const uint64_t shared = (a.writes & (b.reads | b.writes)) | (a.reads & b.writes);
        return (shared & ~(a.lane_local & b.lane_local)) == 0ULL;
    }

    // The earlier launches `l` must not overlap: last writers of what it touches, readers of what it overwrites.
    std::vector<int32_t> requirements(const Launch& l) const {
        std::vector<int32_t> req;
        for (uint32_t b = 0u; b < kMaxBuffers; ++b) {
            const uint64_t bit = 1ULL << b;
            if (((l.reads | l.writes) & bit) == 0ULL) continue;
            if (last_writer_[b] >= 0) req.push_back(last_writer_[b]);
            if ((l.writes & bit) != 0ULL) req.insert(req.end(), readers_[b].begin(), readers_[b].end());
        }
        std::sort(req.begin(), req.end());
        req.erase(std::unique(req.begin(), req.end()), req.end());
        return req;
    }

    bool wait_bit(const Node& dep, uint32_t& mask) const noexcept {
        const uint32_t g = dep.launch.is_mme ? 1u : 0u;
        if (dep.slot < 0) return false;
        if (dep.pooled && signals_[g] - dep.signal_index > pool_[g].size()) return false;
        mask |= slot_bit(dep);
        return true;
    }

    // Everything complete before a launch of group `is_mme` with `wait_mask` starts, per the model above.
    std::vector<uint64_t> done_set(bool is_mme, uint32_t wait_mask) const {
        const size_t          n = nodes_.size();
        std::vector<uint64_t> done(n / 64u + 1u, 0ULL);
        for (size_t i = n; i-- > 0u;) {
            if (nodes_[i].launch.is_mme != is_mme) continue;
            merge(done, nodes_[i].done);
            break;
        }
        for (size_t i = 0u; i < n; ++i) {
            const Node& waited = nodes_[i];
            if (waited.slot < 0 || (wait_mask & slot_bit(waited)) == 0u) continue;
            merge(done, waited.done);
            for (size_t j = 0u; j <= i; ++j) {
                if (nodes_[j].launch.is_mme == waited.launch.is_mme) done[j / 64u] |= 1ULL << (j % 64u);
            }
        }
        return done;
    }

    void assign_slot(Node& node, bool signals) noexcept {
        const uint32_t g = node.launch.is_mme ? 1u : 0u;
        if (node.launch.forced_signal_slot >= 0) {
            node.slot = node.launch.forced_signal_slot;
            return;
        }
        if (!signals || pool_[g].empty()) return;
        node.pooled       = true;
        node.signal_index = signals_[g];
        node.slot         = pool_[g][signals_[g] % pool_[g].size()];
        ++signals_[g];
    }

    void track(const Launch& l, int32_t idx) {
        for (uint32_t b = 0u; b < kMaxBuffers; ++b) {
            const uint64_t bit = 1ULL << b;
            if ((l.writes & bit) != 0ULL) {
                last_writer_[b] = idx;
                readers_[b].clear();
            } else if ((l.reads & bit) != 0ULL) {
                readers_[b].push_back(idx);
            }
        }
    }

    std::array<std::vector<uint8_t>, 2>              pool_;
    std::array<uint32_t, 2>                          signals_{0u, 0u};
    std::array<int32_t, kMaxBuffers>                 last_writer_{};
    std::array<std::vector<int32_t>, kMaxBuffers>    readers_{};
    std::vector<Node>                                nodes_;
};

}  // namespace banz::core::chain
