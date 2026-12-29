// SPDX-License-Identifier: Apache-2.0
#include "banz/core/player/launch_rules.hpp"

#include "banz/core/chain/chain_record.hpp"
#include "banz/core/chain/mme_footprint.hpp"

#include <algorithm>
#include <array>

namespace banz::core::player {
namespace {

using Bits = std::vector<uint64_t>;

void join(Bits& to, const Bits& from) {
    if (to.size() < from.size()) to.resize(from.size(), 0u);
    for (size_t i = 0u; i < from.size(); ++i) to[i] |= from[i];
}
void set(Bits& b, size_t i) {
    if (b.size() <= i / 64u) b.resize(i / 64u + 1u, 0u);
    b[i / 64u] |= uint64_t(1u) << (i % 64u);
}
bool has(const Bits& b, size_t i) { return i / 64u < b.size() && (b[i / 64u] >> (i % 64u) & 1u) != 0u; }

bool meet(const std::vector<MemorySpan>& a, const std::vector<MemorySpan>& b) {
    for (const MemorySpan& x : a)
        for (const MemorySpan& y : b)
            if (x.lo < y.hi && y.lo < x.hi) return true;
    return false;
}

constexpr uint32_t kMatrixSlots = ge::ChainSyncConfig::kNumTpcSobs, kSlots = kMatrixSlots + 8u;

}  // namespace

std::string LaunchRules::use_of(const ge::ChainOpSpec& op, Use& use) const {
    use.matrix = op.engine_group == ge::kScalGroupMme;
    if (use.matrix) {
        const auto f = ge::mme_footprint::footprint(*op.mme_tmpl, op.mme_addr_a, op.mme_addr_b, op.mme_addr_c);
        for (const auto& s : f.reads) use.reads.push_back({s.lo, s.hi});
        for (const auto& s : f.writes) use.writes.push_back({s.lo, s.hi});
        use.fresh = use.reads;
        return f.unknown;
    }
    const auto known = writes.find(op.tpc.kernel_text_hbm_va);
    if (known == writes.end()) return "nobody says which tensors its kernel writes";
    for (size_t i = 0u; i < op.tpc.tensors.size(); ++i) {
        MemorySpan s;
        if (!ge::chain_record::tpc_tensor_span(op.tpc.tensors[i], s.lo, s.hi)) return "a tensor does not tell its memory";
        const bool out = (known->second >> i & 1u) != 0u;
        if (out) use.writes.push_back(s);
        else use.fresh.push_back(s);
        use.reads.push_back(s);
    }
    return {};
}

std::string LaunchRules::places(const Use& use) const {
    for (const auto* list : {&use.reads, &use.writes})
        for (const MemorySpan& s : *list)
            if (std::none_of(memory.begin(), memory.end(), [&](const MemorySpan& m) { return s.lo >= m.lo && s.hi <= m.hi; })) return "touches memory outside its buffers";
    return {};
}

std::string LaunchRules::unwritten(const Use& use) const {
    for (const MemorySpan& s : use.fresh) {
        if (std::none_of(scratch.begin(), scratch.end(), [&](const MemorySpan& m) { return s.lo < m.hi && m.lo < s.hi; })) continue;
        const auto after = filled_.upper_bound(s.lo);
        if (after == filled_.begin() || std::prev(after)->second < s.hi) return "reads what no launch has written";
    }
    return {};
}

void LaunchRules::wrote(MemorySpan s) {
    auto it = filled_.upper_bound(s.lo);
    if (it != filled_.begin() && std::prev(it)->second >= s.lo) --it;
    while (it != filled_.end() && it->first <= s.hi) {
        s.lo = std::min(s.lo, it->first), s.hi = std::max(s.hi, it->second);
        it = filled_.erase(it);
    }
    filled_[s.lo] = s.hi;
}

std::string LaunchRules::fault(std::span<const ge::ChainOpSpec> ops) {
    std::vector<Use>         uses(ops.size());
    std::array<Bits, kSlots> ended;  // what has ended once a slot's last signal is there
    for (size_t i = 0u; i < ops.size(); ++i) {
        const ge::ChainOpSpec& op    = ops[i];
        const std::string      where = "launch " + std::to_string(i) + " ";
        if ((op.flags & ge::kChainOpExplicitSobSlots) == 0u) return where + "does not name its waits";
        if (std::string why = use_of(op, uses[i]); !why.empty()) return where + ": " + why;
        for (const std::string& why : {places(uses[i]), unwritten(uses[i])})
            if (!why.empty()) return where + why;
        Bits done;
        for (uint32_t s = 0u; s < kSlots; ++s)
            if ((op.wait_sob_mask >> s & 1u) != 0u) join(done, ended[s]);
        for (size_t j = 0u; j < i; ++j) {
            if (has(done, j) || (uses[i].matrix && uses[j].matrix)) continue;
            if (meet(uses[i].reads, uses[j].writes) || meet(uses[i].writes, uses[j].reads)) return where + "does not wait for launch " + std::to_string(j);
        }
        set(done, i);
        const uint32_t slot = op.signal_sob_slot + (uses[i].matrix ? kMatrixSlots : 0u);
        if (slot >= kSlots) return where + "signals a slot that is not there";
        join(ended[slot], done);
        for (const MemorySpan& s : uses[i].writes) wrote(s);
    }
    return {};
}

}  // namespace banz::core::player
