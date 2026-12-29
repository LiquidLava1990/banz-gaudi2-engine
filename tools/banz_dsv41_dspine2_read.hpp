// SPDX-License-Identifier: Apache-2.0
#pragma once
// Include after port_core.hpp. Resolve only committed data, under the crew's slot lease.
namespace banz::dsv41::dspine2 {
struct CommittedInputs {
    Bytes embed, head, global20, pages, final_hidden;
    std::array<Bytes, 4> taps;     // 21, 37, 38, 39
    std::array<Bytes, 3> windows;
    std::array<Bytes, 2> indices;  // 36, 32
    Bytes limits, phase, history;
};

template<class Rank>
bool linear_verify_room(const Rank& rank, uint32_t max_depth, std::string& err) {
    if (max_depth < 8u) return detail::fail(err, "DSpine2 needs max_verify_depth >= 8");
    if (rank.piece < 9u || rank.max_bucket < 9u || rank.views.kv.empty() || rank.views.tails.empty())
        return detail::fail(err, "DSpine2 requires a nine-row launch and live KV/tail rings");
    for (const auto& kv : rank.views.kv)
        if (kv.window == 0 || kv.ring < kv.window || kv.ring - kv.window < 8u)
            return detail::fail(err, "DSpine2 ring_room below nine");
    for (const auto& t : rank.views.tails)
        if (t.ratio == 0 || t.ring < t.ratio || t.ring - t.ratio < 8u)
            return detail::fail(err, "DSpine2 tail_room below nine");
    return true;
}

template<class Rank>
bool resolve_linear(const Rank& rank, std::span<const sp::Chat> chats, sp::TargetViews& out,
                    std::shared_ptr<void>& lease, std::string& err) {
    CommittedInputs v{};
    if (!dspine2_committed_inputs(rank, chats, v, lease, err)) return false;
    const sp::TargetViews pending{v.embed, v.head, v.global20, v.pages, v.final_hidden,
                                  v.taps, v.windows, v.indices, v.limits, v.phase, v.history};
    if (!pending.complete()) return detail::fail(err, "incomplete DSpine2 committed views");
    out = pending;
    return true;
}
} // namespace banz::dsv41::dspine2
