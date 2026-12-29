// SPDX-License-Identifier: Apache-2.0
// The early commit of a drafter that keeps rings of its own: when one chat settled, the commit launch its next draft's
// flush would make goes to the cards at once, beside the server's turn. The host's books still move only in the flush:
// a launch the early path sent (same rows, same tap bytes) is left out there, any other is made as ever. Header only.
#pragma once

#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

namespace banz::core::drafts {

// The two cuts of the gap between a verify and the next draft, as bits of one setting (0: off, today's order):
//   kEarlyCommit      when one slot settles, the commit launch its next draft's flush would make is sent at once;
//   kCardTapCollapse  rank 0 collapses the verify's hidden taps on the card before the read at every row count, not only
//                     from kLiveTapCollapseRows up: a quarter of the bytes over PCIe, the same bits.
inline constexpr uint32_t kEarlyCommit         = 1u;
inline constexpr uint32_t kCardTapCollapse     = 2u;
inline constexpr uint32_t kGapBits             = kEarlyCommit | kCardTapCollapse;
inline constexpr uint32_t kLiveTapCollapseRows = 8u;

// The fewest launch rows whose verify taps rank 0 collapses on the card before the read.
inline constexpr uint32_t tap_collapse_min_rows(uint32_t gap_bits) noexcept {
    return (gap_bits & kCardTapCollapse) != 0u ? 1u : kLiveTapCollapseRows;
}

// One settled verify of a slot: `kept` rows kept from the anchor's position `p`.
struct SettledRows {
    uint32_t slot = 0u;
    int32_t  p    = 0;
    uint32_t kept = 0u;
};

// The (slot, end) pairs an early commit flushes: each slot's rows up to its next anchor (p + kept), the end the next
// draft's flush uses. A slot is left alone when it kept nothing or has no position, and left to live when its next
// draft block (end .. end + draft_rows - 1) would pass the KV room: that draft never runs, so live never commits.
inline std::vector<std::pair<uint32_t, int32_t>> early_commit_ends(const std::vector<SettledRows>& settled,
                                                                  uint64_t positions, uint32_t draft_rows) {
    std::vector<std::pair<uint32_t, int32_t>> ends;
    ends.reserve(settled.size());
    for (const SettledRows& s : settled) {
        if (s.kept == 0u || s.p < 0) continue;
        const int64_t end = int64_t(s.p) + int64_t(s.kept);
        if (end > int64_t(std::numeric_limits<int32_t>::max())) continue;
        if (uint64_t(end) + draft_rows > positions) continue;
        ends.emplace_back(s.slot, static_cast<int32_t>(end));
    }
    return ends;
}

// The one commit launch the early path sent: tap rows [first, first + n) of a slot; n == 0 is none.
struct EarlyRun {
    uint32_t slot  = 0u;
    int32_t  first = 0;
    uint32_t n     = 0u;
};

// True when the early path already sent the launch a flush is about to make: the same slot rows [first, first + n),
// and `taps` (an MtpTapLog) still holds the bytes it sent (`sent`, n rows of taps.width()). The launch is then made:
// same rows, same bytes, same plan, and nothing writes a slot's committed rows between a settle and its next flush.
template <typename Taps>
bool early_launch_hit(const EarlyRun& early, uint32_t slot, int32_t first, uint32_t n, const Taps& taps,
                      const std::vector<uint16_t>& sent) {
    if (early.n == 0u || early.slot != slot || early.first != first || early.n != n) return false;
    const size_t width = taps.width();
    if (width == 0u || sent.size() != size_t(n) * width) return false;
    for (uint32_t j = 0u; j < n; ++j) {
        const uint16_t* row = taps.row(first + int32_t(j));
        if (row == nullptr || std::memcmp(row, sent.data() + size_t(j) * width, width * sizeof(uint16_t)) != 0) {
            return false;
        }
    }
    return true;
}

}  // namespace banz::core::drafts
