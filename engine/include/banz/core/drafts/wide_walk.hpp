// Wide drafter walk (common core): what makes a walk over many candidates a draft row cheap and still exact.
//   top_select    the top k of one logits row (value desc, lower id on ties; NaN never, infinities left out when asked)
//                 by block maxima, the k-th block maximum as a floor, one vector filter pass and the k-th value; left
//                 as a max heap (the best at the front). Exact, and about flat in k where the sorted heap scan grows
//                 with k (lane walkwide bench: 1.8 ms for 5 rows at 1,024).
//   select_merged the best k of a merged candidate list, the best `head` of them first and sorted (the rest in no
//                 order): the set the sorted merge keeps, at a linear cost (sampled drafts, the tree).
//   PairMax       for every token p the largest pair term after it over the whole vocabulary, max over c of
//                 pred[p] . succ[c], plus a rounding margin, worked out once on threads from the pair tables.
//   lazy_pick     one greedy walk step over the ranks' heaps visited in global unary order, at most `width` of them:
//                 the first `head` are scored as the plain walk scores them; after them the visit stops at the first
//                 candidate whose unary plus PairMax(prev) can not reach the second best (every later one is lower).
//                 Candidates are taken 8 at a time so their pair rows load together (the rows are cold in memory).
//                 The best and second best equal scoring the whole top `width` (same score function, ties to the
//                 lower id); p1 counts the scored candidates only.
#pragma once

#include "banz/core/drafts/half_rows.hpp"
#include "banz/core/drafts/spec_verify.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace banz::core::drafts {

struct TopCand {
    float   val = 0.0f;
    int32_t id  = -1;
};

// The heap order of every wide row: `worse(a, b)` when a ranks below b (lower value, or the higher id on a tie).
inline bool worse(const TopCand& a, const TopCand& b) noexcept {
    return a.val < b.val || (a.val == b.val && a.id > b.id);
}

// Writes the top `k` of row[0..n) into out[0..returned) as a max heap by `worse`, ids local to the row; `scratch` is
// reused between calls.
uint32_t top_select(const float* row, uint32_t n, uint32_t k, bool reject_inf, TopCand* out,
                    std::vector<TopCand>& scratch);

// Keeps the best min(k, size) of `merged` (value desc, lower id on ties) in its front, the best `head` first and in
// order; returns how many are kept (`merged` is cut to them). Any candidate type with `val` and `id`.
template <typename CandT>
uint32_t select_merged(std::vector<CandT>& merged, uint32_t k, uint32_t head) {
    const auto better = [](const CandT& a, const CandT& b) noexcept {
        return a.val > b.val || (a.val == b.val && a.id < b.id);
    };
    const size_t keep = std::min<size_t>(k, merged.size());
    if (merged.size() > keep) std::nth_element(merged.begin(), merged.begin() + std::ptrdiff_t(keep), merged.end(), better);
    merged.resize(keep);
    const size_t h = std::min<size_t>(head, keep);
    std::partial_sort(merged.begin(), merged.begin() + std::ptrdiff_t(h), merged.end(), better);
    return static_cast<uint32_t>(keep);
}

class PairMax {
public:
    // Blocking: every token's bound on `threads` threads (0: the CPUs this process may use, at most 32). False when
    // the tables are not ready.
    bool build(const banz::spec::PairTables& t, unsigned threads);
    bool  ready() const noexcept { return !bound_.empty(); }
    // The bound after `prev`; 0 for a token outside the tables (the walk adds no pair term there).
    float bound(int32_t prev) const noexcept {
        return prev >= 0 && size_t(prev) < bound_.size() ? bound_[size_t(prev)] : 0.0f;
    }
    double build_ms() const noexcept { return build_ms_; }
    // The word rows in BF16 for walks that score with `dot` (half_rows.hpp); false when refused.
    bool            build_half(const banz::spec::PairTables& t, DotFn dot) { return (half_ = HalfRows::make(t, dot)) != nullptr; }
    const HalfRows* half_rows(DotFn dot) const noexcept { return half_ != nullptr && half_->dot() == dot ? half_.get() : nullptr; }

private:
    std::vector<float> bound_;
    double             build_ms_ = 0.0;
    std::shared_ptr<const HalfRows> half_;
};

struct Pick {
    int32_t  id1     = -1;
    int32_t  id2     = -1;
    float    z1      = 0.0f;
    float    z2      = 0.0f;
    double   denom   = 0.0;  // sum of exp(z - z1) over the scored candidates
    uint32_t visited = 0u;
    uint32_t scored  = 0u;
};

// One rank's max heap (by `worse`, global ids) inside the work list of lazy_pick.
struct Segment {
    uint32_t begin = 0u;
    uint32_t size  = 0u;
};

// `work` holds every rank's heap of one row, `segs` where; both are used up. `pm` may be unready (then the visit
// runs to `width`). `dot` the walk's own dot product, so scores equal the plain walk's bit for bit.
Pick lazy_pick(const banz::spec::PairTables& t, const PairMax& pm, DotFn dot, std::vector<TopCand>& work,
               std::vector<Segment>& segs, uint32_t width, uint32_t head, int32_t prev);

}  // namespace banz::core::drafts
