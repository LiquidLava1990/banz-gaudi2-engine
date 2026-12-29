// Parts both forms of the wide drafter walk share (wide_walk.cpp, fast_walk.cpp): the score of one visited candidate,
// the top 2 rule, the bound cut, the pair row prefetch; and the plain forms behind top_select and lazy_pick.
#pragma once

#include "banz/core/drafts/wide_walk.hpp"

#include <cmath>
#include <cstdint>
#include <vector>

namespace banz::core::drafts {

uint32_t plain_select(const float* row, uint32_t n, uint32_t k, bool reject_inf, TopCand* out,
                      std::vector<TopCand>& scratch);
Pick     plain_pick(const banz::spec::PairTables& t, const PairMax& pm, DotFn dot, std::vector<TopCand>& work,
                    std::vector<Segment>& segs, uint32_t width, uint32_t head, int32_t prev);

inline void ask_pair_row(const banz::spec::PairTables& t, int32_t id, const HalfRows* half = nullptr) noexcept {
    if (!t.has(id)) return;
#if defined(__GNUC__) || defined(__clang__)
    const char*  row   = half != nullptr ? reinterpret_cast<const char*>(half->row(id))
                                         : reinterpret_cast<const char*>(t.succ + size_t(id) * t.rank);
    const size_t bytes = size_t(t.rank) * (half != nullptr ? sizeof(uint16_t) : sizeof(float));
    for (size_t off = 0u; off < bytes; off += 64u) __builtin_prefetch(row + off, 0, 1);
#endif
}

// One walk step's candidates scored in visit order.
class StepScore {
public:
    StepScore(const banz::spec::PairTables& t, const PairMax& pm, DotFn dot, uint32_t head, int32_t prev,
              const HalfRows* half = nullptr)
        : t_(t), dot_(dot), half_(half), pred_(t.has(prev) ? t.pred + size_t(prev) * t.rank : nullptr), cut_(pm.ready()),
          bound_(pred_ != nullptr ? pm.bound(prev) : 0.0f), head_(head), scored_(scores()) {
        scored_.clear();
    }

    // False when `c`, and so every later one, can not reach the second best: the step is over.
    bool visit(const TopCand& c) {
        if (out_.visited >= head_ && cut_ && out_.id2 >= 0 && c.val + bound_ < out_.z2) return false;
        out_.visited += 1u;
        if (!t_.has(c.id)) return true;
        const float z = c.val + (pred_ != nullptr ? pair(c.id) : 0.0f);
        if (!std::isfinite(z)) return true;
        add(c.id, z);
        scored_.push_back(z);
        return true;
    }

    uint32_t visited() const noexcept { return out_.visited; }

    Pick finish() {
        for (const float z : scored_) out_.denom += std::exp(double(z) - double(out_.z1));
        out_.scored = uint32_t(scored_.size());
        return out_;
    }

private:
    float pair(int32_t id) const noexcept {
        return half_ != nullptr ? half_->pair(pred_, id) : dot_(pred_, t_.succ + size_t(id) * t_.rank, t_.rank);
    }

    static std::vector<float>& scores() {
        thread_local std::vector<float> s;
        return s;
    }

    void add(int32_t cid, float z) noexcept {  // the plain walk's top 2 rule (value desc, lower id on ties)
        Pick& o = out_;
        if (o.id1 < 0 || z > o.z1 || (z == o.z1 && cid < o.id1)) {
            if (o.id1 >= 0 && cid != o.id1) o.id2 = o.id1, o.z2 = o.z1;
            o.id1 = cid, o.z1 = z;
        } else if (cid != o.id1 && (o.id2 < 0 || z > o.z2 || (z == o.z2 && cid < o.id2))) {
            o.id2 = cid, o.z2 = z;
        }
    }

    const banz::spec::PairTables& t_;
    const DotFn                   dot_;
    const HalfRows* const         half_;
    const float*                  pred_;
    const bool                    cut_;
    const float                   bound_;
    const uint32_t                head_;
    std::vector<float>&           scored_;
    Pick                          out_{};
};

}  // namespace banz::core::drafts
