// Fast form of the wide drafter walk (wide_walk.hpp) with the same bytes: the cards stand still while the host selects
// and walks, so its time is step time. Switch BANZ_CORE_WALK_FAST=1 (off by default): top_select and lazy_pick then
// run these forms.
//   fast_select   top_select with maxima over strided blocks (no horizontal max a block), the k-th values by a vector
//                 partition instead of nth_element and one vector filter pass; the same candidates in id order, no
//                 heap (fast_pick orders them itself).
//   fast_pick     lazy_pick with the row's best `width` cut out by the k-th value and put in order by one radix sort
//                 instead of a heap pop a candidate, the pair rows asked for further ahead and read in BF16 where
//                 `pm` holds them; the same Pick, bit for bit (visit order, bound cut, scores, denominator).
// Without AVX-512 both run the plain forms.
#pragma once

#include "banz/core/drafts/wide_walk.hpp"

#include <cstdint>
#include <vector>

namespace banz::core::drafts {

inline constexpr const char* kFastWalkEnv = "BANZ_CORE_WALK_FAST";

// On at "1" only.
bool parse_fast_walk(const char* text) noexcept;
// The switch, read once a process, or this block's side when the two forms take turns (BANZ_CORE_AB).
bool fast_walk_on() noexcept;
// Whether some walk of this start may take the fast form: what the start prepares.
bool fast_walk_any_on() noexcept;
// This CPU runs the vector forms.
bool fast_walk_usable() noexcept;

uint32_t fast_select(const float* row, uint32_t n, uint32_t k, bool reject_inf, TopCand* out,
                     std::vector<TopCand>& scratch);

Pick fast_pick(const banz::spec::PairTables& t, const PairMax& pm, DotFn dot, std::vector<TopCand>& work,
               std::vector<Segment>& segs, uint32_t width, uint32_t head, int32_t prev);

}  // namespace banz::core::drafts
