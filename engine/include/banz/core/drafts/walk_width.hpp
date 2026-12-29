// Drafter walk width (common core): how many candidates of each draft row the drafter's walk scores. The walk picks
// each guess from the best `width` unary scores of its row plus the pair term after the previous guess; a candidate
// outside them is never scored. Wider keeps more words at no change of the answer: the verify decides every token.
// The model spec gives the width (decode_loop.speculation.draft_walk_width; 0 or absent: 64, the width before this
// module, so an unchanged spec keeps today's picks byte for byte). The lever BANZ_DRAFT_WALK_WIDTH overrides the spec
// for a trial. Bounds: 1 to min(kWalkWidthMax, vocab); anything else is refused with the reason, never clamped.
#pragma once

#include <cstdint>
#include <string>

namespace banz::core::drafts {

inline constexpr uint32_t    kWalkWidthDefault = 64u;
inline constexpr uint32_t    kWalkWidthMax     = 8192u;
inline constexpr const char* kWalkWidthLever   = "BANZ_DRAFT_WALK_WIDTH";

struct WalkWidth {
    uint32_t width      = kWalkWidthDefault;
    bool     from_lever = false;  // the lever set it; false: the spec (or the default when the spec has none)
};

// `spec_width` the spec's number (0: the default), `vocab` the model's vocabulary, `lever_text` the lever's text
// (nullptr or empty: not set). False with `err` on a width out of bounds or a lever that is not a whole number.
bool resolve_walk_width(uint32_t spec_width, uint32_t vocab, const char* lever_text, WalkWidth& out, std::string* err);

// The same with the lever read from the environment.
bool walk_width_from_env(uint32_t spec_width, uint32_t vocab, WalkWidth& out, std::string* err);

// One boot line: "draft walk width 1024 (lever)" or "draft walk width 64 (spec)".
std::string walk_width_line(const WalkWidth& w);

}  // namespace banz::core::drafts
