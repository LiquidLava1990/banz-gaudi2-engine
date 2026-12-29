// Drafter walk width (walk_width.hpp): the spec's number, the lever over it, the bounds.
#include "banz/core/drafts/walk_width.hpp"

#include <algorithm>
#include <cstdlib>

namespace banz::core::drafts {
namespace {

bool fail(std::string* err, std::string text) {
    if (err != nullptr) *err = std::move(text);
    return false;
}

bool parse_whole(const char* text, uint64_t& out) {
    if (text == nullptr || text[0] < '0' || text[0] > '9') return false;
    char*                    end = nullptr;
    const unsigned long long v   = std::strtoull(text, &end, 10);
    if (end == nullptr || *end != '\0') return false;
    out = v;
    return true;
}

}  // namespace

bool resolve_walk_width(uint32_t spec_width, uint32_t vocab, const char* lever_text, WalkWidth& out,
                        std::string* err) {
    out             = WalkWidth{};
    const uint32_t top = vocab == 0u ? kWalkWidthMax : std::min(kWalkWidthMax, vocab);
    uint64_t       width = spec_width == 0u ? kWalkWidthDefault : spec_width;
    const bool     lever = lever_text != nullptr && lever_text[0] != '\0';
    if (lever && !parse_whole(lever_text, width)) {
        return fail(err, std::string(kWalkWidthLever) + "=" + lever_text + " is not a whole number of candidates");
    }
    if (width == 0u || width > top) {
        return fail(err, std::string(lever ? kWalkWidthLever : "spec draft_walk_width") + " " + std::to_string(width) +
                             " is outside 1 to " + std::to_string(top) + " (the vocabulary or " +
                             std::to_string(kWalkWidthMax) + ")");
    }
    out.width      = static_cast<uint32_t>(width);
    out.from_lever = lever;
    return true;
}

bool walk_width_from_env(uint32_t spec_width, uint32_t vocab, WalkWidth& out, std::string* err) {
    return resolve_walk_width(spec_width, vocab, std::getenv(kWalkWidthLever), out, err);
}

std::string walk_width_line(const WalkWidth& w) {
    return "draft walk width " + std::to_string(w.width) + (w.from_lever ? " (lever)" : " (spec)");
}

}  // namespace banz::core::drafts
