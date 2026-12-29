// Core launch room: a launch a cache keeps when card and host command memory are both full, for any model and card
// count. The cache's oldest kept plans make room, one at a time (command_room.hpp), until the launch fits. When nothing
// is left to drop, the running step is refused with its reason and asks no more; the next step starts over with an empty
// cache. A refusal therefore ends one step, never the start: a runner that kept the word "full" for good refused every
// later step (cq36, 12-26). Only a lack of room drops plans; any other fault is passed on.
#pragma once

#include "banz/core/command_room.hpp"

#include <bit>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>

namespace banz::core {

// The words the card's allocations fail with.
inline bool lacks_command_room(std::string_view err) noexcept { return err.find("scal_allocate_buffer(") != std::string_view::npos; }

// One rank's use, on that rank's thread.
class LaunchRoom {
public:
    // prepare(std::string* err) -> bool builds and places the launch. drop_oldest() -> DropResult frees the oldest kept
    // plan that nothing runs or builds.
    template <typename Prepare, typename DropOldest>
    bool place(Prepare&& prepare, DropOldest&& drop_oldest) {
        if (start_over_) return false;
        std::string       err;
        uint32_t          dropped = 0u;
        const CommandRoom got     = take_command_room(
            [&] { return err.clear(), prepare(&err); },
            [&] { return lacks_command_room(err) ? drop_oldest() : DropResult::kFault; }, dropped);
        dropped_ += dropped;
        if (got == CommandRoom::kCard) return true;
        start_over_ = got == CommandRoom::kNone;
        why_        = std::move(err);
        return false;
    }

    // At the start of a step: true once after a refusal for room, then the caller frees every launch it keeps.
    bool start_over() noexcept {
        why_.clear();
        return std::exchange(start_over_, false);
    }

    const std::string& why() const noexcept { return why_; }  // of the last refusal, until the next step
    uint64_t           dropped() const noexcept { return dropped_; }
    // Whether a count passed 1, 2, 4, ... on its way from `before` to `now`: when a log line is due.
    static constexpr bool at_doubling(uint64_t before, uint64_t now) noexcept { return std::bit_width(now) > std::bit_width(before); }

private:
    bool        start_over_ = false;
    uint64_t    dropped_    = 0u;
    std::string why_;
};

}  // namespace banz::core
