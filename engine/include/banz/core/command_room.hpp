// Core command memory: room for a launch program that may only run from card memory (hbm_shared), for any model and
// card count. When the memory is full the caller's oldest cached launch makes room, one at a time; when nothing is left
// to drop the answer is kNone and the caller takes a path without that program. There is no answer "host memory": the
// copy program of a sum between cards once went there unseen (lane hang20, 12-25).
// Pure control flow over the caller's two functions; the drop has to wait for the card before it frees anything.
#pragma once

#include <cstdint>

namespace banz::core {

enum class CommandRoom : uint8_t { kCard, kNone, kFault };
enum class DropResult : uint8_t { kDropped, kEmpty, kFault };  // kFault: the wait before the free failed

// take_card() -> bool: places the program in card memory. drop_oldest() -> DropResult: frees the oldest cached launch.
// `dropped` counts the launches this call freed.
template <typename TakeCard, typename DropOldest>
CommandRoom take_command_room(TakeCard&& take_card, DropOldest&& drop_oldest, uint32_t& dropped) {
    dropped = 0u;
    while (!take_card()) {
        const DropResult d = drop_oldest();
        if (d == DropResult::kFault) return CommandRoom::kFault;
        if (d == DropResult::kEmpty) return CommandRoom::kNone;
        ++dropped;
    }
    return CommandRoom::kCard;
}

}  // namespace banz::core
