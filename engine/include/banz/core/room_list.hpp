// Rooms in one card buffer: each room gets its size and the field that will hold its address, in one line. The list
// gives the bytes to allocate; `place` then writes every address. Without it a loader names every room three times (its
// offset, its size, its address) and two loaders of one model drift apart. Header only, no card, no model.
#pragma once

#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <vector>

namespace banz::core {

class RoomList {
  public:
    // Every room starts at a multiple of `step` (a power of two) from the buffer's start. A room smaller than `least`
    // takes that much, so with a `least` even a room of no bytes has a place of its own.
    explicit RoomList(uint64_t step = 256u, uint64_t least = 0u) noexcept : step_(step), least_(least) {}

    // The next free room of `bytes`; its address goes to `va` when the buffer is placed. Returns the room's offset.
    uint64_t add(uint64_t bytes, uint64_t& va) {
        const uint64_t at = take(bytes);
        rooms_.push_back({at, &va});
        return at;
    }
    // Several rooms, one behind the other.
    struct Want {
        uint64_t  bytes;
        uint64_t* va;
    };
    void add_all(std::initializer_list<Want> rooms) {
        for (const Want& w : rooms) add(w.bytes, *w.va);
    }
    // A room without a field of its own: named by its offset.
    uint64_t take(uint64_t bytes) noexcept {
        const uint64_t at = bytes_;
        bytes_ += (std::max(bytes, least_) + step_ - 1u) & ~(step_ - 1u);
        return at;
    }
    // A second name inside a room already taken.
    void name(uint64_t offset, uint64_t& va) { rooms_.push_back({offset, &va}); }

    uint64_t bytes() const noexcept { return bytes_; }

    // The buffer lies at `base`: writes every address.
    void place(uint64_t base) const noexcept {
        for (const Room& r : rooms_) *r.va = base + r.offset;
    }

  private:
    struct Room {
        uint64_t  offset;
        uint64_t* va;
    };
    uint64_t          step_;
    uint64_t          least_;
    uint64_t          bytes_ = 0u;
    std::vector<Room> rooms_;
};

}  // namespace banz::core
