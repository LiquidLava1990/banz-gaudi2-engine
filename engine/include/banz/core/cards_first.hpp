#pragma once
// Every card open before any host pool (any model, any layout; switch BANZ_CORE_OPEN_FIRST, off by default).
// The driver takes ONE whole 2 MiB host block a card open and refuses with ENOMEM when no node has one. Opened rank by
// rank, the first card's host pool (1 GiB, on huge pages) can take the blocks the next card's open needs. With the
// switch on, the thread that starts the ranks opens all cards first, before a rank thread exists; each rank's own open
// then takes the descriptor that waits for it. A card refused for want of a block keeps the others open: this process
// borrows huge pages and gives them back (the kernel joins pages for it), then tries that card again, up to
// BANZ_CARD_ROOM_WAIT_MS. Any other errno ends the start at once with every card closed.
#include "banz/core/card_idle.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <vector>

namespace banz::core {

inline constexpr uint32_t kCardRoomWaitMsDefault = 60000u;           // BANZ_CARD_ROOM_WAIT_MS unset
inline constexpr size_t   kCardRoomBlocks        = 16u;     // a pass ends with this many whole blocks received
inline constexpr uint32_t kCardRoomStepMs        = 1000u;   // or here (a full node, measured: 8 to 14 blocks a second)

// Exactly "1" in BANZ_CORE_OPEN_FIRST.
bool cards_first_on();

// BANZ_CARD_ROOM_WAIT_MS: how long a start makes room for refused cards, all cards together (at most 600000; 0: one
// try). A bad value keeps the default.
uint32_t card_room_wait_ms();

// Borrows up to `want` whole blocks as huge pages of this process for about `limit_ms`, gives all back and returns how
// many it really received. (A node's free count is no measure: it holds blocks a plain request never gets.)
size_t borrow_whole_blocks(size_t want, uint32_t limit_ms);

// What the opening of all cards asks of the driver and the host.
struct CardsFirstPort {
    std::function<int(uint32_t module, CardOpenTry& last, std::string* err)> open;  // descriptor or -1, the last try
    std::function<void(int fd)>                                              close;
    std::function<size_t(size_t want, uint32_t limit_ms)>                    borrow = borrow_whole_blocks;
    std::function<uint64_t()>                                                now_ms = CardSteadyMs{};
};

// Opens `modules` in order into `fds` (one a module). False with `err` and every card closed again.
bool open_cards_first(const CardsFirstPort& port, std::span<const uint32_t> modules, uint32_t wait_ms,
                      std::vector<int>& fds, std::string* err);

}  // namespace banz::core
