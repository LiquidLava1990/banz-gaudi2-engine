#pragma once
// Whole 2 MiB host blocks a start collects while its weights load, for the buffers the card copies from later. The card
// maps a buffer in 2 MiB pages only when every block of it is whole, one small page puts the whole buffer on 4 KiB
// pages for the life of the process. A Free hint (host_pages.hpp) takes what is free at that moment, on a server full of
// file cache next to nothing. So: BANZ_HOST_PAGES_RESERVE_MIB=<MiB> starts a thread once every card is open, it asks for
// blocks until it has them or kReserveLimitMs is over, map_host_pages moves them under a buffer from its front while
// blocks are left, and the rest goes back when the runner is ready. While it is on, a pinned buffer ends on a whole
// block too (reserve_size), else its tail alone would keep it off 2 MiB card pages. Unset or 0: nothing starts, nothing
// changes.
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string_view>
#include <vector>

namespace banz::core {

constexpr size_t   kReservePiece   = size_t(2) << 20;
constexpr size_t   kReserveMostMiB = 8192u;
constexpr uint32_t kReserveLimitMs = 90000u;

class PageReserve {
public:
    // Whether the piece whose first byte was just written came as one whole block; a test may answer instead.
    using WholeFn = std::function<bool(const void* piece)>;

    explicit PageReserve(WholeFn whole = {});
    ~PageReserve() { drop(); }
    PageReserve(const PageReserve&)            = delete;
    PageReserve& operator=(const PageReserve&) = delete;

    // Asks for blocks until `want` are held, `limit_ms` is over or `stop` is set; returns how many are held.
    size_t collect(size_t want, uint32_t limit_ms, const std::atomic<bool>* stop = nullptr);

    // Moves up to `pieces` held blocks under the private mapping at `at` (on a 2 MiB border), from its front; returns how
    // many.
    size_t give(void* at, size_t pieces);

    size_t held() const;
    size_t drop();  // gives every held block back; returns how many

private:
    WholeFn            whole_;
    mutable std::mutex mu_;
    std::vector<void*> pieces_;
};

// Pieces of a switch text: whole MiB up to kReserveMostMiB, rounded up to pieces; 0 for null, empty, 0 or anything else.
size_t reserve_pieces_from(const char* text);

// Private address room of `bytes` on a 2 MiB border, nothing touched; nullptr when the map fails.
void* map_on_border(size_t bytes);

// The process's reserve: start (by the switch, once), give, and end (stops the thread, gives the rest back, one log line).
void   start_page_reserve();
bool   page_reserve_on();
size_t reserve_size(size_t bytes);  // rounded up to whole blocks while the reserve is on, else `bytes`
size_t give_reserved(void* at, size_t pieces);
void   end_page_reserve();

// One log line for a buffer that wanted `want` blocks and got `given` of them, `hinted` more from the kernel's free ones.
void say_reserve_short(std::string_view what, size_t want, size_t given, size_t hinted);

}  // namespace banz::core
