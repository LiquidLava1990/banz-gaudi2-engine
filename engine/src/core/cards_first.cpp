// banz/core/cards_first: all cards of a start open before any host pool, with room made for a refused one.
#include "banz/core/cards_first.hpp"

#include "banz/core/page_reserve.hpp"

#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace banz::core {
namespace {

constexpr size_t kBlock      = size_t(2) << 20;
constexpr size_t kBorrowSpan = size_t(1) << 30;  // address room of a pass: a block it does not get costs one small page

// One room pass for a refused card, said in one line (never the refusal text itself: a start that goes on is no fault).
void make_room(const CardsFirstPort& port, uint32_t module, uint32_t attempt, uint64_t left_ms) {
    const uint64_t t0  = port.now_ms();
    const size_t   got = port.borrow(kCardRoomBlocks, static_cast<uint32_t>(std::min<uint64_t>(left_ms, kCardRoomStepMs)));
    std::fprintf(stderr, "[CARDS_FIRST] card module %u: no whole 2 MiB host block (try %u); borrowed and gave back %zu in "
                         "%llu ms, trying again\n",
                 module, attempt, got, static_cast<unsigned long long>(port.now_ms() - t0));
}

// One card: tried again after a room pass while the driver lacks a block and `until` is not reached.
int open_with_room(const CardsFirstPort& port, uint32_t module, uint64_t until, std::string* err) {
    for (uint32_t attempt = 1u;; ++attempt) {
        CardOpenTry last;
        const int   fd = port.open(module, last, err);
        if (fd >= 0) return fd;
        if (!card_open_no_block(last)) return -1;
        const uint64_t now = port.now_ms();
        if (now >= until) {
            if (err != nullptr) *err += " after " + std::to_string(attempt) + " tries";
            return -1;
        }
        make_room(port, module, attempt, until - now);
    }
}

}  // namespace

bool cards_first_on() {
    const char* v = std::getenv("BANZ_CORE_OPEN_FIRST");
    return v != nullptr && std::strcmp(v, "1") == 0;
}

uint32_t card_room_wait_ms() { return card_wait_ms_from(std::getenv("BANZ_CARD_ROOM_WAIT_MS"), kCardRoomWaitMsDefault); }

size_t borrow_whole_blocks(size_t want, uint32_t limit_ms) {
#if defined(__linux__)
    void* map = ::mmap(nullptr, kBorrowSpan + kBlock, PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (map == MAP_FAILED) return 0u;
    (void)::madvise(map, kBorrowSpan + kBlock, MADV_HUGEPAGE);
    auto* const        at    = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(map) + kBlock - 1u) & ~(kBlock - 1u));
    const size_t       page  = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
    const CardSteadyMs now;
    const uint64_t     until = now() + limit_ms;
    size_t             got   = 0u;
    for (size_t off = 0u; off < kBorrowSpan && got < want && now() < until; off += kBlock) {
        static_cast<volatile uint8_t*>(at)[off] = 1u;
        unsigned char next = 0u;  // the page after the touched one is there only when the whole block came
        if (::mincore(at + off + page, page, &next) == 0 && (next & 1u) != 0u) ++got;
    }
    ::munmap(map, kBorrowSpan + kBlock);
    return got;
#else
    (void)want;
    (void)limit_ms;
    return 0u;
#endif
}

bool open_cards_first(const CardsFirstPort& port, std::span<const uint32_t> modules, uint32_t wait_ms,
                      std::vector<int>& fds, std::string* err) {
    fds.clear();
    const uint64_t t0 = port.now_ms();
    for (const uint32_t module : modules) {
        const int fd = open_with_room(port, module, t0 + wait_ms, err);
        if (fd < 0) {
            for (const int open : fds) port.close(open);
            fds.clear();
            return false;
        }
        fds.push_back(fd);
    }
    std::fprintf(stderr, "[CARDS_FIRST] %zu cards open before any host pool in %llu ms (BANZ_CORE_OPEN_FIRST=1)\n",
                 fds.size(), static_cast<unsigned long long>(port.now_ms() - t0));
    start_page_reserve();
    return true;
}

}  // namespace banz::core
