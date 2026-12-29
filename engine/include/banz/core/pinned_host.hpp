#pragma once
// One buffer of host memory a card copies from or into: private pages (host_pages.hpp), mapped on the card. All or
// nothing: a buffer the card refuses is given back at once, so `host` is set only while the card can reach it.
#include "banz/core/host_pages.hpp"
#include "banz/core/page_reserve.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

#if defined(__linux__)
#include <sys/mman.h>
#endif

namespace banz::core {

struct PinnedHost {
    void*    host   = nullptr;
    uint64_t dev_va = 0ULL;  // The card's address of `host`
    size_t   bytes  = 0u;

    bool     ready() const noexcept { return host != nullptr && dev_va != 0ULL && bytes > 0u; }
    uint8_t* at(size_t offset) const noexcept { return static_cast<uint8_t*>(host) + offset; }

    // `size` bytes set to `fill`, up to a whole block more while the page reserve is on (the card takes 2 MiB pages only
    // for a buffer whole to its end); `what` names it in the log. False with the reason in `err`; the buffer is then as
    // before the call.
    template <class Card>
    bool open(Card& card, size_t size, uint8_t fill, HugeHint hint, std::string& err,
              std::string_view what = "a pinned buffer") {
#if defined(__linux__)
        if (hint == HugeHint::Free) size = reserve_size(size);
        void* p = map_host_pages(size, fill, hint, what);
        if (p == nullptr) return (err = "no host memory", false);
        std::string    why;
        const uint64_t va = card.map_host(p, size, &why);
        if (va == 0ULL) {
            ::munmap(p, size);
            return (err = "map_host failed: " + why, false);
        }
        host   = p;
        dev_va = va;
        bytes  = size;
        return true;
#else
        (void)card, (void)size, (void)fill, (void)hint, (void)what;
        return (err = "needs a Linux host", false);
#endif
    }

    // Takes the card's mapping back; the host memory stays (release).
    template <class Card>
    void unmap(Card& card) noexcept {
        if (dev_va != 0ULL && card.is_open()) card.unmap_host(dev_va);
        dev_va = 0ULL;
    }

    // Gives the host memory back.
    void release() noexcept {
#if defined(__linux__)
        if (host != nullptr && bytes > 0u) ::munmap(host, bytes);
#endif
        host  = nullptr;
        bytes = 0u;
    }

    template <class Card>
    void close(Card& card) noexcept {
        unmap(card);
        release();
    }
};

}  // namespace banz::core
