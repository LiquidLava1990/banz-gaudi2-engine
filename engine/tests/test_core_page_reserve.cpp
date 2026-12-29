// Host checks of banz/core/page_reserve.hpp: the switch text, what is kept and what is not, all or none, the limit, and
// that map_host_pages takes a whole buffer from the process's reserve while no block is free, and nothing when it is off.
#include "banz/core/host_pages.hpp"
#include "banz/core/page_reserve.hpp"
#include "banz/core/pinned_host.hpp"

#include <sys/mman.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>

namespace {

namespace bc = banz::core;

int g_failed = 0;

void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_failed;
}

constexpr size_t kPiece = bc::kReservePiece;

void* map_plain(size_t bytes) {
    void* p = ::mmap(nullptr, bytes + kPiece, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    return reinterpret_cast<void*>((reinterpret_cast<uintptr_t>(p) + kPiece - 1u) & ~(kPiece - 1u));
}

void check_switch() {
    check(bc::reserve_pieces_from(nullptr) == 0u && bc::reserve_pieces_from("") == 0u, "unset and empty: none");
    check(bc::reserve_pieces_from("0") == 0u, "0: none");
    check(bc::reserve_pieces_from("1536") == 768u, "1536 MiB: 768 pieces");
    check(bc::reserve_pieces_from("3") == 2u, "rounded up to whole pieces");
    check(bc::reserve_pieces_from("8193") == 0u && bc::reserve_pieces_from("12x") == 0u &&
              bc::reserve_pieces_from("-4") == 0u, "too much, a tail or a sign: none");
}

void check_collect_and_give() {
    int             asked = 0;
    bc::PageReserve r([&](const void*) { return ++asked % 2 == 0; });  // every second try comes whole
    check(r.collect(4u, 5000u) == 4u && asked == 8, "keeps the whole ones, tries on for the others");
    auto* at = static_cast<uint8_t*>(map_plain(3u * kPiece));
    check(!r.give(at + 4096, 1u) && r.held() == 4u, "off the 2 MiB border: none given");
    check(size_t(r.give(at, 3u)) == 3u && r.held() == 1u, "a buffer it can fill gets all of it");
    at[0] = at[3u * kPiece - 1u] = 7u;
    check(at[0] == 7u && at[3u * kPiece - 1u] == 7u, "the buffer is writable to its end");
    check(::munmap(at, 3u * kPiece) == 0, "one munmap gives it back");
    auto* more = static_cast<uint8_t*>(map_plain(2u * kPiece));
    check(size_t(r.give(more, 2u)) == 1u && r.held() == 0u, "more than it holds: what is left, from the front");
    more[0] = more[2u * kPiece - 1u] = 7u;
    check(more[0] == 7u && more[2u * kPiece - 1u] == 7u, "a buffer given in part is writable to its end");
    ::munmap(more, 2u * kPiece);
    check(r.collect(1u, 5000u) == 1u && r.drop() == 1u && r.held() == 0u, "the rest goes back");
}

void check_limits() {
    bc::PageReserve   none([](const void*) { return false; });
    const auto        t0 = std::chrono::steady_clock::now();
    check(none.collect(4u, 50u) == 0u, "no block comes: none held");
    check(std::chrono::steady_clock::now() - t0 < std::chrono::seconds(5), "and the limit ends it");
    std::atomic<bool> stop{true};
    bc::PageReserve   stopped([](const void*) { return true; });
    check(stopped.collect(4u, 5000u, &stop) == 0u, "a set stop ends it");
}

// The process's own reserve; `on` decides whether a buffer is backed while the node has no free block.
void check_buffer(bool on) {
    bc::set_host_pages_probe({[] { return std::string("Node 0, zone   Normal 0 0 0 0 0 0 0 0 0 0 0\n"); }, [] { return 0; }});
    bc::reset_host_pages_ledger();
    on ? ::setenv("BANZ_HOST_PAGES_RESERVE_MIB", "8", 1) : ::unsetenv("BANZ_HOST_PAGES_RESERVE_MIB");
    bc::start_page_reserve();
    if (on) std::this_thread::sleep_for(std::chrono::seconds(2));
    void* p = bc::map_host_pages(2u * kPiece, 0xFFu, bc::HugeHint::Free);
    const auto* c = static_cast<const uint8_t*>(p);
    check(p != nullptr && c[0] == 0xFFu && c[2u * kPiece - 1u] == 0xFFu, "mapped and filled");
    const bool backed = bc::host_pages_ledger().hinted_bytes == 2u * kPiece;
    check(backed == on, on ? "no block free, reserve on: the whole buffer on whole blocks" : "off: no block, as today");
    check((bc::host_pages_line().find("reserve") != std::string::npos) == on, "the start line names it only when on");
    ::munmap(p, 2u * kPiece);
    bc::end_page_reserve();
    check(!bc::give_reserved(p, 1u), "after the end nothing is given");
    bc::set_host_pages_probe({});
}

struct FakeCard {
    size_t   mapped = 0u;
    uint64_t map_host(void*, uint64_t size, std::string*) { return mapped = size, 0x1000ULL; }
    bool     is_open() const noexcept { return true; }
    void     unmap_host(uint64_t) noexcept {}
};

// Launch tables end on a small page border, not on a 2 MiB one. With no block free on the node every one of them, the
// smallest too, must lie on the reserve to its end: one small page puts the whole buffer on small card pages.
void check_tables(bool on) {
    bc::set_host_pages_probe({[] { return std::string("Node 0, zone   Normal 0 0 0 0 0 0 0 0 0 0 0\n"); }, [] { return 0; }});
    bc::reset_host_pages_ledger();
    on ? ::setenv("BANZ_HOST_PAGES_RESERVE_MIB", "12", 1) : ::unsetenv("BANZ_HOST_PAGES_RESERVE_MIB");
    bc::start_page_reserve();
    if (on) std::this_thread::sleep_for(std::chrono::seconds(2));
    const size_t sizes[] = {96u * 4096u, kPiece + 4096u, 3u * kPiece - 8192u};  // 1, 2 and 3 blocks
    size_t       want = 0u, card_bytes = 0u;
    for (const size_t size : sizes) {
        FakeCard       card;
        bc::PinnedHost b;
        std::string    err;
        check(b.open(card, size, 0xFFu, bc::HugeHint::Free, err) && *b.at(size - 1u) == 0xFFu, "a table is mapped and filled");
        want += on ? (size + kPiece - 1u) / kPiece * kPiece : size;
        card_bytes += card.mapped;
        check(b.bytes == card.mapped, "the card maps what the buffer holds");
        b.close(card);
    }
    const bc::HostPagesLedger l = bc::host_pages_ledger();
    check(card_bytes == want, on ? "reserve on: whole blocks to the end of each table" : "off: the sizes of today");
    check(l.reserved_bytes == (on ? want : 0u) && l.hinted_bytes == l.reserved_bytes,
          on ? "no block free: every table from the reserve" : "off: nothing from a reserve");
    bc::end_page_reserve();
    bc::set_host_pages_probe({});
}

}  // namespace

int main() {
    check_switch();
    check_collect_and_give();
    check_limits();
    check_buffer(false);
    check_buffer(true);
    check_tables(false);
    check_tables(true);
    std::printf("%s: %d failed\n", g_failed == 0 ? "PASS" : "FAIL", g_failed);
    return g_failed == 0 ? 0 : 1;
}
