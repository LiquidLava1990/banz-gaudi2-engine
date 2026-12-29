// banz/core/page_reserve: whole 2 MiB host blocks collected while the weights load (page_reserve.hpp).
#include "banz/core/page_reserve.hpp"

#include "banz/core/host_pages.hpp"

#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string_view>
#include <thread>
#include <utility>

namespace banz::core {
namespace {

using Clock = std::chrono::steady_clock;

#if defined(__linux__)
constexpr size_t kTrySpan = size_t(64) << 20;  // address room of one round; a try that fails costs no memory

uintptr_t next_border(uintptr_t at) noexcept { return (at + kReservePiece - 1u) & ~(kReservePiece - 1u); }

// The last small page is there though only the first byte was written: the whole block came at once.
bool came_whole(const void* piece) {
    const size_t  page = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
    unsigned char last = 0u;
    auto*         tail = static_cast<uint8_t*>(const_cast<void*>(piece)) + kReservePiece - page;
    return ::mincore(tail, page, &last) == 0 && (last & 1u) != 0u;
}

// Address room of whole pieces with the huge page hint, nothing touched; {0, 0} when the map fails.
std::pair<uintptr_t, uintptr_t> try_room() {
    void* const p = map_on_border(kTrySpan);
    if (p == nullptr) return {0u, 0u};
    (void)::madvise(p, kTrySpan, MADV_HUGEPAGE);
    return {reinterpret_cast<uintptr_t>(p), reinterpret_cast<uintptr_t>(p) + kTrySpan};
}
#endif

struct Process {
    PageReserve       reserve;
    std::thread       worker;
    std::atomic<bool> on{false}, stop{false}, collecting{false};
    size_t            want = 0u;
    ~Process() {
        stop.store(true);
        if (worker.joinable()) worker.join();
    }
};

Process& process() {
    static Process p;
    return p;
}

double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

}  // namespace

#if defined(__linux__)
void* map_on_border(size_t bytes) {
    const size_t room = bytes + kReservePiece;
    void*        p    = ::mmap(nullptr, room, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (p == MAP_FAILED) return nullptr;
    const size_t page = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
    const auto   raw = reinterpret_cast<uintptr_t>(p), at = next_border(raw), end = raw + room;
    const auto   tail = (at + bytes + page - 1u) & ~(page - 1u);
    if (at > raw) ::munmap(p, at - raw);
    if (end > tail) ::munmap(reinterpret_cast<void*>(tail), end - tail);
    return reinterpret_cast<void*>(at);
}

PageReserve::PageReserve(WholeFn whole) : whole_(whole ? std::move(whole) : WholeFn(came_whole)) {}

size_t PageReserve::collect(size_t want, uint32_t limit_ms, const std::atomic<bool>* stop) {
    const auto until = Clock::now() + std::chrono::milliseconds(limit_ms);
    const auto over  = [&] { return Clock::now() >= until || (stop != nullptr && stop->load()); };
    while (held() < want && !over()) {
        auto [at, end] = try_room();
        if (at == 0u) break;
        for (; at < end && held() < want && !over(); at += kReservePiece) {
            auto* const piece = reinterpret_cast<uint8_t*>(at);
            *static_cast<volatile uint8_t*>(piece) = 1u;
            if (whole_(piece)) {
                const std::lock_guard<std::mutex> lock(mu_);
                pieces_.push_back(piece);
            } else {
                ::munmap(piece, kReservePiece);
            }
        }
        if (at < end) ::munmap(reinterpret_cast<void*>(at), end - at);
    }
    return held();
}

size_t PageReserve::give(void* at, size_t pieces) {
    const std::lock_guard<std::mutex> lock(mu_);
    auto* to = static_cast<uint8_t*>(at);
    if (next_border(reinterpret_cast<uintptr_t>(at)) != reinterpret_cast<uintptr_t>(at)) return 0u;
    size_t given = 0u;
    for (; given < pieces && !pieces_.empty(); ++given, to += kReservePiece) {
        // Both ends on a 2 MiB border: the kernel moves the block's one table entry, the block stays whole.
        if (::mremap(pieces_.back(), kReservePiece, kReservePiece, MREMAP_MAYMOVE | MREMAP_FIXED, to) == MAP_FAILED) {
            // A refused move may have taken the target away: plain pages there again, the rest of the buffer stays.
            (void)::mmap(to, kReservePiece, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
            break;
        }
        pieces_.pop_back();
    }
    return given;
}

size_t PageReserve::drop() {
    const std::lock_guard<std::mutex> lock(mu_);
    for (void* p : pieces_) ::munmap(p, kReservePiece);
    return std::exchange(pieces_, {}).size();
}
#else
void* map_on_border(size_t) { return nullptr; }
PageReserve::PageReserve(WholeFn whole) : whole_(std::move(whole)) {}
size_t PageReserve::collect(size_t, uint32_t, const std::atomic<bool>*) { return 0u; }
size_t PageReserve::give(void*, size_t) { return 0u; }
size_t PageReserve::drop() { return 0u; }
#endif

size_t PageReserve::held() const {
    const std::lock_guard<std::mutex> lock(mu_);
    return pieces_.size();
}

size_t reserve_pieces_from(const char* text) {
    const std::string_view v = text == nullptr ? std::string_view() : std::string_view(text);
    size_t                 mib = 0u;
    const auto [end, bad] = std::from_chars(v.data(), v.data() + v.size(), mib);
    if (v.empty() || bad != std::errc() || end != v.data() + v.size() || mib > kReserveMostMiB) return 0u;
    return (mib + 1u) / 2u;
}

void start_page_reserve() {
    Process& p = process();
    p.want     = reserve_pieces_from(std::getenv("BANZ_HOST_PAGES_RESERVE_MIB"));
    if (p.want == 0u || p.on.exchange(true)) return;
    p.stop.store(false);
    p.collecting.store(true);
    p.worker = std::thread([&p] {
        const auto   t0  = Clock::now();
        const size_t got = p.reserve.collect(p.want, kReserveLimitMs, &p.stop);
        p.collecting.store(false);
        std::fprintf(stderr, "[PAGE_RESERVE] %zu of %zu whole 2 MiB host blocks held after %.0f ms "
                             "(BANZ_HOST_PAGES_RESERVE_MIB)\n", got, p.want, ms_since(t0));
    });
}

bool page_reserve_on() { return process().on.load(); }

size_t reserve_size(size_t bytes) {
    return page_reserve_on() ? (bytes + kReservePiece - 1u) / kReservePiece * kReservePiece : bytes;
}

size_t give_reserved(void* at, size_t pieces) { return page_reserve_on() ? process().reserve.give(at, pieces) : 0u; }

void say_reserve_short(std::string_view what, size_t want, size_t given, size_t hinted) {
    const Process& p   = process();
    const char*    why = p.collecting.load()     ? "none held at that moment, still collecting"
                         : p.reserve.held() > 0u ? "the kernel refused to move a block"
                                                 : "the reserve is used up";
    std::fprintf(stderr, "[PAGE_RESERVE] short: %.*s wants %zu blocks, %zu from the reserve, %zu from the node's free ones: "
                         "%s\n", static_cast<int>(what.size()), what.data(), want, given, hinted, why);
}

void end_page_reserve() {
    Process& p = process();
    if (!p.on.load()) return;
    p.stop.store(true);
    if (p.worker.joinable()) p.worker.join();
    std::fprintf(stderr, "[PAGE_RESERVE] ready: %zu blocks left over, given back; %llu buffers whole to the end; %s\n",
                 p.reserve.drop(), static_cast<unsigned long long>(host_pages_ledger().whole_buffers),
                 host_pages_line().c_str());
    p.on.store(false);
}

}  // namespace banz::core
