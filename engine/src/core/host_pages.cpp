// banz/core/host_pages: the huge page hint rule and the first touch ledger for host memory the card copies from.
#include "banz/core/host_pages.hpp"

#include "banz/core/page_reserve.hpp"

#if defined(__linux__)
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <sstream>

namespace banz::core {
namespace {

constexpr size_t kPiece = size_t(2) << 20;

struct State {
    std::mutex      mu;
    HostPagesLedger ledger;
    size_t          pending = 0u; // Free pieces hinted and not yet touched, over all threads
    HostPagesProbe  probe;
};

State& state() {
    static State s;
    return s;
}

std::string read_buddyinfo() {
    std::ifstream     in("/proc/buddyinfo");
    std::stringstream text;
    text << in.rdbuf();
    return text.str();
}

int calling_node() {
#if defined(__linux__)
    unsigned cpu = 0u, node = 0u;
    if (::syscall(SYS_getcpu, &cpu, &node, nullptr) == 0) return static_cast<int>(node);
#endif
    return 0;
}

uintptr_t first_piece(const void* p) noexcept {
    return (reinterpret_cast<uintptr_t>(p) + kPiece - 1u) & ~(kPiece - 1u);
}

size_t whole_pieces(const void* p, size_t bytes) noexcept {
    const uintptr_t at = first_piece(p), end = reinterpret_cast<uintptr_t>(p) + bytes;
    return end > at ? (end - at) / kPiece : 0u;
}

// Private memory for `bytes`; whole blocks lie on a 2 MiB border while the page reserve is on.
void* map_private(size_t bytes, HugeHint hint) {
#if defined(__linux__)
    if (hint == HugeHint::Free && page_reserve_on()) return map_on_border(bytes);
    void* p = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    return p == MAP_FAILED ? nullptr : p;
#else
    (void)bytes, (void)hint;
    return nullptr;
#endif
}

// Hints the free share of `p`'s whole pieces and holds them as pending until the touch; returns the pieces hinted.
size_t hint_free(void* p, size_t bytes) {
    const size_t want = whole_pieces(p, bytes);
    if (want == 0u) return 0u;
    State&                      s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    const std::string info = s.probe.buddyinfo ? s.probe.buddyinfo() : read_buddyinfo();
    const int         node = s.probe.node ? s.probe.node() : calling_node();
    const size_t      n    = hint_pieces(want, free_huge_pieces(info, node), s.pending);
#if defined(__linux__)
    if (n == 0u || ::madvise(reinterpret_cast<void*>(first_piece(p)), n * kPiece, MADV_HUGEPAGE) != 0) return 0u;
#endif
    s.pending += n;
    return n;
}

void note(size_t bytes, size_t hinted, size_t reserved, double ms, size_t pieces) {
    State&                      s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    s.pending -= std::min(s.pending, pieces);
    s.ledger.buffers += 1u;
    s.ledger.bytes += bytes;
    s.ledger.hinted_bytes += hinted;
    s.ledger.reserved_bytes += reserved;
    s.ledger.whole_buffers += hinted == bytes ? 1u : 0u;
    s.ledger.touch_ms += ms;
}

struct Backed {
    size_t given = 0u, hinted = 0u;  // pieces from the page reserve, and hinted to the kernel after them
};

// Whole blocks for a Free buffer: from the reserve while it holds some, the rest from what the node has free.
Backed back_free(void* p, size_t bytes, std::string_view what) {
    const size_t want = whole_pieces(p, bytes);
    auto* const  at   = reinterpret_cast<uint8_t*>(first_piece(p));
    Backed       b;
    b.given = give_reserved(at, want);
    if (b.given < want) b.hinted = hint_free(at + b.given * kPiece, (want - b.given) * kPiece);
    if (b.given < want && page_reserve_on()) say_reserve_short(what, want, b.given, b.hinted);
    return b;
}

} // namespace

HugeHint huge_hint_from(const char* text, std::string* bad) {
    const std::string_view v = text == nullptr ? std::string_view() : std::string_view(text);
    if (v.empty() || v == "always") return HugeHint::Always;
    if (v == "free") return HugeHint::Free;
    if (v == "never") return HugeHint::Never;
    if (bad != nullptr) *bad = std::string(v);
    return HugeHint::Always;
}

HugeHint huge_hint() {
    static const HugeHint hint = [] {
        std::string    bad;
        const HugeHint h = huge_hint_from(std::getenv("BANZ_HOST_HUGE_HINT"), &bad);
        if (!bad.empty()) {
            std::fprintf(stderr, "[WARN] BANZ_HOST_HUGE_HINT=%s is not always, free or never; using always\n",
                         bad.c_str());
        }
        return h;
    }();
    return hint;
}

const char* huge_hint_name(HugeHint hint) noexcept {
    return hint == HugeHint::Free ? "free" : (hint == HugeHint::Never ? "never" : "always");
}

bool host_tables_warm() {
    static const bool on = [] {
        const char* v = std::getenv("BANZ_HOST_TABLES_WARM");
        return v != nullptr && std::strcmp(v, "1") == 0;
    }();
    return on;
}

size_t free_huge_pieces(std::string_view buddyinfo, int node) {
    const std::string  head = "Node " + std::to_string(node) + ",";
    std::istringstream lines{std::string(buddyinfo)};
    for (std::string line; std::getline(lines, line);) {
        const size_t zone = line.find("Normal");
        if (line.rfind(head, 0) != 0 || zone == std::string::npos) continue;
        std::istringstream counts(line.substr(zone + 6u));
        size_t             order[11] = {};
        size_t             n         = 0u;
        while (n < 11u && counts >> order[n]) ++n;
        return n == 11u ? order[9] + 2u * order[10] : 0u;
    }
    return 0u;
}

size_t hint_pieces(size_t want, size_t free, size_t pending) noexcept {
    return std::min(want, free > pending ? free - pending : 0u);
}

void* map_host_pages(size_t bytes, uint8_t fill, HugeHint hint, std::string_view what) {
#if defined(__linux__)
    if (bytes == 0u) return nullptr;
    void* p = map_private(bytes, hint);
    if (p == nullptr) return nullptr;
    size_t hinted = 0u;
    Backed b;
    if (hint == HugeHint::Always) {
        (void)::madvise(p, bytes, MADV_HUGEPAGE);
        hinted = bytes;
    } else if (hint == HugeHint::Free) {
        b      = back_free(p, bytes, what);
        hinted = (b.given + b.hinted) * kPiece;
    }
    const auto t0 = std::chrono::steady_clock::now();
    std::memset(p, fill, bytes);
    note(bytes, hinted, b.given * kPiece,
         std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(), b.hinted);
    return p;
#else
    (void)bytes;
    (void)fill;
    (void)hint;
    (void)what;
    return nullptr;
#endif
}

HostPagesLedger host_pages_ledger() {
    State&                      s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    return s.ledger;
}

std::string host_pages_line() {
    const HostPagesLedger l = host_pages_ledger();
    char                  line[192];
    std::snprintf(line, sizeof line, "host pages: hint %s, %llu buffers, %.1f MiB, hinted %.1f MiB, first touch %.1f ms",
                  huge_hint_name(huge_hint()), static_cast<unsigned long long>(l.buffers), double(l.bytes) / 1048576.0,
                  double(l.hinted_bytes) / 1048576.0, l.touch_ms);
    if (l.reserved_bytes == 0u) return line;
    return std::string(line) + ", from the reserve " + std::to_string(l.reserved_bytes >> 20u) + " MiB";
}

void set_host_pages_probe(HostPagesProbe probe) {
    State&                      s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    s.probe = std::move(probe);
}

void reset_host_pages_ledger() {
    State&                      s = state();
    std::lock_guard<std::mutex> lk(s.mu);
    s.ledger  = HostPagesLedger{};
    s.pending = 0u;
}

} // namespace banz::core
