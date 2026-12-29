#pragma once
// Host memory that the card copies from (pinned later with map_host): one rule for the huge page hint and one ledger
// of first touch time. On a host that runs THP defrag "madvise", a hinted buffer that the kernel cannot back with free
// huge pages makes its first touch wait on compaction (8 to 21 ms a MiB against 0.6 to 0.8 plain, measured 12-23), and
// the buffer still ends up on 4 KiB pages. Free hints only as many 2 MiB pieces as the node has free at that moment, so
// no first touch waits and a buffer keeps huge pages (faster big copies) wherever they are free. Always is the old rule
// (the whole buffer), Never gives no hint. BANZ_HOST_HUGE_HINT picks it for the process; unset is Always.
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>

namespace banz::core {

enum class HugeHint : uint8_t { Always, Free, Never };

// "always" or empty or null: Always; "free": Free; "never": Never; anything else: Always, with the text in `bad`.
HugeHint huge_hint_from(const char* text, std::string* bad = nullptr);

// The process setting from BANZ_HOST_HUGE_HINT, read once (a bad value is reported once on stderr).
HugeHint huge_hint();

const char* huge_hint_name(HugeHint hint) noexcept;

// BANZ_HOST_TABLES_WARM=1, read once: a runner sets up every planned launch table before it says ready.
bool host_tables_warm();

// Free 2 MiB pieces of `node`'s Normal zone in /proc/buddyinfo text (orders 9 and 10); 0 when the node is missing.
size_t free_huge_pieces(std::string_view buddyinfo, int node);

// Pieces a Free buffer hints: what it wants, bounded by the free pieces less those other threads hinted and have not
// touched yet.
size_t hint_pieces(size_t want, size_t free, size_t pending) noexcept;

// Maps `bytes` of private anonymous memory, applies `hint`, then writes `fill` into every byte (the first touch, timed
// into the ledger). nullptr when the map fails. The caller frees it with ::munmap(p, bytes). A Free buffer takes blocks
// of the page reserve first (page_reserve.hpp); while that is on, one that comes up short is named by `what` in the log.
void* map_host_pages(size_t bytes, uint8_t fill, HugeHint hint, std::string_view what = "a host buffer");

struct HostPagesLedger {
    uint64_t buffers      = 0u;
    uint64_t bytes        = 0u;
    uint64_t hinted_bytes = 0u;
    uint64_t reserved_bytes = 0u;  // of hinted_bytes, from page_reserve.hpp
    uint64_t whole_buffers  = 0u;  // hinted to their last byte
    double   touch_ms     = 0.0;
};

HostPagesLedger host_pages_ledger();

// One line for the start log: the hint, buffers, MiB, hinted MiB and first touch ms so far.
std::string host_pages_line();

// Test seam: where Free reads /proc/buddyinfo and the calling thread's node; empty functions restore the defaults.
struct HostPagesProbe {
    std::function<std::string()> buddyinfo;
    std::function<int()>         node;
};
void set_host_pages_probe(HostPagesProbe probe);
void reset_host_pages_ledger();

} // namespace banz::core
