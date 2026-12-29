// Host checks of banz/core/host_pages.hpp: the switch text, free huge pieces from buddyinfo text, the pieces a Free
// buffer hints, and map_host_pages' hint (VmFlags "hg" in /proc/self/smaps), fill and ledger for each policy. Always
// must hint the whole buffer and fill it, the same calls the runners made before (mmap, madvise, memset).
#include "banz/core/host_pages.hpp"

#include <sys/mman.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>

namespace {

namespace bc = banz::core;

int g_failed = 0;

void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_failed;
}

constexpr size_t kMiB = size_t(1) << 20;

const char* const kBuddy =
    "Node 0, zone      DMA      0      0      0      0      0      0      0      0      1      1      2\n"
    "Node 0, zone    DMA32    312   1099   1194    954    332     72     49     33     20     17    208\n"
    "Node 0, zone   Normal    464    262    598    438   1066   1167    262      0      0      5      1\n"
    "Node 1, zone   Normal   3709  35945  23611  29053  26137  22683  13379   7431   3434   1143    184\n";

// Bytes of [p, p + bytes) that sit in mappings whose VmFlags carry "hg" (MADV_HUGEPAGE).
size_t hinted_bytes_in(const void* p, size_t bytes) {
    std::ifstream in("/proc/self/smaps");
    std::string   line;
    const auto    lo = reinterpret_cast<uintptr_t>(p), hi = lo + bytes;
    uintptr_t     a = 0u, b = 0u;
    size_t        total = 0u;
    while (std::getline(in, line)) {
        unsigned long s = 0u, e = 0u;
        if (std::sscanf(line.c_str(), "%lx-%lx ", &s, &e) == 2 && line.find(':') > line.find('-')) {
            a = s;
            b = e;
            continue;
        }
        if (line.rfind("VmFlags:", 0) != 0 || line.find(" hg") == std::string::npos) continue;
        const uintptr_t from = a > lo ? a : lo, to = b < hi ? b : hi;
        if (to > from) total += to - from;
    }
    return total;
}

bool filled(const void* p, size_t bytes, uint8_t fill) {
    const auto* c = static_cast<const uint8_t*>(p);
    for (size_t i = 0; i < bytes; i += 4096u) {
        if (c[i] != fill || c[bytes - 1u - i] != fill) return false;
    }
    return true;
}

void check_switch_text() {
    std::string bad;
    check(bc::huge_hint_from(nullptr) == bc::HugeHint::Always, "unset is Always (the base)");
    check(bc::huge_hint_from("") == bc::HugeHint::Always, "empty is Always");
    check(bc::huge_hint_from("free") == bc::HugeHint::Free, "free is Free");
    check(bc::huge_hint_from("never") == bc::HugeHint::Never, "never is Never");
    check(bc::huge_hint_from("bogus", &bad) == bc::HugeHint::Always && bad == "bogus", "a bad value is Always, named");
    check(std::string(bc::huge_hint_name(bc::HugeHint::Free)) == "free", "names read back");
}

void check_free_pieces() {
    check(bc::free_huge_pieces(kBuddy, 1) == 1143u + 2u * 184u, "node 1: order 9 plus two per order 10");
    check(bc::free_huge_pieces(kBuddy, 0) == 5u + 2u * 1u, "node 0 reads its Normal zone only");
    check(bc::free_huge_pieces(kBuddy, 2) == 0u, "a missing node has none");
    check(bc::hint_pieces(8u, 5u, 0u) == 5u, "hints at most the free pieces");
    check(bc::hint_pieces(8u, 5u, 3u) == 2u, "less those other threads hold");
    check(bc::hint_pieces(8u, 5u, 9u) == 0u, "none when others hold more than is free");
    check(bc::hint_pieces(2u, 50u, 0u) == 2u, "never more than it wants");
}

// Bytes of the whole 2 MiB pieces inside [p, p + bytes).
size_t whole_piece_bytes(const void* p, size_t bytes) {
    const uintptr_t at = (reinterpret_cast<uintptr_t>(p) + 2u * kMiB - 1u) & ~(2u * kMiB - 1u);
    const uintptr_t end = reinterpret_cast<uintptr_t>(p) + bytes;
    return end > at ? (end - at) / (2u * kMiB) * (2u * kMiB) : 0u;
}

enum class Want { All, None, Pieces };

void check_map(bc::HugeHint hint, bool plenty, Want want, const std::string& what) {
    bc::set_host_pages_probe({[] { return std::string(kBuddy); }, [plenty] { return plenty ? 1 : 2; }});
    bc::reset_host_pages_ledger();
    const size_t bytes = 9u * kMiB;
    void*        p     = bc::map_host_pages(bytes, 0xFFu, hint);
    check(p != nullptr && filled(p, bytes, 0xFFu), what + ": mapped and filled");
    if (p == nullptr) return;
    const size_t want_hinted = want == Want::All ? bytes : (want == Want::None ? 0u : whole_piece_bytes(p, bytes));
    const size_t hinted      = hinted_bytes_in(p, bytes);
    check(hinted == want_hinted, what + ": hinted " + std::to_string(hinted / kMiB) + " MiB, want " +
                                     std::to_string(want_hinted / kMiB));
    const bc::HostPagesLedger l = bc::host_pages_ledger();
    check(l.buffers == 1u && l.bytes == bytes && l.hinted_bytes == want_hinted && l.touch_ms >= 0.0,
          what + ": ledger counts the buffer");
    ::munmap(p, bytes);
}

void check_maps() {
    check_map(bc::HugeHint::Always, false, Want::All, "Always");
    check_map(bc::HugeHint::Never, true, Want::None, "Never");
    check_map(bc::HugeHint::Free, false, Want::None, "Free with no free piece");
    check_map(bc::HugeHint::Free, true, Want::Pieces, "Free with plenty free (whole 2 MiB pieces only)");
    bc::set_host_pages_probe({});
    check(bc::map_host_pages(0u, 0u, bc::HugeHint::Always) == nullptr, "zero bytes maps nothing");
    const std::string line = bc::host_pages_line();
    check(line.find("host pages: hint ") != std::string::npos && line.find(" MiB") != std::string::npos,
          "the start line names the hint and the MiB");
}

} // namespace

int main() {
    check_switch_text();
    check_free_pieces();
    check_maps();
    std::printf("%s: %d failed\n", g_failed == 0 ? "PASS" : "FAIL", g_failed);
    return g_failed == 0 ? 0 : 1;
}
