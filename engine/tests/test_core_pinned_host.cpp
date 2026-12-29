// Pinned host memory (core/pinned_host.hpp) on a stand-in card: all or nothing, and what is given back when.
#include "banz/core/pinned_host.hpp"

#include <cstdio>
#include <set>

namespace {

using banz::core::HugeHint;
using banz::core::PinnedHost;
int g_bad = 0;

void check(bool ok, const char* what) {
    if (!ok) ++g_bad, std::printf("FAIL %s\n", what);
}

struct FakeCard {
    bool               up = true, refuse = false;
    std::set<uint64_t> mapped;
    bool               is_open() const noexcept { return up; }
    uint64_t           map_host(void* p, uint64_t, std::string* err) {
        if (refuse) return (*err = "full", 0ULL);
        return *mapped.insert(reinterpret_cast<uint64_t>(p) + 0x1000000000000ULL).first;
    }
    void unmap_host(uint64_t va) noexcept { check(mapped.erase(va) == 1u, "unmap: an address the card gave"); }
};

}  // namespace

int main() {
    FakeCard    card;
    PinnedHost  b;
    std::string err;
    check(!b.ready(), "new: not ready");
    b.close(card);
    check(b.open(card, 8192u, 0xA5u, HugeHint::Never, err) && b.ready() && b.bytes == 8192u && card.mapped.size() == 1u,
          "open: mapped");
    check(*b.at(0u) == 0xA5u && *b.at(8191u) == 0xA5u, "open: filled to the end");
    b.close(card);
    check(card.mapped.empty() && !b.ready() && b.host == nullptr && b.bytes == 0u && b.dev_va == 0u, "close: all back");
    b.close(card);

    card.refuse = true;
    check(!b.open(card, 4096u, 0u, HugeHint::Never, err) && b.host == nullptr && err == "map_host failed: full",
          "refused by the card: nothing kept, the reason told");
    card.refuse = false;
    check(!b.open(card, 0u, 0u, HugeHint::Never, err) && b.host == nullptr, "no bytes: refused");

    check(b.open(card, 4096u, 0u, HugeHint::Never, err), "open again");
    b.unmap(card);
    check(card.mapped.empty() && b.dev_va == 0u && b.host != nullptr && !b.ready(), "unmap: the host memory stays");
    b.release();
    check(b.host == nullptr, "release");

    check(b.open(card, 4096u, 0u, HugeHint::Never, err), "open for a card that closes");
    card.up = false;
    b.close(card);
    check(card.mapped.size() == 1u && b.host == nullptr && b.dev_va == 0u, "closed card: no unmap call, memory given back");
    std::printf("core_pinned_host: %d failures\n", g_bad);
    return g_bad == 0 ? 0 : 1;
}
