// CTest core_nic_watch: after a card job never reports its end, the one [FAULT] line also says whether the network part
// of the sum between the cards is involved (core/nic_watch.hpp, lane hangnic 12-24). For every NIC endpoint of the sum
// the watch reads two numbers from server memory: the doorbell producer index the host or card rang and the hardware's
// consumer mirror. Only endpoints where they differ are printed, per card, and the line ends with one reading from
// these numbers only: "network behind on card X port Y" or "network done on this card".
// A fake mirror stands in for the NIC here: equal numbers, one port behind (also across the index wrap), numbers that
// cannot be read (no mirror, an unmapped page), no endpoints at all, 1, 2, 4 and 8 cards, and the 1,500 character rule
// of cg_watch::timeout_report (the network part goes to a second [FAULT] line only when the first would pass it).
#include "banz/core/cg_watch.hpp"
#include "banz/core/nic_watch.hpp"

#include <sys/mman.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <string>
#include <thread>
#include <vector>

namespace cw = banz::core::cg_watch;
namespace nw = banz::core::nic_watch;

namespace {

int g_fail = 0;

void check(bool ok, const std::string& what, const std::string& text) {
    if (ok) return;
    ++g_fail;
    std::fprintf(stderr, "FAIL %s\n  text: %s\n", what.c_str(), text.c_str());
}

bool has(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

bool ends_with(const std::string& text, const std::string& tail) {
    return text.size() >= tail.size() && text.compare(text.size() - tail.size(), tail.size(), tail) == 0;
}

constexpr uint32_t kEntries = 1024u;

// One fake port: the producer index and the hardware consumer mirror, in memory that stays put.
struct FakePort {
    uint32_t pi = 0u;
    uint32_t ci = 0u;
};

// A fake sum between `cards` cards: every card has `peers` endpoints (peer ranks) on ports 4 * module + peer.
struct FakeSum {
    std::vector<std::array<FakePort, 8>> ports;
    std::vector<nw::Endpoint>            eps;
    explicit FakeSum(uint32_t cards, uint32_t peers) : ports(cards) {
        for (uint32_t m = 0u; m < cards; ++m) {
            for (uint32_t p = 0u; p < peers; ++p) {
                ports[m][p].pi = ports[m][p].ci = 17u * (m + 1u) + p;
                nw::Endpoint e;
                e.module   = m;
                e.port     = 4u * m + p;
                e.peer     = p;
                e.link     = 0u;
                e.entries  = kEntries;
                e.produced = &ports[m][p].pi;
                e.consumed = &ports[m][p].ci;
                eps.push_back(e);
            }
        }
    }
};

void equal_everywhere() {
    nw::reset_for_test();
    FakeSum sum(4u, 3u);
    nw::add(&sum, sum.eps);
    const std::string t = nw::text(2u);
    for (uint32_t m = 0u; m < 4u; ++m) check(has(t, "mod" + std::to_string(m) + " even"), "card " + std::to_string(m) + " even", t);
    check(ends_with(t, "reading: network done on this card"), "equal numbers read as done", t);
    check(!has(t, "behind") && !has(t, "port"), "an equal endpoint is not printed", t);
}

void behind_on_one_port() {
    nw::reset_for_test();
    FakeSum sum(4u, 3u);
    sum.ports[1][2].pi = 100u;
    sum.ports[1][2].ci = 88u;
    nw::add(&sum, sum.eps);
    const std::string t = nw::text(3u);
    check(has(t, "mod1 port6 peer2 link0 pi=100 ci=88 behind=12"), "the differing endpoint is printed with both numbers", t);
    check(has(t, "mod0 even") && has(t, "mod2 even") && has(t, "mod3 even"), "the other cards are even", t);
    check(!has(t, "port4 ") && !has(t, "port5 ") && !has(t, "port7 "), "equal endpoints of the same card stay out", t);
    check(ends_with(t, "reading: network behind on card 1 port 6"), "behind names the card and the port", t);
}

void behind_across_the_wrap() {
    nw::reset_for_test();
    FakeSum sum(2u, 1u);
    sum.ports[0][0].pi = 3u;
    sum.ports[0][0].ci = kEntries - 4u;
    nw::add(&sum, sum.eps);
    const std::string t = nw::text(0u);
    check(has(t, "pi=3 ci=1020 behind=7"), "the index wrapped: 7 doorbells behind", t);
}

void several_behind_are_listed_with_a_cap() {
    nw::reset_for_test();
    FakeSum sum(4u, 3u);
    for (uint32_t m = 0u; m < 4u; ++m) {
        for (uint32_t p = 0u; p < 3u; ++p) sum.ports[m][p].pi = sum.ports[m][p].ci + 2u;
    }
    nw::add(&sum, sum.eps);
    const std::string t = nw::text(0u);
    check(has(t, "reading: network behind on card 0 port 0, card 0 port 1, card 0 port 2, card 1 port 4 and 8 more"),
          "the reading names four endpoints and counts the rest", t);
}

// Unreadable: no mirror at all, and a mirror on a page that is no longer mapped. Neither may crash or throw.
void unreadable() {
    nw::reset_for_test();
    void* page = ::mmap(nullptr, 4096u, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    check(page != MAP_FAILED, "test page", "mmap");
    FakeSum sum(4u, 3u);
    sum.eps[9].consumed  = nullptr;                                          // card 3 port 12: no mirror
    sum.eps[10].consumed = static_cast<const volatile uint32_t*>(page);      // card 3 port 13: unmapped page
    nw::add(&sum, sum.eps);
    const std::string t = nw::text(3u);
    check(has(t, "mod3 port12 peer0 link0 unread, port13 peer1 link0 unread"), "both are printed as unread", t);
    check(ends_with(t, "reading: network unread on card 3 port 12, card 3 port 13"), "an unread card says so", t);
    const std::string other = nw::text(0u);
    check(ends_with(other, "reading: network done on this card"), "another card's unread port does not change this card", other);
    if (page != MAP_FAILED) ::munmap(page, 4096u);
}

void unusable_geometry_is_unread() {
    nw::reset_for_test();
    FakeSum sum(1u, 2u);
    sum.eps[0].entries = 0u;
    sum.eps[1].entries = 1000u;  // not a power of two
    nw::add(&sum, sum.eps);
    const std::string t = nw::text(0u);
    check(has(t, "port0 peer0 link0 unread") && has(t, "port1 peer1 link0 unread"), "no valid FIFO size: unread", t);
}

void behind_beats_unread() {
    nw::reset_for_test();
    FakeSum sum(2u, 2u);
    sum.eps[0].consumed = nullptr;
    sum.ports[1][1].pi  = 9u;
    sum.ports[1][1].ci  = 4u;
    nw::add(&sum, sum.eps);
    const std::string t = nw::text(0u);
    check(ends_with(t, "reading: network behind on card 1 port 5"), "a readable lag is the reading", t);
}

void cards_one_two_four_eight() {
    for (const uint32_t cards : {1u, 2u, 4u, 8u}) {
        nw::reset_for_test();
        FakeSum sum(cards, cards == 1u ? 0u : 3u);
        nw::add(&sum, sum.eps);
        const std::string t = nw::text(cards - 1u);
        const std::string tag = std::to_string(cards) + " cards";
        if (cards == 1u) {
            check(ends_with(t, "reading: no network endpoint watched on this card"), tag + ": one card has no network endpoint", t);
            continue;
        }
        for (uint32_t m = 0u; m < cards; ++m) check(has(t, "mod" + std::to_string(m) + " even"), tag + ": card " + std::to_string(m), t);
        check(ends_with(t, "reading: network done on this card"), tag + ": done", t);
    }
}

void nothing_registered_and_removed_with_its_owner() {
    nw::reset_for_test();
    check(ends_with(nw::text(0u), "reading: no network endpoint watched on this card"), "empty table", nw::text(0u));
    FakeSum a(1u, 2u);
    FakeSum b(2u, 2u);
    for (nw::Endpoint& e : a.eps) e.module = 5u;
    nw::add(&a, a.eps);
    nw::add(&b, b.eps);
    check(has(nw::text(1u), "mod5 even"), "both owners are read", nw::text(1u));
    nw::remove(&a);
    const std::string t = nw::text(1u);
    check(!has(t, "mod5") && has(t, "mod0 even") && has(t, "mod1 even"), "the removed owner is gone, the other stays", t);
    nw::remove(&b);
    check(ends_with(nw::text(1u), "reading: no network endpoint watched on this card"), "all owners removed", nw::text(1u));
}

// Four cards time out at once while a card's endpoints are added and taken back: every report is whole, none is dropped.
void reports_beside_setup() {
    nw::reset_for_test();
    FakeSum steady(4u, 3u);
    FakeSum moving(1u, 3u);
    for (nw::Endpoint& e : moving.eps) e.module = 6u;
    nw::add(&steady, steady.eps);
    std::atomic<int> bad{0};
    std::vector<std::thread> cards;
    for (uint32_t m = 0u; m < 4u; ++m) {
        cards.emplace_back([m, &bad] {
            for (int i = 0; i < 300; ++i) {
                const std::string t = nw::text(m);
                if (!ends_with(t, "reading: network done on this card") || !has(t, "mod" + std::to_string(m) + " even")) ++bad;
            }
        });
    }
    for (int i = 0; i < 300; ++i) {
        nw::add(&moving, moving.eps);
        nw::remove(&moving);
    }
    for (std::thread& t : cards) t.join();
    check(bad.load() == 0, "reports beside setup and teardown are whole", std::to_string(bad.load()) + " bad reports");
}

// The report puts the network part on the one [FAULT] line while the whole stays within 1,500 characters, else on a
// second line that also starts with [FAULT].
void report_line_rule() {
    cw::reset_for_test();
    nw::reset_for_test();
    FakeSum sum(2u, 1u);
    sum.ports[1][0].pi = 50u;
    sum.ports[1][0].ci = 40u;
    nw::add(&sum, sum.eps);
    const std::string nic  = nw::text(1u);
    const std::string base = cw::timeout_line(1u, 0u, 9u, 6u, "");
    // The engine part is the only part of the line that grows with its text: one 'e' makes the line s1 characters long.
    const size_t      s1   = cw::timeout_line(1u, 0u, 9u, 6u, "e").size();
    const size_t      room = cw::kLineMax - std::string("; nic: ").size() - nic.size() - s1 + 1u;
    const std::string fits(room, 'e');
    const std::string one  = cw::timeout_report(1u, 0u, 9u, 6u, "", nic);
    check(one == base + "; nic: " + nic, "short: the network part is on the one line", one);
    const std::string tight = cw::timeout_report(1u, 0u, 9u, 6u, fits, nic);
    check(tight.find('\n') == std::string::npos && tight.size() == cw::kLineMax, "exactly 1,500 characters stay one line", tight);
    const std::string over = cw::timeout_report(1u, 0u, 9u, 6u, fits + "e", nic);
    const size_t      cut  = over.find('\n');
    check(cut != std::string::npos, "one character more goes to a second line", over);
    if (cut == std::string::npos) return;
    check(over.compare(cut + 1u, 8u, "[FAULT] ") == 0, "the second line starts with [FAULT]", over);
    check(has(over.substr(cut), "mod=1 cg=0") && ends_with(over, "reading: network behind on card 1 port 4"),
          "the second line names the card and ends with the reading", over);
    check(over.substr(0u, cut) == cw::timeout_line(1u, 0u, 9u, 6u, fits + "e"), "the first line is the old line", over);
    check(cw::timeout_report(1u, 0u, 9u, 6u, "", "") == base, "no network part: the old line", base);
}

}  // namespace

int main() {
    equal_everywhere();
    behind_on_one_port();
    behind_across_the_wrap();
    several_behind_are_listed_with_a_cap();
    unreadable();
    unusable_geometry_is_unread();
    behind_beats_unread();
    cards_one_two_four_eight();
    nothing_registered_and_removed_with_its_owner();
    reports_beside_setup();
    report_line_rule();
    std::printf("core_nic_watch: %s (%d failed)\n", g_fail == 0 ? "PASS" : "FAIL", g_fail);
    return g_fail == 0 ? 0 : 1;
}
