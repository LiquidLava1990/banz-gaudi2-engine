// SPDX-License-Identifier: Apache-2.0
// Every card open before any host pool (core/cards_first.hpp), over a host with a budget of whole 2 MiB blocks: a card
// open takes one, a borrow gives some back. No driver, no card. The same through the real open: test_core_card_open.
#include "banz/core/cards_first.hpp"

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

namespace core = banz::core;

int g_checks = 0;
int g_fails  = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_fails;
        std::printf("FAIL: %s\n", what.c_str());
    }
}

struct Host {
    int                   blocks    = 0;  // whole blocks free now
    int                   per_borrow = 0;  // blocks a borrow leaves behind
    int                   refuse_module = -1;  // refused with refuse_errno, blocks or not
    int                   refuse_errno  = 0;
    uint64_t              now       = 0u;
    std::vector<uint32_t> opens;
    std::vector<int>      closed;
    std::vector<size_t>   borrows;
    std::vector<uint32_t> limits;

    core::CardOpenTry try_open(uint32_t module) {
        opens.push_back(module);
        if (int(module) == refuse_module) return {-1, refuse_errno};
        if (blocks == 0) return {-1, ENOMEM};
        --blocks;
        return {100 + int(module), 0};
    }

    core::CardsFirstPort port() {
        core::CardsFirstPort p;
        p.open = [this](uint32_t m, core::CardOpenTry& last, std::string* err) {
            const auto once = [&] { return last = try_open(m); };
            return core::wait_card_open(once, [this](uint32_t ms) { now += ms; }, 300u, "card module " + std::to_string(m), err);
        };
        p.close  = [this](int fd) { closed.push_back(fd); };
        p.borrow = [this](size_t want, uint32_t limit) {
            borrows.push_back(want);
            limits.push_back(limit);
            now += limit;
            blocks += per_borrow;
            return size_t(per_borrow);
        };
        p.now_ms = [this] { return now; };
        return p;
    }
};

const std::vector<uint32_t> kFour = {4u, 5u, 6u, 7u};

bool has(const std::string& text, const char* what) { return text.find(what) != std::string::npos; }

void test_enough_blocks() {
    Host h;
    h.blocks = 4;
    std::vector<int> fds;
    std::string      err;
    check(core::open_cards_first(h.port(), kFour, 60000u, fds, &err) && fds == std::vector<int>({104, 105, 106, 107}),
          "four blocks open four cards, in order");
    check(h.opens == kFour && h.borrows.empty() && h.now == 0u, "one open a card, nothing borrowed, no wait");
}

void test_refused_card_gets_room() {
    Host h;
    h.blocks     = 2;
    h.per_borrow = 1;
    std::vector<int> fds;
    std::string      err;
    check(core::open_cards_first(h.port(), kFour, 60000u, fds, &err) && fds.size() == 4u, "refused cards open after a borrow");
    check(h.opens == std::vector<uint32_t>({4u, 5u, 6u, 6u, 7u, 7u}) && h.closed.empty(),
          "only the refused card is tried again; the open ones stay open");
    check(h.borrows.size() == 2u, "one borrow a refused try");
}

void test_never_room_ends() {
    Host h;
    h.blocks = 2;
    std::vector<int> fds;
    std::string      err;
    check(!core::open_cards_first(h.port(), kFour, 60000u, fds, &err) && fds.empty(), "a card refused for good ends the start");
    check(h.closed == std::vector<int>({104, 105}), "and every open card is closed");
    check(h.now == 60000u && has(err, "card module 6") && has(err, "refused the open (errno 12)") && has(err, " tries"),
          "at the time limit, with the card, the errno and the tries: " + err);
    bool short_steps = h.borrows == std::vector<size_t>(h.borrows.size(), core::kCardRoomBlocks);
    for (const uint32_t limit : h.limits) short_steps = short_steps && limit <= core::kCardRoomStepMs;
    check(short_steps, "every borrow asks for a few blocks within its step limit");
}

void test_one_limit_for_all_cards() {
    Host h;
    std::vector<int> fds;
    std::string      err;
    check(!core::open_cards_first(h.port(), kFour, 0u, fds, &err) && h.opens.size() == 1u && h.borrows.empty(),
          "wait 0: one try, nothing borrowed");
}

void test_other_errno_ends_at_once() {
    for (const int e : {ENODEV, EBUSY, EPERM}) {
        Host h;
        h.blocks        = 4;
        h.refuse_module = 5;
        h.refuse_errno  = e;
        std::vector<int> fds;
        std::string      err;
        check(!core::open_cards_first(h.port(), kFour, 60000u, fds, &err) && h.borrows.empty(),
              "errno " + std::to_string(e) + " makes no room and ends the start");
        check(h.closed == std::vector<int>({104}) && has(err, "card module 5"), "with the first card closed, card 5 named");
    }
}

void test_text_rule() {
    check(core::card_open_no_block(std::string("card module 6: the driver refused the open (errno 12)")), "errno 12 is read back");
    check(!core::card_open_no_block(std::string("card module 6: the driver refused the open (errno 16) for 12 ms")), "16 is not 12");
    check(core::card_open_no_block(core::CardOpenTry{-ENOMEM, 0}) && !core::card_open_no_block(core::CardOpenTry{3, ENOMEM}),
          "a negative descriptor carries it; an open card never does");
}

void test_settings_and_borrow() {
    ::unsetenv("BANZ_CORE_OPEN_FIRST");
    ::unsetenv("BANZ_CARD_ROOM_WAIT_MS");
    check(!core::cards_first_on() && core::card_room_wait_ms() == core::kCardRoomWaitMsDefault, "unset: off, 60 s");
    ::setenv("BANZ_CORE_OPEN_FIRST", "true", 1);
    check(!core::cards_first_on(), "only 1 is on");
    ::setenv("BANZ_CORE_OPEN_FIRST", "1", 1);
    ::setenv("BANZ_CARD_ROOM_WAIT_MS", "250", 1);
    check(core::cards_first_on() && core::card_room_wait_ms() == 250u, "1 is on, the limit is read");
    check(core::borrow_whole_blocks(2u, 1000u) <= 2u, "a real borrow never takes more than asked");
    check(core::borrow_whole_blocks(2u, 0u) == 0u, "no time: nothing borrowed");
}

}  // namespace

int main() {
    test_enough_blocks();
    test_refused_card_gets_room();
    test_never_room_ends();
    test_one_limit_for_all_cards();
    test_other_errno_ends_at_once();
    test_text_rule();
    test_settings_and_borrow();
    std::printf("%s: %d checks, %d failed\n", g_fails == 0 ? "PASS" : "FAIL", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
