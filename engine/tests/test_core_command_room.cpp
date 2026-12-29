// CTest test_core_command_room: a cached sum's copy program when the card's command memory is full (command_room.hpp).
// A small model of hbm_shared: a byte cap, other holders that never leave, and cached sums, oldest first, each with a
// copy and a reduce program. The hang of 12-25 (lane hang20) is suspected to start where a copy program left the card
// memory, so the rule is: card memory or no copy program at all, never host memory. No card.
#include "banz/core/command_room.hpp"

#include <cstdint>
#include <cstdio>
#include <deque>
#include <string>

namespace {

using banz::core::CommandRoom;
using banz::core::DropResult;

int g_checks = 0, g_failures = 0;
void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::fprintf(stderr, "FAIL %s\n", what.c_str());
    }
}

constexpr uint64_t kCopy = 1792u, kReduce = 5888u, kMiB = 1u << 20;

struct Pool {
    uint64_t             cap = 0u, used = 0u;
    std::deque<uint64_t> sums;  // the card bytes each cached sum holds, oldest first
    uint32_t             drops = 0u, takes = 0u;
    bool                 wait_fails = false;

    bool take(uint64_t bytes) {
        ++takes;
        if (used + bytes > cap) return false;
        used += bytes;
        return true;
    }
    DropResult drop_oldest() {
        if (sums.empty()) return DropResult::kEmpty;
        if (wait_fails) return DropResult::kFault;
        used -= sums.front();
        sums.pop_front();
        ++drops;
        return DropResult::kDropped;
    }
};

CommandRoom place(Pool& p, uint32_t& dropped) {
    return banz::core::take_command_room([&] { return p.take(kCopy); }, [&] { return p.drop_oldest(); }, dropped);
}

void room_left() {
    Pool     p{24u * kMiB, 0u, {kCopy, kCopy}, 0u, 0u, false};
    uint32_t dropped = 9u;
    check(place(p, dropped) == CommandRoom::kCard && dropped == 0u && p.drops == 0u && p.takes == 1u,
          "room left: one take, nothing dropped");
}

// The session of lu6 in small: other launches hold most of the pool, sums fill the rest, every new sum needs a place.
void full_pool_never_leaves_the_card() {
    Pool p{24u * kMiB, 14u * kMiB, {}, 0u, 0u, false};
    for (uint32_t id = 0u; id < 3072u; ++id) {
        uint32_t          dropped = 0u;
        const CommandRoom got     = place(p, dropped);
        if (got != CommandRoom::kCard) {
            check(false, "sum " + std::to_string(id) + " of 3072: its copy program left the card memory");
            return;
        }
        p.sums.push_back(p.take(kReduce) ? kCopy + kReduce : kCopy);  // a reduce program may go to host memory
    }
    check(p.used <= p.cap && p.drops > 0u, "3072 sums: all in card memory, oldest dropped");
}

void nothing_to_drop() {
    Pool     p{kMiB, kMiB, {}, 0u, 0u, false};
    uint32_t dropped = 0u;
    check(place(p, dropped) == CommandRoom::kNone && dropped == 0u, "full of others: no copy program, never host memory");
}

void drops_only_what_it_needs() {
    Pool     p{4u * (kCopy + kReduce), 4u * (kCopy + kReduce), {kCopy + kReduce, kCopy, kCopy, kCopy}, 0u, 0u, false};
    uint32_t dropped = 0u;
    check(place(p, dropped) == CommandRoom::kCard && dropped == 1u && p.sums.size() == 3u && p.sums.front() == kCopy, "one drop, the oldest");
}

void failed_wait_stops() {
    Pool     p{kMiB, kMiB, {kCopy, kCopy}, 0u, 0u, true};
    uint32_t dropped = 0u;
    check(place(p, dropped) == CommandRoom::kFault && p.sums.size() == 2u, "failed wait: a fault, nothing freed");
}

}  // namespace

int main() {
    room_left();
    full_pool_never_leaves_the_card();
    nothing_to_drop();
    drops_only_what_it_needs();
    failed_wait_stops();
    std::printf("test_core_command_room: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
