// CTest test_core_split_reach: the core score room of a rows split round (banz/core/split_reach.hpp). Off: today's room
// (16,384 slots). A position count or "max" (the positions a chat holds) sizes it; a value it cannot read keeps
// today's room and says why. The slot rounding is the score launch's (128 * 2^k, or 512 multiples above 2,048 when
// tight), capped at the slots a chat compiles.
#include "banz/core/split_reach.hpp"

#include <cstdio>
#include <string>

namespace {

namespace core = banz::core;

int g_checks = 0, g_failures = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (ok) return;
    ++g_failures;
    std::printf("FAIL: %s\n", what.c_str());
}

void test_off_keeps_today() {
    for (const char* v : {static_cast<const char*>(nullptr), "", "0"}) {
        const core::SplitReach r = core::parse_split_reach(v);
        check(!r.on && r.why.empty(), "off: room stays today's, nothing said");
        check(core::split_reach_positions(r, 262144u) == 0u, "off: no reach");
    }
    check(core::kSplitTodaySlots == 16384u, "today's room covers 16,384 slots");
}

void test_values() {
    const core::SplitReach n = core::parse_split_reach("65536");
    check(n.on && !n.to_max && n.positions == 65536u && n.why.empty(), "65536: on, 65,536 positions");
    check(core::split_reach_positions(n, 262144u) == 65536u, "65536 under a 262,144 position chat");
    check(core::split_reach_positions(n, 40000u) == 40000u, "never past the positions a chat holds");
    check(core::split_reach_positions(n, 0u) == 65536u, "unknown chat size: no clamp");
    const core::SplitReach m = core::parse_split_reach("max");
    check(m.on && m.to_max && m.why.empty(), "max: on");
    check(core::split_reach_positions(m, 262144u) == 262144u, "max: the live 262,144 positions a chat");
    for (const char* bad : {"x", "-5", "+5", "64k", "1073741825", "99999999999999999999", " 5"}) {
        const core::SplitReach b = core::parse_split_reach(bad);
        check(!b.on && b.why.find(core::kSplitReachEnv) != std::string::npos &&
                  b.why.find(bad) != std::string::npos && b.why.find("16384") != std::string::npos,
              std::string("unreadable \"") + bad + "\": off, the why names the switch, the value and today's room");
    }
}

void test_round_slots() {
    check(core::split_round_slots(1u, false, 1u << 20u) == 128u, "one slot: one 128 tile");
    check(core::split_round_slots(20480u, false, 262144u) == 32768u, "20,480 slots: 32,768 (power of two)");
    check(core::split_round_slots(40960u, false, 262144u) == 65536u, "40,960 slots: 65,536 (power of two)");
    check(core::split_round_slots(40960u, true, 262144u) == 40960u, "tight: 40,960 stays (512 multiple)");
    check(core::split_round_slots(40961u, true, 262144u) == 41472u, "tight: next 512 multiple");
    check(core::split_round_slots(2048u, true, 262144u) == 2048u && core::split_round_slots(1500u, true, 262144u) == 2048u,
          "tight applies above 2,048 only");
    check(core::split_round_slots(200000u, false, 131072u) == 131072u, "never past the compiled slots");
    check(core::split_round_slots(5000u, true, 4096u) == 4096u, "tight: never past the compiled slots");
}

void test_reach_slots_and_bytes() {
    // The live server: 262,144 positions a chat; index layers at compression 2 (L2, L8, L14) and 1 (L20).
    check(core::split_reach_slots(16384u, 1u, false, 262144u) == 16384u, "16K at ratio 1: today's 16,384 slots");
    check(core::split_reach_slots(40960u, 1u, false, 262144u) == 65536u, "40K at ratio 1: 65,536 slots");
    check(core::split_reach_slots(40960u, 2u, false, 262144u) == 32768u, "40K at ratio 2: 32,768 slots");
    check(core::split_reach_slots(40960u, 1u, true, 262144u) == 40960u, "40K tight: 40,960 slots");
    check(core::split_reach_slots(131072u, 1u, false, 262144u) == 131072u, "128K: 131,072 slots");
    check(core::split_reach_slots(262144u, 1u, false, 262144u) == 262144u, "256K: 262,144 slots");
    check(core::split_reach_slots(262144u, 0u, false, 262144u) == 262144u, "ratio 0 counts as 1");
    check(core::split_reach_slots(200000u, 1u, false, 200000u) == 200064u, "a chat of 200,000 compiles 200,064 slots");
    // Four planes of [slots, 1,024 rows] BF16 a card.
    const uint64_t mib = 1ULL << 20u;
    check(core::split_score_room_bytes(4u, 16384u, 1024u, 2u) == 128u * mib, "today: 128 MiB");
    check(core::split_score_room_bytes(4u, 65536u, 1024u, 2u) == 512u * mib, "40K or 64K: 512 MiB");
    check(core::split_score_room_bytes(4u, 40960u, 1024u, 2u) == 320u * mib, "40K tight: 320 MiB");
    check(core::split_score_room_bytes(4u, 262144u, 1024u, 2u) == 2048u * mib, "256K: 2 GiB");
}

}  // namespace

int main() {
    test_off_keeps_today();
    test_values();
    test_round_slots();
    test_reach_slots_and_bytes();
    std::printf("=== test_core_split_reach: %d checks, %d failures ===\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
