// CPU unit test for BANZ_DSV41_HOT_CHAT_FIRST (engine/include/banz/core/experts/hot_budget.hpp): under
// BANZ_DSV41_HOT_EXPERT_FP8_MIB=auto the card keeps chat memory first, at least the owner's floor of the layout
// (1,638,400 tokens on four cards), then the fixed scratch, and the FP8 hot set takes only what is left. A card
// where the floor and the scratch do not fit refuses the start with its numbers. Off keeps today's 4 GiB reserve.

#include "banz_dsv41_experts.hpp"
#include "banz/core/experts/hot_budget.hpp"
#include "banz_dsv41_serve.hpp"

#include <cstdio>
#include <string>

namespace {

namespace dsv = banz::dsv41;
namespace hb  = banz::core::experts::hot_budget;

// The card of a serve on `world` cards: the model gives its layout and chat memory shape to the core budget.
hb::Card card_of(uint32_t world, uint32_t chats, uint64_t chat_held) {
    return hb::card(dsv::core_kv::layout(world), dsv::core_kv::shape(), chats, chat_held);
}

constexpr uint64_t kMiB = 1024ull * 1024ull;

int g_checks = 0;
int g_fails  = 0;

void check(bool cond, const std::string& msg) {
    ++g_checks;
    if (!cond) {
        ++g_fails;
        std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
    }
}

void test_switch() {
    check(!hb::on(nullptr) && !hb::on("") && !hb::on("0") && !hb::on("2") && !hb::on("1x"), "only 1 is on");
    check(hb::on("1"), "1 is on");
}

void test_floor_bytes() {
    const hb::Card c8 = card_of(4u, 8u, 0u);
    check(c8.floor_tokens == 1638400u, "four cards: the owner's floor of 1,638,400 tokens");
    check(c8.chat_floor == 5680u * kMiB, "8 chats: 5,000 MiB of pages plus 680 MiB of rings, " +
                                             std::to_string(c8.chat_floor / kMiB));
    check(card_of(4u, 16u, 0u).chat_floor == 6360u * kMiB, "16 chats: 6,360 MiB");
    const hb::Card one = card_of(1u, 8u, 0u);
    check(one.floor_tokens == 0u && one.chat_floor == 0u, "one card has no floor");
}

void test_order() {
    hb::Card c = card_of(4u, 8u, 4680u * kMiB);  // live: 1,310,720 tokens held
    check(hb::chat_owed(c) == 1000u * kMiB, "chat memory owed up to the floor comes first");
    check(hb::guard(c) == (1000u + 4096u) * kMiB, "then the fixed scratch");
    c.free = 9216u * kMiB;
    check(hb::fits(c) && hb::hot_room(c) == (9216u - 5096u) * kMiB, "the hot set gets what is left");
    hb::Card full = card_of(4u, 8u, 7080u * kMiB);  // 2,097,152 tokens held
    check(hb::chat_owed(full) == 0u && hb::guard(full) == 4096u * kMiB, "a pool above the floor owes nothing");
    c.free = 5000u * kMiB;
    check(!hb::fits(c) && hb::hot_room(c) == 0u, "floor and scratch above free memory do not fit");
}

void test_texts() {
    hb::Card c = card_of(4u, 8u, 4680u * kMiB);
    c.free     = 5000u * kMiB;
    const std::string no = hb::refusal(c, 2u);
    check(no.find("BANZ_DSV41_HOT_CHAT_FIRST") != std::string::npos && no.find("rank 2") != std::string::npos,
          "refusal names the switch and the rank: " + no);
    check(no.find("1638400") != std::string::npos && no.find("5.55 GiB") != std::string::npos &&
              no.find("4.57 GiB held") != std::string::npos && no.find("0.98 GiB owed") != std::string::npos &&
              no.find("4.00 GiB") != std::string::npos && no.find("4.88 GiB free") != std::string::npos,
          "refusal gives floor, held, owed, scratch and free in GiB: " + no);
    c.free = 9216u * kMiB;
    const std::string line = hb::plan_line(c);
    check(line.find("hot set room 4.02 GiB") != std::string::npos && line.find("9.00 GiB free") != std::string::npos,
          "the start line gives the hot set room: " + line);
}

// A part placed after the plan (the row split's bank and workspace) takes the hot set's room, never the chat memory
// owed nor the fixed scratch; the start line counts the card at 24 slots.
void test_part() {
    hb::Card c = card_of(4u, 24u, 8000u * kMiB);  // 24 chats: a pool above the floor owes nothing
    c.free     = 9216u * kMiB;                    // hot set room 5,120 MiB
    check(hb::part_fits(c, 4000u * kMiB) && hb::hot_room_after(c, 4000u * kMiB) == 1120u * kMiB,
          "a part within the hot set room fits and leaves the rest to the set");
    check(!hb::part_fits(c, 5200u * kMiB) && hb::hot_room_after(c, 5200u * kMiB) == 0u,
          "a part past the hot set room is refused: the scratch stays");
    check(!hb::part_fits(c, 10000u * kMiB), "a part past free memory is refused");
    hb::Card owes  = card_of(4u, 24u, 0u);
    owes.chat_held = owes.chat_floor - 1000u * kMiB;  // 1,000 MiB owed
    owes.free      = 9216u * kMiB;
    check(!hb::part_fits(owes, 4200u * kMiB) && hb::part_fits(owes, 4000u * kMiB),
          "the chat memory owed stays out of the part's reach");
    const std::string line = hb::part_text(c, "row split", 4000u * kMiB, 24u);
    check(line.find("row split 3.91 GiB of 9.00 GiB free at 24 slots") != std::string::npos &&
              line.find("hot set room 1.09 GiB (5.00 GiB without it)") != std::string::npos,
          "the line counts the part, the slots and both hot set rooms: " + line);
}

// A card of `free_bytes`: alloc_hbm gives a block when it fits in what is not held.
struct FakeDev {
    uint64_t free_bytes = 0u;
    uint64_t held       = 0u;
    uint32_t calls      = 0u;

    ::ge::HbmAlloc alloc_hbm(uint64_t bytes, std::string*) {
        ++calls;
        ::ge::HbmAlloc a{};
        if (bytes == 0u || held + bytes > free_bytes) return a;
        held += bytes;
        a.dev_va = 0x1000u;
        a.bytes  = bytes;
        return a;
    }
    void free_hbm(::ge::HbmAlloc& a) {
        held -= a.bytes;
        a = ::ge::HbmAlloc{};
    }
};

void test_probe() {
    FakeDev dev{10000u * kMiB};
    check(hb::probe_free(dev) == 9984u * kMiB, "probe finds the free memory to 64 MiB");
    check(dev.held == 0u && dev.calls <= 20u, "probe frees every block, few calls");
    FakeDev none{0u};
    check(hb::probe_free(none) == 0u, "a full card probes 0");
}

void test_reserve() {
    check(dsv::hot_fp8_reserve_bytes(false, true, 0u) == 4096u * kMiB, "auto without the switch: today's 4 GiB");
    check(dsv::hot_fp8_reserve_bytes(false, true, 5096u * kMiB) == 5096u * kMiB, "auto with the switch: the guard");
    check(dsv::hot_fp8_reserve_bytes(false, false, 5096u * kMiB) == 3584u * kMiB, "a set budget keeps 3.5 GiB");
    check(dsv::hot_fp8_reserve_bytes(true, true, 5096u * kMiB) == 512u * kMiB, "the drafter keeps 512 MiB");
}

}  // namespace

int main() {
    test_switch();
    test_floor_bytes();
    test_order();
    test_texts();
    test_probe();
    test_reserve();
    test_part();
    std::printf("test_dsv41_hot_budget: %d checks, %d failures\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
