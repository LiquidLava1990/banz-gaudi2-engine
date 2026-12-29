// CTest test_core_command_pool: programs in the card's command memory (banz/core/command_pool.hpp), first the rule and
// the gauge on their own, then DirectScalCard on a recording card whose hbm_shared is nearly full: a program that must
// stay on the card is refused with a line and a counter, one that may leave goes to host memory with a line, and with
// room left the only new thing is the gauge. No card.
#include "banz/core/command_pool.hpp"
#include "banz/core/launch_room.hpp"
#include "recording_card.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace {

using banz::core::CommandPoolUse;
using banz::core::CommandPoolWatch;
using banz::core::ProgramHome;
using banz::core::ProgramPlace;

constexpr uint64_t kMiB = 1ULL << 20;
int g_checks = 0, g_failures = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (ok) return;
    ++g_failures;
    std::fprintf(stderr, "FAIL %s\n", what.c_str());
}

std::string text_of(std::FILE* f) {
    std::rewind(f);
    std::string s;
    for (int c = std::fgetc(f); c != EOF; c = std::fgetc(f)) s.push_back(static_cast<char>(c));
    return s;
}

uint32_t lines_with(const std::string& text, const std::string& part) {
    uint32_t n = 0u;
    for (size_t at = text.find(part); at != std::string::npos; at = text.find(part, at + 1u)) ++n;
    return n;
}

void the_rule() {
    std::FILE*       f = std::tmpfile();
    CommandPoolWatch w(f);
    w.open("module 3");
    uint32_t   hosts = 0u;
    const auto full = [] { return false; };
    const auto host = [&] { return ++hosts, true; };
    const auto place = [&](ProgramHome h, auto card) { return banz::core::place_program(w, "copy", 1792u, h, card, host); };
    check(place(ProgramHome::kCardOnly, [] { return true; }) == ProgramPlace::kCard && w.refused("copy") == 0u, "room: card");
    for (int i = 0; i < 5; ++i) check(place(ProgramHome::kCardOnly, full) == ProgramPlace::kNone, "card only, full: refused");
    check(hosts == 0u && w.refused("copy") == 5u && w.to_host("copy") == 0u, "card only never asks for host memory");
    check(place(ProgramHome::kCardFirst, full) == ProgramPlace::kHost && w.to_host("copy") == 1u, "card first, full: host memory");
    const std::string text = text_of(f);
    check(lines_with(text, "refused, card memory only") == 3u, "refusals print at 1, 2 and 4");
    check(lines_with(text, "module 3 full: copy (1792 bytes) went to host memory, 1 times") == 1u, "the move prints its line");
    std::fclose(f);
}

void the_gauge() {
    std::FILE*       f = std::tmpfile();
    CommandPoolWatch w(f);
    w.open("module 0");
    const auto at = [&](uint64_t used, uint64_t kept = 0u) {
        return w.note_use(CommandPoolUse{224u * kMiB, 20u * kMiB - used - kept, 204u * kMiB, kept});
    };
    check(at(0u), "start prints");
    check(!at(kMiB), "5 percent: no line");
    check(at(2u * kMiB) && !at(3u * kMiB), "10 percent prints once");
    check(!at(3u * kMiB, 10u * kMiB), "buffers kept for reuse are no use");
    check(at(9u * kMiB) && !at(8u * kMiB) && !at(9u * kMiB), "a jump to 45 percent is one line, going back none");
    check(at(20u * kMiB), "full prints");
    check(lines_with(text_of(f), "\n") == 4u, "4 lines in all");
    w.open("module 0");
    check(at(0u), "a card opened again starts again");
    std::fclose(f);
}

ge::TpcLaunchParams small_launch() {
    ge::TpcLaunchParams p{};
    p.kernel_text_hbm_va = 0x1001000020000000ULL;
    p.small_vlm          = true;
    p.code_hash          = 7u;
    for (int d = 0; d < 5; ++d) p.grid_size[d] = p.box_size[d] = 1u;
    p.tensors = {ge::make_tpc_tensor_2d(0x1001010000000000ULL, ge::kTpcDtBf16, 128u, 1u, false)};
    return p;
}

void a_card(bool room) {
    ge::DirectScalCard card;
    recording_card::open(card);
    const std::string kind = room ? "room: " : "full: ";
    if (!room) recording_card::Card::get().fill("hbm_shared");
    const std::vector<uint8_t> img(1792u, 0u);
    std::string                err;
    ge::PreparedLaunch         copy, tpc;
    const bool placed = card.prepare_card_image("copy program", img, ge::kScalGroupEdma, copy, &err);
    check(placed == room && copy.valid() == room, kind + "copy program " + err);
    check(card.command_pool_watch().refused("copy program") == (room ? 0u : 1u), kind + "first refusal of the copy program");
    ge::PreparedLaunch edma, vec;
    check(card.prepare_card_image("copy program", img, ge::kScalGroupEdma, edma, &err, ProgramHome::kCardFirst) == room,
          kind + "a copy program stays on the card whatever its caller allows");
    check(card.prepare_card_image("start signal", img, ge::kScalGroupTpc, vec, &err, ProgramHome::kCardFirst) &&
              vec.in_host_pool == !room, kind + "a vector program may go to host memory");
    err.clear();
    check(card.prepare_tpc_launch(small_launch(), tpc, &err) && tpc.in_host_pool == !room, kind + "vector program " + err);
    check(card.command_pool_watch().to_host("PreparedLaunch TPC") == (room ? 0u : 1u), kind + "vector programs in host memory");
    void*                            buf = nullptr;
    ge::ChainSlabAllocator::Block    blk;
    uint64_t                         va = 0ULL;
    uint32_t                         core = 0u;
    check(card.alloc_hbm_shared_qman(4096u, buf, blk, va, core, &err) == room, kind + "queue buffer");
    check(card.command_pool_watch().refused("queue buffer") == (room ? 0u : 1u), kind + "refusals of the queue buffer");
}

// Both memories full: the refusal says so, and a kept launch cache drops its oldest plans until the launch fits. With
// nothing left to drop the step fails with its reason, the next step starts over, and nothing stays refused for good
// (cq36, 12-26: one refused launch ended every later step of a two card start).
void both_full() {
    ge::DirectScalCard card;
    recording_card::open(card);
    auto& pools = recording_card::Card::get();
    pools.fill("hbm_shared");
    pools.fill("host_shared");
    uint32_t               plans = 3u, drops = 0u, prepares = 0u;
    ge::PreparedLaunch     pl;
    banz::core::LaunchRoom room;
    const auto prepare = [&](std::string* err) { return ++prepares, card.prepare_tpc_launch(small_launch(), pl, err); };
    const auto drop    = [&] {
        if (plans == 0u) return banz::core::DropResult::kEmpty;
        --plans;
        if (++drops == 2u) pools.make_room("host_shared");
        return banz::core::DropResult::kDropped;
    };
    check(room.place(prepare, drop) && pl.valid() && drops == 2u && plans == 1u, "both full: two plans make room");
    check(!room.start_over() && room.why().empty(), "both full: a launch that fits leaves no refusal");
    pools.fill("host_shared");
    check(!room.place(prepare, drop) && plans == 0u, "both full, nothing left: refused");
    check(room.why().find("PreparedLaunch TPC") != std::string::npos, "the refusal has its reason: " + room.why());
    const uint32_t before = prepares;
    check(!room.place(prepare, drop) && prepares == before, "the rest of a refused step asks no more");
    pools.make_room("host_shared");
    check(room.start_over() && !room.start_over(), "the next step starts over, once");
    check(room.dropped() == 3u && room.at_doubling(0u, 1u) && room.at_doubling(1u, 3u) && !room.at_doubling(2u, 3u), "the drops are counted");
    check(room.place(prepare, drop) && pl.valid(), "after the start over launches are placed again");
}

// A launch that cannot be built (no open card, a bad kernel) is no lack of room: nothing is dropped for it.
void not_for_room() {
    uint32_t               drops = 0u;
    banz::core::LaunchRoom room;
    const bool ok = room.place([](std::string* err) { return *err = "DirectScalCard is not open", false; },
                               [&] { return ++drops, banz::core::DropResult::kDropped; });
    check(!ok && drops == 0u && room.why() == "DirectScalCard is not open", "another fault drops nothing");
    check(!room.start_over(), "another fault starts nothing over");
}

void the_words() {
    std::FILE*       f = std::tmpfile();
    CommandPoolWatch w(f);
    w.open("module 5");
    const auto no = [] { return false; };
    (void)banz::core::place_program(w, "vector", 17920u, ProgramHome::kCardFirst, no, no);
    check(lines_with(text_of(f), "refused, card and host memory full") == 1u, "a refusal by both memories names both");
    std::fclose(f);
}

}  // namespace

int main() {
    the_rule();
    the_gauge();
    a_card(true);
    a_card(false);
    both_full();
    not_for_room();
    the_words();
    std::printf("test_core_command_pool: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
