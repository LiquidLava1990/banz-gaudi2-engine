// CTest core_cg_watch: a completion that never comes is named (core/cg_watch.hpp, lane livehang 12-24). Live DeepSeek
// release 3 hung once on "CG timeout waiting for target=1783617 current=1783614" of rank 3 and nothing said which chain
// held the missing completions or where the other cards stood. The line must name:
//   the submit that holds completion current + 1 (kind, address, ops, its completion range), the submits behind it,
//   every watched card stream's submitted and seen counters and host fence value, and the engine part of the hang
//   report on the same line (so a log filter that keeps one line keeps all of it).
#include "banz/core/cg_watch.hpp"

#include <cstdint>
#include <cstdio>
#include <string>
#include <thread>
#include <vector>

namespace cw = banz::core::cg_watch;

namespace {

int g_fail = 0;

void check(bool ok, const std::string& what, const std::string& line) {
    if (ok) return;
    ++g_fail;
    std::fprintf(stderr, "FAIL %s\n  line: %s\n", what.c_str(), line.c_str());
}

bool has(const std::string& line, const std::string& part) { return line.find(part) != std::string::npos; }

void chain_of_three() {
    cw::reset_for_test();
    cw::tag("launch_chain_async", 0xA0u, 57u);
    cw::note_submit(3u, 0u, 101u, 1u, nullptr);
    cw::tag("launch_chain_async", 0xB0u, 12u);
    cw::note_submit(3u, 0u, 102u, 1u, nullptr);
    cw::tag("launch_chain_async", 0xC0u, 9u);
    cw::note_submit(3u, 0u, 103u, 1u, nullptr);
    cw::note_seen(3u, 0u, 100u);
    const std::string l = cw::timeout_line(3u, 0u, 103u, 100u, "every engine is idle: a completion signal was lost");
    check(l.rfind("[FAULT] cg timeout ", 0) == 0u, "starts with [FAULT] cg timeout", l);
    check(has(l, "mod=3 cg=0 target=103 current=100 short=3"), "counters and short", l);
    check(has(l, "stuck at 101: launch_chain_async id=0xa0 ops=57 completions 101 to 101"), "stuck submit named", l);
    check(has(l, "behind it 2:"), "count of submits behind", l);
    check(has(l, "id=0xb0 ops=12") && has(l, "id=0xc0 ops=9"), "submits behind named", l);
    check(has(l, "engines: every engine is idle: a completion signal was lost"), "engines on the line", l);
    check(l.find('\n') == std::string::npos, "one line", l);
}

void packed_batch() {
    cw::reset_for_test();
    cw::tag("launch_chain_async", 0x10u, 3u);
    cw::note_submit(1u, 0u, 105u, 1u, nullptr);
    cw::tag("launch_chains_batch_async", 0xD0u, 5u);
    cw::note_submit(1u, 0u, 110u, 5u, nullptr);
    const std::string l = cw::timeout_line(1u, 0u, 110u, 107u, "");
    check(has(l, "short=3"), "batch short", l);
    check(has(l, "stuck at 108: launch_chains_batch_async id=0xd0 ops=5 completions 106 to 110"), "batch range", l);
    check(has(l, "behind it 0"), "nothing behind a batch's own tail", l);
    check(has(l, "engines: none"), "no engine part", l);
}

void untagged_and_once() {
    cw::reset_for_test();
    cw::tag("launch_prepared_sync", 0x20u, 1u);
    cw::note_submit(0u, 0u, 11u, 1u, nullptr);
    cw::note_submit(0u, 0u, 12u, 1u, nullptr);  // no tag before it: the first tag is used once only
    const std::string l = cw::timeout_line(0u, 0u, 12u, 11u, "");
    check(has(l, "stuck at 12: ccb id=0x0 ops=0"), "untagged submit is a ccb", l);
}

void older_than_ring() {
    cw::reset_for_test();
    for (uint64_t t = 1u; t <= cw::kRing + 10u; ++t) {
        cw::tag("launch_chain_async", 0x1000u + t, 2u);
        cw::note_submit(2u, 0u, t, 1u, nullptr);
    }
    const std::string l = cw::timeout_line(2u, 0u, cw::kRing + 10u, 3u, "");
    check(has(l, "stuck at 4: not in the last 64 submits"), "a completion older than the ring", l);
}

void all_ranks() {
    cw::reset_for_test();
    std::vector<uint64_t>    fences = {700u, 701u, 702u, 698u};
    std::vector<std::thread> ranks;
    for (uint32_t m = 0u; m < 4u; ++m) {
        ranks.emplace_back([m, &fences] {
            for (uint64_t t = 691u; t <= 701u; ++t) {
                cw::tag("launch_chain_async", 0x100u * (m + 1u) + t, 4u);
                cw::note_submit(m, 0u, t, 1u, &fences[m]);
            }
            cw::note_seen(m, 0u, m == 3u ? 698u : 701u);
        });
    }
    for (std::thread& t : ranks) t.join();
    const std::string l = cw::timeout_line(3u, 0u, 701u, 698u, "busy engines:\nTPC 3 busy\nMME 1 busy");
    for (uint32_t m = 0u; m < 4u; ++m) {
        const std::string want = "mod" + std::to_string(m) + " cg0 sub=701 seen=" + (m == 3u ? "698" : "701") +
                                 " fence=" + std::to_string(fences[m]);
        check(has(l, want), "rank " + std::to_string(m) + " counters (" + want + ")", l);
    }
    check(has(l, "last=launch_chain_async id=0x3bd ops=4"), "a rank's last launch", l);
    check(has(l, "engines: busy engines: | TPC 3 busy | MME 1 busy"), "engine lines flattened", l);
}

void more_streams_than_room() {
    cw::reset_for_test();
    for (uint32_t m = 0u; m < cw::kStreams + 4u; ++m) cw::note_submit(m % 8u, m / 8u, 5u, 1u, nullptr);
    const std::string l = cw::timeout_line(3u, 4u, 9u, 5u, "");
    check(has(l, "mod=3 cg=4") && has(l, "not watched"), "a stream past the room is not watched, no crash", l);
}

// Lane hangcause 12-24: the next hang must say whether the stuck submit's bytes crossed the CCB ring end and whether
// one thread wrote the stream. Each submit notes its ring place (start byte index, length, ring size) and its writer.
void ring_place() {
    cw::reset_for_test();
    cw::note_submit(5u, 0u, 201u, 1u, nullptr, {65024u, 256u, 65536u});
    cw::note_submit(5u, 0u, 202u, 1u, nullptr, {65280u, 512u, 65536u});  // 256 bytes before the end, 256 after
    cw::note_submit(5u, 0u, 203u, 1u, nullptr, {65792u, 256u, 65536u});
    const std::string l = cw::timeout_line(5u, 0u, 203u, 201u, "");
    check(has(l, "stuck at 202: ccb id=0x0 ops=0 completions 202 to 202 at=65280 len=512 wraps"), "stuck place, wraps", l);
    check(has(l, "completions 203 to 203 at=256 len=256 w"), "a submit behind it at its ring offset, no wrap", l);
    check(has(l, "mod5 cg0 sub=203") && has(l, "writers=1 breaks=0"), "one writer, contiguous ring", l);
}

void two_writers_lose_a_packet() {
    // Two threads read the same producer index: both copy to byte 512, the second overwrites the first, both move the
    // completion target. The ring shows the break and the second writer.
    cw::reset_for_test();
    cw::note_submit(6u, 0u, 301u, 1u, nullptr, {0u, 256u, 65536u});
    cw::note_submit(6u, 0u, 302u, 1u, nullptr, {256u, 256u, 65536u});
    cw::note_submit(6u, 0u, 303u, 1u, nullptr, {512u, 256u, 65536u});
    std::thread other([] { cw::note_submit(6u, 0u, 304u, 1u, nullptr, {512u, 256u, 65536u}); });
    other.join();
    const std::string l = cw::timeout_line(6u, 0u, 304u, 303u, "");
    check(has(l, "writers=2 breaks=1"), "second writer and one ring break", l);
}

void unplaced_submit() {
    cw::reset_for_test();
    cw::note_submit(7u, 0u, 11u, 1u, nullptr);
    cw::note_submit(7u, 0u, 12u, 1u, nullptr);
    const std::string l = cw::timeout_line(7u, 0u, 12u, 11u, "");
    check(has(l, "completions 12 to 12 at=? w"), "a submit with no place says so", l);
    check(has(l, "writers=1 breaks=0"), "no place is no break", l);
}

}  // namespace

int main() {
    ring_place();
    two_writers_lose_a_packet();
    unplaced_submit();
    chain_of_three();
    packed_batch();
    untagged_and_once();
    older_than_ring();
    all_ranks();
    more_streams_than_room();
    std::printf("core_cg_watch: %s (%d failed)\n", g_fail == 0 ? "PASS" : "FAIL", g_fail);
    return g_fail == 0 ? 0 : 1;
}
