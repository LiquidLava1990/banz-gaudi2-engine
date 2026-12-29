// SPDX-License-Identifier: Apache-2.0
// test_qwen4_tp_core_card: the TP runner's start of the core serve loop (serve_tp in banz_qwen4_tp_core_card.hpp) on a
// recording cluster, no card. The launches of lone chats against the list of the runner's own loop, recorded from its
// callbacks at b4d66f1c01f1 before they were deleted (tools/data/qwen4_tp_own_loop_calls.txt: a prompt in pieces, a
// second turn from its saved prefix, 1,024 row pieces past 8,192 tokens, a chat that samples, one of one token); then
// what the list cannot hold: several chats, a prefix one rank lacks, the other drafters, refused levers, the levers
// answer, an eviction, the clean up once the last chat leaves.
#include "banz_qwen4_tp_core_card.hpp"
#include "test_qwen4_tp_fake_cluster.hpp"

#include <fstream>

namespace {

namespace cq = banz_qwen4_core_serve;
using namespace fake_tp;

int  g_fails = 0;
void check(bool ok, const std::string& what) {
    if (ok) return;
    ++g_fails;
    std::printf("FAIL %s\n", what.c_str());
}

std::vector<std::string> serve(Cluster& cluster, const Waves& waves, uint32_t seats = 4u) {
    return run_waves(waves, [&cluster, &waves, seats](banz_qwen4_p3::StdioJsonlChannel& ch, Lines& in) {
        AsStdin as(in, true);
        cluster.before_first = [&as, n = waves.front().size()] { as.rest(n); };  // the first chat has its seat, all others of its wave wait
        check(cq::serve_tp(cluster, ch, seats, kVocab, cq::LoopExtras{}) == 0, "the loop ended with an error");
    });
}

// The lines with `part`, for a failure's text.
std::string first_with(const std::vector<std::string>& lines, const std::string& part) {
    std::string out;
    for (const std::string& l : lines) out += l.find(part) != std::string::npos ? "; " + l : "";
    return out;
}

size_t count(const std::vector<std::string>& lines, const std::string& part) {
    return size_t(std::count_if(lines.begin(), lines.end(),
                                [&part](const std::string& l) { return l.find(part) != std::string::npos; }));
}

std::vector<int32_t> tokens(const std::vector<std::string>& frames, uint64_t id) {
    std::vector<int32_t> out;
    const std::string    mine = "\"id\":" + std::to_string(id) + ",";
    for (const std::string& f : frames) {
        const size_t at = f.find("\"tok\":");
        if (at != std::string::npos && f.find(mine) != std::string::npos) out.push_back(std::stoi(f.substr(at + 6u)));
    }
    return out;
}

void same_tokens(const std::vector<std::string>& frames, const std::vector<Chat>& chats, const std::string& what) {
    for (const Chat& c : chats) {
        const auto got = tokens(frames, c.id), want = reply_all(c);
        check(got == want, what + " chat " + std::to_string(c.id) + ": " + std::to_string(got.size()) + " tokens, want " +
                               std::to_string(want.size()));
    }
}

Waves one_by_one(const std::vector<Chat>& chats) {
    Waves w;
    for (const Chat& c : chats) w.push_back({line_of(c)});
    return w;
}

// The launches: the own loop's list. It settled a check its chat ended inside (the seat is reset or restored next, so
// the core loop leaves that call out): the only difference taken.
void same_launches(const std::string& data) {
    std::vector<std::string> want;
    std::ifstream            in(data);
    for (std::string l; std::getline(in, l);) {
        if (l.rfind("#", 0u) == 0u) continue;
        const bool trims = l.rfind("trim templates", 0u) == 0u;
        if (trims && !want.empty() && want.back().rfind("keep", 0u) == 0u) want.pop_back();
        want.push_back(l);
    }
    Cluster    cluster(1u);
    const auto chats = lone_chats();
    same_tokens(serve(cluster, one_by_one(chats)), chats, "lone");
    size_t at = 0u;
    while (at < want.size() && at < cluster.calls.size() && want[at] == cluster.calls[at]) ++at;
    check(want.size() > 50u && want == cluster.calls,
          "launches differ at call " + std::to_string(at) + ": own loop '" + (at < want.size() ? want[at] : "none") +
              "', core loop '" + (at < cluster.calls.size() ? cluster.calls[at] : "none") + "' (" +
              std::to_string(want.size()) + " and " + std::to_string(cluster.calls.size()) + " calls)");
    check(cluster.bad() == 0u, "lone: " + std::to_string(cluster.bad()) + " rows out of place");
    std::printf("launches: %zu calls of the own loop, %zu of the core loop\n", want.size(), cluster.calls.size());
}

// Four chats together: every chat's tokens; each seat reset before it reads; the clean up once, after the last one.
void together() {
    Cluster           cluster(1u);
    std::vector<Chat> chats;
    for (uint64_t i = 0u; i < 6u; ++i) chats.push_back({i + 1u, prompt(1010 + int32_t(i) * 7, 50u + 700u * i)});
    chats[2].temperature = 0.7f;
    Waves w(1u);
    for (const Chat& c : chats) w[0].push_back(line_of(c));
    same_tokens(serve(cluster, w), chats, "together");
    check(cluster.bad() == 0u, "together: " + std::to_string(cluster.bad()) + " rows out of place");
    check(count(cluster.calls, "reset s") == chats.size(), "together: a seat read without its reset");
    check(count(cluster.calls, "trim templates") == 1u && cluster.ranks[0]->step_plans.size() == 4u,
          "together: the clean up ran " + std::to_string(count(cluster.calls, "trim templates")) + " times");
}

// BANZ_CORE_SEATS_BY_READ on this start, whose loop reads prompts in turn: the first chat reads alone, of
// the two that wait then the shorter one takes the next seat; without the switch the one that came first. Same replies.
void seats_by_read() {
    const std::vector<Chat> chats = {{1u, prompt(1010, 5000u)}, {2u, prompt(1017, 3000u)}, {3u, prompt(1024, 70u)}};
    for (const bool on : {false, true}) {
        if (on) setenv("BANZ_CORE_SEATS_BY_READ", "1", 1);
        Cluster    cluster(1u);
        const auto frames = serve(cluster, {{line_of(chats[0]), line_of(chats[1]), line_of(chats[2])}});
        unsetenv("BANZ_CORE_SEATS_BY_READ");
        const std::string what = on ? "seats by read" : "seats by arrival";
        same_tokens(frames, chats, what);
        check(cluster.bad() == 0u, what + ": rows out of place");
        check(count(cluster.calls, on ? "read s1 @0 +70 " : "read s2 @0 +70 ") == 1u, what + ": the shortest chat reads on another seat" + first_with(cluster.calls, " @0 +"));
    }
}

// 9, 12 and 16 writers with prompts still read beside them, on two ranks: every reply right, every seat in place.
void many_rows() {
    for (const uint32_t n : {9u, 12u, 16u}) {
        Cluster cluster(2u);
        for (auto& r : cluster.ranks) r->max_batch = 16u;
        std::vector<Chat> chats;
        for (uint64_t i = 0u; i < n; ++i) chats.push_back({i + 1u, prompt(1010 + int32_t(i) * 7, 60u + 450u * ((i * 5u) % n))});
        Waves w(1u);
        for (const Chat& c : chats) w[0].push_back(line_of(c));
        const std::string what = std::to_string(n) + " chats";
        same_tokens(serve(cluster, w, 16u), chats, what);
        check(cluster.bad() == 0u, what + ": rows out of place");
    }
}

// A refused step names its rows, its seats, the rank and the reason; the chats that come after it are served.
void refused_step() {
    Cluster                 cluster(2u);
    const std::vector<Chat> chats = {{1u, prompt(1010, 50u)}, {2u, prompt(1017, 60u)}, {3u, prompt(1024, 70u)}};
    cluster.ranks[1]->refuse_rows = 2u;
    const auto frames = serve(cluster, {{line_of(chats[0]), line_of(chats[1])}, {line_of(chats[2])}});
    check(count(frames, "forward_decode_batch failed at 2 rows, seats 0 1: rank 1: no room for a launch") == 2u,
          "refused step: its two chats end with the reason");
    same_tokens(frames, {chats[2]}, "after a refused step");
}

// A saved prefix one rank does not hold is read again on every rank; one both hold is restored.
void store_ranks() {
    for (const bool lost : {false, true}) {
        Cluster           cluster(2u);
        const std::string what  = lost ? "store, one rank without it" : "store";
        const Chat        first = {1u, prompt(1003, 900u)};
        (void)serve(cluster, {{line_of(first)}});
        if (lost) cluster.ranks[1]->prefix_cache.saved.clear();
        Chat second = {2u, first.prompt};
        for (const int32_t t : reply_all(first)) second.prompt.push_back(t);
        second.prompt.push_back(301);
        same_tokens(serve(cluster, {{line_of(second)}}), {second}, what);
        check(count(cluster.calls, "restore 900 ring") == (lost ? 0u : 1u), what + ": restores");
        check(cluster.bad() == 0u, what + ": rows out of place");
    }
}

// The other drafters: prompt lookup is the core's suffix index, native MTP proposes, neither has a ring; none: plain.
void other_drafters() {
    for (const std::string mode : {"prompt_lookup", "mtp", "off"}) {
        Cluster cluster(1u);
        cluster.ranks[0]->levers.drafter_mode = mode;
        cluster.ranks[0]->has_mtp_weights     = true;
        const std::vector<Chat> chats = {{1u, prompt(1040, 60u)}, {2u, prompt(1045, 60u)}};
        same_tokens(serve(cluster, one_by_one(chats)), chats, mode);
        const size_t checks = count(cluster.calls, "check 1x"), kept = count(cluster.calls, "keep ");
        check(mode == "off" ? checks == 0u : checks > 3u && kept + 2u >= checks,
              mode + ": " + std::to_string(checks) + " checks, " + std::to_string(kept) + " settled");
        check((count(cluster.calls, "mtp @") > 0u) == (mode == "mtp"), mode + ": the MTP head");
        check(count(cluster.calls, "taps") + count(cluster.calls, "ring") == 0u, mode + ": taps with no ring to read them");
        check(cluster.bad() == 0u, mode + ": rows out of place");
    }
}

// With the early tap overlap off the ring reads the checked rows in a call of its own.
void late_ring() {
    Cluster cluster(1u);
    cluster.ranks[0]->levers.dflash2_early_tap_overlap = false;
    const std::vector<Chat> chats = {{1u, prompt(1040, 60u)}};
    same_tokens(serve(cluster, one_by_one(chats)), chats, "late ring");
    check(count(cluster.calls, "reads") == 0u && count(cluster.calls, "ring +8") > 3u && cluster.bad() == 0u,
          "late ring: the ring did not read the checked rows");
}

// BANZ_CORE_DRAFT_ROWS: several chats check together by the table, the saved prefix brings its ring back, and a table
// that does not parse stops the start.
void rows_by_count() {
    setenv("BANZ_CORE_DRAFT_ROWS", "1:7,2:3,4:4", 1);
    Cluster                 cluster(2u);
    const std::vector<Chat> pair = {{1u, prompt(1040, 900u)}, {2u, prompt(1045, 900u)}};
    same_tokens(serve(cluster, {{line_of(pair[0]), line_of(pair[1])}}), pair, "table");
    Chat again = {3u, pair[0].prompt};
    again.prompt.push_back(301);
    same_tokens(serve(cluster, {{line_of(again)}}), {again}, "table, second turn");
    check(count(cluster.calls, "check 2x3") > 3u && count(cluster.calls, "check 1x7") > 3u, "table: no checks by the table");
    check(count(cluster.calls, "restore 900 ring") == 1u && cluster.bad() == 0u, "table: the saved prefix or its ring");
    setenv("BANZ_CORE_DRAFT_ROWS", "4:4,2:3", 1);
    banz_qwen4_p3::StdioJsonlChannel ch{};
    check(cq::serve_tp(cluster, ch, 4u, kVocab, cq::LoopExtras{}) == 2, "table: a falling count is not refused");
    unsetenv("BANZ_CORE_DRAFT_ROWS");
}

void commands() {
    Cluster    cluster(1u);
    Chat       own    = {5u, prompt(1002, 40u)};
    const Chat plain  = {6u, prompt(1002, 40u)};
    own.extra         = ",\"levers\":{\"prefill_chunk\":512}";
    const auto frames = serve(cluster, {{"{\"cmd\":\"get_levers\"}"},
                                        {line_of(own)},
                                        {line_of(plain)},
                                        {"{\"cmd\":\"evict_slot\",\"checkpoint_id\":1,\"cmd_seq\":3}"}});
    check(count(frames, "{\"event\":\"levers\",\"levers\":{\"fake\":1}}") == 1u, "get_levers is not answered");
    check(tokens(frames, 5u).empty() && count(frames, "levers of the start") == 1u, "a request's own levers are not refused");
    same_tokens(frames, {plain}, "after the refusal");
    check(count(frames, "\"event\":\"slot_evicted\",\"checkpoint_id\":1,\"evicted\":1") == 1u, "the eviction");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) return (std::printf("usage: %s <own loop's calls>\n", argv[0]), 2);
    same_launches(argv[1]);
    together();
    seats_by_read();
    many_rows();
    refused_step();
    store_ranks();
    other_drafters();
    late_ring();
    rows_by_count();
    commands();
    std::printf("%s test_qwen4_tp_core_card: %d failures\n", g_fails == 0 ? "PASS" : "FAIL", g_fails);
    return g_fails == 0 ? 0 : 1;
}
