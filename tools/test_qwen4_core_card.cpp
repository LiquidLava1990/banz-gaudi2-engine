// SPDX-License-Identifier: Apache-2.0
// test_qwen4_core_card: the one card runner's start of the core serve loop (serve_engine in banz_qwen4_core_engine.hpp)
// on a recording engine, no card, against the list of the runner's own loop, recorded from its callbacks at
// d709ad200281 before they were deleted (tools/data/qwen4_card_own_loop_calls.txt). Lone chats: the same calls in the
// same order. Chats together: the same tokens for each of them, no row out of place, and as many checks and plain steps
// as the own loop or fewer. Then what the list cannot hold: pictures, a drafter ring that starts cold, long chats, the
// commands, the switches, a dry start.
#include "banz_qwen4_core_engine.hpp"
#include "test_qwen4_fake_engine.hpp"

#include <fstream>

namespace {

namespace cq = banz_qwen4_core_serve;
using namespace fake_q4;
using Rec   = Engine<>;
using Lines = std::vector<std::string>;

int  g_fails = 0;
void check(bool ok, const std::string& what) {
    if (ok) return;
    ++g_fails;
    std::printf("FAIL %s\n", what.c_str());
}

int serve(Rec& e, p3::StdioJsonlChannel& ch, fake_tp::Lines& in) {
    const fake_tp::AsStdin as(in);
    return cq::serve_engine(e, ch, kVocab, "m");
}
Lines core_lines(const Case& c, Rec& e) {
    return run_case<Rec>(c, e, [&e, &c](p3::StdioJsonlChannel& ch, fake_tp::Lines& in) {
        check(serve(e, ch, in) == 0, c.name + ": the loop ended with an error");
    });
}
Lines frames_of(Rec& e, const fake_tp::Waves& w) {
    return fake_tp::run_waves(w, [&e](p3::StdioJsonlChannel& ch, fake_tp::Lines& in) { check(serve(e, ch, in) == 0, "the loop ended with an error"); });
}

size_t count(const Lines& lines, const std::string& part) {
    return size_t(std::count_if(lines.begin(), lines.end(), [&part](const std::string& l) { return l.find(part) != std::string::npos; }));
}

std::map<std::string, Lines> recorded(const std::string& file) {
    std::map<std::string, Lines> out;
    std::ifstream                in(file);
    Lines*                       at = nullptr;
    for (std::string l; std::getline(in, l);) {
        if (l.rfind("## ", 0u) == 0u) at = &out[l.substr(3u)];
        else if (at != nullptr) at->push_back(l);
    }
    return out;
}

// Two calls of the own loop the core loop has no need of go from its list: the settle of a check its chat ended inside
// (the seat is reset or restored next), and a second draft of the block a fused cycle left (near the token limit it
// took the two call form and drafted again; the core loop checks the block it has).
Lines without_spare_calls(const Lines& own) {
    const auto is = [&own](size_t i, const char* what) { return i < own.size() && own[i].rfind(what, 0u) == 0u; };
    Lines      out;
    for (size_t i = 0u; i < own.size(); ++i) {
        const bool settle = is(i, "keep") && is(i + 1u, "trim");
        const bool again  = i > 0u && is(i - 1u, "cycle") && is(i, "draft") && is(i + 1u, "check");
        if (!settle && !again) out.push_back(own[i]);
    }
    return out;
}
// The own loop's list has no steering (it set the values in place).
Lines without_steering(Lines l) {
    l.erase(std::remove_if(l.begin(), l.end(), [](const std::string& s) { return s.rfind("steer ", 0u) == 0u; }), l.end());
    return l;
}
Lines tokens_of(const Lines& lines) {
    Lines out;
    for (const std::string& l : lines) {
        if (l.rfind("> ", 0u) == 0u) out.push_back(l);
    }
    return out;
}

bool sent_line(const Lines& lines, const Chat& c) {
    std::string want = "> " + std::to_string(c.id) + ":";
    for (const int32_t t : reply_all(c)) want += " " + std::to_string(t);
    return count(lines, want) == 1u;
}

void same_calls(const Case& c, const Lines& own, const Lines& core) {
    const Lines want = without_spare_calls(own);
    size_t      at   = 0u;
    while (at < want.size() && at < core.size() && want[at] == core[at]) ++at;
    check(want == core, c.name + ": line " + std::to_string(at) + ": own loop '" + (at < want.size() ? want[at] : "none") + "', core loop '" +
                            (at < core.size() ? core[at] : "none") + "' (" + std::to_string(want.size()) + " and " +
                            std::to_string(core.size()) + " lines)");
}

// Chats together: no more plain steps than the own loop beyond a few, which take drafters and cost most ("long" may:
// without the long rule both chats write plain while both write, and here they start together a step earlier).
void fewer_calls(const Case& c, const Lines& own, const Lines& core) {
    const size_t was = count(own, "write"), now = count(core, "write");
    if (c.name != "long") check(now <= was + 2u, c.name + ": " + std::to_string(now) + " plain steps, the own loop " + std::to_string(was));
    check(core.size() <= own.size() + own.size() / 10u + 3u,
          c.name + ": " + std::to_string(core.size()) + " calls, the own loop " + std::to_string(own.size()));
}

void against_the_list(const std::string& file) {
    const auto list = recorded(file);
    for (const Case& c : cases()) {
        const auto own = list.find(c.name);
        if (own == list.end()) {
            check(false, c.name + ": not in the list");
            continue;
        }
        Rec         e;
        const Lines core = core_lines(c, e);
        check(e.bad == 0u, c.name + ": " + std::to_string(e.bad) + " rows out of place");
        check(tokens_of(own->second) == tokens_of(core), c.name + ": tokens differ");
        if (!c.together) same_calls(c, own->second, without_steering(core));
        else fewer_calls(c, own->second, core);
        std::printf("%-24s own loop: %4zu calls (%zu checks, %zu writes), core loop: %4zu (%zu, %zu)\n", c.name.c_str(), own->second.size(),
                    count(own->second, "check") + count(own->second, "cycle"), count(own->second, "write"), core.size(),
                    count(core, "check") + count(core, "cycle"), count(core, "write"));
    }
}

// A saved prefix without a ring, much longer than any with one: the chat takes it; with BANZ_DF2_COLD_RING its drafter
// starts on an empty ring and drafts, else it writes without one.
void cold_ring() {
    for (const bool on : {false, true}) {
        const std::string what = on ? "cold ring" : "no cold ring";
        Rec               e;
        const Chat        first = {1u, prompt(1010, 6000u), 5u}, second = {2u, prompt(1010, 6200u), 60u};
        (void)frames_of(e, {{line_of(first)}});
        for (auto& [id, s] : e.prefix_cache.saved) s.ring = false;
        if (!on) ::unsetenv("BANZ_DF2_COLD_RING");
        const Lines frames = frames_of(e, {{line_of(second)}});
        live_env();
        check(sent(frames, 2u) == reply_all(second), what + ": tokens differ");
        check(count(e.calls, "restore s0 6000") == 1u && count(e.calls, "restore s0 6000 ring") == 0u, what + ": the prefix");
        check(count(e.calls, "cold ring s0 @6000") == (on ? 1u : 0u), what + ": the ring's start");
        const size_t at = size_t(std::find(e.calls.begin(), e.calls.end(), "restore s0 6000") - e.calls.begin());
        const Lines  after(e.calls.begin() + std::ptrdiff_t(std::min(at, e.calls.size())), e.calls.end());
        check((count(after, "cycle") > 3u) == on && e.bad == 0u, what + ": " + std::to_string(count(after, "cycle")) + " cycles");
    }
}

// Two chats past BANZ_BDF2_MAX_KV: together they draft only by the long rule.
void long_chats() {
    for (const bool on : {false, true}) {
        const std::string what = on ? "long rule" : "no long rule";
        Rec               e;
        const Case        c{what, {{1u, prompt(1010, 6000u), 90u}, {2u, prompt(1017, 7000u), 90u}}, true, on ? "long rule" : ""};
        const Lines       lines = core_lines(c, e);
        for (size_t i = 0u; i < 2u; ++i) check(sent_line(lines, c.chats[i]), what + ": tokens differ");
        const size_t pairs = size_t(std::count_if(lines.begin(), lines.end(), [](const std::string& l) {
            return l.rfind("check s0", 0u) == 0u && l.find(" s1 ") != std::string::npos;
        }));
        check(on ? pairs >= 3u : pairs == 0u, what + ": " + std::to_string(pairs) + " checks of both");
        check(e.bad == 0u, what + ": rows out of place");
    }
}

void commands() {
    Rec        e;
    Chat       own   = {5u, prompt(1002, 40u), 60u};
    const Chat plain = {6u, prompt(1002, 300u), 60u};
    own.extra        = ",\"levers\":{\"prefill_chunk\":512}";
    const Lines f    = frames_of(e, {{"{\"cmd\":\"get_levers\"}"}, {line_of(own)}, {line_of(plain)},
                                     {"{\"cmd\":\"evict_slot\",\"checkpoint_id\":1,\"cmd_seq\":3}"}});
    check(count(f, "{\"event\":\"levers\",\"levers\":{\"fake\":1}}") == 1u, "get_levers is not answered");
    check(sent(f, 5u).empty() && count(f, "levers of the start") == 1u, "a request's own levers are not refused");
    check(sent(f, 6u) == reply_all(plain), "after the refusal: tokens differ");
    check(count(f, "\"event\":\"slot_evicted\",\"checkpoint_id\":1,\"evicted\":1") == 1u, "the eviction");
}

// A switch value the start does not take stops it before a chat.
void switches() {
    const std::pair<const char*, const char*> bad[] = {{"BANZ_CORE_READ_BATCH", "on"}, {"BANZ_CORE_DRAFT_ROWS", "4:4,2:3"}, {"BANZ_CORE_RW_ORDER", "sideways"}};
    for (const auto& [k, v] : bad) {
        ::setenv(k, v, 1);
        Rec                  e;
        p3::StdioJsonlChannel ch{};
        fake_tp::Lines       none;
        none.close();
        FILE* const out = std::tmpfile();
        ch.bind_file(out, false);
        check(serve(e, ch, none) == 2, std::string(k) + "=" + v + " is not refused");
        std::fclose(out);
        ::unsetenv(k);
    }
    check(cq::loop_refused(nullptr).empty() && cq::loop_refused("").empty() && cq::loop_refused("1").empty(), "loop switch: 1 or unset");
    check(cq::loop_refused("0") == "BANZ_CORE_SERVE_LOOP=0: this runner has only the core loop (1 or unset)", "loop switch: 0 is not refused");
}

// A dry start answers with its made up reply, saves the prompt and takes it back.
void dry_start() {
    const Chat  c{7u, prompt(1002, 40u), 20u};
    const Lines f = fake_tp::run_waves({{line_of(c)}, {"{\"cmd\":\"get_levers\"}"}}, [](p3::StdioJsonlChannel& ch, fake_tp::Lines& in) {
        const fake_tp::AsStdin as(in);
        check(cq::serve_dry(ch, "m", 1u, "high", "{\"dry\":1}", 4u, kVocab) == 0, "dry: the loop ended with an error");
    });
    check(sent(f, 7u) == std::vector<int32_t>{p3::kQwen4ThinkOpenTokId, 760, p3::kQwen4ThinkCloseTokId, 11751, kEnd}, "dry: the reply");
    check(count(f, "\"levers\":{\"dry\":1}") == 1u, "dry: get_levers");
}

// BANZ_VISION=1 (read once a process, so a run of its own): a chat's pictures reach the card before its first piece, no
// saved prefix holds their rows, a span that does not fit is refused and the chat after it is served.
void pictures() {
    const std::string digest(64u, 'a');
    const auto image = [&](const char* grid) {
        return ",\"images\":[{\"digest\":\"" + digest + "\",\"pixels_path\":\"\",\"start\":10,\"len\":4," + grid + "}]";
    };
    Chat bad = {3u, prompt(1002, 40u), 20u}, seen = {4u, prompt(1002, 40u), 20u};
    const Chat plain = {5u, prompt(1002, 40u), 20u};
    bad.extra  = image("\"grid_h\":3,\"grid_w\":4");
    seen.extra = image("\"grid_h\":4,\"grid_w\":4");
    Rec         e;
    const Lines f = frames_of(e, {{line_of(bad)}, {line_of(seen)}, {line_of(plain)}});
    check(sent(f, 3u).empty() && count(f, "grid_h and grid_w must be positive and even") == 1u, "pictures: a bad grid is not refused");
    check(sent(f, 4u) == reply_all(seen) && sent(f, 5u) == reply_all(plain), "pictures: tokens differ");
    const auto at = [&](const std::string& what) { return size_t(std::find(e.calls.begin(), e.calls.end(), what) - e.calls.begin()); };
    check(count(e.calls, "pictures ") == 1u && at("pictures 1 s0") < size_t(std::find_if(e.calls.begin(), e.calls.end(),
              [](const std::string& l) { return l.rfind("read ", 0u) == 0u; }) - e.calls.begin()), "pictures: not on the card before the first piece");
    check(count(e.calls, "save s0 40") == 1u && count(e.calls, "restore ") == 0u && e.bad == 0u, "pictures: a prefix holds their rows");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) return (std::printf("usage: %s <own loop's calls>|pictures\n", argv[0]), 2);
    live_env();
    if (std::string_view(argv[1]) == "pictures") {
        ::setenv("BANZ_VISION", "1", 1);
        pictures();
        std::printf("%s test_qwen4_core_card pictures: %d failures\n", g_fails == 0 ? "PASS" : "FAIL", g_fails);
        return g_fails == 0 ? 0 : 1;
    }
    against_the_list(argv[1]);
    cold_ring();
    long_chats();
    commands();
    switches();
    dry_start();
    std::printf("%s test_qwen4_core_card: %d failures\n", g_fails == 0 ? "PASS" : "FAIL", g_fails);
    return g_fails == 0 ? 0 : 1;
}
