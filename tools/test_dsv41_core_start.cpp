// test_dsv41_core_start: the pieces of the DeepSeek runner's BANZ_CORE_SCHED start (core_start in banz_dsv41_serve.hpp and
// the common banz/core/sched_mode.hpp). The start itself is tested through the real entry in cmake/wp3_sched.cmake;
// here: every mode value, the switch for each mode, the loop settings from the MTP switches, the plan count, the
// core KV pool copy beside the switch.
#include "banz_dsv41_serve.hpp"

#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <functional>
#include <cstdlib>
#include <string>

namespace {

namespace st = banz::dsv41::core_start;
namespace cs = banz::core::sched;

int g_failed = 0;

void check(bool ok, const std::string& what) {
    if (!ok) ++g_failed;
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
}

void set(const char* name, const char* value) {
    if (value == nullptr) {
        ::unsetenv(name);
    } else {
        ::setenv(name, value, 1);
    }
}

void check_modes() {
    const struct {
        const char* value;
        bool        read;
        cs::Mode    mode;
    } cases[] = {{nullptr, true, cs::Mode::kOff}, {"", true, cs::Mode::kOff},        {"off", true, cs::Mode::kOff},
                 {"0", true, cs::Mode::kOff},     {"shadow", true, cs::Mode::kShadow}, {"on", true, cs::Mode::kOn},
                 {"1", true, cs::Mode::kOn},      {"shadw", false, cs::Mode::kOff},  {"ON", false, cs::Mode::kOff}};
    for (const auto& c : cases) {
        set("BANZ_CORE_SCHED", c.value);
        cs::Mode          mode = cs::Mode::kOn;
        std::string       err;
        const bool        read = cs::read_start_mode("test", nullptr, mode, err);
        const std::string name = c.value == nullptr ? "unset" : "'" + std::string(c.value) + "'";
        const bool named = c.read ? err.empty() : err.find(c.value) != std::string::npos && err.find("shadow") != std::string::npos;
        check(read == c.read && (!c.read || mode == c.mode) && named,
              "BANZ_CORE_SCHED " + name + (c.read ? std::string(" reads as ") + cs::mode_name(c.mode) : " stops the start: " + err));
    }
    set("BANZ_CORE_SCHED", nullptr);
}

void check_switches() {
    const banz::dsv41::sched::SchedConfig cfg{};
    for (const cs::Mode mode : {cs::Mode::kOff, cs::Mode::kShadow, cs::Mode::kOn}) {
        st::TraceCount trace;
        std::string    err;
        const auto     k = st::make_switch(mode, cfg, st::loop_settings(2048u), trace, err);
        check((k != nullptr) == (mode != cs::Mode::kOff) && err.empty(),
              std::string("mode ") + cs::mode_name(mode) + (mode == cs::Mode::kOff ? " makes no switch" : " makes a switch"));
    }
}

void check_loop_settings() {
    set("BANZ_DSV41_MTP_PREFILL_GATE", nullptr);
    set("BANZ_DSV41_MTP_MAX_SLOTS", nullptr);
    auto l = st::loop_settings(1536u);
    check(l.launch_rows == 1536u && l.drafts_beside && l.mtp_max == 0u && l.full_piece_every == 0u,
          "no MTP switches: the loop's row cap, drafts beside prompts, no drafting cap");
    set("BANZ_DSV41_MTP_PREFILL_GATE", "1024");
    set("BANZ_DSV41_MTP_MAX_SLOTS", "6");
    l = st::loop_settings(0u);
    check(l.launch_rows == 0u && !l.drafts_beside && l.mtp_max == 6u, "a prefill gate stops drafts beside, a cap of 6");
    set("BANZ_DSV41_MTP_PREFILL_GATE", "0");
    set("BANZ_DSV41_MTP_MAX_SLOTS", "six");
    l = st::loop_settings(0u);
    check(l.drafts_beside && l.mtp_max == 0u, "gate 0 and a cap that is no number read as the loop reads them (off)");
    set("BANZ_DSV41_MTP_PREFILL_GATE", nullptr);
    set("BANZ_DSV41_MTP_MAX_SLOTS", nullptr);
}

void check_plan_count() {
    st::TraceCount trace;
    trace.line("{\"ev\":\"config\"}");
    trace.line("{\"ev\":\"plan\",\"dec\":[]}");
    trace.line("{\"ev\":\"token\",\"slot\":0}");
    trace.line("{\"ev\":\"plan\",\"dec\":[0,1,5]}");
    check(trace.plans() == 2u, "the trace counts the plan lines only (2 of 4 lines)");
}


// Where the core cannot take part (a reason given), on or shadow stops the start naming it; off runs; a misspelt
// value is refused as everywhere.
void check_no_core() {
    const char* why = "only --serve-stdio runs the core scheduler";
    cs::Mode    mode{};
    std::string err;
    for (const char* v : {"on", "shadow", "1"}) {
        set("BANZ_CORE_SCHED", v);
        err.clear();
        check(!cs::read_start_mode("t", why, mode, err) && err.find(why) != std::string::npos &&
                  err.find("BANZ_CORE_SCHED=off") != std::string::npos,
              std::string("BANZ_CORE_SCHED=") + v + " where the core cannot take part stops the start: " + err);
        err.clear();
        check(cs::read_start_mode("t", nullptr, mode, err), std::string(v) + " where the core takes part runs");
    }
    for (const char* v : {"off", "0", ""}) {
        set("BANZ_CORE_SCHED", v);
        check(cs::read_start_mode("t", why, mode, err) && mode == cs::Mode::kOff, std::string("'") + v + "' runs off");
    }
    set("BANZ_CORE_SCHED", "shadw");
    err.clear();
    check(!cs::read_start_mode("t", why, mode, err) && err.find("use off, shadow or on") != std::string::npos,
          "a misspelt value is refused as everywhere: " + err);
    set("BANZ_CORE_SCHED", nullptr);
}


// What a runner's stderr gets while `fn` runs.
std::string stderr_of(const std::function<void()>& fn) {
    std::fflush(stderr);
    const int saved = ::dup(2);
    std::FILE* tmp  = std::tmpfile();
    ::dup2(::fileno(tmp), 2);
    fn();
    std::fflush(stderr);
    ::dup2(saved, 2);
    ::close(saved);
    std::rewind(tmp);
    std::string out;
    for (int c = std::fgetc(tmp); c != EOF; c = std::fgetc(tmp)) out.push_back(char(c));
    std::fclose(tmp);
    return out;
}

// A runner that asks for no line when off prints none then, and still names shadow and on.
void check_quiet_off() {
    cs::Mode    mode{};
    std::string err;
    set("BANZ_CORE_SCHED", nullptr);
    check(stderr_of([&] { cs::read_start_mode("q", nullptr, mode, err, false); }).empty(), "off, asked quiet: no line");
    check(stderr_of([&] { cs::read_start_mode("q", nullptr, mode, err); }).find("BANZ_CORE_SCHED=off") != std::string::npos,
          "off, by default: the line names off");
    set("BANZ_CORE_SCHED", "shadow");
    check(stderr_of([&] { cs::read_start_mode("q", nullptr, mode, err, false); }).find("BANZ_CORE_SCHED=shadow") !=
              std::string::npos,
          "shadow, asked quiet when off: the line still names shadow");
    set("BANZ_CORE_SCHED", nullptr);
}

// The pool copy the start gives the switch (L4 step 4): the serve's own pool on `world` cards. Four cards hold at
// least the owner's floor of 1,638,400 tokens (8 chats of 204,800); a smaller pool gets no copy and the reason.
void check_pool_copy() {
    banz::dsv41::sched::SchedConfig cfg{};
    cfg.max_slots     = 8u;
    cfg.max_positions = 204800u;
    for (const uint64_t tokens : {uint64_t(1638400u), uint64_t(8u) * 163840u}) {
        st::TraceCount trace;
        std::string    err;
        const auto     k = st::make_switch(cs::Mode::kShadow, cfg, st::loop_settings(2048u), trace, err);
        if (k == nullptr) return check(false, "shadow makes a switch: " + err);
        const bool floor = tokens >= 1638400u;
        check(st::attach_pool(*k, 4u, tokens, err) == floor && (k->pool_stats() != nullptr) == floor &&
                  (floor ? err.empty() : err.find("1638400") != std::string::npos),
              "four cards, a pool of " + std::to_string(tokens) + " tokens: " +
                  (floor ? "the copy is asked" : "no copy, the reason: " + err));
    }
    banz::dsv41::sched::SchedConfig one = cfg;
    one.max_slots                       = 1u;
    st::TraceCount trace;
    std::string    err;
    const auto     k = st::make_switch(cs::Mode::kOn, one, st::loop_settings(2048u), trace, err);
    check(k != nullptr && st::attach_pool(*k, 1u, 204800u, err) && k->pool_stats() != nullptr,
          "one card, no floor: the copy is asked beside on too (" + err + ")");
    if (k == nullptr) return;
    // After each request: the step and plan counts, then the switch report with the pool copy's counts (a run
    // shorter than the switch's report interval still shows them).
    const std::string line = st::request_line(3u, 2u, *k);
    check(line.find("[CORE-SCHED] steps=3 asked=2 ") == 0u && line.find("pool: asks 0, chats 0") != std::string::npos,
          "the request line carries the pool counts: " + line);
}

} // namespace

int main() {
    check_modes();
    check_switches();
    check_loop_settings();
    check_plan_count();
    check_no_core();
    check_quiet_off();
    check_pool_copy();
    std::printf("%s: %d failed\n", g_failed == 0 ? "PASS" : "FAIL", g_failed);
    return g_failed == 0 ? 0 : 1;
}
