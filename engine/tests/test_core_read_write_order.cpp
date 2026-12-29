// test_core_read_write_order: the core read and write order (banz/core/read_write_order.hpp, BANZ_CORE_RW_ORDER):
// the rule table W, Q, p, s to k; the order's steps (a piece alone, then k writing steps); the switch by name with a
// misspelt value refused; no model name in the core file.

#include "banz/core/read_write_order.hpp"

#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>

namespace {

namespace crw = banz::core::rw;
using crw::Inputs;
using crw::Rule;
using crw::StepKind;

int g_pass = 0;
int g_fail = 0;

void check(bool ok, const std::string& what) {
    if (ok) {
        ++g_pass;
    } else {
        ++g_fail;
        std::printf("FAIL %s\n", what.c_str());
    }
}

Rule on_rule() {
    Rule r{};
    r.on = true;
    return r;
}

// W, Q, p, s to k: nobody writing or waiting, the share clamps, k_max, the floor, unmeasured costs, one piece prompts.
void test_rule_table() {
    const Rule r = on_rule();
    struct Row { uint32_t w, q; bool short_q; double p, s; uint32_t k; const char* what; };
    const Row rows[] = {
        {0u, 5u, false, 500.0, 60.0, 0u, "nobody writes: no order"},
        {5u, 0u, false, 500.0, 60.0, 0u, "nobody waits: no order"},
        {1u, 7u, false, 500.0, 60.0, 2u, "share 0.125 clamps to 0.2: 500 x 0.25 / 60 = 2.08 to 2"},
        {4u, 4u, false, 200.0, 60.0, 3u, "share 0.5: 200 / 60 = 3.3 to 3"},
        {7u, 1u, false, 500.0, 60.0, 8u, "share 0.875 clamps to 0.5: 8.3 to 8"},
        {7u, 1u, false, 900.0, 60.0, 8u, "k at most k_max 8"},
        {3u, 5u, false, 10.0, 60.0, 1u, "k at least 1"},
        {3u, 5u, false, 0.0, 60.0, 1u, "no piece timed yet: 1"},
        {3u, 5u, false, 500.0, 0.0, 1u, "no writing step timed yet: 1"},
        {7u, 1u, true, 500.0, 60.0, 1u, "a waiting prompt that fits whole in one piece: 1"},
        {2u, 2u, false, 530.0, 90.0, 6u, "14K at 4 chats late: 530 / 90 = 5.9 to 6"},
    };
    for (const Row& x : rows) {
        const uint32_t k = crw::writes_between(r, Inputs{x.w, x.q, x.short_q}, x.p, x.s);
        check(k == x.k, std::string("rule: ") + x.what + " (got " + std::to_string(k) + ")");
    }
    Rule fixed  = on_rule();
    fixed.k_fixed = 3u;
    check(crw::writes_between(fixed, Inputs{1u, 7u, false}, 500.0, 60.0) == 3u, "rule: k fixed 3 holds");
    check(crw::writes_between(fixed, Inputs{0u, 7u, false}, 500.0, 60.0) == 0u, "rule: k fixed, nobody writes: 0");
    Rule hi = on_rule();
    hi.f_hi = 0.3;
    check(crw::writes_between(hi, Inputs{7u, 1u, false}, 500.0, 60.0) == 4u, "rule: f_hi 0.3: 500 x 0.43 / 60 = 3.6 to 4");
    Rule small = on_rule();
    small.k_max = 2u;
    check(crw::writes_between(small, Inputs{7u, 1u, false}, 500.0, 60.0) == 2u, "rule: k_max 2 bounds k");
}

// The order: a waiting prompt reads first, then k writing steps, a piece alone again; nobody waiting keeps writing;
// off is always kMixed (the loop plans as before).
void test_order_steps() {
    crw::Order off{};
    check(off.next(Inputs{4u, 4u, false}) == StepKind::kMixed, "order: off plans as before");
    crw::Order o(on_rule());
    const Inputs mid{2u, 2u, false};
    check(o.next(Inputs{0u, 3u, false}) == StepKind::kMixed, "order: nobody writes: as before");
    check(o.next(Inputs{3u, 0u, false}) == StepKind::kMixed, "order: nobody waits: as before");
    check(o.next(mid) == StepKind::kRead, "order: at start a waiting prompt reads first");
    o.timed(StepKind::kRead, 0u, 600.0, true);
    o.ran(StepKind::kRead);
    check(o.next(mid) == StepKind::kWrite, "order: after a piece the writers write");
    o.timed(StepKind::kWrite, 2u, 100.0, false);
    o.ran(StepKind::kWrite);
    check(o.k_for(mid) == 6u, "order: k from the measured costs: 600 / 100 = 6 (got " + std::to_string(o.k_for(mid)) + ")");
    std::string kinds = "w";
    for (int i = 0; i < 7; ++i) {
        const StepKind k = o.next(mid);
        kinds += k == StepKind::kRead ? 'r' : k == StepKind::kWrite ? 'w' : 'm';
        o.ran(k);
    }
    check(kinds == "wwwwwwrw", "order: 6 writing steps then a piece alone: " + kinds);
    check(o.steps(StepKind::kRead) == 2u && o.steps(StepKind::kWrite) == 7u && o.steps(StepKind::kMixed) == 0u,
          "order: steps counted by kind");
    o.timed(StepKind::kRead, 0u, 200.0, false);
    check(o.piece_ms() == 600.0, "order: a short last piece does not move p once a full piece ran");
    check(o.write_ms(5u) == 100.0 && o.write_ms(1u) == 100.0, "order: an unmeasured writer count takes the nearest");
    o.timed(StepKind::kWrite, 2u, 200.0, false);
    check(o.write_ms(2u) == 125.0, "order: writing costs smoothed (0.75 old + 0.25 new)");
}

void set_env(const char* name, const char* value) {
    if (value == nullptr) {
        unsetenv(name);
    } else {
        setenv(name, value, 1);
    }
}

// The switch: off by default, on by name, k forced 1..8 only with the order on, anything else refused with a reason.
// The rule's two settings by name: "mixed" is off (pieces and writers share a step), "apart" is on.
void test_switch() {
    struct Case { const char* order; const char* k; bool ok; bool on; uint32_t k_fixed; };
    const Case cases[] = {
        {nullptr, nullptr, true, false, 0u}, {"", nullptr, true, false, 0u},  {"0", nullptr, true, false, 0u},
        {"off", nullptr, true, false, 0u},  {"on", nullptr, true, true, 0u}, {"1", nullptr, true, true, 0u},
        {"mixed", nullptr, true, false, 0u}, {"apart", nullptr, true, true, 0u}, {"apart", "1", true, true, 1u},
        {"mixed", "2", false, false, 0u},   {"Apart", nullptr, false, false, 0u},
        {"on", "1", true, true, 1u},        {"on", "4", true, true, 4u},     {"on", "8", true, true, 8u},
        {"On", nullptr, false, false, 0u},  {"yes", nullptr, false, false, 0u}, {"on", "0", false, true, 0u},
        {"on", "9", false, true, 0u},       {"on", "2x", false, true, 0u},   {"on", "-1", false, true, 0u},
        {"off", "2", false, false, 0u},     {nullptr, "2", false, false, 0u},
    };
    for (const Case& c : cases) {
        set_env("BANZ_CORE_RW_ORDER", c.order);
        set_env("BANZ_CORE_RW_ORDER_K", c.k);
        Rule        r{};
        std::string err;
        const bool  ok   = crw::rule_from_env(r, err);
        const std::string what = std::string("switch ") + (c.order ? c.order : "unset") + " k " + (c.k ? c.k : "unset");
        check(ok == c.ok, what + (c.ok ? " accepted" : " refused"));
        check(ok == err.empty(), what + ": a reason exactly when refused");
        if (ok) check(r.on == c.on && r.k_fixed == c.k_fixed, what + ": rule as named");
    }
    set_env("BANZ_CORE_RW_ORDER", nullptr);
    set_env("BANZ_CORE_RW_ORDER_K", nullptr);
    Rule r = on_rule();
    check(crw::start_line(r).rfind("[INFO] core rw_order: on", 0) == 0, "switch: the start line names the order");
}

// No model name in the core file (the guard tools/check_model_names.py holds for the whole core folder).
void test_no_model_names(const std::string& root) {
    std::ifstream in(root + "/engine/include/banz/core/read_write_order.hpp");
    std::stringstream ss;
    ss << in.rdbuf();
    std::string text = ss.str();
    check(!text.empty(), "names: the core file reads");
    for (char& ch : text) ch = char(std::tolower(static_cast<unsigned char>(ch)));
    for (const char* name : {"deepseek", "dsv4", "qwen", "glm"}) {
        check(text.find(name) == std::string::npos, std::string("names: no '") + name + "' in the core file");
    }
}

}  // namespace

int main(int argc, char** argv) {
    test_rule_table();
    test_order_steps();
    test_switch();
    test_no_model_names(argc > 1 ? argv[1] : ".");
    std::printf("%s: %d passed, %d failed\n", g_fail == 0 ? "PASS" : "FAIL", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
