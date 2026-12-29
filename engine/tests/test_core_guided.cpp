// SPDX-License-Identifier: Apache-2.0
// test_core_guided: the answer format of a chat (banz/core/guided): what the byte machine takes and refuses, that no
// text it takes can get stuck, the token bytes of a tokenizer.json, and the mask against a try of every token.
#include "banz/core/guided/guide.hpp"
#include "guided_test_tokens.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

namespace {

namespace gd = banz::core::guided;

int g_checks = 0;
int g_fails  = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (ok) return;
    ++g_fails;
    std::printf("FAIL %s\n", what.c_str());
}

// Node 0 the answer: {"city": string of 1 to 5, "n": integer, "tag"?: "a" | "ab" | 1 | 12 | null, "list"?: 1 to 2 numbers}
constexpr const char* kStrict =
    R"({"root":0,"nodes":[{"kind":"object","keys":[{"text":"city","node":1,"required":true},{"text":"n","node":2,)"
    R"("required":true},{"text":"tag","node":3},{"text":"list","node":4}]},{"kind":"string","min":1,"max":5},)"
    R"({"kind":"integer"},{"kind":"fixed","values":["\"a\"","\"ab\"","1","12","null"]},)"
    R"({"kind":"array","other":5,"min":1,"max":2},{"kind":"number"}]})";
// Any JSON object: 0 the object, 1 any value.
constexpr const char* kAny =
    R"({"root":0,"nodes":[{"kind":"object","other":1},{"kind":"choice","choices":[0,2,3,4,5]},{"kind":"array","other":1},)"
    R"({"kind":"string"},{"kind":"number"},{"kind":"fixed","values":["true","false","null"]}]})";
// Two shapes that start alike: {"kind":"x","a":integer} or {"kind":"y","b":string}, in an array.
constexpr const char* kShapes =
    R"({"root":0,"nodes":[{"kind":"array","other":1},{"kind":"choice","choices":[2,3]},)"
    R"({"kind":"object","keys":[{"text":"kind","node":4,"required":true},{"text":"a","node":5,"required":true}]},)"
    R"({"kind":"object","keys":[{"text":"kind","node":6,"required":true},{"text":"b","node":7,"required":true}]},)"
    R"({"kind":"fixed","values":["\"x\""]},{"kind":"integer"},{"kind":"fixed","values":["\"y\""]},{"kind":"string"}]})";

gd::ChatFormat format(const char* plan) {
    auto p = std::make_shared<gd::Plan>();
    if (!gd::parse_plan(plan, *p)) {
        std::printf("FAIL plan does not parse: %s\n", plan);
        std::exit(1);
    }
    return gd::ChatFormat(std::move(p));
}

// 2: whole answer, 1: a good start, 0: refused.
int judge(const char* plan, const std::string& text) {
    gd::ChatFormat f = format(plan);
    if (!text.empty() && !f.take(text)) return 0;
    return f.walk().complete() ? 2 : 1;
}

void expect(const char* plan, const std::string& text, int want) {
    const int got = judge(plan, text);
    check(got == want, "'" + text + "' gives " + std::to_string(got) + ", not " + std::to_string(want));
}

void test_strict() {
    for (const char* t : {R"({"city":"Rome","n":3})", R"({ "n": -0, "city": "\u00e9\n" })",
                          R"({"n":3,"city":"é日本x","tag":null})", R"({"city":"a","n":1,"tag":1})",
                          R"({"city":"a","n":1,"tag":12,"list":[1.5e-3, 2 ]})", R"({"city":"a","tag":"ab","n":10})"}) {
        expect(kStrict, t, 2);
    }
    for (const char* t : {"hello", "[", R"({"town")", R"({"city":"")", R"({"city":"toolong)", R"({"city":"a"})",
                          R"({"city":"a","city")", R"({"city":"a","n":1.)", R"({"city":"a","n":01)", R"({"city":"a","n":"1)",
                          R"({"city":"a","n":1,})", R"({"city":"a","n":1}x)", R"({"city":"a","n":1,"tag":13)",
                          R"({"city":"a","n":1,"tag":"b)", R"({"city":"a","n":1,"list":[])", R"({"city":"a","n":1,"list":[1,2,)",
                          R"({"city":"\ud83d)", R"({"city":"\x)", "{\"city\":\"\n", "{\"city\":\"\xff", "{\"city\":\"\xed\xa0"}) {
        expect(kStrict, t, 0);
    }
    expect(kStrict, "", 1);
    expect(kStrict, R"({"city":"a","n":1,"list":[1)", 1);
}

// Blanks between two parts: none, one, or one new line with an indent; none before the answer, a colon or a comma, and
// after a value only where the object or array may close. Blanks inside a string are text.
void test_blanks() {
    const std::string line = "\n" + std::string(16u, ' '), wide(300u, ' ');
    expect(kStrict, "{" + line + "\"city\": \"a\"," + line + "\"n\": 1," + line + "\"list\": [" + line + "1," + line + "2" + line + "]" + line + "}", 2);
    expect(kStrict, "{\n\t\"n\": 1,\n\t\"city\": \"a\"\n}", 2);
    expect(kAny, "{\"a\":\"" + wide + "\",\"" + wide + "\":[[ ], { }]}", 2);
    for (const char* t : {" ", "\n", "\t", "{  ", "{\t", "{\r", "{\n\n", "{ \n", "{\"city\" ", "{\"city\":\n", "{\"city\":  ",
                          "{\"city\":\"a\" ", "{\"city\":\"a\",\n\n", "{\"city\":\"a\",\"n\":1 ,", "{\"city\":\"a\",\"n\":1}\n",
                          "{\"city\":\"a\",\"n\":1} ", "{\"city\":\"a\",\"n\":1,\"list\":[1 ,"}) {
        expect(kStrict, t, 0);
    }
    expect(kStrict, "{" + line + " ", 0);
    expect(kStrict, "{\"city\":\"a\",\"n\":1" + line, 1);
}

void test_any_and_shapes() {
    expect(kAny, R"({"a":{"b":[1,true,null,"x",[],{}]},"":-1.5E+9})", 2);
    expect(kAny, "{}", 2);
    expect(kAny, "[1]", 0);
    expect(kAny, R"({"a":tru})", 0);
    expect(kAny, R"({"a":1e)", 1);
    expect(kAny, R"({"a":1e})", 0);
    expect(kShapes, R"([{"kind":"y","b":"t"},{"kind":"x","a":4}])", 2);
    expect(kShapes, R"([{"kind":"x","b")", 0);
    expect(kShapes, R"([{"a":4,"kind":"x"}])", 2);
    expect(kShapes, R"([{"a":4,"kind":"y)", 0);
}

// The plans as the server writes them (its own test compares them with its compiler's), each with replies of its schema.
void test_server_plans() {
    size_t tried = 0u;
    for (const guided_test::ServerPlan& p : guided_test::server_plans()) {
        for (const std::string& t : p.good) expect(p.plan.c_str(), t, 2);
        for (const std::string& t : p.bad) check(judge(p.plan.c_str(), t) != 2, "bad reply '" + t + "' is taken");
        tried += p.good.size() + p.bad.size();
    }
    check(tried == 39u, "replies of the shared plans: " + std::to_string(tried));
}

void test_bad_plans() {
    gd::Plan p;
    for (const char* t : {"", "{}", R"({"nodes":[]})", R"({"root":1,"nodes":[{"kind":"string"}]})", R"({"nodes":[{"kind":"what"}]})",
                          R"({"nodes":[{"kind":"array"}]})", R"({"nodes":[{"kind":"fixed"}]})", R"({"nodes":[{"kind":"choice","choices":[0]}]})",
                          R"({"nodes":[{"kind":"object","other":7}]})", R"({"nodes":[{"kind":"string","min":3,"max":1}]})"}) {
        check(!gd::parse_plan(t, p), std::string("a bad plan is refused: ") + t);
    }
}

gd::Guide guide() {
    gd::TokenText text;
    std::string   err;
    const bool    ok = gd::parse_token_text(guided_test::tokenizer_json(), 280u, text, err);
    check(ok, "the tokenizer is read: " + err);
    if (!ok) std::exit(1);
    return gd::Guide(std::move(text), {270});
}

void test_token_text() {
    gd::TokenText text;
    std::string   err;
    check(gd::parse_token_text(guided_test::tokenizer_json(), 280u, text, err), "read");
    bool bytes = true;
    for (uint32_t b = 0u; b < 256u; ++b) bytes = bytes && text.bytes[b] == std::string(1u, char(b));
    check(bytes, "256 single bytes come back");
    check(text.bytes[256] == "{\"" && text.bytes[261] == " world" && text.bytes[264] == "\n\n", "pieces come back");
    check(text.bytes[270].empty() && text.bytes[271].empty() && text.bytes[279].empty(), "added and unknown ids have no bytes");
    check(text.plain[260] == 5u && text.plain[256] == 0u && text.plain[0xC3] == 0u && text.plain['a'] == 1u, "plain characters");
    check(!gd::parse_token_text(R"({"model":{"vocab":{"a":0}},"decoder":{"type":"WordPiece"}})", 4u, text, err), "another decoder is refused");
}

// A random walk over allowed tokens: the mask equals a try of every token at each step, a complete answer is reached.
void random_answers(gd::Guide& g, const char* plan, uint32_t seed) {
    std::mt19937   rng(seed);
    gd::ChatFormat f = format(plan);
    for (uint32_t step = 0u; step < 4000u; ++step) {
        const std::vector<uint32_t> m = g.mask(f);
        std::vector<int32_t>        can, closing;
        bool                        same = true;
        for (int32_t t = 0; t < 280; ++t) {
            const bool in = (m[size_t(t) >> 5] >> (t & 31) & 1u) != 0u;
            gd::ChatFormat probe = f;
            same = same && in == (g.is_end(t) ? f.walk().complete() : g.keep(probe, t));
            if (in) can.push_back(t);
            if (in && (t == '}' || t == ']' || t == '"' || g.is_end(t))) closing.push_back(t);
        }
        check(same, "the mask is the try of every token");
        if (can.empty()) return check(false, "stuck");
        const auto&   from = step > 40u && !closing.empty() ? closing : can;
        const int32_t t    = from[rng() % from.size()];
        if (g.is_end(t)) return check(f.walk().complete(), "ends whole");
        check(g.keep(f, t), "an allowed token is taken");
    }
    check(false, "no end in 4000 tokens");
}

// Host microseconds on the real tokenizer named in BANZ_GUIDED_TEST_TOKENIZER (skipped without one).
void costs() {
    const char* path = std::getenv("BANZ_GUIDED_TEST_TOKENIZER");
    if (path == nullptr) return;
    using Clock = std::chrono::steady_clock;
    const auto    us = [](Clock::time_point a) { return std::chrono::duration<double, std::micro>(Clock::now() - a).count(); };
    gd::TokenText text;
    std::string   err;
    const auto    t0 = Clock::now();
    const bool    ok = gd::read_token_text(path, 250000u, text, err);
    check(ok, "real tokenizer: " + err);
    if (!ok) return;
    std::printf("[COST] read %.0f ms\n", us(t0) / 1000.0);
    const gd::Guide g(std::move(text), {1});
    for (const char* start : {"", "{\"", "{\"city\":\"Ro", "{\"city\":\"Rome\",\"n\":4"}) {
        for (const char* plan : {kStrict, kAny}) {
            gd::ChatFormat f = format(plan);
            if (*start != '\0') check(f.take(start), start);
            const auto t1 = Clock::now();
            size_t     n  = 0u;
            for (int i = 0; i < 20; ++i) n += g.make_mask(f.walk()).size();
            const double mask = us(t1) / 20.0;
            const auto   t2   = Clock::now();
            for (int i = 0; i < 1000; ++i) n += g.allows(f, 100 + i) ? 1u : 0u;
            std::printf("[COST] after '%s' %s: mask %.0f us, one token %.3f us (%zu)\n", start, plan == kAny ? "any" : "strict", mask,
                        us(t2) / 1000.0, n);
        }
    }
}

void test_switch() {
    std::string err;
    unsetenv(gd::kSwitch);
    check(gd::from_env(4u, {1}, err) == nullptr && err.empty(), "unset: off, no error");
    setenv(gd::kSwitch, "yes", 1);
    check(gd::from_env(4u, {1}, err) == nullptr && !err.empty(), "a misspelt value is refused");
    err.clear();
    setenv(gd::kSwitch, "1", 1);
    unsetenv(gd::kTokenizerPath);
    check(gd::from_env(4u, {1}, err) == nullptr && !err.empty(), "on without a tokenizer is refused");
    unsetenv(gd::kSwitch);
}

}  // namespace

int main() {
    test_strict();
    test_blanks();
    test_any_and_shapes();
    test_bad_plans();
    test_server_plans();
    test_token_text();
    test_switch();
    gd::Guide g = guide();
    for (uint32_t seed = 1u; seed <= 40u; ++seed) {
        for (const char* plan : {kStrict, kAny, kShapes}) random_answers(g, plan, seed);
    }
    costs();
    std::printf("%d checks, %d failed\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
