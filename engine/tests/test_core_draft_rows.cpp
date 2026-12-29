// CPU test of the common core's rows by chat count (banz/core/serve/draft_rows.hpp): how many rows each writing chat
// checks at a chat count (1: plain steps), the value's form, and the switch read (unset: off).
#include "banz/core/serve/draft_chats.hpp"
#include "banz/core/serve/draft_rows.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>

namespace dr = banz::core::serve::draft_rows;
static int failures = 0;
static void check(bool ok, const char* what) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what);
    failures += !ok;
}

static void lookups() {
    const auto t = dr::parse("1:7,2:3,4:4,8:3,12:3,16:1");
    check(t.has_value(), "the first card run's value parses");
    if (!t) return;
    check(t->rows(1u) == 7u && t->rows(2u) == 3u && t->rows(3u) == 3u, "1 chat 7 rows, 2 and 3 chats 3");
    check(t->rows(4u) == 4u && t->rows(7u) == 4u && t->rows(8u) == 3u && t->rows(11u) == 3u, "4 to 7 chats 4, 8 to 11 3");
    check(t->rows(12u) == 3u && t->rows(16u) == 1u && t->rows(24u) == 1u && t->rows(64u) == 1u,
          "12 to 15 chats 3; 16 and up plain (1 row)");
    check(t->rows(0u) == 1u, "no chat: plain");
    check(t->most() == 7u, "the deepest check of the table");
    const auto gap = dr::parse("2:4");
    check(gap && gap->rows(1u) == 1u && gap->rows(2u) == 4u && gap->rows(9u) == 4u, "a count below the first entry: plain");
    const auto zero = dr::parse("1:0,3:2");
    check(zero && zero->rows(1u) == 1u && zero->rows(2u) == 1u && zero->rows(3u) == 2u, "0 rows reads as plain");
    check(dr::parse("1:16") && dr::parse("1:16")->rows(1u) == 16u, "16 rows is the cap");
}

static void malformed() {
    const char* bad[] = {"",      "0:4",      "1:17",   "1:",    ":4",      "1:4,",      "1:4,1:3", "2:4,1:3",
                         "x:4",   "1:x",      "1;4",    "65:2",  "1:4 ,2:3", "1:4,,2:3", "1:-1",    "1:4:5"};
    bool all = true;
    for (const char* b : bad) {
        if (dr::parse(b)) {
            std::printf("  parsed: \"%s\"\n", b);
            all = false;
        }
    }
    check(all, "malformed values do not parse (empty, count 0 or past 64, rows past 16, order, repeats, signs)");
}

static void switch_read() {
    std::string err;
    unsetenv("BANZ_CORE_DRAFT_ROWS");
    auto t = dr::from_env(err);
    check(!t && err.empty(), "unset: off, no reason");
    setenv("BANZ_CORE_DRAFT_ROWS", "0", 1);
    t = dr::from_env(err);
    check(!t && err.empty(), "0: off");
    setenv("BANZ_CORE_DRAFT_ROWS", "", 1);
    t = dr::from_env(err);
    check(!t && err.empty(), "empty: off");
    setenv("BANZ_CORE_DRAFT_ROWS", "1:8,2:4", 1);
    t = dr::from_env(err);
    check(t && t->rows(1u) == 8u && t->rows(5u) == 4u && err.empty(), "a value: on");
    setenv("BANZ_CORE_DRAFT_ROWS", "1:8,2", 1);
    t = dr::from_env(err);
    check(!t && err.find("BANZ_CORE_DRAFT_ROWS") != std::string::npos, "a misspelt value: off with the reason");
    unsetenv("BANZ_CORE_DRAFT_ROWS");
    check(dr::start_line(*dr::parse("1:7,4:3")) == "[DRAFT_ROWS] on: 1:7,4:3", "the start line names the table");
}

// The bound on the chats that draft (draft_chats.hpp).
static void chats_read() {
    namespace dc = banz::core::serve::draft_chats;
    std::string err;
    const auto  read = [&err](const char* v) {
        setenv("BANZ_CORE_DRAFT_CHATS", v, 1);
        return dc::from_env(err);
    };
    unsetenv("BANZ_CORE_DRAFT_CHATS");
    check(dc::from_env(err) == 0u && err.empty(), "no bound: unset");
    check(read("") == 0u && err.empty() && read("0") == 0u && err.empty(), "no bound: empty or 0");
    check(read("8") == 8u && err.empty() && read("64") == 64u && err.empty(), "a bound from 1 to 64");
    bool all = true;
    for (const char* bad : {"65", "-1", "8 ", "x", "99999999999999999999"}) all = read(bad) == 0u && !err.empty() && all;
    check(all, "a misspelt bound: none, with the reason");
    unsetenv("BANZ_CORE_DRAFT_CHATS");
    check(dc::tighter(0u, 0u) == 0u && dc::tighter(8u, 0u) == 8u && dc::tighter(0u, 8u) == 8u && dc::tighter(4u, 8u) == 4u &&
              dc::tighter(8u, 4u) == 4u, "of two bounds the tighter one, 0 is none");
}

int main() {
    lookups();
    malformed();
    switch_read();
    chats_read();
    std::printf("%s test_core_draft_rows: %d failures\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
