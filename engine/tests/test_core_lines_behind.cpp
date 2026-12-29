// SPDX-License-Identifier: Apache-2.0
// The serve loop's frame writer with and without its thread for token lines (banz/core/serve/lines_behind.hpp, Wire in
// banz/core/serve/batch_loop.hpp): off, every line is written by its own call before put returns; on, token lines keep
// their order, wait while a write runs and go out together, and any other line follows the token lines before it.
#include "banz/core/serve/batch_loop.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <string>
#include <thread>
#include <vector>

namespace {

namespace sv = banz::core::serve;

int g_fail = 0;

void check(bool ok, const char* what) {
    if (ok) return;
    ++g_fail;
    std::printf("FAIL %s\n", what);
}

void off_writes_at_once() {
    std::vector<std::string> out;
    sv::Wire                 w([&out](const std::string& s) { out.push_back(s); });
    w.put_token("t1");
    check(out == std::vector<std::string>{"t1"}, "off: the token line is written before put_token returns");
    w.put("done");
    w.put_token("t2");
    check(out == std::vector<std::string>{"t1", "done", "t2"}, "off: one call a line");
}

void on_joins_waiting_lines() {
    std::vector<std::string> out;
    std::atomic<bool>        go{false}, in{false};
    sv::Wire                 w([&](const std::string& s) {
        in = true;
        while (!go) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        out.push_back(s);
    });
    w.tokens_behind();
    w.put_token("t1");  // its write hangs: the loop goes on
    while (!in) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    w.put_token("t2");
    w.put_token("t3");
    go = true;
    w.put("done");
    check(out == std::vector<std::string>{"t1", "t2\nt3", "done"}, "on: waiting lines go out together, the end line after them");
}

void on_keeps_every_line() {
    std::string all;
    {
        sv::Wire w([&all](const std::string& s) { all += s + "\n"; });
        w.tokens_behind();
        for (int i = 0; i < 20000; ++i) w.put_token(std::to_string(i));
    }  // the end writes the rest
    std::string want;
    for (int i = 0; i < 20000; ++i) want += std::to_string(i) + "\n";
    check(all == want, "on: every line, in order, the last ones at the end");
}

// A client that stops reading: the text that waits stays under the limit, the loop waits for the client as it does
// without the thread, and no line is lost when the client reads on.
void on_has_a_limit() {
    constexpr size_t         kLimit = 1000u, kLine = 99u;  // ten lines and their ends
    constexpr int            kLines = 200;
    std::vector<std::string> out;
    std::atomic<bool>        go{false};
    std::atomic<int>         added{0};
    sv::Wire                 w([&](const std::string& s) {
        while (!go) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        out.push_back(s);
    });
    w.tokens_behind(kLimit);
    std::thread loop([&] {
        for (int i = 0; i < kLines; ++i, ++added) w.put_token(std::string(kLine, char('a' + i % 26)));
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    const int stuck = added;
    go = true;
    loop.join();
    w.put("done");
    check(stuck >= 10 && stuck <= 20, "limit: the loop waits once the text that waits is at its limit");
    size_t longest = 0u, bytes = 0u;
    for (const std::string& s : out) {
        longest = std::max(longest, s.size());
        bytes += s.size() + 1u;
    }
    check(longest <= kLimit, "limit: no write is longer than the limit");
    check(bytes == size_t(kLines) * (kLine + 1u) + 5u && out.back() == "done", "limit: no line is lost");
}

void on_takes_a_line_past_the_limit() {
    std::vector<std::string> out;
    sv::Wire                 w([&out](const std::string& s) { out.push_back(s); });
    w.tokens_behind(4u);
    w.put_token("a line longer than the limit");
    w.put("done");
    check(out == std::vector<std::string>{"a line longer than the limit", "done"}, "limit: a longer line goes out alone");
}

}  // namespace

int main() {
    off_writes_at_once();
    on_joins_waiting_lines();
    on_keeps_every_line();
    on_has_a_limit();
    on_takes_a_line_past_the_limit();
    std::printf("%s test_core_lines_behind: %d failures\n", g_fail == 0 ? "PASS" : "FAIL", g_fail);
    return g_fail == 0 ? 0 : 1;
}
