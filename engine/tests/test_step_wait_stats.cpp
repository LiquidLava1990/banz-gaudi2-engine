// Host test for the longest wait for a card step (banz/step_wait_stats.hpp). No card needed.
#include "banz/step_wait_stats.hpp"

#include <chrono>
#include <cstdio>
#include <functional>
#include <string>
#include <thread>

namespace {

int g_failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        ++g_failures;
        std::printf("[FAIL] %s\n", what);
    }
}

bool has(const std::string& text, const char* part) { return text.find(part) != std::string::npos; }

struct FakeBackend {
    std::function<bool(int, double, std::string*)> launch_sync_fn;
    std::function<bool(double, std::string*)>      wait_chain_fn;
};

void test_each_kind_keeps_its_own_longest_wait() {
    banz::StepWaitStats w;
    w.serve(1u, false);
    w.note(40.0, true);
    w.note(25.0, true);
    w.serve(8u, false);
    w.note(90.0, true);
    w.serve(3u, true);
    w.note(1700.0, true);
    const std::string line = w.format();
    check(has(line, "one_chat={n=2 max_ms=40.0 chats=1"), "one chat keeps 40 ms");
    check(has(line, "several_chats={n=1 max_ms=90.0 chats=8"), "eight chats keep 90 ms");
    check(has(line, "beside_prompt={n=1 max_ms=1700.0 chats=3 over_1s=1 over_2s=0"), "a wait beside a prompt is its own kind");
}

void test_a_failed_wait_is_not_a_longest_wait() {
    banz::StepWaitStats w;
    w.serve(1u, false);
    w.note(30.0, true);
    w.note(5000.0, false);
    check(has(w.format(), "one_chat={n=1 max_ms=30.0 chats=1 over_1s=0 over_2s=0 failed=1}"), "the failed wait is only counted");
}

void test_only_a_long_new_record_asks_for_a_line() {
    banz::StepWaitStats w;
    w.serve(8u, false);
    check(!w.note(100.0, true), "a short record waits for the next release line");
    check(w.note(800.0, true), "a record over half a second is logged at once");
    check(!w.note(700.0, true), "a shorter wait is no record");
}

void test_the_wrapped_backend_is_timed_and_unchanged_when_off() {
    FakeBackend b;
    int calls = 0;
    b.wait_chain_fn = [&calls](double limit, std::string* err) {
        ++calls;
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        if (limit < 1.0 && err != nullptr) *err = "late";
        return limit >= 1.0;
    };
    b.launch_sync_fn = [&calls](int chain, double, std::string*) { return ++calls > 0 && chain == 7; };
    banz::time_step_waits(b, nullptr);
    std::string err;
    check(b.wait_chain_fn(5.0, &err) && calls == 1, "off: the call goes through");

    banz::StepWaitStats w;
    banz::time_step_waits(b, &w);
    check(b.wait_chain_fn(5.0, &err), "on: the result is passed on");
    check(!b.wait_chain_fn(0.5, &err) && err == "late", "on: a failure and its text are passed on");
    check(b.launch_sync_fn(7, 5.0, &err), "on: the chain is passed on");
    check(has(w.format(), "one_chat={n=2 ") && has(w.format(), "failed=1}"), "two good waits and one failed wait");
    check(w.longest_ms() >= 19.0, "the wait time is measured");
}

}  // namespace

int main() {
    test_each_kind_keeps_its_own_longest_wait();
    test_a_failed_wait_is_not_a_longest_wait();
    test_only_a_long_new_record_asks_for_a_line();
    test_the_wrapped_backend_is_timed_and_unchanged_when_off();
    std::printf("test_step_wait_stats: %s\n", g_failures ? "FAILED" : "all passed");
    return g_failures ? 1 : 0;
}
