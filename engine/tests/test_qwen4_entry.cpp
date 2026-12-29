// The Qwen4 runner built with -DBANZ_QWEN4_NO_MAIN exposes its entry points: serve_args adds
// --serve-stdio once, and runner_main and serve_main answer --help without a card.
#include "banz/qwen4_entry.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

int g_bad = 0;

void check(bool ok, const char* what) {
    if (ok) return;
    ++g_bad;
    std::printf("FAIL %s\n", what);
}

int count_serve(const std::vector<char*>& v) {
    int n = 0;
    for (const char* a : v) n += (a != nullptr && std::strcmp(a, "--serve-stdio") == 0) ? 1 : 0;
    return n;
}

void test_serve_args() {
    char prog[] = "runner", pack[] = "--pack", dir[] = "/x", serve[] = "--serve-stdio";
    char* plain[] = {prog, pack, dir, nullptr};
    const auto a = banz::qwen4::serve_args(3, plain);
    check(a.size() == 5u && a.back() == nullptr, "serve_args ends in a null pointer");
    check(count_serve(a) == 1 && std::string(a[3]) == "--serve-stdio", "serve_args adds --serve-stdio last");
    check(std::string(a[1]) == "--pack" && std::string(a[2]) == "/x", "serve_args keeps the arguments in order");
    char* has[] = {prog, serve, pack, dir, nullptr};
    const auto b = banz::qwen4::serve_args(4, has);
    check(b.size() == 5u && count_serve(b) == 1, "serve_args does not add a second --serve-stdio");
}

void test_help() {
    char prog[] = "runner", help[] = "--help";
    char* args[] = {prog, help, nullptr};
    check(banz::qwen4::runner_main(2, args) == 0, "runner_main --help returns 0");
    check(banz::qwen4::serve_main(2, args) == 0, "serve_main --help returns 0");
}

// BANZ_CORE_SCHED is read before anything loads: a misspelt value stops the serve start with 2.
void test_core_sched_refused() {
    char prog[] = "runner", serve[] = "--serve-stdio", dry[] = "--dry-run";
    char* args[] = {prog, serve, dry, nullptr};
    ::setenv("BANZ_CORE_SCHED", "shadw", 1);
    check(banz::qwen4::runner_main(3, args) == 2, "a misspelt BANZ_CORE_SCHED stops the serve start");
    ::unsetenv("BANZ_CORE_SCHED");
}

}  // namespace

int main() {
    test_serve_args();
    test_help();
    test_core_sched_refused();
    std::printf("qwen4 entry: %d failed\n", g_bad);
    return g_bad ? 1 : 0;
}
