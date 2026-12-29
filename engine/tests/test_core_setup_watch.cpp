// Host test of banz/core/setup_watch: setups before ready count as before and stay quiet; after setup_ready every
// setup is late, counted with its time, and says one [WARN] line when asked; ranks on threads count together.
#include "banz/core/setup_watch.hpp"

#include <cstdio>
#include <string>
#include <thread>
#include <vector>

namespace {

int g_checks = 0, g_fails = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_fails;
}

void test_before_ready() {
    banz::core::reset_setup_watch();
    check(!banz::core::setup_is_ready(), "not ready after a reset");
    check(!banz::core::note_setup("launch tables", 512u, 2.5, true), "a setup before ready is not late");
    check(!banz::core::note_setup("launch tables", 2048u, 7.5, true), "a second one neither");
    const banz::core::SetupCounts n = banz::core::setup_counts();
    check(n.before == 2u && n.after == 0u, "two setups before ready, none after");
    check(n.before_ms == 10.0 && n.after_ms == 0.0, "their time adds up before ready");
}

void test_after_ready() {
    banz::core::reset_setup_watch();
    (void)banz::core::note_setup("launch tables", 6u, 1.0, false);
    banz::core::setup_ready();
    check(banz::core::setup_is_ready(), "ready after setup_ready");
    check(banz::core::note_setup("launch tables", 512u, 2227.5, true), "a setup after ready is late (says it)");
    check(banz::core::note_setup("launch tables", 256u, 3.0, false), "late on a quiet rank too");
    const banz::core::SetupCounts n = banz::core::setup_counts();
    check(n.before == 1u && n.after == 2u, "one setup before ready, two after");
    check(n.after_ms == 2230.5, "the late time adds up");
    const std::string line = banz::core::setup_line();
    check(line == "setups before ready 1 (1.0 ms), after ready 2 (2230.5 ms)", "the line: " + line);
}

void test_threads() {
    banz::core::reset_setup_watch();
    banz::core::setup_ready();
    std::vector<std::thread> ranks;
    for (uint32_t r = 0u; r < 4u; ++r) {
        ranks.emplace_back([] {
            for (int k = 0; k < 1000; ++k) (void)banz::core::note_setup("launch tables", 5u, 0.5, false);
        });
    }
    for (std::thread& t : ranks) t.join();
    const banz::core::SetupCounts n = banz::core::setup_counts();
    check(n.after == 4000u && n.before == 0u, "4 ranks x 1000 late setups counted together");
    check(n.after_ms == 2000.0, "and their time");
    banz::core::reset_setup_watch();
    check(banz::core::setup_counts().after == 0u && !banz::core::setup_is_ready(), "a reset clears counts and ready");
}

} // namespace

int main() {
    test_before_ready();
    test_after_ready();
    test_threads();
    std::printf("test_core_setup_watch: %d checks, %d failed\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
