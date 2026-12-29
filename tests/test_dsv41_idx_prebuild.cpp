// CPU unit test for the MME indexer chains built ahead (`banz/core/key_search/idx_prebuild.hpp`, BANZ_DSV41_IDX_PREBUILD).
// Checks: (1) only "1" turns the flag on, (2) a chain is taken only for its exact key and only once, (3) the next
// layer to build is the first dense layer after the route layer with no chain, (4) release frees every chain, waits
// for the card first when one was submitted, and frees nothing when that wait fails.
// CTest runs the binary once per environment: argv[1] = expected flag state (0|1).

#include "../engine/include/banz/core/key_search/idx_prebuild.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>

namespace {

using namespace banz::core::key_search;

int g_checks = 0;
int g_fails  = 0;

void check(bool cond, const std::string& msg) {
    ++g_checks;
    if (!cond) {
        ++g_fails;
        std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
    }
}

struct FakeChain {
    int id = 0;
};

void test_parse() {
    check(!parse_idx_prebuild(nullptr), "unset is off");
    check(!parse_idx_prebuild(""), "empty is off");
    check(!parse_idx_prebuild("0"), "0 is off");
    check(parse_idx_prebuild("1"), "1 is on");
    for (const char* bad : {"2", "11", "1 ", "on", "true", "yes"}) {
        check(!parse_idx_prebuild(bad), std::string("garbage is off: '") + bad + "'");
    }
}

void test_take() {
    const int32_t rs[4] = {0, 1, 2, 3};
    const int32_t pos[4] = {10, 11, 12, 13};
    const IdxPrebuildKey k{8, 512u, 4u, rs, 4u, pos, 4u};
    IdxPrebuildStore<FakeChain> st;
    st.put(k, FakeChain{7});
    check(st.has(8) && !st.has(14), "has names the built layer only");
    IdxPrebuildKey other = k;
    other.s_act = 640u;
    check(st.take(other) == nullptr, "another slot count is not taken");
    other = k;
    other.r_real = 3u;
    check(st.take(other) == nullptr, "another row count is not taken");
    other = k;
    other.positions = rs;
    check(st.take(other) == nullptr, "other step inputs are not taken");
    other = k;
    other.lid = 14;
    check(st.take(other) == nullptr, "another layer is not taken");
    const FakeChain* c = st.take(k);
    check(c != nullptr && c->id == 7, "the exact key takes its chain");
    check(st.take(k) == nullptr, "a chain is taken once");
    check(st.built_total == 1u && st.used_total == 1u, "counters: one built, one used");
}

void test_next_layer() {
    const std::vector<int32_t> dense = {2, 8, 14, 20};
    std::vector<int32_t> done;
    auto built = [&done](int32_t l) { return std::find(done.begin(), done.end(), l) != done.end(); };
    check(next_prebuild_layer(dense, 0, built) == 2, "route wait of L0 builds L2");
    check(next_prebuild_layer(dense, 2, built) == 8, "a layer's own chain is not built at its route wait");
    done = {8};
    check(next_prebuild_layer(dense, 3, built) == 14, "a built layer is skipped");
    check(next_prebuild_layer(dense, 20, built) == -1, "after the last dense layer: none");
    check(next_prebuild_layer({}, 0, built) == -1, "no dense layer: none");
}

void test_release() {
    const IdxPrebuildKey a{2, 256u, 4u, nullptr, 0u, nullptr, 0u};
    const IdxPrebuildKey b{8, 256u, 4u, nullptr, 0u, nullptr, 0u};
    IdxPrebuildStore<FakeChain> st;
    int waits = 0, frees = 0;
    auto wait_ok   = [&waits]() { ++waits; return true; };
    auto wait_bad  = [&waits]() { ++waits; return false; };
    auto free_one  = [&frees](FakeChain&) { ++frees; };
    check(st.release(wait_ok, free_one) && waits == 0 && frees == 0, "empty release does nothing");
    st.put(a, FakeChain{1});
    st.put(b, FakeChain{2});
    check(st.release(wait_ok, free_one) && waits == 0 && frees == 2, "untaken chains are freed without a wait");
    st.put(a, FakeChain{1});
    st.put(b, FakeChain{2});
    (void)st.take(a);
    check(!st.release(wait_bad, free_one) && frees == 2 && st.entries.size() == 2u,
          "failed card wait: nothing freed, chains kept");
    check(st.release(wait_ok, free_one) && frees == 4 && st.entries.empty(), "taken chain: wait, then free all");
}

void test_step_line() {
    IdxPrebuildStore<FakeChain> st;
    check(st.step_line(0u).empty(), "nothing built: no line");
    const IdxPrebuildKey k{2, 256u, 4u, nullptr, 0u, nullptr, 0u};
    st.put(k, FakeChain{1});
    (void)st.take(k);
    check(st.step_line(3u) == "[IDX_PRE] r3 built=1 used=1 (this step built=1 used=1)", "a step that built and used");
    check(st.step_line(3u).empty(), "no change since the last line: no line");
    st.put(k, FakeChain{2});
    check(st.step_line(1u) == "[IDX_PRE] r1 built=2 used=1 (this step built=1 used=0)", "built but not used is said");
}

}  // namespace

int main(int argc, char** argv) {
    test_parse();
    test_take();
    test_next_layer();
    test_release();
    test_step_line();
    if (argc > 1) {
        const bool want = std::strtoul(argv[1], nullptr, 10) != 0u;
        check(idx_prebuild_on() == want, "env flag equals argv[1]");
    }
    std::printf("%s: %d checks, %d failures\n", g_fails == 0 ? "ALL IDX_PREBUILD TESTS PASSED" : "FAILED", g_checks,
                g_fails);
    return g_fails == 0 ? 0 : 1;
}
