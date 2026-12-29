// Host test of banz/core/experts/route_count.hpp: counts, prompt and decode split, padding, windows, file format.
// usage: route_count_test <scratch dir>
#include "banz/core/experts/route_count.hpp"

#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

using banz::core::experts::RouteCount;
constexpr banz::core::experts::RouteCountNames kNames{"BANZ_TEST_ROUTE_COUNT_DIR", "test"};

int g_fail = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_fail;
    }
}

std::vector<std::string> read_lines(const std::string& path) {
    std::vector<std::string> out;
    std::ifstream in(path);
    for (std::string line; std::getline(in, line);) out.push_back(line);
    return out;
}

// Steps 1..n of a 2-layer model: layer 0 starts the step. Prompt steps have 64 rows of {3, 1}, decode steps
// 2 rows of {2, -1}.
void feed(RouteCount& rc, uint32_t steps, bool prompt) {
    const uint32_t rows = prompt ? 64u : 2u;
    std::vector<int32_t> ids;
    for (uint32_t r = 0u; r < rows; ++r) {
        ids.push_back(prompt ? 3 : 2);
        ids.push_back(prompt ? 1 : -1);
    }
    for (uint32_t s = 0u; s < steps; ++s) {
        rc.record(0, true, ids.data(), rows, 2u);
        rc.record(1, false, ids.data(), rows, 2u);
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: route_count_test <scratch dir>   (a fresh folder is made inside it)\n");
        return 2;
    }
    std::string tmpl = std::string(argv[1]) + "/route_count.XXXXXX";
    if (mkdtemp(tmpl.data()) == nullptr) {
        std::fprintf(stderr, "cannot make a folder in %s\n", argv[1]);
        return 2;
    }
    const std::string path = tmpl + "/route_count_" + std::to_string(long(getpid())) + ".txt";
    {
        RouteCount rc{tmpl, kNames};
        feed(rc, 10u, true);
        feed(rc, 53u, false);  // 63 steps: no window written yet
        check(read_lines(path).empty(), "no file before the first full window");
        feed(rc, 2u, false);   // step 64 starts window 1: window 0 holds steps 1 to 63
        rc.record(-1, false, nullptr, 0u, 2u);  // ignored
    }  // destructor writes window 1 (steps 64 and 65)
    const std::vector<std::string> lines = read_lines(path);
    check(lines.size() == 6u, "window 0: prompt and decode x 2 layers, window 1: decode x 2 layers");
    if (lines.size() == 6u) {
        check(lines[0] == "0 prompt 0 10 0 640 0 640", "prompt layer 0: 10 steps, expert 1 and 3 640 each");
        check(lines[2] == "0 decode 0 53 0 0 106 0", "decode layer 0: 53 steps, expert 2 106, padding dropped");
        check(lines[4] == "1 decode 0 2 0 0 4 0", "window 1 decode layer 0: 2 steps");
    }
    check(banz::core::experts::route_count_step(0u, 43u) && !banz::core::experts::route_count_step(1u, 43u) &&
              !banz::core::experts::route_count_step(0u, 5u),
          "rank 0 of the main model only: other ranks and a draft plan are not counted");
    check(RouteCount::from_env(kNames) == nullptr, "off when the setting is unset");
    setenv(kNames.env, "", 1);
    check(RouteCount::from_env(kNames) == nullptr, "off when the setting is empty");
    setenv(kNames.env, tmpl.c_str(), 1);
    check(RouteCount::from_env(kNames) != nullptr, "on when the setting names a folder");
    std::printf("%s route_count_test (%d failures)\n", g_fail == 0 ? "PASS" : "FAIL", g_fail);
    return g_fail == 0 ? 0 : 1;
}
