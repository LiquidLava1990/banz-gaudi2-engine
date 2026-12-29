// The first bad tensor finder (banz/core/finite_finder.hpp): the switch (off unless 1 or on), which buffers of a layer
// still hold their value at the route, the count of bad values by type, and the report's order and lines.
#include "banz/core/finite_finder.hpp"

#include <cstdio>
#include <map>
#include <string>
#include <vector>

namespace {

int g_fail = 0, g_pass = 0;
void check(bool ok, const char* what) {
    ok ? ++g_pass : ++g_fail;
    if (!ok) std::printf("FAIL %s\n", what);
}

namespace ff = banz::core::finite;

// Four records: 0 writes "in", 1 reads it and writes "mix", 2 writes "hc" (over "in" when `reuse`), 3 is the route.
std::vector<ff::Tensor> tensors(bool reuse) {
    return {{"in", 0x1000u, 16u, 2u, 0u}, {"mix", 0x2000u, 16u, 4u, 1u}, {"hc", reuse ? 0x1008u : 0x3000u, 16u, 2u, 2u},
            {"later", 0x4000u, 16u, 2u, 9u}};
}

void test_switch() {
    check(!ff::parse_finder(nullptr) && !ff::parse_finder("") && !ff::parse_finder("0") && !ff::parse_finder("yes"),
          "off unless asked for");
    check(ff::parse_finder("1") && ff::parse_finder("on"), "1 and on are on");
}

void test_said_once() {
    std::FILE* f = std::tmpfile();
    check(f != nullptr, "a file to say it in");
    if (f == nullptr) return;
    ff::say_finder_on(f), ff::say_finder_on(f);
    std::rewind(f);
    char       line[256] = {};
    const bool one       = std::fgets(line, sizeof(line), f) != nullptr;
    check(one && std::string(line).rfind("[FINITE_FINDER] on: ", 0u) == 0u, "a run with the switch on says so");
    check(one && std::fgets(line, sizeof(line), f) == nullptr, "once, not a step");
    std::fclose(f);
}

void test_live() {
    const auto all = ff::live_tensors(tensors(false), 3u);
    check(all.size() == 3u && all[0].name == "in" && all[2].name == "hc", "every buffer written by the route, in order");
    const auto over = ff::live_tensors(tensors(true), 3u);
    check(over.size() == 2u && over[0].name == "mix" && over[1].name == "hc", "a buffer written over is left out");
}

void test_count() {
    const std::vector<uint16_t> h{0x3F80u, 0xFFFFu, 0x7F80u, 0x0001u, 0xFF80u};
    const auto a = ff::count_bad(reinterpret_cast<const uint8_t*>(h.data()), h.size() * 2u, 2u);
    check(a.values == 5u && a.bad == 3u && a.first == 1u && a.last == 4u, "bf16: NaN and both infinities");
    const std::vector<uint32_t> w{0x7F7FFFFFu, 0x7FC00000u, 0u};
    const auto b = ff::count_bad(reinterpret_cast<const uint8_t*>(w.data()), w.size() * 4u, 4u);
    check(b.values == 3u && b.bad == 1u && b.first == 1u && b.last == 1u, "f32: the largest finite value is good");
    check(ff::count_bad(nullptr, 0u, 4u).bad == 0u, "nothing read is nothing bad");
}

void test_report() {
    std::map<uint64_t, std::vector<uint8_t>> card{{0x1000u, std::vector<uint8_t>(16u, 0u)},
                                                  {0x2000u, std::vector<uint8_t>(16u, 0xFFu)}};
    const ff::ReadCard read = [&](uint64_t va, void* dst, uint64_t n, std::string* e) {
        const auto it = card.find(va);
        if (it == card.end()) return (*e = "no such place", false);
        std::copy_n(it->second.data(), n, static_cast<uint8_t*>(dst));
        return true;
    };
    const auto lines = ff::find_bad(tensors(false), 3u, read, "rank 0 layer 0 rows 24");
    check(lines.size() == 4u, "a line a tensor and the verdict");
    check(lines.size() == 4u && lines[0].find("in: good, 8 values") != std::string::npos, "a good tensor says so");
    check(lines.size() == 4u && lines[1].find("mix: BAD, 4 of 4 values, first 0, last 3") != std::string::npos, "a bad one");
    check(lines.size() == 4u && lines[2].find("hc: not read: no such place") != std::string::npos, "a failed read is told");
    check(lines.size() == 4u && lines[3].find("first bad: mix") != std::string::npos, "the verdict names the first bad");
}

}  // namespace

int main() {
    test_switch(), test_said_once(), test_live(), test_count(), test_report();
    std::printf("core finite finder: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
