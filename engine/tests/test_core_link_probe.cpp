// CTest test_core_link_probe: the host parts of the core link probe. Groups of 2 to 8 modules parse; every refused
// group is named in the error; every ordered pair appears once; the pattern differs per pair and per offset and a one
// byte flip anywhere is found. No card.
#include "banz/core/link_probe.hpp"

#include <cstdio>
#include <set>
#include <string>
#include <vector>

namespace {

namespace core = banz::core;

int g_checks   = 0;
int g_failures = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

void check_groups() {
    std::vector<uint32_t> m;
    std::string           err;
    check(core::parse_link_group("4,5", m, &err) && m == std::vector<uint32_t>{4u, 5u}, "4,5 parses");
    check(core::parse_link_group("0,1,2,3,4,5,6,7", m, &err) && m.size() == 8u, "all eight parse");
    const char* bad[] = {"4", "", "4,4", "4,9", "0,1,2,3,4,5,6,7,0", "4,x", "4,,5", "-1,4"};
    for (const char* b : bad) {
        err.clear();
        const bool refused = !core::parse_link_group(b, m, &err);
        check(refused && err.find("\"" + std::string(b) + "\"") != std::string::npos,
              std::string("group \"") + b + "\" refused and named (" + err + ")");
    }
}

void check_pairs() {
    for (uint32_t w = 2u; w <= 8u; ++w) {
        const auto                              p = core::link_pairs(w);
        std::set<std::pair<uint32_t, uint32_t>> seen(p.begin(), p.end());
        bool                                    ok = p.size() == w * (w - 1u) && seen.size() == p.size();
        for (const auto& [a, b] : p) ok = ok && a != b && a < w && b < w;
        check(ok, "every ordered pair once at " + std::to_string(w));
    }
}

void check_pattern() {
    std::vector<uint8_t> a(4096u), b(4096u);
    core::fill_link_pattern(0u, 1u, a);
    core::fill_link_pattern(1u, 0u, b);
    check(a != b, "pattern differs per pair");
    check(core::first_link_mismatch(0u, 1u, a) == -1, "own pattern matches");
    bool any_zero_run = true;
    for (size_t i = 0u; i + 1u < a.size(); ++i) any_zero_run = any_zero_run && a[i] == 0u && a[i + 1u] == 0u;
    check(!any_zero_run, "pattern is not all zero");
    for (const size_t off : {size_t{0u}, size_t{1u}, size_t{2047u}, size_t{4095u}}) {
        std::vector<uint8_t> c = a;
        c[off] ^= 0x01u;
        check(core::first_link_mismatch(0u, 1u, c) == static_cast<int64_t>(off), "flip at " + std::to_string(off));
    }
    std::vector<uint8_t> zero(4096u, 0u);
    check(core::first_link_mismatch(0u, 1u, zero) >= 0, "an unwritten buffer is found");
}

}  // namespace

int main() {
    check_groups();
    check_pairs();
    check_pattern();
    std::printf("test_core_link_probe: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
