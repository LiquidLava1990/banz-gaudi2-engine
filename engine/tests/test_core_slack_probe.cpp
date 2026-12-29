// test_core_slack_probe: the host slack probe of the common core (banz/core/slack_probe.hpp). Its switches parse or
// keep it off with a reason; the sleep rotates over the listed segments plus one control step; only the probe rank's
// measured steps count and sleep; off, it never sleeps, counts or speaks.
#include "banz/core/slack_probe.hpp"

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace sp = banz::core::slack_probe;

namespace {

int g_failures = 0;

void check(bool ok, const char* what) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) ++g_failures;
}

bool off_with_reason(const char* us, const char* rank, const char* segs) {
    std::string    why;
    const sp::Config c = sp::parse(us, rank, segs, why);
    return c.sleep_us == 0u && c.n_segs == 0u && !why.empty();
}

void check_parse() {
    std::string why;
    sp::Config  c = sp::parse(nullptr, nullptr, nullptr, why);
    check(c.sleep_us == 0u && why.empty(), "unset: off, no reason");
    c = sp::parse("0", "3", "1,2", why);
    check(c.sleep_us == 0u && c.n_segs == 0u && why.empty(), "0 us: off, no reason");
    c = sp::parse("2000", nullptr, nullptr, why);
    bool dflt = c.sleep_us == 2000u && c.rank == 0u && c.n_segs == 16u && why.empty();
    for (uint32_t i = 0u; i < 16u; ++i) dflt = dflt && c.segs[i] == i;
    check(dflt, "2000 us alone: rank 0, segments 0 to 15");
    c = sp::parse("1500", "2", "0,1,4,13", why);
    check(c.sleep_us == 1500u && c.rank == 2u && c.n_segs == 4u && c.segs[2] == 4u && c.segs[3] == 13u,
          "1500 us, rank 2, segments 0,1,4,13");
    check(off_with_reason("2ms", nullptr, nullptr), "2ms: off with a reason");
    check(off_with_reason("25000", nullptr, nullptr), "25000 us (over 20000): off with a reason");
    check(off_with_reason("", nullptr, nullptr), "empty us: off with a reason");
    check(off_with_reason("2000", "x", nullptr), "rank x: off with a reason");
    check(off_with_reason("2000", "64", nullptr), "rank 64: off with a reason");
    check(off_with_reason("2000", nullptr, "0,,1"), "segments 0,,1: off with a reason");
    check(off_with_reason("2000", nullptr, "5000"), "segment 5000 (over 1023): off with a reason");
    std::string many;
    for (int i = 0; i < 33; ++i) many += (i ? "," : "") + std::to_string(i);
    check(off_with_reason("2000", nullptr, many.c_str()), "33 segments: off with a reason");
}

void check_rotation() {
    std::string      why;
    const sp::Config c    = sp::parse("2000", nullptr, "0,1,4", why);
    const int32_t    want[8] = {0, 1, 4, -1, 0, 1, 4, -1};
    bool             same = true;
    for (uint64_t s = 0u; s < 8u; ++s) same = same && sp::segment_at(c, s) == want[s];
    check(same, "segments 0,1,4: steps 0 to 7 sleep at 0, 1, 4, none, 0, 1, 4, none");
}

void check_begin_step() {
    std::string      why;
    const sp::Config c       = sp::parse("2000", "1", "3,7", why);
    uint64_t         counter = 0u;
    check(sp::begin_step(c, 0u, true, counter) == -1 && counter == 0u, "another rank: no sleep, not counted");
    check(sp::begin_step(c, 1u, false, counter) == -1 && counter == 0u, "an unmeasured step: no sleep, not counted");
    std::vector<int32_t> got;
    for (int i = 0; i < 6; ++i) got.push_back(sp::begin_step(c, 1u, true, counter));
    check(got == std::vector<int32_t>{3, 7, -1, 3, 7, -1} && counter == 6u, "the probe rank: 3, 7, control, again");
}

void check_before_segment() {
    std::string      why;
    const sp::Config c = sp::parse("1", nullptr, "2", why);
    bool             slept[4] = {};
    for (uint32_t i = 0u; i < 4u; ++i) slept[i] = sp::before_segment(c, 2, i);
    check(!slept[0] && !slept[1] && slept[2] && !slept[3], "the sleep comes before segment 2 only");
    check(!sp::before_segment(c, -1, 0u), "a control step sleeps nowhere");
}

void check_off_is_silent() {
    std::string      why;
    const sp::Config c       = sp::parse(nullptr, nullptr, nullptr, why);
    uint64_t         counter = 0u;
    bool             quiet   = true;
    for (int i = 0; i < 5; ++i) quiet = quiet && sp::begin_step(c, 0u, true, counter) == -1;
    check(quiet && counter == 0u && sp::segment_at(c, 0u) == -1, "off: no sleep, no count");
}

}  // namespace

int main() {
    check_parse();
    check_rotation();
    check_begin_step();
    check_before_segment();
    check_off_is_silent();
    if (g_failures != 0) {
        std::printf("FAIL: test_core_slack_probe (%d failure(s))\n", g_failures);
        return 1;
    }
    std::printf("PASS: test_core_slack_probe (all checks green)\n");
    return 0;
}
