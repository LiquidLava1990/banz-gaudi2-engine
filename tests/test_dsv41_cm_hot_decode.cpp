// CPU unit test for the decode-aware FP8 hot-expert set (`BANZ_DSV41_CM_HOT_DECODE=<steps>`) and the
// `[PROF_CM_REUSE]` counters.
//
// With the flag on, the hot set is re-chosen every <steps> steps from a presence score (one unit per step in which
// a local expert is active, halved at each refresh) instead of routed token counts refreshed every 4096 steps.
// Flag off must keep today's interval and today's token-count selection. The reuse counters report, per step, the
// share of active local experts that were active in the previous step and the share resident in the hot set.
// CTest runs the binary once per environment: argv[1] = expected refresh interval (0 = off).

#include "banz_dsv41_experts.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

namespace dsv = banz::dsv41;

int g_checks = 0;
int g_fails  = 0;

void check(bool cond, const std::string& msg) {
    ++g_checks;
    if (!cond) {
        ++g_fails;
        std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
    }
}

void test_parse() {
    check(dsv::parse_cm_hot_decode(nullptr) == 0u, "unset is off");
    check(dsv::parse_cm_hot_decode("") == 0u, "empty is off");
    check(dsv::parse_cm_hot_decode("0") == 0u, "0 is off");
    check(dsv::parse_cm_hot_decode("abc") == 0u, "text is off");
    check(dsv::parse_cm_hot_decode("-5") == 0u, "negative is off");
    check(dsv::parse_cm_hot_decode("16x") == 0u, "trailing text is off");
    check(dsv::parse_cm_hot_decode("16") == 16u, "16 steps");
    check(dsv::parse_cm_hot_decode("2") == dsv::kCmHotDecodeMinSteps, "short interval clamps up");
    check(dsv::parse_cm_hot_decode("99999") == dsv::kCmHotDecodeMaxSteps, "long interval clamps down");
}

void test_scores() {
    std::vector<uint64_t> score = {0u, 10u, 0u, 7u};
    const uint32_t counts[4] = {0u, 3u, 1u, 0u};
    dsv::add_hot_presence(score.data(), counts, 4u);
    check(score[0] == 0u && score[3] == 7u, "inactive experts keep their score");
    check(score[1] == 10u + dsv::kHotPresenceUnit, "a step adds one unit however many rows");
    check(score[2] == dsv::kHotPresenceUnit, "one row counts as one unit");
    dsv::halve_hot_scores(score.data(), 4u);
    check(score[1] == (10u + dsv::kHotPresenceUnit) / 2u && score[3] == 3u, "refresh halves every score");
    dsv::add_hot_presence(nullptr, counts, 4u);
    dsv::halve_hot_scores(nullptr, 4u);
    check(true, "null arrays are ignored");
    check(dsv::hot_refresh_interval(0u, 4096u) == 4096u, "flag off keeps today's interval");
    check(dsv::hot_refresh_interval(16u, 4096u) == 16u, "flag on uses its interval");
}

std::vector<dsv::HotFp8ExpertSlot> empty_slots(uint32_t k) {
    std::vector<dsv::HotFp8ExpertSlot> s(k);
    for (auto& sl : s) sl.local_e = -1;
    return s;
}

void test_selection() {
    // Expert 2 saw 40 rows in one step; expert 5 was active in 10 steps with one row each.
    std::vector<uint64_t> tokens(8u, 0u);
    std::vector<uint64_t> presence(8u, 0u);
    tokens[2] = 40u;
    tokens[5] = 10u;
    presence[2] = dsv::kHotPresenceUnit;
    presence[5] = 10u * dsv::kHotPresenceUnit;
    std::vector<std::pair<uint32_t, uint32_t>> up;
    dsv::select_hot_fp8_replacements(8u, 1u, tokens.data(), empty_slots(1u), true, up);
    check(up.size() == 1u && up[0].second == 2u, "token counts pick the one busy step (today)");
    dsv::select_hot_fp8_replacements(8u, 1u, presence.data(), empty_slots(1u), true, up);
    check(up.size() == 1u && up[0].second == 5u, "presence picks the expert active in most steps");

    auto resident = empty_slots(1u);
    resident[0].local_e = 5;
    std::vector<uint64_t> near(8u, 0u);
    near[5] = 1000u;
    near[1] = 1200u;
    dsv::select_hot_fp8_replacements(8u, 1u, near.data(), resident, false, up);
    check(up.empty(), "the 1.25x hysteresis still holds a resident expert");
}

void test_reuse_prof() {
    dsv::CmReuseProf prof;
    const uint32_t step1[8] = {0u, 1u, 2u, 1u, 0u, 0u, 0u, 0u};
    const uint32_t step2[8] = {0u, 0u, 4u, 1u, 3u, 0u, 0u, 0u};
    auto hot3 = [](uint32_t e) { return e == 3u; };
    prof.note_layer(3, step1, 8u, hot3);
    const dsv::CmReuseCounts c1 = prof.take_step();
    check(c1.active == 3u && c1.prev == 0u && c1.hot == 1u, "first step: nothing was active before");
    prof.note_layer(3, step2, 8u, hot3);
    prof.note_layer(-1, step2, 8u, hot3);
    prof.note_layer(4, nullptr, 8u, hot3);
    const dsv::CmReuseCounts c2 = prof.take_step();
    check(c2.active == 3u && c2.prev == 2u && c2.hot == 1u, "second step: 2 of 3 were active the step before");
    char line[160];
    check(dsv::format_cm_reuse(line, sizeof(line), c2) > 0, "format writes");
    check(std::strcmp(line, "active=3 prev=66.7% hot=33.3%") == 0, std::string("format text: ") + line);
    check(prof.take_step().active == 0u, "take_step resets the step counts");
}

void test_env(const char* expect) {
    const uint32_t want = static_cast<uint32_t>(std::strtoul(expect, nullptr, 10));
    check(dsv::cm_hot_decode_interval() == want, std::string("env interval matches ") + expect);
}

}  // namespace

int main(int argc, char** argv) {
    test_parse();
    test_scores();
    test_selection();
    test_reuse_prof();
    test_env(argc > 1 ? argv[1] : "0");
    std::printf("test_dsv41_cm_hot_decode: %d checks, %d failures\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
