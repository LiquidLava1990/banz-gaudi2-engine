// CPU unit test for the three-stage CompactMoE kickoff (`BANZ_DSV41_CM_KICKOFF_3STAGE`).
//
// With the flag on, a small-M decode layer whose auto stage-1 kickoff holds 6 or more Up experts runs as three
// chains: gather + Up[0, 2), Up[2, k_up), then today's stage 2 (Up[k_up, n_eg) + mid + Down + rescale). Every other
// case (flag off, an explicit BANZ_DSV41_COMPACT_MOE_KICKOFF_E, large-M layers, a kickoff under 6 experts) keeps
// today's two chains. Boundaries stay at even expert counts. CTest runs the binary once per environment:
// argv[1] = expected flag state (0|1).

#include "banz_dsv41_experts.hpp"

#include <cstdio>
#include <cstring>
#include <string>

namespace {

int g_checks = 0;
int g_fails  = 0;

void check(bool cond, const std::string& msg) {
    ++g_checks;
    if (!cond) {
        ++g_fails;
        std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
    }
}

// Independent reference of the rule: two head experts when the flag is on, the layer is small-M, the kickoff count
// is auto and stage 1 would hold at least 6 Up experts; otherwise no middle stage (head == k_up).
uint32_t reference_head(uint32_t k_up, uint32_t cfg, bool m8, bool on) {
    const bool split = on && m8 && cfg == banz::dsv41::kCompactMoeKickoffAuto && k_up >= 6u;
    return split ? 2u : k_up;
}

void test_head_rule() {
    using namespace banz::dsv41;
    const uint32_t cfgs[] = {kCompactMoeKickoffAuto, 0u, 2u, 4u, 6u, 8u, 10u};
    for (uint32_t n = 0u; n <= 128u; ++n) {
        for (const uint32_t cfg : cfgs) {
            for (const bool m8 : {false, true}) {
                for (const bool scale : {false, true}) {
                    const uint32_t k_up = choose_cm_phase_k_up(n, cfg, m8, scale);
                    const std::string tag = "n_eg=" + std::to_string(n) + " cfg=" + std::to_string(cfg) +
                                            " small_m8=" + std::to_string(m8) + " scale=" + std::to_string(scale) +
                                            ": ";
                    const uint32_t off = choose_cm_kickoff_head(k_up, cfg, m8, false);
                    const uint32_t on  = choose_cm_kickoff_head(k_up, cfg, m8, true);
                    check(off == k_up, tag + "flag off keeps today's two stages");
                    check(on == reference_head(k_up, cfg, m8, true), tag + "flag on matches the reference rule");
                    check(on <= k_up && k_up <= n, tag + "stages [0,head) [head,k_up) [k_up,n) partition the layer");
                    if (on < k_up) {
                        check(on == kCmKickoffHeadUp && (on & 1u) == 0u && (k_up & 1u) == 0u,
                              tag + "boundaries stay at even expert counts");
                        check(k_up - on >= 4u && k_up + 4u <= n, tag + "middle and last stage both hold experts");
                    }
                }
            }
        }
    }
}

void test_live_points() {
    using namespace banz::dsv41;
    // 48-row decode on ds3b: kickoff scale on, small-M, auto kickoff. {n_eg, k_up, head}.
    const uint32_t pts[][3] = {{5u, 0u, 0u},   {6u, 2u, 2u},   {12u, 4u, 4u},  {13u, 6u, 2u},
                               {16u, 6u, 2u},  {19u, 8u, 2u},  {28u, 10u, 2u}, {96u, 10u, 2u}};
    for (const auto& p : pts) {
        const uint32_t k_up = choose_cm_phase_k_up(p[0], kCompactMoeKickoffAuto, true, true);
        const std::string tag = "n_eg=" + std::to_string(p[0]) + ": ";
        check(k_up == p[1], tag + "scaled kickoff is " + std::to_string(p[1]));
        check(choose_cm_kickoff_head(k_up, kCompactMoeKickoffAuto, true, true) == p[2],
              tag + "three-stage head is " + std::to_string(p[2]));
    }
    // An explicit kickoff count always wins: no middle stage.
    check(choose_cm_kickoff_head(8u, 8u, true, true) == 8u, "explicit KICKOFF_E=8 keeps two stages");
    // Large-M layers keep two stages.
    check(choose_cm_kickoff_head(8u, kCompactMoeKickoffAuto, false, true) == 8u, "large-M keeps two stages");
}

void test_parse() {
    using banz::dsv41::parse_cm_kickoff_3stage;
    check(!parse_cm_kickoff_3stage(nullptr) && !parse_cm_kickoff_3stage("") && !parse_cm_kickoff_3stage("0") &&
              !parse_cm_kickoff_3stage("2") && !parse_cm_kickoff_3stage("on") && !parse_cm_kickoff_3stage("1 "),
          "only \"1\" turns the flag on");
    check(parse_cm_kickoff_3stage("1"), "\"1\" turns the flag on");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2 || (std::strcmp(argv[1], "0") != 0 && std::strcmp(argv[1], "1") != 0)) {
        std::fprintf(stderr, "usage: %s <expected flag state 0|1>\n", argv[0]);
        return 2;
    }
    test_head_rule();
    test_live_points();
    test_parse();
    check(banz::dsv41::cm_kickoff_3stage_on() == (argv[1][0] == '1'), "env flag read as expected");
    std::printf("test_dsv41_cm_kickoff_3stage (expect %s): %d checks, %d failures\n", argv[1], g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
