// CPU unit test for the CompactMoE Up-phase overlap flag (`BANZ_DSV41_CM_UP_OVERLAP`).
//
// The 2-expert Up pair burst fills all four SRAM slots, so its unpack must wait for every slot's MME:
// unpack and MME take turns. The per-expert dual unpack alternates SRAM halves, so the next expert's
// unpack runs under the current expert's MME. `BANZ_DSV41_CM_UP_OVERLAP=1` picks the dual path for Up
// and keeps the Down pair, which already alternates halves.
//
// The flags are read once per process, so CTest runs this binary once per environment and passes the
// expected schedule on the command line: <up pair at decode rows> <down pair> <up pair at prefill rows>.

#include "banz_dsv41_experts.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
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

constexpr uint32_t kDecodeRows[] = {4u, 8u, 24u, 32u, 48u, 64u, 96u, 128u};
constexpr uint32_t kPrefillRows  = 2048u;

bool parse_expect(const char* arg, bool& out) {
    if (std::strcmp(arg, "0") == 0) {
        out = false;
        return true;
    }
    if (std::strcmp(arg, "1") == 0) {
        out = true;
        return true;
    }
    return false;
}

void check_schedule(bool up_decode, bool down, bool up_prefill) {
    using namespace banz::dsv41;
    for (const uint32_t rows : kDecodeRows) {
        const std::string tag = "rows=" + std::to_string(rows);
        check(compact_moe_pair_unpack_up_on(rows) == up_decode,
              tag + ": Up pair burst expected " + (up_decode ? "on" : "off"));
        check(compact_moe_pair_unpack_down_on(rows) == down,
              tag + ": Down pair unpack expected " + (down ? "on" : "off"));
    }
    check(compact_moe_pair_unpack_up_on(kPrefillRows) == up_prefill,
          std::string("rows=2048: Up pair burst expected ") + (up_prefill ? "on" : "off"));
    check(compact_moe_pair_unpack_down_on(kPrefillRows) == down,
          std::string("rows=2048: Down pair unpack expected ") + (down ? "on" : "off"));
}

}  // namespace

int main(int argc, char** argv) {
    bool up_decode = false, down = false, up_prefill = false;
    if (argc != 4 || !parse_expect(argv[1], up_decode) || !parse_expect(argv[2], down) ||
        !parse_expect(argv[3], up_prefill)) {
        std::fprintf(stderr, "usage: %s <up pair decode 0|1> <down pair 0|1> <up pair prefill 0|1>\n", argv[0]);
        return 2;
    }
    const char* ov = std::getenv("BANZ_DSV41_CM_UP_OVERLAP");
    const char* pu = std::getenv("BANZ_DSV41_COMPACT_MOE_PAIR_UNPACK");
    check_schedule(up_decode, down, up_prefill);
    std::printf("test_dsv41_cm_up_overlap (CM_UP_OVERLAP=%s, PAIR_UNPACK=%s): %d checks, %d failures\n",
                ov != nullptr ? ov : "unset", pu != nullptr ? pu : "unset", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
