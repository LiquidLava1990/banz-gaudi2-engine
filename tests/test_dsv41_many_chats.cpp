// More than 8 chats: BANZ_DSV41_MTP_FULL_SLOTS moves the last chat count that drafts at full depth, and the boot
// warms the 128 row bucket when BANZ_DSV41_PREWARM_BUCKETS names it. Unset, both do what they did.
#include "banz_dsv41_mtp.hpp"
#include "banz_dsv41_serve.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

namespace mtp = banz::dsv41::mtp;
namespace pw  = banz::dsv41::prewarm;

int g_checks = 0;
int g_failed = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (ok) return;
    ++g_failed;
    std::fprintf(stderr, "FAILED: %s\n", what.c_str());
}

mtp::MtpConfig auto_config(const char* full_slots) {
    if (full_slots == nullptr) unsetenv("BANZ_DSV41_MTP_FULL_SLOTS");
    else setenv("BANZ_DSV41_MTP_FULL_SLOTS", full_slots, 1);
    setenv("BANZ_DSV41_NEXTN", "auto", 1);
    return mtp::parse_mtp_config_from_env();
}

uint32_t today(uint32_t chats) { return chats == 0u ? 0u : chats <= 8u ? 5u : chats <= 24u ? 3u : 0u; }

void test_off_is_today() {
    for (const char* raw : {static_cast<const char*>(nullptr), "", "0", "7", "25", "16x", "-1", "off"}) {
        const mtp::MtpConfig cfg = auto_config(raw);
        for (uint32_t n = 0u; n <= 64u; ++n) {
            check(mtp::choose_draft_depth(cfg, n) == today(n),
                  std::string(raw == nullptr ? "unset" : raw) + " at " + std::to_string(n) + " chats");
        }
    }
}

void test_sixteen_at_full_depth() {
    const mtp::MtpConfig cfg = auto_config("16");
    for (uint32_t n = 1u; n <= 64u; ++n) {
        const uint32_t want = n <= 16u ? 5u : n <= 24u ? 3u : 0u, got = mtp::choose_draft_depth(cfg, n);
        check(got == want, std::to_string(n) + " chats draft " + std::to_string(got));
        check(n > 24u || n * (got + 1u) <= 96u, std::to_string(n) + " chats fit the 96 row bucket");
    }
}

// A fixed depth and drafting switched off do not read the ladder.
void test_other_modes() {
    mtp::MtpConfig cfg = auto_config("16");
    cfg.mode           = mtp::MtpMode::Fixed;
    cfg.fixed_nextn    = 4u;
    check(mtp::choose_draft_depth(cfg, 12u) == 4u && mtp::choose_draft_depth(cfg, 32u) == 4u, "a fixed depth stays");
    cfg.mode = mtp::MtpMode::Off;
    check(mtp::choose_draft_depth(cfg, 12u) == 0u, "off stays off");
}

}  // namespace

int main() {
    test_off_is_today();
    test_sixteen_at_full_depth();
    test_other_modes();
    std::printf("many_chats: %d checks, %d failed\n", g_checks, g_failed);
    return g_failed == 0 ? 0 : 1;
}
