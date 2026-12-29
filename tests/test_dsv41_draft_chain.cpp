// CPU tests of the DS1U cuts of the gap between two decode steps (draft_chain in addons/dsv41/runner/banz_dsv41_mtp.hpp,
// BANZ_DSV41_DRAFT_CHAIN): the flag's bits, the tap collapse threshold and the early commit's rows.
#include "banz_dsv41_direct_decode.hpp"
#include "banz_dsv41_mtp.hpp"

#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace dc = banz::dsv41::draft_chain;
namespace dw = banz::dsv41;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool ok, const std::string& what) {
    if (ok) {
        ++g_pass;
        return;
    }
    ++g_fail;
    std::printf("FAIL %s\n", what.c_str());
}

void test_parse_bits() {
    struct Case {
        const char* text;
        uint32_t    want;
    };
    const Case cases[] = {{nullptr, 0u}, {"", 0u},   {"0", 0u},  {"1", 1u},   {"2", 2u},  {"3", 3u},
                          {"4", 0u},     {"7", 0u},  {"x", 0u},  {"1x", 0u},  {"-1", 0u}, {"01", 1u},
                          {" 1", 0u},    {"12", 0u}, {"99999999999999999999", 0u}};
    for (const Case& c : cases) {
        const std::string text = c.text == nullptr ? std::string("null") : std::string("'") + c.text + "'";
        check(dc::parse_bits(c.text) == c.want, "parse_bits(" + text + ") is " + std::to_string(c.want));
    }
}

void test_tap_collapse_rows() {
    check(dc::tap_collapse_min_rows(0u) == 8u, "flag off keeps the live 8-row threshold");
    check(dc::tap_collapse_min_rows(dc::kEarlyCommit) == 8u, "bit 1 alone keeps the live threshold");
    check(dc::tap_collapse_min_rows(dc::kCardTapCollapse) == 1u, "bit 2 collapses every row count on the card");
    check(dc::tap_collapse_min_rows(dc::kKnownBits) == 1u, "bits 1 and 2 together collapse every row count");
}

void test_early_commit_ends() {
    constexpr uint64_t kPositions = 1000u;
    constexpr uint32_t kDraftRows = 5u;
    const std::vector<dc::SettledRows> settled = {
        {0u, 10, 3u},   // kept rows 10..12: commits up to the next anchor, 13
        {1u, 20, 0u},   // kept nothing: nothing to commit
        {2u, -1, 2u},   // no position: left alone
        {3u, 993, 3u},  // next anchor 996: its draft block 996..1000 passes the room, the draft never runs
        {4u, 989, 6u},  // next anchor 995: block 995..999 fits
    };
    const std::vector<std::pair<uint32_t, int32_t>> ends = dc::early_commit_ends(settled, kPositions, kDraftRows);
    check(ends.size() == 2u, "two of five settled slots commit early, got " + std::to_string(ends.size()));
    check(ends.size() == 2u && ends[0] == std::make_pair(0u, int32_t(13)), "slot 0 commits up to its anchor 13");
    check(ends.size() == 2u && ends[1] == std::make_pair(4u, int32_t(995)), "slot 4 commits up to its anchor 995");
    const std::vector<dc::SettledRows> huge = {{5u, 2147483640, 100u}};
    check(dc::early_commit_ends(huge, ~uint64_t(0), kDraftRows).empty(), "an anchor past int32 is left alone");
}

// A stand-in for dw::MtpTapLog: logged rows by position, all of one width.
struct FakeTaps {
    uint32_t                                     w = 4u;
    std::vector<std::pair<int32_t, std::vector<uint16_t>>> rows;

    uint32_t width() const noexcept { return w; }

    const uint16_t* row(int32_t p) const noexcept {
        for (const auto& [pos, data] : rows) {
            if (pos == p) return data.data();
        }
        return nullptr;
    }
};

void test_early_launch_hit() {
    FakeTaps taps;
    for (int32_t p = 10; p < 13; ++p) {
        const uint16_t v = static_cast<uint16_t>(p);
        taps.rows.push_back({p, {v, uint16_t(v + 1u), uint16_t(v + 2u), uint16_t(v + 3u)}});
    }
    std::vector<uint16_t> sent;
    for (int32_t p = 10; p < 13; ++p) sent.insert(sent.end(), taps.row(p), taps.row(p) + taps.w);
    const dc::EarlyRun early{2u, 10, 3u};
    check(dc::early_launch_hit(early, 2u, 10, 3u, taps, sent), "the launch the early commit sent is a hit");
    check(!dc::early_launch_hit(dc::EarlyRun{}, 2u, 10, 3u, taps, sent), "no early launch is never a hit");
    check(!dc::early_launch_hit(early, 3u, 10, 3u, taps, sent), "another slot is a miss");
    check(!dc::early_launch_hit(early, 2u, 11, 3u, taps, sent), "another first row is a miss");
    check(!dc::early_launch_hit(early, 2u, 10, 2u, taps, sent), "another row count is a miss");
    std::vector<uint16_t> short_sent(sent.begin(), sent.end() - 1);
    check(!dc::early_launch_hit(early, 2u, 10, 3u, taps, short_sent), "sent bytes of another size are a miss");
    FakeTaps changed = taps;
    changed.rows[2].second[3] ^= 1u;
    check(!dc::early_launch_hit(early, 2u, 10, 3u, changed, sent), "one changed tap bit is a miss");
    FakeTaps missing = taps;
    missing.rows.erase(missing.rows.begin() + 1);
    check(!dc::early_launch_hit(early, 2u, 10, 3u, missing, sent), "a row no longer logged is a miss");
}

}  // namespace

int main() {
    test_parse_bits();
    test_tap_collapse_rows();
    test_early_commit_ends();
    test_early_launch_hit();
    std::printf("SUMMARY draft_chain pass=%d fail=%d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
