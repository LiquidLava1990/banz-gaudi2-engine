// Core first tiles (engine/include/banz/core/attention/first_tiles.hpp). Checks: off without the switch, both sides when
// it takes turns; a drained card's chains are cut as they were before the cut moved to the core (the old loop stands
// here); the first tiles' chains hold every tile once and in order, never cut a row block, start small and are few; a
// shard is read in one part only with the switch on and a thread a block; the attention file calls all of it.
// Usage: test_core_first_tiles <attention file>
#include "banz/core/attention/first_tiles.hpp"

#include <cstdio>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

namespace at = banz::core::attention;

int g_checks = 0, g_failures = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (ok) return;
    ++g_failures;
    std::printf("FAIL %s\n", what.c_str());
}

struct Tile {
    uint32_t qc = 0u;
};

std::vector<Tile> tiles_of(const std::vector<uint32_t>& per_block) {
    std::vector<Tile> t;
    for (uint32_t qc = 0u; qc < per_block.size(); ++qc) t.insert(t.end(), per_block[qc], Tile{qc});
    return t;
}

// The cut as it stood in the attention file.
uint32_t old_cut(const std::vector<Tile>& run_metas, size_t wi, size_t w_end, uint32_t w_idx, bool wide, uint32_t max_grp) {
    const uint32_t caps64[4] = {16u, 80u, 224u, 512u}, caps128[4] = {8u, 64u, 224u, 512u};
    const uint32_t rung = w_idx < 3u ? w_idx : 3u, cap = std::min<uint32_t>(wide ? caps128[rung] : caps64[rung], max_grp);
    uint32_t       w_n = 0u;
    while ((wi + w_n) < w_end) {
        const uint32_t cur_qc = run_metas[wi + w_n].qc;
        uint32_t       qc_len = 0u;
        while ((wi + w_n + qc_len) < w_end && run_metas[wi + w_n + qc_len].qc == cur_qc) ++qc_len;
        if (w_n > 0u && (w_n + qc_len) > cap) break;
        w_n += qc_len;
        if (w_n >= cap) break;
    }
    const size_t rem_after  = w_end - (wi + w_n);
    const size_t absorb_lim = (w_idx == 0u) ? 4u : 12u;
    if (rem_after > 0u && rem_after <= absorb_lim && (w_n + rem_after) <= max_grp) w_n += static_cast<uint32_t>(rem_after);
    return w_n;
}

std::vector<uint32_t> random_blocks(std::mt19937& rng) {
    std::vector<uint32_t> b(1u + rng() % 32u);
    const uint32_t        most = 1u + rng() % 24u;
    for (uint32_t& n : b) n = 1u + rng() % most;
    return b;
}

void test_old_cut() {
    std::mt19937 rng(7u);
    bool         same = true;
    for (int round = 0; round < 4000; ++round) {
        const std::vector<Tile> t    = tiles_of(random_blocks(rng));
        const bool              wide = round % 2 == 0;
        const uint32_t          most = round % 3 == 0 ? 384u : 512u;
        const size_t            end  = std::min<size_t>(t.size(), most);
        size_t                  at_  = rng() % 3u == 0u ? rng() % end : 0u;
        for (uint32_t w = 0u; at_ < end; ++w) {
            const uint32_t n = at::wave_tiles(t.data(), at_, end, w, at::drained_wave_cap(w, wide, most), most);
            same             = same && n > 0u && n == old_cut(t, at_, end, w, wide, most);
            at_ += std::max(n, 1u);
        }
    }
    check(same, "a drained card's chains are cut as before");
}

std::vector<uint32_t> first_cut(const std::vector<Tile>& t, bool wide, uint32_t most) {
    std::vector<uint32_t> out;
    for (size_t i = 0u; i < t.size(); i += out.back()) {
        const uint32_t w = static_cast<uint32_t>(out.size());
        out.push_back(at::wave_tiles(t.data(), i, t.size(), w, at::first_wave_cap(w, wide, most), most));
        if (out.back() == 0u) return {};
    }
    return out;
}

void test_first_cut() {
    std::mt19937 rng(11u);
    bool         whole = true, uncut = true, small = true;
    for (int round = 0; round < 4000; ++round) {
        const std::vector<uint32_t> blocks = random_blocks(rng);
        const std::vector<Tile>     t      = tiles_of(blocks);
        const std::vector<uint32_t> cut    = first_cut(t, true, 384u);
        size_t                      sum    = 0u;
        for (const uint32_t n : cut) {
            sum += n;
            uncut = uncut && (sum == t.size() || t[sum - 1u].qc != t[sum].qc);
        }
        whole = whole && sum == t.size();
        small = small && !cut.empty() && (cut[0] <= std::max(8u, blocks[0]) + 4u);
    }
    check(whole, "every tile once");
    check(uncut, "no row block is cut");
    check(small, "the first chain is one block or up to 8 tiles, and a rest of up to 4");
    // A recorded 40K list: 16 blocks, about 7 tiles each.
    check(first_cut(tiles_of(std::vector<uint32_t>(16u, 7u)), true, 384u) == std::vector<uint32_t>({7u, 21u, 70u, 14u}), "7 21 70 14");
    check(first_cut(tiles_of(std::vector<uint32_t>(16u, 2u)), true, 384u) == std::vector<uint32_t>({8u, 24u}), "4K: 8 24");
    check(at::first_wave_cap(9u, true, 384u) == 384u && at::first_wave_cap(0u, false, 384u) == 16u, "caps end at the most, 64 rows start at 16");
}

void test_switch() {
    check(!at::first_tiles_on(), "off without the switch");
    std::string why;
    check(at::g_first_tiles_turns.open("0", "1", why) && !at::first_tiles_on(), "turns: side a is off");
    at::g_first_tiles_turns.turn(1u);
    check(at::first_tiles_on(), "turns: side b is on");
    at::g_first_tiles_turns.close();
    check(!at::first_tiles_on(), "closed: off again");
    check(!at::g_first_tiles_turns.open("0", "2", why), "takes 0 and 1 only");
    check(at::shard_read_parts(false, 4u, 8u) == 2u && at::shard_read_parts(true, 4u, 8u) == 1u &&
              at::shard_read_parts(true, 9u, 8u) == 2u, "one part only when on and a thread a block");
    at::FirstTilesTally tally;
    check(tally.note(4u), "the first list is told");
    bool quiet = true;
    for (int i = 1; i < 256; ++i) quiet = quiet && !tally.note(3u);
    check(quiet && tally.note(3u) && tally.lists() == 257u && tally.chains() == 4u + 256u * 3u, "then every 256th");
}

void test_source(const char* path) {
    std::ifstream     f(path);
    std::stringstream s;
    s << f.rdbuf();
    const std::string a   = s.str();
    const auto        has = [&](const char* t) { return a.find(t) != std::string::npos; };
    check(has("#include \"banz/core/attention/first_tiles.hpp\""), "attention includes it");
    check(has("shard_read_parts("), "the shard read asks for its parts");
    check(has("first_wave_cap(") && has("drained_wave_cap(") && has("wave_tiles("), "both ladders and the cut are the core's");
    check(!has("kProgCaps128"), "no second copy of the ladder");
    check(has("list_waited = true;"), "the early wait on the list says the card is idle");
    check(has("[FIRST_TILES]"), "a proof line");
}

}  // namespace

int main(int argc, char** argv) {
    test_switch();
    test_old_cut();
    test_first_cut();
    if (argc > 1) test_source(argv[1]);
    else check(false, "usage: test_core_first_tiles <attention file>");
    std::printf("test_core_first_tiles: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
