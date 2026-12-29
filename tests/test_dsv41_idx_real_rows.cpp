// BANZ_DSV41_IDX_REAL_ROWS (engine/include/banz/core/key_search/idx_real_rows.hpp): the rows a TPC index op's grid covers, its index
// space (today's formula, unchanged for the bucket's rows), the real rows of a step from its positions, and the hook
// points in core/key_search/slot_launch.hpp and core/session/key_index_hooks.hpp. Usage: test_dsv41_idx_real_rows <0|1> (the switch value this process expects).
#include "../engine/include/banz/core/key_search/idx_real_rows.hpp"

#include <cstdio>
#include <fstream>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace {

namespace ir = banz::core::key_search::idx_rows;

int g_checks = 0;
int g_fails  = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_fails;
        std::printf("FAIL %s\n", what.c_str());
    }
}

// The grid launch_active_idx_op built before the module (session.hpp at 11acd3a), kept here as the reference.
ir::Space old_space(uint32_t kind, uint32_t s_act, uint32_t rows) {
    constexpr uint32_t kTpcs = 24u;
    ir::Space sp;
    if (kind == 0u) {
        const uint32_t st = s_act / 128u;
        const uint32_t d1 = std::min(rows, kTpcs);
        const uint32_t d0 = std::max(1u, kTpcs / d1);
        sp.grid = {st, rows, 1u};
        sp.box  = {std::max(1u, (st + d0 - 1u) / d0), std::max(1u, (rows + d1 - 1u) / d1), 1u};
    } else {
        sp.grid = {1u, rows, 1u};
        sp.box  = {1u, std::max(1u, (rows + kTpcs - 1u) / kTpcs), 1u};
    }
    return sp;
}

uint32_t members(const ir::Space& sp) {
    uint32_t n = 1u;
    for (size_t i = 0; i < 3; ++i) n *= ir::ceil_div(sp.grid[i], sp.box[i]);
    return n;
}

std::vector<uint8_t> positions(uint32_t real, uint32_t bucket, uint32_t start) {
    std::vector<uint8_t> out(size_t(bucket) * 4u);
    for (uint32_t j = 0; j < bucket; ++j) {
        const int32_t p = j < real ? static_cast<int32_t>(start + j) : -1;
        std::memcpy(out.data() + size_t(j) * 4u, &p, 4u);
    }
    return out;
}

void test_space_same_as_before() {
    bool same = true;
    for (uint32_t kind = 0u; kind < 3u; ++kind) {
        for (uint32_t s_act : {128u, 1024u, 16384u, 65536u}) {
            for (uint32_t rows : {1u, 5u, 6u, 23u, 24u, 25u, 48u, 128u, 785u, 1095u, 2047u, 2048u, 4096u}) {
                const ir::Space a = ir::space(kind, s_act, rows), b = old_space(kind, s_act, rows);
                same = same && a.grid == b.grid && a.box == b.box;
            }
        }
    }
    check(same, "the module's index space equals the session's formula for every kind, slot count and row count");
    check(ir::space(0u, 16384u, 0u).grid[1] == 1u, "no rows gives an empty one member space, no division by zero");
}

void test_one_wave() {
    bool fits = true;
    for (uint32_t kind = 0u; kind < 3u; ++kind) {
        for (uint32_t rows = 1u; rows <= 2048u; ++rows) fits = fits && members(ir::space(kind, 16384u, rows)) <= 24u;
    }
    check(fits, "every row count from 1 to 2,048 still runs in one wave of at most 24 TPCs");
    check(ir::space(2u, 0u, 2048u).box[1] == 86u, "a 2,048 row select gives each TPC 86 rows");
    check(ir::space(2u, 0u, 785u).box[1] == 33u, "785 real rows give each TPC 33 rows");
    check(ir::ceil_div(785u, 86u) == 10u, "785 real rows in the 2,048 row grid land on 10 of 24 TPCs");
}

void test_launch_rows() {
    check(ir::launch_rows(2048u, 785u, false) == 2048u, "off: the bucket's rows");
    check(ir::launch_rows(2048u, 785u, true) == 1024u, "on: a short piece's rows up to the next grid step");
    check(ir::launch_rows(2048u, 1095u, true) == 1536u, "on: steps of 2^k and 1.5 x 2^k");
    check(ir::launch_rows(2048u, 100u, true) == 128u, "on: a 100 row last piece runs on 128 rows");
    check(ir::launch_rows(2048u, 5u, true) == 32u, "on: at least 32 rows");
    check(ir::launch_rows(2048u, 1600u, true) == 2048u, "on: past the last step below the bucket, the bucket");
    check(ir::launch_rows(256u, 100u, true) == 128u, "on: the smallest prompt bucket is cut too");
    check(ir::launch_rows(2048u, 0u, true) == 2048u, "on, real rows unknown: the bucket's rows");
    check(ir::launch_rows(2048u, 2048u, true) == 2048u, "on, a full piece: the bucket's rows");
    check(ir::launch_rows(2048u, 3000u, true) == 2048u, "on, more real rows than the bucket: the bucket's rows");
    bool decode_kept = true;
    for (uint32_t bucket : {1u, 4u, 5u, 6u, 8u, 16u, 24u, 32u, 48u, 64u, 72u, 96u, 128u}) {
        for (uint32_t real = 1u; real <= bucket; ++real) decode_kept = decode_kept && ir::launch_rows(bucket, real, true) == bucket;
    }
    check(decode_kept, "on: buckets under 256 rows (decode steps) keep their rows, so no new cache keys");
    std::set<uint32_t> grids;
    for (uint32_t real = 1u; real <= 2048u; ++real) grids.insert(ir::launch_rows(2048u, real, true));
    check(grids.size() == 13u, "on: a 2,048 row bucket launches on 13 row counts (32 to 2,048), not one a length");
}

void test_rows_of_positions() {
    const std::vector<uint8_t> tail = positions(785u, 2048u, 26624u);
    check(ir::rows_of_positions(tail.data(), tail.size(), 2048u) == 785u, "785 positions then padding: 785 rows");
    const std::vector<uint8_t> none = positions(0u, 2048u, 0u);
    check(ir::rows_of_positions(none.data(), none.size(), 2048u) == 0u, "no position: 0 rows");
    std::vector<uint8_t> hole = positions(100u, 128u, 0u);
    const int32_t minus = -1;
    std::memcpy(hole.data() + 40u * 4u, &minus, 4u);
    check(ir::rows_of_positions(hole.data(), hole.size(), 128u) == 100u, "a padded row inside counts up to the last real");
    check(ir::rows_of_positions(tail.data(), tail.size(), 500u) == 500u, "capped at the bucket's rows");
    check(ir::rows_of_positions(tail.data(), tail.size() - 1u, 2048u) == 0u, "a size not a multiple of 4: 0 rows");
    check(ir::rows_of_positions(nullptr, 8u, 2048u) == 0u, "no input: 0 rows");
}

std::string read_core(const char* file) {
    std::ifstream     src(std::string(BANZ_SOURCE_DIR) + "/engine/include/banz/core/" + file);
    std::stringstream text;
    text << src.rdbuf();
    return text.str();
}

size_t count(const std::string& s, const std::string& what) {
    size_t n = 0u;
    for (size_t at = s.find(what); at != std::string::npos; at = s.find(what, at + 1u)) ++n;
    return n;
}

void test_hook_points() {
    const std::string s = read_core("key_search/slot_launch.hpp"), h = read_core("session/key_index_hooks.hpp");
    check(!s.empty() && !h.empty(), "launch and hook sources are readable");
    check(s.find("const uint32_t grid_rows = idx_rows::launch_rows(lo.rows, ask.real_rows, idx_rows::on());") !=
              std::string::npos,
          "a slot launch takes its grid rows from the switch");
    check(s.find("const idx_rows::Space sp = idx_rows::space(ask.kind, ask.s_act, ask.slow_range() ? ask.range_rows : grid_rows);") != std::string::npos,
          "a slot launch builds its index space with the module");
    check(s.find("params.grid_size[1]       = lo.rows;") == std::string::npos &&
              s.find("params.grid_size[1] = lo.rows;") == std::string::npos,
          "no index op grid is put on the bucket's rows by hand any more");
    check(s.find("if (grid_rows != lo.rows) key = ActiveIdxCache::mix(key, grid_rows);") !=
              std::string::npos,
          "a cut launch has a cache key of its own; off keeps today's key");
    check(count(h, "slots.launch(lo,") == 3u && count(h, "slots.select_list(") == 2u,
          "five call sites: two scores, the block list's select, two of the key list's select");
    check(s.find("SlotAsk ask{2u, s_act, real_rows, /*async=*/true};") != std::string::npos,
          "the key list's select hands the step's real rows on");
    check(count(h, "s, real_rows") + count(h, "active[l], real_rows, e)") == 5u, "each call site passes the step's real rows");
    check(h.find("real_rows = pos.there ? rows_in_use(pos, UINT32_MAX) : 0u;") != std::string::npos, "the step's real rows come from its positions");
    check(s.find("if (grid_rows != lo.rows) idx_rows::note_first_cut(ask.kind, grid_rows, lo.rows);") != std::string::npos,
          "a cut launch prints the first cut line, the proof in a runner log that the path ran");
    check(s.find("c.launches.erase(victim);\n            idx_rows::note_evict();") != std::string::npos,
          "every eviction of the active index launch cache is counted in the runner log, switch on or off");
}

}  // namespace

int main(int argc, char** argv) {
    const bool want_on = argc > 1 && std::string(argv[1]) == "1";
    check(ir::on() == want_on, std::string("the switch reads ") + (want_on ? "on" : "off") + " in this process");
    test_space_same_as_before();
    test_one_wave();
    test_launch_rows();
    test_rows_of_positions();
    test_hook_points();
    ir::note_first_cut(2u, 785u, 2048u);
    ir::note_first_cut(2u, 23u, 2048u);  // prints nothing: one line a process
    for (int i = 0; i < 64; ++i) ir::note_evict();  // two lines: eviction 1 and eviction 64
    std::printf("test_dsv41_idx_real_rows: %d checks, %d failed\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
