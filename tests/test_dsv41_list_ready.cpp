// core/key_search/list_ready.hpp: the list-ready target stands only for a launch ending with idx_emit, and the guard finds
// rows whose list lost picks. Rows are shaped as attention probe p2 read them (48 rows at positions 2128 to 2175,
// window 128, list 640, kv_len 2257): the window prefix, then -1 where the 512 picks go. The hook point test reads
// core/session/key_index_hooks.hpp: the record after the lone select must say the launch does not end with idx_emit.
#include "../engine/include/banz/core/key_search/list_ready.hpp"

#include <array>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace lr = banz::core::key_search::list_ready;

namespace {

int g_checks = 0, g_fails = 0;
void check(bool ok, const char* what) {
    ++g_checks;
    if (ok) return;
    ++g_fails;
    std::printf("FAIL %s\n", what);
}

constexpr uint32_t kRows = 48u, kW = 128u, kLw = 640u;

std::vector<int32_t> meta_rows(int32_t c = 2129, int32_t step = 1) {
    std::vector<int32_t> m(kRows * 4u);
    for (uint32_t q = 0u; q < kRows; ++q) {
        const int32_t cq = c + step * int32_t(q);
        m[q * 4u + 0u] = int32_t(kW) + cq;
        m[q * 4u + 1u] = cq - 1;
        m[q * 4u + 2u] = 0;
        m[q * 4u + 3u] = int32_t(kW) + (cq < 512 ? cq : 512);
    }
    return m;
}

// The list with the first `picks` pick slots written (positions 0, 1, ..), the rest -1.
std::vector<int32_t> list_rows(uint32_t picks) {
    std::vector<int32_t> l(kRows * kLw, -1);
    for (uint32_t q = 0u; q < kRows; ++q) {
        for (uint32_t s = 0u; s < kW; ++s) l[q * kLw + s] = int32_t(s);
        for (uint32_t s = kW; s < kW + picks && s < kLw; ++s) l[q * kLw + s] = int32_t(s);
    }
    return l;
}

uint32_t missing(const std::vector<int32_t>& meta, const std::vector<int32_t>& list, bool cand = false,
                 bool full = true) {
    return lr::rows_missing_picks(meta.data(), list.data(), 0u, 0u, kRows, lr::ListShape{kLw, kW, cand}, full).rows;
}

// Candidate tail: the last `tail` of the row's k pick slots set to -1 (positions at or past C in the last block).
std::vector<int32_t> with_tail(std::vector<int32_t> l, uint32_t k, uint32_t tail) {
    for (uint32_t q = 0u; q < kRows; ++q) {
        for (uint32_t s = kW + k - tail; s < kW + k; ++s) l[q * kLw + s] = -1;
    }
    return l;
}

void test_target() {
    std::array<uint64_t, lr::kLayers> t{};
    lr::note_launch(t, 14, 99u, true);
    check(t[14] == 99u, "fused select and emit chain: its target stands for the list");
    lr::note_launch(t, 14, 120u, false);
    check(t[14] == 0u, "lone select: no list-ready target (the builder waits for the whole chain), stale one cleared");
    lr::note_launch(t, 2, 0u, true);
    check(t[2] == 0u, "no target: none recorded");
    lr::note_launch(t, -1, 5u, true);
    lr::note_launch(t, 128, 5u, true);
    check(t[0] == 0u && t[127] == 0u, "layer out of range ignored");
}

void test_guard() {
    const std::vector<int32_t> meta = meta_rows(), early = list_rows(0u), done = list_rows(512u);
    check(missing(meta, early) == kRows, "list read before idx_emit: all 48 rows lost their picks");
    check(missing(meta, done) == 0u, "written list: none");
    std::string err;
    check(!lr::check_picks(meta.data(), early.data(), 0u, 0u, kRows, lr::ListShape{kLw, kW, false}, true, 14, &err) &&
              err.find("layer 14: 48 of 48 rows") != std::string::npos && err.find("512 entries -1") != std::string::npos,
          "guard refuses and names the layer, rows and lost entries");
    check(missing(meta, list_rows(1u)) == kRows, "1 of 512 picks written: every row refused");
    check(missing(meta, list_rows(48u)) == kRows, "48 of 512 picks written (2,048 row partial read): refused");
    check(missing(meta_rows(200, 0), list_rows(200u)) == 0u, "short chat, 200 groups past the window: its 200 picks pass");
    check(missing(meta_rows(200, 0), list_rows(199u)) == kRows, "short chat missing its last pick: refused");
}

void test_candidates_and_ends() {
    const std::vector<int32_t> meta = meta_rows(), done = list_rows(512u);
    check(missing(meta, with_tail(done, 512u, 7u), true) == 0u, "candidates: 7 trailing -1 (last partial block) pass");
    check(missing(meta, with_tail(done, 512u, 7u), false) == kRows, "no candidates: any -1 inside the picks refused");
    check(missing(meta, with_tail(done, 512u, 8u), true) == kRows, "candidates: 8 trailing -1 refused");
    check(missing(meta_rows(203, 0), with_tail(list_rows(203u), 203u, 5u), true) == 0u,
          "candidates, short chat (C 203, 5 past C in its last block): passes");
    for (const bool cand : {false, true}) {
        check(missing(meta, list_rows(0u), cand, false) == kRows, "ends check: nothing written refused");
        check(missing(meta, list_rows(1u), cand, false) == kRows, "ends check: 1 of 512 refused");
        check(missing(meta, list_rows(48u), cand, false) == kRows, "ends check: 48 of 512 refused");
        check(missing(meta, done, cand, false) == 0u, "ends check: written list passes");
        check(missing(meta_rows(200, 0), list_rows(200u), cand, false) == 0u, "ends check: short chat passes");
    }
    // Candidate lists: entries are ascending, so a legitimate -1 run sits only in the last 7 pick slots; the ends
    // check reads the first slot and the last slot before that run (w + k - 8).
    check(missing(meta, with_tail(done, 512u, 7u), true, false) == 0u, "ends check: candidate tail of 7 passes");
    check(missing(meta, with_tail(done, 512u, 8u), true, false) == kRows, "ends check: candidate tail of 8 refused");
    check(missing(meta, with_tail(done, 512u, 7u), false, false) == kRows, "ends check: no candidates, tail of 7 refused");
    check(missing(meta_rows(203, 0), with_tail(list_rows(203u), 203u, 7u), true, false) == 0u,
          "ends check: candidates, short chat (C 203) with a tail of 7 passes");
    check(missing(meta_rows(203, 0), with_tail(list_rows(203u), 203u, 8u), true, false) == kRows,
          "ends check: candidates, short chat (C 203) with a tail of 8 refused");
    // C of 4: K = 4 picks among the 8 slots of one block; all 4 may be positions at or past C, so all may be -1.
    for (const bool full : {false, true}) {
        check(missing(meta_rows(4, 0), list_rows(0u), true, full) == 0u,
              "candidates, C 4: four -1 entries are legitimate (all picks past C in the one block)");
        check(missing(meta_rows(4, 0), list_rows(0u), false, full) == kRows, "no candidates, C 4: four -1 refused");
    }
    std::vector<int32_t> hole = done;
    hole[3u * kLw + kW + 100u] = -1;
    check(missing(meta, hole, false, false) == 0u && missing(meta, hole, false, true) == 1u,
          "a hole inside the row: only the full scan (every 64th step) finds it");
}

// Host cost of one layer's check, in us: `rows` rows of 512 picks, the full scan and the ends check.
void bench() {
    for (const uint32_t rows : {48u, 2048u}) {
        std::vector<int32_t> meta(size_t(rows) * 4u), list(size_t(rows) * kLw);
        for (uint32_t q = 0u; q < rows; ++q) {
            meta[q * 4u + 0u] = 2257;
            meta[q * 4u + 1u] = 2128;
            meta[q * 4u + 3u] = int32_t(kLw);
            for (uint32_t s = 0u; s < kLw; ++s) list[size_t(q) * kLw + s] = int32_t(s);
        }
        for (const bool full : {true, false}) {
            const int reps = rows == 48u ? 20000 : 200;
            uint32_t  sink = 0u;
            const auto t0  = std::chrono::steady_clock::now();
            for (int i = 0; i < reps; ++i) {
                sink += lr::rows_missing_picks(meta.data(), list.data(), 0u, 0u, rows, lr::ListShape{kLw, kW, true}, full).want;
            }
            const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps;
            std::printf("BENCH rows %u %s: %.2f us a layer (%u)\n", rows, full ? "full" : "ends", us, sink / uint32_t(reps));
        }
    }
}

// The text of the call that starts at the first `call` after `from` in `s`, up to its closing ");".
std::string call_after(const std::string& s, const std::string& from, const std::string& call) {
    const size_t a = s.find(from);
    const size_t b = a == std::string::npos ? a : s.find(call, a);
    const size_t e = b == std::string::npos ? b : s.find(");", b);
    return e == std::string::npos ? std::string() : s.substr(b, e - b);
}

void test_hook_point() {
    std::string s;
    for (const char* file : {"session/key_index_hooks.hpp", "key_search/early_emit.hpp"}) {
        std::ifstream     src(std::string(BANZ_SOURCE_DIR) + "/engine/include/banz/core/" + file);
        std::stringstream text;
        text << src.rdbuf();
        check(!text.str().empty(), file);
        s += text.str();
    }
    const std::string rec = "record_mask_ready_target(";
    size_t n = 0u;
    for (size_t at = s.find(rec); at != std::string::npos; at = s.find(rec, at + 1u)) ++n;
    check(n == 3u, "the step records a list-ready target at exactly three places");
    const std::string fused = call_after(s, "r.mme_idx.run_post_ar_emit(", rec);
    const std::string lone  = call_after(s, "slots.select_list(lo, s, real_rows, e)", rec);
    check(fused.find("/*launch_ends_with_emit=*/true") != std::string::npos,
          "after the fused select and emit chain the target stands for the list");
    check(lone.find("/*launch_ends_with_emit=*/false") != std::string::npos,
          "after a lone select (idx_emit is a later trace op) no target stands for the list");
    const std::string trace = call_after(s, "inline bool launch_early_emit(", rec);
    check(trace.find("/*launch_ends_with_emit=*/true") != std::string::npos,
          "after the trace form's emit launches (BANZ_CORE_EARLY_SHARD_LIST) the target stands for the list");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]) == "bench") {
        bench();
        return 0;
    }
    test_target();
    test_guard();
    test_candidates_and_ends();
    test_hook_point();
    std::printf("test_dsv41_list_ready: %d checks, %d failed\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
