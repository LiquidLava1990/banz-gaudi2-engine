// banz/core/key_search/idx_paths.hpp: which path scored the key index on each launch of the first candidate layer (taken from
// the graph), counted on rank 0 under BANZ_DSV41_IDX_PATHS=1 once the launch went in: the chats in the step, the
// first line of each path and reason per chat class,
// the totals at a request end; the hook point tests read the sources.
#include "../engine/include/banz/core/key_search/idx_paths.hpp"

#include <cstdio>
#include <cstdint>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace ip = banz::core::key_search::idx_paths;

namespace {

int g_checks = 0, g_fails = 0;
void check(bool ok, const char* what) {
    ++g_checks;
    if (ok) return;
    ++g_fails;
    std::printf("FAIL %s\n", what);
}

std::string read_source(const char* rel) {
    std::ifstream     src(std::string(BANZ_SOURCE_DIR) + "/" + rel);
    std::stringstream text;
    text << src.rdbuf();
    return text.str();
}

void test_chats() {
    const std::vector<int32_t> slots = {3, 3, 5, 7, 7, 9}, pos = {10, 11, 400, 20, 21, -1};
    check(ip::chats_in_step(slots.data(), slots.size(), pos.data(), pos.size(), 6u) == 3u,
          "distinct slots of the real rows (a padding row's slot does not count)");
    check(ip::chats_in_step(slots.data(), slots.size(), pos.data(), pos.size(), 2u) == 1u, "only the first r_real rows");
    check(ip::chats_in_step(nullptr, 0u, pos.data(), pos.size(), 6u) == 1u, "no slot table: one chat");
    check(ip::chats_in_step(slots.data(), slots.size(), nullptr, 0u, 4u) == 3u, "no positions: every row is real");
    check(std::string(ip::chat_class(1u)) == "1" && std::string(ip::chat_class(2u)) == "2 to 4" &&
              std::string(ip::chat_class(4u)) == "2 to 4" && std::string(ip::chat_class(5u)) == "5 to 8" &&
              std::string(ip::chat_class(8u)) == "5 to 8" && std::string(ip::chat_class(9u)) == "9 or more",
          "chat classes 1, 2 to 4, 5 to 8, 9 or more");
}

void test_layer_from_the_graph() {
    struct Ops {
        const void* cand_select = nullptr;
    };
    const int                     mark = 0;
    std::map<int32_t, Ops> layers = {{2, Ops{}}, {28, Ops{&mark}}, {24, Ops{&mark}}, {8, Ops{}}};
    check(ip::first_cand_layer(layers) == 24, "the first layer with a candidate select op");
    check(ip::first_cand_layer(std::map<int32_t, Ops>{{2, Ops{}}}) == -1, "no candidate layer: -1");
    check(ip::layer() == -1, "no layer before the first step");
    ip::set_layer(24);
    ip::set_layer(28);
    check(ip::layer() == 24, "the layer is set once");
}

void test_counter() {
    ip::Counter c;
    check(c.totals_line() == "[IDX_PATHS] L24 launches since the last request end: matrix prefix 0, matrix dense 0, slow score 0",
          "totals before any step: every path at 0 (no step reached the indexer)");
    const std::string first = c.note(ip::Path::kMatrixDense, "", 1u);
    check(first == "[IDX_PATHS] L24 first launch on matrix dense at 1 chat in the step", "first dense step at 1 chat is said");
    check(c.note(ip::Path::kMatrixDense, "", 1u).empty(), "the second one is not");
    check(c.note(ip::Path::kMatrixDense, "", 3u) == "[IDX_PATHS] L24 first launch on matrix dense at 2 to 4 chats in the step",
          "a new chat class is said again");
    check(c.note(ip::Path::kSlow, "rows of several chats", 8u) ==
              "[IDX_PATHS] L24 first launch on slow score (rows of several chats) at 5 to 8 chats in the step",
          "slow score with its reason");
    check(!c.note(ip::Path::kSlow, "dense refused: no HBM for the dense scratch", 8u).empty(),
          "another reason of the slow score is said once too");
    c.note(ip::Path::kMatrixPrefix, "", 1u);
    check(c.totals_line() ==
              "[IDX_PATHS] L24 launches since the last request end: matrix prefix 1, matrix dense 3, slow score 2 "
              "(rows of several chats 1, dense refused: no HBM for the dense scratch 1)",
          "totals per path and slow reason");
    check(c.totals_line() == "[IDX_PATHS] L24 launches since the last request end: matrix prefix 0, matrix dense 0, slow score 0",
          "totals start again after each request end");
    check(c.note(ip::Path::kMatrixDense, "", 1u).empty(), "first lines stay said for the process");
    check(c.note(ip::Path::kMatrixWindows, "", 2u) ==
              "[IDX_PATHS] L24 first launch on matrix windows at 2 to 4 chats in the step",
          "BANZ_DSV41_IDX_RUNS: the windows of a step with rows of several chats are said");
    check(c.totals_line() == "[IDX_PATHS] L24 launches since the last request end: matrix prefix 0, matrix dense 1, "
                             "slow score 0, matrix windows 1",
          "windows in the totals once they ran (absent while 0, so lines without them stay as before)");
    check(c.note(ip::Path::kMatrixPlain, "", 1u) == "[IDX_PATHS] L24 first launch on matrix plain at 1 chat in the step",
          "a plain matrix launch (a layer without candidates) is said");
    check(c.totals_line() == "[IDX_PATHS] L24 launches since the last request end: matrix prefix 0, matrix dense 0, "
                             "slow score 0, matrix plain 1",
          "plain matrix launches in the totals");
}

void test_off_by_default() {
    check(!ip::on(), "BANZ_DSV41_IDX_PATHS unset: off, live output unchanged");
}

void test_hooks() {
    const std::string idx = read_source("engine/include/banz/core/key_search/mme_indexer.hpp");
    const std::string run = read_source("tools/banz_dsv41_runner.cpp");
    const auto body_of = [&idx](const char* head) {
        const size_t at = idx.find(head);
        return at == std::string::npos ? std::string() : idx.substr(at, idx.find("\n    }\n", at) - at);
    };
    const std::string body = body_of("bool run_layer("), plan = body_of("bool run_plan("),
                      chain = body_of("bool launch_layer_chain(");
    check(body.find("note_path(lid, rank, idx_paths::Path::kSlow, \"no layer plan\"") != std::string::npos,
          "run_layer says a layer with no plan");
    check(plan.find("idx_paths::Path::kSlow, several ? \"rows of several chats\" : \"rows or reach refused\"") !=
              std::string::npos,
          "run_plan says the refused rows, several chats apart");
    check(plan.find("idx_paths::Path::kSlow, \"candidate path off\"") != std::string::npos, "candidates off");
    const size_t prefix = chain.find("idx_paths::Path::kMatrixPrefix");
    check(prefix != std::string::npos && prefix > chain.rfind("dev.launch_temp_chain_sync"),
          "the prefix matrix path is counted only after its launch went in");
    const size_t plain = chain.find("lp.use_cand != 0u ? idx_paths::Path::kMatrixPrefix : idx_paths::Path::kMatrixPlain");
    check(plain != std::string::npos && plain > chain.rfind("dev.launch_temp_chain_sync") &&
              chain.find("if (ok) {") != std::string::npos,
          "every chain launch that went in is counted: plain layers (no candidates, the counted layer itself) too");
    const size_t ahead = body.find("idx_paths::Path::kMatrixPlain");
    check(ahead != std::string::npos && ahead > body.find("dev.launch_chain_async(*ch, err)"),
          "a chain built ahead (BANZ_DSV41_IDX_PREBUILD) is counted once its launch went in");
    const std::string wins = body_of("bool run_windows_layer(");
    const size_t counted = wins.find("idx_paths::Path::kMatrixWindows"), launched = wins.rfind("run_plan(dev, pi, wlp,");
    check(counted != std::string::npos && launched != std::string::npos && counted > launched,
          "the windows are counted after all of them went in");
    const size_t d = idx.find("bool run_cand_dense(");
    const std::string dense = d == std::string::npos ? std::string() : idx.substr(d, idx.find("\n    }\n", d) - d);
    const size_t dense_at = dense.find("idx_paths::Path::kMatrixDense");
    check(dense.find("idx_paths::Path::kSlow, std::string(\"dense refused: \") + why") != std::string::npos &&
              dense_at != std::string::npos && dense_at > dense.rfind("dev.launch_temp_chain_sync"),
          "run_cand_dense says its refusal, and dense only after its launch went in");
    const size_t check_note =
        dense.find("idx_paths::Path::kSlow, \"dense check mode, today's score kept\", path_chats");
    check(check_note != std::string::npos && check_note < dense.find("return run_cand_check("),
          "run_cand_dense counts the dense check mode as slow (today's score kept) before it runs the check");
    check(idx.find("idx_paths::kLayer") == std::string::npos && idx.find("lid != idx_paths::layer()") != std::string::npos,
          "the counted layer comes from the graph, not a fixed 24");
    const size_t doc = idx.find("// Candidate lists differ across rows (from 16,384 positions on)");
    check(doc != std::string::npos && idx.find("\n", idx.find("False keeps today", doc)) + 1 ==
                                          idx.find("    bool run_cand_dense(", doc),
          "run_cand_dense keeps its comment right above it");
    check(run.find("if (banz::dsv41::idx_paths::on()) banz::dsv41::idx_paths::say_totals();") != std::string::npos,
          "every request end says the totals");
    const std::string ses = read_source("engine/include/banz/core/session/key_index_hooks.hpp");
    const size_t idx_at = ses.find("idx = &r.active_idx.index_for(d, slots.arena);");
    const size_t hook   = ses.find("if (ks::idx_paths::on() && r.rank == 0u) ks::idx_paths::note_step(idx->layers, mmi == nullptr, in);");
    check(idx_at != std::string::npos && hook != std::string::npos && hook > idx_at &&
              ses.find("idx_paths::note_no_plan(in)") == std::string::npos,
          "each step sets the layer from the graph's index ops and says a step with no matrix plan");
}

void test_no_plan() {
    std::map<std::string, std::vector<uint8_t>> in;
    const int32_t slots[3] = {4, 4, 6}, pos[3] = {100, 101, 7};
    in["step.row_slots"].assign(reinterpret_cast<const uint8_t*>(slots), reinterpret_cast<const uint8_t*>(slots) + 12);
    in["step.positions"].assign(reinterpret_cast<const uint8_t*>(pos), reinterpret_cast<const uint8_t*>(pos) + 12);
    check(ip::step_chats(in) == 2u, "chats from the step inputs");
    check(ip::step_chats(std::map<std::string, std::vector<uint8_t>>{}) == 1u, "no step inputs: one chat");
}

}  // namespace

int main() {
    test_chats();
    test_layer_from_the_graph();
    test_counter();
    test_off_by_default();
    test_hooks();
    test_no_plan();
    std::printf("test_dsv41_idx_paths: %d checks, %d failed\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
