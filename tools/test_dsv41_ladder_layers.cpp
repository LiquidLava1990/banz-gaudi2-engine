// test_dsv41_ladder_layers: the layers a DeepSeek launch runs under the prompt ladder (banz_dsv41_session.hpp
// launch_ladder_layers, BANZ_PROMPT_LADDER and BANZ_CORE_LADDER_LAYERS), host only. Today's rule unchanged when the
// rows carry no ladder start: a launch of rows all before their ladder end runs the lower layers, any other runs all;
// with a start (rs2's 1 chat 14K prompt, R 2,031: start 9,512, end 8,192) the piece [8,192, 10,240) runs 27 layers,
// the two after it all 40; a row that reads anything back, a slot of 16 rows or fewer, or a row of a chat without a
// ladder sharing the launch makes it run all. BANZ_CORE_LADDER_ROWS: the layers a launch may change its plan at, what it
// takes from one real plan to a smaller one, and the step inputs of the later leg.
#include "../engine/tests/dsv41_step_window.hpp"
#include "banz_dsv41_session.hpp"

#include <cstdio>
#include <memory>
#include <string>
#include <vector>

namespace {

namespace act = banz::act;
namespace dw  = banz::dsv41;
namespace ss  = banz::dsv41::session;

int g_checks = 0, g_fails = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_fails;
        std::printf("FAIL %s\n", what.c_str());
    }
}

banz::core::PromptLadder live_ladder() {
    banz::core::PromptLadder l{40u, 21u, 128u, 160u};
    l.resume_rows = 2031u;
    return l;
}

// Rows [from, to) of slot `slot` with ladder end `end` and start `start`, and the launch holding them all.
void add_rows(std::vector<ss::BatchRow>& rows, ss::Launch& l, uint32_t slot, int32_t from, int32_t to, int32_t end,
              int32_t start) {
    for (int32_t p = from; p < to; ++p) {
        ss::BatchRow w{};
        w.slot_id     = slot;
        w.position    = p;
        w.ladder_end  = end;
        w.ladder_from = start;
        l.at.push_back(rows.size());
        rows.push_back(w);
    }
}

uint32_t layers_of(int32_t from, int32_t to, int32_t end, int32_t start) {
    std::vector<ss::BatchRow> rows;
    ss::Launch                l{};
    add_rows(rows, l, 0u, from, to, end, start);
    return ss::launch_ladder_layers(live_ladder(), rows.data(), l);
}

void test_today_unchanged() {
    check(layers_of(0, 2048, 8192, 0) == 21u, "today: a piece before the end runs the lower layers");
    check(layers_of(8192, 10240, 8192, 0) == 0u, "today: a piece at the end runs all");
    check(layers_of(6144, 8193, 8192, 0) == 0u, "today: one row past the end runs all");
    check(layers_of(0, 16, 8192, 0) == 0u, "today: 16 rows of a slot run all (direct decode)");
    check(ss::launch_ladder_layers(banz::core::PromptLadder{}, nullptr, ss::Launch{}) == 0u, "no ladder: all");
}

void test_layers_per_launch() {
    check(layers_of(0, 2048, 8192, 9512) == 21u, "layers: a piece before the end runs the lower layers");
    check(layers_of(8192, 10240, 8192, 9512) == 27u, "layers: [8,192, 10,240) runs 27 layers");
    check(layers_of(10240, 12288, 8192, 9512) == 0u, "layers: [10,240, 12,288) runs all");
    check(layers_of(8192, 9512, 8192, 9512) == 21u, "layers: rows below the start run the lower layers");
    check(layers_of(8192, 9513, 8192, 9512) == 22u, "layers: the start row adds the first upper layer");
    check(layers_of(9000, 9016, 8192, 9512) == 0u, "layers: 16 rows of a slot run all (direct decode)");
    std::vector<ss::BatchRow> rows;
    ss::Launch                l{};
    add_rows(rows, l, 0u, 8192, 10240, 8192, 9512);
    rows.back().want_greedy = true;
    check(ss::launch_ladder_layers(live_ladder(), rows.data(), l) == 0u, "layers: a row read back runs all");
    rows.back().want_greedy = false;
    rows.back().tree_meta   = 3u;
    check(ss::launch_ladder_layers(live_ladder(), rows.data(), l) == 0u, "layers: a tree row runs all");
    rows.back().tree_meta = 0u;
    add_rows(rows, l, 1u, 0, 40, 0, 0);
    check(ss::launch_ladder_layers(live_ladder(), rows.data(), l) == 0u,
          "layers: a chat without a ladder in the launch makes it run all");
    std::vector<ss::BatchRow> two;
    ss::Launch                m{};
    add_rows(two, m, 0u, 9216, 10240, 8192, 9512);
    add_rows(two, m, 1u, 0, 1024, 30720, 31000);
    check(ss::launch_ladder_layers(live_ladder(), two.data(), m) == 27u,
          "layers: two laddered chats in one launch run the most either needs");
}

// A plan of layers 20, 23, 24 and 25 over `rows` rows, as make_bucket plans one, at arena `arena` (no card).
std::unique_ptr<ss::BucketPlan> plan_of(const std::string& repo, uint32_t rows, uint64_t arena) {
    auto                 b = std::make_unique<ss::BucketPlan>();
    dw::DriverOptions    o;
    std::string          err;
    o.spec_path       = repo + "/models/deepseek_v4_1_flash_1214.json";
    o.world           = 4u;
    o.rows            = rows;
    o.layers          = {20u, 23u, 24u, 25u};
    o.indexer_on_card = true;
    o.kernel_mode     = dw::KernelMode::Rgemv;
    bool ok           = b->driver.compile(o, &err);
    if (ok) b->views = banz::testing::fake_step_views(b->driver.graph(), rows);
    ok = ok && b->driver.plan(banz::testing::fake_weight_addrs(b->driver.graph(), true), dw::external_views(b->views), &err);
    for (auto& x : b->views.indexer) x.cand_va = arena + (1ull << 40u);  // a list of the plan's own
    b->arena = arena;
    check(ok, "a plan of " + std::to_string(rows) + " rows: " + err);
    return b;
}

void test_list_free_layers() {
    std::vector<dw::DenseKvVa> kv(40u);
    std::vector<size_t>        lists(40u);
    for (size_t i = 0u; i < kv.size(); ++i) {
        kv[i].layer = int32_t(i);
        lists[i]    = i;
        for (const size_t s : {2u, 8u, 14u, 20u, 24u, 28u, 32u, 36u}) lists[i] = i >= s ? s : lists[i];
    }
    check(ss::list_free_layers(kv, lists) == std::vector<uint32_t>{1u, 2u, 8u, 14u, 20u, 24u, 28u, 32u, 36u},
          "rows: a launch changes its plan only at a layer with a list of its own");
    check(ss::list_free_layers(kv, {}).empty(), "rows: no list sources known, no change");
}

void test_carry_of_real_plans(const std::string& repo) {
    ss::Rank  r;
    ss::Config cfg{};
    cfg.world = 4u, cfg.max_slots = 3u;
    r.cfg     = &cfg;
    auto a = plan_of(repo, 1024u, 1ull << 36u), b = plan_of(repo, 512u, 1ull << 36u);
    dw::DriverOptions o;
    o.spec_path = repo + "/models/deepseek_v4_1_flash_1214.json";
    o.layers    = {20u};
    std::string err;
    check(r.driver.compile(o, &err), "the rank's one row graph: " + err);
    const auto& c = ss::ladder_carry_of(r, *a, *b, 24u);
    check(c.size() == 3u && c.back().name == "block list" && c.back().row_bytes == 2048u * 4u &&
              c.back().from == a->views.indexer.front().cand_va && c.back().to == b->views.indexer.front().cand_va,
          "rows: the streams, the mix weights and the block list are taken along");
    for (size_t i = 0u; i + 1u < c.size(); ++i) {
        const act::PlannedBuffer *x = a->driver.activation_plan().find(c[i].name), *y = b->driver.activation_plan().find(c[i].name);
        check(x != nullptr && y != nullptr && c[i].from == a->arena + x->offset && c[i].to == b->arena + y->offset &&
                  c[i].lanes == (c[i].name == "L23.ffn_pre" ? 4u : 1u),
              "rows: " + c[i].name + " at its two places");
    }
    check(&ss::ladder_carry_of(r, *a, *b, 24u) == &c, "rows: worked out once");
    check(ss::ladder_carry_of(r, *b, *a, 24u).empty(), "rows: never into a larger plan");
    std::string why;
    check(ss::leg_inputs_known(*b, banz::core::ladder_cut_op(b->driver.trace().ops, 24u), why), "rows: inputs known: " + why);
    check(!ss::leg_inputs_known(*b, 0u, why), "rows: a leg from the first op on would miss the first mix weights");

    // 300 rows of a launch of 700 in the 1,024 row bucket go on in the 512 row one
    const auto words = [](size_t n, int32_t base) { std::vector<int32_t> w(n); for (size_t j = 0u; j < n; ++j) w[j] = base + int32_t(j); return ss::raw_bytes(w); };
    for (const act::PlannedBuffer& pb : b->driver.activation_plan().buffers) {
        if (pb.kind == act::Role::StepIn) r.cached_batch_in[pb.name] = pb.bytes == 512u * 4u ? words(1024u, 7000) : ss::Bytes(pb.bytes * 2u, 1u);
    }
    ss::LadderLeg leg{a.get(), &c, 24u, 400u, 400u, 1024u, false};
    ss::Inputs    in;
    ss::leg_inputs(r, leg, 300u, *b, in);
    const auto at = [&](const char* name, size_t j) { int32_t v = 0; std::memcpy(&v, in.at(name).data() + j * 4u, 4u); return v; };
    check(at("step.positions", 0u) == 7400 && at("step.positions", 299u) == 7699 && at("step.positions", 300u) == -1 &&
              at("step.positions", 511u) == -1 && at("step.row_slots", 299u) == 7699 && at("step.row_slots", 300u) == 3 &&
              at("step.token_ids", 300u) == 0,
          "rows: the leg's words are the launch's last rows, padded as a launch is");
    check(r.step_in_dev_va.at("step.ffn_pre") == ~0ULL && in.count("step.ffn_pre") == 0u, "rows: an unread input is not sent");
}

}  // namespace

int main(int argc, char** argv) {
    test_today_unchanged();
    test_layers_per_launch();
    test_list_free_layers();
    if (argc > 1) test_carry_of_real_plans(argv[1]);
    check(argc > 1, "usage: test_dsv41_ladder_layers REPO");
    std::printf("test_dsv41_ladder_layers: %d checks, %d failures\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
