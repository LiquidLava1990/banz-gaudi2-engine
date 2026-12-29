// CTest tpc_variants_ran: the proof that a kernel variant (BANZ_TPC_VARIANTS) RAN, not only loaded.
//   The core book (banz/core/variant_runs.hpp): one "[TPC_VARIANTS] ran <variant>.o for <kernel> (op, layer, rows)"
//   line at a kernel's first launch, a count line at 16, 32, 64, ... launches and one at the end; nothing for a kernel
//   without a variant; an empty book costs nothing.
//   The executor (StepExecutor::LiveDispatch on the CPU recording port, the 2 layer MoE window of the 1214): every
//   launch of the variant kernel counts once a step, in chain segments, in a kept chain image a later step replays and
//   in lone ops; only rank 0 keeps a book; a refused switch or an unset one keeps it empty.
//   The key list kernel (banz/core/key_search/list_form.hpp): off, every launch runs the op's own slot; by turns a side
//   runs its own kernel, its launches and its form are kept apart, and the proof counts each kernel's launches.
#include "banz/core/variant_runs.hpp"
#include "banz/core/key_search/list_form.hpp"
#include "banz/dsv41_driver.hpp"
#include "banz/step_executor.hpp"
#include "banz/tpc_variants.hpp"
#include "dsv41_step_window.hpp"
#include "recording_port.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace vr = banz::core::variant_runs;
namespace dw = banz::dsv41;

namespace {

int g_checks   = 0;
int g_failures = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

constexpr uint64_t kArenaVa = 0x0000004000000000ull;
const std::vector<std::string> kMoeOps = {"dsv4_moe_gate", "moe_route", "moe_slots", "dsv4_moe_up", "moe_act",
                                          "dsv4_moe_down"};

// ---- The core book ----

void check_book_lines() {
    const vr::Book none;
    check(none.empty() && none.find("k1") < 0, "an empty book has no row");
    vr::Book book({{"k1", "k1_v2"}, {"k2", "k2_v"}});
    check(!book.empty() && book.rows().size() == 2u, "two rows");
    check(book.find("k1") == 0 && book.find("k2") == 1, "rows found by kernel name");
    check(book.find("k3") < 0 && book.find("k1_v2") < 0, "a kernel without a variant, or a variant name, has no row");
    const std::string first = book.note(0, "idx_emit", 2, 2048u);
    check(first == "[TPC_VARIANTS] ran k1_v2.o for k1 (op idx_emit, layer 2, rows 2048)", "the ran line: " + first);
    check(book.note(0, "idx_emit", 8, 2048u).empty(), "the ran line once a kernel");
    std::vector<std::string> counts;
    for (int n = 3; n <= 1024; ++n) {
        const std::string line = book.note(0, "idx_emit", 2, 2048u);
        if (!line.empty()) counts.push_back(line);
    }
    check(counts.size() == 7u, "count lines at 16, 32, 64, 128, 256, 512, 1024 launches: " +
                                   std::to_string(counts.size()));
    check(!counts.empty() && counts.front() == "[TPC_VARIANTS] launches k1_v2.o for k1: 16 (so far)",
          "the first count line: " + (counts.empty() ? std::string() : counts.front()));
    check(book.rows()[0].launches == 1024u && book.rows()[1].launches == 0u, "launches counted per row");
    check(book.rows()[0].first_line == first, "the ran line kept");
    const std::vector<std::string> end = book.end_lines();
    check(end.size() == 1u && end[0] == "[TPC_VARIANTS] launches k1_v2.o for k1: 1024 (end)",
          "end lines: a row with launches only");
    check(book.note(-1, "x", 0, 1u).empty() && book.note(2, "x", 0, 1u).empty(), "a row outside the book: no line");
}

// What a find costs a step with variants loaded: 2,000 ops against 3 rows (D, printed; no limit checked).
void report_find_cost() {
    const vr::Book book({{"banz_kernel_a_bf16", "banz_kernel_a_bf16_v2"},
                         {"banz_kernel_b_i32", "banz_kernel_b2_i32"},
                         {"banz_kernel_c", "banz_kernel_c_v2"}});
    std::vector<std::string> names;
    for (int i = 0; i < 2000; ++i) names.push_back("banz_op_kernel_" + std::to_string(i % 97) + "_bf16");
    const auto t0    = std::chrono::steady_clock::now();
    int        found = 0;
    for (int step = 0; step < 200; ++step) {
        for (const std::string& n : names) found += book.find(n) >= 0 ? 1 : 0;
    }
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    std::printf("find cost: %.2f us a 2,000 op step with 3 variant rows (%d found)\n", us / 200.0, found);
}

// ---- The executor on the recording port ----

struct Rig {
    banz::testing::RecordingPort port;  // declared first: it outlives the driver's executor
    dw::RankDriver               d;
    banz::LiveStepBuffers        b;
    std::string                  err;
};

bool rig_up(const std::string& repo, Rig& r, uint32_t rank, bool chained) {
    banz::testing::StepWindow w;
    w.op_names    = kMoeOps;
    w.rows        = 4u;
    w.rank        = rank;
    w.step_inputs = {"L0.ffn_in", "L0.ffn_in_q8", "L1.ffn_in", "L1.ffn_in_q8"};
    if (!banz::testing::plan_step_window(repo, w, r.d, r.err)) return false;
    r.port.chain_sync = true;
    r.d.executor().set_launch_port(&r.port);
    r.d.executor().set_chained_launches(chained);
    r.b = r.d.buffers(kArenaVa);
    return true;
}

bool step(Rig& r) {
    const banz::StepExecTrace t = r.d.executor().execute_live_step(r.d.request(), r.b);
    if (!t.ok) r.err = t.errors.empty() ? std::string("step failed") : t.errors.front();
    return t.ok;
}

// The first TPC kernel of the window and how many of its ops the step has.
std::pair<std::string, uint64_t> first_tpc_kernel(const banz::StepExecTrace& t) {
    std::string kernel;
    uint64_t    n = 0u;
    for (const auto& op : t.ops) {
        if (op.op_kind != banz::StepOpKind::TPC || op.tpc_kernel_name.empty()) continue;
        if (kernel.empty()) kernel = op.tpc_kernel_name;
        if (op.tpc_kernel_name == kernel) ++n;
    }
    return {kernel, n};
}

ge::TpcVariantTable table_of(const std::string& kernel, const std::string& variant) {
    ge::TpcVariantTable t;
    t.rows.push_back(ge::TpcVariant{kernel, variant});
    return t;
}

void check_executor_counts(const std::string& repo) {
    Rig r;
    check(rig_up(repo, r, 0u, true), "chained rig plans: " + r.err);
    const auto [kernel, n] = first_tpc_kernel(r.d.trace());
    check(!kernel.empty() && n > 0u, "the window has a TPC kernel");
    r.d.executor().set_tpc_variant_table(table_of(kernel, "fake_v2"));
    check(step(r), "chained step runs: " + r.err);
    const vr::Book& book = r.d.executor().variant_runs();
    check(book.rows().size() == 1u && book.rows()[0].launches == n,
          "every op of the variant kernel counted once (" + std::to_string(n) + " wanted, " +
              std::to_string(book.rows().empty() ? 0u : book.rows()[0].launches) + " counted)");
    const std::string line = book.rows().empty() ? std::string() : book.rows()[0].first_line;
    check(line.rfind("[TPC_VARIANTS] ran fake_v2.o for " + kernel + " (op ", 0) == 0 &&
              line.find(", layer 0, rows ") != std::string::npos,
          "the ran line names variant, kernel, op, layer and rows: " + line);
    check(step(r), "second chained step runs (the kept chain image): " + r.err);
    check(book.rows()[0].launches == 2u * n, "a kept chain image a later step replays counts again");
    r.d.executor().set_launch_port(nullptr);

    Rig lone;
    check(rig_up(repo, lone, 0u, false), "unchained rig plans: " + lone.err);
    lone.d.executor().set_tpc_variant_table(table_of(kernel, "fake_v2"));
    check(step(lone), "unchained step runs: " + lone.err);
    check(lone.d.executor().variant_runs().rows().size() == 1u &&
              lone.d.executor().variant_runs().rows()[0].launches == n,
          "lone ops (issue_tpc) count the same");
    lone.d.executor().set_launch_port(nullptr);
}

// A step that fails after launches of the variant kernel were issued counts none of them: the ran line and the
// counts come only after the step's last drain (REVIEW16 R2). The unchained rig fails its 3rd prepared launch, after
// a launch of the variant kernel (the chained window is one chain launch, so a later failure has no call to hit).
void check_failed_step_counts_nothing(const std::string& repo) {
    struct Arm {
        bool        chained;
        const char* call;
        int         nth;
    };
    for (const Arm& a : {Arm{false, "launch_prepared", 3}}) {
        Rig r;
        const std::string name = std::string(a.chained ? "chained" : "unchained") + " step failing at " + a.call;
        check(rig_up(repo, r, 0u, a.chained), name + ": rig plans: " + r.err);
        const auto [kernel, n] = first_tpc_kernel(r.d.trace());
        r.d.executor().set_tpc_variant_table(table_of(kernel, "fake_v2"));
        r.port.fail_name = a.call;
        r.port.fail_nth  = a.nth;
        check(!step(r), name + ": the step fails (" + std::to_string(n) + " variant ops)");
        const vr::Book& book = r.d.executor().variant_runs();
        const uint64_t  got  = book.rows().empty() ? 0u : book.rows()[0].launches;
        check(got == 0u && (book.rows().empty() || book.rows()[0].first_line.empty()),
              name + ": no launch counted and no ran line (" + std::to_string(got) + " counted)");
        r.d.executor().set_launch_port(nullptr);
    }
}

void check_executor_quiet(const std::string& repo) {
    Rig r1;
    check(rig_up(repo, r1, 1u, true), "rank 1 rig plans: " + r1.err);
    const auto [kernel, n] = first_tpc_kernel(r1.d.trace());
    r1.d.executor().set_tpc_variant_table(table_of(kernel, "fake_v2"));
    check(step(r1) && r1.d.executor().variant_runs().empty(), "rank 1 keeps no book (" + std::to_string(n) + " ops)");
    r1.d.executor().set_launch_port(nullptr);

    Rig bad;
    check(rig_up(repo, bad, 0u, true), "refused table rig plans: " + bad.err);
    ge::TpcVariantTable refused = table_of(kernel, "fake_v2");
    refused.error = "BANZ_TPC_VARIANTS: refused";
    bad.d.executor().set_tpc_variant_table(refused);
    check(step(bad) && bad.d.executor().variant_runs().empty(), "a refused switch keeps the book empty");
    bad.d.executor().set_launch_port(nullptr);

    Rig unset;  // the process's table (BANZ_TPC_VARIANTS is not set for this test)
    check(rig_up(repo, unset, 0u, true), "unset switch rig plans: " + unset.err);
    check(step(unset) && unset.d.executor().variant_runs().empty(), "an unset switch keeps the book empty");
    unset.d.executor().set_launch_port(nullptr);
}

// ---- The key list kernel's switch ----

struct FakeRegistry {
    ge::TpcKernelSlot own, squeeze, other;
    const ge::TpcKernelSlot* find(const std::string& name) const noexcept {
        return name == ge::kKeyListEmitKernel ? &own : name == ge::kKeyListSqueezeKernel ? &squeeze : &other;
    }
};

void check_list_form_off(const FakeRegistry& reg) {
    namespace ks = banz::core::key_search;
    check(!ks::list_squeeze() && !ks::list_squeeze_needed(), "off by default: the squeeze kernel is not loaded");
    check(ks::list_slot(reg, ge::kKeyListEmitKernel) == &reg.own && ks::list_slot(reg, "x") == &reg.other, "off: the own slots");
    check(ks::list_form() == 0u && ks::list_bind_key(77u) == 77u, "off: today's chain and binding keys");
    ks::ListFormProof proof("test");
    check(proof.note(2u, false).empty() && proof.launches(false) == 0u, "off: no proof line and no count");
}

void check_list_form_turns(const FakeRegistry& reg) {
    namespace ks = banz::core::key_search;
    std::string why;
    check(!ks::g_list_squeeze_turns.open("0", "2", why), "a value that is not 0 or 1 is refused");
    check(ks::g_list_squeeze_turns.open("0", "1", why) && ks::list_squeeze_needed(), "the two kernels take turns: " + why);
    check(ks::list_slot(reg, ge::kKeyListEmitKernel) == &reg.own && ks::list_form() == 0u, "side 0: the own kernel, today's keys");
    ks::ListFormProof proof("test");
    check(proof.note(2u, false) == "[KEY_LIST_FORM] test rows=2 now=own launches own=1 squeeze=0", "the first launch says it");
    ks::g_list_squeeze_turns.turn(1u);
    check(ks::list_slot(reg, ge::kKeyListEmitKernel) == &reg.squeeze && ks::list_slot(reg, "x") == &reg.other,
          "side 1: the list emit alone changes its kernel");
    check(ks::list_form() == banz::core::ab::kFormListSqueeze && ks::list_bind_key(77u) != 77u, "side 1 keeps its own chains");
    check(ks::list_slot_kept(reg, ge::kKeyListEmitKernel) == nullptr && ks::list_slot_kept(reg, "x") == &reg.other,
          "a launch kept without the side takes no emit while they take turns");
    int lines = 0;
    for (int i = 0; i < 9; ++i) lines += proof.note(2u, true).empty() ? 0 : 1;
    check(lines == 4 && proof.launches(true) == 9u && proof.launches(false) == 1u, "lines at 1, 2, 4 and 8 launches");
    ks::g_list_squeeze_turns.close();
    check(!ks::list_squeeze(), "closed: the start's own value again");
}

// The executor on the key list ops of layer 2: each side's first step binds and prepares with its own text, its next
// step finds both kept; only the emit changes its text.
bool list_rig_up(const std::string& repo, Rig& r) {
    banz::testing::StepWindow w;
    w.op_names    = {"idx_select", "idx_emit"};
    w.layers      = {2u};
    w.layer_end   = 3;
    w.step_inputs = {"L2.idx_scores"};
    w.indexer     = true;
    w.external    = [](const banz::OpDispatchRecord& rec, const ge::LayerOpNode&, banz::binders::OpBindInput&,
                    banz::binders::TensorTable& t, std::string*) {
        const uint32_t rows = std::max(1u, rec.rows);
        t.view("cand", banz::binders::tensor_2d(0x0000007000000000ull, ge::kTpcDtInt32, 2048u, rows));
        t.view("list", banz::binders::tensor_2d(0x0000007100000000ull, ge::kTpcDtInt32, 640u, rows));
        return true;
    };
    if (!banz::testing::plan_step_window(repo, w, r.d, r.err)) return false;
    ge::TpcKernelImage img{};
    img.name     = ge::kKeyListSqueezeKernel;
    img.raw_size = 256u;
    img.text_bytes.assign(256u, 0x91u);
    if (!r.d.registry().register_image(img, 0x0000001900000000ull, &r.err)) return false;
    r.port.chain_sync = true;
    r.d.executor().set_launch_port(&r.port);
    r.d.executor().set_chained_launches(true);
    r.b = r.d.buffers(kArenaVa);
    return true;
}

void check_executor_list_form(const std::string& repo) {
    namespace ks = banz::core::key_search;
    Rig r;
    check(list_rig_up(repo, r), "list form rig plans: " + r.err);
    std::string why;
    check(ks::g_list_squeeze_turns.open("0", "1", why), why);
    const uint64_t own = r.d.registry().find(ge::kKeyListEmitKernel)->hbm_va, squeeze = 0x0000001900000000ull;
    for (const uint32_t turn : {0u, 1u, 2u, 3u}) {
        const std::string name = "turn " + std::to_string(turn);
        ks::g_list_squeeze_turns.turn(turn);
        r.port.tpc_texts.clear();
        check(step(r), name + " runs: " + r.err);
        const auto&  got  = r.port.tpc_texts;
        const size_t mine = size_t(std::count(got.begin(), got.end(), turn % 2u == 0u ? own : squeeze));
        const size_t not_mine = size_t(std::count(got.begin(), got.end(), turn % 2u == 0u ? squeeze : own));
        check(not_mine == 0u, name + ": no emit with the other side's text");
        check(mine == (turn < 2u ? 1u : 0u), name + ": prepared once a side, then kept (" + std::to_string(mine) + ")");
        check((r.d.executor().last_step_tpc_binds() == 0u) == (turn >= 2u), name + ": bound once a side, then kept");
    }
    ks::g_list_squeeze_turns.close();
    r.d.executor().set_launch_port(nullptr);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("usage: test_tpc_variants_ran REPO_ROOT\n");
        return 2;
    }
    check_book_lines();
    report_find_cost();
    check_executor_counts(argv[1]);
    check_executor_quiet(argv[1]);
    check_failed_step_counts_nothing(argv[1]);
    check_list_form_off(FakeRegistry{});
    check_list_form_turns(FakeRegistry{});
    check_executor_list_form(argv[1]);
    std::printf("test_tpc_variants_ran: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
