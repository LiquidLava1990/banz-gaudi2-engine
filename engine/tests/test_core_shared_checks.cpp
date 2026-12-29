// SPDX-License-Identifier: Apache-2.0
// CTest core_shared_checks: the rows a chat checks read their keys as one group (core/decoder/shared_checks.hpp). The
// layouts and their copies on paper; then the made up decoder of test_core_decoder.cpp over host memory: the logits of
// every checked row against the same step with rows read alone, each where its caller looks for it, launch by launch and
// as chains, also with the launches of a group run last first.
#define main test_core_decoder_main
#include "test_core_decoder.cpp"
#undef main

#include "decoder_chain_card.hpp"

namespace {

dec::SharedChecks layouts(uint32_t most) {
    dec::SharedChecks::Facts f;
    for (const uint32_t window : {2048u, 0u}) {
        dec::SharedChecks::Kind k;
        k.step.heads = 32u, k.step.kv_heads = 2u, k.step.head_dim = 128u;
        if (window > 0u) k.step.ring = {window, 2432u};
        k.step.sram_bytes = 48u << 20u, k.step.window_tile = true, k.step.merge_spread = true;
        k.layers = window > 0u ? 39u : 13u, k.keys = 2048u;
        f.kinds.push_back(k);
    }
    f.rates       = at::kGroupedRatesPages;
    f.most        = most;
    f.singles_run = [](uint32_t n) { return at::grouped_wave_rows(n, 2u); };
    return dec::SharedChecks(std::move(f));
}

std::vector<dec::StepRow> run_of(int32_t slot, int32_t from, int32_t n) {
    std::vector<dec::StepRow> r;
    for (int32_t p = from; p < from + n; ++p) r.push_back({p % 7, p, slot});
    return r;
}
void append(std::vector<dec::StepRow>& to, const std::vector<dec::StepRow>& more) { to.insert(to.end(), more.begin(), more.end()); }

void picked_layouts() {
    dec::SharedChecks s = layouts(304u);
    using Runs = std::vector<uint32_t>;
    check(s.layout(Runs{1u, 1u, 1u}).share == 0u, "chats without drafts read alone");
    const dec::CheckLayout one = s.layout(Runs{16u});
    check(one.share == 16u && one.groups == 1u && one.singles == 0u, "a chat of 16 rows is one group");
    const dec::CheckLayout eight = s.layout(Runs(8u, 16u));
    check(eight.share == 16u && eight.rows() == 128u, "eight chats of 16 rows: no copies");
    const dec::CheckLayout mixed = s.layout(Runs{1u, 12u, 1u, 9u});
    check(mixed.share > 0u && mixed.singles >= 2u && mixed.rows() <= 40u, "two chats alone, two in groups");
    check(s.layout(Runs{9u, 1u, 12u, 1u}) == mixed, "the order of the chats does not matter");
    check(layouts(20u).layout(Runs(8u, 5u)).share == 0u, "no layout past the largest step");
    for (const uint32_t n : {2u, 4u, 8u, 16u}) {
        const auto l = s.layout(Runs(16u, n));
        std::printf("[INFO] 16 chats of %u rows: %u alone, %u groups of %u, %u rows\n", n, l.singles, l.groups, l.share, l.rows());
    }
}

void laid_rows() {
    std::vector<dec::StepRow> rows = run_of(3, 40, 5);
    append(rows, run_of(1, 9, 1));
    append(rows, run_of(2, 100, 3));
    check(dec::check_runs(rows) == std::vector<uint32_t>{5u, 1u, 3u}, "the runs of three chats");
    std::vector<dec::StepRow> gap = run_of(0, 4, 2);
    append(gap, run_of(0, 7, 2));
    check(dec::check_runs(gap) == std::vector<uint32_t>{2u, 2u}, "a gap parts a run");
    const dec::CheckRows l = dec::lay_checks(rows, {2u, 4u, 4u});
    check(l.rows.size() == 18u && l.at.size() == rows.size(), "two alone and four groups of four");
    bool found = true, groups = true;
    for (size_t i = 0u; i < rows.size(); ++i) {
        const dec::StepRow& r = l.rows[l.at[i]];
        found = found && r.slot == rows[i].slot && r.position == rows[i].position && r.token == rows[i].token;
    }
    for (size_t g = 2u; g < l.rows.size(); g += 4u) {
        for (size_t i = g + 1u; i < g + 4u; ++i) {
            const int32_t step = l.rows[i].position - l.rows[i - 1u].position;
            groups = groups && l.rows[i].slot == l.rows[g].slot && (step == 0 || step == 1);
        }
    }
    check(found, "every row is found where it runs");
    check(groups, "a group is one chat with rising positions");
    check(l.rows[1].slot == 1 && l.rows[1].position == 9, "the copy of the row that stands alone");
}

struct Run {
    Rig                                    rig;
    banz::RankOrderReduce                  alone{1u};
    Setup                                  how{1u, sc::StepListMode::kBarrier};
    std::unique_ptr<ChainCard>             card;
    std::vector<std::vector<float>>        logits;  // of all checked rows, step after step

    bool start(const Shape& m, const MemorySource& w, bool shared, bool chained, std::string& err, bool waves = false) {
        dec::RankOptions o;
        o.context = 384u, o.slots = 4u, o.max_rows = 145u, o.row_buckets = true;
        setenv("BANZ_CORE_DECODER_MATRIX_ATTN", "pick", 1);
        if (shared) setenv("BANZ_CORE_DECODER_SHARED_CHECKS", "1", 1);
        if (chained) setenv("BANZ_CORE_DECODER_STEP_LEVELS", "1", 1);
        if (waves) setenv("BANZ_CORE_DECODER_WHOLE_WAVES", "1", 1);
        const bool ok = rig.start(spec_text(m), w, o, err);
        for (const char* n : {"BANZ_CORE_DECODER_MATRIX_ATTN", "BANZ_CORE_DECODER_SHARED_CHECKS", "BANZ_CORE_DECODER_STEP_LEVELS", "BANZ_CORE_DECODER_WHOLE_WAVES"}) unsetenv(n);
        if (!ok || !chained) return ok;
        card                 = std::make_unique<ChainCard>(rig, alone, how, 0u);
        card->reverse_groups = true;
        rig.rank.set_chain(card->link());
        return true;
    }
    bool check_step(const std::vector<dec::StepRow>& rows, std::string& err) {
        const auto n = static_cast<uint32_t>(rows.size());
        if (!rig.rank.step(rows, n, rig.port, {}, {}, &err)) return false;
        for (uint32_t r = 0u; r < n; ++r) {
            logits.emplace_back();
            if (!rig.rank.logits(r, logits.back(), &err)) return false;
        }
        return true;
    }
    // Three chats' prompts, then checks of uneven depth, one of them again after refused rows, past the window's wrap.
    bool play(const std::vector<std::vector<int32_t>>& t, std::string& err) {
        for (int32_t c = 0; c < 3; ++c) {
            if (!rig.rank.step(rows_of(t[size_t(c)], 0u, 120u + 11u * uint32_t(c), c), 1u, rig.port, {}, {}, &err)) return false;
        }
        std::vector<dec::StepRow> a = rows_of(t[0], 120u, 132u, 0), b = rows_of(t[0], 125u, 141u, 0);
        append(a, rows_of(t[1], 131u, 132u, 1));
        append(a, rows_of(t[2], 142u, 147u, 2));
        append(b, rows_of(t[1], 132u, 148u, 1));
        append(b, rows_of(t[2], 144u, 146u, 2));
        std::vector<float> none;
        std::string        why;
        const bool ok = check_step(a, err) && check_step(b, err) && check_step(rows_of(t[1], 148u, 164u, 1), err);
        check(!rig.rank.logits(16u, none, &why), "no logits past the caller's rows");
        return ok;
    }
};

void same_logits() {
    Shape m;
    m.theta = {500000.0, 0.0};
    m.heads = 32u;  // whole lines of 16 a key head, for the run of this test with the merge by lines
    const MemorySource                w(m);
    std::vector<std::vector<int32_t>> t;
    for (uint32_t c = 0u; c < 3u; ++c) t.push_back(text_of(200u, 21u + c, m.vocab));
    Run         apart, shared, chained, waves;
    std::string err;
    const bool  ok = apart.start(m, w, false, false, err) && shared.start(m, w, true, false, err) && chained.start(m, w, true, true, err) && waves.start(m, w, true, true, err, true) &&
                    apart.play(t, err) && shared.play(t, err) && chained.play(t, err) && waves.play(t, err);
    if (!ok) return check(false, "checking steps: " + err);
    double worst = 0.0, least = 1e9;
    for (size_t r = 0u; r < apart.logits.size(); ++r) {
        worst = std::max(worst, off(shared.logits[r], apart.logits[r]));
        if (r > 0u) least = std::min(least, off(shared.logits[r], apart.logits[r - 1u]));
    }
    std::printf("[INFO] %zu checked rows: at most %.4f off the rows read alone, a neighbour's at least %.4f\n", apart.logits.size(), worst, least);
    check(worst < kNear && least > 2.0 * kNear, "the logits of every checked row, each at its place");
    check(chained.logits == shared.logits, "as chains, groups run last first: the same bytes");
    check(waves.logits == shared.logits, "rows alone in whole waves: the same bytes");
    for (const uint32_t alone : {1u, 2u, 3u}) {
        std::vector<uint32_t> runs(alone, 1u);
        runs.push_back(16u);
        check(waves.rig.rank.laid_rows(runs) == 20u && shared.rig.rank.laid_rows(runs) == 16u + shared.rig.rank.run_rows(alone),
              std::to_string(alone) + " rows alone beside a group: one size for all counts in whole waves");
    }
    const std::vector<uint32_t> rows{16u, 16u, 2u};
    check(shared.rig.rank.laid_rows(rows) % 2u == 0u && apart.rig.rank.laid_rows(rows) == apart.rig.rank.run_rows(34u), "the size of a step from its chats' rows");
    const auto softmax = [](Run& r) { return r.rig.port.launches[dec::kMatrixSoftmaxKernel]; };
    check(softmax(shared) < softmax(apart), "fewer waves: " + std::to_string(softmax(shared)) + " in place of " + std::to_string(softmax(apart)));
}

void refused_settings() {
    const Shape        m;
    const MemorySource w(m);
    for (const char* name : {"BANZ_CORE_DECODER_SHARED_CHECKS", "BANZ_CORE_DRAFTER_MATRIX_ATTN"}) {
        Rig         rig;
        std::string err;
        setenv(name, "1", 1);
        check(!rig.start(spec_text(m), w, {}, err) && err.find(name) != std::string::npos, std::string(name) + " without the matrix form is refused: " + err);
        unsetenv(name);
    }
}

}  // namespace

int main() {
    picked_layouts();
    laid_rows();
    refused_settings();
    same_logits();
    std::printf("%s test_core_shared_checks: %d checks, %d failures\n", g_failures == 0 ? "PASS" : "FAIL", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
