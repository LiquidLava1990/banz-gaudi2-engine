// CTest window_chain: weight windows as chain ops (banz/window_chain.hpp), compiled by the launch layer's own compiler
// on the CPU. Every matrix job reads the bank that holds its part, for any order of the jobs; planted overruns are
// refused. Prints the bytes and the compile time of each chain.
#include "banz/window_chain.hpp"

#include <chrono>
#include <cstdio>
#include <map>
#include <random>

namespace {

using banz::WindowJob;
using banz::core::WindowPlan;
using banz::core::WindowRequest;

constexpr int      kTurns = 20;
constexpr uint32_t kIn = 2048u, kOut = 1024u;
constexpr uint64_t kPart = 2ULL * kIn * kOut, kA = 0x1001000000000000ULL, kC = kA + (1ULL << 32), kBank = 0x1000300000000000ULL;

int g_failed = 0, g_checks = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (ok) return;
    ++g_failed;
    std::printf("FAIL %s\n", what.c_str());
}

using Shapes = std::map<uint32_t, ge::MmeDescriptorTemplate>;

// The descriptors the engine makes itself when no cache file holds the shape.
Shapes shapes() {
    const ge::MmeDescriptorCache cache;
    Shapes                       out;
    for (uint32_t m = 16u; m <= 256u; m += 16u) {
        const auto t = cache.lookup_or_synthesize({m, kIn, kOut, ge::MmeDType::BF16, 0u, 0u, ge::MmeDType::BF16, 1u});
        check(t.has_value(), "a descriptor of " + std::to_string(m) + " rows");
        if (t) out[m] = *t;
    }
    return out;
}

// Jobs as a prompt piece has them: 1 to 3 a part, rows by part, then sorted by size as the runner sorts them.
std::vector<WindowJob> make_jobs(const Shapes& s, uint32_t parts, std::mt19937& rng) {
    std::vector<WindowJob> jobs;
    uint64_t               row = 0u;
    for (uint32_t e = 0u; e < parts; ++e) {
        for (uint32_t n = 1u + rng() % 3u; n > 0u; --n) {
            const uint32_t m = 16u * (1u + rng() % 16u);
            jobs.push_back({&s.at(m), kA + row * kIn * 2u, kC + row * kOut * 2u, e});
            row += m;
        }
    }
    std::stable_sort(jobs.begin(), jobs.end(), [](const auto& a, const auto& b) { return a.tmpl->key.m > b.tmpl->key.m; });
    return jobs;
}

ge::TpcLaunchParams expand(const WindowPlan& p, uint32_t w, uint64_t dst) {
    ge::TpcLaunchParams t{};
    t.kernel_text_hbm_va = 0x1001000900000000ULL;
    t.tensors.assign(6u, ge::make_tpc_tensor_2d(dst, ge::kTpcDtBf16, kOut, kIn * p.count(w)));
    t.srfs         = {1u, kOut, kIn, p.count(w), 1u, 0u};
    t.grid_size[0] = 4u;
    t.grid_size[1] = 16u;
    t.grid_size[2] = p.count(w);
    t.box_size[0]  = 2u;
    t.box_size[1]  = 8u;
    return t;
}

std::string build(const WindowPlan& p, const std::vector<WindowJob>& jobs, std::vector<ge::ChainOpSpec>& ops) {
    ops.clear();
    banz::WindowJobs  sorted;
    const std::string why = sort_jobs(p, jobs, sorted);
    if (!why.empty()) return why;
    return append_windows(p, all_windows(p), sorted, 0u, [&](uint32_t w, uint64_t dst) { return expand(p, w, dst); }, ops);
}

WindowPlan make_plan(uint32_t parts, uint32_t per_window, uint32_t banks) {
    WindowPlan p;
    const std::string why = plan_windows(WindowRequest{kBank, 48ULL << 20, kPart, parts, banks, per_window}, 64u,
                                         [](uint32_t) { return 16u; }, p);
    check(why.empty(), "plan: " + why);
    return p;
}

uint64_t written_at(const ge::ChainOpSpec& op) {
    const ge::BlockTpcTensor& t = op.tpc.tensors[0];
    return (uint64_t(t.base_addr_high) << 32) | t.base_addr_low;
}

// Walks the ops as the two queues see them: which part each bank slot holds when a job reads it.
void check_reads(const WindowPlan& p, const std::vector<WindowJob>& jobs, const std::vector<ge::ChainOpSpec>& ops,
                 const std::string& tag) {
    std::map<uint64_t, uint32_t> part_at, part_of_output;
    for (const WindowJob& j : jobs) part_of_output[j.c] = j.part;
    uint32_t window = 0u, reads = 0u, wrong = 0u;
    for (const ge::ChainOpSpec& op : ops) {
        if (op.engine_group == ge::kScalGroupTpc) {
            for (uint32_t i = 0u; i < p.count(window); ++i)
                part_at[written_at(op) + i * kPart] = p.first(window) + i;
            ++window;
            continue;
        }
        ++reads;
        const auto it = part_at.find(op.mme_addr_b);
        wrong += it == part_at.end() || it->second != part_of_output.at(op.mme_addr_c) ? 1u : 0u;
    }
    check(window == p.windows() && reads == jobs.size() && wrong == 0u,
          tag + ": " + std::to_string(wrong) + " of " + std::to_string(reads) + " jobs read another part");
}

ge::ChainBuildOptions options() {
    ge::ChainBuildOptions o{};
    o.enable_mme_b2b_no_eb = true;
    return o;
}

void test_chain(const Shapes& s, uint32_t parts, uint32_t per_window, uint32_t banks, std::mt19937& rng) {
    const std::string tag = std::to_string(parts) + " parts, " + std::to_string(per_window) + "x" + std::to_string(banks);
    const WindowPlan  p   = make_plan(parts, per_window, banks);
    std::vector<WindowJob>       jobs = make_jobs(s, parts, rng);
    std::vector<ge::ChainOpSpec> ops;
    for (int turn = 0; turn < 3; ++turn) {
        const std::string why = build(p, jobs, ops);
        check(why.empty(), tag + ": " + why);
        check_reads(p, jobs, ops, tag);
        std::shuffle(jobs.begin(), jobs.end(), rng);
    }
    ge::CompiledChainImages img{};
    std::string             err;
    bool                    ok = true;
    const auto              t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kTurns; ++i) ok = compile_chain_images(ops, ge::ChainSyncConfig{}, options(), img, &err) && ok;
    const double us =
        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / kTurns;
    check(ok && img.mme_op_count == jobs.size() && img.tpc_op_count == p.windows(), tag + ": compiles (" + err + ")");
    std::printf("%s: %zu jobs, %zu + %zu bytes, %.0f us\n", tag.c_str(), jobs.size(), img.tpc_img.size(), img.mme_img.size(), us);
}

void test_planted(const Shapes& s, std::mt19937& rng) {
    const WindowPlan             p    = make_plan(40u, 5u, 2u);
    std::vector<WindowJob>       jobs = make_jobs(s, 40u, rng);
    std::vector<ge::ChainOpSpec> ops;
    std::vector<WindowJob>       bad = jobs;
    bad[3].part                      = 40u;
    check(!build(p, bad, ops).empty(), "a job of a part that does not exist is refused");
    WindowPlan small = p; // the planted overrun: banks laid out for half a part
    small.part_bytes /= 2u;
    small.bank_bytes /= 2u;
    check(!build(small, jobs, ops).empty(), "a job that reads past its window is refused");
    bad.clear();
    for (const WindowJob& j : jobs)
        if (j.part >= 5u) bad.push_back(j);
    check(!build(p, bad, ops).empty(), "a window without a job is refused");
}

} // namespace

int main() {
    std::mt19937 rng(11u);
    const Shapes s = shapes();
    test_chain(s, 181u, 5u, 2u, rng);
    test_chain(s, 181u, 3u, 2u, rng);
    test_chain(s, 256u, 3u, 3u, rng);
    test_chain(s, 1u, 1u, 2u, rng);
    test_planted(s, rng);
    std::printf("window_chain: %d checks, %d failed\n", g_checks, g_failed);
    return g_failed == 0 ? 0 : 1;
}
