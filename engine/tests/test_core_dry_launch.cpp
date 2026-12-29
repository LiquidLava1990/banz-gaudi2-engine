// Core dry launch lines (engine/include/banz/core/dry_launch.hpp): a runner's --dry-launches list prints one line a
// launch with its fingerprint, the not planned and refused lines, and a total; fixed fake addresses and kernels come
// from one helper so every model's dry list uses the same layout rule. The text is checked byte for byte, because the
// integrator's dry check diffs it. No card.
#include "banz/core/dry_launch.hpp"

#include <cstdio>
#include <string>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool ok, const std::string& what) {
    ok ? ++g_pass : ++g_fail;
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
}

namespace dl = banz::core::dry_launch;
namespace pl = banz::core::part_launch;

std::string read_all(std::FILE* f) {
    std::string out;
    std::rewind(f);
    for (int c = std::fgetc(f); c != EOF; c = std::fgetc(f)) out.push_back(static_cast<char>(c));
    return out;
}

ge::TpcLaunchParams one_launch() {
    const pl::KernelRef k{"k", 0x10200000u, false, 0xC0DE0002u};
    return pl::bind(k, {ge::make_tpc_tensor_2d(0x2000000000u, ge::kTpcDtBf16, 64u, 4u)}, {4u, 1u}, {4u, 1u}, 24u);
}

void check_lines() {
    std::FILE* f = std::tmpfile();
    if (f == nullptr) return check(false, "tmpfile");
    dl::Log log(f);
    const auto p = one_launch();
    log.launch("chain_row_sampler", 4u, p);
    log.not_planned("chain_top64", 32u);
    log.refused("sync_top64", 8u);
    const int rc = log.finish();
    char want[512];
    const uint64_t fp  = pl::fingerprint(p);
    const uint64_t all = (1469598103934665603ull ^ fp) * 1099511628211ull;
    std::snprintf(want, sizeof want,
                  "[DRYLAUNCH] chain_row_sampler rows=4 kernel=10200000 tensors=1 srfs=2 grid=4x1 box=1x1 fp=%016llx\n"
                  "[DRYLAUNCH] chain_top64 rows=32 not planned\n"
                  "[DRYLAUNCH] sync_top64 rows=8 refused\n"
                  "[DRYLAUNCH] launches=1 all=%016llx\n",
                  static_cast<unsigned long long>(fp), static_cast<unsigned long long>(all));
    const std::string got = read_all(f);
    check(got == want, "the lines are the runner's dry format byte for byte");
    check(rc == 0 && log.lines() == 1u, "one launch line: finish says 0, lines 1");
    std::fclose(f);
    std::FILE* g = std::tmpfile();
    if (g == nullptr) return check(false, "tmpfile");
    dl::Log empty(g);
    check(empty.finish() == 1, "no launch line: finish says 1 (the check fails to print)");
    std::fclose(g);
}

struct FakeKernel {
    uint64_t va        = 0u;
    uint64_t code_hash = 0u;
};

void check_layout() {
    uint64_t a = 0u, b = 0u, c = 0u;
    dl::fake_addresses({&a, &b, &c}, 0x2000000000ull, 0x10000000ull);
    check(a == 0x2000000000ull && b == 0x2010000000ull && c == 0x2020000000ull, "fake addresses: base plus i steps");
    FakeKernel k0, k1;
    dl::fake_kernels({&k0, &k1}, 0x10000000ull, 0x100000ull, 0xC0DE0000ull);
    check(k0.va == 0x10000000ull && k1.va == 0x10100000ull && k0.code_hash == 0xC0DE0000ull &&
              k1.code_hash == 0xC0DE0001ull,
          "fake kernels: address steps and code hashes counted up");
    check(dl::kRows.size() == 7u && dl::kRows.front() == 1u && dl::kRows.back() == 32u, "row counts 1 to 32");
}

}  // namespace

int main() {
    check_lines();
    check_layout();
    std::printf("test_core_dry_launch: %d checks passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
