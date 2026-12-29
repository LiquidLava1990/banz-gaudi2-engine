// Core part launch (engine/include/banz/core/part_launch.hpp): a part names its kernel, binds tensors, scalars and a
// grid, and runs it through the LaunchPort every step already uses. Checked against a recording port: the params that
// reach the port are byte for byte the ones the old hand built launch gave (the KV oracle's rule: box rows over the
// TPCs on the grid's long axis), an empty kernel never reaches the port, a failed launch names the part, and the
// counts add up. The two launch modes match their hand built forms too: prepared (the owner's cache hit relaunched,
// a miss bounds checked then staged raw) and inside the step chain (the op shell takes the launch). The dry launch
// fingerprint changes with any one byte of a launch; a dry sink takes the launches instead of the port. No card.
#include "banz/core/part_launch.hpp"
#include "recording_port.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool ok, const std::string& what) {
    ok ? ++g_pass : ++g_fail;
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
}

namespace pl = banz::core::part_launch;

std::vector<ge::BlockTpcTensor> two_tensors() {
    return {ge::make_tpc_tensor_2d(0x1000u, ge::kTpcDtBf16, 512u, 128u),
            ge::make_tpc_tensor_2d(0x9000u, ge::kTpcDtInt32, 128u, 1u)};
}

// The launch as tools/banz_dsv41_kv_oracle.hpp built it by hand before it used the core part.
ge::TpcLaunchParams by_hand(uint64_t va, bool small_vlm, uint32_t g0, uint32_t g1) {
    ge::TpcLaunchParams p{};
    p.kernel_text_hbm_va        = va;
    p.small_vlm                 = small_vlm;
    p.tensors                   = two_tensors();
    p.srfs                      = {1u, 2u};
    p.grid_size[0]              = g0;
    p.grid_size[1]              = g1;
    p.box_size[g1 > 1u ? 1 : 0] = (std::max(g0, g1) + 23u) / 24u;
    return p;
}

void check_bind_matches_hand(uint32_t g0, uint32_t g1) {
    banz::testing::RecordingPort want, got;
    std::string                  err;
    (void)want.launch_tpc_sync(by_hand(0x4000u, true, g0, g1), nullptr, &err);
    pl::Launcher launcher(got);
    const pl::KernelRef k{"kv_write", 0x4000u, true, 0u};
    const bool ok = launcher.run_sync(pl::bind(k, two_tensors(), {1u, 2u}, {g0, g1}, 24u), "kv oracle write", err);
    check(ok && got.log.bytes() == want.log.bytes(),
          "grid " + std::to_string(g0) + " x " + std::to_string(g1) + ": the port gets the hand built launch");
}

void check_box_rule() {
    const pl::KernelRef k{"k", 0x4000u, false, 0x55u};
    const auto          a = pl::bind(k, {}, {}, {128u, 1u}, 24u);
    const auto          b = pl::bind(k, {}, {}, {1u, 128u}, 24u);
    const auto          c = pl::bind(k, {}, {}, {64u, 1u}, 8u);
    check(a.box_size[0] == 6u && a.box_size[1] == 1u, "128 members on axis 0 over 24 TPCs: boxes of 6");
    check(b.box_size[1] == 6u && b.box_size[0] == 1u, "128 members on axis 1 over 24 TPCs: boxes of 6 on axis 1");
    check(c.box_size[0] == 8u, "64 members over 8 TPCs: boxes of 8 (the TPC count is a parameter)");
    check(a.code_hash == 0x55u && a.kernel_text_hbm_va == 0x4000u, "the kernel's address and code hash carry over");
}

void check_refusals() {
    banz::testing::RecordingPort port;
    pl::Launcher                 launcher(port);
    std::string                  err;
    const pl::KernelRef          none{"missing_kernel", 0u, false, 0u};
    const bool ran = launcher.run_sync(pl::bind(none, {}, {}, {1u, 1u}, 24u), "the part", err);
    check(!ran && port.log.names().empty(), "a kernel with no address never reaches the port");
    check(err.find("the part") != std::string::npos, "the refusal names the part: " + err);
    const auto zero = pl::bind(pl::KernelRef{"k", 0x4000u, false, 0u}, {}, {}, {1u, 1u}, 0u);
    check(!launcher.run_sync(zero, "zero tpcs", err) && port.log.names().empty(), "a TPC count of 0 is refused");
    port.fail_name = "launch_tpc";
    port.fail_nth  = 0;
    const auto good = pl::bind(pl::KernelRef{"k", 0x4000u, false, 0u}, {}, {}, {4u, 1u}, 24u);
    check(!launcher.run_sync(good, "failing part", err) && err.find("failing part") != std::string::npos,
          "a launch the card refuses names the part: " + err);
    const pl::Stats s = launcher.stats();
    check(s.launches == 1u && s.refused == 2u && s.failed == 1u, "counts: 1 launch tried, 2 refused, 1 failed");
}

void check_find() {
    ge::TpcKernelRegistry reg;
    const pl::KernelRef   none = pl::find(reg, "no_such_kernel");
    check(!none.valid() && none.name == "no_such_kernel", "a kernel not in the registry gives an empty ref by name");
}

// Mode A as a runner's own sync launch did it by hand: a prepared hit relaunches the image with no host stage; a miss
// passes the runner's VA bounds check, then stages the raw launch; a rejected miss never reaches the card.
struct FakeCache {
    ge::PreparedLaunch hit{};
    bool               have    = false;
    bool               allow   = true;
    std::string        guarded;  // the part name the bounds check saw

    pl::Prepared hooks() {
        return pl::Prepared{
            [this](const ge::TpcLaunchParams&) -> const ge::PreparedLaunch* { return have ? &hit : nullptr; },
            [this](const ge::TpcLaunchParams&, const char* part) {
                guarded = part;
                return allow;
            }};
    }
};

void check_prepared_hit() {
    banz::testing::RecordingPort want, got;
    std::string                  err;
    FakeCache                    cache;
    cache.have             = true;
    cache.hit.exec_dev_va  = 0x7000u;
    (void)want.launch_prepared_sync(cache.hit, nullptr, &err, 0u);
    pl::Launcher launcher(got);
    const auto   p  = by_hand(0x4000u, false, 64u, 1u);
    const bool   ok = launcher.run_prepared(p, "row sampler", cache.hooks(), err);
    check(ok && got.log.bytes() == want.log.bytes(), "prepared hit: the port gets the hand built prepared relaunch");
    check(launcher.stats().prepared == 1u && launcher.stats().launches == 1u, "a prepared hit counts as prepared");
}

void check_prepared_miss() {
    banz::testing::RecordingPort want, got;
    std::string                  err;
    FakeCache                    cache;
    const auto                   p = by_hand(0x4000u, false, 30u, 1u);
    (void)want.launch_tpc_sync(p, nullptr, &err);
    pl::Launcher launcher(got);
    const bool   ok = launcher.run_prepared(p, "top-64 scan", cache.hooks(), err);
    check(ok && got.log.bytes() == want.log.bytes(), "prepared miss: the port gets the hand built raw launch");
    check(cache.guarded == "top-64 scan", "the bounds check is asked with the part's name");
    check(launcher.run_prepared(p, "no cache", pl::Prepared{}, err) && got.log.names().size() == 2u,
          "no cache and no check: a raw launch");
}

void check_prepared_refusals() {
    banz::testing::RecordingPort port;
    std::string                  err;
    FakeCache                    cache;
    cache.allow = false;
    pl::Launcher launcher(port);
    const auto   p = by_hand(0x4000u, false, 30u, 1u);
    check(!launcher.run_prepared(p, "penalty mask", cache.hooks(), err) && port.log.names().empty(),
          "a miss the bounds check rejects never reaches the port");
    check(err.find("penalty mask") != std::string::npos, "the bounds refusal names the part: " + err);
    cache.have           = true;
    port.fail_name       = "launch_prepared";
    port.fail_nth        = 0;
    const bool ran       = launcher.run_prepared(p, "device top-k", cache.hooks(), err);
    check(!ran && port.log.names().size() == 1u, "a failed prepared relaunch is not retried raw");
    check(err.find("device top-k") != std::string::npos, "the failed relaunch names the part: " + err);
    const pl::Stats s = launcher.stats();
    check(s.refused == 1u && s.failed == 1u && s.prepared == 0u, "counts: 1 refused, 1 failed, 0 prepared");
}

// Mode B as the step chain built a sampling op by hand: the op shell takes the part's launch and joins the chain.
void check_chain_join() {
    ge::ChainOpSpec shell{};
    shell.wait_sob_mask = 0x12u;
    shell.signal_sob_slot = 3u;
    const auto p = by_hand(0x4000u, false, 64u, 1u);
    ge::ChainOpSpec hand = shell;
    hand.tpc             = p;
    banz::testing::CallLog want, got;
    banz::testing::put_chain_op(want, hand);
    std::vector<ge::ChainOpSpec> ops;
    check(pl::join_chain(ops, shell, p) && ops.size() == 1u, "a bound launch joins the chain as one op");
    banz::testing::put_chain_op(got, ops.back());
    check(got.bytes() == want.bytes(), "the chain op is the hand built op byte for byte");
    check(!pl::join_chain(ops, shell, pl::bind(pl::KernelRef{"none", 0u, false, 0u}, {}, {}, {1u, 1u}, 24u)) &&
              ops.size() == 1u,
          "a kernel with no address joins nothing");
}

// The dry launch lines: a fingerprint over every byte a launch hands the card, so any one changed byte shows.
void check_fingerprint() {
    const auto base = by_hand(0x4000u, false, 64u, 1u);
    check(pl::fingerprint(base) == pl::fingerprint(by_hand(0x4000u, false, 64u, 1u)), "equal launches, equal prints");
    std::vector<std::pair<std::string, ge::TpcLaunchParams>> one_off(9u, {std::string{}, base});
    one_off[0].first = "kernel address";
    one_off[0].second.kernel_text_hbm_va += 0x100u;
    one_off[1].first = "code hash";
    one_off[1].second.code_hash = 1u;
    one_off[2].first = "small VLM";
    one_off[2].second.small_vlm = true;
    one_off[3].first = "a scalar";
    one_off[3].second.srfs[1] ^= 1u;
    one_off[4].first = "one more scalar";
    one_off[4].second.srfs.push_back(0u);
    one_off[5].first = "a tensor size";
    one_off[5].second.tensors[0].dim_0_size += 1u;
    one_off[6].first = "a box";
    one_off[6].second.box_size[0] += 1u;
    one_off[7].first = "a base coordinate";
    one_off[7].second.base_cord[2] = 1u;
    one_off[8].first = "a read rate token";
    one_off[8].second.rd_rate_limit_rst_token ^= 1u;
    for (const auto& [what, p] : one_off) {
        check(pl::fingerprint(p) != pl::fingerprint(base), what + " changed: the print changes");
    }
}

// Dry mode: a part's launches go to a sink (a dry run's printer) with their exact bytes and part name, never to the
// port, never to the owner's cache or bounds check (the addresses are fake); the refusal rule still holds.
void check_dry_sink() {
    banz::testing::RecordingPort port;
    pl::Launcher                 launcher(port);
    std::vector<std::pair<std::string, uint64_t>> seen;
    launcher.set_dry([&seen](const ge::TpcLaunchParams& p, const char* part) {
        seen.emplace_back(part, pl::fingerprint(p));
    });
    int  lookups = 0, guards = 0;
    const pl::Prepared cache{[&lookups](const ge::TpcLaunchParams&) -> const ge::PreparedLaunch* {
                                 ++lookups;
                                 return nullptr;
                             },
                             [&guards](const ge::TpcLaunchParams&, const char*) {
                                 ++guards;
                                 return false;
                             }};
    std::string err;
    const auto  p = by_hand(0x4000u, false, 30u, 1u);
    const bool  a = launcher.run_sync(p, "top-64 scan", err);
    const bool  b = launcher.run_prepared(p, "penalty mask", cache, err);
    check(a && b && port.log.names().empty(), "dry: both ways succeed and the port sees nothing");
    check(seen.size() == 2u && seen[0].first == "top-64 scan" && seen[1].first == "penalty mask" &&
              seen[0].second == pl::fingerprint(p) && seen[1].second == pl::fingerprint(p),
          "dry: the sink gets each launch's exact bytes and part name in order");
    check(lookups == 0 && guards == 0, "dry: the owner's cache and bounds check are not asked");
    const auto none = pl::bind(pl::KernelRef{"none", 0u, false, 0u}, {}, {}, {1u, 1u}, 24u);
    check(!launcher.run_sync(none, "no kernel", err) && seen.size() == 2u, "dry: a launch with no kernel is refused");
    const pl::Stats s = launcher.stats();
    check(s.launches == 2u && s.refused == 1u && s.prepared == 0u, "dry counts: 2 launches, 1 refused");
}

}  // namespace

int main() {
    check_dry_sink();
    check_fingerprint();
    check_prepared_hit();
    check_prepared_miss();
    check_prepared_refusals();
    check_chain_join();
    check_bind_matches_hand(1u, 128u);
    check_bind_matches_hand(64u, 1u);
    check_bind_matches_hand(30u, 1u);
    check_box_rule();
    check_refusals();
    check_find();
    std::printf("test_core_part_launch: %d checks passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
