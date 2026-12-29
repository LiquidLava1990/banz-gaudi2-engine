// CPU unit test for the CompactMoE SLUT_LU switch (`BANZ_DSV41_CM_SLUT_LU`, addons/dsv41/runner/banz_dsv41_cm_slut_lu.hpp).
//
// 1. The switch, its refusals (conflicting switches, geometry, launches that are not hot, a mixed kernel set), the
//    unpack table's load (no fallback while on), CompactMoE's rank check over its loaded kernels and the check of each
//    plan as plan_for builds it after the start (a refused plan runs without SLUT_LU, counted). Direct Decode's and the
//    drafter's direct tables keep today's kernels with the switch on, and a Direct Decode decline under the switch
//    refuses the start (dd_decline_refusal). The K order check of the forms that pair FP8 rows with expert weights
//    written elsewhere (the row split, the direct chain form; cm_k_order_mismatch). CTest runs the binary with the
//    switch unset (argv[1] = 0) and on (argv[1] = 1).
// 2. One K order: a whole expert (W1, W3 up, SwiGLU, FP8 row quant, W2 down) built from the two device rules,
//    each written down on its own:
//      unpack:  the SWZ-0x100 byte m of a 256 tile holds w[m] low and w[m + 128] high; the load unit's
//               SW_UNPCK_4_TO_8 over the tile's 128 bytes puts the low nibble of byte m in lane 2m and the high one
//               in lane 2m + 1 (TPC simulator probes 2 and 9);
//      writers: the FP8 row convert without SW_LINEAR puts lane i of the first 128 values in lane 2i and lane i of
//               the second 128 in lane 2i + 1 (TPC simulator probe cv_probe, 256/256),
//    with the unpack's column boxes of single and dual launches over 24 TPCs, must equal, bit for bit, the reference
//    expert summed in the new order from natural arrays (cm_slut_lu_lane_of). Controls that must fail: natural
//    activations against permuted weights, and natural weights against permuted activations.

#include "banz_dsv41_cm_slut_lu.hpp"
#include "banz_dsv41_experts.hpp"
#include "banz_dsv41_fp8_mme.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>

namespace {

namespace dw = banz::dsv41;

int g_checks = 0;
int g_fails  = 0;

void check(bool cond, const std::string& msg) {
    ++g_checks;
    if (!cond) {
        ++g_fails;
        std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
    }
}

// ---- 1. switch and refusals ----

constexpr uint32_t kHiddenGeom = 5120u;
constexpr uint32_t kInterGeom  = 2304u;

std::map<std::string, std::string> g_env;

const char* fake_env(const char* name) {
    const auto it = g_env.find(name);
    return it == g_env.end() ? nullptr : it->second.c_str();
}

void live_env() {
    g_env = {{"BANZ_DSV41_CM_SLUT_LU", "1"},          {"BANZ_DSV41_FAST5_SWZ", "1"},
             {"BANZ_DSV41_SWZ_WEIGHTS", "1"},         {"BANZ_DSV41_FAST5_SWZ_EP4_ONLY", "0"},
             {"BANZ_DSV41_A2_SRAM_UNPACK", "0"},
             {"BANZ_DSV41_VMOE_HOT_FP8_MIB", "0"}};
}

void test_parse() {
    for (const char* off : {static_cast<const char*>(nullptr), "", "0"}) {
        bool        on = true;
        std::string err;
        check(dw::parse_cm_slut_lu(off, on, err) && !on, "off for unset, empty or 0");
    }
    bool        on = false;
    std::string err;
    check(dw::parse_cm_slut_lu("1", on, err) && on, "\"1\" is on");
    for (const char* bad : {"2", "yes", " 1", "on"}) {
        err.clear();
        check(!dw::parse_cm_slut_lu(bad, on, err) && !on && err.find(bad) != std::string::npos,
              std::string("refused naming the value '") + bad + "'");
    }
}

void test_conflicts() {
    live_env();
    check(dw::cm_slut_lu_conflict(fake_env).empty(), "the live switch set has no conflict");
    g_env["BANZ_DSV41_CM_SLUT_LU"] = "0";
    g_env["BANZ_DSV41_A2_SRAM_UNPACK"] = "1";
    check(dw::cm_slut_lu_conflict(fake_env).empty(), "switch off: nothing is refused");
    g_env["BANZ_DSV41_CM_SLUT_LU"] = "maybe";
    check(dw::cm_slut_lu_conflict(fake_env).find("maybe") != std::string::npos, "a bad value is refused");
    const char* refused[] = {"BANZ_DSV41_FAST5_SWZ_EP4_ONLY", "BANZ_DSV41_A2_SRAM_UNPACK",
                             "BANZ_DSV41_COMPACT_MOE_RMW3OP", "BANZ_DSV41_VMOE_HOT_FP8_MIB"};
    for (const char* name : refused) {
        live_env();
        g_env[name] = "1";
        check(dw::cm_slut_lu_conflict(fake_env).find(name) != std::string::npos, std::string("refuses ") + name);
    }
    for (const char* need : {"BANZ_DSV41_FAST5_SWZ", "BANZ_DSV41_SWZ_WEIGHTS"}) {
        live_env();
        g_env.erase(need);
        check(dw::cm_slut_lu_conflict(fake_env).find(need) != std::string::npos, std::string("needs ") + need);
    }
}

void test_geometry() {
    std::string why;
    check(dw::cm_slut_lu_geometry_ok(5120u, 2304u, &why), "DeepSeek V4.1 EP4 experts 5120 x 2304");
    check(!dw::cm_slut_lu_geometry_ok(5120u, 576u, &why) && why.find("576") != std::string::npos,
          "the TP4 576 tail is refused");
    check(!dw::cm_slut_lu_geometry_ok(4096u, 2304u, &why), "16 K tiles have no hot path");
    check(!dw::cm_slut_lu_geometry_ok(5120u, 2300u, &why), "a K that is not whole tiles is refused");
}

void test_launches() {
    std::string why;
    const auto w1 = dw::make_fp8_unpack_sram_params(1u, 2u, false, 0x100u, 0x200u, 0x300u, 0x400u, 0x500u, 5120u,
                                                    2304u, true);
    const auto w2 = dw::make_fp8_unpack_sram_params(1u, 2u, false, 0x100u, 0x200u, 0x300u, 0x400u, 0x500u, 2304u,
                                                    5120u, true);
    const auto du = dw::make_fp8_unpack_sram_dual_w13_params(1u, 2u, false, 1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u,
                                                             5120u, 2304u);
    const auto dd = dw::make_fp8_unpack_sram_dual_w13_params(1u, 2u, false, 1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u,
                                                             2304u, 5120u);
    check(dw::cm_slut_lu_launch_ok(w1, &why) && dw::cm_slut_lu_launch_ok(w2, &why), "single W1 / W2 launches");
    check(dw::cm_slut_lu_launch_ok(du, &why) && dw::cm_slut_lu_launch_ok(dd, &why), "dual W13 and W2 pair");
    const auto lin = dw::make_fp8_unpack_sram_params(1u, 2u, false, 1u, 2u, 3u, 4u, 5u, 5120u, 2304u, false);
    check(!dw::cm_slut_lu_launch_ok(lin, &why) && why.find("mode 2") != std::string::npos, "mode 2 refused");
    const auto tail = dw::make_fp8_unpack_sram_params(1u, 2u, false, 1u, 2u, 3u, 4u, 5u, 576u, 5120u, true);
    check(!dw::cm_slut_lu_launch_ok(tail, &why), "the 576 tail (2 K tiles) refused");
    auto part = w1;
    part.box_size[0] = 10u;
    check(!dw::cm_slut_lu_launch_ok(part, &why) && why.find("box") != std::string::npos, "partial K box refused");
    part = w1;
    part.base_cord[0] = 1u;
    check(!dw::cm_slut_lu_launch_ok(part, &why), "a box that starts inside K is refused");
    auto chan = w1;
    chan.srfs = {20u, 2304u, 0u};
    check(dw::cm_slut_lu_launch_ok(chan, &why), "mode 0 (channel scales, no weight bytes) runs");
    auto odd = w1;
    odd.srfs = {20u, 2304u, 5u};
    check(!dw::cm_slut_lu_launch_ok(odd, &why), "an unknown mode is refused");
}

void test_mixed() {
    dw::CmSlutLuLoaded ok{true, 0x1000ULL, 0x1000ULL, true, true, true, true, false};
    check(dw::cm_slut_lu_mixed(ok, "backbone").empty(), "the whole K-permuted set");
    auto s = ok;
    s.unpack_lu = false;
    check(dw::cm_slut_lu_mixed(s, "x").find(dw::kCmSlutLuUnpackFile) != std::string::npos, "unpack missing");
    s = ok;
    s.unpack_va_used = 0x2000ULL;
    check(dw::cm_slut_lu_mixed(s, "x").find("another unpack") != std::string::npos, "A2 swap refused");
    s = ok;
    s.row_kperm = false;
    check(dw::cm_slut_lu_mixed(s, "x").find(dw::kCmSlutLuRowFile) != std::string::npos, "row quant missing");
    s = ok;
    s.gather_kperm = false;
    check(dw::cm_slut_lu_mixed(s, "x").find(dw::kCmSlutLuGatherFile) != std::string::npos, "gather missing");
    s = ok;
    s.mid_kperm = false;
    check(!dw::cm_slut_lu_mixed(s, "x").empty(), "mid body missing");
    s.mid_needed = false;
    check(dw::cm_slut_lu_mixed(s, "x").empty(), "live mid body runs on the K-permuted gather ELF");
    s = ok;
    s.external_hot = true;
    check(!dw::cm_slut_lu_mixed(s, "drafter").empty(), "external hot bank refused");
    check(dw::cm_slut_lu_mid_file(dw::CmMidBody::kLive) == nullptr, "live mid body has no twin");
    check(std::strcmp(dw::cm_slut_lu_mid_file(dw::CmMidBody::kInline), "banz_dsv41_cm_mid_inline_kperm_bf16.o") == 0,
          "inline twin");
}

// A CompactMoE instance that loaded the whole K-permuted set, as the rank check at start finds it.
void load_lu(dw::CompactMoeCache& c) {
    c.fp8_scales.unpack_is_slut_lu = true;
    c.fp8_scales.slut_lu_va = c.fp8_scales.unpack_va = 0x1000ULL;
    c.fp8_scales.row_is_kperm = c.gather_is_kperm = true;
    c.gather_va = 0x2000ULL;
}

// The K order check of each form that pairs FP8 rows with expert weights it does not write in the same pass
// (cm_k_order_mismatch). splitbug3: the former row split wrote
// its routed rows with DenseFp8's natural order writer against the K-permuted weights, so every split layer's routed
// experts read K-scrambled rows.
void test_k_order() {
    check(dw::cm_k_order_mismatch("x", false, false).empty() && dw::cm_k_order_mismatch("x", true, true).empty(),
          "rows and weights in one K order pass");
    const std::string split = dw::cm_k_order_mismatch("row split routed rows", true, false);
    check(split.find("row split routed rows") != std::string::npos &&
              split.find("rows in natural K order") != std::string::npos &&
              split.find("weights in the K-permuted order") != std::string::npos &&
              split.find(dw::kCmSlutLuEnv) != std::string::npos,
          "natural rows against K-permuted weights are refused naming the form and both orders: " + split);
    check(!dw::cm_k_order_mismatch("x", false, true).empty(), "K-permuted rows against natural weights are refused");
    dw::CompactMoeCache c{};
    load_lu(c);
    const auto& s = c.fp8_scales;
    check(dw::cm_k_order_mismatch("x", s.unpack_is_slut_lu, s.row_is_kperm).empty(),
          "CompactMoE's own row writer meets its weights in one order (the routed rows' writer since splitbug3)");
    check(!dw::cm_k_order_mismatch("x", s.unpack_is_slut_lu, dw::cm_elf_kperm(dw::kDsv41Bf16ToF8KernelName)).empty(),
          "DenseFp8's writer (the routed rows' writer before splitbug3) is refused against the K-permuted weights");
    for (const char* kperm : {dw::kCmSlutLuUnpackName, dw::kCmSlutLuRowName, dw::kCmSlutLuGatherFile}) {
        check(dw::cm_elf_kperm(kperm), std::string(kperm) + " stores the K-permuted order");
    }
    for (const char* natural : {dw::kDsv41Bf16ToF8KernelName, dw::kDsv41Fp8UnpackKernelName,
                                dw::kDsv41Fp8UnpackSlutKernelName, dw::kDsv41Fp8UnpackCcvKernelName,
                                dw::kDsv41Fp8UnpackFastSwzKernelName}) {
        check(!dw::cm_elf_kperm(natural), std::string(natural) + " stores natural K order");
    }
}

struct FakeLoad {
    std::vector<std::string> files;
    bool                     ok = false;
    bool operator()(const char*, const char* file, dw::RoceFp32Kernel&, bool& borrowed, uint64_t& va, uint64_t& hash,
                    bool& small_vlm) {
        files.emplace_back(file);
        borrowed  = true;
        va        = ok ? 0x7000ULL : 0ULL;
        hash      = 1ULL;
        small_vlm = false;
        return ok;
    }
};

void test_table_load(bool lu) {
    check(dw::cm_slut_lu_on() == lu, "switch read from the environment");
    dw::MoeChanScaleTable t{dw::ChanScaleReader::kCompactMoe};
    t.prefer_fast_swz_unpack = true;
    FakeLoad    fail{};
    std::string err;
    const bool  loaded = t.load_unpack_kernel(fail, &err);
    if (lu) {
        check(!loaded && fail.files.size() == 1u && fail.files[0] == dw::kCmSlutLuUnpackFile,
              "on: only the SLUT_LU unpack is tried, no fallback");
    } else {
        check(!loaded && !fail.files.empty() && fail.files[0] != dw::kCmSlutLuUnpackFile, "off: the live choice");
    }
    FakeLoad ok{};
    ok.ok = true;
    check(t.load_unpack_kernel(ok, &err) && t.unpack_is_slut_lu == lu && t.slut_lu_va == (lu ? 0x7000ULL : 0ULL),
          "loaded unpack marked");
    check(std::string(t.wanted_row_kernel().file) == (lu ? dw::kCmSlutLuRowFile : dw::kDsv41Bf16ToF8KernelFile),
          "row quant ELF follows the switch");
    dw::MoeChanScaleTable lin{dw::ChanScaleReader::kCompactMoe};
    lin.prefer_fast_linear_unpack = true;
    FakeLoad any{};
    any.ok = true;
    check(lin.load_unpack_kernel(any, &err) != lu, "on: the linear unpack slot is refused");
    check(dw::CompactMoeCache{}.fp8_scales.reader == dw::ChanScaleReader::kCompactMoe,
          "CompactMoE's table (backbone and drafter) follows the switch");
}

// Direct Decode's direct scale table, as the session holds it (DirectDecodeLiveRuntime: a default MoeChanScaleTable whose
// unpack slot is never set), reads only the channel scales, so the switch must leave its kernels as they are. On the cards (12-23) this load failed with the switch on ("needs the
// SWZ unpack slot") and Direct Decode fell back to StepExecutor: 1 chat at half speed.
void test_direct_tables(bool lu) {
    const dw::Fp8UnpackKernelChoice live = dw::choose_fp8_unpack_kernel(false, false, dw::cm_unpack_slut_on());
    for (const char* who : {"Direct Decode"}) {
        dw::MoeChanScaleTable table{};
        FakeLoad              load{};
        load.ok = true;
        std::string err;
        const std::string tag = std::string(who) + (lu ? " (switch on)" : " (switch off)");
        const bool loaded = table.load_unpack_kernel(load, &err);
        check(loaded, tag + ": its unpack loads: " + err);
        check(load.files.size() == 1u && load.files[0] == live.file, tag + ": today's unpack, as with the switch off");
        check(!table.unpack_is_slut_lu && table.slut_lu_va == 0ULL, tag + ": not marked K-permuted");
        check(std::string(table.wanted_row_kernel().file) == dw::kDsv41Bf16ToF8KernelFile, tag + ": today's row quant");
    }
}

// A Direct Decode decline while a switch that must keep it is set refuses the start, naming the switch and the
// reason (dd_decline_refusal); unset, empty or 0 keeps today's fallback.
void test_dd_keep() {
    g_env.clear();
    check(dw::dd_decline_refusal(fake_env, "x").empty(), "no keep switch: the fallback stays");
    for (const char* off : {"", "0"}) {
        g_env["BANZ_DSV41_CM_SLUT_LU"] = off;
        check(dw::dd_decline_refusal(fake_env, "x").empty(), std::string("switch '") + off + "': the fallback stays");
    }
    g_env["BANZ_DSV41_CM_SLUT_LU"] = "1";
    const std::string why = dw::dd_decline_refusal(fake_env, "MoeChanScaleTable init failed");
    check(why.find("BANZ_DSV41_CM_SLUT_LU=1") != std::string::npos &&
              why.find("MoeChanScaleTable init failed") != std::string::npos,
          "switch on: the start is refused naming the switch and the reason: " + why);
}

// A usable FP8 plan of hot launches at `rows`, as plan_for has it just built.
dw::CompactMoePlanIndex hot_plan(uint32_t rows) {
    dw::CompactMoeLayerPlan lp{};
    lp.hidden = kHiddenGeom;
    lp.inter  = kInterGeom;
    lp.up_expands = {{dw::make_fp8_unpack_sram_params(0x1000u, 2u, false, 1u, 2u, 3u, 4u, 5u, 5120u, 2304u, true)}};
    lp.dn_pair_tmpl = dw::make_fp8_unpack_sram_dual_w13_params(0x1000u, 2u, false, 1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u,
                                                               9u, 2304u, 5120u);
    dw::CompactMoePlanIndex pi{};
    pi.use_fp8   = true;
    pi.usable    = true;
    pi.rows      = rows;
    pi.layers[7] = lp;
    return pi;
}

::ge::TpcLaunchParams mode2_down() {
    return dw::make_fp8_unpack_sram_params(0x1000u, 2u, false, 1u, 2u, 3u, 4u, 5u, 2304u, 5120u, false);
}

// The rank check at start sees the loaded kernel set; no bucket plan exists yet then (each is built at its bucket's
// first step), so a plan in the map never refuses the start.
void test_cache_check() {
    dw::CompactMoeCache c{};
    load_lu(c);
    check(c.slut_lu_check("backbone").empty(), "the whole K-permuted set passes at start");
    dw::CompactMoePlanIndex refused = hot_plan(24u);
    refused.layers[7].down_fast_slot[2].push_back(mode2_down());
    refused.usable = false;
    c.plans[24u]   = refused;
    check(c.slut_lu_check("backbone").empty(), "a plan that runs without SLUT_LU does not refuse the start");
    c.fp8_scales.unpack_va = 0x4000ULL;
    check(c.slut_lu_check("drafter").find("another unpack") != std::string::npos, "an unpack swap is refused");
}

// Each plan as plan_for builds it after the start (a bucket's first step, a rebuild after a scratch grow): one with a
// launch the SLUT_LU unpack does not take hot is not used (its rows take the expert path without SLUT_LU), counted,
// the first reason kept for the one log line; plans of hot launches and plans it does not cover stay as they are.
void test_plan_admit() {
    dw::CompactMoeCache c{};
    load_lu(c);
    dw::CompactMoePlanIndex good = hot_plan(48u);
    check(c.slut_lu_admit(good, 0u) && good.usable && c.slut_lu_refused_plans == 0u, "a plan of hot launches is used");
    dw::CompactMoePlanIndex mode2 = hot_plan(24u);
    mode2.layers[7].down_fast_slot[2].push_back(mode2_down());
    check(!c.slut_lu_admit(mode2, 0u) && !mode2.usable && c.slut_lu_refused_plans == 1u,
          "a mode 2 launch in a plan built after start: the plan is not used, counted");
    const std::string first = c.slut_lu_first_refusal;
    check(first.find("L7") != std::string::npos && first.find("mode 2") != std::string::npos &&
              first.find("rows 24") != std::string::npos,
          "the refusal names the layer, the launch and the rows: " + first);
    dw::CompactMoePlanIndex box = hot_plan(144u);
    ::ge::TpcLaunchParams part = dw::make_fp8_unpack_sram_params(0x1000u, 2u, false, 1u, 2u, 3u, 4u, 5u, 5120u,
                                                                 2304u, true);
    part.box_size[0] = 10u;
    box.layers[7].up_expands[0].push_back(part);
    check(!c.slut_lu_admit(box, 1u) && !box.usable && c.slut_lu_refused_plans == 2u, "a partial K box is refused");
    check(c.slut_lu_first_refusal == first, "only the first refusal is logged");
    dw::CompactMoePlanIndex tail = hot_plan(8u);
    tail.layers[7].inter = 576u;
    check(!c.slut_lu_admit(tail, 0u) && c.slut_lu_refused_plans == 3u, "the 576 tail geometry is refused");
    dw::CompactMoePlanIndex other = hot_plan(32u);
    other.layers[7].down_fast_slot[2].push_back(mode2_down());
    other.layers[7].down_fast_slot[2].back().kernel_text_hbm_va = 0x3000u;
    check(c.slut_lu_admit(other, 0u) && other.usable, "launches of other kernels are not the unpack's");
    dw::CompactMoePlanIndex bf16 = hot_plan(64u);
    bf16.use_fp8 = false;
    bf16.layers[7].down_fast_slot[2].push_back(mode2_down());
    check(c.slut_lu_admit(bf16, 0u) && bf16.usable && c.slut_lu_refused_plans == 3u, "a BF16 plan is not checked");
}

// ---- 2. one K order through a whole expert ----

constexpr uint32_t kHidden = 5120u;
constexpr uint32_t kInter  = 2304u;
constexpr uint32_t kTpcs   = 24u;

// Finite FP8_143 (E4M3, bias 7, exponent 15 not finite, max 240) value of a code.
float f8_value(int code) {
    const int   e = (code >> 3) & 15, m = code & 7;
    const float v = e == 0 ? std::ldexp(float(m) / 8.0f, -6) : std::ldexp(1.0f + float(m) / 8.0f, e - 7);
    return (code & 0x80) != 0 ? -v : v;
}

// Nearest finite FP8_143 value, ties to the even code, clipped to 240.
float f8_round(float x) {
    static const std::vector<float> pos = [] {
        std::vector<float> p;
        for (int c = 0; c < 0x78; ++c) p.push_back(f8_value(c));
        return p;
    }();
    const float a  = std::min(std::fabs(x), 240.0f);
    const auto  it = std::lower_bound(pos.begin(), pos.end(), a);
    size_t      i  = size_t(it - pos.begin());
    if (i == pos.size()) i = pos.size() - 1u;
    if (i > 0u && (a - pos[i - 1u] < pos[i] - a || (a - pos[i - 1u] == pos[i] - a && ((i - 1u) & 1u) == 0u))) --i;
    return x < 0.0f ? -pos[i] : pos[i];
}

// One matrix [K, N]: natural FP8 values (E2M1 code x a power-of-two column scale, as the unpack forms them), its
// SWZ-0x100 nibbles, and the unpacked K-permuted bytes written by the launch boxes.
struct Matrix {
    uint32_t           k = 0u, n = 0u;
    std::vector<float> nat;  // [n][k]
    std::vector<float> sc;   // [n] column scale
    std::vector<int>   nib;  // [n][k / 2] SWZ bytes
    std::vector<float> phys; // [n][k] unpack output, K permuted
    std::vector<int>   writes;
};

float e2m1_value(int q) {
    static const float mag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    return ((q & 8) != 0 ? -1.0f : 1.0f) * mag[q & 7];
}

Matrix make_matrix(uint32_t k, uint32_t n, std::mt19937& rng) {
    Matrix m{k, n, std::vector<float>(size_t(k) * n), std::vector<float>(n), std::vector<int>(size_t(k / 2u) * n),
             std::vector<float>(size_t(k) * n, NAN), std::vector<int>(size_t(k) * n, 0)};
    std::vector<int> code(size_t(k) * n);
    for (uint32_t c = 0u; c < n; ++c) {
        const float sc = std::ldexp(1.0f, int(rng() % 7u) - 5);
        m.sc[c]        = sc;
        for (uint32_t i = 0u; i < k; ++i) {
            const int q = int(rng() & 15u);
            code[size_t(c) * k + i]  = q;
            m.nat[size_t(c) * k + i] = e2m1_value(q) * sc;
        }
        for (uint32_t t = 0u; t < k / 256u; ++t) {
            for (uint32_t j = 0u; j < 128u; ++j) {  // SWZ-0x100: byte j = lo w[j] | hi w[j + 128]
                const size_t base = size_t(c) * k + t * 256u;
                m.nib[size_t(c) * (k / 2u) + t * 128u + j] = code[base + j] | (code[base + j + 128u] << 4);
            }
        }
    }
    return m;
}

// The load unit's split of one column from its SWZ bytes alone: lane 2j gets the low nibble, lane 2j + 1 the high
// nibble of byte j; the table turns the nibble into code x column scale.
void unpack_column(Matrix& m, uint32_t c) {
    for (uint32_t t = 0u; t < m.k / 256u; ++t) {
        for (uint32_t j = 0u; j < 128u; ++j) {
            const int    byte = m.nib[size_t(c) * (m.k / 2u) + t * 128u + j];
            const size_t base = size_t(c) * m.k + t * 256u;
            m.phys[base + 2u * j]      = e2m1_value(byte & 15) * m.sc[c];
            m.phys[base + 2u * j + 1u] = e2m1_value(byte >> 4) * m.sc[c];
            ++m.writes[base + 2u * j];
            ++m.writes[base + 2u * j + 1u];
        }
    }
}

// The kernel's column split of one box of a single (dual = false) or dual launch.
void run_box(Matrix& a, Matrix* b, uint32_t n_begin, uint32_t n_end) {
    const uint32_t cols = a.n;
    for (uint32_t c = n_begin; c < std::min(n_end, cols); ++c) unpack_column(a, c);
    if (b == nullptr) return;
    for (uint32_t c = n_begin > cols ? n_begin - cols : 0u; c + cols < n_end && c < cols; ++c) unpack_column(*b, c);
}

// Every launch box of 24 TPCs (box width ceil(total / 24), or `box` when given) once.
void run_launch(Matrix& a, Matrix* b, uint32_t box) {
    const uint32_t total = b == nullptr ? a.n : 2u * a.n;
    const uint32_t w     = box != 0u ? box : (total + kTpcs - 1u) / kTpcs;
    for (uint32_t s = 0u; s < total; s += w) run_box(a, b, s, std::min(s + w, total));
}

bool each_written_once(const Matrix& m) {
    return std::all_of(m.writes.begin(), m.writes.end(), [](int w) { return w == 1; });
}

// The FP8 row writers: dynamic per-row scale amax / 240, then lane 2i <- value i, lane 2i + 1 <- value i + 128 of
// each 256 chunk (convert without SW_LINEAR); `linear` is the live store (lane i <- value i).
std::vector<float> write_row_f8(const std::vector<float>& x, bool linear, float& row_scale) {
    float amax = 0.0f;
    for (float v : x) amax = std::max(amax, std::fabs(v));
    row_scale = std::max(amax, 1.0e-30f) / 240.0f;
    std::vector<float> out(x.size());
    for (size_t c = 0u; c < x.size(); c += 256u) {
        for (uint32_t i = 0u; i < 128u; ++i) {
            const float lo = f8_round(x[c + i] / row_scale), hi = f8_round(x[c + 128u + i] / row_scale);
            out[c + (linear ? i : 2u * i)]         = lo;
            out[c + (linear ? 128u + i : 2u * i + 1u)] = hi;
        }
    }
    return out;
}

// The MME: FP32 sum along the buffer order of row `a` against column `c` of `w`'s chosen layout.
float mme_dot(const std::vector<float>& a, const Matrix& w, uint32_t c, bool phys) {
    const float* col = (phys ? w.phys.data() : w.nat.data()) + size_t(c) * w.k;
    float        acc = 0.0f;
    for (uint32_t p = 0u; p < w.k; ++p) acc = acc + a[p] * col[p];
    return acc;
}

// Reference: natural arrays, summed in the new order (position p holds natural k with lane_of(k) == p).
float ref_dot(const std::vector<float>& a_nat, const Matrix& w, uint32_t c, const std::vector<uint32_t>& nat_of) {
    const float* col = w.nat.data() + size_t(c) * w.k;
    float        acc = 0.0f;
    for (uint32_t p = 0u; p < w.k; ++p) acc = acc + a_nat[nat_of[p]] * col[nat_of[p]];
    return acc;
}

struct Expert {
    Matrix w1, w3, w2;
};

enum class Arm { kOn, kRef, kCtlNaturalAct, kCtlNaturalWeight };

// One row through the expert in one arm; returns the BF16-free FP32 down output (row scales applied).
std::vector<float> expert_row(const Expert& e, const std::vector<float>& x, Arm arm,
                              const std::vector<uint32_t>& nat_h, const std::vector<uint32_t>& nat_i) {
    const bool lin_act = arm == Arm::kCtlNaturalAct;
    const bool phys_w  = arm != Arm::kCtlNaturalWeight && arm != Arm::kRef;
    float      xs      = 0.0f;
    const auto xq      = write_row_f8(x, lin_act || arm == Arm::kRef, xs);
    std::vector<float> mid(kInter);
    for (uint32_t c = 0u; c < kInter; ++c) {
        const float g = (arm == Arm::kRef ? ref_dot(xq, e.w1, c, nat_h) : mme_dot(xq, e.w1, c, phys_w)) * xs;
        const float u = (arm == Arm::kRef ? ref_dot(xq, e.w3, c, nat_h) : mme_dot(xq, e.w3, c, phys_w)) * xs;
        mid[c]        = g / (1.0f + std::exp(-g)) * u;
    }
    float      ms = 0.0f;
    const auto mq = write_row_f8(mid, lin_act || arm == Arm::kRef, ms);
    std::vector<float> out(kHidden);
    for (uint32_t c = 0u; c < kHidden; ++c) {
        out[c] = (arm == Arm::kRef ? ref_dot(mq, e.w2, c, nat_i) : mme_dot(mq, e.w2, c, phys_w)) * ms;
    }
    return out;
}

std::vector<uint32_t> natural_of(uint32_t k) {
    std::vector<uint32_t> nat(k);
    for (uint32_t i = 0u; i < k; ++i) nat[dw::cm_slut_lu_lane_of(i)] = i;
    return nat;
}

size_t count_diff(const std::vector<float>& a, const std::vector<float>& b) {
    size_t d = 0u;
    for (size_t i = 0u; i < a.size(); ++i) d += std::memcmp(&a[i], &b[i], sizeof(float)) != 0 ? 1u : 0u;
    return d;
}

void test_lane_of() {
    std::vector<int> seen(512, 0);
    for (uint32_t k = 0u; k < 512u; ++k) ++seen[dw::cm_slut_lu_lane_of(k)];
    check(std::all_of(seen.begin(), seen.end(), [](int s) { return s == 1; }), "lane_of is a permutation");
    check(dw::cm_slut_lu_lane_of(5u) == 10u && dw::cm_slut_lu_lane_of(133u) == 11u &&
              dw::cm_slut_lu_lane_of(256u + 127u) == 256u + 254u,
          "k = j to lane 2j, k = j + 128 to lane 2j + 1, per 256 tile");
}

void test_boxes(std::mt19937& rng) {
    for (const uint32_t box : {0u, 1u, 7u, 96u, 191u, 4608u}) {
        Matrix a = make_matrix(256u * 9u, 40u, rng), b = make_matrix(256u * 9u, 40u, rng);
        run_launch(a, &b, box);
        check(each_written_once(a) && each_written_once(b), "dual launch box " + std::to_string(box) + ": once");
        Matrix s = make_matrix(256u * 20u, 37u, rng);
        run_launch(s, nullptr, box);
        check(each_written_once(s), "single launch box " + std::to_string(box) + ": every byte once");
    }
}

void test_expert(std::mt19937& rng) {
    Expert e{make_matrix(kHidden, kInter, rng), make_matrix(kHidden, kInter, rng), make_matrix(kInter, kHidden, rng)};
    run_launch(e.w1, &e.w3, 0u);  // dual W13 launch, 24 boxes
    run_launch(e.w2, nullptr, 0u);  // single W2 launch
    check(each_written_once(e.w1) && each_written_once(e.w3) && each_written_once(e.w2), "expert unpacked once");
    const auto nat_h = natural_of(kHidden), nat_i = natural_of(kInter);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    size_t on_diff = 0u, ctl_act = 0u, ctl_w = 0u;
    for (const uint32_t m : {1u, 3u, 8u}) {
        for (uint32_t r = 0u; r < m; ++r) {
            std::vector<float> x(kHidden);
            for (float& v : x) v = nd(rng) * (r == 0u ? 8.0f : 1.0f);
            const auto ref = expert_row(e, x, Arm::kRef, nat_h, nat_i);
            on_diff += count_diff(expert_row(e, x, Arm::kOn, nat_h, nat_i), ref);
            ctl_act += count_diff(expert_row(e, x, Arm::kCtlNaturalAct, nat_h, nat_i), ref);
            ctl_w += count_diff(expert_row(e, x, Arm::kCtlNaturalWeight, nat_h, nat_i), ref);
        }
    }
    std::printf("expert rows 12: switch on differs in %zu of %u values; controls %zu and %zu\n", on_diff,
                12u * kHidden, ctl_act, ctl_w);
    check(on_diff == 0u, "switch on equals the reference summed in the new order, bit for bit");
    check(ctl_act > 12u * kHidden / 2u, "control: natural activations against permuted weights must fail");
    check(ctl_w > 12u * kHidden / 2u, "control: natural weights against permuted activations must fail");
}

}  // namespace

int main(int argc, char** argv) {
    const bool lu = argc > 1 && std::strcmp(argv[1], "1") == 0;
    test_parse();
    test_table_load(lu);
    test_direct_tables(lu);
    test_dd_keep();
    test_cache_check();
    test_plan_admit();
    test_conflicts();
    test_geometry();
    test_launches();
    test_mixed();
    test_k_order();
    test_lane_of();
    std::mt19937 rng(20261222u);
    test_boxes(rng);
    test_expert(rng);
    std::printf("test_dsv41_cm_slut_lu: %d checks, %d failures\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
