// CPU-only test of the per kernel code load choice (banz/tpc_code_filter.hpp, ds8u lane, speed4 12-23): parsing,
// the never-load table (always applied, the variables only add to it, an only list naming one of it refused), the
// choice, the loader's line, the hook (a left out kernel's text is not listed, so its launch loads nothing) and the
// env route (run as `env <kind> <pack loads 0|1>` with the variables set by CTest, one process a value, since the
// variables are read once a process).
#include "banz/tpc_code_filter.hpp"
#include "banz/tpc_code_load.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <string>
#include <vector>

namespace {

#define REQUIRE(cond)                                                                              \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "[FAIL] %s:%d: REQUIRE(%s) failed\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

constexpr const char* kPack   = "banz_moe_dedup_pack_f8_bf16";
constexpr const char* kSwiglu = "swiglu_bf16";
constexpr const char* kTopk   = "banz_router_topk";
const std::vector<std::string> kKernels = {kSwiglu, kPack, kTopk};

const char* kind_name(ge::TpcCodeFilterKind k) {
    static constexpr const char* kNames[] = {"all", "skip", "only", "refused"};
    return kNames[static_cast<size_t>(k)];
}

ge::TpcCodeKernelFilter parsed(const char* skip, const char* only, bool want_ok, std::string* err = nullptr) {
    ge::TpcCodeKernelFilter f;
    std::string why;
    REQUIRE(ge::parse_tpc_code_kernel_filter(skip, only, f, &why) == want_ok);
    REQUIRE(want_ok == why.empty());
    if (err != nullptr) *err = why;
    return f;
}

// Unset: every kernel loads but the never-load table's (the pack); the line names the table's kernels a loader has,
// and a loader without one prints none.
void test_unset_leaves_the_table_out() {
    for (const auto& f : {parsed(nullptr, nullptr, true), parsed("", "", true)}) {
        REQUIRE(f.kind == ge::TpcCodeFilterKind::kAll && f.names.empty());
        REQUIRE(!ge::tpc_code_kernel_loads(f, kPack) && ge::tpc_code_kernel_loads(f, kSwiglu));
        REQUIRE(ge::tpc_code_filter_summary(f, kKernels) ==
                "kernel filter skip: loads=2 left_out=1 (banz_moe_dedup_pack_f8_bf16) missing=0");
        REQUIRE(ge::tpc_code_filter_summary(f, {kSwiglu, kTopk}).empty());
    }
}

// The table: each kernel never loads, with no variable, a skip or an only list of other kernels, or a skip of itself
// (which adds nothing); an only list naming it is refused with its reason and web row, and no kernel loads.
void test_never_load_table() {
    REQUIRE(std::size(ge::kTpcCodeNeverLoad) == 5u && ge::kTpcCodeNeverLoad[0].name == kPack &&
            ge::kTpcCodeNeverLoad[0].web_row == "GW_W32_HANG_PACK_LEADER");
    const auto skip_other = parsed(kTopk, nullptr, true), only_other = parsed(nullptr, kSwiglu, true);
    for (const ge::TpcCodeNeverLoad& k : ge::kTpcCodeNeverLoad) {
        const std::string name(k.name);
        REQUIRE(!k.reason.empty() && k.web_row.substr(0, 3) == "GW_" && ge::tpc_code_never_load(name) == &k);
        for (const auto& f : {parsed(nullptr, nullptr, true), skip_other, only_other, parsed(name.c_str(), nullptr, true)}) {
            REQUIRE(!ge::tpc_code_kernel_loads(f, name));
        }
        for (const std::string& only : {name, std::string(kSwiglu) + "," + name}) {
            std::string err;
            REQUIRE(parsed(nullptr, only.c_str(), false, &err).kind == ge::TpcCodeFilterKind::kNone);
            REQUIRE(err.find("BANZ_TPC_CODE_LOAD_ONLY") != std::string::npos && err.find(name) != std::string::npos &&
                    err.find(k.reason) != std::string::npos && err.find(k.web_row) != std::string::npos);
        }
        REQUIRE(ge::tpc_code_never_load_note(name) ==
                " (never bulk loaded: " + std::string(k.reason) + "; web " + std::string(k.web_row) + ")");
    }
    REQUIRE(ge::tpc_code_never_load(kSwiglu) == nullptr && ge::tpc_code_never_load_note(kSwiglu).empty());
    REQUIRE(ge::tpc_code_never_load("banz_moe_dedup_pack_f8_bf1") == nullptr);  // exact names only
    // The compact pack (banz_moe_dedup_pack_compact_v5, the same pack kernel for compact experts) never loads either,
    // for the pack's own reason and web row.
    const ge::TpcCodeNeverLoad* compact = ge::tpc_code_never_load("banz_moe_dedup_pack_compact_v5");
    REQUIRE(compact != nullptr && compact->reason == ge::kTpcCodeNeverLoad[0].reason &&
            compact->web_row == ge::kTpcCodeNeverLoad[0].web_row);
}

void test_skip() {
    const auto f = parsed(kPack, nullptr, true);
    REQUIRE(f.kind == ge::TpcCodeFilterKind::kSkip && f.names == std::vector<std::string>{kPack});
    REQUIRE(!ge::tpc_code_kernel_loads(f, kPack));
    REQUIRE(ge::tpc_code_kernel_loads(f, kSwiglu) && ge::tpc_code_kernel_loads(f, kTopk));
    REQUIRE(ge::tpc_code_kernel_loads(f, "banz_moe_dedup_pack_f8_bf1"));  // exact names only
    REQUIRE(ge::tpc_code_filter_summary(f, kKernels) ==
            "kernel filter skip: loads=2 left_out=1 (banz_moe_dedup_pack_f8_bf16) missing=0");
}

void test_only() {
    const auto f = parsed(nullptr, kSwiglu, true);
    REQUIRE(f.kind == ge::TpcCodeFilterKind::kOnly && f.names == std::vector<std::string>{kSwiglu});
    REQUIRE(ge::tpc_code_kernel_loads(f, kSwiglu));
    REQUIRE(!ge::tpc_code_kernel_loads(f, kPack) && !ge::tpc_code_kernel_loads(f, kTopk));
    REQUIRE(ge::tpc_code_filter_summary(f, kKernels) == "kernel filter only: loads=1 (swiglu_bf16) left_out=2 missing=0");
}

void test_list_sorted_unique_and_missing() {
    const auto f = parsed("swiglu_bf16,banz_moe_dedup_pack_f8_bf16,swiglu_bf16", nullptr, true);
    REQUIRE((f.names == std::vector<std::string>{kPack, kSwiglu}));
    REQUIRE(ge::tpc_code_filter_summary(f, {kPack, kTopk}) ==
            "kernel filter skip: loads=1 left_out=1 (banz_moe_dedup_pack_f8_bf16) missing=1 (swiglu_bf16)");
}

void test_refusals() {
    std::string err;
    const auto both = parsed(kPack, kSwiglu, false, &err);
    REQUIRE(err.find("BANZ_TPC_CODE_LOAD_SKIP") != std::string::npos);
    REQUIRE(err.find("BANZ_TPC_CODE_LOAD_ONLY") != std::string::npos);
    REQUIRE(both.kind == ge::TpcCodeFilterKind::kNone && both.names.empty());
    REQUIRE(!ge::tpc_code_kernel_loads(both, kPack) && !ge::tpc_code_kernel_loads(both, kSwiglu));
    REQUIRE(ge::tpc_code_filter_summary(both, kKernels) == "kernel filter refused: loads=0 left_out=3 missing=0");
    for (const char* bad : {"a,,b", "a,", ",a", "a b", "a;b"}) {
        const auto f = parsed(bad, nullptr, false, &err);
        REQUIRE(f.kind == ge::TpcCodeFilterKind::kNone);
        REQUIRE(err.find("BANZ_TPC_CODE_LOAD_SKIP") != std::string::npos && err.find("bad kernel name") != std::string::npos);
    }
    parsed(nullptr, "x;y", false, &err);
    REQUIRE(err.find("BANZ_TPC_CODE_LOAD_ONLY") != std::string::npos);
}

// The loaders' hook (TPC registry upload, late ELF load): a kernel left out is not listed, so the chain compiler finds
// no region at its text and the load is 0 KB (no TPC_CMD load bit, no NOP); a listed one keeps its 32 KB load. The
// pack stays out with its skip and with no variable at all (the table).
void test_left_out_text_carries_no_load() {
    static const int kCard = 0;
    constexpr uint64_t kPackVa = 0x0000100000500000ULL, kSwigluVa = 0x0000100000510000ULL;
    const struct { const char* name; uint64_t va; } texts[] = {{kPack, kPackVa}, {kSwiglu, kSwigluVa}};
    for (const auto& f : {parsed(kPack, nullptr, true), parsed(nullptr, nullptr, true)}) {
        for (const auto& t : texts) {
            const bool listed = ge::tpc_code_regions_note_kernel(&kCard, ge::TpcCodeLoad::kAuto, t.name, t.va, 32000u, f);
            REQUIRE(listed == (t.va == kSwigluVa));
        }
        const auto regions = ge::tpc_code_regions_snapshot();
        REQUIRE(ge::tpc_code_load_kb(ge::TpcCodeLoad::kAuto, ge::tpc_code_region_text_bytes(regions, kPackVa)) == 0u);
        REQUIRE(ge::tpc_code_load_kb(ge::TpcCodeLoad::kAuto, ge::tpc_code_region_text_bytes(regions, kSwigluVa)) == 32u);
        ge::tpc_code_regions_drop(&kCard, 0ULL, ~0ULL);
    }
}

// The late loader names a kernel by its ELF file; each loader prints one line after its upload.
void test_kernel_name_and_line() {
    REQUIRE(ge::tpc_code_kernel_name("/w/tpc/banz_dsv4_dec_route_rmw_i32.o") == "banz_dsv4_dec_route_rmw_i32");
    REQUIRE(ge::tpc_code_kernel_name("swiglu_bf16.o") == "swiglu_bf16");
    REQUIRE(ge::tpc_code_kernel_name("dir/plain") == "plain");
    REQUIRE(ge::tpc_code_kernel_name("").empty());
    const auto f = parsed(kPack, nullptr, true), unset = parsed(nullptr, nullptr, true);
    const std::string skip_line =
        "[TPC-CODE-FILTER] registry: kernel filter skip: loads=2 left_out=1 (banz_moe_dedup_pack_f8_bf16) missing=0";
    REQUIRE(ge::tpc_code_filter_line(ge::TpcCodeLoad::kOff, f, kKernels, "registry").empty());
    REQUIRE(ge::tpc_code_filter_line(ge::TpcCodeLoad::kOff, unset, kKernels, "registry").empty());
    REQUIRE(ge::tpc_code_filter_line(ge::TpcCodeLoad::kAuto, unset, {kSwiglu, kTopk}, "registry").empty());
    REQUIRE(ge::tpc_code_filter_line(ge::TpcCodeLoad::kAuto, unset, kKernels, "registry") == skip_line);
    REQUIRE(ge::tpc_code_filter_line(ge::TpcCodeLoad::kAuto, f, kKernels, "registry") == skip_line);
}

int env_route(const char* kind, const char* pack_loads) {
    const ge::TpcCodeKernelFilter& f = ge::tpc_code_kernel_filter_from_env();
    REQUIRE(std::strcmp(kind_name(f.kind), kind) == 0);
    REQUIRE(ge::tpc_code_kernel_loads(f, kPack) == (std::strcmp(pack_loads, "1") == 0));
    REQUIRE(&f == &ge::tpc_code_kernel_filter_from_env());  // read once a process
    std::printf("[PASS] env route kind=%s pack_loads=%s\n", kind, pack_loads);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 4 && std::strcmp(argv[1], "env") == 0) return env_route(argv[2], argv[3]);
    test_unset_leaves_the_table_out();
    test_never_load_table();
    test_skip();
    test_only();
    test_list_sorted_unique_and_missing();
    test_refusals();
    test_left_out_text_carries_no_load();
    test_kernel_name_and_line();
    std::printf("[PASS] tpc_code_filter: 8 of 8\n");
    return 0;
}
