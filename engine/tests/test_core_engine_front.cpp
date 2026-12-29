// Core engine front (engine_spec.hpp, backend_registry.hpp, engine_front.hpp): layouts by name, the layout from the
// spec and the flags for all six required layouts, refusals, the registry, the backend argv, the firmware default and
// its switches, the firmware folder against the compiled or release named sha256 manifest and its private copy, one
// module a process, and a whole start through a fake backend module. The real specs: the expert placement and worlds
// come from their sharding blocks. Usage: test_core_engine_front REPO_ROOT FAKE_MODULE_PATH SCRATCH_DIR
#include "banz/core/engine_front.hpp"
#include "banz/core/sha256.hpp"

#include "banz/layer_graph.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

using namespace banz::core;

int g_checks = 0;
int g_fails  = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_fails;
        std::printf("[FAIL] %s\n", what.c_str());
    }
}

void check_parse_layout() {
    LayoutKey   k;
    std::string err;
    check(parse_layout("TP4", k, &err) && k.kind == LayoutKind::kTensor && k.world == 4u, "TP4 parses");
    check(parse_layout("ep8", k, &err) && k.kind == LayoutKind::kExpert && k.world == 8u, "ep8 parses");
    check(parse_layout("TP16", k, &err) && k.world == 16u, "any world parses (TP16)");
    for (const char* bad : {"", "TP", "TP0", "EP1", "XP4", "TP4x", "TP-2"}) {
        check(!parse_layout(bad, k, &err) && !err.empty(), std::string("'") + bad + "' is refused with a reason");
    }
}

SpecFacts all_worlds(bool experts_whole) {
    SpecFacts s;
    s.model_id         = "m";
    s.family           = "fam";
    s.supported_worlds = {1u, 2u, 4u, 8u};
    s.default_world    = 1u;
    s.experts_whole    = experts_whole;
    return s;
}

// Each of the six layouts by name, and the same layout from --tp or --ep with the spec's placement.
void check_six_layouts() {
    for (const LayoutKey want : required_layouts()) {
        const std::string name = layout_name(want);
        EngineArgs        by_name;
        by_name.layout = name;
        LayoutKey   got;
        std::string err;
        check(resolve_layout(all_worlds(false), by_name, got, &err) && got == want, name + " from --layout: " + err);
        EngineArgs by_flag;
        const bool ep = want.kind == LayoutKind::kExpert;
        (ep ? by_flag.ep : by_flag.tp) = want.world;
        check(resolve_layout(all_worlds(false), by_flag, got, &err) && got == want, name + " from --tp/--ep: " + err);
        CardLayout last;
        check(make_layout(got, got.world - 1u, last, &err) && last.world == want.world,
              name + ": the last rank has a layout");
    }
}

void check_layout_rules() {
    LayoutKey   got;
    std::string err;
    EngineArgs  none;
    check(resolve_layout(all_worlds(false), none, got, &err) && got == LayoutKey{LayoutKind::kTensor, 1u},
          "no flag: the spec's default world");
    EngineArgs tp4;
    tp4.tp = 4u;
    check(resolve_layout(all_worlds(true), tp4, got, &err) && got == LayoutKey{LayoutKind::kExpert, 4u},
          "--tp 4 on a spec that keeps experts whole is EP4");
    EngineArgs tp1;
    tp1.tp = 1u;
    check(resolve_layout(all_worlds(true), tp1, got, &err) && got == LayoutKey{LayoutKind::kTensor, 1u},
          "--tp 1 is TP1 whatever the placement");
    SpecFacts only48 = all_worlds(true);
    only48.supported_worlds = {4u, 8u};
    check(!resolve_layout(only48, tp1, got, &err) && err.find("4,8") != std::string::npos,
          "a world the spec does not support is refused naming the worlds: " + err);
    EngineArgs clash;
    clash.layout = "TP4";
    clash.tp     = 8u;
    check(!resolve_layout(all_worlds(false), clash, got, &err), "--layout TP4 with --tp 8 is refused");
    EngineArgs clash2;
    clash2.ep = 4u;
    clash2.tp = 8u;
    check(!resolve_layout(all_worlds(false), clash2, got, &err), "--ep 4 with --tp 8 is refused");
}

void check_args() {
    EngineArgs  a;
    std::string err;
    const std::vector<std::string> in = {"--model-spec", "s.json", "--layout", "EP4", "--firmware-dir", "/fw",
                                         "--serve-stdio", "--tp", "4", "--kv-tokens", "9"};
    check(parse_engine_args(in, a, &err), "engine args parse: " + err);
    check(a.spec_path == "s.json" && a.layout == "EP4" && a.tp == 4u && a.firmware_dir == "/fw", "engine flags read");
    const std::vector<std::string> rest = {"--model-spec", "s.json", "--serve-stdio", "--tp", "4", "--kv-tokens", "9"};
    check(a.rest == rest, "the backend keeps every other argument in order, --model-spec and --tp among them");
    EngineArgs b;
    check(!parse_engine_args({"--serve-stdio"}, b, &err) && err.find("--model-spec") != std::string::npos,
          "no --model-spec is refused");
    check(!parse_engine_args({"--model-spec"}, b, &err), "a flag without its value is refused");
    check(!parse_engine_args({"--model-spec", "s", "--tp", "x"}, b, &err), "--tp takes a number");
}

void check_registry_and_argv() {
    BackendRegistry r;
    std::string     err;
    check(r.add({"fam_a", "liba.so", "--tp", {4u, 8u}}, &err), "a backend registers");
    check(r.add({"fam_b", "libb.so", "", {1u}}, &err), "a second family registers");
    check(!r.add({"fam_a", "libc.so", "", {}}, &err), "a second backend of one family is refused");
    check(!r.add({"", "libd.so", "", {}}, &err), "an empty family is refused");
    check(r.find("fam_b") != nullptr && r.find("fam_b")->module == "libb.so" && r.find("nope") == nullptr, "find");
    check(r.families() == std::vector<std::string>{"fam_a", "fam_b"}, "families in registration order");
    const LayoutKey ep4{LayoutKind::kExpert, 4u};
    const auto      a1 = backend_args("x", {"--model-spec", "s", "--tp", "8", "--y"}, *r.find("fam_a"), ep4);
    check(a1 == std::vector<std::string>{"x", "--model-spec", "s", "--tp", "4", "--y"}, "the world flag is replaced");
    const auto a2 = backend_args("x", {"--model-spec", "s"}, *r.find("fam_a"), ep4);
    check(a2 == std::vector<std::string>{"x", "--model-spec", "s", "--tp", "4"}, "the world flag is added");
    const auto a3 = backend_args("x", {"--model-spec", "s", "--serve-stdio"}, *r.find("fam_b"), {LayoutKind::kTensor, 1u});
    check(a3 == std::vector<std::string>{"x", "--model-spec", "s", "--serve-stdio"}, "no world flag: none is added");
}

void write_file(const std::string& path, const std::string& text) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f << text;
}

std::string read_file(const std::string& path) {
    std::ifstream     f(path, std::ios::binary);
    std::stringstream s;
    s << f.rdbuf();
    return s.str();
}

void check_sha256() {
    check(sha256_hex("") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855", "sha256 of nothing");
    check(sha256_hex("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", "sha256 of abc");
    check(sha256_hex("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq") ==
              "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
          "sha256 of the 56 byte vector (two blocks of padding)");
    check(sha256_hex(std::string(1000000u, 'a')) == "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0",
          "sha256 of a million a");
}

constexpr const char* kTwoFiles = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad  eng_a.bin\n"
                                  "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855  eng_b.bin\n";

// A firmware folder of two files under scratch/<name>, its manifest file beside it (as a release names one), the
// private copies under scratch/copies.
FirmwareSource make_fw(const std::string& scratch, const std::string& name) {
    const std::string dir = scratch + "/" + name;
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    write_file(dir + "/eng_a.bin", "abc");
    write_file(dir + "/eng_b.bin", "");
    write_file(dir + ".sha256", kTwoFiles);
    return FirmwareSource{dir, dir + ".sha256", "", scratch + "/copies"};
}

void check_fw_refused(const FirmwareSource& f, const std::string& want, const std::string& what) {
    std::string err, staged;
    check(!stage_firmware(f, staged, &err) && err.find(want) != std::string::npos && staged.empty(), what + ": " + err);
}

void check_stage_refusals(const std::string& scratch) {
    const FirmwareSource ok = make_fw(scratch, "fw_ok");
    check_fw_refused({scratch + "/fw_none", ok.manifest_path, "", ok.copy_root}, "fw_none", "a missing folder");
    check_fw_refused({ok.dir, scratch + "/none.sha256", "", ok.copy_root}, "none.sha256", "a missing manifest");
    check_fw_refused({ok.dir, "", "", ok.copy_root}, "no manifest", "no manifest named and none compiled in");
    FirmwareSource half = make_fw(scratch, "fw_half");
    std::filesystem::remove(half.dir + "/eng_b.bin");
    check_fw_refused(half, "eng_b.bin", "a half filled folder is refused naming the missing file");
    FirmwareSource diff = make_fw(scratch, "fw_diff");
    write_file(diff.dir + "/eng_a.bin", "abd");
    check_fw_refused(diff, "eng_a.bin", "a file that differs is refused naming it");
    FirmwareSource extra = make_fw(scratch, "fw_extra");
    write_file(extra.dir + "/eng_c.bin", "x");
    check_fw_refused(extra, "eng_c.bin", "a file the manifest does not list is refused naming it");
    FirmwareSource bad = make_fw(scratch, "fw_bad");
    write_file(bad.manifest_path, "not a manifest line\n");
    check_fw_refused(bad, "line 1", "a bad manifest line is refused naming the line");
    write_file(bad.manifest_path, "");
    check_fw_refused(bad, "no files", "an empty manifest is refused");
}

// The card library reads the folder later: it gets a private copy of the very bytes that were checked.
void check_stage_copy(const std::string& scratch) {
    const FirmwareSource ok = make_fw(scratch, "fw_copy");
    std::string          err, staged;
    check(stage_firmware(ok, staged, &err), "a folder that matches its manifest is staged: " + err);
    check(staged.rfind(ok.copy_root + "/", 0) == 0u && staged != ok.dir, "the copy is a new folder under the root");
    const auto perms = std::filesystem::status(staged).permissions();
    check((perms & std::filesystem::perms::all) == std::filesystem::perms::owner_all, "the copy folder is 0700");
    check(read_file(staged + "/eng_a.bin") == "abc" && std::filesystem::exists(staged + "/eng_b.bin"), "both files");
    write_file(ok.dir + "/eng_a.bin", "changed after the check");
    check(read_file(staged + "/eng_a.bin") == "abc", "a file changed after the check does not reach the copy");
    std::string again;
    check(stage_firmware(make_fw(scratch, "fw_copy"), again, &err) && again != staged, "each start its own folder");
    remove_staged_firmware(staged);
    remove_staged_firmware(again);
    check(!std::filesystem::exists(staged) && !std::filesystem::exists(again), "the copies are removed");
    FirmwareSource builtin = make_fw(scratch, "fw_builtin");
    builtin.manifest_path.clear();
    builtin.builtin = kTwoFiles;
    check(stage_firmware(builtin, staged, &err), "no manifest named: the compiled one checks the folder: " + err);
    remove_staged_firmware(staged);
    builtin.builtin = "0000000000000000000000000000000000000000000000000000000000000000  eng_a.bin\n"
                      "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855  eng_b.bin\n";
    check_fw_refused(builtin, "eng_a.bin", "a folder that differs from the compiled manifest is refused");
}

void check_firmware(const std::string& scratch) {
    const FirmwareSource ours = make_fw(scratch, "fw_ours");
    FirmwareChoice       c;
    std::string          err;
    const auto           staged_ours = [&] { return c.set && c.source == ours.dir && c.dir != ours.dir; };
    check(choose_firmware(nullptr, nullptr, ours, c, &err) && staged_ours(), "default: a copy of ours: " + err);
    remove_staged_firmware(c.dir);
    check(choose_firmware(nullptr, "ours", ours, c, &err) && staged_ours(), "BANZ_ENGINE_FIRMWARE=ours");
    remove_staged_firmware(c.dir);
    check(choose_firmware(nullptr, "stock", ours, c, &err) && !c.set, "BANZ_ENGINE_FIRMWARE=stock leaves the old folder");
    check(choose_firmware("/opt/habanalabs/engines_fw", nullptr, ours, c, &err) && staged_ours() &&
              c.why.find("/opt/habanalabs/engines_fw") != std::string::npos && c.why.find(ours.dir) != std::string::npos,
          "a set HABANA_SCAL_BIN_PATH gives way to the copy of ours, and the log names the old folder and the source");
    remove_staged_firmware(c.dir);
    check(choose_firmware("/opt/habanalabs/engines_fw", "stock", ours, c, &err) && !c.set &&
              c.why.find("/opt/habanalabs/engines_fw") != std::string::npos,
          "BANZ_ENGINE_FIRMWARE=stock keeps the set folder");
    for (const char* bad : {"Stock", "stok", "vendor", "1"}) {
        check(!choose_firmware(nullptr, bad, ours, c, &err) && err.find("stock") != std::string::npos &&
                  err.find("ours") != std::string::npos,
              std::string("BANZ_ENGINE_FIRMWARE=") + bad + " is refused naming the values: " + err);
    }
    const FirmwareSource missing{scratch + "/fw_missing", ours.manifest_path, "", ours.copy_root};
    check(!choose_firmware(nullptr, nullptr, missing, c, &err) && err.find("fw_missing") != std::string::npos,
          "our folder failing its check is refused: " + err);
    check(choose_firmware(nullptr, "stock", missing, c, &err) && !c.set, "stock does not need our folder");
    check(!choose_firmware(nullptr, nullptr, FirmwareSource{}, c, &err) && err.find("--firmware-dir") != std::string::npos,
          "no folder at all is refused naming the switches: " + err);
}

// The compiled manifest checks every folder; another one counts only when the release names it.
void check_firmware_source_choice() {
    const FrontDefaults d{"/def/fw", "BUILTIN", "", "/tmp"};
    EngineArgs          a;
    FirmwareSource      f = firmware_source(d, a);
    check(f.dir == "/def/fw" && f.manifest_path.empty() && f.builtin == "BUILTIN" && f.copy_root == "/tmp",
          "the default folder against the compiled manifest");
    a.firmware_dir = "/other";
    f              = firmware_source(d, a);
    check(f.dir == "/other" && f.manifest_path.empty() && f.builtin == "BUILTIN",
          "--firmware-dir alone: still the compiled manifest, never the folder's own");
    a.firmware_manifest = "/release/m.sha256";
    f                   = firmware_source(d, a);
    check(f.dir == "/other" && f.manifest_path == "/release/m.sha256", "--firmware-manifest names the release's");
    EngineArgs  p;
    std::string err;
    check(parse_engine_args({"--model-spec", "s", "--firmware-manifest", "/m", "--x"}, p, &err) &&
              p.firmware_manifest == "/m" && p.rest == std::vector<std::string>{"--model-spec", "s", "--x"},
          "--firmware-manifest is an engine flag");
}


void check_real_specs(const std::string& repo) {
    SpecFacts   ds, q4;
    std::string err;
    check(load_spec_facts(repo + "/models/deepseek_v4_1_flash_1214.json", ds, &err), "spec one loads: " + err);
    check(load_spec_facts(repo + "/models/qwen4_35b_a3b.json", q4, &err), "spec two loads: " + err);
    check(!ds.family.empty() && !q4.family.empty() && ds.family != q4.family, "the two specs name two families");
    check(ds.experts_whole && !q4.experts_whole, "placement from sharding.ep_mode");
    LayoutKey  got;
    EngineArgs none;
    check(resolve_layout(ds, none, got, &err) && got == LayoutKey{LayoutKind::kExpert, 4u}, "spec one: EP4 default");
    check(resolve_layout(q4, none, got, &err) && got == LayoutKey{LayoutKind::kTensor, 1u}, "spec two: TP1 default");
}

// A whole start through the fake module: the spec's family picks it, the layout's world goes in as --tp, our
// firmware is set, the module's exit code comes back.
void check_whole_start(const std::string& repo, const std::string& module, const std::string& scratch) {
    SpecFacts   ds;
    std::string err;
    if (!load_spec_facts(repo + "/models/deepseek_v4_1_flash_1214.json", ds, &err)) return;
    BackendRegistry r;
    (void)r.add({ds.family, module, "--tp", {4u, 8u}}, &err);
    const std::string out = scratch + "/fake_backend.out";
    ::setenv("BANZ_FAKE_BACKEND_OUT", out.c_str(), 1);
    ::setenv("HABANA_SCAL_BIN_PATH", "/opt/habanalabs/engines_fw", 1);  // as the Habana image sets it
    ::unsetenv("BANZ_ENGINE_FIRMWARE");
    const std::string        spec = repo + "/models/deepseek_v4_1_flash_1214.json";
    std::vector<std::string> args = {"banz_engine", "--model-spec", spec, "--layout", "EP8", "--dry-run"};
    std::vector<char*>       argv;
    for (std::string& a : args) argv.push_back(a.data());
    const FirmwareSource fw = make_fw(scratch, "fw_start");
    const FrontDefaults  defaults{fw.dir, kTwoFiles, "", fw.copy_root};
    FirmwareSource       broken = make_fw(scratch, "fw_broken");
    std::filesystem::remove(broken.dir + "/eng_a.bin");
    check(run_engine(r, FrontDefaults{broken.dir, kTwoFiles, "", fw.copy_root}, int(argv.size()), argv.data()) == 2,
          "a firmware folder that fails its check stops the start (exit 2) before any module loads");
    ::setenv("BANZ_ENGINE_FIRMWARE", "stok", 1);
    check(run_engine(r, defaults, int(argv.size()), argv.data()) == 2, "an unknown BANZ_ENGINE_FIRMWARE stops the start");
    ::unsetenv("BANZ_ENGINE_FIRMWARE");
    const int rc = run_engine(r, defaults, int(argv.size()), argv.data());
    check(rc == 7, "the backend's exit code comes back (" + std::to_string(rc) + ")");
    const std::string got    = read_file(out);
    const std::string prefix = "banz_engine\n--model-spec\n" + spec + "\n--dry-run\n--tp\n8\nfw=" + fw.copy_root + "/";
    check(got.rfind(prefix, 0) == 0u, "the backend argv, and the firmware is the private copy: [" + got + "]");
    const std::string copy = got.size() > prefix.size() ? fw.copy_root + "/" + got.substr(prefix.size()) : "";
    check(!copy.empty() && copy.back() == '\n' && !std::filesystem::exists(copy.substr(0, copy.size() - 1u)),
          "the private copy is removed when the backend returns");
    std::vector<std::string> q = {"banz_engine", "--model-spec", repo + "/models/qwen4_35b_a3b.json"};
    std::vector<char*>       qv;
    for (std::string& a : q) qv.push_back(a.data());
    check(run_engine(r, defaults, int(qv.size()), qv.data()) == 2, "a family with no backend is refused");
    check(load_backend(module, &err) == nullptr && err.find(module) != std::string::npos,
          "a second module load is refused naming the one already loaded: " + err);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::printf("usage: test_core_engine_front REPO_ROOT FAKE_MODULE_PATH SCRATCH_DIR\n");
        return 2;
    }
    check_parse_layout();
    check_six_layouts();
    check_layout_rules();
    check_args();
    check_registry_and_argv();
    check_sha256();
    check_stage_refusals(argv[3]);
    check_stage_copy(argv[3]);
    check_firmware(argv[3]);
    check_firmware_source_choice();
    check_real_specs(argv[1]);
    check_whole_start(argv[1], argv[2], argv[3]);
    std::printf("test_core_engine_front: %d checks, %d failures\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
