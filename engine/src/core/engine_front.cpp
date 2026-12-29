// Core engine front (engine_front.hpp): spec, layout, backend, firmware, module, run.
#include "banz/core/engine_front.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace banz::core {

namespace {

bool refuse(std::string* err, std::string why) {
    if (err != nullptr) *err = std::move(why);
    return false;
}

std::string join(const std::vector<std::string>& v) {
    std::string out;
    for (const std::string& s : v) out += (out.empty() ? "" : ", ") + s;
    return out.empty() ? "none" : out;
}

std::string module_path(const FrontDefaults& d, const std::string& module) {
    if (module.find('/') != std::string::npos || d.module_dir.empty()) return module;
    return d.module_dir + "/" + module;
}

// Loads the plan's module and runs its entry with the plan's argv; 2 when the module does not load.
int run_backend(FrontPlan& plan) {
    std::string        err;
    const BackendEntry entry = load_backend(plan.module_path, &err);
    if (entry == nullptr) {
        std::fprintf(stderr, "[ENGINE] refused: %s\n", err.c_str());
        return 2;
    }
    std::vector<char*> bargv;
    for (std::string& a : plan.argv) bargv.push_back(a.data());
    bargv.push_back(nullptr);
    return entry(int(bargv.size() - 1u), bargv.data());
}

}  // namespace

FirmwareSource firmware_source(const FrontDefaults& defaults, const EngineArgs& args) {
    return FirmwareSource{args.firmware_dir.empty() ? defaults.firmware_dir : args.firmware_dir, args.firmware_manifest,
                          defaults.builtin_manifest, defaults.copy_root};
}

bool plan_front(const BackendRegistry& registry, const FrontDefaults& defaults, const std::vector<std::string>& args,
                const std::string& argv0, FrontPlan& out, std::string* err) {
    EngineArgs ea;
    if (!parse_engine_args(args, ea, err) || !load_spec_facts(ea.spec_path, out.spec, err) ||
        !resolve_layout(out.spec, ea, out.layout, err)) {
        return false;
    }
    out.backend = registry.find(out.spec.family);
    if (out.backend == nullptr) {
        return refuse(err, "no backend serves family " + out.spec.family + " (served: " + join(registry.families()) + ")");
    }
    const auto& w = out.backend->worlds;
    if (!w.empty() && std::find(w.begin(), w.end(), out.layout.world) == w.end()) {
        return refuse(err, "the backend of " + out.spec.family + " does not serve " + layout_name(out.layout));
    }
    out.module_path = module_path(defaults, out.backend->module);
    out.argv        = backend_args(argv0, ea.rest, *out.backend, out.layout);
    return true;
}

int run_engine(const BackendRegistry& registry, const FrontDefaults& defaults, int argc, char** argv) {
    const std::vector<std::string> args(argv + (argc > 0 ? 1 : 0), argv + argc);
    FrontPlan                      plan;
    std::string                    err;
    if (!plan_front(registry, defaults, args, argc > 0 ? argv[0] : "banz_engine", plan, &err)) {
        std::fprintf(stderr, "[ENGINE] refused: %s\n", err.c_str());
        return 2;
    }
    EngineArgs ea;
    (void)parse_engine_args(args, ea, nullptr);
    FirmwareChoice fw;
    if (!choose_firmware(std::getenv("HABANA_SCAL_BIN_PATH"), std::getenv("BANZ_ENGINE_FIRMWARE"),
                         firmware_source(defaults, ea), fw, &err)) {
        std::fprintf(stderr, "[ENGINE] refused: %s\n", err.c_str());
        return 2;
    }
    if (fw.set) ::setenv("HABANA_SCAL_BIN_PATH", fw.dir.c_str(), 1);
    std::fprintf(stderr, "[ENGINE] spec %s family %s layout %s backend %s; %s\n", plan.spec.model_id.c_str(),
                 plan.spec.family.c_str(), layout_name(plan.layout).c_str(), plan.module_path.c_str(), fw.why.c_str());
    const int rc = run_backend(plan);
    remove_staged_firmware(fw.dir);  // the backend has returned: nothing reads the private copy any more
    return rc;
}

}  // namespace banz::core
