// Core engine front: banz_engine's start. Reads the spec, resolves the layout, picks the backend by the spec's family,
// stages our engine firmware (firmware.hpp: checked against the compiled or release named manifest, handed over as a
// private copy), loads the backend module and hands it the argv. A refusal stops the start with exit 2 before any
// module loads; the log line names the old firmware folder and the new one.
#pragma once

#include "banz/core/backend_registry.hpp"
#include "banz/core/engine_spec.hpp"
#include "banz/core/firmware.hpp"

#include <string>
#include <vector>

namespace banz::core {

struct FrontDefaults {
    std::string firmware_dir;      // our engine firmware folder
    std::string builtin_manifest;  // its sha256 manifest, compiled into banz_engine
    std::string module_dir;        // where bare module names are looked up (banz_engine's folder)
    std::string copy_root;         // where the private firmware copy is made (empty: the temp folder)
};

// --firmware-dir over the default folder; the compiled manifest checks it unless --firmware-manifest names the
// release's own (a folder's own manifest file never counts).
FirmwareSource firmware_source(const FrontDefaults& defaults, const EngineArgs& args);

// Everything up to the backend's argv; false with the reason (unknown family, unsupported layout, bad flags).
struct FrontPlan {
    SpecFacts                spec;
    LayoutKey                layout;
    const Backend*           backend = nullptr;
    std::string              module_path;
    std::vector<std::string> argv;
};
bool plan_front(const BackendRegistry& registry, const FrontDefaults& defaults, const std::vector<std::string>& args,
                const std::string& argv0, FrontPlan& out, std::string* err);

// banz_engine's main: plan, firmware, load, run. Returns the backend's exit code, 2 on a refusal.
int run_engine(const BackendRegistry& registry, const FrontDefaults& defaults, int argc, char** argv);

}  // namespace banz::core
