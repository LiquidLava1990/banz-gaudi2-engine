// banz_engine: one binary for every model. The spec's family picks the backend module (cmake/wp3_engine.cmake builds
// one a model from its runner's unchanged source); the module runs that runner's own start with the same argv, so
// every flag and environment setting of a release reaches it unchanged. Engine flags: see banz/core/engine_spec.hpp.
//   banz_engine --model-spec models/<m>.json [--layout TP4|EP4|...] [runner flags...]
#include "banz/core/engine_front.hpp"

#include <unistd.h>

#include <climits>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace {

// Our engine firmware folder (CORE_RULES.md rule 5); BANZ_ENGINE_FIRMWARE_DIR or --firmware-dir pick another.
constexpr const char* kOurFirmwareDir = "/opt/banz-f1/build/arc_fw/fw_v17_full";

// The families as the specs name them and the module that serves each. The world flag and worlds are each runner's
// own: the 1214 runner takes --tp (the spec bounds the world), the Qwen4 runner serves one card and takes none.
bool register_backends(banz::core::BackendRegistry& r, std::string* err) {
    return r.add({"mla_dsa_mhc_engram_fp4_moe", "libbanz_backend_dsv41.so", "--tp", {}}, err) &&
           r.add({"hybrid_gdn_qsa_mhc_engram_host_ddr_moe", "libbanz_backend_qwen4.so", "", {1u}}, err);
}

std::string exe_dir() {
    char          buf[PATH_MAX];
    const ssize_t n = ::readlink("/proc/self/exe", buf, sizeof(buf) - 1u);
    if (n <= 0) return {};
    const std::string path(buf, size_t(n));
    const size_t      slash = path.rfind('/');
    return slash == std::string::npos ? std::string() : path.substr(0, slash);
}

// The manifest of our firmware, compiled in from arc_fw/fw_v17_full.sha256 (cmake/wp3_engine.cmake).
constexpr const char* kOurFirmwareManifest =
#include "banz_engine_firmware_manifest.inc"
    ;

std::string env_or(const char* name, const std::string& fallback) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' ? std::string(v) : fallback;
}

// Our folder (BANZ_ENGINE_FIRMWARE_DIR names another, still checked against the compiled manifest), the private copy
// under BANZ_ENGINE_FIRMWARE_COPY_ROOT (default: the temp folder).
banz::core::FrontDefaults front_defaults() {
    return banz::core::FrontDefaults{env_or("BANZ_ENGINE_FIRMWARE_DIR", kOurFirmwareDir), kOurFirmwareManifest,
                                     exe_dir(), env_or("BANZ_ENGINE_FIRMWARE_COPY_ROOT", "")};
}

}  // namespace

int main(int argc, char** argv) {
    banz::core::BackendRegistry registry;
    std::string                 err;
    if (!register_backends(registry, &err)) {
        std::fprintf(stderr, "[ENGINE] refused: %s\n", err.c_str());
        return 2;
    }
    return banz::core::run_engine(registry, front_defaults(), argc, argv);
}
