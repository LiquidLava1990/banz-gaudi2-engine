// Core backend registry: a spec family maps to the backend that serves it. A backend is a shared module loaded only
// when its family is asked for, so a second model's static objects never run and two large runners never share one
// symbol table (equal inline names, global objects). Each module exports the C entry kBackendEntrySymbol, which runs
// the backend's own start with an argv as its old main took.
#pragma once

#include "banz/core/parts_registry.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace banz::core {

inline constexpr const char* kBackendEntrySymbol = "banz_backend_serve";
using BackendEntry = int (*)(int argc, char** argv);

struct Backend {
    std::string           family;       // the spec's "family"
    std::string           module;       // shared module file, a bare name is looked up next to banz_engine
    std::string           world_flag;   // the backend's flag for the world ("--tp"); empty: it takes no world flag
    std::vector<uint32_t> worlds;       // worlds the backend serves; empty: any
};

class BackendRegistry {
public:
    bool add(Backend backend, std::string* err);  // refuses an empty or second entry of one family
    const Backend* find(std::string_view family) const noexcept;
    std::vector<std::string> families() const;

private:
    std::vector<Backend> backends_;
};

// The backend's argv: argv0, the arguments without the engine's own flags, the world flag set to the layout's world
// (added when missing, replaced when given); a backend with no world flag gets none.
std::vector<std::string> backend_args(const std::string& argv0, const std::vector<std::string>& rest,
                                      const Backend& backend, const LayoutKey& layout);

// Loads `module` (RTLD_NOW | RTLD_LOCAL) and returns its entry; nullptr with the loader's reason. One module a
// process: once one loaded, every further call is refused naming it.
BackendEntry load_backend(const std::string& module_path, std::string* err);

}  // namespace banz::core
