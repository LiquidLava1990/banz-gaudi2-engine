// Core backend registry (backend_registry.hpp): families, the backend argv and the module loader.
#include "banz/core/backend_registry.hpp"

#include <dlfcn.h>

#include <mutex>

namespace banz::core {

bool BackendRegistry::add(Backend backend, std::string* err) {
    const auto refuse = [err](std::string why) {
        if (err != nullptr) *err = std::move(why);
        return false;
    };
    if (backend.family.empty() || backend.module.empty()) return refuse("a backend needs a family and a module");
    if (find(backend.family) != nullptr) return refuse("family " + backend.family + " already has a backend");
    backends_.push_back(std::move(backend));
    return true;
}

const Backend* BackendRegistry::find(std::string_view family) const noexcept {
    for (const Backend& b : backends_) {
        if (b.family == family) return &b;
    }
    return nullptr;
}

std::vector<std::string> BackendRegistry::families() const {
    std::vector<std::string> out;
    for (const Backend& b : backends_) out.push_back(b.family);
    return out;
}

std::vector<std::string> backend_args(const std::string& argv0, const std::vector<std::string>& rest,
                                      const Backend& backend, const LayoutKey& layout) {
    std::vector<std::string> out = {argv0};
    bool                     put = false;
    for (size_t i = 0; i < rest.size(); ++i) {
        const bool world = !backend.world_flag.empty() && rest[i] == backend.world_flag && i + 1 < rest.size();
        if (!world) {
            out.push_back(rest[i]);
            continue;
        }
        out.insert(out.end(), {rest[i], std::to_string(layout.world)});
        put = true;
        ++i;
    }
    if (!backend.world_flag.empty() && !put) out.insert(out.end(), {backend.world_flag, std::to_string(layout.world)});
    return out;
}

BackendEntry load_backend(const std::string& module_path, std::string* err) {
    // One module a process: two runners' static objects and card state must never live side by side.
    static std::mutex  mu;
    static std::string loaded;
    const std::lock_guard<std::mutex> lock(mu);
    if (!loaded.empty()) {
        if (err != nullptr) *err = "backend module " + loaded + " is loaded already; one module a process, not " + module_path;
        return nullptr;
    }
    void* handle = ::dlopen(module_path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (handle == nullptr) {
        const char* why = ::dlerror();
        if (err != nullptr) *err = "backend module " + module_path + ": " + (why != nullptr ? why : "dlopen failed");
        return nullptr;
    }
    void* sym = ::dlsym(handle, kBackendEntrySymbol);
    if (sym == nullptr) {
        if (err != nullptr) *err = "backend module " + module_path + " has no " + kBackendEntrySymbol;
        ::dlclose(handle);
        return nullptr;
    }
    loaded = module_path;
    return reinterpret_cast<BackendEntry>(sym);  // the module stays loaded for the process
}

}  // namespace banz::core
