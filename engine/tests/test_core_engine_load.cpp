// SPDX-License-Identifier: Apache-2.0
// Every banz_engine backend module loads with every symbol bound at once (RTLD_NOW) and exports its C entry: a module that
// leaves a symbol for no library to define (a core static library its runner links but the module does not) fails here,
// not at a release start. Usage: test_core_engine_load MODULE...
#include <dlfcn.h>

#include <cstdio>

namespace {

bool loads(const char* path) {
    void* handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (handle == nullptr) {
        const char* why = dlerror();
        std::printf("FAIL %s: %s\n", path, why != nullptr ? why : "dlopen failed without a reason");
        return false;
    }
    const bool entry = dlsym(handle, "banz_backend_serve") != nullptr;
    std::printf("%s %s: %s\n", entry ? "OK" : "FAIL", path,
                entry ? "every symbol bound, banz_backend_serve exported" : "no banz_backend_serve export");
    return entry;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("usage: test_core_engine_load MODULE...\n");
        return 2;
    }
    int failed = 0;
    for (int i = 1; i < argc; ++i) failed += loads(argv[i]) ? 0 : 1;
    std::printf("test_core_engine_load: %d modules, %d failures\n", argc - 1, failed);
    return failed == 0 ? 0 : 1;
}
