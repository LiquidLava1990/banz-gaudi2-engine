// A fake backend module for test_core_engine_front: writes its argv and HABANA_SCAL_BIN_PATH to the file named by
// BANZ_FAKE_BACKEND_OUT, one line each, and returns 7.
#include <cstdio>
#include <cstdlib>

extern "C" __attribute__((visibility("default"))) int banz_backend_serve(int argc, char** argv) {
    const char* out = std::getenv("BANZ_FAKE_BACKEND_OUT");
    std::FILE*  f   = out != nullptr ? std::fopen(out, "w") : nullptr;
    if (f == nullptr) return 1;
    for (int i = 0; i < argc; ++i) std::fprintf(f, "%s\n", argv[i]);
    const char* fw = std::getenv("HABANA_SCAL_BIN_PATH");
    std::fprintf(f, "fw=%s\n", fw != nullptr ? fw : "(unset)");
    std::fclose(f);
    return 7;
}
