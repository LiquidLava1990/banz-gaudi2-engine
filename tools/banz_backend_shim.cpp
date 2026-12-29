// The C entry of a banz_engine backend module (banz/core/backend_registry.hpp): forwards to the runner's entry,
// declared in BANZ_BACKEND_HEADER and named by BANZ_BACKEND_ENTRY at build time (cmake/wp3.cmake).
#if !defined(BANZ_BACKEND_HEADER) || !defined(BANZ_BACKEND_ENTRY)
#error "BANZ_BACKEND_HEADER and BANZ_BACKEND_ENTRY name the runner's entry header and function"
#endif

#include BANZ_BACKEND_HEADER

extern "C" __attribute__((visibility("default"))) int banz_backend_serve(int argc, char** argv) {
    return BANZ_BACKEND_ENTRY(argc, argv);
}
