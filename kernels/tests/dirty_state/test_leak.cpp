// Runs the planted fault of dirty_state (leak.c) against its clean build: usage as every A/B test here,
// test_leak <simulator> <A.o> <B.o> <case> <seed>; no arguments: list the case names.
#include <cstdlib>
#include <cstring>

#include "../sim_ab.hpp"

int main(int argc, char** argv) {
    const char* names[] = {"vector_memory", "scalar_memory", "register", "nothing"};
    if (argc != 6) {
        for (const char* n : names) std::printf("%s\n", n);
        return argc == 1 ? 0 : 2;
    }
    uint32_t what = 0u;
    while (what < 3u && std::strcmp(names[what], argv[4]) != 0) ++what;
    tsim::Api api;
    api.load(argv[1]);
    simab::Bench b[2];
    for (int i = 0; i < 2; ++i) {
        const int r = simab::add_out(b[i], 256u);
        b[i].launch.tensors = {simab::ten(r, tsim::Dt::F32, {64u})};
        b[i].launch.srfs = {what, 0u};
        (void)simab::run_box(api, b[i], tsim::elf_text(argv[2 + i]), 0u, 1u);
    }
    size_t at = 0;
    const size_t n = simab::diff_bytes(b[0], b[1], &at);
    const bool ok = n == 0u && simab::clean(b[0]) && simab::clean(b[1]);
    std::printf("case %s seed %s diff_bytes=%zu %s\n", argv[4], argv[5], n, ok ? "EQUAL" : "DIFF");
    return ok ? 0 : 1;
}
