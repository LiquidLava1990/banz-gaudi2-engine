// The vendor TPC simulator with the state a core has on a card: this library is loaded in its place (same functions, the
// ones kernels/tests/flash_rows4/tpcsim.hpp takes) and hands every call on. The vendor library starts each launch with
// zeros in every register and in both local memories; a core on a card starts it with what the launch before left there:
// another step of the same program, or the same kernel at another size. Here each launch starts with random registers
// and with local memories full of one word, a NaN or 5.02 in turn, so a kernel that takes a value it never set gives
// other bytes than the clean build it is compared with, whatever the launch before was.
//   DIRTY_SIM_REAL  the vendor library        DIRTY_SIM_SEED  seed of the registers (1); 0 leaves the machine clean
#include <dlfcn.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace {

void* real(const char* name) {
    static void* lib = [] {
        const char* path = std::getenv("DIRTY_SIM_REAL");
        void* h = path != nullptr ? dlopen(path, RTLD_NOW | RTLD_LOCAL) : nullptr;
        if (h == nullptr) std::fprintf(stderr, "dirty_sim: DIRTY_SIM_REAL not loaded: terminate\n"), std::_Exit(3);
        return h;
    }();
    void* f = dlsym(lib, name);
    if (f == nullptr) std::fprintf(stderr, "dirty_sim: no %s: terminate\n", name), std::_Exit(3);
    return f;
}

unsigned seed() {
    static const unsigned s = [] {
        const char* v = std::getenv("DIRTY_SIM_SEED");
        const unsigned n = v != nullptr ? unsigned(std::atoi(v)) : 1u;
        std::srand(n);
        return n;
    }();
    return s;
}

void soil(void* tpc) {
    static unsigned launch = 0u;
    if (seed() == 0u) return;
    const int word = (launch++ + seed()) % 2u == 0u ? 0x40A0A0A0 : 0x7FC1C1C1;
    reinterpret_cast<void (*)(void*)>(real("tpc_randomizeRfs"))(tpc);
    reinterpret_cast<void (*)(void*, int)>(real("tpc_initVLM"))(tpc, word);
    reinterpret_cast<void (*)(void*, int)>(real("tpc_initSLM"))(tpc, word);
}

}  // namespace

#define HAND_ON(RET, NAME, PARAMS, ARGS) \
    extern "C" RET NAME PARAMS { return reinterpret_cast<RET(*) PARAMS>(real(#NAME)) ARGS; }

using Cb = void*;
HAND_ON(void*, tpc_createWithMemCB, (uint8_t g, uint8_t m, Cb r, Cb w, void* a, void* b, void* c), (g, m, r, w, a, b, c))
HAND_ON(void, tpc_destruct, (void* t), (t))
HAND_ON(void, tpc_runFullKernel, (void* t), (t))
HAND_ON(void, tpc_loadVpeProgramInSize, (void* t, void* p, uint32_t n), (t, p, n))
HAND_ON(void, tpc_loadTensorDescriptor, (void* t, uint32_t i, const void* d), (t, i, d))
HAND_ON(void, tpc_setSRF, (void* t, int i, uint32_t v, uint32_t n, int s), (t, i, v, n, s))
HAND_ON(void, tpc_setIRF, (void* t, int i, int d, int v, int s), (t, i, d, v, s))
HAND_ON(void, tpc_setIRF32mode, (void* t, bool on), (t, on))
HAND_ON(void, tpc_setSlmSizeInKBytes, (void* t, uint32_t n), (t, n))
HAND_ON(void, tpc_setVlmSizeInKBytes, (void* t, uint32_t n), (t, n))
HAND_ON(uint32_t, tpc_getSupportedStatBufferSize, (void* t), (t))
HAND_ON(void, tpc_getVpeStatisticsInBuffer, (void* t, uint32_t* p, uint32_t n), (t, p, n))

// Called once a launch, before its program, tensors and scalars are set.
extern "C" void tpc_init(void* t) {
    reinterpret_cast<void (*)(void*)>(real("tpc_init"))(t);
    soil(t);
}
