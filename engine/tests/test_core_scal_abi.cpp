// CTest core_scal_abi: the card library's C records (banz/core/scal_abi.hpp) keep the byte layout of scal.h 1.24.2, and
// the completion group probe takes a counter address only from an object whose fields all agree. Host only.
#include "banz/core/scal_abi.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

using namespace banz::core::scal_abi;

int g_checks = 0;
int g_fails  = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    g_fails += ok ? 0 : 1;
    std::printf("[%s] %s\n", ok ? "ok" : "FAIL", what.c_str());
}

void test_layout() {
    check(sizeof(ScalBufferInfoAbi) == 32u && offsetof(ScalBufferInfoAbi, core_address) == 8u &&
              offsetof(ScalBufferInfoAbi, host_address) == 16u && offsetof(ScalBufferInfoAbi, device_address) == 24u,
          "layout: buffer");
    check(sizeof(ScalStreamInfoAbi) == 64u && offsetof(ScalStreamInfoAbi, control_core_buffer) == 32u &&
              offsetof(ScalStreamInfoAbi, isDirectMode) == 52u && offsetof(ScalStreamInfoAbi, fenceCounterAddress) == 56u,
          "layout: stream");
    check(sizeof(ScalMemPoolInfoAbi) == 64u && offsetof(ScalMemPoolInfoAbi, core_base_address) == 40u &&
              offsetof(ScalMemPoolInfoAbi, totalSize) == 48u && offsetof(ScalMemPoolInfoAbi, freeSize) == 56u,
          "layout: memory pool");
    check(sizeof(ScalCgInfoV3Abi) == 0xA8u && offsetof(ScalCgInfoV3Abi, current_value) == 56u &&
              offsetof(ScalCgInfoV3Abi, force_order_inc_value) == 92u, "layout: completion group");
    check(sizeof(ScalSoPoolInfoAbi) == 48u && offsetof(ScalSoPoolInfoAbi, name) == 24u, "layout: sync object pool");
    check(offsetof(ScalControlCoreInfoV2Abi, dccm_message_queue_address) == 24u, "layout: control core");
    check(offsetof(ScalHostFenceCounterInfoAbi, ctr) == 24u, "layout: host fence counter");
}

// A completion group object as the library lays it out, its counter address at 0x48.
struct FakeGroup {
    alignas(8) uint64_t  counter = 41u;
    std::vector<uint8_t> bytes   = std::vector<uint8_t>(0x100u, 0u);
    ScalCgInfoV3Abi      info{};

    template <typename T>
    void put(size_t off, T v) { std::memcpy(bytes.data() + off, &v, sizeof(v)); }

    FakeGroup() {
        info.long_so_sm = 3u;             put<uint32_t>(0x3cu, 3u);
        info.long_so_index = 77u;         put<uint32_t>(0x40u, 77u);
        info.tdr_enabled = true;          put<uint8_t>(0x50u, 1u);
        info.tdr_sos = 9u;                put<uint32_t>(0x54u, 9u);
        info.index_in_scheduler = 5u;     put<uint32_t>(0xe0u, 5u);
        info.force_order = true;          put<uint8_t>(0xf0u, 1u);
        info.force_order_inc_value = 1u;  put<uint32_t>(0xf4u, 1u);
        info.current_value = 41u;         put<uint64_t>(0x48u, reinterpret_cast<uintptr_t>(&counter));
    }
    bool found() { return probe_scal_cg_counter_ptr(bytes.data(), info) == &counter; }
    bool none() { return probe_scal_cg_counter_ptr(bytes.data(), info) == nullptr; }
};

void test_probe() {
    check(FakeGroup{}.found(), "probe: every field agrees, the counter is found");
    for (const size_t off : {0x3cu, 0x40u, 0x50u, 0x54u, 0xe0u, 0xf0u, 0xf4u}) {
        FakeGroup g;
        g.put<uint8_t>(off, off == 0x50u || off == 0xf0u ? 0u : 200u);
        check(g.none(), "probe: a wrong field at " + std::to_string(off) + " gives none");
    }
    FakeGroup g;
    g.counter = 40u;
    check(g.none(), "probe: a counter that is not the current value gives none");
    g.counter = 41u;
    g.info.isDirectMode = true;
    check(g.none() && probe_scal_cg_counter_ptr(nullptr, g.info) == nullptr, "probe: direct mode or no group gives none");
    FakeGroup odd;
    odd.put<uint64_t>(0x48u, 0x10003u);
    check(odd.none(), "probe: an odd address is never read");
}

}  // namespace

int main() {
    test_layout();
    test_probe();
    std::printf("core_scal_abi: %d checks, %d failures\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
