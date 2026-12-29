// Core step chain arenas (engine/include/banz/core/chain/host_ecb_arena.hpp, sram_arena.hpp): the one Host-ECB
// arena that stages chain images in host memory and the one SRAM scratch arena builder; both model step chains
// name these types and keep no copy of their own.
//   types:  both model step chains use the core types (same type, not a look alike).
//   sram:   alloc aligns to 256 B, refuses past the budget and names the region; validate finds no overlap.
//   ecb:    a CPU arena gives slices at the synthetic bases it was given, 256 B aligned, first fit over slabs, a new
//           slab when none has room, rewind starts over at the same addresses, the cap refuses a slab.
#include "banz/core/chain/host_ecb_arena.hpp"
#include "banz/core/chain/sram_arena.hpp"
#include "banz_dsv41_direct_decode.hpp"
#include "banz_qwen4_direct_decode.hpp"

#include <cstdint>
#include <cstdio>
#include <string>
#include <type_traits>

namespace {

using banz::core::HostEcbArena;
using banz::core::HostEcbSlice;
using banz::core::SramArenaBuilder;

int g_checks = 0;
int g_fails  = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    g_fails += ok ? 0 : 1;
    std::printf("[%s] %s\n", ok ? "ok" : "FAIL", what.c_str());
    std::fflush(stdout);
}

constexpr uint64_t kMiB = 1024u * 1024u;

void test_types() {
    check(std::is_same_v<banz::dsv41::DirectDecodeEngine, banz::core::direct::StepEngine<banz::dsv41::DirectDecodeModel>>,
          "types: first model step chain is the core engine, which holds the core arena");
    check(std::is_same_v<banz::qwen4::HostEcbArena, HostEcbArena>, "types: second model step chain uses the core arena");
    check(std::is_same_v<banz::qwen4::HostEcbSlice, HostEcbSlice>, "types: second model slice is the core slice");
    check(std::is_same_v<banz::dsv41::SramArenaBuilder, SramArenaBuilder>, "types: first model SRAM builder is core");
    check(std::is_same_v<banz::qwen4::SramArenaBuilder, SramArenaBuilder>, "types: second model SRAM builder is core");
}

void test_sram() {
    SramArenaBuilder ab(0x1000010u, 4096u);
    check(ab.base() == 0x1000100u, "sram: base rounds up to 256 B");
    const uint64_t a = ab.alloc("a", 1u);
    const uint64_t b = ab.alloc("b", 300u, 1024u);
    check(a == 0x1000100u && b == 0x1000400u, "sram: regions 256 B aligned, a larger alignment kept");
    check(ab.used_bytes() == 0x500u && ab.validate(), "sram: used bytes and a clean layout");
    check(ab.alloc("big", 8192u) == 0u && ab.overflow(), "sram: an allocation past the budget is refused");
    std::string err;
    check(!ab.validate(&err) && err == "SRAM arena overflow allocating big", "sram: the refusal names the region");
}

void test_ecb_slices() {
    HostEcbArena arena;
    check(arena.init_cpu(4u * kMiB, 0x00007F0000000000ULL, 0x41000000u, 12u * kMiB), "ecb: CPU arena opens");
    const HostEcbSlice s1 = arena.alloc(100u);
    const HostEcbSlice s2 = arena.alloc(300u);
    check(s1.valid() && s1.dev_va == 0x00007F0000000000ULL && s1.core_addr == 0x41000000u && s1.bytes == 256u,
          "ecb: first slice at the given bases, 256 B");
    check(s2.dev_va == s1.dev_va + 256u && s2.bytes == 512u, "ecb: next slice follows, rounded to 256 B");
    const HostEcbSlice s3 = arena.alloc(4u * kMiB);
    check(s3.valid() && arena.slab_count() == 2u && s3.dev_va == s1.dev_va + 4u * kMiB,
          "ecb: no room in the first slab gives a second slab after it");
    const HostEcbSlice s4 = arena.alloc(1024u);
    check(s4.dev_va == s2.dev_va + 512u, "ecb: first fit goes back to the first slab");
    check(arena.overlaps_dev_va(s3.dev_va, 1u) && !arena.overlaps_dev_va(0x1000u, 16u), "ecb: overlap test");
    arena.rewind_slabs();
    check(arena.used_bytes() == 0u && arena.alloc(100u).dev_va == s1.dev_va, "ecb: rewind starts at the same place");
    check(!arena.alloc(16u * kMiB).valid(), "ecb: a slab past the cap is refused");
}

void test_ecb_defaults() {
    HostEcbArena arena;
    check(arena.init_cpu(1u), "ecb: default CPU arena opens");
    const HostEcbSlice s = arena.alloc(1u);
    check(s.dev_va == 0x0000100080000000ULL && s.core_addr == 0x50000000u && arena.capacity_bytes() == 4u * kMiB,
          "ecb: default bases and the 4 MiB least slab");
}

}  // namespace

int main() {
    test_types();
    test_sram();
    test_ecb_slices();
    test_ecb_defaults();
    std::printf("test_core_chain_arena: %d of %d\n", g_checks - g_fails, g_checks);
    return g_fails == 0 ? 0 : 1;
}
