// The launch field setters (core/chain/launch_fields.hpp) against the assignments they replace, field by field.
#include "banz/core/chain/launch_fields.hpp"
#include "banz/layer_graph.hpp"

#include <cstdio>

namespace {

namespace ch = banz::core::chain;
int g_bad = 0;

void check(bool ok, const char* what) {
    if (!ok) ++g_bad, std::printf("FAIL %s\n", what);
}

bool kernel_is(const ge::TpcLaunchParams& p, uint64_t va, uint64_t hash, bool small) {
    return p.kernel_text_hbm_va == va && p.code_hash == hash && p.small_vlm == small;
}

struct Loaded {
    uint64_t va = 0x7000u, code_hash = 0x77u;
    bool     small_vlm = true;
    uint64_t dev_va() const noexcept { return va; }
};

}  // namespace

int main() {
    ge::TpcLaunchParams p{};
    ch::put_kernel(p, 0x1000u, 0x11u, true);
    check(kernel_is(p, 0x1000u, 0x11u, true), "by value");

    ge::TpcKernelSlot slot{};
    slot.hbm_va          = 0x2000u;
    slot.fnv1a_hash      = 0x22u;
    slot.image.small_vlm = false;
    ch::put_kernel(p, slot);
    check(kernel_is(p, 0x2000u, 0x22u, false), "slot without a code hash: its text hash");
    slot.code_hash = 0x33u;
    ch::put_kernel(p, slot);
    check(kernel_is(p, 0x2000u, 0x33u, false), "slot with a code hash");
    ch::put_kernel(p, Loaded{});
    check(kernel_is(p, 0x7000u, 0x77u, true), "loaded kernel");

    ge::TpcLaunchParams g{};
    for (uint32_t i = 0u; i < 5u; ++i) g.grid_size[i] = 90u + i, g.box_size[i] = 80u + i;
    ch::put_grid(g, {7u, 6u, 5u}, {2u});
    const uint32_t size[5] = {7u, 6u, 5u, 93u, 94u}, box[5] = {2u, 81u, 82u, 83u, 84u};
    bool           same = true;
    for (uint32_t i = 0u; i < 5u; ++i) same = same && g.grid_size[i] == size[i] && g.box_size[i] == box[i];
    check(same, "grid: the named dims are set, the others keep what they had");
    std::printf("core_launch_fields: %d failures\n", g_bad);
    return g_bad == 0 ? 0 : 1;
}
