// tools/banz_qwen4_pack_kind.hpp: the pack kinds the Qwen4 weight loader refuses, each by its name, and the two it
// takes (N-fastest with ready c2 scales, and N-fastest without them when the c2 scale mode is not asked for).
#include "banz_qwen4_pack_kind.hpp"

#include <cstdio>
#include <string>

namespace {

using banz::qwen4::PackKind;

int g_fail = 0;

void check(bool ok, const char* what) {
    if (ok) return;
    ++g_fail;
    std::fprintf(stderr, "FAIL: %s\n", what);
}

bool refused_as(const PackKind& k, const char* name) {
    return banz::qwen4::refused_pack_kind(k).rfind(name, 0) == 0;
}

} // namespace

int main() {
    const PackKind live{.n_fastest = true, .dense_fp8 = false, .c2_scales = true, .want_c2 = true, .want_swizzle = false};
    check(banz::qwen4::refused_pack_kind(live).empty(), "the live pack is taken");

    PackKind plain  = live;
    plain.c2_scales = false;
    plain.want_c2   = false;
    check(banz::qwen4::refused_pack_kind(plain).empty(), "N-fastest without c2 scales is taken when c2 is not asked for");

    PackKind unused_c2 = live;
    unused_c2.want_c2  = false;
    check(banz::qwen4::refused_pack_kind(unused_c2).empty(), "ready c2 scales nobody asks for are no refusal");

    PackKind k  = live;
    k.n_fastest = false;
    check(refused_as(k, "K-fastest"), "K-fastest is refused by name");
    k           = live;
    k.c2_scales = false;
    check(refused_as(k, "online c2"), "c2 asked of a pack without c2 scales is refused by name");
    k              = live;
    k.want_swizzle = true;
    check(refused_as(k, "swizzled"), "swizzled weights are refused by name");
    k           = live;
    k.dense_fp8 = true;
    check(refused_as(k, "dense FP8"), "a dense FP8 pack is refused by name");

    std::printf("qwen4_pack_kind: %d failures\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
