// Hot and cold expert matrix launches must give the same bytes. The FP8 hot set (HotExpertFp8Cache) fills its HBM
// slots with the cold path's own unpack launches (same kernel, codes and scales; only the output moves from the
// SRAM bank to HBM), and its MME templates come from compile_fp8_mme_template with mem_b = HBM where the cold
// ones use mem_b = SRAM. This test compiles both for every Tight-M bucket of the CompactMoE up and down shapes,
// single and dual engine, and requires the descriptor templates (every dword, engine split and address index) to
// be equal, so only the B address patched in at push time differs. A control checks that the comparison sees a
// one-row change.
#include "banz_dsv41_fp8_mme.hpp"

#include <cstdio>

namespace {

namespace dsv = banz::dsv41;

constexpr uint32_t kHidden = 5120u;
constexpr uint32_t kInter = 2304u;
constexpr uint32_t kBuckets[] = {4u, 8u, 16u, 32u, 64u, 128u, 256u};

int g_pass = 0;
int g_fail = 0;

void check(bool ok, const char* what, uint32_t m, bool dual) {
    if (ok) {
        ++g_pass;
        return;
    }
    ++g_fail;
    std::fprintf(stderr, "FAIL %s m=%u dual=%d\n", what, m, dual ? 1 : 0);
}

::ge::MmeShapeKey up_key(uint32_t m) {
    ::ge::MmeShapeKey k{};
    k.m = m;
    k.k = kHidden;
    k.n = kInter;
    k.c_row_stride = 2u * kInter;
    return k;
}

::ge::MmeShapeKey down_key(uint32_t m) {
    ::ge::MmeShapeKey k{};
    k.m = m;
    k.k = kInter;
    k.n = kHidden;
    return k;
}

void same_bytes(const ::ge::MmeShapeKey& key, bool dual) {
    const auto cold = dsv::compile_fp8_mme_template(key, dual, ::ge::MmeMemorySpace::SRAM, nullptr);
    const auto hot = dsv::compile_fp8_mme_template(key, dual, ::ge::MmeMemorySpace::HBM, nullptr);
    check(cold.has_value() && hot.has_value(), "both compile", key.m, dual);
    if (!cold.has_value() || !hot.has_value()) return;
    check(*cold == *hot, "hot template equals cold template", key.m, dual);
    if (!dual) return;
    ::ge::MmeDescriptorTemplate c0, c1, h0, h1;
    check(dsv::split_dual_mme_template(*cold, c0, c1) && dsv::split_dual_mme_template(*hot, h0, h1),
          "both split", key.m, dual);
    check(c0 == h0 && c1 == h1, "hot engine halves equal cold halves", key.m, dual);
}

void control() {
    const auto a = dsv::compile_fp8_mme_template(up_key(4u), false, ::ge::MmeMemorySpace::SRAM, nullptr);
    const auto b = dsv::compile_fp8_mme_template(up_key(8u), false, ::ge::MmeMemorySpace::SRAM, nullptr);
    check(a.has_value() && b.has_value() && !(*a == *b), "control: 4 and 8 rows differ", 4u, false);
}

}  // namespace

int main() {
    for (uint32_t m : kBuckets) {
        for (bool dual : {false, true}) {
            same_bytes(up_key(m), dual);
            same_bytes(down_key(m), dual);
        }
    }
    control();
    std::printf("test_dsv41_hot_cold_mme: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
