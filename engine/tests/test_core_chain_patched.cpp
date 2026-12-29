// Core step chain patched host chain (engine/include/banz/core/chain/patched_chain.hpp), host only:
//   plain:   an invalid chain refuses; a valid one hands the table the host image, or the CPU copy when there is no
//            host image, with the image sizes; every patch reaches the table.
//   delta:   equal values are not patched again; the table gets the last values; a failed apply keeps the old ones.
//   types:   both model chains are the core chain (one plain, one delta) with their own fields added.
#include "banz/core/chain/patched_chain.hpp"
#include "banz_dsv41_direct_decode.hpp"
#include "banz_qwen4_direct_decode.hpp"

#include <cstdint>
#include <cstdio>
#include <string>
#include <type_traits>

namespace {

int g_checks = 0;
int g_fails  = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    g_fails += ok ? 0 : 1;
    std::printf("[%s] %s\n", ok ? "ok" : "FAIL", what.c_str());
    std::fflush(stdout);
}

struct ToyValues {
    uint32_t v = 0u;
    bool     operator==(const ToyValues& o) const noexcept { return v == o.v; }
};

struct ToyTable {
    int              calls    = 0;
    const uint8_t*   last_tpc = nullptr;
    size_t           last_tpc_bytes = 0u;
    uint32_t         prev_seen = 0xFFFFFFFFu;
    bool             fail_next = false;
    bool apply(uint8_t* tpc, size_t tb, uint8_t*, size_t, const ToyValues&, size_t* n) noexcept {
        ++calls;
        last_tpc       = tpc;
        last_tpc_bytes = tb;
        if (n != nullptr) *n = 1u;
        return true;
    }
    bool apply(uint8_t* tpc, size_t tb, uint8_t* mme, size_t mb, const ToyValues& v, size_t* n,
               const ToyValues* prev) noexcept {
        prev_seen = prev != nullptr ? prev->v : 0xFFFFFFFFu;
        if (fail_next) {
            fail_next = false;
            return false;
        }
        return apply(tpc, tb, mme, mb, v, n);
    }
};

void test_plain() {
    banz::core::PatchedHostChain<ToyTable, ToyValues> ch{};
    check(!ch.patch(ToyValues{1u}), "plain: an invalid chain refuses");
    ch.valid                    = true;
    ch.tpc_cpu_copy.assign(64u, 0u);
    ch.prepared.tpc_image_bytes = 64u;
    check(ch.patch(ToyValues{1u}) && ch.patches.last_tpc == ch.tpc_cpu_copy.data() && ch.patches.last_tpc_bytes == 64u,
          "plain: the CPU copy when there is no host image");
    uint8_t host[8] = {};
    ch.tpc_host_ptr = host;
    check(ch.patch(ToyValues{1u}) && ch.patches.last_tpc == host && ch.patches.calls == 2,
          "plain: the host image first, equal values patched again");
    check(ch.tpc_writable() && ch.image_bytes() == 64u, "plain: writable, image bytes");
}

void test_delta() {
    banz::core::PatchedHostChain<ToyTable, ToyValues, true> ch{};
    ch.valid = true;
    check(ch.patch(ToyValues{5u}) && ch.patches.prev_seen == 0xFFFFFFFFu && ch.patches.calls == 1,
          "delta: the first patch has no last values");
    check(ch.patch(ToyValues{5u}) && ch.patches.calls == 1, "delta: equal values are not patched again");
    check(ch.patch(ToyValues{6u}) && ch.patches.prev_seen == 5u && ch.patches.calls == 2,
          "delta: the table gets the last values");
    ch.patches.fail_next = true;
    check(!ch.patch(ToyValues{7u}) && ch.last_applied.v == 6u, "delta: a failed apply keeps the last values");
}

void test_types() {
    using Ds = banz::core::PatchedHostChain<banz::dsv41::EcbPatchTable, banz::dsv41::EcbPatchValues>;
    using Q4 = banz::core::PatchedHostChain<banz::qwen4::Qwen4PatchTable, banz::qwen4::Qwen4PatchValues, true>;
    check(std::is_base_of_v<Ds, banz::dsv41::PatchedHostEcbChain>, "types: first model chain is the core chain");
    check(std::is_base_of_v<Q4, banz::qwen4::PatchedHostEcbChain>, "types: second model chain is the delta chain");
}

}  // namespace

int main() {
    test_plain();
    test_delta();
    test_types();
    std::printf("test_core_chain_patched: %d of %d\n", g_checks - g_fails, g_checks);
    return g_fails == 0 ? 0 : 1;
}
