// SPDX-License-Identifier: Apache-2.0
// WP4 proof: the Qwen4 decode chains built before and after the move into engine/parts/qwen4 are the same bytes.
// Each case builds one step's chain through Qwen4DirectDecodeEngine on the CPU mock backend (synthetic ECB images),
// patches it with that step's values and hashes both images. The reference table below was recorded on the q5a
// source (the live Qwen4 runner, binary 0bd5ea1f); a refused case is part of the reference too.
// Run with --print to list the hashes of the tree under test in table form.

// The synthetic banks, layers and workspace of the direct decode test, reused as they are (same translation unit).
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#define main qwen4_direct_decode_test_main
#include "test_qwen4_direct_decode.cpp"
#undef main
#pragma GCC diagnostic pop

#include "qwen4_step_shapes.hpp"

#include <cinttypes>
#include <cstring>
#include <map>

namespace {

constexpr uint64_t kFnvOffset = 0xCBF29CE484222325ULL;
constexpr uint64_t kFnvPrime  = 0x100000001B3ULL;
uint64_t fnv1a(const uint8_t* p, size_t n, uint64_t h = kFnvOffset) {
    for (size_t i = 0u; i < n; ++i) h = (h ^ p[i]) * kFnvPrime;
    return h;
}

struct ChainHash {
    bool     built    = false;
    uint64_t tpc      = 0ULL;
    uint64_t mme      = 0ULL;
    uint32_t op_count = 0u;
};

// Hashes the patched chain the engine staged for `req`; built=false when the engine declines it.
ChainHash hash_step(Qwen4DirectDecodeEngine& engine, const Qwen4StepRequest& req) {
    ChainHash out{};
    if (!engine.can_handle_request(req)) return out;
    std::string err;
    if (!engine.try_step(req, nullptr, &err)) return out;
    const Qwen4DirectBucketState* bs = engine.bucket_state(req.chain_key());
    if (bs == nullptr || !bs->full_chain.valid) return out;
    const PatchedHostEcbChain& ch = bs->full_chain;
    out.built    = true;
    out.tpc      = fnv1a(ch.tpc_host_ptr, ch.tpc_bytes());
    out.mme      = fnv1a(ch.mme_host_ptr, ch.mme_bytes());
    out.op_count = ch.op_count;
    return out;
}

// One engine for every case of one bucket and mode, so each case sees a fresh arena like a runner start.
ChainHash run_case(const SyntheticFusedSpecFixture& fx, const HashCase& c) {
    std::unordered_map<uint32_t, Qwen4MmeBank> banks{{c.bucket, fx.make_mme(c.bucket, false)}};
    if (c.prewarm != 0u) banks.emplace(c.prewarm, fx.make_mme(c.prewarm, false));
    auto backend = Qwen4DirectBackend::make_cpu_mock();
    Qwen4DirectDims                dims   = fx.dims;
    std::vector<Qwen4LayerWeights> layers = fx.layers;
    Qwen4KernelBank                kb     = fx.kb;
    if (c.any_slot) make_any_slot(fx, dims, layers, kb, c.max_rows);
    Qwen4DirectDecodeEngine engine;
    std::string err;
    const uint32_t at_init = c.prewarm != 0u ? c.prewarm : c.bucket;
    if (!engine.init(hash_config(c.fused, c.max_rows), dims, backend, kb, banks, layers, fx.ws, {at_init}, &err)) {
        std::fprintf(stderr, "init refused for %s: %s\n", c.name.c_str(), err.c_str());
        return {};
    }
    return hash_step(engine, c.make());
}

struct RefRow {
    const char* name;
    bool        built;
    uint64_t    tpc;
    uint64_t    mme;
    uint32_t    op_count;
};

// Reference: the first 76 rows from the q5a source (wp4 base ac02adf), recorded with --print 12-23: 68 build a chain, 8
// are refused (drafts of 5 and 7 chats of 2 tokens: 10 and 14 rows are no prewarmed bucket). The 12 rows of c5x4, c6x4
// and c7x4 (20, 24 and 28 rows, the runner's exact step widths) were recorded with --print on the parent of the decode
// part (f530c00, with this lib): 88 cases, 80 build a chain.
const RefRow kReference[] = {
    // BEGIN REFERENCE
    {"plain c1 ctx512", true, 0xf157c21bda13bbdfULL, 0xf5dbc5d6eaa30584ULL, 914u},
    {"plain c2 ctx512", true, 0x5ef29809f1483182ULL, 0xbefb049fc627b339ULL, 1176u},
    {"plain c3 ctx512", true, 0xc45d42bb51a8f1a3ULL, 0x6219f70bef07b60bULL, 1176u},
    {"plain c4 ctx512", true, 0x1dae69088742ba74ULL, 0x6219f70bef07b60bULL, 1176u},
    {"plain c5 ctx512", true, 0x037232bd2f46c278ULL, 0x8792c705c221b75dULL, 1176u},
    {"plain c6 ctx512", true, 0xe09fa714fd845356ULL, 0x3511e6b287d559afULL, 1176u},
    {"plain c7 ctx512", true, 0xf538e21829564b33ULL, 0x5f0c5321f9954190ULL, 1176u},
    {"plain c8 ctx512", true, 0x791e21da9b9abff8ULL, 0x5f0c5321f9954190ULL, 1176u},
    {"verify c1x4 ctx512", true, 0x0ee020b36f597148ULL, 0xf638bc1608e12c4cULL, 1126u},
    {"verify c2x4 ctx512", true, 0x6d9ad58750dfff1bULL, 0xdf0f1b113ad4b1afULL, 1126u},
    {"verify c3x4 ctx512", true, 0x364f1428a6464844ULL, 0xe1eab1b827deae77ULL, 1116u},
    {"verify c3x2 ctx512", true, 0xf62fa9ef2f5706d4ULL, 0x23f8ac126ff0f0a4ULL, 1126u},
    {"verify c4x2 ctx512", true, 0x1107a02bf32c682fULL, 0xdf0f1b113ad4b1afULL, 1126u},
    {"verify c5x2 ctx512", false, 0x0000000000000000ULL, 0x0000000000000000ULL, 0u},
    {"verify c6x2 ctx512", true, 0xda0cacd695abe933ULL, 0xe1eab1b827deae77ULL, 1116u},
    {"verify c7x2 ctx512", false, 0x0000000000000000ULL, 0x0000000000000000ULL, 0u},
    {"verify c8x2 ctx512", true, 0x1010c3c13e5315c8ULL, 0xb2917c83d20c0f25ULL, 1116u},
    {"verify c5x4 ctx512", true, 0x10573b8965e5a3deULL, 0xe767d6cc03291c8dULL, 1156u},
    {"verify c6x4 ctx512", true, 0x18755a0bb6809226ULL, 0x7b109e5a1f015debULL, 1156u},
    {"verify c7x4 ctx512", true, 0xe857b39f1b12400dULL, 0x91962c0628f703edULL, 1156u},
    {"fused c1x8 slot0 ctx512", true, 0xa3dd580f839f9a14ULL, 0xdfe57632d9575b6eULL, 1152u},
    {"fused c1x8 slot3 ctx512", true, 0x81c0c53015919be7ULL, 0xdfe57632d9575b6eULL, 1152u},
    {"plain c1 ctx1536", true, 0x57e1549e5af73a23ULL, 0xf5dbc5d6eaa30584ULL, 884u},
    {"plain c2 ctx1536", true, 0x1e786e1b92e9aad7ULL, 0xbefb049fc627b339ULL, 1146u},
    {"plain c3 ctx1536", true, 0x29c64f5e65658eceULL, 0x6219f70bef07b60bULL, 1146u},
    {"plain c4 ctx1536", true, 0x4a6cbb22dcc4d091ULL, 0x6219f70bef07b60bULL, 1146u},
    {"plain c5 ctx1536", true, 0x38fd747e48d48485ULL, 0x8792c705c221b75dULL, 1146u},
    {"plain c6 ctx1536", true, 0xd4944cba9dc254d7ULL, 0x3511e6b287d559afULL, 1146u},
    {"plain c7 ctx1536", true, 0xfeb01f8538726646ULL, 0x5f0c5321f9954190ULL, 1146u},
    {"plain c8 ctx1536", true, 0xe83d7e92adabad01ULL, 0x5f0c5321f9954190ULL, 1146u},
    {"verify c1x4 ctx1536", true, 0x852cccd38a046850ULL, 0xb2eeb9a09fb76e4bULL, 1146u},
    {"verify c2x4 ctx1536", true, 0x0c82f2e0933588efULL, 0xc0fd70d37c56caa4ULL, 1146u},
    {"verify c3x4 ctx1536", true, 0x2e9d0d291de6ca80ULL, 0x5489b40ce7058f44ULL, 1136u},
    {"verify c3x2 ctx1536", true, 0x89460c0f9c4a6510ULL, 0x8c56fc7d408249a7ULL, 1146u},
    {"verify c4x2 ctx1536", true, 0x378136b27174cffbULL, 0xc0fd70d37c56caa4ULL, 1146u},
    {"verify c5x2 ctx1536", false, 0x0000000000000000ULL, 0x0000000000000000ULL, 0u},
    {"verify c6x2 ctx1536", true, 0x3f3db8ffa099476fULL, 0x5489b40ce7058f44ULL, 1136u},
    {"verify c7x2 ctx1536", false, 0x0000000000000000ULL, 0x0000000000000000ULL, 0u},
    {"verify c8x2 ctx1536", true, 0x7044372797b17038ULL, 0x693b4053a8a760aaULL, 1136u},
    {"verify c5x4 ctx1536", true, 0x7ea1fc7290025cd3ULL, 0xa4536c61d7984ba2ULL, 1176u},
    {"verify c6x4 ctx1536", true, 0x078ca2c6713c3efbULL, 0xeb64fb7b35102448ULL, 1176u},
    {"verify c7x4 ctx1536", true, 0x2785d19cb5fa918cULL, 0xa8c5f5cf38fb4e8eULL, 1176u},
    {"fused c1x8 slot0 ctx1536", true, 0x84c5d49f0596a3c4ULL, 0xa69c104e0c0cc7aeULL, 1172u},
    {"fused c1x8 slot3 ctx1536", true, 0x6f065292f7f5c68aULL, 0xa69c104e0c0cc7aeULL, 1172u},
    {"plain c1 ctx40000", true, 0x412e42f26820d07fULL, 0xf5dbc5d6eaa30584ULL, 914u},
    {"plain c2 ctx40000", true, 0x60ee0d91f951eff2ULL, 0xbefb049fc627b339ULL, 1176u},
    {"plain c3 ctx40000", true, 0x4c4813c3a90f6f73ULL, 0x6219f70bef07b60bULL, 1176u},
    {"plain c4 ctx40000", true, 0xe16a4bbc4f8d3384ULL, 0x6219f70bef07b60bULL, 1176u},
    {"plain c5 ctx40000", true, 0xbcdaab1fb8d92298ULL, 0x8792c705c221b75dULL, 1176u},
    {"plain c6 ctx40000", true, 0xc3d22dfb4d06a8c6ULL, 0x3511e6b287d559afULL, 1176u},
    {"plain c7 ctx40000", true, 0x5be69a3954f0a3d3ULL, 0x5f0c5321f9954190ULL, 1176u},
    {"plain c8 ctx40000", true, 0xddb120afa59dce88ULL, 0x5f0c5321f9954190ULL, 1176u},
    {"verify c1x4 ctx40000", true, 0xbc84e5c967056f2cULL, 0xb2eeb9a09fb76e4bULL, 1176u},
    {"verify c2x4 ctx40000", true, 0xffc44c75ab69b75bULL, 0xc0fd70d37c56caa4ULL, 1176u},
    {"verify c3x4 ctx40000", true, 0x53de9d9ce230567fULL, 0x5489b40ce7058f44ULL, 1166u},
    {"verify c3x2 ctx40000", true, 0x4ec54d8c8281eba4ULL, 0x8c56fc7d408249a7ULL, 1176u},
    {"verify c4x2 ctx40000", true, 0xf98f325da072cfd3ULL, 0xc0fd70d37c56caa4ULL, 1176u},
    {"verify c5x2 ctx40000", false, 0x0000000000000000ULL, 0x0000000000000000ULL, 0u},
    {"verify c6x2 ctx40000", true, 0x6578e098f3824124ULL, 0x5489b40ce7058f44ULL, 1166u},
    {"verify c7x2 ctx40000", false, 0x0000000000000000ULL, 0x0000000000000000ULL, 0u},
    {"verify c8x2 ctx40000", true, 0xddb7a8a71c305c23ULL, 0x693b4053a8a760aaULL, 1166u},
    {"verify c5x4 ctx40000", true, 0x8d7d3bbd6594e73aULL, 0xa4536c61d7984ba2ULL, 1206u},
    {"verify c6x4 ctx40000", true, 0xe1e4f786dd93f2caULL, 0xeb64fb7b35102448ULL, 1206u},
    {"verify c7x4 ctx40000", true, 0x3e279624c3dfb5c1ULL, 0xa8c5f5cf38fb4e8eULL, 1206u},
    {"fused c1x8 slot0 ctx40000", true, 0xc24eaab757d7492bULL, 0xa69c104e0c0cc7aeULL, 1202u},
    {"fused c1x8 slot3 ctx40000", true, 0x5711d00a14c12cd4ULL, 0xa69c104e0c0cc7aeULL, 1202u},
    {"plain c1 ctx65000", true, 0x412e42f26820d07fULL, 0xf5dbc5d6eaa30584ULL, 914u},
    {"plain c2 ctx65000", true, 0x60ee0d91f951eff2ULL, 0xbefb049fc627b339ULL, 1176u},
    {"plain c3 ctx65000", true, 0x4c4813c3a90f6f73ULL, 0x6219f70bef07b60bULL, 1176u},
    {"plain c4 ctx65000", true, 0xe16a4bbc4f8d3384ULL, 0x6219f70bef07b60bULL, 1176u},
    {"plain c5 ctx65000", true, 0xbcdaab1fb8d92298ULL, 0x8792c705c221b75dULL, 1176u},
    {"plain c6 ctx65000", true, 0xc3d22dfb4d06a8c6ULL, 0x3511e6b287d559afULL, 1176u},
    {"plain c7 ctx65000", true, 0x5be69a3954f0a3d3ULL, 0x5f0c5321f9954190ULL, 1176u},
    {"plain c8 ctx65000", true, 0xddb120afa59dce88ULL, 0x5f0c5321f9954190ULL, 1176u},
    {"verify c1x4 ctx65000", true, 0xbc84e5c967056f2cULL, 0xb2eeb9a09fb76e4bULL, 1176u},
    {"verify c2x4 ctx65000", true, 0xffc44c75ab69b75bULL, 0xc0fd70d37c56caa4ULL, 1176u},
    {"verify c3x4 ctx65000", true, 0x53de9d9ce230567fULL, 0x5489b40ce7058f44ULL, 1166u},
    {"verify c3x2 ctx65000", true, 0x4ec54d8c8281eba4ULL, 0x8c56fc7d408249a7ULL, 1176u},
    {"verify c4x2 ctx65000", true, 0xf98f325da072cfd3ULL, 0xc0fd70d37c56caa4ULL, 1176u},
    {"verify c5x2 ctx65000", false, 0x0000000000000000ULL, 0x0000000000000000ULL, 0u},
    {"verify c6x2 ctx65000", true, 0x6578e098f3824124ULL, 0x5489b40ce7058f44ULL, 1166u},
    {"verify c7x2 ctx65000", false, 0x0000000000000000ULL, 0x0000000000000000ULL, 0u},
    {"verify c8x2 ctx65000", true, 0xddb7a8a71c305c23ULL, 0x693b4053a8a760aaULL, 1166u},
    {"verify c5x4 ctx65000", true, 0x8d7d3bbd6594e73aULL, 0xa4536c61d7984ba2ULL, 1206u},
    {"verify c6x4 ctx65000", true, 0xe1e4f786dd93f2caULL, 0xeb64fb7b35102448ULL, 1206u},
    {"verify c7x4 ctx65000", true, 0x3e279624c3dfb5c1ULL, 0xa8c5f5cf38fb4e8eULL, 1206u},
    {"fused c1x8 slot0 ctx65000", true, 0xc24eaab757d7492bULL, 0xa69c104e0c0cc7aeULL, 1202u},
    {"fused c1x8 slot3 ctx65000", true, 0x5711d00a14c12cd4ULL, 0xa69c104e0c0cc7aeULL, 1202u},
    // END REFERENCE
};

void print_table(const std::vector<std::pair<std::string, ChainHash>>& got) {
    for (const auto& [name, h] : got) {
        std::printf("{\"%s\", %s, 0x%016" PRIx64 "ULL, 0x%016" PRIx64 "ULL, %uu},\n", name.c_str(),
                    h.built ? "true" : "false", h.tpc, h.mme, h.op_count);
    }
}

void test_chain_hashes_equal_reference(bool print) {
    const SyntheticFusedSpecFixture fx(false);
    std::vector<std::pair<std::string, ChainHash>> got;
    for (const auto& c : hash_cases(fx)) got.emplace_back(c.name, run_case(fx, c));
    if (print) print_table(got);

    std::map<std::string, RefRow> ref;
    for (const RefRow& r : kReference) {
        if (r.name != nullptr && r.name[0] != '\0') ref.emplace(r.name, r);
    }
    CHECK(ref.size() == got.size(), "reference table must name every case (record it with --print on q5a)");
    size_t built = 0u;
    for (const auto& [name, h] : got) {
        const auto it = ref.find(name);
        CHECK(it != ref.end(), ("case missing from the reference: " + name).c_str());
        const RefRow& r = it->second;
        CHECK(r.built == h.built, ("built or refused differs: " + name).c_str());
        CHECK(r.tpc == h.tpc && r.mme == h.mme && r.op_count == h.op_count, ("chain bytes differ: " + name).c_str());
        built += h.built ? 1u : 0u;
    }
    CHECK(built * 2u >= got.size(), "at least half the cases must build a chain, or the matrix tests nothing");
}

}  // namespace

int main(int argc, char** argv) {
    const bool print = argc > 1 && std::strcmp(argv[1], "--print") == 0;
    test_chain_hashes_equal_reference(print);
    std::printf("\n%d passed, %d failed\n", g_passed + (g_failed == 0 ? 1 : 0), g_failed);
    return g_failed == 0 ? 0 : 1;
}
