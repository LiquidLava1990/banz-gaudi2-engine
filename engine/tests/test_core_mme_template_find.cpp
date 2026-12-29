// Host test of the core MME template lookup rule (banz/core/mme_template_find.hpp), lane q4boot 12-24.
// Part 1, model free: cache order, exact key, the switch, a refusal names its reason.
// Part 2, the 4 card Qwen4 pack (qwen4_tp4_g2fp8_nfast/mme_tp4.bzf1, listed 12-24 with q4boot/tools/bzf1_shapes.py):
// every row count a step can have (prompt tails 1 to 2,048; decode 1 to 32 chats; verify blocks 1 to 8 rows for
// 1 to 32 chats) goes through the runner's own bucket rule (pick_qwen4_cached_m_bucket probing K=2048 N=256) and then
// needs a template for EVERY shape of the pack at that bucket. Before the build on miss, M=7 (and 14, 21, 28, 42, 56)
// had none for K=8192 N=256: card session kq1b failed every 4 chat step on "Missing MME template M=28 K=8192 N=256".
#include <array>
#include <cstdint>
#include <cstdio>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "banz/core/mme_template_find.hpp"
#include "banz_qwen4_p3_helpers.hpp"

namespace {
int g_failed = 0;
int g_checks = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (ok) return;
    ++g_failed;
    if (g_failed <= 20) std::printf("FAIL %s\n", what.c_str());
}

ge::MmeShapeKey key_of(uint32_t m, uint32_t k, uint32_t n, uint8_t dt) {
    return ge::MmeShapeKey{m, k, n, static_cast<ge::MmeDType>(dt), 0u, 1u, ge::MmeDType::BF16, 1u};
}

void put(ge::MmeDescriptorCache& c, const ge::MmeShapeKey& key, uint32_t mark) {
    ge::MmeDescriptorTemplate t{};
    t.key          = key;
    t.a_addr_lo_idx = static_cast<uint16_t>(mark);  // tells caches apart
    c.insert(t);
}

void part1_rule() {
    ge::MmeDescriptorCache first;
    ge::MmeDescriptorCache second;
    const ge::MmeShapeKey  a = key_of(8u, 2048u, 256u, 0u);
    const ge::MmeShapeKey  b = key_of(16u, 2048u, 256u, 0u);
    put(first, a, 1u);
    put(second, a, 2u);
    put(second, b, 3u);
    namespace mme = banz::core::mme;
    const mme::Found fa = mme::find_template({nullptr, &first, &second}, a, false);
    check(fa.source == mme::Source::kCache && fa.cache_index == 1u && fa.tmpl && fa.tmpl->a_addr_lo_idx == 1u,
          "first cache that holds the key wins, nullptr skipped");
    const mme::Found fb = mme::find_template({&first, &second}, b, false);
    check(fb.source == mme::Source::kCache && fb.cache_index == 1u && fb.tmpl && fb.tmpl->a_addr_lo_idx == 3u,
          "a later cache is read when the first lacks the key");
    const ge::MmeShapeKey miss = key_of(28u, 8192u, 256u, 0u);
    const mme::Found      off  = mme::find_template({&first, &second}, miss, false);
    check(off.source == mme::Source::kMissing && !off.tmpl && off.why.find("M=28 K=8192 N=256") != std::string::npos &&
              off.why.find("BANZ_CORE_MME_BUILD_ON_MISS") != std::string::npos,
          "switch off: a miss is a refusal naming the shape and the switch (" + off.why + ")");
    const mme::Found on = mme::find_template({&first, &second}, miss, true);
    check(on.source == mme::Source::kBuilt && on.tmpl && on.tmpl->key == miss && !on.tmpl->descs.empty(),
          "switch on: a miss is built natively for exactly that key (" + on.why + ")");
    check(mme::parse_build_switch(nullptr) && mme::parse_build_switch("") && mme::parse_build_switch("1") &&
              mme::parse_build_switch("on") && !mme::parse_build_switch("0") && !mme::parse_build_switch("off"),
          "switch parse: on unless 0 or off");
}

// (K, N, dtype) of every tb=1 shape in mme_tp4.bzf1, and whether the pack also holds the DFlash2 rows 7, 14, 21, 28,
// 42 and 56 for it.
struct PackShape {
    uint32_t k;
    uint32_t n;
    uint8_t  dt;
    bool     block_rows;
};
constexpr std::array<PackShape, 43> kPack{{
    {128, 2048, 0, false},   {128, 2048, 1, false},   {256, 8192, 0, false},   {256, 8192, 1, false},
    {1024, 2048, 0, false},  {1024, 2048, 1, false},  {2048, 1, 0, false},     {2048, 8, 0, false},
    {2048, 16, 0, false},    {2048, 128, 0, false},   {2048, 128, 1, false},   {2048, 256, 0, true},
    {2048, 256, 1, false},   {2048, 256, 4, false},   {2048, 512, 0, false},   {2048, 512, 1, false},
    {2048, 640, 0, false},   {2048, 640, 1, false},   {2048, 1024, 0, false},  {2048, 1024, 1, false},
    {2048, 2048, 0, false},  {2048, 2048, 1, false},  {2048, 2560, 0, false},  {2048, 2560, 1, false},
    {2048, 3072, 0, false},  {2048, 3072, 1, false},  {2048, 4096, 0, true},   {2048, 4096, 1, true},
    {2048, 6144, 0, false},  {2048, 8192, 0, true},   {2048, 8192, 1, true},   {2048, 12288, 0, false},
    {2048, 16384, 0, true},  {2048, 16384, 1, true},  {2048, 32768, 0, true},  {2048, 32768, 1, true},
    {2048, 62080, 0, true},  {2048, 62080, 1, true},  {6144, 2048, 0, false},  {8192, 4, 0, false},
    {8192, 256, 0, false},   {8192, 256, 1, false},   {10240, 2048, 0, false},
}};
constexpr std::array<uint32_t, 20> kPackRows{1, 2, 3, 4, 6, 8, 9, 10, 12, 16, 24, 32, 48, 64, 128, 256, 512, 1024,
                                             1536, 2048};
constexpr std::array<uint32_t, 6> kBlockRows{7, 14, 21, 28, 42, 56};

ge::MmeDescriptorCache pack_cache() {
    ge::MmeDescriptorCache c;
    for (const PackShape& s : kPack) {
        for (uint32_t m : kPackRows) put(c, key_of(m, s.k, s.n, s.dt), 0u);
        if (!s.block_rows) continue;
        for (uint32_t m : kBlockRows) put(c, key_of(m, s.k, s.n, s.dt), 0u);
    }
    return c;
}

// Every shape of the pack at the bucket the runner picks for `rows`; each bucket is proven once.
void rows_find_all(const ge::MmeDescriptorCache& cache, uint32_t rows, const char* what, std::set<uint32_t>& proven,
                   int& built) {
    const uint32_t m = banz_qwen4_p3::pick_qwen4_cached_m_bucket(rows, cache, 2048u, 256u);
    check(m >= rows, std::string(what) + " rows " + std::to_string(rows) + ": bucket " + std::to_string(m));
    if (m < rows || !proven.insert(m).second) return;
    namespace mme = banz::core::mme;
    for (const PackShape& s : kPack) {
        const ge::MmeShapeKey key = key_of(m, s.k, s.n, s.dt);
        const mme::Found      f   = mme::find_template({&cache}, key, mme::build_on_miss_from_env());
        built += f.source == mme::Source::kBuilt ? 1 : 0;
        check(f.tmpl.has_value() && f.tmpl->key == key,
              std::string(what) + " rows " + std::to_string(rows) + " -> " + mme::shape_text(key) + ": " + f.why);
    }
}

void part2_every_row_count() {
    const ge::MmeDescriptorCache cache = pack_cache();
    std::set<uint32_t>           proven;
    int                          built = 0;
    for (uint32_t t = 1u; t <= 2048u; ++t) rows_find_all(cache, t, "prompt tail", proven, built);
    for (uint32_t b = 1u; b <= 32u; ++b) rows_find_all(cache, b, "decode chats", proven, built);
    for (uint32_t blk = 1u; blk <= 8u; ++blk) {
        for (uint32_t b = 1u; b <= 32u; ++b) rows_find_all(cache, b * blk, "verify block", proven, built);
    }
    std::printf("buckets proven %zu, templates built %d\n", proven.size(), built);
}

// The build the step chains wrote by hand before build_into, word for word.
bool old_build(const ge::MmeShapeKey& key, ge::MmeMemorySpace a, ge::MmeMemorySpace b, ge::MmeMemorySpace c,
               ge::MmeDescriptorTemplate& dst) {
    ge::NativeMmeOptions opts{};
    opts.mem_a = a;
    opts.mem_b = b;
    opts.mem_c = c;
    if (key.dtype == ge::MmeDType::FP8_143) {
        opts.fp8_bias_a = 7u;
        opts.fp8_bias_b = 7u;
    }
    auto res = ge::compile_gaudi2_mme_descriptor(key, opts);
    if (!res.ok || res.tmpl.descs.empty() || !ge::validate_gaudi2_mme_desc(res.tmpl, nullptr, false)) return false;
    dst = std::move(res.tmpl);
    return true;
}

ge::MmeShapeKey old_shape(uint32_t m, uint32_t k, uint32_t n, uint32_t batch, ge::MmeDType in, ge::MmeDType out,
                          uint8_t tb) {
    ge::MmeShapeKey key{};
    key.m = m; key.k = k; key.n = n; key.batch = batch;
    key.dtype = in; key.out_dtype = out;
    key.trans_a = 0u; key.trans_b = tb;
    return key;
}

// The shapes and memories a step's own chains build: bit for bit the hand written build, refusals the same.
void part3_step_shapes() {
    namespace mme = banz::core::mme;
    using ge::MmeDType;
    const auto kH = ge::MmeMemorySpace::HBM, kS = ge::MmeMemorySpace::SRAM;
    int        made = 0;
    const auto same = [&](const ge::MmeShapeKey& was, const ge::MmeShapeKey& now) {
        check(was == now, "shape " + mme::shape_text(was));
        for (const auto& [a, b, c] : {std::array{kS, kS, kS}, std::array{kS, kH, kS}, std::array{kH, kH, kS}, std::array{kS, kH, kH}, std::array{kH, kH, kH}}) {
            ge::MmeDescriptorTemplate x{}, y{};
            const bool ox = old_build(was, a, b, c, x), oy = mme::build_into(y, now, a, b, c, nullptr);
            made += ox ? 1 : 0;
            check(ox == oy && x == y, "template " + mme::shape_text(was));
        }
    };
    for (const uint32_t m : {1u, 5u, 8u, 24u, 32u, 128u}) {
        for (const auto& [k, n] : {std::pair{5120u, 2304u}, std::pair{1152u, 5120u}, std::pair{1280u, 8192u}, std::pair{2048u, 5120u}}) {
            same(old_shape(m, k, n, 1u, MmeDType::FP8_143, MmeDType::BF16, 1u), mme::fp8_shape(m, k, n));
            same(old_shape(m, k, n, 1u, MmeDType::BF16, MmeDType::FP32, 1u), mme::bf16_shape(m, k, n, MmeDType::FP32));
        }
        same(old_shape(16u, 512u, 256u, m, MmeDType::BF16, MmeDType::BF16, 1u), mme::bf16_shape(16u, 512u, 256u, MmeDType::BF16, m));
        same(old_shape(16u, 256u, 512u, m, MmeDType::BF16, MmeDType::FP32, 0u), mme::bf16_shape(16u, 256u, 512u, MmeDType::FP32, m, 0u));
    }
    ge::MmeDescriptorTemplate kept{};
    std::string               why;
    check(!mme::build_into(kept, mme::fp8_shape(0u, 0u, 0u), kS, kS, kS, &why) && kept == ge::MmeDescriptorTemplate{} && !why.empty(),
          "a refusal leaves the target and says why");
    ge::MmeDescriptorTemplate one{}, two{}, three{}, lone{}, ltwo{};
    const auto                want = mme::fp8_shape(8u, 5120u, 2304u), other = mme::bf16_shape(24u, 5120u, 384u, MmeDType::FP32);
    check(mme::build_all({{want, kS, kS, kS, &one}, {other, kS, kH, kS, &two}}, &why), "several at once are built: " + why);
    check(mme::build_into(lone, want, kS, kS, kS, nullptr) && mme::build_into(ltwo, other, kS, kH, kS, nullptr), "and each alone");
    check(one == lone && two == ltwo && !(one == two), "each as it is alone, in its own place");
    one = two = three = {}, why.clear();
    check(!mme::build_all({{want, kS, kS, kS, &one}, {mme::fp8_shape(0u, 0u, 0u), kS, kS, kS, &two}, {want, kS, kS, kS, &three}}, &why) &&
              !why.empty() && !one.descs.empty() && three.descs.empty(), "the first refusal ends the list");
    check(made > 200, "step templates built: " + std::to_string(made));
}
}  // namespace

int main() {
    part1_rule();
    part3_step_shapes();
    part2_every_row_count();
    std::printf("%s: %d checks, %d failed\n", g_failed == 0 ? "PASS" : "FAIL", g_checks, g_failed);
    return g_failed == 0 ? 0 : 1;
}
