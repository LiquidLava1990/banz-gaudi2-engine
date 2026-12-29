// SPDX-License-Identifier: Apache-2.0
// Offline CPU + SRAM + Real Gaudi 2 MME + Chain ECB + FP8-vs-BF16 Accuracy Verification
// for DeepSeek V4.1 FP8 FlashAttention (`bq=128`, Dual-Bank `O[0..1]`, Col-Scaled `FP8_PV`).

#include "banz/chained_step_ecb.hpp"
#include "banz/native_mme_desc.hpp"
#include "banz/tpc_elf.hpp"
#include "banz/core/attention/mme_attn.hpp"
#include "banz/core/attention/mme_attn_shape.hpp"
#include "banz/core/chain/bank_order.hpp"
#include "banz/layer_graph.hpp"
#include "chain_reuse_check.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

namespace dsv = banz::core::attention;

int g_pass = 0;
int g_fail = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, line, expr);
    }
}

#define CHECK(c) check_impl((c), #c, __LINE__)

constexpr uint64_t kSramBase = 0x1000FFFFFD000000ULL;
constexpr uint64_t kHbmBase  = 0x1001000040000000ULL;
constexpr uint64_t kMiB      = 1ULL << 20u;
constexpr uint64_t kG2Cap47  = 47ULL * kMiB;

// ---- Exact IEEE-754 BF16 and Gaudi 2 FP8_143 (bias=7, max=240.0) helpers ----

float round_to_bf16(float x) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &x, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u) return x;
    const uint32_t lsb = (u >> 16u) & 1u;
    u += 0x7FFFu + lsb;
    u &= 0xFFFF0000u;
    float out = 0.0f;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

// Single-rounded FP32 -> RTO BF16 -> RHNE FP8_143 (bias=7, clip to [-240, 240]), matching TPC hardware.
float quant_dequant_fp8_143_val(float scaled_val) noexcept {
    float c = std::clamp(scaled_val, -240.0f, 240.0f);
    // Round-to-odd BF16 step (prevents double rounding).
    uint32_t u = 0u;
    std::memcpy(&u, &c, sizeof(u));
    if ((u & 0xFFFFu) != 0u) u |= 0x00010000u;
    u &= 0xFFFF0000u;
    float rto = 0.0f;
    std::memcpy(&rto, &u, sizeof(rto));

    const float sign = (rto < 0.0f) ? -1.0f : 1.0f;
    const float a    = std::fabs(rto);
    if (a == 0.0f) return 0.0f;
    // Subnormal range: < 2^-6 = 0.015625, step = 2^-9.
    constexpr float kMinNorm = 1.0f / 64.0f;
    constexpr float kSubStep = 1.0f / 512.0f;
    if (a < kMinNorm) {
        const float q = std::nearbyint(a / kSubStep) * kSubStep;
        return sign * std::min(q, kMinNorm);
    }
    int exp2 = 0;
    const float m = std::frexp(a, &exp2); // a = m * 2^exp2, m in [0.5, 1.0)
    // Represent as (1 + frac) * 2^(exp2 - 1), quantize frac to 3 bits (step 1/8) with RHNE.
    const float mant = m * 2.0f; // in [1.0, 2.0)
    const float qm   = std::nearbyint(mant * 8.0f) * 0.125f;
    float val        = std::ldexp(qm, exp2 - 1);
    if (val > 240.0f) val = 240.0f;
    return sign * val;
}

double cosine_similarity(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0u; i < a.size(); ++i) {
        dot += double(a[i]) * double(b[i]);
        na  += double(a[i]) * double(a[i]);
        nb  += double(b[i]) * double(b[i]);
    }
    if (na <= 0.0 || nb <= 0.0) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

bool verify_sram_plan(const dsv::MmeAttnFp8SramPlan& sp, uint64_t cap_bytes, const char* label) {
    if (!sp.ready) return false;
    if (sp.o_banks != 2u) return false;
    if (sp.o_va[0] == 0ULL || sp.o_va[1] == 0ULL || sp.o_va[0] == sp.o_va[1]) return false;
    if (sp.total_bytes == 0ULL || sp.total_bytes > cap_bytes || sp.total_bytes > kG2Cap47) return false;

    const auto regs = sp.regions();
    if (regs.empty()) return false;
    std::vector<std::pair<uint64_t, uint64_t>> spans;
    spans.reserve(regs.size());
    uint64_t sum_bytes = 0ULL;
    for (const auto& r : regs) {
        if ((r.addr & 255ULL) != 0ULL) return false;
        if ((r.bytes & 255ULL) != 0ULL) return false;
        if (r.addr < sp.base || (r.addr + r.bytes) > (sp.base + cap_bytes)) return false;
        spans.emplace_back(r.addr, r.addr + r.bytes);
        sum_bytes += r.bytes;
    }
    if (sum_bytes != sp.total_bytes) return false;
    std::sort(spans.begin(), spans.end());
    for (size_t i = 1u; i < spans.size(); ++i) {
        if (spans[i].first < spans[i - 1u].second) return false;
    }
    std::printf("  %-36s bq=%3u M=%4u ks=%u q=%u o=%u colsc=%d  %6.3f MiB (%8llu B) [OK <= %.0f MiB]\n",
                label, sp.bq, sp.m_tile, sp.ks_banks, sp.q_banks, sp.o_banks, sp.col_scaled ? 1 : 0,
                double(sp.total_bytes) / double(kMiB),
                static_cast<unsigned long long>(sp.total_bytes),
                double(cap_bytes) / double(kMiB));
    return true;
}

// The attention shape of one of our model configs, as the session reads it (models/<config>, tp cards).
banz::core::MmeAttnShape shape_of(const char* config, uint32_t tp) {
    ge::ModelGraphSpec spec{};
    std::string        err;
    if (!ge::ModelGraphSpec::load_file(std::string(BANZ_SOURCE_DIR) + "/models/" + config, spec, &err)) {
        std::fprintf(stderr, "[FAIL] models/%s: %s\n", config, err.c_str());
        return {};
    }
    return banz::core::mme_attn_shape_from_spec(spec.attention, tp, dsv::kMmeAttnBk);
}

// The live prompt attention shape: 64 heads over 4 cards, one 512 wide latent row is K and V.
banz::core::MmeAttnShape live_shape() { return shape_of("deepseek_v4_1_flash_1214.json", 4u); }

bool has_region(const dsv::MmeAttnFp8SramPlan& sp, const char* name) {
    const auto regs = sp.regions();
    return std::any_of(regs.begin(), regs.end(), [name](const dsv::MmeAttnFp8SramRegion& r) {
        return std::strcmp(r.name, name) == 0;
    });
}

// One planner case and its byte totals for a shared K and V shape (16 heads, 512) and a separate one (8 heads, 256).
struct PlanCase {
    const char* label;
    uint64_t    sram;
    uint32_t    bq;
    bool        fp8_pv;
    bool        col_scale;
    uint64_t    cap;
    uint64_t    shared_total;
    uint64_t    separate_total;
};

constexpr PlanCase kPlanCases[] = {
    {"bq=64  Stage1", 47ULL * kMiB, 64u, false, false, 46ULL * kMiB, 29425664ULL, 14325760ULL},
    {"bq=64  Stage2 col", 47ULL * kMiB, 64u, true, true, 46ULL * kMiB, 25757184ULL, 10919424ULL},
    {"bq=128 Stage1", 47ULL * kMiB, 128u, false, false, 46ULL * kMiB, 43098112ULL, 24440832ULL},
    {"bq=128 Stage2 col", 47ULL * kMiB, 128u, true, true, 46ULL * kMiB, 47298048ULL, 19985920ULL},
    {"bq=128 Stage2 col 44", 44ULL * kMiB, 128u, true, true, 44ULL * kMiB, 37856256ULL, 19985920ULL},
    {"bq=128 Stage2 legacy", 47ULL * kMiB, 128u, true, false, 46ULL * kMiB, 45723648ULL, 19996672ULL},
};

void test_plan_case(const PlanCase& c, const banz::core::MmeAttnShape& shared, const banz::core::MmeAttnShape& sep) {
    const auto ps = dsv::MmeAttnFp8SramPlan::build(shared, kSramBase, c.sram, c.bq, c.fp8_pv, c.col_scale, true, c.cap);
    CHECK(verify_sram_plan(ps, c.cap, c.label));
    CHECK(ps.total_bytes == c.shared_total);
    CHECK(!has_region(ps, "V_bf16") && !has_region(ps, "v_scale"));
    const auto pq = dsv::MmeAttnFp8SramPlan::build(sep, kSramBase, c.sram, c.bq, c.fp8_pv, c.col_scale, true, c.cap);
    CHECK(verify_sram_plan(pq, c.cap, c.label));
    CHECK(pq.total_bytes == c.separate_total);
    CHECK(pq.m_tile == c.bq * sep.heads && pq.ks_banks == 3u);
    CHECK(has_region(pq, c.fp8_pv ? "V_f8" : "V_bf16"));
    CHECK(has_region(pq, "v_scale") == (c.fp8_pv && !c.col_scale));
}

// The planner takes every model number from the shape: the live shape keeps today's bytes, a second model's real
// shape (separate K and V, head size 256) gets its own value tiles.
void test_shapes_from_configs() {
    std::printf("=== [0/5] Attention shape from our model configs ===\n");
    const banz::core::MmeAttnShape ds  = live_shape();
    const banz::core::MmeAttnShape glm = shape_of("glm53_flash.json", 4u);
    const banz::core::MmeAttnShape q4  = shape_of("qwen4_35b_a3b.json", 1u);
    CHECK((ds == banz::core::MmeAttnShape{16u, 512u, 1024u, true}));
    CHECK(glm == ds);
    CHECK((q4 == banz::core::MmeAttnShape{8u, 256u, 1024u, false}));
    CHECK(shape_of("qwen4_35b_a3b.json", 4u).heads == 4u);
    CHECK(!banz::core::MmeAttnShape{}.valid());
    CHECK(!dsv::MmeAttnFp8SramPlan::build(banz::core::MmeAttnShape{}, kSramBase, 47ULL * kMiB, 64u, false, false, true)
               .ready);
    for (const PlanCase& c : kPlanCases) test_plan_case(c, ds, q4);
    dsv::MmeAttnCache separate{};
    separate.shape = q4;
    std::string err;
    CHECK(!separate.shape_supported(&err) && err.find("separate K and V") != std::string::npos);
}

void test_sram_layouts() {
    std::printf("=== [1/5] FP8 MME Attention SRAM Layout & Dual-Bank O[0..1] Audit ===\n");
    const uint64_t g2_sram = 47ULL * kMiB;
    const auto     shape   = live_shape();

    const auto p64_s1 = dsv::MmeAttnFp8SramPlan::build(shape, kSramBase, g2_sram, 64u, false, false, true);
    CHECK(verify_sram_plan(p64_s1, dsv::kMmeAttnFp8MaxSramBytes, "bq=64  Stage1 (FP8_QK + BF16_PV)"));
    CHECK(p64_s1.ks_banks == 3u && p64_s1.q_banks == 3u && p64_s1.o_banks == 2u);

    const auto p64_s2 = dsv::MmeAttnFp8SramPlan::build(shape, kSramBase, g2_sram, 64u, true, true, true);
    CHECK(verify_sram_plan(p64_s2, dsv::kMmeAttnFp8MaxSramBytes, "bq=64  Stage2 (ColScaled FP8_PV)"));
    CHECK(p64_s2.ks_banks == 3u && p64_s2.q_banks == 3u && p64_s2.o_banks == 2u && p64_s2.col_scaled);

    const auto p128_s1 = dsv::MmeAttnFp8SramPlan::build(shape, kSramBase, g2_sram, 128u, false, false, true);
    CHECK(verify_sram_plan(p128_s1, dsv::kMmeAttnFp8MaxSramBytes, "bq=128 Stage1 (FP8_QK + BF16_PV)"));
    CHECK(p128_s1.ks_banks == 2u && p128_s1.q_banks == 2u && p128_s1.o_banks == 2u);
    CHECK(p128_s1.total_bytes < 42ULL * kMiB);

    const auto p128_s2 = dsv::MmeAttnFp8SramPlan::build(shape, kSramBase, g2_sram, 128u, true, true, true);
    CHECK(verify_sram_plan(p128_s2, dsv::kMmeAttnFp8MaxSramBytes, "bq=128 Stage2 (ColScaled 3-KS)"));
    CHECK(p128_s2.ks_banks == 3u && p128_s2.q_banks == 2u && p128_s2.o_banks == 2u && p128_s2.col_scaled);
    CHECK(p128_s2.total_bytes <= dsv::kMmeAttnFp8MaxSramBytes);

    const auto p128_s2_44 =
        dsv::MmeAttnFp8SramPlan::build(shape, kSramBase, 44ULL * kMiB, 128u, true, true, true, 44ULL * kMiB);
    CHECK(verify_sram_plan(p128_s2_44, 44ULL * kMiB, "bq=128 Stage2 (44MiB 2-KS fallback)"));
    CHECK(p128_s2_44.ks_banks == 2u && p128_s2_44.q_banks == 2u && p128_s2_44.o_banks == 2u && p128_s2_44.col_scaled);

    const auto p128_leg = dsv::MmeAttnFp8SramPlan::build(shape, kSramBase, g2_sram, 128u, true, false, true);
    CHECK(verify_sram_plan(p128_leg, dsv::kMmeAttnFp8MaxSramBytes, "bq=128 Stage2 (Legacy 3-KS)"));
    CHECK(p128_leg.ks_banks == 3u && p128_leg.q_banks == 2u && p128_leg.o_banks == 2u && !p128_leg.col_scaled);
}

bool compile_and_validate_f8(const ge::MmeShapeKey& key, ge::MmeDescriptorTemplate& dst) {
    ge::NativeMmeOptions opts{};
    opts.mem_a        = ge::MmeMemorySpace::SRAM;
    opts.mem_b        = ge::MmeMemorySpace::SRAM;
    opts.mem_c        = ge::MmeMemorySpace::SRAM;
    opts.fp8_bias_a   = 7u;
    opts.fp8_bias_b   = 7u;
    opts.fp8_bias_out = 0u;
    auto res = ge::compile_gaudi2_mme_descriptor(key, opts);
    if (!res.ok || res.tmpl.descs.empty()) return false;
    std::string verr;
    if (!ge::validate_gaudi2_mme_desc(res.tmpl, &verr, false)) return false;
    dst = std::move(res.tmpl);
    return true;
}

// The MME templates of one query chunk size (all 6 key tile tiers: BF16 PV, FP8 QK and PV) at the shape's heads.
void fill_plan_index(dsv::MmeAttnPlanIndex& pi, uint32_t bq, const banz::core::MmeAttnShape& sh) {
    pi.bq     = bq;
    pi.m_tile = bq * sh.heads;
    const uint32_t m_t = pi.m_tile;
    for (uint32_t ti = 0u; ti < dsv::kMmeAttnNumBkTiers; ++ti) {
        const uint32_t bk = dsv::kMmeAttnBkTiers[ti];
        // BF16 PV (needed for Stage 1 FP8_QK + BF16_PV).
        auto pv_bf = ge::synthesize_gaudi2_mme_template(
            ge::MmeShapeKey{m_t, bk, sh.head_dim, ge::MmeDType::BF16, 0u, 0u, ge::MmeDType::FP32, 1u});
        CHECK(pv_bf.has_value());
        if (pv_bf.has_value()) {
            pi.tmpl_pv[ti] = std::move(*pv_bf);
            pi.fp_pv[ti]   = banz::mme_job_range(pi.tmpl_pv[ti]);
        }
        // FP8_143 QK^T -> FP32 and PV -> FP32.
        CHECK(compile_and_validate_f8(
            ge::MmeShapeKey{m_t, sh.head_dim, bk, ge::MmeDType::FP8_143, 0u, 1u, ge::MmeDType::FP32, 1u},
            pi.tmpl_qk_f8[ti]));
        pi.fp_qk_f8[ti] = banz::mme_job_range(pi.tmpl_qk_f8[ti]);
        CHECK(compile_and_validate_f8(
            ge::MmeShapeKey{m_t, bk, sh.head_dim, ge::MmeDType::FP8_143, 0u, 0u, ge::MmeDType::FP32, 1u},
            pi.tmpl_pv_f8[ti]));
        pi.fp_pv_f8[ti] = banz::mme_job_range(pi.tmpl_pv_f8[ti]);
    }
    pi.fp8_usable = pi.fp8_pv_usable = true;
}

// The sync objects and monitors of one card's chain, as the compile tests use them.
ge::ChainSyncConfig test_sync_cfg() {
    ge::ChainSyncConfig sync_cfg{};
    sync_cfg.sm_index         = 0u;
    sync_cfg.sm_base_addr     = 0x1000007FFC100000ULL;
    sync_cfg.num_tpc          = 24u;
    sync_cfg.num_mme          = 2u;
    sync_cfg.tpc_sink_sob_lbw = 0xFC100100u;
    for (uint32_t k = 0u; k < ge::ChainSyncConfig::kNumTpcSobs; ++k) sync_cfg.tpc_sobs[k] = static_cast<uint16_t>(100u + k);
    for (uint32_t k = 0u; k < ge::ChainSyncConfig::kNumMmeSobs; ++k) sync_cfg.mme_sobs[k] = static_cast<uint16_t>(140u + k);
    for (uint32_t i = 0u; i < 24u; ++i) sync_cfg.mon_tpc[i] = static_cast<uint16_t>(200u + i);
    for (uint32_t j = 0u; j < 2u; ++j)  sync_cfg.mon_mme[j] = static_cast<uint16_t>(230u + j);
    return sync_cfg;
}

// A cache with host kernel addresses and the four FP8 SRAM plans of `sh`, as ensure_resources leaves it.
void arm_cache(dsv::MmeAttnCache& cache, const banz::core::MmeAttnShape& sh) {
    cache.gather_va        = kHbmBase + 0x00100000ULL;
    cache.gather_hash      = 0x11111111ULL;
    cache.softmax_va       = kHbmBase + 0x00120000ULL;
    cache.softmax_hash     = 0x22222222ULL;
    cache.merge_va         = kHbmBase + 0x00140000ULL;
    cache.merge_hash       = 0x33333333ULL;
    cache.bf16_to_f8_va    = kHbmBase + 0x00160000ULL;
    cache.bf16_to_f8_hash  = 0x44444444ULL;
    cache.hbm_scr[0].dev_va = kHbmBase + 0x02000000ULL;
    cache.hbm_scr[1].dev_va = kHbmBase + 0x04000000ULL;
    cache.dummy_va          = kHbmBase + 0x06000000ULL;
    const uint64_t g2_sram = 47ULL * kMiB;
    cache.shape          = sh;
    cache.sram64_fp8_qk  = dsv::MmeAttnFp8SramPlan::build(sh, kSramBase, g2_sram, 64u, false, false, true);
    cache.sram64_fp8_pv  = dsv::MmeAttnFp8SramPlan::build(sh, kSramBase, g2_sram, 64u, true, true, true);
    cache.sram128_fp8_qk = dsv::MmeAttnFp8SramPlan::build(sh, kSramBase, g2_sram, 128u, false, false, true);
    cache.sram128_fp8_pv = dsv::MmeAttnFp8SramPlan::build(sh, kSramBase, g2_sram, 128u, true, true, true);
    cache.sram_fp8_ready = cache.fp8_pv_sram_ready = true;
    cache.sram128_fp8_ready = cache.sram128_fp8_pv_ready = true;
}

// One 2048 row layer whose Q, output and sink tensors carry the shape's heads and head size.
dsv::MmeAttnLayerPlan make_layer(const banz::core::MmeAttnShape& sh) {
    const uint32_t d = sh.head_dim, h = sh.heads;
    dsv::MmeAttnLayerPlan lp{};
    lp.layer_idx        = 0;
    lp.rows             = 2048u;
    lp.scale_log2e_bits = 0x3E4CCCCDu;
    lp.q_va             = kHbmBase + 0x10000000ULL;
    lp.k_cache_t             = ge::make_tpc_tensor_2d(kHbmBase + 0x20000000ULL, ge::kTpcDtBf16, d, 64u);
    lp.k_cache_t.dim_2_size  = 1u;
    lp.k_cache_t.dim_3_size  = 128u;
    lp.k_cache_t.dim_3_stride = d * 64u;
    lp.win_cache_t           = ge::make_tpc_tensor_2d(kHbmBase + 0x28000000ULL, ge::kTpcDtBf16, d, 640u);
    lp.win_cache_t.dim_2_size  = 1u;
    lp.win_cache_t.dim_3_size  = 16u;
    lp.win_cache_t.dim_3_stride = d * 640u;
    lp.out_t                 = ge::make_tpc_tensor_2d(kHbmBase + 0x30000000ULL, ge::kTpcDtBf16, d, h);
    lp.out_t.dim_2_size      = 2048u;
    lp.out_t.dim_2_stride    = d * h;
    lp.attn_sink_t           = ge::make_tpc_tensor_2d(kHbmBase + 0x38000000ULL, ge::kTpcDtFp32, h, 1u);
    return lp;
}

// Heads a chain passes to its kernels: softmax srf 6 and merge srf 4 of every such op (0 when there is none, ~0u when
// two ops disagree).
uint32_t kernel_heads(const dsv::MmeAttnCache& cache, const std::vector<ge::ChainOpSpec>& ops) {
    uint32_t heads = 0u;
    auto see = [&heads](uint32_t h) { heads = (heads == 0u || heads == h) ? h : ~0u; };
    for (const auto& op : ops) {
        if (op.engine_group != ge::kScalGroupTpc) continue;
        if (op.tpc.kernel_text_hbm_va == cache.softmax_va && op.tpc.srfs.size() >= 7u) see(op.tpc.srfs[6]);
        if (op.tpc.kernel_text_hbm_va == cache.merge_va && op.tpc.srfs.size() >= 5u && op.tpc.srfs[0] == 3u) {
            see(op.tpc.srfs[4]);
        }
    }
    return heads;
}

// TP8 (8 heads a card) runs the matrix attention too: the cache takes the shape, Q tensors of 8 heads pass the layer
// check, the MME templates and both chain forms build with 8 heads and compile.
void test_tp8_chains() {
    std::printf("=== [3b/5] TP8: the matrix attention chains at 8 heads a card ===\n");
    const banz::core::MmeAttnShape sh8 = shape_of("deepseek_v4_1_flash_1214.json", 8u);
    CHECK((sh8 == banz::core::MmeAttnShape{8u, 512u, 1024u, true}));
    dsv::MmeAttnCache cache{};
    arm_cache(cache, sh8);
    std::string err;
    CHECK(cache.shape_supported(&err));
    CHECK(cache.sram128_fp8_qk.ready && cache.sram128_fp8_qk.m_tile == 1024u && cache.sram64_fp8_pv.ready);
    CHECK(cache.q_matches_shape(ge::make_tpc_tensor_2d(kHbmBase, ge::kTpcDtBf16, 512u, 8u)));
    CHECK(!cache.q_matches_shape(ge::make_tpc_tensor_2d(kHbmBase, ge::kTpcDtBf16, 512u, 16u)));
    dsv::MmeAttnPlanIndex pi{};
    fill_plan_index(pi, 128u, sh8);
    const dsv::MmeAttnLayerPlan lp = make_layer(sh8);
    const std::array<dsv::MmeAttnCache::TileMeta, 4> tiles = {{
        {0u, 1u, 0u, 0u, 1024u}, {0u, 3u, 0u, 0u, 512u}, {1u, 1u, 0u, 0u, 1024u}, {1u, 3u, 0u, 0u, 768u}}};
    std::vector<ge::ChainOpSpec> ops;
    for (const bool col : {false, true}) {
        cache.build_tile_ops_fp8(pi, lp, 0u, 0u, 1024u, col, ops, 128u);
        CHECK(!ops.empty() && kernel_heads(cache, ops) == 8u);
        cache.build_pingpong_ops_fp8(pi, lp, tiles.data(), 4u, col, ops, 128u);
        CHECK(!ops.empty() && kernel_heads(cache, ops) == 8u);
    }
}

// BF16 QK templates of every key tile tier (the KS3 chain at bq 128 runs BF16 QK and PV).
void fill_bf16_qk(dsv::MmeAttnPlanIndex& pi, const banz::core::MmeAttnShape& sh) {
    for (uint32_t ti = 0u; ti < dsv::kMmeAttnNumBkTiers; ++ti) {
        auto qk = ge::synthesize_gaudi2_mme_template(ge::MmeShapeKey{
            pi.m_tile, sh.head_dim, dsv::kMmeAttnBkTiers[ti], ge::MmeDType::BF16, 0u, 1u, ge::MmeDType::FP32, 1u});
        CHECK(qk.has_value());
        if (!qk.has_value()) continue;
        pi.tmpl_qk[ti] = std::move(*qk);
        pi.fp_qk[ti]   = banz::mme_job_range(pi.tmpl_qk[ti]);
    }
}

uint64_t tensor_va(const std::vector<ge::BlockTpcTensor>& t, size_t i) {
    return i < t.size() ? ((uint64_t(t[i].base_addr_high) << 32u) | t[i].base_addr_low) : 0ULL;
}

// One op of the BF16 attention chain as the core order check sees it: its signal slot (matrix slots after the vector
// ones), its waits and the SRAM banks it reads and writes, by its kernel's tensor roles (gather writes the key bank;
// softmax reads S, writes P and the row sums; merge reads O and the row sums, updates the accumulators; a matrix job
// reads A and B, writes C).
banz::core::OrderedOp ordered_of(const dsv::MmeAttnCache& cache, const ge::ChainOpSpec& op) {
    banz::core::OrderedOp o{};
    const bool mme = op.engine_group == ge::kScalGroupMme;
    const int  base = mme ? static_cast<int>(ge::ChainSyncConfig::kNumTpcSobs) : 0;
    o.signal_slot = op.signal_after ? base + static_cast<int>(op.signal_sob_slot) : -1;
    o.wait_mask   = op.wait_sob_mask;
    auto use = [&o](uint64_t va, bool w) {
        if (va >= kSramBase && va < kSramBase + kG2Cap47) o.uses.push_back(banz::core::BankUse{va, w});
    };
    if (mme) {
        use(op.mme_addr_a, false);
        use(op.mme_addr_b, false);
        use(op.mme_addr_c, true);
        return o;
    }
    const auto&    t = op.tpc.tensors;
    const uint64_t k = op.tpc.kernel_text_hbm_va;
    if (k == cache.gather_va) use(tensor_va(t, 4u), true);
    if (k == cache.softmax_va) {
        use(tensor_va(t, 0u), false);
        use(tensor_va(t, 2u), true);
        use(tensor_va(t, 3u), true);
    }
    if (k == cache.merge_va) {
        use(tensor_va(t, 0u), false);
        use(tensor_va(t, 1u), false);
        use(tensor_va(t, 2u), true);
        use(tensor_va(t, 3u), true);
    }
    return o;
}

std::vector<banz::core::OrderedOp> ordered_chain(const dsv::MmeAttnCache& cache, const std::vector<ge::ChainOpSpec>& ops) {
    std::vector<banz::core::OrderedOp> out;
    for (const auto& op : ops) out.push_back(ordered_of(cache, op));
    return out;
}

// Per engine, the jobs in queue order (kernel or matrix output address): the switch may not reorder a queue.
std::vector<uint64_t> queue_of(const std::vector<ge::ChainOpSpec>& ops, uint32_t group) {
    std::vector<uint64_t> q;
    for (const auto& op : ops) {
        if (op.engine_group != group) continue;
        q.push_back(group == ge::kScalGroupMme ? op.mme_addr_c : op.tpc.kernel_text_hbm_va);
    }
    return q;
}

size_t count_gathers_waiting(const dsv::MmeAttnCache& cache, const std::vector<ge::ChainOpSpec>& ops, uint32_t mask) {
    return static_cast<size_t>(std::count_if(ops.begin(), ops.end(), [&](const ge::ChainOpSpec& op) {
        return op.engine_group == ge::kScalGroupTpc && op.tpc.kernel_text_hbm_va == cache.gather_va &&
               op.wait_sob_mask == mask;
    }));
}

// The KS3 bq 128 chain (one O bank, 3 key banks) with the key gather released by the matrix job
// (BANZ_CORE_ATTN_GATHER_EARLY): every bank's writers and readers ordered off and on; on, every gather after the
// first three waits the PV slot instead of the merge slot; both engine queues keep their order; a reader of a key bank
// added after its PV makes the check go red; both chains compile.
void test_ks3_gather_release() {
    std::printf("=== [3c/5] KS3 bq=128: key gather released by the matrix job ===\n");
    const banz::core::MmeAttnShape shape = live_shape();
    dsv::MmeAttnCache cache{};
    arm_cache(cache, shape);
    cache.lay_out_bf16_128_ks3(dsv::MmeAttnCache::SramSpan{kSramBase, kSramBase + kG2Cap47, kG2Cap47},
                               dsv::MmeAttnCache::Bf16TileBytes::of(shape, 128u * shape.heads));
    CHECK(cache.sram128_ks3_ready);
    dsv::MmeAttnPlanIndex pi{};
    fill_plan_index(pi, 128u, shape);
    fill_bf16_qk(pi, shape);
    const dsv::MmeAttnLayerPlan lp = make_layer(shape);
    const std::array<dsv::MmeAttnCache::TileMeta, 8> tiles = {{
        {0u, 1u, 0u, 0u, 1024u}, {0u, 3u, 0u, 0u, 384u}, {1u, 1u, 0u, 0u, 1024u}, {1u, 3u, 0u, 0u, 512u},
        {2u, 1u, 0u, 0u, 1024u}, {2u, 3u, 0u, 0u, 768u}, {3u, 1u, 0u, 0u, 1024u}, {3u, 3u, 0u, 0u, 1024u}}};
    auto chain = [&](bool early) {
        cache.gather_early = early;
        std::vector<ge::ChainOpSpec> ops;
        cache.build_pingpong_ops(pi, lp, tiles.data(), 8u, ops, 128u);
        return ops;
    };
    const std::vector<ge::ChainOpSpec> off = chain(false);
    const std::vector<ge::ChainOpSpec> on  = chain(true);
    CHECK(off.size() == 40u && on.size() == 40u);
    CHECK(!banz::core::first_bank_race(ordered_chain(cache, off)).found);
    const banz::core::BankRace on_race = banz::core::first_bank_race(ordered_chain(cache, on));
    if (on_race.found) std::fprintf(stderr, "  race ops %zu and %zu on 0x%llx\n", on_race.first, on_race.second,
                                    static_cast<unsigned long long>(on_race.va));
    CHECK(!on_race.found);
    const uint32_t merge_slot = 1u << 5u;
    const uint32_t pv_slot    = 1u << (ge::ChainSyncConfig::kNumTpcSobs + 3u);
    CHECK(count_gathers_waiting(cache, off, merge_slot) == 5u && count_gathers_waiting(cache, off, pv_slot) == 0u);
    CHECK(count_gathers_waiting(cache, on, pv_slot) == 5u && count_gathers_waiting(cache, on, merge_slot) == 0u);
    // A gather build of four index points a row (key_gather.hpp) changes the gathers' grid and box and nothing else.
    cache.gather_vectors = 4u;
    const std::vector<ge::ChainOpSpec> fast = chain(false);
    cache.gather_vectors = 1u;
    CHECK(fast.size() == off.size());
    size_t gathers = 0u;
    for (size_t i = 0u; i < fast.size(); ++i) {
        const auto &a = off[i].tpc, &b = fast[i].tpc;
        CHECK(a.srfs == b.srfs && a.tensors.size() == b.tensors.size() && off[i].wait_sob_mask == fast[i].wait_sob_mask);
        const bool gather = off[i].engine_group == ge::kScalGroupTpc && a.kernel_text_hbm_va == cache.gather_va;
        gathers += gather ? 1u : 0u;
        CHECK(b.grid_size[0] == a.grid_size[0] * (gather ? 4u : 1u));
        CHECK(gather ? b.box_size[0] % 16u == 0u && b.box_size[0] * 24u >= b.grid_size[0] : b.box_size[0] == a.box_size[0]);
    }
    CHECK(gathers == 8u);
    CHECK(queue_of(off, ge::kScalGroupTpc) == queue_of(on, ge::kScalGroupTpc));
    CHECK(queue_of(off, ge::kScalGroupMme) == queue_of(on, ge::kScalGroupMme));

    // Red: a vector job reading tile 1's key bank, listed right after tile 1's PV and waiting only for it. The gather of
    // tile 4 rewrites that bank after PV(1) without waiting for the new reader.
    std::vector<banz::core::OrderedOp> red = ordered_chain(cache, on);
    size_t pv_seen = 0u, at = 0u;
    for (size_t i = 0u; i < on.size() && at == 0u; ++i) {
        if (on[i].engine_group == ge::kScalGroupMme && on[i].mme_addr_c == cache.sram128_ks3_o_va && ++pv_seen == 2u) at = i + 1u;
    }
    CHECK(at != 0u);
    banz::core::OrderedOp reader{};
    reader.signal_slot = 7;
    reader.wait_mask   = pv_slot;
    reader.uses.push_back(banz::core::BankUse{cache.sram128_ks3_k_va[1], false});
    red.insert(red.begin() + static_cast<std::ptrdiff_t>(at), reader);
    const banz::core::BankRace race = banz::core::first_bank_race(red);
    CHECK(race.found && race.first == at && race.va == cache.sram128_ks3_k_va[1]);

    const ge::ChainSyncConfig   sync_cfg = test_sync_cfg();
    const ge::ChainBuildOptions opts     = dsv::MmeAttnCache::mme_attn_chain_opts();
    for (const auto* ops : {&off, &on}) {
        ge::CompiledChainImages img{};
        std::string             cerr;
        const bool ok = ge::compile_chain_images(*ops, sync_cfg, opts, img, &cerr);
        if (!ok) std::fprintf(stderr, "[FAIL] compile_chain_images(ks3 %s): %s\n", ops == &on ? "on" : "off", cerr.c_str());
        CHECK(ok && !img.tpc_img.empty() && !img.mme_img.empty());
    }
    cache.gather_early = false;
}

// Random pick mask of `rows` query rows (32 words each): empty, sparse, mixed and full 128 key steps, no key past `keys`.
std::vector<uint32_t> random_mask(uint32_t rows, uint32_t keys, uint32_t seed) {
    std::mt19937          g(seed);
    std::vector<uint32_t> m(size_t(rows) * dsv::kMmeAttnMaskW, 0u);
    for (uint32_t r = 0u; r < rows; ++r) {
        for (uint32_t w = 0u; w < keys / 32u; ++w) {
            const uint32_t how = (seed + r * 7u + w / 4u) % 4u;
            m[size_t(r) * dsv::kMmeAttnMaskW + w] = how == 0u ? 0u : how == 1u ? ~0u : how == 2u ? (1u << (g() & 31u)) : g();
        }
    }
    return m;
}

// The step kinds words a tile carries behind its mask, against a count of the picked keys key by key.
void test_tile_step_kinds() {
    std::printf("=== [3d/5] step kinds of a tile's mask rows ===\n");
    for (const uint32_t keys : dsv::kMmeAttnBkTiers) {
        for (const uint32_t rows : {1u, 96u, 128u}) {
            const std::vector<uint32_t> mask = random_mask(rows, keys, keys + rows);
            std::vector<uint32_t>       out(rows + 1u, 0xDEADBEEFu);
            banz::core::softmax_step_kinds(mask.data(), rows, dsv::kMmeAttnMaskW, keys, out.data());
            bool same = out[rows] == 0xDEADBEEFu;
            for (uint32_t r = 0u; r < rows; ++r) {
                uint32_t want = 0u;
                for (uint32_t k = 0u; k < keys; k += 128u) {
                    uint32_t picked = 0u;
                    for (uint32_t i = k; i < k + 128u; ++i) picked += (mask[r * dsv::kMmeAttnMaskW + i / 32u] >> (i % 32u)) & 1u;
                    want |= (picked == 0u ? 0u : picked == 128u ? 2u : 1u) << (k / 64u);
                }
                same = same && out[r] == want;
            }
            CHECK(same);
        }
    }
}

// One piece of 2,048 rows as chains of whole query blocks: `per_block` key tiles a block of 128 rows, tail tiles of
// every size. 14K pieces have 2 to 5 tiles a block, 40K pieces about 9 (lane attn40's recorded lists).
std::vector<dsv::MmeAttnCache::TileMeta> piece_tiles(uint32_t blocks, uint32_t per_block) {
    std::vector<dsv::MmeAttnCache::TileMeta> t;
    for (uint32_t qc = 0u; qc < blocks; ++qc) {
        for (uint32_t i = 0u; i < per_block; ++i) {
            const bool     last = i + 1u == per_block;
            const uint32_t kind = i == 0u ? 1u : last ? 3u : i == 1u ? 2u : i + 2u;
            t.push_back({qc, kind, 0u, 0u, last ? dsv::kMmeAttnBkTiers[qc % dsv::kMmeAttnNumBkTiers] : dsv::kMmeAttnBk});
        }
    }
    return t;
}

// A pick list, slot list or mask address of today's tile slots, moved to the slots that also hold the step kinds.
uint64_t moved_slot_va(const dsv::MmeAttnCache& cache, uint64_t va, uint64_t from, uint64_t to) {
    for (const auto& bank : cache.hbm_scr) {
        const uint64_t at = va - bank.dev_va;
        if (va >= bank.dev_va && at < from * dsv::MmeAttnCache::kTotalSlots128) return bank.dev_va + at / from * to + at % from;
    }
    return va;
}

// The launch a dealt chain must hold where today's chain holds `off`: slot addresses moved, and in a softmax job the
// kernel, the grid, the member count and the step kinds tensor, nothing else.
ge::TpcLaunchParams dealt_launch(const dsv::MmeAttnCache& cache, ge::TpcLaunchParams p, uint64_t from, uint64_t to) {
    for (auto& t : p.tensors) {
        const uint64_t va = moved_slot_va(cache, (uint64_t(t.base_addr_high) << 32u) | t.base_addr_low, from, to);
        t = dsv::MmeAttnCache::patch_tpc_va(t, va);
    }
    if (p.kernel_text_hbm_va != cache.softmax_va) return p;
    const uint64_t mask_va = tensor_va(p.tensors, 1u);
    p.kernel_text_hbm_va = cache.deal_va;
    p.code_hash          = cache.deal_hash;
    p.grid_size[0]       = 24u;
    p.box_size[0]        = 1u;
    p.srfs[7]            = 24u << 8u;
    p.tensors.push_back(ge::make_tpc_tensor_2d(mask_va + 128u * 128u, ge::kTpcDtInt32, 128u, 1u));
    return p;
}

bool same_launch(const ge::TpcLaunchParams& a, const ge::TpcLaunchParams& b) {
    if (a.tensors.size() != b.tensors.size() || a.srfs != b.srfs) return false;
    for (size_t i = 0u; i < a.tensors.size(); ++i) {
        if (std::memcmp(&a.tensors[i], &b.tensors[i], sizeof(ge::BlockTpcTensor)) != 0) return false;
    }
    return a.kernel_text_hbm_va == b.kernel_text_hbm_va && a.code_hash == b.code_hash && a.small_vlm == b.small_vlm &&
           a.grid_size[0] == b.grid_size[0] && a.box_size[0] == b.box_size[0];
}

// Compiled words of a chain, vector and matrix queue (empty with a check failure when it does not compile).
std::array<std::vector<uint8_t>, 2> chain_words(const std::vector<ge::ChainOpSpec>& ops) {
    ge::CompiledChainImages img{};
    std::string             err;
    const bool ok = ge::compile_chain_images(ops, test_sync_cfg(), dsv::MmeAttnCache::mme_attn_chain_opts(), img, &err);
    if (!ok) std::fprintf(stderr, "[FAIL] compile_chain_images(dealt): %s\n", err.c_str());
    CHECK(ok && !img.tpc_img.empty() && !img.mme_img.empty());
    return {std::vector<uint8_t>(img.tpc_img.begin(), img.tpc_img.end()), std::vector<uint8_t>(img.mme_img.begin(), img.mme_img.end())};
}

// One piece's chain with the dealt softmax against today's, launch by launch and compiled.
void check_dealt_piece(dsv::MmeAttnCache& cache, const dsv::MmeAttnPlanIndex& pi, const dsv::MmeAttnLayerPlan& lp,
                       const std::vector<dsv::MmeAttnCache::TileMeta>& tiles) {
    const uint32_t               n = static_cast<uint32_t>(tiles.size());
    std::vector<ge::ChainOpSpec> off, on;
    cache.deal_softmax  = false;
    const uint64_t from = cache.slot_bytes_for_bq(128u);
    cache.build_pingpong_ops(pi, lp, tiles.data(), n, off, 128u);
    cache.deal_softmax = true;
    const uint64_t to  = cache.slot_bytes_for_bq(128u);
    cache.build_pingpong_ops(pi, lp, tiles.data(), n, on, 128u);
    CHECK(from == 24576u && to == from + 512u);
    CHECK(off.size() == size_t(n) * 5u && on.size() == off.size());
    size_t dealt = 0u, wrong = 0u;
    for (size_t i = 0u; i < off.size() && i < on.size(); ++i) {
        const bool vec = off[i].engine_group == ge::kScalGroupTpc;
        dealt += (vec && on[i].tpc.kernel_text_hbm_va == cache.deal_va) ? 1u : 0u;
        const bool same = on[i].engine_group == off[i].engine_group && on[i].wait_sob_mask == off[i].wait_sob_mask &&
                          on[i].signal_sob_slot == off[i].signal_sob_slot && on[i].wait_before == off[i].wait_before &&
                          (vec ? same_launch(on[i].tpc, dealt_launch(cache, off[i].tpc, from, to))
                               : on[i].mme_tmpl == off[i].mme_tmpl && on[i].mme_addr_a == off[i].mme_addr_a &&
                                     on[i].mme_addr_b == off[i].mme_addr_b && on[i].mme_addr_c == off[i].mme_addr_c);
        wrong += same ? 0u : 1u;
    }
    CHECK(dealt == n && wrong == 0u);
    const auto w_off = chain_words(off), w_on = chain_words(on);
    CHECK(w_off[1] == w_on[1]);  // the matrix queue does not move
    CHECK(w_off[0] != w_on[0]);
    cache.deal_softmax = false;
}

// The KS3 bq 128 chain with the softmax rows dealt over the cores and the mask read as vectors (BANZ_CORE_ATTN_DEAL):
// whole pieces at the tile counts of 14K and 40K; smaller blocks keep today's launch; the start check names a missing file.
void test_ks3_softmax_deal() {
    std::printf("=== [3e/5] KS3 bq=128: softmax rows dealt over the cores, vector mask ===\n");
    const banz::core::MmeAttnShape shape = live_shape();
    dsv::MmeAttnCache cache{};
    arm_cache(cache, shape);
    cache.lay_out_bf16_128_ks3(dsv::MmeAttnCache::SramSpan{kSramBase, kSramBase + kG2Cap47, kG2Cap47},
                               dsv::MmeAttnCache::Bf16TileBytes::of(shape, 128u * shape.heads));
    dsv::MmeAttnPlanIndex pi{};
    fill_plan_index(pi, 128u, shape);
    fill_bf16_qk(pi, shape);
    dsv::MmeAttnLayerPlan lp = make_layer(shape);
    cache.deal_va   = cache.softmax_va + 0x100000ULL;
    cache.deal_hash = 0x5EA1ULL;
    for (const bool early : {false, true}) {
        cache.gather_early = early;
        for (const uint32_t per_block : {2u, 3u, 5u, 9u}) {      // 14K: 2 to 5 tiles a block, 40K: 9
            for (const uint32_t blocks : {1u, 2u, 4u}) check_dealt_piece(cache, pi, lp, piece_tiles(blocks, per_block));
        }
    }
    cache.gather_early = false;

    // The scratch of the switch: today's bytes when off; when on every slot of 512 with its step kinds fits below the dummy.
    CHECK(cache.scratch_slot_bytes() == uint64_t(dsv::MmeAttnCache::kTotalSlots) * 16384ULL);
    cache.deal_softmax = true;
    CHECK(cache.scratch_slot_bytes() >= 512ULL * cache.slot_bytes_for_bq(128u) && cache.scratch_slot_bytes() <= 16ULL * kMiB);
    CHECK(cache.slot_bytes_for_bq(64u) == 16384ULL);
    cache.deal_softmax = false;

    CHECK(banz::core::softmax_deal_members(2048u, 16u, 24u) == 24u);
    CHECK(banz::core::softmax_deal_members(64u, 16u, 24u) == 8u);
    CHECK(banz::core::softmax_deal_members(2048u, 4u, 24u) == 0u && banz::core::softmax_deal_members(2044u, 16u, 24u) == 0u);
    std::string err;
    CHECK(banz::core::softmax_deal_ready("/nowhere", false, err));
    CHECK(!banz::core::softmax_deal_ready("/nowhere", true, err) && err.find("BANZ_CORE_ATTN_DEAL") != std::string::npos &&
          err.find("banz_mme_dsa_softmax_deal_vmask_bf16.o") != std::string::npos);
}

// What a launch does to the answer: kernel, key range, row flags, picks, masks, caches, outputs and the query block. Not
// the SRAM bank or the signal slot, which follow a tile's place in its chain.
std::vector<uint64_t> meaning_of(const dsv::MmeAttnCache& cache, const ge::ChainOpSpec& op) {
    if (op.engine_group == ge::kScalGroupMme) return {1u, reinterpret_cast<uintptr_t>(op.mme_tmpl), op.mme_addr_a};
    std::vector<uint64_t> m = {2u, op.tpc.kernel_text_hbm_va, op.tpc.code_hash, op.tpc.grid_size[0], op.tpc.box_size[0]};
    m.insert(m.end(), op.tpc.srfs.begin(), op.tpc.srfs.end());
    const bool merge = op.tpc.kernel_text_hbm_va == cache.merge_va;
    for (size_t i = 0u; i < op.tpc.tensors.size(); ++i) {
        const uint64_t va   = tensor_va(op.tpc.tensors, i);
        const bool     sram = va >= kSramBase && va < kSramBase + kG2Cap47;
        m.push_back(sram && !(merge && (i == 2u || i == 3u)) ? 0u : va);  // the running sums keep their one place
    }
    return m;
}

// Per engine the jobs' meanings in queue order.
std::array<std::vector<std::vector<uint64_t>>, 2> meanings_of(const dsv::MmeAttnCache& cache, const std::vector<ge::ChainOpSpec>& ops) {
    std::array<std::vector<std::vector<uint64_t>>, 2> q;
    for (const auto& op : ops) q[op.engine_group == ge::kScalGroupMme ? 1u : 0u].push_back(meaning_of(cache, op));
    return q;
}

// Vector jobs of one kernel in order: a tile's jobs overlap its neighbours', so the mix of kernels may differ at a cut.
std::vector<std::vector<uint64_t>> of_kernel(const std::vector<std::vector<uint64_t>>& q, uint64_t kernel) {
    std::vector<std::vector<uint64_t>> out;
    std::copy_if(q.begin(), q.end(), std::back_inserter(out), [&](const auto& m) { return m[1] == kernel; });
    return out;
}

// The first tiles of a key list in growing chains (BANZ_CORE_FIRST_TILES, core/attention/first_tiles.hpp) against the
// one chain of today: the same jobs with the same inputs in the same order, every chain ordered in itself and compiled.
void test_ks3_first_tiles() {
    std::printf("=== [3f/5] KS3 bq=128: first tiles in growing chains ===\n");
    namespace core_at = banz::core::attention;
    const banz::core::MmeAttnShape shape = live_shape();
    dsv::MmeAttnCache cache{};
    arm_cache(cache, shape);
    cache.lay_out_bf16_128_ks3(dsv::MmeAttnCache::SramSpan{kSramBase, kSramBase + kG2Cap47, kG2Cap47},
                               dsv::MmeAttnCache::Bf16TileBytes::of(shape, 128u * shape.heads));
    dsv::MmeAttnPlanIndex pi{};
    fill_plan_index(pi, 128u, shape);
    fill_bf16_qk(pi, shape);
    const dsv::MmeAttnLayerPlan lp = make_layer(shape);
    cache.gather_early = true;
    const auto first_cap = [](uint32_t w) { return core_at::first_wave_cap(w, true, 384u); };
    for (const uint32_t per_block : {2u, 5u, 7u, 9u}) {
        const auto                   tiles = piece_tiles(16u, per_block);
        std::vector<ge::ChainOpSpec> whole, part, all;
        cache.build_pingpong_ops(pi, lp, tiles.data(), static_cast<uint32_t>(tiles.size()), whole, 128u);
        uint32_t waves = 0u;
        for (size_t i = 0u; i < tiles.size(); ++waves) {
            const uint32_t n = core_at::wave_tiles(tiles.data(), i, tiles.size(), waves, first_cap(waves), 384u);
            cache.build_pingpong_ops(pi, lp, tiles.data() + i, n, part, 128u);
            CHECK(!banz::core::first_bank_race(ordered_chain(cache, part)).found);
            (void)chain_words(part);
            all.insert(all.end(), part.begin(), part.end());
            i += n;
        }
        const auto a = meanings_of(cache, whole), b = meanings_of(cache, all);
        CHECK(waves >= 2u && waves <= 4u && whole.size() == all.size());
        CHECK(a[1].size() == tiles.size() * 2u);
        for (const uint64_t kernel : {cache.gather_va, cache.softmax_va, cache.merge_va}) {
            CHECK(of_kernel(a[0], kernel).size() == tiles.size() && of_kernel(a[0], kernel) == of_kernel(b[0], kernel));
        }
        std::vector<ge::ChainOpSpec> swapped = all;  // planted: two blocks change places
        std::swap(swapped.front(), swapped.back());
        CHECK(meanings_of(cache, swapped)[0] != a[0]);
    }
    cache.gather_early = false;
}

// A second layer with the same picks: every address of its own that make_layer sets lies elsewhere.
dsv::MmeAttnLayerPlan next_layer(dsv::MmeAttnLayerPlan lp) {
    lp.layer_idx += 1;
    lp.q_va += 0x800000ULL;
    for (auto* t : {&lp.k_cache_t, &lp.win_cache_t, &lp.out_t, &lp.attn_sink_t}) t->base_addr_low += 0x01000000u;
    return lp;
}

// Launches of a chain kept from layer `lp` and pointed at the next layer that are not that layer's own; `kept` and
// `fresh` get both chains.
std::vector<size_t> stale_after_reuse(dsv::MmeAttnCache& cache, const dsv::MmeAttnPlanIndex& pi,
                                      const dsv::MmeAttnLayerPlan& lp,
                                      const std::vector<dsv::MmeAttnCache::TileMeta>& tiles, uint32_t bq,
                                      std::vector<ge::ChainOpSpec>& kept, std::vector<ge::ChainOpSpec>& fresh) {
    static uint64_t tag = 0ULL;
    const uint32_t  n   = static_cast<uint32_t>(tiles.size());
    const auto      to  = next_layer(lp);
    ++tag;
    auto run = [&](const dsv::MmeAttnLayerPlan& l) {
        return cache.build_or_reuse_donor_ops(pi, l, tiles.data(), tag, 0u, n, dsv::kMmeAttnModeBf16, bq, 0u, nullptr,
                                              nullptr);
    };
    const uint64_t hits = cache.donor_ecb_hits;
    (void)run(lp);
    kept = *run(to);
    CHECK(cache.donor_ecb_hits == hits + 1u);  // the second layer took the kept chain
    cache.build_pingpong_ops(pi, to, tiles.data(), n, fresh, bq);
    return chain_reuse::stale_ops(kept, fresh);
}

// The KS3 bq 128 chain kept from layer to layer (38 of 40 layers of a prompt piece on the card take a kept chain), for
// every form of the chain. A form whose launches run from another kernel or in another tensor order belongs in this list:
// the reuse finds the launches to point anew by kernel address and tensor place (card run tp1b: 0 of 8 answers right).
void test_ks3_kept_chain() {
    std::printf("=== [3f/5] KS3 bq=128: a chain kept for the next layer is that layer's own ===\n");
    const banz::core::MmeAttnShape shape = live_shape();
    dsv::MmeAttnCache cache{};
    arm_cache(cache, shape);
    cache.lay_out_bf16_128_ks3(dsv::MmeAttnCache::SramSpan{kSramBase, kSramBase + kG2Cap47, kG2Cap47},
                               dsv::MmeAttnCache::Bf16TileBytes::of(shape, 128u * shape.heads));
    dsv::MmeAttnPlanIndex pi{};
    fill_plan_index(pi, 128u, shape);
    fill_bf16_qk(pi, shape);
    const dsv::MmeAttnLayerPlan lp = make_layer(shape);
    cache.deal_va   = cache.softmax_va + 0x100000ULL;
    cache.deal_hash = 0x5EA1ULL;
    for (const bool deal : {false, true}) {
        for (const bool early : {false, true}) {
            cache.deal_softmax = deal;
            cache.gather_early = early;
            for (const uint32_t per_block : {2u, 5u, 9u}) {
                const auto tiles = piece_tiles(4u, per_block);
                std::vector<ge::ChainOpSpec> kept, fresh, first;
                CHECK(stale_after_reuse(cache, pi, lp, tiles, 128u, kept, fresh).empty() && fresh.size() == tiles.size() * 5u);
                // Planted fault: the first layer's chain, not pointed anew: each gather, each matrix job on Q and the
                // last merge of each of the 4 blocks is wrong.
                cache.build_pingpong_ops(pi, lp, tiles.data(), static_cast<uint32_t>(tiles.size()), first, 128u);
                CHECK(chain_reuse::stale_ops(first, fresh).size() == 2u * tiles.size() + 4u);
            }
        }
    }
}

// The same for the chains of the smaller query blocks (wide writing steps and short prompts) with 2, 3 and 4 key banks,
// and for the two bank form of 128.
void test_small_block_kept_chains() {
    std::printf("=== [3g/5] kept chains of query blocks of 12, 16, 64 and 128 rows, 2 to 4 key banks ===\n");
    const banz::core::MmeAttnShape shape = live_shape();
    const dsv::MmeAttnCache::SramSpan window{kSramBase, kSramBase + kG2Cap47, kG2Cap47};
    for (const uint32_t bq : {12u, 16u, 64u, 128u}) {
        dsv::MmeAttnCache cache{};
        arm_cache(cache, shape);
        uint64_t    cur = 0ULL;
        const auto  z64 = dsv::MmeAttnCache::Bf16TileBytes::of(shape, 64u * shape.heads);
        std::string err;
        CHECK(cache.lay_out_bf16_banks(window, z64, cur, &err));
        cache.lay_out_bf16_128(window, dsv::MmeAttnCache::Bf16TileBytes::of(shape, 128u * shape.heads));
        dsv::MmeAttnPlanIndex pi{};
        fill_plan_index(pi, bq, shape);
        fill_bf16_qk(pi, shape);
        const dsv::MmeAttnLayerPlan lp = make_layer(shape);
        for (const uint32_t banks : {2u, 3u, 4u}) {
            if (bq > 64u && banks > 2u) continue;
            if (banks == 3u) CHECK(cache.sram_ks3_ready = cache.add_bf16_ks_bank(2u, window, z64, cur));
            if (banks == 4u) CHECK(cache.sram_ks4_ready = cache.add_bf16_ks_bank(3u, window, z64, cur));
            for (const uint32_t per_block : {1u, 2u, 5u}) {
                auto tiles = piece_tiles(4u, per_block);
                if (per_block == 1u) for (auto& t : tiles) t.kind = 0u;
                std::vector<ge::ChainOpSpec> kept, fresh;
                CHECK(stale_after_reuse(cache, pi, lp, tiles, bq, kept, fresh).empty() && fresh.size() == tiles.size() * 5u);
            }
        }
    }
}

void test_mme_compile_and_chain_ecb() {
    std::printf("=== [2/5] Real Gaudi 2 FP8 MME Compilation & Validation (bq=64 & bq=128, all 6 bk tiers) ===\n");
    const banz::core::MmeAttnShape shape = live_shape();
    dsv::MmeAttnPlanIndex pi64{};
    dsv::MmeAttnPlanIndex pi128{};
    fill_plan_index(pi64, 64u, shape);
    fill_plan_index(pi128, 128u, shape);
    std::printf("  All 24 FP8_143 MME descriptors (bq=64,128 x 6 bk tiers x QK,PV) compiled & validated.\n");

    std::printf("=== [3/5] Real Gaudi 2 Chain ECB Compilation (Single-Tile, Stage 1 2-KS, Stage 2 3-KS ColScaled) ===\n");
    dsv::MmeAttnCache cache{};
    arm_cache(cache, shape);
    std::string shape_err;
    CHECK(cache.shape_supported(&shape_err));
    CHECK(!dsv::MmeAttnCache{}.shape_supported(&shape_err) && !shape_err.empty());
    const dsv::MmeAttnLayerPlan lp = make_layer(shape);

    // Multi-qchunk multi-tile sequence exercising q_mod=2 wraparound (3 q_chunks) and ks=t%3 wraparound (6 tiles).
    const std::array<dsv::MmeAttnCache::TileMeta, 6> tiles = {{
        {0u, 1u, 0u, 0u, 1024u},
        {0u, 3u, 0u, 0u, 512u},
        {1u, 1u, 0u, 0u, 1024u},
        {1u, 3u, 0u, 0u, 768u},
        {2u, 1u, 0u, 0u, 1024u},
        {2u, 3u, 0u, 0u, 256u},
    }};

    const ge::ChainSyncConfig sync_cfg = test_sync_cfg();

    const ge::ChainBuildOptions opts = dsv::MmeAttnCache::mme_attn_chain_opts();

    auto compile_and_check = [&](const char* name, const std::vector<ge::ChainOpSpec>& ops,
                                 size_t expect_ops, bool expect_colsc, bool expect_dual_o) {
        CHECK(ops.size() == expect_ops);
        uint32_t n_quant_v = 0u;
        uint32_t n_sm_cols = 0u;
        uint32_t n_m_cols  = 0u;
        uint64_t seen_o0 = 0ULL, seen_o1 = 0ULL;
        for (const auto& op : ops) {
            if (op.engine_group == ge::kScalGroupTpc) {
                if (op.tpc.kernel_text_hbm_va == cache.merge_va && !op.tpc.srfs.empty()) {
                    if (op.tpc.srfs[0] == 4u) ++n_quant_v;
                    if (op.tpc.srfs[0] == 3u && (op.tpc.srfs[1] & dsv::kPfFlagColScale) != 0u) ++n_m_cols;
                }
                if (op.tpc.kernel_text_hbm_va == cache.softmax_va && op.tpc.srfs.size() >= 8u) {
                    if ((op.tpc.srfs[7] & dsv::kDsaSmFlagFp8PvCols) != 0u) ++n_sm_cols;
                }
            } else if (op.engine_group == ge::kScalGroupMme) {
                CHECK(op.mme_b2b_footprint_valid);
                // Track distinct PV output O banks (O_tile has mme_addr_c == o_va[0] or o_va[1]).
                if (op.mme_addr_c == cache.sram128_fp8_pv.o_va[0] || op.mme_addr_c == cache.sram128_fp8_qk.o_va[0] ||
                    op.mme_addr_c == cache.sram64_fp8_pv.o_va[0]) {
                    seen_o0 = op.mme_addr_c;
                }
                if (op.mme_addr_c == cache.sram128_fp8_pv.o_va[1] || op.mme_addr_c == cache.sram128_fp8_qk.o_va[1] ||
                    op.mme_addr_c == cache.sram64_fp8_pv.o_va[1]) {
                    seen_o1 = op.mme_addr_c;
                }
            }
        }
        if (expect_colsc) {
            CHECK(n_quant_v > 0u && n_sm_cols == n_quant_v && n_m_cols == n_quant_v);
        } else {
            CHECK(n_quant_v == 0u && n_sm_cols == 0u && n_m_cols == 0u);
        }
        if (expect_dual_o) {
            CHECK(seen_o0 != 0ULL && seen_o1 != 0ULL && seen_o0 != seen_o1);
        }

        ge::CompiledChainImages img{};
        std::string cerr;
        const bool ok = ge::compile_chain_images(ops, sync_cfg, opts, img, &cerr);
        if (!ok) {
            std::fprintf(stderr, "[FAIL] compile_chain_images(%s): %s\n", name, cerr.c_str());
        }
        CHECK(ok);
        CHECK(!img.tpc_img.empty() && !img.mme_img.empty());
        std::printf("  %-34s ops=%2zu tpc_ecb=%6zu B mme_ecb=%6zu B eb_elided=%u [PASS]\n",
                    name, ops.size(), img.tpc_img.size(), img.mme_img.size(), img.mme_eb_elided);
    };

    std::vector<ge::ChainOpSpec> ops;
    // 1. bq=128 single-tile Stage 1 (6 ops) & Stage 2 col-scaled (7 ops)
    cache.build_tile_ops_fp8(pi128, lp, 0u, 0u, 1024u, false, ops, 128u);
    CHECK(kernel_heads(cache, ops) == 16u);
    compile_and_check("bq=128 single-tile Stage1", ops, 6u, false, false);
    cache.build_tile_ops_fp8(pi128, lp, 0u, 0u, 1024u, true, ops, 128u);
    compile_and_check("bq=128 single-tile Stage2 ColSc", ops, 7u, true, false);

    // 2. bq=128 6-tile multi-qchunk Stage 1 (2-KS + dual-bank O[0..1], 6*5 + 3 Q-quants = 33 ops)
    cache.build_pingpong_ops_fp8(pi128, lp, tiles.data(), 6u, false, ops, 128u);
    compile_and_check("bq=128 6-tile Stage1 2-KS + 2-O", ops, 33u, false, true);

    // 3. bq=128 6-tile multi-qchunk Stage 2 col-scaled (3-KS + dual-bank O[0..1], 6*6 + 3 Q-quants = 39 ops)
    cache.build_pingpong_ops_fp8(pi128, lp, tiles.data(), 6u, true, ops, 128u);
    compile_and_check("bq=128 6-tile Stage2 3-KS + 2-O", ops, 39u, true, true);

    // 4. bq=64 6-tile multi-qchunk Stage 2 col-scaled (3-KS + dual-bank O[0..1], 39 ops)
    cache.build_pingpong_ops_fp8(pi64, lp, tiles.data(), 6u, true, ops, 64u);
    compile_and_check("bq=64  6-tile Stage2 3-KS + 2-O", ops, 39u, true, true);
}

// Bit-exact CPU simulation of the 2-tile online FlashAttention pipeline (with attention sink):
//   - BF16 Gold (FP32 scores + exact exp2 + BF16 P x BF16 V -> FP32 online merge + sink)
//   - Stage 1: FP8_QK (per-row Q_f8, K_f8) + BF16_PV
//   - Legacy Stage 2: FP8_QK + k_scale-absorbed FP8_PV
//   - New Stage 2: FP8_QK + per-64-column v_gscale[8] FP8_PV (`P_f8` in [0, 1])
//   - PV-Isolated Stage 2: Exact BF16_QK + per-64-column v_gscale[8] FP8_PV (vs Legacy PV-Isolated)
void run_accuracy_scenario(const char* name,
                           uint32_t seed,
                           float outlier_key_frac,
                           float outlier_key_mult,
                           float col_group_mult_max,
                           float rope_mult) {
    constexpr uint32_t kM      = 64u;   // 4 query tokens x 16 MLA heads
    constexpr uint32_t kTiles  = 2u;    // 2 KV tiles merged online via Mode 3
    constexpr uint32_t kBk     = 512u;  // 512 keys per tile (1024 total keys)
    constexpr uint32_t kD      = 512u;
    constexpr uint32_t kTotK   = kTiles * kBk;
    const float sm_scale       = 1.0f / std::sqrt(float(kD));
    const float scale_log2e    = sm_scale * 1.4426950408889634f;

    std::mt19937 rng(seed);
    std::normal_distribution<float> norm(0.0f, 1.0f);
    std::uniform_real_distribution<float> uni(0.0f, 1.0f);

    // Realistic DeepSeek V4.1 MLA latent distribution:
    //   - Shared rank-16 semantic basis + per-token residual (models real LLM KV subspace),
    //   - Per-64-column group channel scale variation (`col_group_mult_max`) + RoPE tail (`rope_mult`),
    //   - RMSNorm-normalized queries and normal keys (logits naturally in [-6, +12]),
    //   - Optional outlier key tokens (`outlier_key_frac`, `outlier_key_mult`x norm on non-aligned keys)
    //     that inflate `k_scale[k*]` without taking 100% of attention mass (exact subnormal-underflow trap!).
    constexpr uint32_t kBasis = 16u;
    std::vector<float> basis(size_t(kBasis) * kD);
    for (float& v : basis) v = norm(rng);

    std::array<float, 8> grp_scale{};
    for (uint32_t g = 0u; g < 8u; ++g) {
        grp_scale[g] = 1.0f + (col_group_mult_max - 1.0f) * (float(g) / 7.0f);
    }

    std::vector<float> Q(size_t(kM) * kD);
    std::vector<float> K(size_t(kTotK) * kD);
    std::vector<float> sink(16u);
    for (uint32_t h = 0u; h < 16u; ++h) sink[h] = -1.5f + 0.25f * float(h);

    auto rms_normalize_row = [&](float* row, float target_rms) {
        double ss = 0.0;
        for (uint32_t d = 0u; d < kD; ++d) ss += double(row[d]) * double(row[d]);
        const float inv = target_rms / std::sqrt(float(ss / double(kD)) + 1e-6f);
        for (uint32_t d = 0u; d < kD; ++d) row[d] = round_to_bf16(row[d] * inv);
    };

    for (uint32_t r = 0u; r < kM; ++r) {
        const uint32_t dom = r % kBasis;
        float* qr = &Q[size_t(r) * kD];
        for (uint32_t d = 0u; d < kD; ++d) {
            const float rm = (d >= 448u) ? rope_mult : 1.0f;
            qr[d] = (0.75f * basis[size_t(dom) * kD + d] + 0.35f * norm(rng)) * rm;
        }
        rms_normalize_row(qr, 1.0f);
    }
    for (uint32_t k = 0u; k < kTotK; ++k) {
        const bool is_out  = (uni(rng) < outlier_key_frac);
        const uint32_t dom = k % kBasis;
        float* kr = &K[size_t(k) * kD];
        for (uint32_t d = 0u; d < kD; ++d) {
            const float rm = (d >= 448u) ? rope_mult : 1.0f;
            const float gm = grp_scale[d >> 6u];
            // Outlier keys carry large magnitude on a single high-energy residual spike (e.g. BOS/delimiter),
            // inflating per-token `k_scale[k*]` while remaining only moderately attended.
            if (is_out) {
                kr[d] = (0.05f * basis[size_t(dom) * kD + d] + 0.20f * norm(rng)) * gm * rm;
            } else {
                kr[d] = (0.75f * basis[size_t(dom) * kD + d] + 0.35f * norm(rng)) * gm * rm;
            }
        }
        rms_normalize_row(kr, 1.0f);
        if (is_out) {
            // Inject massive per-token outlier spike on a few channels so `k_scale[k*]` inflates by `outlier_key_mult`.
            for (uint32_t d = 0u; d < 16u; ++d) {
                kr[d] = round_to_bf16(kr[d] * outlier_key_mult);
            }
        }
    }

    // Per-row Q_f8 quantization (shared across all FP8 modes).
    std::vector<float> Qf8(size_t(kM) * kD), qsc(kM);
    for (uint32_t r = 0u; r < kM; ++r) {
        float am = 1e-30f;
        for (uint32_t d = 0u; d < kD; ++d) am = std::max(am, std::fabs(Q[size_t(r) * kD + d]));
        qsc[r] = am / 240.0f;
        const float isc = 1.0f / qsc[r];
        for (uint32_t d = 0u; d < kD; ++d) {
            Qf8[size_t(r) * kD + d] = quant_dequant_fp8_143_val(Q[size_t(r) * kD + d] * isc);
        }
    }

    struct OnlineAcc {
        std::vector<float> O = std::vector<float>(size_t(kM) * kD, 0.0f);
        std::vector<float> m = std::vector<float>(kM, -1e30f);
        std::vector<float> l = std::vector<float>(kM, 0.0f);
    };
    OnlineAcc acc_gold, acc_s1, acc_leg, acc_s2, acc_pv_leg, acc_pv_s2;

    auto online_merge = [&](OnlineAcc& acc, const std::vector<float>& O_tile,
                            const std::vector<float>& mt, const std::vector<float>& lt,
                            const std::vector<float>& ps, const std::array<float, 8>& vgs,
                            bool fin) {
        for (uint32_t r = 0u; r < kM; ++r) {
            const float mo = acc.m[r], lo = acc.l[r];
            float mn = mt[r], ln = lt[r], ao = 0.0f, an = 1.0f;
            if (lo > 0.0f) {
                if (mt[r] > mo) {
                    mn = mt[r];
                    ao = std::exp2(mo - mt[r]);
                    an = 1.0f;
                } else {
                    mn = mo;
                    ao = 1.0f;
                    an = std::exp2(mt[r] - mo);
                }
                ln = lo * ao + lt[r] * an;
            }
            if (fin) {
                ln += std::exp2(sink[r & 15u] * 1.4426950408889634f - mn);
            }
            const float inv = fin ? (1.0f / ln) : 1.0f;
            const float vao = ao * inv;
            const float van = an * ps[r] * inv;
            for (uint32_t d = 0u; d < kD; ++d) {
                const float cs = vgs[d >> 6u];
                const float v  = acc.O[size_t(r) * kD + d] * vao + (van * cs) * O_tile[size_t(r) * kD + d];
                acc.O[size_t(r) * kD + d] = fin ? round_to_bf16(v) : v;
            }
            acc.m[r] = mn;
            acc.l[r] = ln;
        }
    };

    const std::array<float, 8> ones = {1, 1, 1, 1, 1, 1, 1, 1};
    for (uint32_t tile = 0u; tile < kTiles; ++tile) {
        const uint32_t k0  = tile * kBk;
        const bool     fin = (tile + 1u == kTiles);

        // Per-token K_f8 + k_scale.
        std::vector<float> Kf8(size_t(kBk) * kD), ksc(kBk);
        for (uint32_t k = 0u; k < kBk; ++k) {
            float am = 1e-30f;
            for (uint32_t d = 0u; d < kD; ++d) am = std::max(am, std::fabs(K[size_t(k0 + k) * kD + d]));
            ksc[k] = am / 240.0f;
            const float isc = 1.0f / ksc[k];
            for (uint32_t d = 0u; d < kD; ++d) {
                Kf8[size_t(k) * kD + d] = quant_dequant_fp8_143_val(K[size_t(k0 + k) * kD + d] * isc);
            }
        }

        // Per-64-column group V_f8 + v_gscale[8] (exact Mode 4 kernel math).
        std::array<float, 8> vgsc{};
        for (uint32_t g = 0u; g < 8u; ++g) {
            float am = 1e-30f;
            for (uint32_t k = 0u; k < kBk; ++k) {
                for (uint32_t d = g * 64u; d < (g + 1u) * 64u; ++d) {
                    am = std::max(am, std::fabs(K[size_t(k0 + k) * kD + d]));
                }
            }
            vgsc[g] = am / 240.0f;
        }
        std::vector<float> Vf8(size_t(kBk) * kD);
        for (uint32_t k = 0u; k < kBk; ++k) {
            for (uint32_t d = 0u; d < kD; ++d) {
                Vf8[size_t(k) * kD + d] = quant_dequant_fp8_143_val(K[size_t(k0 + k) * kD + d] / vgsc[d >> 6u]);
            }
        }

        // Compute BF16 gold S and FP8_QK S.
        std::vector<float> S_gold(size_t(kM) * kBk), S_f8(size_t(kM) * kBk);
        for (uint32_t r = 0u; r < kM; ++r) {
            for (uint32_t k = 0u; k < kBk; ++k) {
                float dg = 0.0f, df = 0.0f;
                const float* qr  = &Q[size_t(r) * kD];
                const float* qfr = &Qf8[size_t(r) * kD];
                const float* kr  = &K[size_t(k0 + k) * kD];
                const float* kfr = &Kf8[size_t(k) * kD];
                for (uint32_t d = 0u; d < kD; ++d) {
                    dg += qr[d] * kr[d];
                    df += qfr[d] * kfr[d];
                }
                S_gold[size_t(r) * kBk + k] = dg * scale_log2e;
                S_f8[size_t(r) * kBk + k]   = df * (qsc[r] * ksc[k] * scale_log2e);
            }
        }

        std::vector<float> P_gold(size_t(kM) * kBk), P_s1(size_t(kM) * kBk);
        std::vector<float> P_leg(size_t(kM) * kBk), P_s2(size_t(kM) * kBk);
        std::vector<float> P_pv_leg(size_t(kM) * kBk), P_pv_s2(size_t(kM) * kBk);
        std::vector<float> mt_g(kM), lt_g(kM), ps_1(kM, 1.0f), ps_pv_leg(kM);
        std::vector<float> mt_f(kM), lt_f(kM), ps_leg(kM), ps_s2(kM, 1.0f / 240.0f);

        for (uint32_t r = 0u; r < kM; ++r) {
            float mg = -1e30f, mf = -1e30f;
            for (uint32_t k = 0u; k < kBk; ++k) {
                mg = std::max(mg, S_gold[size_t(r) * kBk + k]);
                mf = std::max(mf, S_f8[size_t(r) * kBk + k]);
            }
            mt_g[r] = mg;
            mt_f[r] = mf;
            float lg = 0.0f, lf = 0.0f, p_amax_leg = 1e-30f, p_amax_gleg = 1e-30f;
            for (uint32_t k = 0u; k < kBk; ++k) {
                const float eg = std::exp2(S_gold[size_t(r) * kBk + k] - mg);
                const float ef = std::exp2(S_f8[size_t(r) * kBk + k] - mf);
                P_gold[size_t(r) * kBk + k]  = round_to_bf16(eg);
                P_s1[size_t(r) * kBk + k]    = round_to_bf16(ef);
                P_s2[size_t(r) * kBk + k]    = quant_dequant_fp8_143_val(ef * 240.0f);
                P_pv_s2[size_t(r) * kBk + k] = quant_dequant_fp8_143_val(eg * 240.0f);
                lg += eg;
                lf += ef;
                p_amax_leg  = std::max(p_amax_leg,  ef * ksc[k]);
                p_amax_gleg = std::max(p_amax_gleg, eg * ksc[k]);
            }
            lt_g[r]      = lg;
            lt_f[r]      = lf;
            ps_leg[r]    = p_amax_leg / 240.0f;
            ps_pv_leg[r] = p_amax_gleg / 240.0f;
            const float isc_leg  = 1.0f / ps_leg[r];
            const float isc_gleg = 1.0f / ps_pv_leg[r];
            for (uint32_t k = 0u; k < kBk; ++k) {
                const float eg = std::exp2(S_gold[size_t(r) * kBk + k] - mg);
                const float ef = std::exp2(S_f8[size_t(r) * kBk + k] - mf);
                P_leg[size_t(r) * kBk + k]    = quant_dequant_fp8_143_val((ef * ksc[k]) * isc_leg);
                P_pv_leg[size_t(r) * kBk + k] = quant_dequant_fp8_143_val((eg * ksc[k]) * isc_gleg);
            }
        }

        // PV GEMMs (FP32 outputs).
        std::vector<float> Og(size_t(kM) * kD, 0.0f), Os1(size_t(kM) * kD, 0.0f);
        std::vector<float> Oleg(size_t(kM) * kD, 0.0f), Os2(size_t(kM) * kD, 0.0f);
        std::vector<float> Opv_leg(size_t(kM) * kD, 0.0f), Opv_s2(size_t(kM) * kD, 0.0f);
        for (uint32_t r = 0u; r < kM; ++r) {
            for (uint32_t k = 0u; k < kBk; ++k) {
                const float pg    = P_gold[size_t(r) * kBk + k];
                const float ps1v  = P_s1[size_t(r) * kBk + k];
                const float plv   = P_leg[size_t(r) * kBk + k];
                const float ps2v  = P_s2[size_t(r) * kBk + k];
                const float pplv  = P_pv_leg[size_t(r) * kBk + k];
                const float pps2v = P_pv_s2[size_t(r) * kBk + k];
                const float* kr   = &K[size_t(k0 + k) * kD];
                const float* kfr  = &Kf8[size_t(k) * kD];
                const float* vfr  = &Vf8[size_t(k) * kD];
                for (uint32_t d = 0u; d < kD; ++d) {
                    Og[size_t(r) * kD + d]      += pg    * kr[d];
                    Os1[size_t(r) * kD + d]     += ps1v  * kr[d];
                    Oleg[size_t(r) * kD + d]    += plv   * kfr[d];
                    Os2[size_t(r) * kD + d]     += ps2v  * vfr[d];
                    Opv_leg[size_t(r) * kD + d] += pplv  * kfr[d];
                    Opv_s2[size_t(r) * kD + d]  += pps2v * vfr[d];
                }
            }
        }

        online_merge(acc_gold,   Og,      mt_g, lt_g, ps_1,      ones, fin);
        online_merge(acc_s1,     Os1,     mt_f, lt_f, ps_1,      ones, fin);
        online_merge(acc_leg,    Oleg,    mt_f, lt_f, ps_leg,    ones, fin);
        online_merge(acc_s2,     Os2,     mt_f, lt_f, ps_s2,     vgsc, fin);
        online_merge(acc_pv_leg, Opv_leg, mt_g, lt_g, ps_pv_leg, ones, fin);
        online_merge(acc_pv_s2,  Opv_s2,  mt_g, lt_g, ps_s2,     vgsc, fin);
    }

    const double cos_s1     = cosine_similarity(acc_gold.O, acc_s1.O);
    const double cos_leg    = cosine_similarity(acc_gold.O, acc_leg.O);
    const double cos_s2     = cosine_similarity(acc_gold.O, acc_s2.O);
    const double cos_pv_leg = cosine_similarity(acc_gold.O, acc_pv_leg.O);
    const double cos_pv_s2  = cosine_similarity(acc_gold.O, acc_pv_s2.O);
    std::printf("  %-36s  S1=%.6f  LegPV=%.6f  ColScPV=%.6f  (PV-only: Leg=%.6f vs ColSc=%.6f)\n",
                name, cos_s1, cos_leg, cos_s2, cos_pv_leg, cos_pv_s2);
    CHECK(cos_s1 >= 0.9994);
    CHECK(cos_s2 >= 0.9994);
    CHECK(cos_pv_s2 >= 0.9996);
    if (outlier_key_mult >= 40.0f) {
        CHECK(cos_pv_s2 > cos_pv_leg);
    }
}

void run_attended_outlier_stress_test() {
    // Exact subnormal-underflow trap: key 0 is an attended BOS/outlier token (huge norm on a single
    // channel inflating k_scale[0] by 80x, while carrying ~0.35 attention weight alongside 20 normal keys
    // carrying ~0.03 weight each). Legacy k_scale-absorbed FP8_PV inflates p_amax by ~28x, crushing
    // normal weights into FP8_143 subnormals; Col-Scaled FP8_PV keeps P_f8 strictly in [0, 1].
    constexpr uint32_t kM = 32u, kBk = 512u, kD = 512u;
    std::mt19937 rng(9999u);
    std::normal_distribution<float> norm(0.0f, 1.0f);

    std::vector<float> K(size_t(kBk) * kD);
    for (uint32_t k = 0u; k < kBk; ++k) {
        for (uint32_t d = 0u; d < kD; ++d) K[size_t(k) * kD + d] = round_to_bf16(norm(rng));
    }
    // Single outlier channel on key 0 (BOS token): 80x spike on d=0 only -> k_scale[0] inflates 80x,
    // while groups 1..7 (dims 64..511) stay completely unaffected in Col-Scaled FP8_PV!
    K[0] = round_to_bf16(80.0f);

    std::vector<float> Kf8(size_t(kBk) * kD), ksc(kBk);
    for (uint32_t k = 0u; k < kBk; ++k) {
        float am = 1e-30f;
        for (uint32_t d = 0u; d < kD; ++d) am = std::max(am, std::fabs(K[size_t(k) * kD + d]));
        ksc[k] = am / 240.0f;
        for (uint32_t d = 0u; d < kD; ++d) {
            Kf8[size_t(k) * kD + d] = quant_dequant_fp8_143_val(K[size_t(k) * kD + d] / ksc[k]);
        }
    }
    std::array<float, 8> vgsc{};
    for (uint32_t g = 0u; g < 8u; ++g) {
        float am = 1e-30f;
        for (uint32_t k = 0u; k < kBk; ++k) {
            for (uint32_t d = g * 64u; d < (g + 1u) * 64u; ++d) am = std::max(am, std::fabs(K[size_t(k) * kD + d]));
        }
        vgsc[g] = am / 240.0f;
    }
    std::vector<float> Vf8(size_t(kBk) * kD);
    for (uint32_t k = 0u; k < kBk; ++k) {
        for (uint32_t d = 0u; d < kD; ++d) {
            Vf8[size_t(k) * kD + d] = quant_dequant_fp8_143_val(K[size_t(k) * kD + d] / vgsc[d >> 6u]);
        }
    }

    // Construct realistic attention weights: peak key has weight 1.0, BOS key 0 has weight 0.35,
    // and 30 semantic keys have weights in [0.005, 0.04].
    std::vector<float> Og(size_t(kM) * kD, 0.0f), Oleg(size_t(kM) * kD, 0.0f), Os2(size_t(kM) * kD, 0.0f);
    for (uint32_t r = 0u; r < kM; ++r) {
        std::vector<float> P(kBk, 0.0f);
        P[0] = 0.35f;
        const uint32_t pk = 10u + r * 8u;
        P[pk] = 1.0f;
        for (uint32_t j = 1u; j <= 32u; ++j) {
            P[(pk + j) % kBk] = 0.006f + 0.001f * float(j);
        }
        float p_amax_leg = 1e-30f;
        for (uint32_t k = 0u; k < kBk; ++k) p_amax_leg = std::max(p_amax_leg, P[k] * ksc[k]);
        const float ps_leg = p_amax_leg / 240.0f;
        const float ps_s2  = 1.0f / 240.0f;
        for (uint32_t k = 0u; k < kBk; ++k) {
            if (P[k] == 0.0f) continue;
            const float pg   = round_to_bf16(P[k]);
            const float pleg = quant_dequant_fp8_143_val((P[k] * ksc[k]) / ps_leg);
            const float ps2  = quant_dequant_fp8_143_val(P[k] * 240.0f);
            for (uint32_t d = 0u; d < kD; ++d) {
                Og[size_t(r) * kD + d]   += pg   * K[size_t(k) * kD + d];
                Oleg[size_t(r) * kD + d] += pleg * Kf8[size_t(k) * kD + d] * ps_leg;
                Os2[size_t(r) * kD + d]  += ps2  * Vf8[size_t(k) * kD + d] * ps_s2 * vgsc[d >> 6u];
            }
        }
    }
    // Check cosine on the 448 non-spike channels (dims 64..511) AND all 512 channels!
    std::vector<float> Og_rest, Oleg_rest, Os2_rest;
    for (uint32_t r = 0u; r < kM; ++r) {
        for (uint32_t d = 64u; d < kD; ++d) {
            Og_rest.push_back(Og[size_t(r) * kD + d]);
            Oleg_rest.push_back(Oleg[size_t(r) * kD + d]);
            Os2_rest.push_back(Os2[size_t(r) * kD + d]);
        }
    }
    const double cos_leg_all  = cosine_similarity(Og, Oleg);
    const double cos_s2_all   = cosine_similarity(Og, Os2);
    const double cos_leg_rest = cosine_similarity(Og_rest, Oleg_rest);
    const double cos_s2_rest  = cosine_similarity(Og_rest, Os2_rest);
    std::printf("  %-36s  All512: Leg=%.6f vs ColSc=%.6f | Dims64..511: Leg=%.6f vs ColSc=%.6f\n",
                "D: Attended BOS 80x Outlier Trap", cos_leg_all, cos_s2_all, cos_leg_rest, cos_s2_rest);
    CHECK(cos_s2_all >= 0.9994);
    CHECK(cos_s2_rest >= 0.9994);
    CHECK(cos_s2_rest > cos_leg_rest);
}

void test_fp8_accuracy() {
    std::printf("=== [4/5] CPU FP8_143 vs BF16 Gold Cosine Similarity (2-Tile Online Merge + Sink) ===\n");
    run_accuracy_scenario("A: Standard MLA + 3x RoPE",           42u,   0.00f,  1.0f, 1.5f, 3.0f);
    run_accuracy_scenario("B: Outlier Keys (3% x 15x spike)",    1337u, 0.03f, 15.0f, 1.5f, 2.0f);
    run_accuracy_scenario("C: Heavy Col-Groups (5x) + Outliers", 2026u, 0.02f, 12.0f, 5.0f, 2.5f);
    run_attended_outlier_stress_test();
}

void test_elf_audit(int argc, char** argv) {
    if (argc < 2) {
        std::printf("=== [5/5] ELF Audit skipped (pass ELF paths as args to run) ===\n");
        return;
    }
    std::printf("=== [5/5] Compiled TPC ELF Hardware Hygiene Audit ===\n");
    for (int i = 1; i < argc; ++i) {
        auto img = ge::load_tpc_elf_text(argv[i], "", /*reject_rodata=*/true);
        if (!img.has_value()) {
            std::fprintf(stderr, "[FAIL] load_tpc_elf_text(%s) failed\n", argv[i]);
        }
        CHECK(img.has_value());
        if (!img.has_value()) continue;
        CHECK(img->raw_size > 0u && img->raw_size < 65536u);
        CHECK(img->rodata_size == 0u && !img->has_unsupported_rodata);
        CHECK(img->special_function_used == 0u);
        std::printf("  %-52s .text=%5u B (<64K) .rodata=%u B meta4=0x%02x small_vlm=%d [PASS]\n",
                    argv[i], img->raw_size, img->rodata_size, unsigned(img->special_function_used),
                    img->small_vlm ? 1 : 0);
    }
}

} // namespace

int main(int argc, char** argv) {
    test_shapes_from_configs();
    test_sram_layouts();
    test_mme_compile_and_chain_ecb();
    test_tp8_chains();
    test_ks3_gather_release();
    test_tile_step_kinds();
    test_ks3_softmax_deal();
    test_ks3_first_tiles();
    test_ks3_kept_chain();
    test_small_block_kept_chains();
    test_fp8_accuracy();
    test_elf_audit(argc, argv);

    std::printf("========================================================================\n");
    std::printf("dsv41_fp8_mme_attn: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
