// CPU unit test: one builder of expert matrix job templates (banz/core/experts/expert_mme.hpp, compile_expert_mme).
//
// The templates it returns must equal, word for word, the three compile paths it replaced, kept here frozen as they
// were at 5e058c6:
//   1. DeepSeek's FP8 expert template (compile_fp8_mme_template: FP8_143 in, BF16 out, trans_b 1, biases 7, 7, 0),
//      weights in SRAM and in HBM, one engine and two, over slot heights and widths;
//   2. DeepSeek's BF16 expert template (compile_compact_mme_template with fp8_mode false, weights in SRAM);
//   3. Qwen4's op9 wave template, compile path of resolve_fp8_mme_tmpl (FP8_143 in, trans_b 0, default options),
//      BF16 and FP32 out, one engine and two;
// a refused shape is refused by both with error words. A control sees a changed number in the spec.

#include "banz_dsv41_experts.hpp"
#include "banz_dsv41_fp8_mme.hpp"
#include "banz/core/experts/expert_mme.hpp"

#include <cstdio>
#include <optional>
#include <string>

namespace {

namespace dw = banz::dsv41;
namespace ex = banz::core::experts;

int g_checks = 0;
int g_fails  = 0;

void check(bool cond, const std::string& msg) {
    ++g_checks;
    if (!cond) {
        ++g_fails;
        if (g_fails <= 20) std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
    }
}

using Tmpl = std::optional<ge::MmeDescriptorTemplate>;

ge::MmeShapeKey shape(uint32_t m, uint32_t k, uint32_t n, ge::MmeDType in, uint8_t trans_b, ge::MmeDType out) {
    ge::MmeShapeKey s{};
    s.m         = m;
    s.k         = k;
    s.n         = n;
    s.dtype     = in;
    s.trans_b   = trans_b;
    s.out_dtype = out;
    s.batch     = 1u;
    return s;
}

bool same(const Tmpl& a, const Tmpl& b) { return a.has_value() == b.has_value() && (!a.has_value() || *a == *b); }

// ---- frozen references (5e058c6) ----

Tmpl ref_ds_fp8(const ge::MmeShapeKey& base_key, bool single, ge::MmeMemorySpace mem_b, std::string* err) {
    ge::MmeShapeKey key = base_key;
    key.dtype     = ge::MmeDType::FP8_143;
    key.out_dtype = ge::MmeDType::BF16;
    key.trans_a   = 0u;
    key.trans_b   = 1u;
    ge::NativeMmeOptions opts{};
    opts.mem_b                     = mem_b;
    opts.fp8_bias_a                = 7u;
    opts.fp8_bias_b                = 7u;
    opts.fp8_bias_out              = 0u;
    opts.single_engine_independent = single;
    auto res = ge::compile_gaudi2_mme_descriptor(key, opts);
    if (!res.ok || res.tmpl.descs.empty()) {
        if (err != nullptr) *err = "fp8_mme compile failed: " + res.error;
        return std::nullopt;
    }
    std::string verr;
    if (!ge::validate_gaudi2_mme_desc(res.tmpl, &verr, single)) {
        if (err != nullptr) *err = "fp8_mme validate failed: " + verr;
        return std::nullopt;
    }
    return std::move(res.tmpl);
}

Tmpl ref_ds_bf16(const ge::MmeShapeKey& key, bool single, std::string* err) {
    ge::NativeMmeOptions opts{};
    opts.mem_b                     = ge::MmeMemorySpace::SRAM;
    opts.single_engine_independent = single;
    auto res = ge::compile_gaudi2_mme_descriptor(key, opts);
    if (!res.ok || res.tmpl.descs.empty()) {
        if (err != nullptr) *err = "bf16_mme compile failed: " + res.error;
        return std::nullopt;
    }
    std::string verr;
    if (!ge::validate_gaudi2_mme_desc(res.tmpl, &verr, single)) {
        if (err != nullptr) *err = "bf16_mme validate failed: " + verr;
        return std::nullopt;
    }
    return std::move(res.tmpl);
}

bool ref_q4(uint32_t m, uint32_t k, uint32_t n, ge::MmeDType output, bool single, ge::MmeDescriptorTemplate& out,
            std::string* err) {
    const ge::MmeShapeKey key = shape(m, k, n, ge::MmeDType::FP8_143, 0u, output);
    ge::NativeMmeOptions nopts{};
    nopts.single_engine_independent = single;
    auto comp = ge::compile_gaudi2_mme_descriptor(key, nopts);
    if (!comp.ok) {
        if (err) *err = comp.error;
        return false;
    }
    if (!ge::validate_gaudi2_mme_desc(comp.tmpl, err, single)) return false;
    out = std::move(comp.tmpl);
    return true;
}

// The op9 wave path as wave_loop.hpp now calls it.
bool new_q4(uint32_t m, uint32_t k, uint32_t n, ge::MmeDType output, bool single, ge::MmeDescriptorTemplate& out,
            std::string* err) {
    const ge::MmeShapeKey key = shape(m, k, n, ge::MmeDType::FP8_143, 0u, output);
    ge::NativeMmeOptions nopts{};
    nopts.single_engine_independent = single;
    auto comp = ex::compile_expert_mme({key, nopts, false, "fp8_mme"}, err);
    if (!comp.has_value()) return false;
    out = std::move(*comp);
    return true;
}

std::string at(uint32_t m, uint32_t k, uint32_t n, bool single) {
    return " m " + std::to_string(m) + " k " + std::to_string(k) + " n " + std::to_string(n) +
           (single ? " one engine" : " two engines");
}

// ---- 1 and 2: DeepSeek ----

void test_deepseek() {
    const uint32_t ms[] = {8u, 16u, 32u, 64u, 128u, 256u};
    const std::pair<uint32_t, uint32_t> kn[] = {{4096u, 4096u}, {2048u, 4096u}, {7168u, 1024u}, {512u, 7168u},
                                                {4096u, 384u}, {100u, 256u}};
    int ok = 0;
    for (const uint32_t m : ms)
        for (const auto& [k, n] : kn)
            for (const bool single : {false, true}) {
                const ge::MmeShapeKey key = shape(m, k, n, ge::MmeDType::BF16, 1u, ge::MmeDType::BF16);
                for (const ge::MmeMemorySpace mem : {ge::MmeMemorySpace::SRAM, ge::MmeMemorySpace::HBM}) {
                    std::string we, ge_;
                    const Tmpl want = ref_ds_fp8(key, single, mem, &we);
                    const Tmpl got  = dw::compile_fp8_mme_template(key, single, mem, &ge_);
                    check(same(want, got), "FP8 template" + at(m, k, n, single));
                    check(want.has_value() || (we == ge_ && !ge_.empty()), "FP8 refusal words" + at(m, k, n, single));
                    ok += want.has_value() ? 1 : 0;
                }
                std::string we, ge_;
                const Tmpl want = ref_ds_bf16(key, single, &we);
                const Tmpl got  = dw::compile_compact_mme_template(key, false, single, &ge_);
                check(same(want, got), "BF16 template" + at(m, k, n, single));
                check(want.has_value() || (we == ge_ && !ge_.empty()), "BF16 refusal words" + at(m, k, n, single));
            }
    check(ok > 0, "some FP8 shapes compile (the sweep is not all refusals)");
}

// ---- 3: Qwen4 ----

void test_qwen4() {
    const std::pair<uint32_t, uint32_t> kn[] = {{2048u, 1024u}, {512u, 2048u}, {100u, 256u}};
    int ok = 0;
    for (const uint32_t m : {1u, 2u, 4u, 8u})
        for (const auto& [k, n] : kn)
            for (const ge::MmeDType out : {ge::MmeDType::BF16, ge::MmeDType::FP32})
                for (const bool single : {false, true}) {
                    ge::MmeDescriptorTemplate want{}, got{};
                    std::string we, ge_;
                    const bool w = ref_q4(m, k, n, out, single, want, &we);
                    const bool g = new_q4(m, k, n, out, single, got, &ge_);
                    check(w == g && (!w || want == got), "op9 wave template" + at(m, k, n, single));
                    check(w || !ge_.empty(), "op9 wave refusal has words" + at(m, k, n, single));
                    ok += w ? 1 : 0;
                }
    check(ok > 0, "some op9 wave shapes compile");
}

// ---- control: a number of the spec changes the template ----

void test_control() {
    const ge::MmeShapeKey key = shape(8u, 2048u, 1024u, ge::MmeDType::FP8_143, 0u, ge::MmeDType::BF16);
    const Tmpl a = ex::compile_expert_mme({key, {}, false, "fp8_mme"});
    ge::MmeShapeKey wider = key;
    wider.n = 2048u;
    const Tmpl b = ex::compile_expert_mme({wider, {}, false, "fp8_mme"});
    check(a.has_value() && b.has_value() && !(*a == *b), "control: a wider job gives another template");
}

}  // namespace

int main() {
    test_deepseek();
    test_qwen4();
    test_control();
    std::printf("test_expert_mme: %d checks, %d failures\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
