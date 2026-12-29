// Common core: the one lookup rule for MME templates (BANZ_CORE_MME_BUILD_ON_MISS, on unless 0 or off).
//
// A step's GEMM takes the template of its own shape (M, K, N, dtype) from the loaded template caches, in the order the
// caller names them; when none holds it, a native Gaudi 2 build (banz/native_mme_desc.hpp), validated, stands in. A
// runner picks one row bucket M for a step by probing ONE shape, then needs that bucket for every shape of the step: a
// cache that holds a bucket for the probe shape only left the step without a template and failed it (12-24, a 4 card
// pack: M=28 kept for K=2048 N=256, not for K=8192 N=256; "Missing MME template", lane q4boot). The build makes every
// bucket of every shape exist; a cached template is always taken first, so a shape the caches hold keeps its bytes.
// Switch off (0 or off): the miss stays a refusal, as before.
#pragma once

#include "banz/mme_cache.hpp"
#include "banz/native_mme_desc.hpp"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <optional>
#include <string>
#include <utility>

namespace banz::core::mme {

// Unset, empty, "1" and "on" are on; "0" and "off" are off; anything else stays on (a miss would fail the step).
inline bool parse_build_switch(const char* v) noexcept {
    if (v == nullptr) return true;
    return std::strcmp(v, "0") != 0 && std::strcmp(v, "off") != 0;
}

inline bool build_on_miss_from_env() noexcept {
    static const bool on = parse_build_switch(std::getenv("BANZ_CORE_MME_BUILD_ON_MISS"));
    return on;
}

enum class Source : uint8_t { kCache, kBuilt, kMissing };

struct Found {
    std::optional<ge::MmeDescriptorTemplate> tmpl;
    Source      source      = Source::kMissing;
    size_t      cache_index = 0u;  // the cache that held it (kCache)
    std::string why;               // kMissing: why there is none
};

// One shape's native build, validated; nullopt with `why` when the compiler or the check refuses it.
inline std::optional<ge::MmeDescriptorTemplate> build_template(const ge::MmeShapeKey& key,
                                                               const ge::NativeMmeOptions& opts, std::string* why) {
    ge::NativeMmeCompileResult res = ge::compile_gaudi2_mme_descriptor(key, opts);
    if (!res.ok) {
        if (why != nullptr) *why = "native build refused: " + res.error;
        return std::nullopt;
    }
    std::string check;
    if (!ge::validate_gaudi2_mme_desc(res.tmpl, &check, opts.single_engine_independent)) {
        if (why != nullptr) *why = "native build failed its check: " + check;
        return std::nullopt;
    }
    return std::move(res.tmpl);
}

// The shapes of a step's GEMMs, A [m, k] times B [n, k]: FP8 in and BF16 out, or BF16 in and `out`.
inline ge::MmeShapeKey fp8_shape(uint32_t m, uint32_t k, uint32_t n, uint32_t batch = 1u) noexcept {
    ge::MmeShapeKey key{};
    key.m = m, key.k = k, key.n = n, key.batch = batch;
    key.dtype     = ge::MmeDType::FP8_143;
    key.out_dtype = ge::MmeDType::BF16;
    key.trans_b   = 1u;
    return key;
}
inline ge::MmeShapeKey bf16_shape(uint32_t m, uint32_t k, uint32_t n, ge::MmeDType out, uint32_t batch = 1u,
                                  uint8_t trans_b = 1u) noexcept {
    ge::MmeShapeKey key{};
    key.m = m, key.k = k, key.n = n, key.batch = batch;
    key.dtype     = ge::MmeDType::BF16;
    key.out_dtype = out;
    key.trans_b   = trans_b;
    return key;
}

// Builds `key` with A, B and C in the memories named into `dst` (untouched on a refusal, the reason in `why`).
inline bool build_into(ge::MmeDescriptorTemplate& dst, const ge::MmeShapeKey& key, ge::MmeMemorySpace a,
                       ge::MmeMemorySpace b, ge::MmeMemorySpace c, std::string* why) {
    ge::NativeMmeOptions opts{};
    opts.mem_a = a;
    opts.mem_b = b;
    opts.mem_c = c;
    if (key.dtype == ge::MmeDType::FP8_143) opts.fp8_bias_a = opts.fp8_bias_b = 7u;
    std::optional<ge::MmeDescriptorTemplate> t = build_template(key, opts, why);
    if (t.has_value()) dst = std::move(*t);
    return t.has_value();
}

// Several at once, in their order; the first refusal ends it.
struct TemplateWant {
    ge::MmeShapeKey             key;
    ge::MmeMemorySpace          a, b, c;
    ge::MmeDescriptorTemplate*  to;
};
inline bool build_all(std::initializer_list<TemplateWant> wants, std::string* why) {
    for (const TemplateWant& w : wants) {
        if (!build_into(*w.to, w.key, w.a, w.b, w.c, why)) return false;
    }
    return true;
}

// "M=28 K=8192 N=256 dt=0" for log lines.
inline std::string shape_text(const ge::MmeShapeKey& key) {
    return "M=" + std::to_string(key.m) + " K=" + std::to_string(key.k) + " N=" + std::to_string(key.n) +
           " dt=" + std::to_string(static_cast<unsigned>(key.dtype));
}

// The shape's template: the first cache (nullptr entries skipped) that holds exactly `key`, else, with `build_on_miss`,
// a native build; else kMissing with the reason.
inline Found find_template(std::initializer_list<const ge::MmeDescriptorCache*> caches, const ge::MmeShapeKey& key,
                           bool build_on_miss, const ge::NativeMmeOptions& opts = {}) {
    Found  out;
    size_t i = 0u;
    for (const ge::MmeDescriptorCache* cache : caches) {
        std::optional<ge::MmeDescriptorTemplate> hit = cache != nullptr ? cache->lookup(key) : std::nullopt;
        if (hit.has_value() && hit->key == key) {
            out.tmpl        = std::move(hit);
            out.source      = Source::kCache;
            out.cache_index = i;
            return out;
        }
        ++i;
    }
    if (!build_on_miss) {
        out.why = "no loaded cache holds " + shape_text(key) + " and BANZ_CORE_MME_BUILD_ON_MISS is off";
        return out;
    }
    std::string why;
    out.tmpl = build_template(key, opts, &why);
    if (!out.tmpl.has_value()) {
        out.why = "no loaded cache holds " + shape_text(key) + "; " + why;
        return out;
    }
    out.source = Source::kBuilt;
    return out;
}

}  // namespace banz::core::mme
