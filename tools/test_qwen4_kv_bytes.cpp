// test_qwen4_kv_bytes: the KV bytes a token derived from models/qwen4_35b_a3b.json (banz/core/kv_token_bytes.hpp)
// against what the Qwen4 runner allocates at start (banz_qwen4_kv_arena.hpp, the sizes its state arena takes), with
// the arena's 256 byte alignment of every buffer. A wrong formula or a spec that drifts from the runner goes red.
#include "banz_qwen4_kv_arena.hpp"

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

namespace ka = banz_qwen4_p3::kv_arena;
namespace kc = banz::core;

int g_failed = 0;

void check(bool ok, const std::string& what) {
    if (!ok) ++g_failed;
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
}

// The runner's arena walk for its KV: per QSA layer K, K scales, V, V scales, each rounded up to the alignment.
uint64_t runner_kv_arena(uint64_t tokens) {
    uint64_t   off  = 0u;
    const auto take = [&off](uint64_t b) { off += (b + ka::kAlign - 1u) / ka::kAlign * ka::kAlign; };
    for (uint32_t i = 0u; i < ka::kQsaLayers; ++i) {
        take(ka::kQuantBytes * tokens);
        take(ka::kScaleBytes * tokens);
        take(ka::kQuantBytes * tokens);
        take(ka::kScaleBytes * tokens);
    }
    return off;
}

void check_spec_against_runner() {
    ge::ModelGraphSpec spec{};
    std::string        err;
    const std::string  path = std::string(BANZ_SCHED_SOURCE_DIR) + "/models/qwen4_35b_a3b.json";
    if (!ge::ModelGraphSpec::load_file(path, spec, &err)) return check(false, "the spec loads: " + err);
    const auto mix = kc::LayerList::of(spec, &err);
    check(mix.has_value() && *mix == banz::qwen4::kLayerMix, "the runner's layer mix is the description's " + err);
    kc::KvTokenBytes kv{};
    if (!kc::kv_token_bytes(spec, kv, err)) return check(false, "the spec has a KV layout: " + err);
    const kc::KvTokenBytes run = ka::token_bytes();
    check(kv.per_token() == run.per_token() && run.per_token() == 5280u,
          "a token: spec " + std::to_string(kv.per_token()) + " B, runner " + std::to_string(run.per_token()) +
              " B (10 layers x K and V x (256 packed + 8 FP32 scale))");
    for (const uint64_t tokens : std::vector<uint64_t>{1u, 3u, 31u, 128u, 4097u, 8u * 262144u}) {
        const uint64_t a = kv.arena_bytes(tokens, ka::kAlign);
        const uint64_t b = runner_kv_arena(tokens);
        check(a == b, std::to_string(tokens) + " tokens with the 256 B alignment: spec " + std::to_string(a) +
                          " B, runner " + std::to_string(b) + " B");
    }
    const kc::KvShape page = kc::kv_page_shape(kv, 128u, ka::slot_fixed_bytes());
    check(page.page_bytes == 128u * 5280u && page.kv_heads == 2u && page.slot_fixed_bytes == 64389120u,
          "the pool page: " + std::to_string(page.page_bytes) + " B for 128 tokens, 2 heads, " +
              std::to_string(page.slot_fixed_bytes) + " B of GDN state a chat");
}

void check_layouts() {
    uint32_t bits = 0u, group = 0u;
    check(kc::kv_dtype_bits("int4_symmetric_group256", bits, group) && bits == 4u && group == 256u, "group 256");
    check(kc::kv_dtype_bits("int4_symmetric_group32", bits, group) && bits == 4u && group == 32u, "group 32");
    check(kc::kv_dtype_bits("fp8_e4m3", bits, group) && bits == 8u && group == 0u, "fp8 has no scales");
    check(!kc::kv_dtype_bits("int4_symmetric_group", bits, group) && !kc::kv_dtype_bits("int4_symmetric_group2x", bits, group) &&
              !kc::kv_dtype_bits("pure3bit", bits, group),
          "no layout for a group without a number or an unknown dtype");
    check(kc::kv_scale_width("fp32") == 4u && kc::kv_scale_width("bf16") == 2u && kc::kv_scale_width("fp16") == 0u,
          "scale widths");
    ge::ModelGraphSpec spec{};
    spec.attention.num_key_value_heads = 2u;
    spec.attention.head_dim            = 256u;
    spec.layer_schedule.attention_layers = {3u, 7u};
    spec.kv_cache.dtype                  = "int4_symmetric_group32";
    kc::KvTokenBytes kv{};
    std::string      err;
    check(kc::kv_token_bytes(spec, kv, err) && kv.per_token() == 2u * 2u * (256u + 16u * 2u),
          "the default scale is BF16: group 32 of 512 values gives 16 scales of 2 B");
    spec.kv_cache.scale_dtype = "fp16";
    const bool fp16           = kc::kv_token_bytes(spec, kv, err);
    check(!fp16 && err.find("fp16") != std::string::npos, "an unknown scale: " + err);
    spec.kv_cache.scale_dtype = "fp32";
    spec.kv_cache.dtype       = "int4_symmetric_group384";
    const bool split          = kc::kv_token_bytes(spec, kv, err);
    check(!split && err.find("group 384") != std::string::npos, "a split group: " + err);
}

}  // namespace

int main() {
    check_spec_against_runner();
    check_layouts();
    std::printf("%s: %d failed\n", g_failed == 0 ? "PASS" : "FAIL", g_failed);
    return g_failed == 0 ? 0 : 1;
}
