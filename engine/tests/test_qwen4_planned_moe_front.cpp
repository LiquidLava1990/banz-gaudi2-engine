// The front of the Qwen4 MoE FFN (router scores, expert pick, shared expert, input quant) planned from the graph spec
// (Qwen4DirectConfig::planned_moe_front_spec, BANZ_QWEN4_PLANNED_MOE_FRONT) in place of the hand written launches of
// tools/banz_qwen4_direct_decode.hpp. Host only, on the CPU mock backend with the banks of the direct decode test.
//   Off by default. On: every step shape builds the same launch list as off, field by field with its waits and slots (the
//       mock's images do not show those), and stages the same images; the planned launches are counted (6 a layer, 5 with
//       the joined GEMM), so a switch that does nothing cannot pass.
//   Shapes: the 88 of the chain hash proof (qwen4_step_shapes.hpp), each with the router and shared GEMMs apart and joined.
//   The comparison sees a fault: one wait bit or one address changed in a planned launch is found.
//   Refused at init, naming the reason: a spec that does not load, a spec of another top k, a build form it does not plan.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#define main qwen4_direct_decode_test_main
#include "test_qwen4_direct_decode.cpp"
#undef main
#pragma GCC diagnostic pop

#include "qwen4_step_shapes.hpp"

#include "banz/kernel_binders.hpp"

#include <array>
#include <cstdio>
#include <fstream>
#include <functional>
#include <sstream>

namespace {

struct Staged {
    bool                 ok = false;
    std::string          error;
    std::vector<uint8_t> tpc, mme;
    std::vector<::ge::ChainOpSpec>           list;   // the last chain handed to the compiler
    std::vector<::ge::MmeDescriptorTemplate> tmpls;  // the template each launch of `list` pointed at
    uint64_t             planned = 0u;
};

using Range = ::ge::ChainOpSpec::MmeVaRange;

bool same_ranges(const std::array<Range, 4>& a, const std::array<Range, 4>& b) {
    for (size_t i = 0u; i < a.size(); ++i) {
        if (a[i].lo != b[i].lo || a[i].hi != b[i].hi) return false;
    }
    return true;
}

bool same_order(const ::ge::ChainOpSpec& a, const ::ge::ChainOpSpec& b) {
    return a.engine_group == b.engine_group && a.kind == b.kind && a.wait_before == b.wait_before &&
           a.signal_after == b.signal_after && a.tpc_start_engine == b.tpc_start_engine && a.flags == b.flags &&
           a.signal_sob_slot == b.signal_sob_slot && a.wait_sob_mask == b.wait_sob_mask;
}

bool same_tpc(const ::ge::TpcLaunchParams& a, const ::ge::TpcLaunchParams& b) {
    return a.kernel_text_hbm_va == b.kernel_text_hbm_va && a.code_hash == b.code_hash && a.small_vlm == b.small_vlm &&
           a.wr_rate_limit_rst_token == b.wr_rate_limit_rst_token && banz::binders::packed_blob(a) == banz::binders::packed_blob(b);
}

bool same_mme(const ::ge::ChainOpSpec& a, const ::ge::ChainOpSpec& b) {
    return a.mme_addr_a == b.mme_addr_a && a.mme_addr_b == b.mme_addr_b && a.mme_addr_c == b.mme_addr_c &&
           a.mme_addr_cout1 == b.mme_addr_cout1 && a.mme_b2b_read_count == b.mme_b2b_read_count &&
           a.mme_b2b_write_count == b.mme_b2b_write_count && a.mme_b2b_footprint_valid == b.mme_b2b_footprint_valid &&
           same_ranges(a.mme_b2b_reads, b.mme_b2b_reads) && same_ranges(a.mme_b2b_writes, b.mme_b2b_writes);
}

// The first launch in which the two lists differ; their common size when they are equal.
size_t first_difference(const Staged& a, const Staged& b) {
    size_t i = 0u;
    while (i < a.list.size() && i < b.list.size() && same_order(a.list[i], b.list[i]) &&
           same_tpc(a.list[i].tpc, b.list[i].tpc) && same_mme(a.list[i], b.list[i]) && a.tmpls[i] == b.tmpls[i]) {
        ++i;
    }
    return i;
}

void keep(const std::vector<::ge::ChainOpSpec>& ops, Staged& out) {
    out.list = ops;
    out.tmpls.clear();
    for (const auto& op : ops) out.tmpls.push_back(op.mme_tmpl != nullptr ? *op.mme_tmpl : ::ge::MmeDescriptorTemplate{});
}

void expect(bool ok, const std::string& what) {
    ok ? ++g_passed : ++g_failed;
    if (!ok) std::fprintf(stderr, "FAIL: %s\n", what.c_str());
}

// The synthetic bank leaves the shared SwiGLU kernel out; the hand written launch then names address 0, the planned
// one is refused.
Qwen4KernelBank with_swiglu(Qwen4KernelBank kb) {
    kb.swiglu_bf16.hbm_va    = 0x000010002E050000ULL;
    kb.swiglu_bf16.code_hash = 0x55555555ULL;
    return kb;
}

// The router and shared gate/up weights of every layer side by side, and the bank with the one GEMM over both.
void join_weights(const Qwen4DirectDims& d, std::vector<Qwen4LayerWeights>& layers, Qwen4MmeBank& bank, uint32_t rows) {
    for (auto& lw : layers) lw.sh_gate_up_va = lw.router_w_va + 2ULL * d.hidden_size * d.moe_num_experts;
    bank.router_shared = make_synthetic_mme_tmpl(rows, d.hidden_size, d.moe_num_experts + 2u * d.shared_inter);
    bank.router_shared.key.trans_b = 1u;
}

Staged stage(const SyntheticFusedSpecFixture& fx, const HashCase& c, bool joined, const std::string& spec) {
    Staged                         out;
    Qwen4DirectDims                dims   = fx.dims;
    std::vector<Qwen4LayerWeights> layers = fx.layers;
    Qwen4KernelBank                kb     = with_swiglu(fx.kb);
    if (c.any_slot) make_any_slot(fx, dims, layers, kb, c.max_rows);
    std::unordered_map<uint32_t, Qwen4MmeBank> banks{{c.bucket, fx.make_mme(c.bucket, false)}};
    if (c.prewarm != 0u) banks.emplace(c.prewarm, fx.make_mme(c.prewarm, false));
    if (joined) {
        for (auto& [rows, bank] : banks) join_weights(fx.dims, layers, bank, rows);
    }
    Qwen4DirectBackend backend = Qwen4DirectBackend::make_cpu_mock();
    backend.compile_fn         = [&out, inner = backend.compile_fn](const std::vector<::ge::ChainOpSpec>& ops,
                                                            const ::ge::ChainBuildOptions& opts,
                                                            ::ge::CompiledChainImages& image, std::string* err) {
        keep(ops, out);
        return inner(ops, opts, image, err);
    };
    Qwen4DirectConfig cfg      = hash_config(c.fused, c.max_rows);
    cfg.planned_moe_front_spec = spec;
    Qwen4DirectDecodeEngine engine;
    if (!engine.init(cfg, dims, backend, kb, banks, layers, fx.ws, {c.prewarm != 0u ? c.prewarm : c.bucket}, &out.error)) {
        return out;
    }
    const Qwen4StepRequest req = c.make();
    if (!engine.can_handle_request(req) || !engine.try_step(req, nullptr, &out.error)) return out;
    const Qwen4DirectBucketState* bs = engine.bucket_state(req.chain_key());
    if (bs == nullptr || !bs->full_chain.valid) return out;
    const PatchedHostEcbChain& ch = bs->full_chain;
    out.tpc.assign(ch.tpc_host_ptr, ch.tpc_host_ptr + ch.tpc_bytes());
    out.mme.assign(ch.mme_host_ptr, ch.mme_host_ptr + ch.mme_bytes());
    out.planned = engine.planned_launches();
    out.ok      = true;
    return out;
}

// One shape off against on; true when it builds a chain. A shape the engine refuses is refused with the switch too.
bool check_case(const SyntheticFusedSpecFixture& fx, const HashCase& c, bool joined, const std::string& spec) {
    const std::string name = c.name + (joined ? " joined" : "");
    const Staged      off  = stage(fx, c, joined, "");
    const Staged      on   = stage(fx, c, joined, spec);
    expect(off.ok == on.ok, name + ": built or refused as without the switch: " + off.error + " | " + on.error);
    expect(off.planned == 0u, name + ": off plans no launch");
    if (!off.ok || !on.ok) return false;
    const uint64_t each = uint64_t(joined ? 5u : 6u) * fx.dims.num_layers;
    expect(on.planned >= each && on.planned % each == 0u, name + ": planned launches " + std::to_string(on.planned));
    expect(on.list.size() == off.list.size(), name + ": the same launch count");
    const size_t differ = first_difference(off, on);
    expect(differ == off.list.size(), name + ": launch " + std::to_string(differ) + " differs");
    expect(on.tpc == off.tpc && on.mme == off.mme, name + ": images byte equal");
    return true;
}

void check_shapes(const SyntheticFusedSpecFixture& fx, const std::string& spec) {
    size_t built = 0u, all = 0u;
    for (const HashCase& c : hash_cases(fx)) {
        for (const bool joined : {false, true}) {
            built += check_case(fx, c, joined, spec) ? 1u : 0u;
            ++all;
        }
    }
    std::printf("%zu shapes, %zu build a chain\n", all, built);
    expect(all == 176u && built == 160u, "88 shapes twice, 80 of them built");
}

void check_faults_seen(const SyntheticFusedSpecFixture& fx) {
    const Staged good = stage(fx, hash_cases(fx).front(), false, "");
    expect(good.ok, good.error);
    size_t at = 0u;
    while (at < good.list.size() && good.list[at].tpc.kernel_text_hbm_va != fx.kb.router_topk_fast.hbm_va) ++at;
    if (at == good.list.size()) return expect(false, "the chain has a top k launch");
    Staged wait = good, slot = good, addr = good;
    wait.list[at].wait_sob_mask ^= 1u << 16u;
    slot.list[at].signal_sob_slot ^= 1u;
    addr.list[at].tpc.tensors[2].base_addr_low += 0x100u;
    expect(first_difference(good, wait) == at, "one wrong wait bit is found");
    expect(first_difference(good, slot) == at, "one wrong slot is found");
    expect(first_difference(good, addr) == at, "one wrong address is found");
}

Qwen4DirectConfig planned_config(const std::string& spec) {
    Qwen4DirectConfig cfg      = hash_config(false, kNarrowMaxRows);
    cfg.planned_moe_front_spec = spec;
    return cfg;
}

std::string init_error(const SyntheticFusedSpecFixture& fx, const Qwen4DirectConfig& cfg) {
    std::unordered_map<uint32_t, Qwen4MmeBank> banks{{1u, fx.make_mme(1u, false)}};
    Qwen4DirectDecodeEngine                    engine;
    std::string                                err;
    return engine.init(cfg, fx.dims, Qwen4DirectBackend::make_cpu_mock(), fx.kb, banks, fx.layers, fx.ws, {1u}, &err)
               ? std::string("accepted")
               : err;
}

void check_refusals(const SyntheticFusedSpecFixture& fx, const std::string& spec) {
    CHECK(std::getenv("BANZ_QWEN4_PLANNED_MOE_FRONT") != nullptr || Qwen4DirectConfig{}.planned_moe_front_spec.empty(),
          "off by default");
    CHECK(init_error(fx, planned_config("/nonexistent/spec.json")).find("/nonexistent/spec.json") != std::string::npos,
          "a spec that does not load is named");
    std::stringstream text;
    text << std::ifstream(spec).rdbuf();
    std::string       other = text.str();
    const std::string key   = "\"num_experts_per_tok\": 8";
    CHECK(other.find(key) != std::string::npos, "the spec names its top k");
    other.replace(other.find(key), key.size(), "\"num_experts_per_tok\": 4");
    const std::string path = "planned_moe_front_top4.json";
    std::ofstream(path) << other;
    const std::string top4 = init_error(fx, planned_config(path));
    std::remove(path.c_str());
    CHECK(top4.find("top k") != std::string::npos, ("a spec of another top k is refused, got: " + top4).c_str());
    Qwen4DirectConfig diet = planned_config(spec);
    diet.op_diet_row3      = true;
    CHECK(init_error(fx, diet).find("BANZ_QWEN4_DD_ROW3") != std::string::npos, "the fused row 3 form is refused");
    Qwen4DirectConfig fp8 = planned_config(spec);
    fp8.dense_fp8_mme     = true;
    CHECK(init_error(fx, fp8).find("FP8") != std::string::npos, "the dense FP8 form is refused");
    ++g_passed;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::printf("usage: test_qwen4_planned_moe_front REPO_ROOT\n");
        return 2;
    }
    const std::string               spec = std::string(argv[1]) + "/models/qwen4_35b_a3b.json";
    const SyntheticFusedSpecFixture fx(false);
    check_shapes(fx, spec);
    check_faults_seen(fx);
    check_refusals(fx, spec);
    std::printf("test_qwen4_planned_moe_front: %d passed, %d failed\n", g_passed, g_failed);
    return g_failed == 0 ? 0 : 1;
}
