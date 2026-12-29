// banz::binders op rules for the DeepSeek V4.1 kernels (kernels/src/banz_dsv4*_*.c).
// Thin registration wrapper over engine/src/core/tpc_arg_bind_core_mla.cpp.
#include "tpc_arg_bind_rule.hpp"

#include "banz/dsv41_kv_quant.hpp"

namespace banz::binders::detail {

void bind_core_mla_swiglu_q32(Rule& r, uint32_t shared_inter);
void bind_core_mla_hc_norm_q32(Rule& r);
void bind_core_mla_router_f32(Rule& r);
void bind_core_mla_ngram_gate(Rule& r);
void bind_core_mla_moe_combine(Rule& r);
void bind_core_mla_argmax_part(Rule& r);
void bind_core_mla_hc_mixes(Rule& r);
void bind_core_mla_moe_slots(Rule& r);
void bind_core_mla_csa_pool(Rule& r);
void bind_core_mla_kv_write(Rule& r, uint32_t block_tokens);

namespace {

constexpr uint32_t kSharedInter1214 = 2304u;

void rule_dsv4_swiglu_q32(Rule& r) { bind_core_mla_swiglu_q32(r, kSharedInter1214); }
void rule_dsv41_kv_write(Rule& r) { bind_core_mla_kv_write(r, ge::kDsv41KvBlockTokens); }

}  // namespace

void register_dsv4_rules(std::map<std::string, RuleFn, std::less<>>& t) {
    t["banz_dsv41_csa_pool_f32"]    = bind_core_mla_csa_pool;
    t["banz_dsv41_kv_write_bf16"]   = rule_dsv41_kv_write;
    t["banz_dsv4_hc_mixes_f32"]     = bind_core_mla_hc_mixes;
    t["banz_dsv4_moe_slots_f32"]    = bind_core_mla_moe_slots;
    t["banz_dsv4_swiglu_q32_bf16"]  = rule_dsv4_swiglu_q32;
    t["banz_dsv4_hc_norm_q32_bf16"] = bind_core_mla_hc_norm_q32;
    t["banz_dsv4_router_f32"]       = bind_core_mla_router_f32;
    t["banz_dsv4_engram_gate_bf16"] = bind_core_mla_ngram_gate;
    t["banz_dsv4_moe_combine_f32"]  = bind_core_mla_moe_combine;
    t["banz_dsv4_argmax_part_f32"]  = bind_core_mla_argmax_part;
}

}  // namespace banz::binders::detail
