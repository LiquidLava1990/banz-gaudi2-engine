// banz::binders op rules for the DeepSeek V4.1 1214 MoE expand/dispatch/rgemv/vmoe kernels.
// Thin registration wrapper over engine/src/core/tpc_arg_bind_core_moe.cpp.
#include "tpc_arg_bind_rule.hpp"

namespace banz::binders::detail {

void bind_core_moe_fp8b32_expand(Rule& r);
void bind_core_moe_dispatch(Rule& r, const char* fallback_hint);
void bind_core_moe_fp4_rgemv(Rule& r);
void bind_core_moe_fp4b32_expand(Rule& r);
void bind_core_moe_active_plan(Rule& r);
void bind_core_moe_mxfp4_vmoe(Rule& r);

namespace {

void rule_dsv4_moe_dispatch(Rule& r) {
    bind_core_moe_dispatch(r, "boot it with BANZ_DSV41_KERNEL_MODE=unpack_sram");
}

}  // namespace

void register_dsv4_moe_rules(std::map<std::string, RuleFn, std::less<>>& t) {
    t["banz_dsv4_fp8b32_expand_bf16"]  = bind_core_moe_fp8b32_expand;
    t["banz_dsv4_moe_dispatch_i32"]    = rule_dsv4_moe_dispatch;
    t["banz_dsv4_fp4_rgemv_bf16"]      = bind_core_moe_fp4_rgemv;
    t["banz_dsv4_fp4b32_expand_bf16"]  = bind_core_moe_fp4b32_expand;
    t["banz_dsv4_moe_active_plan_i32"] = bind_core_moe_active_plan;
    t["banz_dsv4_mxfp4_vmoe_bf16"]     = bind_core_moe_mxfp4_vmoe;
    t["banz_dsv4_mxfp4_vmoe_f8"]       = bind_core_moe_mxfp4_vmoe;
}

}  // namespace banz::binders::detail
