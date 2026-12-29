#include "banz/core/chain/moe_front_job.hpp"

#include "banz/core/chain/launch_fields.hpp"
#include "banz/core/chain/route_bucket.hpp"

#include <algorithm>
#include <iterator>

namespace banz::core::chain {
namespace {

using act::ParamRoute;
using act::Role;

ParamRoute in(const char* param, const char* buffer, uint32_t col = 0u, uint32_t width = 0u) {
    return ParamRoute{param, buffer, Role::In, col, width};
}
ParamRoute out(const char* param, const char* buffer) { return ParamRoute{param, buffer, Role::Out}; }
ParamRoute weight(const char* param) { return ParamRoute{param, "", Role::Weight}; }
act::RouteFact u32(const char* name, uint32_t v) { return {name, static_cast<double>(v), false}; }
act::RouteFact f32(const char* name, double v) { return {name, v, true}; }

void route_scores(const ::ge::MoeSpec& moe, bool joined, act::RouteTable& t) {
    if (joined) {
        t.ops.push_back({"router_shared_up", "", {in("A", "ffn_in"), out("C", "router_shared")}});
    } else {
        t.ops.push_back({"router_scores", "", {in("A", "ffn_in"), out("C", "router_logits")}});
        t.ops.push_back({"shared_gate_up", "", {in("A", "ffn_in"), out("C", "shared_gu")}});
    }
    const uint32_t   experts = moe.n_routed_experts;
    const ParamRoute scores  = joined ? in("logits", "router_shared", 0u, experts) : in("logits", "router_logits");
    t.ops.push_back({"router_pick", ::ge::kMoeFrontPickKernel,
                     {scores, weight("correction_bias"), out("topk_ids", "topk_ids"),
                      out("topk_weights", "topk_weights"), out("expert_hist", "expert_hist")},
                     {u32("scoring_mode", moe.scoring_func == "sigmoid" ? 1u : 0u),
                      u32("renormalize", moe.norm_topk_prob ? 1u : 0u), u32("has_bias", moe.use_routing_bias ? 1u : 0u),
                      f32("routed_scale", moe.routed_scaling_factor), u32("n_group", 0u), u32("topk_group", 0u)}});
}

void route_shared(const ::ge::ModelGraphSpec& spec, bool joined, act::RouteTable& t) {
    const uint32_t   experts = spec.ffn.moe.n_routed_experts;
    const ParamRoute gu      = joined ? in("gate_up", "router_shared", experts, 2u * ::ge::moe_shared_width(spec.ffn.moe))
                                      : in("gate_up", "shared_gu");
    t.ops.push_back({"shared_act", ::ge::kMoeFrontActKernel, {gu, out("output", "shared_act")},
                     {f32("alpha", spec.ffn.swiglu_alpha), f32("limit", spec.ffn.swiglu_limit)}});
    t.ops.push_back({"shared_down", "", {in("A", "shared_act"), out("C", "shared_out")}});
}

}  // namespace

bool moe_front_job(const ::ge::ModelGraphSpec& spec, uint32_t rows, bool joined, JobSpec& out_job, std::string* err) {
    const ::ge::MoeSpec& moe  = spec.ffn.moe;
    const auto           fail = [&](const std::string& why) {
        if (err != nullptr) *err = "moe front (" + spec.model_id + "): " + why;
        return false;
    };
    if (!moe.enabled || moe.n_routed_experts == 0u) return fail("the spec has no routed experts");
    if (moe.n_shared_experts == 0u) return fail("the spec has no shared expert");
    if (moe.scoring_func != "softmax" && moe.scoring_func != "sigmoid") return fail("scoring_func " + moe.scoring_func);
    out_job          = JobSpec{};
    out_job.name     = "moe_front";
    out_job.rows     = rows;
    out_job.lowering = joined ? ::ge::LayerJob::kMoeFrontJoined : ::ge::LayerJob::kMoeFront;
    out_job.entry    = {"ffn_in"};
    route_scores(moe, joined, out_job.routes);
    out_job.routes.ops.push_back({"input_quant", ::ge::kMoeFrontQuantKernel,
                                  {in("t_in", "ffn_in"), weight("t_weight"), out("t_out_f8", "ffn_in_f8"),
                                   out("t_scales", "ffn_in_scale")}});
    route_shared(spec, joined, out_job.routes);
    for (const act::OpRoute& r : out_job.routes.ops) out_job.ops.push_back(r.op);
    return true;
}

const char* route_bucket_refusal(const RouteBucketAsk& a) noexcept {
    if (a.rows == 0u || a.rows > a.bucket_rows || a.bucket_rows > kRouteBucketMaxRows) return "rows";
    if (a.top_k == 0u || a.top_k > kRouteBucketMaxTopK) return "picks a row";
    if (a.n_local == 0u || a.n_local > kRouteBucketMaxExpert) return "experts";
    if (a.world == 0u || a.rank >= a.world) return "cards";
    if (a.cap == 0u || a.heights == 0u || a.heights > 0x7Fu) return "heights";
    const uint64_t picks = uint64_t(a.bucket_rows) * a.top_k * 4u;
    const uint64_t rows  = uint64_t(a.cap) * 4u;
    const uint64_t line  = uint64_t(route_bucket_line(a.n_local)) * 4u;
    const struct { uint64_t va, bytes; } spans[] = {
        {a.ids_va, picks}, {a.w_va, picks},  {a.last_va, line}, {a.plan_va, line * kRouteLines},
        {a.tok_va, rows},  {a.rw_va, rows},  {a.exp_va, rows},  {a.row_va, picks}};
    for (size_t i = 0u; i < std::size(spans); ++i) {
        if (spans[i].va == 0u) return "a table without an address";
        for (size_t j = 0u; j < i; ++j) {
            if (spans[i].va < spans[j].va + spans[j].bytes && spans[j].va < spans[i].va + spans[i].bytes) {
                return "two tables in one place";
            }
        }
    }
    return nullptr;
}

::ge::TpcLaunchParams route_bucket_launch(const RouteBucketCode& code, const RouteBucketAsk& a) {
    using ::ge::make_tpc_tensor_2d;
    const uint32_t        line = route_bucket_line(a.n_local);
    ::ge::TpcLaunchParams p{};
    put_kernel(p, code.va, code.hash, code.small_vlm);
    p.tensors = {make_tpc_tensor_2d(a.ids_va, ::ge::kTpcDtInt32, a.top_k, a.bucket_rows),
                 make_tpc_tensor_2d(a.w_va, ::ge::kTpcDtFp32, a.top_k, a.bucket_rows),
                 make_tpc_tensor_2d(a.last_va, ::ge::kTpcDtInt32, line, 1u),
                 make_tpc_tensor_2d(a.plan_va, ::ge::kTpcDtInt32, line, kRouteLines),
                 make_tpc_tensor_2d(a.tok_va, ::ge::kTpcDtInt32, a.cap, 1u),
                 make_tpc_tensor_2d(a.rw_va, ::ge::kTpcDtFp32, a.cap, 1u),
                 make_tpc_tensor_2d(a.exp_va, ::ge::kTpcDtInt32, a.cap, 1u),
                 make_tpc_tensor_2d(a.row_va, ::ge::kTpcDtInt32, a.top_k, a.bucket_rows)};
    p.srfs    = {a.rows, a.top_k, a.n_local, a.rank, a.world, a.cap, a.heights, a.seq};
    return p;
}

}  // namespace banz::core::chain
