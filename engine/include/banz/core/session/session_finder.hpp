// SPDX-License-Identifier: Apache-2.0
#pragma once
// BANZ_CORE_FINITE_FINDER on a rank's step plan, any model: which arena buffers and weights feed one layer's route
// (banz/core/finite_finder.hpp does the reading and the report). The model gives the names (FinderNames) and the matrices
// of its two mixing stages (`Rank::hc_mixes_mme`). Header only.
#include "banz/activation_plan.hpp"
#include "banz/core/finite_finder.hpp"
#include "banz/step_executor.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace banz::core::session {

struct FinderNames {
    const char*                route;       // the route's op
    std::array<const char*, 2> stages;      // each mixing stage's parameters, up to their name
    std::array<const char*, 2> mixes;       // the stages' matrix jobs
    const char*                gate;        // the router's weight
    const char*                router_out;  // its output's buffer
};

inline uint32_t finder_value_bytes(ge::TpcTensorDataType t) noexcept {
    return t == ge::kTpcDtBf16 ? 2u : t == ge::kTpcDtFp32 ? 4u : 0u;
}

// The bf16 and f32 buffers the step's launches up to layer `lid`'s route write in that layer (and, for the first
// layer, before it), each at its last write; `route` is the route's place in the step, 0 when the layer has none.
inline std::vector<finite::Tensor> finder_buffers(const act::ActivationPlan& plan, const StepExecTrace& trace, uint64_t arena,
                                                  int32_t lid, bool first_layer, const char* route_op, uint32_t& route) {
    std::vector<finite::Tensor> out;
    route = 0u;
    for (uint32_t k = 0u; k < trace.ops.size() && k < plan.records.size(); ++k) {
        const OpDispatchRecord& op = trace.ops[k];
        if (op.layer_idx != lid && !(first_layer && op.layer_idx == -1)) continue;
        if (op.op_name == route_op) return (route = k, out);
        for (const act::ParamBinding& p : plan.records[k].params) {
            if ((p.role != act::Role::Out && p.role != act::Role::InOut) || p.buffer >= plan.buffers.size()) continue;
            const act::PlannedBuffer& b = plan.buffers[p.buffer];
            std::erase_if(out, [&](const finite::Tensor& t) { return t.name == b.name; });
            if (const uint32_t v = finder_value_bytes(b.dtype)) out.push_back({b.name, arena + b.offset, b.bytes, v, k});
        }
    }
    return {};
}

// The f32 numbers of the layer's two mixing stages: 3 scales and `mixes` bases each.
template <class Addrs>
void finder_stage_weights(const Addrs& addrs, const FinderNames& names, int32_t lid, uint32_t mixes, std::vector<finite::Tensor>& out) {
    for (const char* stage : names.stages) {
        const std::string op = "L" + std::to_string(lid) + "." + stage;
        for (const auto& [name, count] : {std::pair<const char*, uint32_t>{"scale", 3u}, {"base", mixes}}) {
            const auto it = addrs.params.find(op + name);
            if (it != addrs.params.end()) out.push_back({"weight " + it->first, it->second, count * 4ull, 4u, 0u});
        }
    }
}

// What the step guard calls when it trips; empty while the switch is off. Reads the layer's tensors up to its route and
// the weights behind them, and logs which of them went bad first. `copy(card, va, dst, bytes, err)` reads the card.
template <class R, class D, class Copy>
std::function<void(int32_t)> finite_finder_hook(R& r, const D& d, uint64_t arena, const FinderNames& names, Copy copy) {
    if (!finite::finder_on()) return {};
    finite::say_finder_on(stderr);
    return [&r, &d, arena, &names, copy](int32_t lid) {
        const auto&    plan  = d.activation_plan();
        const uint32_t h     = d.graph().spec().hidden_size;
        uint32_t       route = 0u;
        auto all = finder_buffers(plan, d.trace(), arena, lid, lid == int32_t(r.cfg->first), names.route, route);
        std::vector<finite::Tensor> w;
        finder_stage_weights(r.addrs, names, lid, r.hc_mixes_mme.model_mixes, w);
        for (const char* name : names.mixes) {
            const auto* e = r.hc_mixes_mme.find(lid, name);
            if (e != nullptr) w.push_back({"weight " + e->param_key, e->weight_bf16_va, uint64_t(e->mixes) * e->width * 2u, 2u, 0u});
        }
        const std::string layer = "L" + std::to_string(lid) + ".";
        const auto        gate  = r.addrs.op_weight_vas.find(layer + names.gate);
        const auto*       logit = plan.find(layer + names.router_out);
        if (gate != r.addrs.op_weight_vas.end() && logit != nullptr) {
            w.push_back({"weight " + gate->first, gate->second, uint64_t(logit->row_elems) * h * 2u, 2u, 0u});
        }
        all.insert(all.begin(), w.begin(), w.end());
        const auto read = [&r, &copy](uint64_t va, void* dst, uint64_t n, std::string* e) {
            return copy(r.card.dev(), va, dst, size_t(n), e);
        };
        const std::string where = "rank " + std::to_string(r.rank) + " layer " + std::to_string(lid) + " rows " +
                                  std::to_string(d.rows());
        for (const std::string& line : finite::find_bad(all, route, read, where)) std::fprintf(stderr, "%s\n", line.c_str());
    };
}

}  // namespace banz::core::session
