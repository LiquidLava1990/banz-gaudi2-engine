#include "banz/core/chain/planned_job.hpp"

#include "banz/kernel_binders.hpp"
#include "banz/mme_cache.hpp"

#include <algorithm>
#include <utility>

namespace banz::core::chain {
namespace {

constexpr uint32_t kTpcSlots = 16u;
constexpr uint32_t kMmeSlots = 8u;

bool fail(std::string* err, const std::string& why) {
    if (err != nullptr) *err = why;
    return false;
}

// "L3.topk_ids" -> "topk_ids"; step wide names stay whole.
std::string_view local_name(std::string_view buffer) noexcept {
    const size_t dot = buffer.find('.');
    return (dot == std::string_view::npos || buffer.substr(0, dot) == "step") ? buffer : buffer.substr(dot + 1u);
}

bool compile_graph(const ::ge::ModelGraphSpec& spec, const JobSpec& job, ::ge::LayerGraph& graph, std::string* err) {
    ::ge::CompileOptions opts = ::ge::CompileOptions::for_cpu_dry_run(job.cards, 0u);
    opts.batch_rows           = job.rows;
    opts.layer_job            = job.lowering;
    for (uint32_t l = 0u; l < spec.num_hidden_layers && opts.layer_ids.empty(); ++l) {
        if (spec.is_moe_layer(l)) opts.layer_ids = {l};
    }
    if (opts.layer_ids.empty()) return fail(err, "the spec has no expert layer");
    ::ge::CompileVerificationReport rep{};
    if (::ge::LayerGraph::compile(spec, opts, graph, &rep) && rep.ok) return true;
    return fail(err, "graph compile: " + (rep.errors.empty() ? std::string("refused") : rep.errors.front()));
}

StepExecTrace plan_step(const ::ge::LayerGraph& graph, uint32_t rows, uint32_t cards) {
    ::ge::MmeDescriptorCache mme;
    ::ge::TpcKernelRegistry  tpc;
    ::ge::SramArena          sram(::ge::kSyntheticCpuSramBaseAddr);
    StepExecConfig           cfg{};
    cfg.world_size = cards;
    const StepExecutor exec(graph, mme, tpc, sram, cfg);
    StepRequest        req{};
    req.step_id             = 1u;
    req.decode_rows         = rows;
    req.max_concurrent_seqs = rows;
    return exec.compile_step_plan(req);
}

bool same_job(const ::ge::MmeShapeKey& want, const ::ge::MmeShapeKey& got) noexcept {
    return got.m >= want.m && got.k == want.k && got.n == want.n && got.dtype == want.dtype &&
           got.out_dtype == want.out_dtype && got.trans_a == want.trans_a && got.trans_b == want.trans_b &&
           got.batch == want.batch && got.a_pitch() == want.a_pitch() && got.c_pitch() == want.c_pitch();
}

std::string shape_text(const ::ge::MmeShapeKey& s) {
    const auto n = [](auto v) { return std::to_string(static_cast<uint32_t>(v)); };
    return n(s.m) + " x " + n(s.k) + " x " + n(s.n) + " (types " + n(s.dtype) + " to " + n(s.out_dtype) + ", transposed " +
           n(s.trans_a) + n(s.trans_b) + ", batch " + n(s.batch) + ", pitches " + n(s.a_pitch()) + " " + n(s.c_pitch()) + ")";
}

// One row has no second dimension to step, as the chain's tensor makers write it (tpc_tensor_2d_strided); the plan's
// column views always name it.
void drop_single_row_dims(act::ActivationPlan& plan) {
    for (auto& rec : plan.records) {
        for (act::ParamBinding& pb : rec.params) {
            if (pb.view && pb.view->last_dim == 1u && pb.view->size[1] == 1u) pb.view->last_dim = 0u;
        }
    }
}

bool writes(act::Role r) noexcept { return r == act::Role::Out || r == act::Role::InOut; }
bool reads(act::Role r) noexcept { return r != act::Role::Out && r != act::Role::Weight && r != act::Role::External; }

}  // namespace

// One emit call: the plan placed at the engine's buffers, the launches so far and what they touch.
struct PlannedJob::Emission {
    const JobPorts&                ports;
    act::ActivationPlan            plan;  // offsets are the engine's addresses
    std::vector<LaunchTouch>       touched;
    std::vector<::ge::ChainOpSpec> ops;
    JobWaits                       made;

    // The ranges `rec` reads and writes; `pad` more bytes for a matrix launch of padded rows.
    LaunchTouch touch(const OpDispatchRecord& rec, const ::ge::MmeDescriptorTemplate* tmpl) const {
        LaunchTouch t;
        t.known = true;
        for (const act::ParamBinding& pb : plan.records[rec.dispatch_idx].params) {
            if (pb.role == act::Role::Weight || pb.role == act::Role::External) continue;
            const uint64_t      base = plan.buffers[pb.buffer].offset;
            const uint64_t      lo   = base + (pb.view ? pb.view->va : 0u);
            uint64_t            hi   = base + pb.span;
            if (tmpl != nullptr) hi = lo + (hi - lo) / std::max(1u, rec.mme_shape.m) * tmpl->key.m;
            if (reads(pb.role)) t.reads.push_back({lo, hi});
            if (writes(pb.role)) t.writes.push_back({lo, hi});
        }
        return t;
    }

    // Takes the launch's slot and its waits, and notes what it makes.
    std::pair<uint32_t, int32_t> order(const OpDispatchRecord& rec, const ::ge::MmeDescriptorTemplate* tmpl) {
        const bool     mme  = tmpl != nullptr;
        LaunchTouch    t    = touch(rec, tmpl);
        const uint32_t wait = wait_mask(touched, t.reads, t.writes, true);
        const int32_t  slot = ports.slot(mme);
        t.bit               = mme ? mme_sob_bit(static_cast<uint32_t>(slot)) : tpc_sob_bit(static_cast<uint32_t>(slot));
        for (const act::ParamBinding& pb : plan.records[rec.dispatch_idx].params) {
            if (writes(pb.role)) made[std::string(local_name(plan.buffers[pb.buffer].name))] = t.bit;
        }
        touched.push_back(std::move(t));
        return {wait, slot};
    }
};

std::unique_ptr<PlannedJob> PlannedJob::make(const ::ge::ModelGraphSpec& spec, const JobSpec& job, std::string* err) {
    std::unique_ptr<PlannedJob> out(new PlannedJob());
    std::string                 why;
    if (out->plan(spec, job, &why)) return out;
    fail(err, "planned job " + job.name + " (" + spec.model_id + "): " + why);
    return nullptr;
}

bool PlannedJob::plan(const ::ge::ModelGraphSpec& spec, const JobSpec& job, std::string* err) {
    name_  = job.name;
    entry_ = job.entry;
    if (job.rows == 0u || job.ops.empty()) return fail(err, "no rows or no records named");
    if (!compile_graph(spec, job, graph_, err)) return false;
    const StepExecTrace step = plan_step(graph_, job.rows, job.cards);
    if (!step.errors.empty()) return fail(err, "step plan: " + step.errors.front());
    if (!select(step, job, err)) return false;
    act::RouteTable   routes = job.routes;
    const std::string layer  = "L" + std::to_string(trace_.ops.front().layer_idx) + ".";
    for (const std::string& b : entry_) routes.step_inputs.push_back({"", layer + b, act::Role::StepIn});
    act::PlanInput in{};
    in.graph            = &graph_;
    in.trace            = &trace_;
    in.routes           = &routes;
    in.seqs             = job.rows;
    in.hidden           = spec.hidden_size;
    in.require_complete = true;
    if (!act::build_activation_plan(in, plan_, err)) return false;
    drop_single_row_dims(plan_);
    return true;
}

// Keeps the job's records in plan order; every name must be there once, within the chain's slots.
bool PlannedJob::select(const StepExecTrace& step, const JobSpec& job, std::string* err) {
    trace_ = step;
    trace_.ops.clear();
    uint32_t mme = 0u;
    for (const OpDispatchRecord& rec : step.ops) {
        if (rec.layer_idx < 0 || std::find(job.ops.begin(), job.ops.end(), rec.op_name) == job.ops.end()) continue;
        trace_.ops.push_back(rec);
        trace_.ops.back().dispatch_idx = static_cast<uint32_t>(trace_.ops.size() - 1u);
        mme += rec.op_kind == StepOpKind::MME ? 1u : 0u;
    }
    for (const std::string& name : job.ops) {
        const auto n = std::count_if(trace_.ops.begin(), trace_.ops.end(),
                                     [&](const OpDispatchRecord& r) { return r.op_name == name; });
        if (n != 1) return fail(err, "the step plan has " + std::to_string(n) + " records named " + name + ", not one");
    }
    if (mme > kMmeSlots || trace_.ops.size() - mme > kTpcSlots) return fail(err, "more launches than the chain has slots");
    return true;
}

// Puts every buffer at the engine's address and the entry buffers behind their waits.
bool PlannedJob::place(const JobPorts& ports, Emission& e, std::string* err) const {
    e.plan = plan_;
    for (act::PlannedBuffer& b : e.plan.buffers) {
        const std::string name(local_name(b.name));
        b.offset = ports.buffer(name);
        if (b.offset == 0u) return fail(err, "no address for buffer " + name);
        if (b.kind != act::Role::StepIn) continue;
        const auto it = ports.ready.find(name);
        if (it == ports.ready.end()) return fail(err, "no waits given for input " + name);
        e.touched.push_back({{}, {{b.offset, b.offset + b.bytes}}, true, it->second});
    }
    return true;
}

bool PlannedJob::add_gemm(const OpDispatchRecord& rec, Emission& e, std::string* err) const {
    const ::ge::MmeDescriptorTemplate* tmpl = e.ports.gemm(rec.op_name);
    if (tmpl == nullptr) return fail(err, "no matrix template for " + rec.op_name);
    if (!same_job(rec.mme_shape, tmpl->key)) {
        return fail(err, "the matrix template of " + rec.op_name + " is " + shape_text(tmpl->key) + ", the plan needs " +
                             shape_text(rec.mme_shape));
    }
    act::MmeAddrs at{};
    if (!act::plan_mme_addrs(e.plan, 0u, rec, at, err)) return false;
    const uint64_t weight = e.ports.weight(rec.op_name, "B");
    if (weight == 0u) return fail(err, "no weight address for " + rec.op_name);
    const auto [wait, slot] = e.order(rec, tmpl);
    e.ops.push_back(mme_op(tmpl, at.a, weight, at.c, wait, slot));
    stamp_mme_footprint(e.ops.back(), e.ports.sentinel_va_base);
    return true;
}

bool PlannedJob::add_tpc(const OpDispatchRecord& rec, Emission& e, std::string* err) const {
    const TpcKernelRef kernel = e.ports.kernel(rec.tpc_kernel_name);
    if (!kernel.valid()) return fail(err, "kernel " + rec.tpc_kernel_name + " is not loaded");
    const act::WeightVa weight = [&e](const OpDispatchRecord& r, const std::string& param) {
        return e.ports.weight(r.op_name, param);
    };
    const auto bind = binders::make_tpc_params_cb(graph_, act::make_plan_provider(e.plan, 0u, weight, {}),
                                                  binders::LaunchFamily::RowWave);
    ::ge::TpcLaunchParams p{};
    p.kernel_text_hbm_va = kernel.hbm_va;
    p.code_hash          = kernel.code_hash;
    p.small_vlm          = kernel.small_vlm;
    if (!bind(rec, p, err)) return false;
    const auto [wait, slot] = e.order(rec, nullptr);
    e.ops.push_back(tpc_op_3d(kernel, std::move(p.tensors), std::move(p.srfs),
                              {p.grid_size[0], p.grid_size[1], p.grid_size[2]},
                              {p.box_size[0], p.box_size[1], p.box_size[2]}, wait, slot));
    return true;
}

bool PlannedJob::emit(const JobPorts& ports, std::vector<::ge::ChainOpSpec>& ops, JobWaits& made,
                      std::string* err) const {
    Emission    e{ports, {}, {}, {}, {}};
    std::string why;
    bool        ok = place(ports, e, &why);
    for (size_t i = 0u; ok && i < trace_.ops.size(); ++i) {
        const OpDispatchRecord& rec = trace_.ops[i];
        ok = rec.op_kind == StepOpKind::MME ? add_gemm(rec, e, &why) : add_tpc(rec, e, &why);
    }
    if (!ok) return fail(err, "planned job " + name_ + ": " + why);
    ops.insert(ops.end(), std::make_move_iterator(e.ops.begin()), std::make_move_iterator(e.ops.end()));
    made = std::move(e.made);
    return true;
}

}  // namespace banz::core::chain
