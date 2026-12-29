// Common core: optional steering after a layer's output, any model, any card count (BANZ_CORE_STEER, off unless it
// names a settings file). The settings file is the patch format the engine already reads (banz-patch-1 or
// gaudium-patch-1, engine/src/runtime_patch.cpp): per rule a list of layers, a direction, project out or add, a
// strength, keep the row's norm or not, and optionally a probe with a latch or a ramp. Per chat on or off (the
// request's "steer" field, banz/core/serve/request.hpp steer_enabled).
//
// Off means off: with the switch unset Plan::load returns nullptr before it reads anything, so no table, no card
// memory, no launch and no op is added to any chain. On, the plan prints one [STEER] line (proof_line).
//
// Where it acts: right before the first record that follows a steered layer's last record in the step plan
// (lead_targets). Every layer's last record ends with the sum over cards (or the next layer's first record reads the
// summed rows), so the rows the kernel reads are the summed residual, the same bytes on every card.
//
// Cards (TP1, 2, 4, 8): at the steer point every card holds whole rows (RowsAt::kSummed), so every card holds the
// whole direction, the same bytes. The kernel sums each row on one TPC in a fixed lane order (steer_ref.hpp), so the
// dot product, the norm and the written row are the same bytes on every card whatever its TPC count or box split.
// Rows split by columns over cards (RowsAt::kColumnShard) would need the dot product and both norms summed over
// cards before the update; that exchange is not built, so such a plan is refused at load with the reason.
//
// Several streams a token (hc_streams > 1, the hyper connection residual of some models): the kernel treats every
// stream's row as a row of its own: its own dot product, its own norm, its own update; the chat's gate is shared by
// its streams; with a probe latch each stream compares its own score against the threshold of the chat's latch as
// it stood before the step, and stream 0's verdict is the latch the next step reads. A rule that asks for stream 0
// only (hc_all_streams false) is refused: the kernel has no such form.
#pragma once

#include "banz/core/chain/tpc_tensor.hpp"
#include "banz/core/part_launch.hpp"
#include "banz/core/steer/steer_chats.hpp"
#include "banz/core/steer/steer_ref.hpp"
#include "banz/runtime_patch.hpp"
#include "banz/step_executor.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <utility>
#include <string>
#include <vector>

namespace banz::core::steer {

inline const char* kKernelName = "banz_steer_project_bf16";

enum class RowsAt : uint8_t { kSummed = 0u, kColumnShard = 1u };

struct ModelShape {
    uint32_t hidden     = 0u;
    uint32_t layers     = 0u;
    uint32_t hc_streams = 1u;
    uint32_t max_groups = 0u;  // most row groups (rows / hc_streams) a step of this engine holds
};

struct CardSplit {
    uint32_t tp   = 1u;
    uint32_t rank = 0u;
    RowsAt   at   = RowsAt::kSummed;
};

// The columns [begin, end) of the hidden rows a card holds at the steer point.
struct Slice {
    uint32_t begin = 0u;
    uint32_t end   = 0u;
};

inline bool steer_fail(std::string* err, const std::string& msg) {
    if (err != nullptr) *err = "steer: " + msg;
    return false;
}

inline bool card_slice(const CardSplit& s, uint32_t hidden, Slice& out, std::string* err) {
    if (s.tp == 0u || s.rank >= s.tp) return steer_fail(err, "card " + std::to_string(s.rank) + " of " + std::to_string(s.tp));
    if (s.at == RowsAt::kSummed) {
        out = {0u, hidden};
        return true;
    }
    if (hidden % s.tp != 0u) return steer_fail(err, "hidden " + std::to_string(hidden) + " does not split over " + std::to_string(s.tp) + " cards");
    out = {s.rank * (hidden / s.tp), (s.rank + 1u) * (hidden / s.tp)};
    return true;
}

// One steered dispatch: the launch scalars the kernel takes and the table rows it reads.
struct Rule {
    uint32_t             layer     = 0u;
    uint32_t             table     = 0u;  // this rule's gate and latch rows: table * max_groups
    uint32_t             vec_row   = 0u;
    int32_t              probe_row = -1;
    patch::RuleScope     scope     = patch::RuleScope::Always;
    Scalars              k{};
    patch::CompiledLayerDispatch src{};
};

// What the kernel cannot run exactly as the settings say, or empty.
inline std::string unsupported(const patch::CompiledLayerDispatch& d, uint32_t hc_streams) {
    if (d.hook != patch::HookPoint::PostFfn && d.hook != patch::HookPoint::Residual)
        return "acts after a layer's output only (hook post_ffn or residual)";
    if ((d.kernel_flags & patch::kSteerFlagCmpLessThan) != 0u) return "a probe compared with lt has no kernel form";
    if ((d.kernel_flags & patch::kSteerFlagUseProbe) != 0u && d.default_strength != 0.0f)
        return "a probe rule with default_strength other than 0 has no kernel form (off is 0)";
    if (hc_streams > 1u && (d.kernel_flags & patch::kSteerFlagHcAllStreams) == 0u)
        return "stream 0 only (hc_all_streams false) has no kernel form";
    if (!finite_f32(d.strength)) return "strength is not finite";
    return {};
}

// Per chat: on or off and a strength scale, plus the thinking state the rule's scope reads.
using ChatSteer = patch::SlotSteeringInput;

class Plan {
public:
    // nullptr with an empty err when `path` is empty (off): nothing read, nothing kept. nullptr with err on a bad
    // file or a rule the kernel cannot run.
    static std::unique_ptr<Plan> load(const std::string& path, const ModelShape& shape, const CardSplit& split,
                                      std::string* err) {
        if (err != nullptr) err->clear();
        if (path.empty()) return nullptr;
        auto p = std::unique_ptr<Plan>(new Plan());
        std::string why;
        if (!p->engine_.load_from_file(path, &why)) return refuse(err, path + ": " + why);
        p->path_ = path;
        return p->finish(shape, split, err) ? std::move(p) : nullptr;
    }

    // The same from settings text (tests, and a dry run that holds the text).
    static std::unique_ptr<Plan> from_text(const std::string& text, const std::string& name, const ModelShape& shape,
                                           const CardSplit& split, std::string* err) {
        if (err != nullptr) err->clear();
        auto p = std::unique_ptr<Plan>(new Plan());
        std::string why;
        if (!p->engine_.load_from_json_string(text, {}, &why)) return refuse(err, name + ": " + why);
        p->path_ = name;
        return p->finish(shape, split, err) ? std::move(p) : nullptr;
    }

    bool steers(uint32_t layer) const noexcept { return layer < by_layer_.size() && !by_layer_[layer].empty(); }
    const std::vector<Rule>& rules(uint32_t layer) const noexcept {
        static const std::vector<Rule> none;
        return layer < by_layer_.size() ? by_layer_[layer] : none;
    }
    const std::vector<uint32_t>& layers() const noexcept { return layers_; }
    const ModelShape& shape() const noexcept { return shape_; }
    const Slice& slice() const noexcept { return slice_; }
    uint32_t rule_count() const noexcept { return rule_count_; }
    bool     has_weight_rules() const noexcept { return engine_.has_static_weights(); }

    // The card tables, BF16: directions then probes, each hidden values a row, the card's slice.
    const std::vector<uint16_t>& directions() const noexcept { return dirs_; }
    const std::vector<uint16_t>& probes() const noexcept { return probes_; }

    // Card bytes the owner allocates once: directions, probes, a gate row and a latch row a rule.
    size_t card_bytes() const noexcept {
        const size_t rows = size_t(rule_count_) * shape_.max_groups;
        return (dirs_.size() + probes_.size()) * 2u + rows * 4u * 2u;
    }

    // The settings' own number (FNV-1a over every rule's scalars and the tables), for keys of what steered rows left.
    uint32_t key() const noexcept {
        uint32_t   h   = 2166136261u;
        const auto mix = [&h](uint32_t v) { h = (h ^ v) * 16777619u; };
        for (const std::vector<Rule>& rs : by_layer_) {
            for (const Rule& r : rs) {
                for (const uint32_t v : {r.layer, r.vec_row, uint32_t(r.probe_row), uint32_t(r.scope), uint32_t(r.k.flags),
                                         f32_bits(r.k.strength), f32_bits(r.k.probe_bias), f32_bits(r.k.thr_on),
                                         f32_bits(r.k.thr_off), f32_bits(r.k.inv_span)}) mix(v);
            }
        }
        for (const uint16_t v : dirs_) mix(v);
        for (const uint16_t v : probes_) mix(v);
        return h;
    }

    std::string proof_line() const {
        std::string ls;
        for (uint32_t l : layers_) ls += (ls.empty() ? "" : ",") + std::to_string(l);
        return "[STEER] on: settings=" + path_ + " rules=" + std::to_string(rule_count_) + " layers=" + ls +
               " hidden=" + std::to_string(shape_.hidden) + " hc_streams=" + std::to_string(shape_.hc_streams) +
               " card=" + std::to_string(split_.rank) + "/" + std::to_string(split_.tp) +
               " card_bytes=" + std::to_string(card_bytes());
    }

    // The gate row of `rule` for a step whose row group g belongs to chat group_chat[g]; a latch rule needs rows in
    // the chats' own slot order, one group a chat (slot_order), else its latch would follow the wrong chat.
    bool gates(const Rule& rule, const std::vector<ChatSteer>& chats, const std::vector<uint32_t>& group_chat,
               bool slot_order, std::vector<float>& out, std::string* err) const {
        if (group_chat.size() > shape_.max_groups)
            return steer_fail(err, std::to_string(group_chat.size()) + " row groups, the tables hold " + std::to_string(shape_.max_groups));
        const bool latch = (rule.k.flags & kFlagProbe) != 0u && (rule.k.flags & kFlagRamp) == 0u;
        if (latch && !slot_order) return steer_fail(err, "a probe latch needs rows in slot order, one row group a chat");
        const patch::SlotGateUpload up = patch::RuntimePatchEngine::build_slot_gates(rule.src, chats);
        out.assign(group_chat.size(), 0.0f);
        for (size_t g = 0; g < group_chat.size(); ++g) {
            if (group_chat[g] >= up.d_slot_gate.size()) return steer_fail(err, "row group " + std::to_string(g) + " names chat " + std::to_string(group_chat[g]));
            out[g] = up.d_slot_gate[group_chat[g]];
        }
        return true;
    }

private:
    Plan() = default;

    static std::unique_ptr<Plan> refuse(std::string* err, const std::string& msg) {
        steer_fail(err, msg);
        return nullptr;
    }

    bool finish(const ModelShape& shape, const CardSplit& split, std::string* err) {
        shape_ = shape;
        split_ = split;
        if (shape.hidden == 0u || shape.layers == 0u || shape.hc_streams == 0u || shape.max_groups == 0u)
            return steer_fail(err, "model shape needs hidden, layers, hc_streams and max_groups above 0");
        if (!card_slice(split, shape.hidden, slice_, err)) return false;
        if (split.at != RowsAt::kSummed)
            return steer_fail(err, "rows split by columns over cards at the steer point: the dot product and norms need a sum over cards first, not built; steer after the sum");
        std::string why;
        if (!engine_.validate_for_model(shape.hidden, shape.layers, &why) ||
            !engine_.compile_for_model(shape.hidden, shape.layers, &why))
            return steer_fail(err, path_ + ": " + why);
        if (!engine_.is_compiled()) return steer_fail(err, path_ + ": no steering rule (dynamic_rules) in the settings");
        return take_rules(err);
    }

    bool take_rules(std::string* err) {
        const patch::CompiledPatchPlan& cp = engine_.plan();
        by_layer_.assign(shape_.layers, {});
        for (uint32_t l = 0; l < shape_.layers; ++l) {
            for (const patch::CompiledLayerDispatch& d : engine_.layer_dispatches(l)) {
                const std::string no = unsupported(d, shape_.hc_streams);
                if (!no.empty()) return steer_fail(err, "layer " + std::to_string(l) + ": " + no);
                Rule r;
                r.layer = l;
                r.table = rule_count_++;
                r.vec_row = d.steer_vec_idx;
                r.probe_row = d.probe_vec_idx;
                r.scope = d.scope;
                r.src = d;
                r.k = Scalars{int32_t(shape_.hidden), 0, int32_t(shape_.hc_streams), d.kernel_flags & kKernelFlags,
                              d.strength, d.probe_bias, d.thr_on, d.thr_off, d.inv_span};
                by_layer_[l].push_back(r);
            }
            if (!by_layer_[l].empty()) layers_.push_back(l);
        }
        dirs_ = cp.packed_steer_bf16;
        probes_ = cp.packed_probe_bf16;
        return true;
    }

    patch::RuntimePatchEngine      engine_{};
    std::string                    path_;
    ModelShape                     shape_{};
    CardSplit                      split_{};
    Slice                          slice_{};
    std::vector<std::vector<Rule>> by_layer_;
    std::vector<uint32_t>          layers_;
    std::vector<uint16_t>          dirs_, probes_;
    uint32_t                       rule_count_ = 0u;
};

// Card addresses of the tables the owner allocated (Plan::card_bytes) and uploaded.
struct CardTables {
    uint64_t dirs   = 0u;  // directions, BF16, hidden a row
    uint64_t probes = 0u;  // probes, BF16, hidden a row (0 without one)
    uint64_t gates  = 0u;  // FP32, max_groups a rule
    uint64_t latch  = 0u;  // INT32, max_groups a rule
};

// The step's hidden rows at the steer point: [rows, hidden] BF16, rows = groups * hc_streams.
struct StepRows {
    uint64_t hidden_va = 0u;
    uint32_t groups    = 0u;
};

// The launch of one rule over a step's rows: 5 tensors and 9 scalars as the kernel takes them, grid = rows, boxes of
// whole chats (a multiple of hc_streams rows) so a chat's streams run on one TPC in order.
inline ::ge::TpcLaunchParams bind(const part_launch::KernelRef& kernel, const Plan& plan, const CardTables& t,
                                  const Rule& rule, const StepRows& rows, uint32_t num_tpcs) {
    using namespace banz::core::chain;
    const ModelShape& s = plan.shape();
    const uint32_t    H = s.hidden, hc = s.hc_streams, n_rows = rows.groups * hc;
    const uint64_t    probe_va = rule.probe_row >= 0 ? t.probes + uint64_t(rule.probe_row) * H * 2u : t.dirs;
    const uint64_t    table_at = uint64_t(rule.table) * s.max_groups * 4u;
    ::ge::TpcLaunchParams p{};
    p.kernel_text_hbm_va = kernel.text_va;
    p.small_vlm          = kernel.small_vlm;
    p.code_hash          = kernel.code_hash;
    p.tensors = {tpc_tensor_2d(rows.hidden_va, ::ge::kTpcDtBf16, H, n_rows),
                 tpc_tensor_1d(t.dirs + uint64_t(rule.vec_row) * H * 2u, ::ge::kTpcDtBf16, H),
                 tpc_tensor_1d(probe_va, ::ge::kTpcDtBf16, H),
                 tpc_tensor_1d(t.gates + table_at, ::ge::kTpcDtFp32, rows.groups),
                 tpc_tensor_1d(t.latch + table_at, ::ge::kTpcDtInt32, rows.groups)};
    p.srfs = {uint32_t(H), n_rows, hc, rule.k.flags, f32_bits(rule.k.strength), f32_bits(rule.k.probe_bias),
              f32_bits(rule.k.thr_on), f32_bits(rule.k.thr_off), f32_bits(rule.k.inv_span)};
    p.grid_size[0] = n_rows;
    const uint32_t per_tpc = num_tpcs == 0u ? 0u : (rows.groups + num_tpcs - 1u) / num_tpcs;
    p.box_size[0]  = per_tpc * hc;
    return p;
}

// Plan positions the steer ops go in front of: for each steered layer the first record after the layer's last
// record. Refused when a steered layer has no record in the plan, nothing follows it, or what follows is not a TPC
// or MME record (a lone launch has no chain to join).
inline bool lead_targets(const Plan& plan, const std::vector<OpDispatchRecord>& records,
                         std::vector<std::pair<size_t, uint32_t>>& out, std::string* err) {
    out.clear();
    for (uint32_t layer : plan.layers()) {
        size_t last = records.size();
        for (size_t i = 0; i < records.size(); ++i) {
            if (records[i].layer_idx == int32_t(layer)) last = i;
        }
        if (last == records.size()) return steer_fail(err, "layer " + std::to_string(layer) + " has no record in the step plan");
        if (last + 1u >= records.size()) return steer_fail(err, "nothing follows layer " + std::to_string(layer) + " in the step plan");
        const OpDispatchRecord& next = records[last + 1u];
        if (next.op_kind != StepOpKind::TPC && next.op_kind != StepOpKind::MME)
            return steer_fail(err, "layer " + std::to_string(layer) + " is followed by " + next.op_name + ", not a chained TPC or MME record");
        out.emplace_back(last + 1u, layer);
    }
    return true;
}

// What one step's steer launches need from the model: the loaded kernel, the card tables (gates of this step already
// uploaded, Plan::gates), the rows at the steer point and the TPC count.
struct StepInputs {
    part_launch::KernelRef kernel{};
    CardTables             tables{};
    StepRows               rows{};
    uint32_t               num_tpcs = 0u;
    std::function<uint64_t(uint32_t layer)> hidden_of;  // set: the rows of each steered layer, not rows.hidden_va
};

// A steer point as the hooks find it: the record's layer and op name (one record of the plan) and the steered layer.
struct LeadPoint {
    int32_t     layer_idx = 0;
    std::string op_name;
    uint32_t    steered = 0u;
};

using LeadPoints = std::vector<LeadPoint>;

// The steer points of a step plan by record, each naming one record.
inline bool lead_points(const Plan& plan, const std::vector<OpDispatchRecord>& records, LeadPoints& out,
                        std::string* err) {
    out.clear();
    std::vector<std::pair<size_t, uint32_t>> at;
    if (!lead_targets(plan, records, at, err)) return false;
    for (const auto& [pos, layer] : at) {
        const OpDispatchRecord& r = records[pos];
        const auto same = std::count_if(records.begin(), records.end(), [&r](const OpDispatchRecord& o) {
            return o.layer_idx == r.layer_idx && o.op_name == r.op_name;
        });
        if (same != 1) return steer_fail(err, r.op_name + " of layer " + std::to_string(r.layer_idx) + " is not one record of the plan");
        out.push_back({r.layer_idx, r.op_name, layer});
    }
    return true;
}

inline const LeadPoint* point_at(const LeadPoints& points, const OpDispatchRecord& rec) {
    for (const LeadPoint& p : points) {
        if (p.layer_idx == rec.layer_idx && p.op_name == rec.op_name) return &p;
    }
    return nullptr;
}

// The steer ops of layer `layer` into `ops`: one TPC op a rule, each waiting on the op before it.
inline bool add_steer_ops(const Plan& plan, const StepInputs& in, uint32_t layer, std::vector<::ge::ChainOpSpec>& ops,
                          uint8_t& last, std::string* why) {
    const StepRows rows{in.hidden_of ? in.hidden_of(layer) : in.rows.hidden_va, in.rows.groups};
    if (rows.hidden_va == 0u) return steer_fail(why, "layer " + std::to_string(layer) + " has no output rows in the step");
    for (const Rule& r : plan.rules(layer)) {
        ::ge::ChainOpSpec shell{};
        shell.engine_group = ::ge::kScalGroupTpc;
        shell.signal_after = true;
        shell.wait_before  = last == ::ge::kScalGroupMme   ? ::ge::ChainBarrierMode::kWaitMme
                             : last == ::ge::kScalGroupTpc ? ::ge::ChainBarrierMode::kWaitTpc
                                                           : ::ge::ChainBarrierMode::kNone;
        if (!part_launch::join_chain(ops, shell, bind(in.kernel, plan, in.tables, r, rows, in.num_tpcs)))
            return steer_fail(why, "the launch of layer " + std::to_string(layer) + " was refused (kernel or box)");
        last = ::ge::kScalGroupTpc;
    }
    return true;
}

// `base` with the steer ops in front of each point (StepOpHooks::lead_pred, lead_fn); the record's own op then waits
// on the last. A base lead hook on the same record keeps its ops first.
inline bool install_leads(const std::shared_ptr<const Plan>& plan, const std::shared_ptr<const LeadPoints>& points,
                          const StepInputs& in, const StepOpHooks& base, StepOpHooks& out, std::string* err) {
    out = base;
    if (!in.kernel.valid()) return steer_fail(err, std::string("kernel ") + kKernelName + " is not loaded");
    if (in.rows.groups == 0u || in.rows.groups > plan->shape().max_groups || in.num_tpcs == 0u)
        return steer_fail(err, std::to_string(in.rows.groups) + " row groups on " + std::to_string(in.num_tpcs) + " TPCs");
    out.lead_pred = [points, pred = base.lead_pred](const OpDispatchRecord& rec) {
        return point_at(*points, rec) != nullptr || (pred && pred(rec));
    };
    out.lead_fn = [points, plan, in, pred = base.lead_pred, fn = base.lead_fn](
                      const OpDispatchRecord& rec, uint8_t prev_group, std::vector<::ge::ChainOpSpec>& ops,
                      uint8_t& last, std::string* why) {
        last = prev_group;
        if (pred && fn && pred(rec) && !fn(rec, prev_group, ops, last, why)) return false;
        const LeadPoint* p = point_at(*points, rec);
        return p == nullptr || add_steer_ops(*plan, in, p->steered, ops, last, why);
    };
    return true;
}

// lead_points and install_leads in one call. `plan` nullptr (off) leaves `out` equal to `base`: no chain changes.
inline bool wrap_hooks(const std::shared_ptr<const Plan>& plan, const std::vector<OpDispatchRecord>& records,
                       const StepInputs& in, const StepOpHooks& base, StepOpHooks& out, std::string* err) {
    out = base;
    if (!plan) return true;
    LeadPoints points;
    return lead_points(*plan, records, points, err) &&
           install_leads(plan, std::make_shared<const LeadPoints>(std::move(points)), in, base, out, err);
}

}  // namespace banz::core::steer
