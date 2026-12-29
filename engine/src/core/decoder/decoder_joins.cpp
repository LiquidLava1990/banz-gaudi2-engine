// SPDX-License-Identifier: Apache-2.0
#include "banz/core/decoder/decoder_joins.hpp"

#include "banz/core/decoder/oncard_sample.hpp"

#include <algorithm>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <utility>

namespace banz::core::decoder {
namespace {

// Tensor places of the two kernels' launches (kernel_arg_layouts.inc).
enum ScaleArg : size_t { kIn = 0u, kWeightScales = 1u, kRowScales = 2u };
enum QuantArg : size_t { kCodes = 2u, kScales = 3u };

uint32_t up(uint32_t a, uint32_t b) noexcept { return (a + b - 1u) / b; }

const act::ParamBinding* param(const act::ActivationPlan& plan, uint32_t at, const char* name) {
    const auto& all = plan.records[at].params;
    const auto  it  = std::find_if(all.begin(), all.end(), [&](const act::ParamBinding& p) { return p.param == name; });
    return it == all.end() ? nullptr : &*it;
}

// ---- fused quants ----

constexpr const char* kGateKernel = "sigmoid_mul_bf16";
constexpr const char* kNormKernel = "residual_add_rms_norm_bf16";
constexpr uint32_t kPostNormMaxWidth = 60u * 128u;  // one local row, as wide as the original norm allows

bool refuse(std::string* err, const std::string& why) {
    if (err != nullptr) *err = "fused quant: " + why;
    return false;
}

bool usable(const ge::TpcKernelSlot* slot, FusedQuantKind kind) {
    return slot != nullptr && slot->loaded && slot->hbm_va != 0u && slot->name == fused_quant_kernel(kind);
}

struct Bytes {
    uint64_t at = 0u, size = 0u;
    bool     meets(const Bytes& o) const noexcept { return at < o.at + o.size && o.at < at + size; }
};

// What a kernel writes lies on nothing it reads and on nothing else it writes.
bool apart(const std::vector<Bytes>& reads, const std::vector<Bytes>& writes) {
    for (size_t i = 0u; i < writes.size(); ++i) {
        if (std::any_of(reads.begin(), reads.end(), [&](const Bytes& r) { return r.meets(writes[i]); })) return false;
        for (size_t k = i + 1u; k < writes.size(); ++k) {
            if (writes[k].meets(writes[i])) return false;
        }
    }
    return true;
}

// One pair against the plan: every parameter once, as a dense buffer of `width` values and `rows` rows.
class PlannedPair {
public:
    PlannedPair(const act::ActivationPlan& plan, const FusedQuant& q) : plan_(plan), q_(q) {}

    bool fits() const {
        if (q_.lead + 1u != q_.quant || q_.quant >= plan_.records.size()) return false;
        const bool  gate  = q_.kind == FusedQuantKind::Gate;
        const auto *codes = either("t_codes", "t_out_f8"), *scales = param(plan_, q_.quant, "t_scales"), *in = param(plan_, q_.quant, "t_in");
        const auto* made = param(plan_, q_.lead, gate ? "out" : "norm_out");
        if (!planned(codes) || !planned(scales) || !planned(in) || !planned(made) || made->buffer != in->buffer) return false;
        const uint32_t width = buffer(codes).row_elems;
        const uint64_t rows  = width == 0u ? 0u : codes->span / width;
        if (!fused_quant_takes(width) || rows == 0u || codes->span != rows * width || scales->span != rows * sizeof(float)) return false;
        if (!wide(made, width, rows) || !wide(in, width, rows) || buffer(made).last > q_.quant) return false;
        return gate ? gate_fits(codes, scales, width, rows) : norm_fits(codes, scales, made, width, rows);
    }

private:
    const act::PlannedBuffer& buffer(const act::ParamBinding* p) const { return plan_.buffers[p->buffer]; }
    const act::ParamBinding*  either(const char* a, const char* b) const {
        const act::ParamBinding* p = param(plan_, q_.quant, a);
        return p != nullptr ? p : param(plan_, q_.quant, b);
    }
    // A whole buffer of the plan: no slice, no layout of another module.
    bool planned(const act::ParamBinding* p) const {
        return p != nullptr && !p->view.has_value() && p->role != act::Role::Weight && p->role != act::Role::External &&
               p->role != act::Role::Gap && p->buffer < plan_.buffers.size();
    }
    bool wide(const act::ParamBinding* p, uint32_t width, uint64_t rows) const {
        return buffer(p).dtype == ge::kTpcDtBf16 && buffer(p).row_elems == width && p->span == rows * width * sizeof(uint16_t);
    }
    Bytes bytes(const act::ParamBinding* p) const { return {buffer(p).offset, buffer(p).bytes}; }

    bool gate_fits(const act::ParamBinding* codes, const act::ParamBinding* scales, uint32_t width, uint64_t rows) const {
        const auto *x = param(plan_, q_.lead, "attn"), *gate = param(plan_, q_.lead, "gate");
        return planned(x) && planned(gate) && wide(x, width, rows) && wide(gate, width, rows) &&
               apart({bytes(x), bytes(gate)}, {bytes(codes), bytes(scales)});
    }
    bool norm_fits(const act::ParamBinding* codes, const act::ParamBinding* scales, const act::ParamBinding* made,
                   uint32_t width, uint64_t rows) const {
        const auto *x = param(plan_, q_.lead, "x"), *from = param(plan_, q_.lead, "residual"), *to = param(plan_, q_.lead, "residual_out");
        if (!planned(x) || !planned(from) || !planned(to) || param(plan_, q_.lead, "gamma") == nullptr) return false;
        if (q_.kind == FusedQuantKind::PostNorm &&
            (width > kPostNormMaxWidth || param(plan_, q_.lead, "post_gamma") == nullptr)) return false;
        if (!wide(x, width, rows) || !wide(from, width, rows) || !wide(to, width, rows) || made->buffer == to->buffer) return false;
        std::vector<Bytes> reads{bytes(x)};
        if (from->buffer != to->buffer) reads.push_back(bytes(from));  // in place it is the kernel's own declared alias
        return apart(reads, {bytes(to), bytes(codes), bytes(scales)});
    }

    const act::ActivationPlan& plan_;
    const FusedQuant&          q_;
};

// The tensors of a bound plain row quant of either kernel.
struct QuantTensors {
    const ge::BlockTpcTensor *in = nullptr, *codes = nullptr, *scales = nullptr;
};

bool quant_tensors(const ge::TpcLaunchParams& q, QuantTensors& t) {
    const auto& all = q.tensors;
    if (all.size() == 3u && q.srfs.empty()) return t = {&all[0], &all[1], &all[2]}, true;  // ge::kRowQuantPlainKernel
    if (all.size() != 4u || q.srfs.size() != 5u || q.srfs[0] != ge::kRowQuantPlain) return false;
    return t = {&all[0], &all[2], &all[3]}, true;  // ge::kRowQuantKernel: t_in, t_weight, t_out_f8, t_scales
}

uint64_t va(const ge::BlockTpcTensor& t) noexcept { return uint64_t(t.base_addr_high) << 32u | t.base_addr_low; }

// Dense rows of `type`; `rows` 0: one row of `width` values.
bool dense(const ge::BlockTpcTensor& t, ge::TpcTensorDataType type, uint32_t width, uint32_t rows = 0u) {
    const bool lines = rows == 0u || (t.dim_1_size == rows && (rows == 1u || t.dim_1_stride == width));
    return va(t) != 0u && (t.tensor_config & 0xFu) == uint32_t(type) && t.dim_0_size == width && t.dim_0_stride == 1u && lines &&
           (rows != 0u || t.dim_1_size <= 1u) && t.dim_2_size <= 1u && t.dim_3_size <= 1u && t.dim_4_size <= 1u;
}

bool from_the_start(const ge::TpcLaunchParams& p) {
    return std::all_of(std::begin(p.base_cord), std::end(p.base_cord), [](uint32_t c) { return c == 0u; });
}

struct Rows {
    uint32_t width = 0u, rows = 0u;
    Bytes    wide(const ge::BlockTpcTensor& t) const { return {va(t), uint64_t(width) * rows * sizeof(uint16_t)}; }
    Bytes    codes(const ge::BlockTpcTensor& t) const { return {va(t), uint64_t(width) * rows}; }
    Bytes    scales(uint64_t at) const { return {at, uint64_t(rows) * sizeof(float)}; }
};

// The parts the two joins share: a whole quant of `made`'s rows, and a kernel to run instead.
bool same_rows(const ge::TpcLaunchParams& lead, const ge::BlockTpcTensor& made, const ge::TpcLaunchParams& quant,
               const ge::TpcKernelSlot* kernel, FusedQuantKind kind, QuantTensors& q, Rows& n, std::string* err) {
    if (!usable(kernel, kind)) return refuse(err, std::string("no placed kernel ") + fused_quant_kernel(kind));
    if (!quant_tensors(quant, q)) return refuse(err, "the second launch is no plain row quant");
    n = {q.codes->dim_0_size, q.codes->dim_1_size};
    if (!fused_quant_takes(n.width) || n.rows == 0u) return refuse(err, "rows of " + std::to_string(n.width) + " values");
    if (!from_the_start(lead) || !from_the_start(quant) || quant.grid_size[0] != n.rows) return refuse(err, "a launch of a part of the rows");
    if (va(made) != va(*q.in)) return refuse(err, "the quant reads other rows than the first launch wrote");
    if (!dense(made, ge::kTpcDtBf16, n.width, n.rows) || !dense(*q.in, ge::kTpcDtBf16, n.width, n.rows) ||
        !dense(*q.codes, ge::kTpcDtFp8_143, n.width, n.rows) || !dense(*q.scales, ge::kTpcDtFp32, n.rows)) {
        return refuse(err, "the two launches have rows of another width, count or type");
    }
    return true;
}

// Checked and packed by the kernels' own binder, a member a row.
bool bind(FusedQuantKind kind, binders::ArgTable& args, const QuantTensors& q, const Rows& n, const ge::TpcKernelSlot& kernel,
          ge::TpcLaunchParams& out, std::string* err) {
    static const binders::LayoutRegistry reg = [] {
        binders::LayoutRegistry r;
        binders::add_fused_row_quant_f8(r);
        return r;
    }();
    args.tensor("codes", binders::tensor_2d(va(*q.codes), ge::kTpcDtUint8, n.width, n.rows));  // the FP8 bytes, stored as U8
    args.tensor("scales", binders::tensor_1d(va(*q.scales), ge::kTpcDtFp32, n.rows));
    args.space(binders::space3({n.rows, 1u, 1u}, {up(n.rows, 24u), 1u, 1u}));
    return binders::bind_fused_row_quant_f8(fused_quant_kernel(kind), args, {kernel.hbm_va, kernel.code_hash, kernel.image.small_vlm}, out, err, &reg);
}

// ---- the live QKV join ----

constexpr const char* kKeyWrite  = "attn_k_write";  // DecoderRank::external: a layer's other ring write takes the values
constexpr uint64_t    kHeadBytes = 128u * sizeof(uint16_t);
constexpr uint32_t    kNone      = std::numeric_limits<uint32_t>::max();

bool writes(act::Role role) noexcept { return role == act::Role::Out || role == act::Role::InOut; }
bool of_plan(act::Role role) noexcept { return role != act::Role::Weight && role != act::Role::External && role != act::Role::Gap; }

// One step's records and plan, read for the groups of its layers' keys and values (qkv_groups).
class QkvFinder {
public:
    QkvFinder(const StepExecTrace& trace, const act::ActivationPlan& plan, const QkvStep& step)
        : ops_(trace.ops), plan_(plan), step_(step) {}

    bool group(uint32_t kw, QkvGroup& g) const {
        g         = {};
        g.k_write = kw;
        g.v_write = in_layer(kw, [](const OpDispatchRecord& r) { return r.tpc_kernel_name == ge::kRingWriteKernel && r.op_name != kKeyWrite; });
        g.attention = in_layer(kw, [](const OpDispatchRecord& r) { return r.tpc_kernel_name == ge::kRingAttnKernel; });
        if (g.v_write == kNone || g.attention == kNone) return false;
        const act::ParamBinding *k_rot = param(plan_, kw, "src"), *v = param(plan_, g.v_write, "src"), *q_out = param(plan_, g.attention, "q");
        if (!rows_of(k_rot) || !rows_of(v) || !rows_of(q_out)) return false;
        g.k_rot = k_rot->buffer, g.v = v->buffer, g.q_out = q_out->buffer;
        g.k_rope = writer(g.k_rot, kw), g.q_rope = writer(g.q_out, g.attention);
        return g.k_rope != kNone && g.q_rope != kNone && sized(g, k_rot->span, v->span, q_out->span) &&
               inputs(g, k_rot->span, q_out->span) && aligned(g) && only_inputs(g) && apart(g);
    }

private:
    // The first other record of `at`'s layer and lane that `pred` takes.
    template <typename Pred>
    uint32_t in_layer(uint32_t at, const Pred& pred) const {
        const OpDispatchRecord& a = ops_[at];
        for (uint32_t i = 0u; i < ops_.size(); ++i) {
            if (i != at && ops_[i].layer_idx == a.layer_idx && ops_[i].microbatch_lane == a.microbatch_lane && pred(ops_[i])) return i;
        }
        return kNone;
    }
    // The last record before `before` that writes `buffer`.
    uint32_t writer(size_t buffer, uint32_t before) const {
        for (uint32_t i = before; i-- > 0u;) {
            const auto& all = plan_.records[i].params;
            if (std::any_of(all.begin(), all.end(), [&](const act::ParamBinding& p) { return of_plan(p.role) && writes(p.role) && p.buffer == buffer; })) return i;
        }
        return kNone;
    }
    // A whole BF16 buffer of the plan: no slice, no layout of another module.
    bool rows_of(const act::ParamBinding* p) const {
        return p != nullptr && !p->view.has_value() && of_plan(p->role) && p->buffer < plan_.buffers.size() &&
               plan_.buffers[p->buffer].dtype == ge::kTpcDtBf16;
    }
    // Keys and values of every KV head a row, queries of a whole multiple of them.
    bool sized(QkvGroup& g, uint64_t k_span, uint64_t v_span, uint64_t q_span) const {
        const uint64_t row = uint64_t(step_.rows) * kHeadBytes;
        if (step_.kv_heads == 0u || k_span != row * step_.kv_heads || v_span != k_span || q_span == 0u || q_span % row != 0u) return false;
        g.q_heads = static_cast<uint32_t>(q_span / row);
        return g.q_heads % step_.kv_heads == 0u;
    }
    // The live kernel must see raw projections. Leaving either norm in the
    // stream would normalize an already rounded BF16 head a second time.
    bool head_norm(uint32_t rope_at, size_t buffer, uint64_t span, const char* name, uint32_t& at) const {
        at = writer(buffer, rope_at);
        if (at == kNone) return false;
        const auto& r = ops_[at];
        if (r.op_kind != StepOpKind::TPC || r.op_name != name || r.tpc_kernel_name != "rms_norm_bf16" ||
            (r.rows != step_.rows && r.rows != span / kHeadBytes) ||
            r.layer_idx != ops_[rope_at].layer_idx || r.microbatch_lane != ops_[rope_at].microbatch_lane) return false;
        const auto* x = param(plan_, at, "x");
        const auto* y = param(plan_, at, "norm_out");
        if (!rows_of(x) || !rows_of(y) || x->role != act::Role::In || y->role != act::Role::Out ||
            x->buffer != buffer || y->buffer != buffer || x->span != span || y->span != span) return false;
        for (const auto& p : plan_.records[at].params)
            if (&p != x && &p != y && of_plan(p.role)) return false;
        return true;
    }

    // The planner may express rope_tail as [128, heads, 1, rows].
    // Accept only a whole dense head layout, never a column slice.
    bool head_rope(uint32_t at, const char* name, size_t buffer, uint64_t span) const {
        const auto* pos = param(plan_, at, "positions");
        const auto* x = param(plan_, at, "input");
        const auto* y = param(plan_, at, "output");
        if (ops_[at].op_name != name || ops_[at].tpc_kernel_name != "rope_tail_bf16" ||
            !pos || pos->role != act::Role::StepIn || pos->buffer != step_.positions || pos->view ||
            pos->span != step_.rows * sizeof(int32_t) || !x || !y ||
            x->role != act::Role::In || y->role != act::Role::Out) return false;
        for (const auto& p : plan_.records[at].params) {
            if (&p == pos || p.role == act::Role::External) continue;
            if ((&p != x && &p != y) || p.buffer != buffer || p.span != span) return false;
            if (!p.view) continue;
            const auto& v = *p.view;
            const uint64_t width = span / step_.rows / sizeof(uint16_t);
            if (v.va || v.dtype != ge::kTpcDtBf16 || v.size[0] != 128u || v.size[1] != width / 128u ||
                v.size[2] != 1u || v.size[3] != step_.rows || v.size[4] != 1u ||
                v.stride[0] != 1u || v.stride[1] != 128u || v.stride[3] != width) return false;
        }
        return true;
    }

    bool inputs(QkvGroup& g, uint64_t k_span, uint64_t q_span) const {
        if (!step_.decoder_norms) {
            if (g.q_rope == g.k_rope && q_span == k_span) return false;
            return read_of(g.q_rope, q_span, g.q) && read_of(g.k_rope, k_span, g.k) && g.q != g.q_out;
        }
        if (ops_[g.v_write].op_name != "attn_v_write" || plan_.buffers[step_.positions].dtype != ge::kTpcDtInt32)
            return false;
        g.q = g.q_out;
        g.k = g.k_rot;
        return head_rope(g.q_rope, "attn_q_rope", g.q, q_span) &&
               head_rope(g.k_rope, "attn_k_rope", g.k, k_span) &&
               head_norm(g.q_rope, g.q, q_span, "attn_q_norm", g.q_norm) &&
               head_norm(g.k_rope, g.k, k_span, "attn_k_norm", g.k_norm) &&
               unused(g, g.q, g.q_norm, g.last()) && unused(g, g.k, g.k_norm, g.last()) &&
               kept(g, g.q, g.q_norm, g.last()) && kept(g, g.k, g.k_norm, g.last());
    }
    bool read_of(uint32_t at, uint64_t span, size_t& out) const {
        uint32_t found = 0u;
        for (const act::ParamBinding& p : plan_.records[at].params) {
            if (p.role == act::Role::Out || !rows_of(&p) || p.span != span) continue;
            out = p.buffer, ++found;
        }
        return found == 1u;
    }
    // Five TPC records of one layer and lane, all of the step's rows; the attention after the fused launch.
    bool aligned(const QkvGroup& g) const {
        const OpDispatchRecord& w = ops_[g.k_write];
        for (const uint32_t at : {g.q_rope, g.k_rope, g.k_write, g.v_write, g.attention}) {
            const OpDispatchRecord& r = ops_[at];
            if (r.op_kind != StepOpKind::TPC || r.rows != step_.rows || r.layer_idx != w.layer_idx || r.microbatch_lane != w.microbatch_lane) return false;
        }
        // External table bindings may be absent from plan.records. For the
        // decoder, head_rope checks both records and layer_rope checks the table.
        return (step_.decoder_norms || (rope(g.q_rope) && rope(g.k_rope))) && g.attention > g.last();
    }
    // A rope: it reads a "table" of turns (DecoderRank::external) by the rows' "positions". Any other writer of the turned
    // rows (a scale behind the rope, say) leaves the group out.
    bool rope(uint32_t at) const {
        return ops_[at].tpc_kernel_name != ge::kRingAttnKernel && param(plan_, at, "table") != nullptr &&
               param(plan_, at, "positions") != nullptr;
    }
    // The group reads its queries, keys, values and positions and writes the turned rows, nothing else of the plan.
    bool only_inputs(const QkvGroup& g) const {
        for (const uint32_t at : {g.q_rope, g.k_rope, g.k_write, g.v_write}) {
            for (const act::ParamBinding& p : plan_.records[at].params) {
                const size_t b  = p.buffer;
                const bool   ok = writes(p.role) ? b == g.q_out || b == g.k_rot
                                                 : b == g.q || b == g.k || b == g.v || b == g.k_rot || b == step_.positions;
                if (of_plan(p.role) && !ok) return false;
            }
        }
        return true;
    }
    // Until the fused launch nothing else uses what the ropes wrote or writes over what the group reads; the turned keys
    // are the key write's alone.
    bool apart(const QkvGroup& g) const {
        if (g.q == g.k || g.q == g.v || g.k == g.v || g.k_rot == g.q || g.k_rot == g.v) return false;
        if (g.q_out == g.k || g.q_out == g.v || g.q_out == g.k_rot) return false;
        const uint32_t end = g.last(), all = static_cast<uint32_t>(plan_.records.size() - 1u);
        return unused(g, g.q_out, g.q_rope, end) && unused(g, g.k_rot, g.k_rope, all) && kept(g, g.q, g.q_rope, end) &&
               kept(g, g.k, g.k_rope, end) && kept(g, g.v, g.v_write, end);
    }
    bool unused(const QkvGroup& g, size_t buffer, uint32_t from, uint32_t end) const {
        return none(g, from, end, [&](const act::ParamBinding& p) { return p.buffer == buffer; });
    }
    bool kept(const QkvGroup& g, size_t buffer, uint32_t from, uint32_t end) const {
        const Bytes mine = bytes(buffer);
        return none(g, from, end, [&](const act::ParamBinding& p) { return writes(p.role) && (p.buffer == buffer || bytes(p.buffer).meets(mine)); });
    }
    // No record in (from, end] but the group's has a parameter of the plan `hit` takes.
    template <typename Hit>
    bool none(const QkvGroup& g, uint32_t from, uint32_t end, const Hit& hit) const {
        for (uint32_t i = from + 1u; i <= end && i < plan_.records.size(); ++i) {
            const auto& all = plan_.records[i].params;
            if (!g.has(i) && std::any_of(all.begin(), all.end(), [&](const act::ParamBinding& p) {
                    return of_plan(p.role) && p.buffer < plan_.buffers.size() && hit(p);
                })) return false;
        }
        return true;
    }
    Bytes bytes(size_t b) const { return {plan_.buffers[b].offset, plan_.buffers[b].bytes}; }

    const decltype(StepExecTrace::ops)& ops_;
    const act::ActivationPlan&          plan_;
    const QkvStep                       step_;
};

}  // namespace

std::vector<ScaledQuant> scaled_quants(const StepExecTrace& trace) {
    std::vector<ScaledQuant> out;
    const auto               runs = [&](size_t i, const char* kernel) { return trace.ops[i].tpc_kernel_name == kernel; };
    for (uint32_t i = 0u; i + 2u < trace.ops.size(); ++i) {
        if (runs(i, ge::kBlockScaleKernel) && runs(i + 1u, ge::kRowQuantCutKernel) && runs(i + 2u, ge::kRowQuantCutKernel)) {
            out.push_back({i, i + 1u, i + 2u});
        }
    }
    return out;
}

std::vector<ScaledQuant> joinable(const std::vector<ScaledQuant>& found, const act::ActivationPlan& plan) {
    std::vector<ScaledQuant> out;
    for (const ScaledQuant& q : found) {
        const auto *from = param(plan, q.scale, "out"), *peaks = param(plan, q.peaks, "t_in"), *rows = param(plan, q.codes, "t_in");
        const auto* codes = param(plan, q.codes, "t_codes");
        if (from == nullptr || peaks == nullptr || rows == nullptr || codes == nullptr) continue;
        const uint32_t wide = plan.buffers[from->buffer].row_elems, width = plan.buffers[codes->buffer].row_elems;
        const bool     same = from->buffer == peaks->buffer && from->buffer == rows->buffer;
        if (same && wide == 2u * width && ge::scaled_row_quant_takes(width)) out.push_back(q);
    }
    return out;
}

ge::TpcLaunchParams join_scaled_quant(const ge::TpcLaunchParams& scale, const ge::TpcLaunchParams& codes,
                                      const ge::TpcKernelSlot& kernel) {
    ge::TpcLaunchParams out = codes;
    out.kernel_text_hbm_va  = kernel.hbm_va;
    out.code_hash           = kernel.code_hash;
    out.tensors = {scale.tensors[kIn], scale.tensors[kWeightScales], scale.tensors[kRowScales], codes.tensors[kCodes],
                   codes.tensors[kScales]};
    out.srfs.clear();
    const uint32_t rows = codes.tensors[kCodes].dim_1_size;
    out.grid_size[0]    = rows;
    out.box_size[0]     = up(rows, 24u);
    out.grid_size[1] = out.box_size[1] = 1u;
    return out;
}

const char* fused_quant_kernel(FusedQuantKind kind) noexcept {
    if (kind == FusedQuantKind::PostNorm) return "core_fused_post_norm_row_quant_f8";
    return kind == FusedQuantKind::Gate ? binders::kFusedSigmoidMulRowQuantKernel : binders::kFusedScaleNormRowQuantKernel;
}

std::vector<FusedQuant> fused_quants(const StepExecTrace& trace) {
    std::vector<FusedQuant> out;
    if (!binders::fused_row_quant_f8_from_env()) return out;
    for (uint32_t i = 0u; i + 1u < trace.ops.size(); ++i) {
        const OpDispatchRecord &a = trace.ops[i], &b = trace.ops[i + 1u];
        const bool gate = a.tpc_kernel_name == kGateKernel, norm = a.tpc_kernel_name == kNormKernel;
        const bool quant = b.tpc_kernel_name == ge::kRowQuantKernel || b.tpc_kernel_name == ge::kRowQuantPlainKernel;
        const bool same  = a.layer_idx == b.layer_idx && a.microbatch_lane == b.microbatch_lane && a.rows == b.rows;
        if (!quant || !same) continue;
        if (a.tpc_kernel_name == ge::kNormAddNormKernel) out.push_back({FusedQuantKind::PostNorm, i, i + 1u});
        else if (gate || norm) out.push_back({gate ? FusedQuantKind::Gate : FusedQuantKind::Norm, i, i + 1u});
    }
    return out;
}

std::vector<FusedQuant> joinable(const std::vector<FusedQuant>& found, const act::ActivationPlan& plan,
                                 const FusedQuantSlots& slots) {
    std::vector<FusedQuant> out;
    if (!binders::fused_row_quant_f8_from_env()) return out;
    for (const FusedQuant& q : found) {
        const ge::TpcKernelSlot* slot = slots.get(q.kind);
        if (usable(slot, q.kind) && PlannedPair(plan, q).fits()) out.push_back(q);
    }
    return out;
}

bool join_gate_quant(const ge::TpcLaunchParams& gate, const ge::TpcLaunchParams& quant, const ge::TpcKernelSlot* kernel,
                     ge::TpcLaunchParams& out, std::string* err) {
    if (gate.tensors.size() != 3u || gate.srfs.empty() || gate.srfs[0] != 0u) return refuse(err, "the first launch is no gate with rows of its own");
    const ge::BlockTpcTensor &x = gate.tensors[0], &by = gate.tensors[1];
    QuantTensors q;
    Rows         n;
    if (!same_rows(gate, gate.tensors[2], quant, kernel, FusedQuantKind::Gate, q, n, err)) return false;
    if (!dense(x, ge::kTpcDtBf16, n.width, n.rows) || !dense(by, ge::kTpcDtBf16, n.width, n.rows)) return refuse(err, "the gate has rows of another width, count or type");
    if (!apart({n.wide(x), n.wide(by)}, {n.codes(*q.codes), n.scales(va(*q.scales))})) return refuse(err, "a written buffer lies on one that is read");
    binders::ArgTable args;
    args.tensor("x", binders::tensor_2d(va(x), ge::kTpcDtBf16, n.width, n.rows)).tensor("gate", binders::tensor_2d(va(by), ge::kTpcDtBf16, n.width, n.rows));
    return bind(FusedQuantKind::Gate, args, q, n, *kernel, out, err);
}

bool join_norm_quant(const ge::TpcLaunchParams& norm, const ge::TpcLaunchParams& quant, uint64_t ones_va,
                     const ge::TpcKernelSlot* kernel, ge::TpcLaunchParams& out, std::string* err) {
    // x, residual, gamma, residual_out, norm_out; epsilon, weight_offset
    if (norm.tensors.size() != 5u || norm.srfs.size() != 2u) return refuse(err, "the first launch is no dual output norm");
    const ge::BlockTpcTensor &x = norm.tensors[0], &from = norm.tensors[1], &gamma = norm.tensors[2], &to = norm.tensors[3], &made = norm.tensors[4];
    QuantTensors q;
    Rows         n;
    if (!same_rows(norm, made, quant, kernel, FusedQuantKind::Norm, q, n, err)) return false;
    if (!dense(x, ge::kTpcDtBf16, n.width, n.rows) || !dense(from, ge::kTpcDtBf16, n.width, n.rows) ||
        !dense(to, ge::kTpcDtBf16, n.width, n.rows) || !dense(gamma, ge::kTpcDtBf16, n.width)) {
        return refuse(err, "the norm has rows of another width, count or type");
    }
    std::vector<Bytes> reads{n.wide(x), {va(gamma), uint64_t(n.width) * sizeof(uint16_t)}, n.scales(ones_va)};
    if (va(from) != va(to)) reads.push_back(n.wide(from));
    if (!apart(reads, {n.wide(to), n.codes(*q.codes), n.scales(va(*q.scales))}) || n.wide(made).meets(n.wide(to))) {
        return refuse(err, "a written buffer lies on one that is read");
    }
    const auto        rows_at = [&](const ge::BlockTpcTensor& t) { return binders::tensor_2d(va(t), ge::kTpcDtBf16, n.width, n.rows); };
    binders::ArgTable args;
    args.tensor("x", rows_at(x)).tensor("res_in", rows_at(from)).tensor("res_out", rows_at(to));
    args.tensor("block_scale", binders::tensor_1d(ones_va, ge::kTpcDtFp32, n.rows)).tensor("gamma", binders::tensor_1d(va(gamma), ge::kTpcDtBf16, n.width));
    args.scalar("epsilon", {binders::ArgType::Float, norm.srfs[0]}).scalar("weight_offset", {binders::ArgType::Float, norm.srfs[1]});
    return bind(FusedQuantKind::Norm, args, q, n, *kernel, out, err);
}

bool join_post_norm_quant(const ge::TpcLaunchParams& norm, const ge::TpcLaunchParams& quant,
                          const ge::TpcKernelSlot* kernel, ge::TpcLaunchParams& out, std::string* err) {
    const auto& t = norm.tensors;  // x, residual, post_gamma, gamma, residual_out, norm_out
    if (t.size() != 6u || norm.srfs.size() != 4u) return refuse(err, "expected a post norm, add and norm");
    QuantTensors q;
    Rows         n;
    if (!same_rows(norm, t[5], quant, kernel, FusedQuantKind::PostNorm, q, n, err)) return false;
    const auto whole = [&](const ge::TpcLaunchParams& p) {
        return p.grid_size[0] == n.rows &&
               std::all_of(std::begin(p.grid_size) + 1, std::end(p.grid_size), [](uint32_t d) { return d == 1u; });
    };
    if (n.width > kPostNormMaxWidth || !whole(norm) || !whole(quant)) return refuse(err, "unsupported post norm grid or width");
    if (!dense(t[0], ge::kTpcDtBf16, n.width, n.rows) || !dense(t[1], ge::kTpcDtBf16, n.width, n.rows) ||
        !dense(t[2], ge::kTpcDtBf16, n.width) || !dense(t[3], ge::kTpcDtBf16, n.width) ||
        !dense(t[4], ge::kTpcDtBf16, n.width, n.rows)) return refuse(err, "invalid post norm tensor");
    const uint64_t gain_bytes = uint64_t(n.width) * sizeof(uint16_t);
    std::vector<Bytes> reads{n.wide(t[0]), {va(t[2]), gain_bytes}, {va(t[3]), gain_bytes}};
    if (va(t[1]) != va(t[4])) reads.push_back(n.wide(t[1]));
    if (n.wide(t[4]).meets(n.wide(t[5])) || !apart(reads, {n.wide(t[4]), n.codes(*q.codes), n.scales(va(*q.scales))}))
        return refuse(err, "overlapping post norm buffers");

    // Reuse the checked lead descriptors and all four SRF words verbatim. The store writes raw FP8 bytes.
    ge::TpcLaunchParams one = norm;
    one.kernel_text_hbm_va = kernel->hbm_va;
    one.code_hash = kernel->code_hash;
    one.small_vlm = kernel->image.small_vlm;
    one.tensors[5] = ge::make_tpc_tensor_2d(va(*q.codes), ge::kTpcDtUint8, n.width, n.rows, false);
    one.tensors.push_back(*q.scales);
    one.box_size[0] = up(n.rows, 24u);
    out = std::move(one);
    return true;
}

bool join_qkv_rope_kvwrite(bool enabled, const qkv::Shape& shape, const qkv::Buffers& buffers,
                           const ge::TpcKernelSlot* kernel, ge::TpcLaunchParams& out,
                           std::string* err) {
    if (!enabled) return false;
    if (!kernel || !kernel->loaded || kernel->name != qkv::name || kernel->image.small_vlm ||
        !kernel->image.has_metadata || kernel->image.special_function_used || kernel->image.rodata_size) {
        if (err) *err = "unavailable or incompatible QKV FP4 image";
        return false;
    }
    if (qkv::bind(shape, buffers, kernel->hbm_va, kernel->code_hash, out)) return true;
    if (err) *err = "invalid QKV shape, address, span or overlap";
    return false;
}

bool fused_qkv_from_env() noexcept { return oncard::parse_switch(std::getenv(kFusedQkvEnv)); }

std::vector<QkvGroup> qkv_groups(const StepExecTrace& trace, const act::ActivationPlan& plan, const QkvStep& step) {
    std::vector<QkvGroup> out;
    if (!qkv_join_takes(step.rows) || step.positions >= plan.buffers.size() || plan.records.size() != trace.ops.size()) return out;
    const QkvFinder finder(trace, plan, step);
    for (uint32_t i = 0u; i < trace.ops.size(); ++i) {
        QkvGroup g;
        const bool key_write = trace.ops[i].tpc_kernel_name == ge::kRingWriteKernel && trace.ops[i].op_name == kKeyWrite;
        if (key_write && finder.group(i, g)) out.push_back(g);
    }
    return out;
}

bool qkv_epsilon(const ge::OpNormPayload* q_norm, const ge::OpNormPayload* k_norm, float& out, std::string* why) {
    auto refuse = [&](const char* msg) {
        if (why != nullptr) *why = msg;
        return false;
    };
    if (q_norm == nullptr || k_norm == nullptr) return refuse("layer lacks attn_q_norm or attn_k_norm payload (notes, A3)");
    if (!q_norm->no_weight || !k_norm->no_weight) {
        return refuse("layer has weighted Q/K norm; core_fused_qkv_rope_kv_write requires unweighted norm (notes, A3)");
    }
    if (q_norm->hidden_size != 128u || k_norm->hidden_size != 128u) {
        return refuse("layer Q/K norm hidden_size is not 128 (notes, A3)");
    }
    const float q_eps = static_cast<float>(q_norm->eps), k_eps = static_cast<float>(k_norm->eps);
    const uint32_t bits = std::bit_cast<uint32_t>(q_eps), exponent = (bits >> 23u) & 0xFFu;
    if (q_eps != k_eps || (bits >> 31u) != 0u || exponent == 0u || exponent == 0xFFu || !(q_eps < 1.0f)) {
        return refuse("layer Q/K norm eps invalid or mismatched (notes, A3)");
    }
    out = q_eps;
    return true;
}

// ---- Bar 6: CoreChainAutoFuser (BANZ_CORE_CHAIN_AUTOFUSE) ----

bool chain_autofuse_from_env() noexcept { return oncard::parse_switch(std::getenv(kChainAutofuseEnv)); }

namespace {

bool is_tpc(const OpDispatchRecord& r) noexcept { return r.op_kind == StepOpKind::TPC; }

bool same_group_ctx(const OpDispatchRecord& a, const OpDispatchRecord& b) noexcept {
    return is_tpc(a) && is_tpc(b) && a.layer_idx == b.layer_idx && a.microbatch_lane == b.microbatch_lane &&
           a.rows == b.rows;
}

bool feeds_buffer(const act::ActivationPlan& plan, uint32_t producer, uint32_t consumer) {
    if (producer >= plan.records.size() || consumer >= plan.records.size()) return false;
    for (const act::ParamBinding& out : plan.records[producer].params) {
        if (!of_plan(out.role) || !writes(out.role)) continue;
        for (const act::ParamBinding& in : plan.records[consumer].params) {
            if (!of_plan(in.role) || in.role == act::Role::Out) continue;
            if (in.buffer == out.buffer) return true;
        }
    }
    return false;
}

bool is_norm_kernel(const std::string& k) noexcept {
    return k == "rms_norm_bf16" || k == "residual_add_rms_norm_bf16" || k == ge::kNormAddNormKernel;
}

bool is_quant_kernel(const std::string& k) noexcept {
    return k == ge::kRowQuantKernel || k == ge::kRowQuantPlainKernel || k == ge::kRowQuantCutKernel;
}

bool is_scale_kernel(const std::string& k) noexcept { return k == ge::kBlockScaleKernel; }

bool is_rope_kernel(const std::string& k) noexcept {
    return k == ge::kRopeTailKernel || k == ge::kHeadNormRopeKernel;
}

bool is_kv_write_kernel(const std::string& k) noexcept { return k == ge::kRingWriteKernel; }

bool is_residual_add_or_norm(const std::string& k) noexcept {
    return k == "residual_add_bf16" || k == "residual_add_rms_norm_bf16" || k == ge::kNormAddNormKernel;
}

}  // namespace

ChainAutofuseReport CoreChainAutoFuser::analyze(const StepExecTrace& trace, const act::ActivationPlan& plan,
                                                bool enabled) const {
    ChainAutofuseReport rep{};
    if (!enabled) return rep;
    rep.enabled = true;
    const auto& ops = trace.ops;
    if (plan.records.size() != ops.size()) return rep;

    auto claim_group = [&](ChainKind kind, std::vector<uint32_t> members) {
        ChainGroup g{kind, std::move(members)};
        rep.barriers_removed += g.barriers_removed();
        if (kind == ChainKind::ScaleNormQuant) ++rep.scale_norm_quant;
        else if (kind == ChainKind::QkvRopeKvWrite) ++rep.qkv_rope_kv_write;
        else ++rep.residual_norm;
        rep.groups.push_back(std::move(g));
    };

    for (uint32_t i = 0u; i < ops.size();) {
        // 1. Scale + Norm + Quant (3 adjacent) or Norm + Quant (2 adjacent).
        if (i + 2u < ops.size() && same_group_ctx(ops[i], ops[i + 1u]) && same_group_ctx(ops[i + 1u], ops[i + 2u]) &&
            is_scale_kernel(ops[i].tpc_kernel_name) && is_norm_kernel(ops[i + 1u].tpc_kernel_name) &&
            is_quant_kernel(ops[i + 2u].tpc_kernel_name) && feeds_buffer(plan, i, i + 1u) &&
            feeds_buffer(plan, i + 1u, i + 2u)) {
            claim_group(ChainKind::ScaleNormQuant, {i, i + 1u, i + 2u});
            i += 3u;
            continue;
        }
        if (i + 1u < ops.size() && same_group_ctx(ops[i], ops[i + 1u]) &&
            is_norm_kernel(ops[i].tpc_kernel_name) && is_quant_kernel(ops[i + 1u].tpc_kernel_name) &&
            feeds_buffer(plan, i, i + 1u)) {
            claim_group(ChainKind::ScaleNormQuant, {i, i + 1u});
            i += 2u;
            continue;
        }
        // 2. QKV + RoPE + KV write: adjacent rope(s) followed by ring write(s) in same layer/lane/rows.
        if (i + 2u < ops.size() && is_rope_kernel(ops[i].tpc_kernel_name)) {
            uint32_t j = i + 1u;
            while (j < ops.size() && same_group_ctx(ops[i], ops[j]) && is_rope_kernel(ops[j].tpc_kernel_name)) ++j;
            uint32_t k = j;
            while (k < ops.size() && same_group_ctx(ops[i], ops[k]) && is_kv_write_kernel(ops[k].tpc_kernel_name)) ++k;
            if (k > j && (k - i) >= 2u) {
                bool linked = false;
                for (uint32_t r = i; r < j && !linked; ++r) {
                    for (uint32_t w = j; w < k && !linked; ++w) linked = feeds_buffer(plan, r, w);
                }
                if (linked) {
                    std::vector<uint32_t> members;
                    for (uint32_t m = i; m < k; ++m) members.push_back(m);
                    claim_group(ChainKind::QkvRopeKvWrite, std::move(members));
                    i = k;
                    continue;
                }
            }
        }
        // 3. Residual + Norm (2 adjacent).
        if (i + 1u < ops.size() && same_group_ctx(ops[i], ops[i + 1u]) &&
            is_residual_add_or_norm(ops[i].tpc_kernel_name) && ops[i + 1u].tpc_kernel_name == "rms_norm_bf16" &&
            feeds_buffer(plan, i, i + 1u)) {
            claim_group(ChainKind::ResidualNorm, {i, i + 1u});
            i += 2u;
            continue;
        }
        ++i;
    }
    return rep;
}

ChainAutofuseReport autofuse_chains(const StepExecTrace& trace, const act::ActivationPlan& plan) {
    return CoreChainAutoFuser{}.analyze(trace, plan, chain_autofuse_from_env());
}

bool MatrixCut::takes(const ge::MmeShapeKey& key) const noexcept {
    return key.m <= rows && key.n > outputs && key.batch == 1u && key.trans_a == 0u && key.trans_b == 1u &&
           key.dtype == ge::MmeDType::FP8_143 && key.out_dtype == ge::MmeDType::FP32 &&
           uint64_t(outputs) * key.k >= least_bytes;
}

ge::MmeShapeKey MatrixCut::piece(const ge::MmeShapeKey& key, uint32_t first) const noexcept {
    ge::MmeShapeKey p = key;
    p.n               = std::min(outputs, key.n - first);
    p.c_row_stride    = key.m > 1u ? key.c_pitch() : 0u;
    return p;
}

bool matrix_cut_from(const std::string& text, MatrixCut& out, std::string* err) {
    out = MatrixCut{};
    if (text.empty() || text == "0") return true;
    char      rest = 0;
    const int n = std::sscanf(text.c_str(), "%u:%u:%u%c", &out.rows, &out.outputs, &out.least_bytes, &rest);
    const bool whole = n == 3 || (n == 2 && std::count(text.begin(), text.end(), ':') == 1 && text.back() >= '0' && text.back() <= '9');
    if (whole && out.rows > 0u && out.outputs > 0u && out.outputs % 128u == 0u) return true;
    out = MatrixCut{};
    if (err != nullptr) *err = "BANZ_CORE_DECODER_MATRIX_CUT: '" + text + "' is not <rows>:<outputs in whole 128s>[:<least bytes>]";
    return false;
}

}  // namespace banz::core::decoder
