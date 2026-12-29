// SPDX-License-Identifier: Apache-2.0
// CTest core_decoder_fused_joins: a gate or a dual output norm and the row quant behind it as one launch
// (BANZ_CORE_FUSED_ROW_QUANT_F8, banz/core/decoder/decoder_joins.hpp). Nothing with the switch off; both kinds with it on,
// from the records of a step to the packed launch; planted faults in the records, the plan, the slots and the launches,
// each a single change to a pair that joins. No card. Links decoder_joins, kernel_binders, _pack, _fused and scal_packets.
#include "banz/core/decoder/decoder_joins.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace dec = banz::core::decoder;
namespace act = banz::act;
namespace kb  = banz::binders;

namespace {

using Kind = dec::FusedQuantKind;

constexpr const char* kSwitch = "BANZ_CORE_FUSED_ROW_QUANT_F8";
constexpr uint32_t    kW = 1024u, kR = 48u;
constexpr uint64_t    kArena = 0x10000000ull, kGamma = 0x20000000ull, kOnes = 0x30000000ull;
constexpr uint32_t    kEps = 0x358637bdu, kOffset = 0x3f800000u;  // 1e-6, 1.0

int  g_checks = 0, g_failures = 0;
void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) ++g_failures, std::printf("[FAIL] %s\n", what.c_str());
}

const char* name_of(Kind kind) { return kind == Kind::Gate ? "gate" : "norm"; }

// A step of one pair, with a launch before and behind it, its plan and its two bound launches.
struct Pair {
    Kind                   kind;
    bool                   plain;  // the quant by ge::kRowQuantPlainKernel, else ge::kRowQuantKernel
    banz::StepExecTrace    trace;
    act::ActivationPlan    plan;
    ge::TpcKernelSlot      gate, norm;
    ge::TpcLaunchParams    lead, quant;
    uint64_t               ones = kOnes;

    act::PlannedBuffer& buffer(const std::string& name) {
        return *std::find_if(plan.buffers.begin(), plan.buffers.end(), [&](const act::PlannedBuffer& b) { return b.name == name; });
    }
    act::ParamBinding& param(uint32_t at, const std::string& name) {
        auto& all = plan.records[at].params;
        return *std::find_if(all.begin(), all.end(), [&](const act::ParamBinding& p) { return p.param == name; });
    }
    const ge::TpcKernelSlot* slot() const { return kind == Kind::Gate ? &gate : &norm; }
    std::vector<dec::FusedQuant> joins() const { return dec::joinable(dec::fused_quants(trace), plan, {&gate, &norm}); }
    bool launch(ge::TpcLaunchParams& out, std::string* err) const {
        return kind == Kind::Gate ? dec::join_gate_quant(lead, quant, &gate, out, err) : dec::join_norm_quant(lead, quant, ones, &norm, out, err);
    }
};

ge::TpcKernelSlot slot_of(Kind kind) {
    ge::TpcKernelSlot s;
    s.name      = dec::fused_quant_kernel(kind);
    s.loaded    = true;
    s.hbm_va    = kind == Kind::Gate ? 0x5000ull : 0x9000ull;
    s.code_hash = kind == Kind::Gate ? 5u : 9u;
    return s;
}

uint32_t add_buffer(Pair& p, const char* name, ge::TpcTensorDataType type, uint32_t row_elems, uint64_t bytes, uint32_t last) {
    act::PlannedBuffer b;
    b.name = name, b.dtype = type, b.row_elems = row_elems, b.bytes = bytes, b.last = last;
    b.offset = p.plan.arena_bytes;
    p.plan.arena_bytes += (bytes + 255u) / 256u * 256u;
    p.plan.buffers.push_back(b);
    return uint32_t(p.plan.buffers.size() - 1u);
}

void bind(Pair& p, uint32_t at, const char* param, act::Role role, uint32_t buffer) {
    act::ParamBinding b;
    b.param = param, b.role = role, b.buffer = buffer;
    b.span = role == act::Role::Weight ? 0u : p.plan.buffers[buffer].bytes;
    p.plan.records[at].params.push_back(b);
}

Pair pair_of(Kind kind, bool plain, uint32_t w = kW, uint32_t r = kR) {
    using act::Role;
    Pair p{kind, plain, {}, {}, slot_of(Kind::Gate), slot_of(Kind::Norm), {}, {}};
    const char* quant = plain ? ge::kRowQuantPlainKernel : ge::kRowQuantKernel;
    for (const char* kernel : {"rms_norm_bf16", kind == Kind::Gate ? "sigmoid_mul_bf16" : "residual_add_rms_norm_bf16", quant, "rms_norm_bf16"}) {
        banz::OpDispatchRecord op;
        op.dispatch_idx = uint32_t(p.trace.ops.size()), op.layer_idx = 3, op.rows = r, op.tpc_kernel_name = kernel;
        p.trace.ops.push_back(op);
    }
    p.plan.records.resize(4u);
    const uint64_t wide  = uint64_t(w) * r * 2u;
    const uint32_t x     = add_buffer(p, "x", ge::kTpcDtBf16, w, wide, 2u);
    const uint32_t other = add_buffer(p, kind == Kind::Gate ? "gate" : "stream", ge::kTpcDtBf16, w, wide, 3u);
    // The decoder keeps gated rows in place; a norm writes rows of its own.
    const uint32_t made   = kind == Kind::Gate ? x : add_buffer(p, "made", ge::kTpcDtBf16, w, wide, 2u);
    const uint32_t codes  = add_buffer(p, "codes", ge::kTpcDtFp8_143, w, uint64_t(w) * r, 3u);
    const uint32_t scales = add_buffer(p, "scales", ge::kTpcDtFp32, 1u, uint64_t(r) * 4u, 3u);
    if (kind == Kind::Gate) {
        bind(p, 1u, "attn", Role::In, x), bind(p, 1u, "gate", Role::In, other), bind(p, 1u, "out", Role::Out, made);
    } else {
        bind(p, 1u, "x", Role::In, x), bind(p, 1u, "residual", Role::In, other), bind(p, 1u, "gamma", Role::Weight, 0u);
        bind(p, 1u, "norm_out", Role::Out, made), bind(p, 1u, "residual_out", Role::Out, other);
    }
    bind(p, 2u, "t_in", Role::In, made);
    if (!plain) bind(p, 2u, "t_weight", Role::In, made);
    bind(p, 2u, plain ? "t_codes" : "t_out_f8", Role::Out, codes), bind(p, 2u, "t_scales", Role::Out, scales);

    const auto at   = [&](uint32_t b) { return kArena + p.plan.buffers[b].offset; };
    const auto rows = [&](uint32_t b) { return kb::to_block(kb::tensor_2d(at(b), ge::kTpcDtBf16, w, r)); };
    const auto f8   = kb::to_block(kb::tensor_2d(at(codes), ge::kTpcDtFp8_143, w, r)), sc = kb::to_block(kb::tensor_1d(at(scales), ge::kTpcDtFp32, r));
    if (kind == Kind::Gate) {
        p.lead.tensors      = {rows(x), rows(other), rows(made)};
        p.lead.srfs         = {0u, 0u};
        p.lead.grid_size[0] = w / 128u, p.lead.grid_size[1] = r;
    } else {
        p.lead.tensors      = {rows(x), rows(other), kb::to_block(kb::tensor_1d(kGamma, ge::kTpcDtBf16, w)), rows(other), rows(made)};
        p.lead.srfs         = {kEps, kOffset};
        p.lead.grid_size[0] = r;
    }
    p.quant.tensors = plain ? std::vector<ge::BlockTpcTensor>{rows(made), f8, sc} : std::vector<ge::BlockTpcTensor>{rows(made), kb::to_block(kb::tensor_1d(at(made), ge::kTpcDtBf16, 1u)), f8, sc};
    if (!plain) p.quant.srfs = {ge::kRowQuantPlain, 0u, 0x3f800000u, 0u, r};
    p.quant.grid_size[0] = r;
    return p;
}

uint64_t va(const ge::BlockTpcTensor& t) { return uint64_t(t.base_addr_high) << 32u | t.base_addr_low; }

void set_va(ge::BlockTpcTensor& t, uint64_t at) { t.base_addr_low = uint32_t(at), t.base_addr_high = uint32_t(at >> 32u); }

void switch_off() {
    for (const char* value : {static_cast<const char*>(nullptr), "", "0", "off", "ON", "true", "2", "1 "}) {
        value != nullptr ? setenv(kSwitch, value, 1) : unsetenv(kSwitch);
        for (const Kind kind : {Kind::Gate, Kind::Norm}) {
            const Pair        p    = pair_of(kind, true);
            const std::string what = std::string(name_of(kind)) + ", switch " + (value != nullptr ? "'" + std::string(value) + "'" : "unset");
            check(dec::fused_quants(p.trace).empty(), what + ": no candidates");
            check(dec::joinable({{kind, 1u, 2u}}, p.plan, {&p.gate, &p.norm}).empty(), what + ": a pair found before does not join");
        }
    }
}

void joined(Kind kind, bool plain, uint32_t w, uint32_t r) {
    const Pair        p    = pair_of(kind, plain, w, r);
    const std::string what = std::string(name_of(kind)) + (plain ? ", plain quant " : ", row quant ") + std::to_string(w) + " x " + std::to_string(r);
    const auto        all  = p.joins();
    check(all.size() == 1u && all[0].kind == kind && all[0].lead == 1u && all[0].quant == 2u, what + ": one join, at the pair");
    ge::TpcLaunchParams out{};
    std::string         err;
    check(p.launch(out, &err), what + ": " + err);
    // The kernels' own argument order, written out by hand from their void main(...).
    const size_t c = plain ? 1u : 2u;
    std::vector<uint64_t> want;
    if (kind == Kind::Gate) want = {va(p.lead.tensors[0]), va(p.lead.tensors[1]), va(p.quant.tensors[c]), va(p.quant.tensors[c + 1u])};
    else want = {va(p.lead.tensors[0]), kOnes, va(p.lead.tensors[1]), kGamma, va(p.lead.tensors[3]), va(p.quant.tensors[c]), va(p.quant.tensors[c + 1u])};
    check(out.tensors.size() == want.size(), what + ": its tensors");
    for (size_t i = 0u; i < want.size() && i < out.tensors.size(); ++i) check(va(out.tensors[i]) == want[i], what + ": tensor " + std::to_string(i));
    check(out.srfs == (kind == Kind::Gate ? std::vector<uint32_t>{} : std::vector<uint32_t>{kEps, kOffset}), what + ": its scalars");
    check(out.grid_size[0] == r && out.grid_size[1] == 1u && out.box_size[0] == (r + 23u) / 24u, what + ": a member a row");
    check(out.kernel_text_hbm_va == p.slot()->hbm_va && out.code_hash == p.slot()->code_hash, what + ": its kernel");
}

// Both pairs in one step, and records that look like a pair and are none.
void found_in_a_step() {
    banz::StepExecTrace t = pair_of(Kind::Gate, false).trace;
    for (const auto& op : pair_of(Kind::Norm, true).trace.ops) t.ops.push_back(op);
    const auto all = dec::fused_quants(t);
    check(all.size() == 2u && all[0].kind == Kind::Gate && all[0].lead == 1u && all[1].kind == Kind::Norm && all[1].lead == 5u && all[1].quant == 6u, "both pairs of a step");
    check(dec::scaled_quants(t).empty(), "the join of the scaled SwiGLU quant takes neither");
    check(dec::fused_quants({}).empty(), "a step without records");
}

struct Fault {
    const char*                what;
    Kind                       kind;
    std::function<void(Pair&)> plant;
};

// Faults the records, the plan or the slots show: no join, so the step keeps its two launches.
void planted_in_the_plan() {
    const std::vector<Fault> faults{
        {"another launch between the two", Kind::Gate, [](Pair& p) { p.trace.ops.insert(p.trace.ops.begin() + 2, p.trace.ops[0]); }},
        {"the quant of another layer", Kind::Gate, [](Pair& p) { p.trace.ops[2].layer_idx = 4; }},
        {"the quant of the other lane", Kind::Norm, [](Pair& p) { p.trace.ops[2].microbatch_lane = 1u; }},
        {"records of other row counts", Kind::Norm, [](Pair& p) { p.trace.ops[2].rows = kR - 1u; }},
        {"a quant cut over the cores", Kind::Gate, [](Pair& p) { p.trace.ops[2].tpc_kernel_name = ge::kRowQuantCutKernel; }},
        {"a decoder's block scales in place of the norm", Kind::Norm, [](Pair& p) { p.trace.ops[1].tpc_kernel_name = ge::kBlockScaleKernel; }},
        {"a norm without the residual add", Kind::Norm, [](Pair& p) { p.trace.ops[1].tpc_kernel_name = "rms_norm_bf16"; }},
        {"codes of another width (SwiGLU)", Kind::Gate, [](Pair& p) { p.buffer("codes").row_elems = kW / 2u, p.param(2u, "t_codes").span /= 2u; }},
        {"gate rows of twice the width (packed gates)", Kind::Gate, [](Pair& p) { p.buffer("gate").row_elems = 2u * kW, p.param(1u, "gate").span *= 2u; }},
        {"a residual of another width", Kind::Norm, [](Pair& p) { p.buffer("stream").row_elems = kW + 128u; }},
        {"codes of fewer rows", Kind::Norm, [](Pair& p) { p.param(2u, "t_codes").span -= kW; }},
        {"codes with a part of a row", Kind::Norm, [](Pair& p) { p.param(2u, "t_codes").span += 128u; }},
        {"scales of fewer rows", Kind::Gate, [](Pair& p) { p.param(2u, "t_scales").span -= 4u; }},
        {"FP32 rows into the norm", Kind::Norm, [](Pair& p) { p.buffer("x").dtype = ge::kTpcDtFp32; }},
        {"the quant reads another buffer (gate)", Kind::Gate, [](Pair& p) { p.param(2u, "t_in").buffer = p.param(1u, "gate").buffer; }},
        {"the quant reads another buffer (norm)", Kind::Norm, [](Pair& p) { p.param(2u, "t_in").buffer = p.param(1u, "x").buffer; }},
        {"the gated rows are read again later", Kind::Gate, [](Pair& p) { p.buffer("x").last = 3u; }},
        {"the normed rows are read again later", Kind::Norm, [](Pair& p) { p.buffer("made").last = 3u; }},
        {"codes on the gate's bytes (not held)", Kind::Gate, [](Pair& p) { p.buffer("codes").offset = p.buffer("gate").offset; }},
        {"codes on the end of the stream", Kind::Norm, [](Pair& p) { p.buffer("codes").offset = p.buffer("stream").offset + p.buffer("stream").bytes - 256u; }},
        {"scales on the codes", Kind::Gate, [](Pair& p) { p.buffer("scales").offset = p.buffer("codes").offset; }},
        {"the new stream on the norm's input", Kind::Norm, [](Pair& p) { p.param(1u, "residual_out").buffer = p.param(1u, "x").buffer; }},
        {"a column slice of the rows", Kind::Gate, [](Pair& p) { p.param(1u, "attn").view = kb::tensor_2d(0u, ge::kTpcDtBf16, kW, kR); }},
        {"a parameter the plan does not have", Kind::Norm, [](Pair& p) { p.param(1u, "gamma").param = "beta"; }},
        {"a pair past the plan's end", Kind::Gate, [](Pair& p) { p.plan.records.resize(2u); }},
        {"a kernel without an address", Kind::Gate, [](Pair& p) { p.gate.hbm_va = 0u; }},
        {"a kernel that is not loaded", Kind::Norm, [](Pair& p) { p.norm.loaded = false; }},
        {"the other pair's kernel", Kind::Norm, [](Pair& p) { p.norm.name = p.gate.name; }},
    };
    uint32_t called = 0u;
    for (const Fault& f : faults) {
        Pair p = pair_of(f.kind, true);
        check(p.joins().size() == 1u, std::string("before the fault it joins: ") + f.what);
        f.plant(p);
        const bool caught = p.joins().empty();
        check(caught, std::string("planted: ") + f.what), called += caught ? 1u : 0u;
    }
    for (const Kind kind : {Kind::Gate, Kind::Norm}) {
        const Pair p = pair_of(kind, true), narrow = pair_of(kind, true, kW + 64u);
        check(dec::joinable(dec::fused_quants(p.trace), p.plan, {}).empty(), std::string("planted: no slot, ") + name_of(kind));
        check(narrow.joins().empty(), std::string("planted: a width of no whole 128s, ") + name_of(kind));
    }
    std::printf("[INFO] %u of %zu faults in a plan called, and 4 without a slot or of a wrong width\n", called, faults.size());
}

// The same rules on the addresses of two bound launches; `out` stays as it was.
void planted_in_the_launches() {
    const std::vector<Fault> faults{
        {"a gate packed behind its rows (gate_mode 1)", Kind::Gate, [](Pair& p) { p.lead.srfs[0] = 1u; }},
        {"the quant reads other rows (gate)", Kind::Gate, [](Pair& p) { set_va(p.quant.tensors[0], va(p.quant.tensors[0]) + 256u); }},
        {"the quant reads other rows (norm)", Kind::Norm, [](Pair& p) { set_va(p.quant.tensors[0], va(p.quant.tensors[0]) + (1ull << 32u)); }},
        {"a quant with SwiGLU", Kind::Gate, [](Pair& p) { p.quant.srfs[0] = ge::kRowQuantSwiglu; }},
        {"gate rows of another count", Kind::Gate, [](Pair& p) { p.lead.tensors[1].dim_1_size = kR - 1u; }},
        {"a gamma of another width", Kind::Norm, [](Pair& p) { p.lead.tensors[2].dim_0_size = kW / 2u; }},
        {"rows that do not lie side by side", Kind::Norm, [](Pair& p) { p.lead.tensors[0].dim_1_stride = 2u * kW; }},
        {"FP32 rows into the norm", Kind::Norm, [](Pair& p) { p.lead.tensors[0].tensor_config = (p.lead.tensors[0].tensor_config & ~0xFu) | uint32_t(ge::kTpcDtFp32); }},
        {"a quant of a part of the rows", Kind::Norm, [](Pair& p) { p.quant.base_cord[0] = 1u; }},
        {"codes on the gate's rows", Kind::Gate, [](Pair& p) { set_va(p.quant.tensors[2], va(p.lead.tensors[1])); }},
        {"codes on the new stream", Kind::Norm, [](Pair& p) { set_va(p.quant.tensors[2], va(p.lead.tensors[3])); }},
        {"scales on the row scales", Kind::Norm, [](Pair& p) { set_va(p.quant.tensors[3], kOnes); }},
        {"a stream moved by a row", Kind::Norm, [](Pair& p) { set_va(p.lead.tensors[3], va(p.lead.tensors[3]) + 2u * kW); }},
        {"no row scales", Kind::Norm, [](Pair& p) { p.ones = 0u; }},
        {"a kernel without an address (gate)", Kind::Gate, [](Pair& p) { p.gate.hbm_va = 0u; }},
        {"a kernel without an address (norm)", Kind::Norm, [](Pair& p) { p.norm.hbm_va = 0u; }},
    };
    uint32_t called = 0u;
    for (const Fault& f : faults) {
        Pair                p = pair_of(f.kind, false);
        ge::TpcLaunchParams out{};
        std::string         err;
        check(p.launch(out, &err), std::string("before the fault it joins: ") + f.what + ": " + err);
        f.plant(p);
        out           = {};
        out.code_hash = 99u;
        err.clear();
        const bool caught = !p.launch(out, &err) && !err.empty() && out.code_hash == 99u && out.tensors.empty();
        check(caught, std::string("planted: ") + f.what + ": '" + err + "'"), called += caught ? 1u : 0u;
    }
    const Pair          p = pair_of(Kind::Gate, true);
    ge::TpcLaunchParams out{};
    check(!dec::join_gate_quant(p.lead, p.quant, nullptr, out, nullptr), "planted: no slot at the launch, no place for words");
    std::printf("[INFO] %u of %zu faults in the launches called, and 1 without a slot\n", called, faults.size());
}

}  // namespace

int main() {
    switch_off();
    for (const char* on : {"1", "on"}) {
        setenv(kSwitch, on, 1);
        for (const Kind kind : {Kind::Gate, Kind::Norm}) {
            for (const bool plain : {false, true}) joined(kind, plain, kW, kR), joined(kind, plain, 128u, 1u), joined(kind, plain, 5376u, 25u);
        }
    }
    found_in_a_step(), planted_in_the_plan(), planted_in_the_launches();
    unsetenv(kSwitch);
    std::printf("%s test_core_decoder_fused_joins: %d checks, %d failures\n", g_failures == 0 ? "PASS" : "FAIL", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
