// CTest core_quant_skip_fill: which neighbour of a dense FP8 GEMM takes its quant or its rescale
// (core/ffn/quant_skip_fill.hpp), on one made up layer with no card and no model's names: every part once as it fits,
// and once for each thing that must stop it.
#include "banz/core/ffn/quant_skip_fill.hpp"

#include <cstdio>
#include <functional>
#include <map>
#include <string>
#include <vector>

namespace {

namespace act = banz::act;
namespace cc  = banz::core::chain;
namespace ffn = banz::core::ffn;
namespace po  = banz::core::part_ops;
using Rec     = banz::OpDispatchRecord;
using Launch  = ge::TpcLaunchParams;
using R       = act::Role;

int g_checks = 0, g_failures = 0;

void check(bool ok, const char* what) {
    ++g_checks;
    if (ok) return;
    ++g_failures;
    std::printf("[FAIL] %s\n", what);
}

constexpr uint32_t kRows = 8u, kDim = 512u;
constexpr uint64_t kArena = 0x100000u, kStep = 0x10000u, kSlab = 0x900000u, kShared = 0xA00000u;
constexpr banz::core::CardKernel kKernel{0x5000u, 7u, false};

ge::BlockTpcTensor t2(uint64_t va, ge::TpcTensorDataType dt, uint32_t a, uint32_t b) { return ge::make_tpc_tensor_2d(va, dt, a, b); }
ge::BlockTpcTensor bf(uint64_t va, uint32_t a, uint32_t b) { return t2(va, ge::kTpcDtBf16, a, b); }

// A step as its ops: each writes buffer `out` and reads `ins`, by number; every buffer has its own place in the arena.
struct Step {
    std::vector<Rec>                                  ops;
    act::ActivationPlan                               plan;
    std::map<uint32_t, Launch>                        launches;  // by dispatch index
    std::map<uint32_t, std::pair<uint64_t, uint64_t>> gemms;     // input and output
    banz::LiveStepBuffers                             bufs;
    ffn::DenseFp8Gemms                                weights{ffn::DenseFp8Form{}};
    ffn::QuantSkipPlan                                pi;

    static uint64_t at(uint32_t buffer) { return kArena + buffer * kStep; }

    Step() {
        weights.own_scratch.resize(1u);
        weights.own_scratch[0]       = {kSlab, kSlab + 0x8000u, 0x8000u, 0x1000u};
        weights.scratch_a_f8_va      = kShared, weights.scratch_a_f8_bytes = 0x8000u;
        weights.scratch_row_scale_va = kShared + 0x8000u, weights.scratch_scale_bytes = 0x1000u;
        weights.row_va               = 0x7000u;
        weights.scratch_alloc.dev_va = kSlab, weights.scratch_alloc.bytes = 0x200000u, weights.scratch_alloc.handle = 1u;
        bufs.tpc_params_cb = [this](const Rec& r, Launch& p, std::string*) {
            const auto it = launches.find(r.dispatch_idx);
            if (it == launches.end()) return false;
            const uint64_t kernel = p.kernel_text_hbm_va;
            p = it->second, p.kernel_text_hbm_va = kernel;
            return true;
        };
        bufs.mme_addrs_cb = [this](const Rec& r, uint64_t& a, uint64_t& c, std::string*) {
            const auto it = gemms.find(r.dispatch_idx);
            if (it == gemms.end()) return false;
            a = it->second.first, c = it->second.second;
            return true;
        };
    }
    Step(const Step&) = delete;
    Step& operator=(const Step&) = delete;

    void bind(const char* param, R role, uint32_t buffer) {
        while (plan.buffers.size() <= buffer) {
            act::PlannedBuffer b;
            b.offset = plan.buffers.size() * kStep, b.bytes = kStep;
            plan.buffers.push_back(b);
        }
        act::ParamBinding p;
        p.param = param, p.role = role, p.buffer = buffer;
        plan.records.back().params.push_back(p);
    }
    Rec& op(const char* name, banz::StepOpKind kind) {
        Rec r{};
        r.op_name = name, r.dispatch_idx = uint32_t(ops.size()), r.layer_idx = 2, r.op_kind = kind, r.rows = kRows;
        ops.push_back(r), plan.records.emplace_back();
        pi.size_for(ops.size()), pi.rows = kRows;
        return ops.back();
    }
    void tpc(const char* name, Launch p) { op(name, banz::StepOpKind::TPC), launches[uint32_t(ops.size() - 1u)] = std::move(p); }
    void gemm(const char* name, uint32_t in, uint32_t out, uint32_t k, uint32_t n) {
        op(name, banz::StepOpKind::MME), bind("A", R::In, in), bind("C", R::Out, out);
        gemms[uint32_t(ops.size() - 1u)] = {at(in), at(out)};
        ffn::DenseWeightEntry w;
        w.key = ffn::dense_op_key(2, name), w.weight_f8_va = 0x1000u, w.c_scale_va = 0x2000u, w.k = k, w.n = n;
        weights.entries[w.key] = w;
    }
    ffn::DenseWeightEntry& weight(const char* name) { return weights.entries.at(ffn::dense_op_key(2, name)); }
    ffn::QuantSkipRun run() { return {bufs, ops, plan, kArena, kRows, weights, pi}; }
};

// `spoil` changes one thing of a step that fits: `take` must then leave the plan empty.
struct Case {
    const char*                what;
    std::function<void(Step&)> spoil;
};
void none_of(const std::function<void(Step&)>& build, const std::function<bool(Step&)>& take, const std::vector<Case>& cases) {
    for (const Case& c : cases) {
        Step s;
        build(s), c.spoil(s);
        const bool took = take(s);
        bool       left = true;
        for (const auto& p : s.pi.producers) left = left && !p.active;
        for (const auto& g : s.pi.consumers) left = left && !g.active;
        check(!took && left, c.what);
    }
}

// ---- a quant op: 0 quant (a -> b) | 1 gemm (b -> c) ----

void quant_step(Step& s) {
    Launch p;
    p.tensors = {bf(Step::at(0u), kDim, kRows), bf(Step::at(1u), kDim, kRows)}, p.srfs = {0u};
    p.grid_size[0] = 4u, p.grid_size[1] = kRows;
    s.tpc("quant", p), s.bind("x", R::In, 0u), s.bind("output", R::Out, 1u);
    s.gemm("up", 1u, 2u, kDim, 256u);
}

void test_quant() {
    const auto take = [](Step& s) { return ffn::quant_in_place(s.run(), 0u, kKernel); };
    Step s;
    quant_step(s);
    check(take(s) && s.pi.fused_consumers == 1u, "a quant op writes FP8 rows");
    const auto& t = s.pi.producers[0].tpc;
    check(t.srfs == std::vector<uint32_t>{24u} && t.tensors.size() == 4u && po::block_va(t.tensors[2]) == Step::at(1u) &&
              po::block_va(t.tensors[3]) == Step::at(1u) + kDim * kRows, "into its own dead output, the scales behind the rows");
    check(s.pi.consumers[1].a_f8_va == Step::at(1u) && s.pi.consumers[1].skip_input_quant, "the GEMM reads them there");
    Step in_place;
    quant_step(in_place);
    in_place.launches[0].tensors[0] = bf(Step::at(1u), kDim, kRows);
    check(!take(in_place) || in_place.pi.consumers[1].a_f8_va == kShared, "input and output the same: the shared scratch");
    check(in_place.pi.consumers[1].a_f8_va == kShared, "and it was taken");
    Step row;
    quant_step(row);
    check(ffn::quant_in_place(row.run(), 0u, {}) && row.pi.producers[0].tpc.kernel_text_hbm_va == 0x7000u, "no fake quant kernel: the row kernel");
    none_of(quant_step, take, {
        {"another width", [](Step& x) { x.weight("up").k = 256u; }},
        {"a rounding mode", [](Step& x) { x.launches[0].srfs[0] = 1u; }},
        {"a gap between rows", [](Step& x) { x.launches[0].tensors[0].dim_1_stride = kDim + 1u; }},
        {"a GEMM somebody claims", [](Step& x) { x.bufs.op_hooks.skip = [](const Rec& r) { return r.op_name == "up"; }; }},
        {"a second reader that is no GEMM", [](Step& x) { x.tpc("other", {}), x.bind("x", R::In, 1u); }},
        {"a GEMM that writes over the rows", [](Step& x) { x.gemms[1].second = Step::at(1u) + 16u; }},
        {"a GEMM that reads elsewhere", [](Step& x) { x.gemms[1].first = Step::at(7u); }},
    });
}

// ---- the norm: 0 norm (a -> mean b, out_q c) | 1 gemm (c -> d) ----

void norm_step(Step& s) {
    Launch p;
    p.tensors = {bf(Step::at(0u), kDim, kRows), t2(Step::at(4u), ge::kTpcDtFp32, 4u, kRows), bf(Step::at(5u), kDim, 1u),
                 bf(Step::at(1u), kDim, kRows), bf(Step::at(2u), kDim, kRows)};
    p.srfs = {0u, 7u};
    s.tpc("norm", p), s.bind("x", R::In, 0u), s.bind("out", R::Out, 1u), s.bind("out_q", R::Out, 2u);
    s.gemm("up", 2u, 3u, kDim, 256u);
}

void test_norm() {
    const auto take = [](Step& s) { return ffn::norm_writes_fp8(s.run(), 0u, kKernel, {}).taken; };
    Step s;
    norm_step(s);
    const auto done = ffn::norm_writes_fp8(s.run(), 0u, kKernel, {});
    check(done.taken && !done.bf16_read && s.pi.producers[0].tpc.srfs[1] == 9u, "nobody reads the mean: it is not written");
    check(s.pi.consumers[1].a_f8_va == Step::at(2u) && s.pi.consumers[1].row_scale_va == Step::at(2u) + kDim * kRows, "rows, then scales");
    Step read;
    norm_step(read);
    read.tpc("other", {}), read.bind("x", R::In, 1u);
    const auto kept = ffn::norm_writes_fp8(read.run(), 0u, kKernel, {});
    check(kept.taken && kept.bf16_read && read.pi.producers[0].tpc.srfs[1] == 11u, "a mean somebody reads stays");
    Step slab;
    norm_step(slab);
    check(ffn::norm_writes_fp8(slab.run(), 0u, kKernel, {7u, true, 0u}).taken && slab.pi.consumers[1].a_f8_va == kSlab, "a slab of its own");
    Step small;
    norm_step(small), small.weights.own_scratch[0].a_f8_bytes = 16u, small.weights.own_scratch[0].scale_bytes = 0u;
    check(ffn::norm_writes_fp8(small.run(), 0u, kKernel, {7u, true, 0u}).taken && small.pi.consumers[1].a_f8_va == Step::at(2u),
          "a slab too small: its dead output");
    Step plain;
    norm_step(plain), plain.launches[0].srfs[1] = 4u;
    check(ffn::norm_writes_fp8(plain.run(), 0u, kKernel, {4u, false}).taken && plain.pi.producers[0].tpc.srfs[1] == 8u, "a norm with no mean");
    none_of(norm_step, take, {
        {"other flags", [](Step& x) { x.launches[0].srfs[1] = 3u; }},
        {"rows on the norm's own input", [](Step& x) { x.launches[0].tensors[0] = bf(Step::at(2u) + 256u, kDim, kRows); }},
        {"rows on its weight", [](Step& x) { x.launches[0].tensors[2] = bf(Step::at(2u) + 256u, kDim, 1u); }},
        {"an output off the line", [](Step& x) { x.launches[0].tensors[4] = bf(Step::at(2u) + 2u, kDim, kRows); }},
        {"a reader that is no GEMM", [](Step& x) { x.tpc("other", {}), x.bind("x", R::In, 2u); }},
    });
}

// ---- a rope behind a GEMM: 0 gemm (a -> b) | 1 rope (b in place) ----

constexpr std::string_view kRopes[] = {"turn", "turn_wide"};

void rope_step(Step& s) {
    s.gemm("query", 0u, 1u, 256u, kDim);
    Launch     p;
    const auto x = cc::tpc_tensor_4d(Step::at(1u), ge::kTpcDtBf16, 128u, 4u, 1u, kRows);
    p.tensors = {x, t2(Step::at(3u), ge::kTpcDtInt32, kRows, 1u), t2(Step::at(4u), ge::kTpcDtFp32, 128u, 64u), x}, p.srfs = {0u, 0u, 128u};
    s.tpc("turn", p), s.bind("x", R::In, 1u);
}

void test_rope() {
    const auto take = [](Step& s) { return ffn::rope_rescales(s.run(), 0u, "query", kRopes, kKernel, 0u); };
    Step s;
    rope_step(s);
    check(take(s) && s.pi.consumers[0].skip_post_rescale && !s.pi.consumers[0].skip_input_quant, "the rope rescales");
    const auto& t = s.pi.producers[1].tpc;
    check(t.tensors.size() == 6u && t.srfs[1] == 2u && po::block_va(t.tensors[4]) == kSlab + 0x8000u && po::block_va(t.tensors[5]) == 0x2000u,
          "with the GEMM's own scales");
    Step fed;
    rope_step(fed), fed.pi.feed(fed.ops[0], Step::at(6u), Step::at(6u) + 0x4000u);
    check(take(fed) && po::block_va(fed.pi.producers[1].tpc.tensors[4]) == Step::at(6u) + 0x4000u, "fed scales nobody writes over");
    none_of(rope_step, take, {
        {"a rope of another name", [](Step& x) { x.ops[1].op_name = "other"; }},
        {"a rope of another layer", [](Step& x) { x.ops[1].layer_idx = 3; }},
        {"part of the step", [](Step& x) { x.ops[0].mme_shape.m = kRows - 1u; }},
        {"a rope on other bytes", [](Step& x) { x.launches[1].tensors[3] = cc::tpc_tensor_4d(Step::at(5u), ge::kTpcDtBf16, 128u, 4u, 1u, kRows); }},
        {"a grouped rope already", [](Step& x) { x.launches[1].srfs[1] = 1u; }},
        {"no room for the scales", [](Step& x) { x.weights.own_scratch[0].scale_bytes = 4u; }},
        {"two readers", [](Step& x) { x.tpc("other", {}), x.bind("x", R::In, 1u); }},
    });
    Step lost;  // the fed scales are written over before the rope reads them
    lost.gemm("query", 0u, 1u, 256u, kDim);
    lost.tpc("between", {}), lost.bind("out", R::Out, 6u);
    Launch     p;
    const auto x = cc::tpc_tensor_4d(Step::at(1u), ge::kTpcDtBf16, 128u, 4u, 1u, kRows);
    p.tensors = {x, t2(Step::at(3u), ge::kTpcDtInt32, kRows, 1u), t2(Step::at(4u), ge::kTpcDtFp32, 128u, 64u), x}, p.srfs = {0u, 0u, 128u};
    lost.tpc("turn", p), lost.bind("x", R::In, 1u);
    lost.pi.feed(lost.ops[0], Step::at(6u), Step::at(6u) + 0x4000u);
    check(!take(lost) && !lost.pi.producers[2].active, "scales written over in between");
}

// ---- an inverse rope: 0 rope (a -> b) | 1 quant (b in place) | 2 gemm (b -> c), two groups of two heads ----

void back_step(Step& s) {
    Launch p, q;
    p.tensors = {cc::tpc_tensor_4d(Step::at(0u), ge::kTpcDtBf16, 256u, 4u, 1u, kRows), t2(Step::at(4u), ge::kTpcDtInt32, kRows, 1u),
                 t2(Step::at(5u), ge::kTpcDtFp32, 256u, 64u), cc::tpc_tensor_4d(Step::at(1u), ge::kTpcDtBf16, 256u, 4u, 1u, kRows)};
    p.srfs    = {1u, 0u, 256u};
    s.tpc("back", p), s.bind("x", R::In, 0u), s.bind("out", R::Out, 1u);
    q.tensors = {bf(Step::at(1u), kDim, 2u * kRows), bf(Step::at(1u), kDim, 2u * kRows)}, q.srfs = {0u};
    s.tpc("quant", q), s.bind("x", R::In, 1u), s.bind("output", R::Out, 1u);
    s.gemm("out", 1u, 2u, kDim, 256u), s.weight("out").groups = 2u;
}

void test_rope_quant() {
    const auto take = [](Step& s) { return ffn::rope_writes_fp8(s.run(), 0u, {"back", "quant", "out"}, kKernel, {}); };
    Step s;
    back_step(s);
    check(take(s) && s.pi.producers[1].absorb && s.pi.consumers[2].a_f8_va == kShared, "rope and quant in one, the quant gone");
    const auto& t = s.pi.producers[0].tpc;
    check(t.srfs == std::vector<uint32_t>({3u, 0u, 1u, 256u}) && t.grid_size[0] == 2u && t.grid_size[1] == kRows && t.grid_size[2] == 2u,
          "heads a group, rows, groups");
    none_of(back_step, take, {
        {"another GEMM", [](Step& x) { x.ops[2].op_name = "other"; }},
        {"heads that do not fill the groups", [](Step& x) { x.weight("out").groups = 1u; }},
        {"a quant not in place", [](Step& x) { x.launches[1].tensors[1] = bf(Step::at(3u), kDim, 2u * kRows); }},
        {"a quant somebody has", [](Step& x) { x.pi.producers.clear(); }},
        {"no room in the scratch", [](Step& x) { x.weights.scratch_a_f8_bytes = 64u; }},
        {"the GEMM's output on the scratch", [](Step& x) { x.gemms[2].second = kShared + 64u; }},
        {"a table wider than the heads", [](Step& x) { x.launches[0].tensors[2] = t2(Step::at(5u), ge::kTpcDtFp32, 512u, 64u); }},
    });
}

// ---- a sum behind a GEMM: 0 gemm (a -> b) | 1 sum (b -> c) ----

void sum_step(Step& s) {
    s.gemm("down", 0u, 1u, 256u, kDim);
    Launch p;
    p.tensors = {bf(0u, 1u, 1u), bf(0u, 1u, 1u), bf(0u, 1u, 1u), t2(Step::at(3u), ge::kTpcDtFp32, kDim, kRows), bf(Step::at(1u), kDim, kRows),
                 bf(Step::at(2u), kDim, kRows)};
    p.srfs    = {1u, 0u};
    s.tpc("sum", p), s.bind("x", R::In, 1u), s.bind("out", R::Out, 2u);
}

void test_sum() {
    ffn::ReaderRescaleJob job{"down", "sum", kKernel};
    uint32_t   reader = 99u;
    const auto take   = [&](Step& s) { return ffn::reader_rescales(s.run(), 0u, job, reader).active; };
    Step s;
    sum_step(s);
    const auto info = ffn::reader_rescales(s.run(), 0u, job, reader);
    check(info.active && reader == 1u && info.dim == kDim && info.row_scale_va == kSlab + 0x8000u, "the sum rescales");
    check((s.pi.producers[1].tpc.srfs[0] & 32u) != 0u && s.pi.consumers[0].skip_post_rescale, "in its launch, and the GEMM does not");
    none_of(sum_step, take, {
        {"another mode of the sum", [](Step& x) { x.launches[1].srfs[0] = 2u; }},
        {"a grouped GEMM", [](Step& x) { x.weight("down").groups = 2u; }},
        {"other rows", [](Step& x) { x.launches[1].tensors[4] = bf(Step::at(5u), kDim, kRows); }},
        {"a sum somebody claims", [](Step& x) { x.bufs.op_hooks.replace_pred = [](const Rec& r) { return r.op_name == "sum"; }; }},
        {"a GEMM somebody claims", [](Step& x) { x.bufs.op_hooks.expand_pred = [](const Rec& r) { return r.op_name == "down"; }; }},
    });
    job.scales_va = 0x777000u, job.rows_va = 0x888000u, job.reader_elsewhere = true;
    Step other;  // another part runs both: only the answer
    sum_step(other), other.bufs.op_hooks.skip = [](const Rec&) { return true; };
    const auto told = ffn::reader_rescales(other.run(), 0u, job, reader);
    check(told.active && told.row_scale_va == 0x777000u && told.shared_va_override == 0x888000u, "scales another part leaves");
    check(!other.pi.producers[1].active && !other.pi.consumers[0].active, "nothing in the plan");
    Launch p = other.launches[1];
    ffn::put_reader_rescale(p, told);
    check(po::block_va(p.tensors[0]) == 0x777000u && po::block_va(p.tensors[4]) == 0x888000u && p.srfs[0] == 33u, "put in by that part");
}

}  // namespace

int main() {
    test_quant();
    test_norm();
    test_rope();
    test_rope_quant();
    test_sum();
    std::printf("core_quant_skip_fill: %d checks, %d failed\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
