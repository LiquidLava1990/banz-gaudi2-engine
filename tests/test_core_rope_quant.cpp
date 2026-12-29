// CTest core_rope_quant: the launches around an attention's rotary tails taken into one (core/attention/
// rope_quant_fuse.hpp) on a made up layer and no card: which layers fit, what the fused launches hold, what stays.
#include "banz/core/attention/rope_quant_fuse.hpp"

#include <cstdio>
#include <functional>
#include <map>
#include <string>
#include <vector>

namespace {

namespace act = banz::act;
namespace ca  = banz::core::attention;
using Rec     = banz::OpDispatchRecord;
using Params  = ge::TpcLaunchParams;

constexpr uint32_t kRows = 48u, kDim = 256u, kHeads = 4u;
constexpr uint64_t kX = 0x10000u, kW = 0x20000u, kKv = 0x30000u, kPos = 0x40000u, kTable = 0x50000u, kO = 0x60000u, kBack = 0x70000u;

int g_checks = 0, g_failures = 0;

void check(bool ok, const char* what) {
    ++g_checks;
    if (ok) return;
    ++g_failures;
    std::printf("[FAIL] %s\n", what);
}

struct Registry {
    ge::TpcKernelSlot slot{};
    bool              there = true;

    Registry() {
        slot.loaded    = true;
        slot.hbm_va    = 0x7000u;
        slot.code_hash = 9u;
    }
    const ge::TpcKernelSlot* find(const char*) const { return there ? &slot : nullptr; }
};

ge::BlockTpcTensor dense(uint64_t va, ge::TpcTensorDataType type, std::vector<uint32_t> dims) {
    ge::BlockTpcTensor t = ge::make_tpc_tensor_2d(va, type, dims[0], dims.size() > 1u ? dims[1] : 1u);
    t.dim_2_size = dims.size() > 2u ? dims[2] : 1u;
    t.dim_3_size = dims.size() > 3u ? dims[3] : 1u;
    t.dim_2_stride = dims.size() > 1u ? dims[0] * dims[1] : dims[0];
    t.dim_3_stride = t.dim_2_stride * t.dim_2_size;
    return t;
}

bool read_norm(const Params& p, ca::NormLaunch& n) { return n = {&p.tensors[0], &p.tensors[1], &p.tensors[2], p.srfs[0]}, true; }
bool read_rope(const Params& p, ca::RopeLaunch& r) { return r = {&p.tensors[0], &p.tensors[1], &p.tensors[2], &p.tensors[3], p.srfs[0], p.srfs[1]}, true; }
bool read_quant(const Params& p, ca::QuantLaunch& q) { return q = {&p.tensors[0], &p.tensors[1]}, p.srfs[0] == 0u; }
Params fused(const banz::core::CardKernel& k, const ca::RopeQuantLaunch& f) {
    Params p{};
    p.kernel_text_hbm_va = k.va;
    p.srfs = {f.norm.x != nullptr ? 0u : 1u, f.norm.eps, f.rope.inverse, f.rope.dim, f.grid[0], f.grid[1], f.grid[2], f.box[0], f.box[1], f.box[2]};
    return p;
}
constexpr ca::RopeQuantForm kForm{"norm", "rope", "quant", "back", "back_quant", {"k", "k.o"}, "part", "part", "off", read_norm, read_rope, read_quant, fused};

struct Layer {
    std::vector<Rec>              ops{};
    act::ActivationPlan           buffers{};
    std::map<std::string, Params> launches{};
    banz::LiveStepBuffers         bufs{};
    Registry                      registry{};
    ge::DirectScalCard            card{};
    ca::RopeQuantFuse             part{kForm};
    std::string                   folder = "/none";

    void add(const char* name, std::vector<ge::BlockTpcTensor> tensors, std::vector<uint32_t> srfs, std::vector<act::ParamBinding> uses) {
        Rec r{};
        r.op_name      = name;
        r.op_kind      = banz::StepOpKind::TPC;
        r.dispatch_idx = static_cast<uint32_t>(ops.size());
        r.layer_idx    = 3;
        r.rows         = kRows;
        ops.push_back(r);
        launches[name].tensors.assign(tensors.begin(), tensors.end());
        launches[name].srfs.assign(srfs.begin(), srfs.end());
        buffers.records.emplace_back();
        buffers.records.back().params = std::move(uses);
    }
    const ca::RopeQuantPlan* plan() {
        bufs.tpc_params_cb = [this](const Rec& r, Params& p, std::string*) { return p = launches[r.op_name], true; };
        part.plans.clear();
        return part.plan_step(card, registry, {ops, buffers, bufs, folder, kRows, 1u, 5u});
    }
};

act::ParamBinding use(const char* param, act::Role role, uint32_t buffer) {
    act::ParamBinding b;
    b.param  = param;
    b.role   = role;
    b.buffer = buffer;
    return b;
}

// norm | another op of the layer | rope | quant | back | back_quant
void fill(Layer& l) {
    using R = act::Role;
    const auto bf = ge::kTpcDtBf16;
    const auto pos = dense(kPos, ge::kTpcDtInt32, {kRows}), table = dense(kTable, ge::kTpcDtFp32, {128u, 1000u});
    const auto in4 = dense(kKv, bf, {kDim, 1u, 1u, kRows}), q3 = dense(kKv, bf, {kDim, 1u, kRows});
    const auto o4 = dense(kO, bf, {128u, kHeads, 1u, kRows}), b4 = dense(kBack, bf, {128u, kHeads, 1u, kRows}), b3 = dense(kBack, bf, {512u, 1u, kRows});
    l.add("norm", {dense(kX, bf, {kDim, kRows}), dense(kW, bf, {kDim}), dense(kKv, bf, {kDim, kRows})}, {11u}, {use("x", R::In, 1u), use("out", R::Out, 0u)});
    l.add("other", {}, {}, {use("x", R::In, 1u)});
    l.add("rope", {in4, pos, table, in4}, {0u, 64u}, {use("input", R::In, 0u), use("output", R::Out, 0u)});
    l.add("quant", {q3, q3}, {0u}, {use("input", R::In, 0u), use("output", R::Out, 0u)});
    l.add("back", {o4, pos, table, b4}, {1u, 64u}, {});
    l.add("back_quant", {b3, b3}, {0u}, {});
}

void test_fits() {
    Layer l;
    fill(l);
    const auto* p = l.plan();
    check(p != nullptr && p->before_layers == 1u && p->behind_layers == 1u, "both sides of the layer fit");
    if (p == nullptr) return;
    check(p->find(l.ops[0])->params.srfs[1] == 11u && p->find(l.ops[0])->params.kernel_text_hbm_va == 0x7000u && p->find(l.ops[1]) == nullptr,
          "the norm's record runs the fused kernel, the op between stays");
    check(p->find(l.ops[2])->kind == ca::RopeQuantKind::kAbsorb && p->find(l.ops[5])->kind == ca::RopeQuantKind::kAbsorb, "the others are absorbed");
    const auto& s = p->find(l.ops[4])->params.srfs;
    check(s[0] == 1u && s[2] == 1u && s[4] == kHeads && s[5] == kRows && s[7] == kHeads && s[8] == 2u, "behind: 48 rows on 24 cores, two a core");
    check(l.part.plan_step(l.card, l.registry, {l.ops, l.buffers, l.bufs, l.folder, kRows, 1u, 5u}) == p, "the same step gets the kept plan");
}

void refused(const char* what, uint32_t before, uint32_t behind, const std::function<void(Layer&)>& change) {
    Layer l;
    fill(l);
    change(l);
    const auto* p = l.plan();
    check((p == nullptr ? 0u : p->before_layers) == before && (p == nullptr ? 0u : p->behind_layers) == behind, what);
}

void test_stays() {
    refused("an op between that reads the rows", 0u, 1u, [](Layer& l) { l.buffers.records[1].params.push_back(use("y", act::Role::In, 0u)); });
    refused("a weight use between does not count", 1u, 1u, [](Layer& l) { l.buffers.records[1].params.push_back(use("w", act::Role::Weight, 0u)); });
    refused("a rotation at another place", 0u, 1u, [](Layer& l) { l.launches["rope"].tensors[0].base_addr_low += 64u; });
    refused("another row count", 1u, 0u, [](Layer& l) { l.ops[5].rows = 7u; });
    refused("another layer's quant", 1u, 0u, [](Layer& l) { l.ops[5].layer_idx = 4; });
    refused("a quant the kernel does not do", 1u, 0u, [](Layer& l) { l.launches["back_quant"].srfs = {1u}; });
    refused("more rotated values than the table holds", 0u, 1u, [](Layer& l) { l.launches["rope"].srfs[1] = 200u; });
    refused("a norm output that is not dense", 0u, 1u, [](Layer& l) { l.launches["norm"].tensors[2].dim_1_stride += 64u; });
    refused("a norm input that is a slice", 1u, 1u, [](Layer& l) { l.launches["norm"].tensors[0].dim_1_stride += 64u; });
    const auto quant_as = [](uint32_t d0, uint32_t d1) {
        return [d0, d1](Layer& l) {
            for (auto& t : l.launches["back_quant"].tensors) t = dense(kBack, ge::kTpcDtBf16, {d0, d1, kRows});
        };
    };
    refused("a quant that splits the row in blocks of 256", 1u, 1u, quant_as(256u, 2u));
    refused("a quant of half the row", 1u, 0u, quant_as(256u, 1u));
    refused("a quant in rows narrower than a block", 1u, 0u, quant_as(16u, 32u));
    refused("no kernel", 0u, 0u, [](Layer& l) { l.registry.there = false; });
}

}  // namespace

int main() {
    test_fits();
    test_stays();
    std::printf("core_rope_quant: %d checks, %d failed\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
