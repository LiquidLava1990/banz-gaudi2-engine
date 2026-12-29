// SPDX-License-Identifier: Apache-2.0
#pragma once
// The small vector launches around an attention's rotary tails taken into one, any model:
//   before it: norm of the key/value rows, their rotation and their block quant (three launches, in place),
//   behind it: the output's rotation back and its block quant (two launches).
// The model names the ops, reads its own launches (RopeQuantForm) and makes the fused one; whether the launches fit
// together (types, addresses, sizes, nobody between them touching the rows) is checked here. A layer that does not fit
// stays as it is. Header only, no switch.
#include "banz/activation_plan.hpp"
#include "banz/core/chain/hook_part.hpp"
#include "banz/core/chain/kernel_text.hpp"
#include "banz/core/chain/part_kernel.hpp"
#include "banz/core/chain/part_ops.hpp"
#include "banz/direct_roce_nic.hpp"
#include "banz/step_executor.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace banz::core::attention {

struct NormLaunch {
    const ::ge::BlockTpcTensor* x      = nullptr;  // BF16 rows, a column slice of a wider tensor or dense
    const ::ge::BlockTpcTensor* weight = nullptr;
    const ::ge::BlockTpcTensor* out    = nullptr;
    uint32_t                    eps    = 0u;  // as the launch holds it
};

struct RopeLaunch {
    const ::ge::BlockTpcTensor* in      = nullptr;
    const ::ge::BlockTpcTensor* pos     = nullptr;  // I32, one a row
    const ::ge::BlockTpcTensor* table   = nullptr;  // FP32 cos and sin
    const ::ge::BlockTpcTensor* out     = nullptr;
    uint32_t                    inverse = 0u;
    uint32_t                    dim     = 0u;  // values rotated
};

struct QuantLaunch {
    const ::ge::BlockTpcTensor* in  = nullptr;
    const ::ge::BlockTpcTensor* out = nullptr;
};

// The fused launch. `norm.x` null: the one behind the attention.
struct RopeQuantLaunch {
    NormLaunch              norm{};
    RopeLaunch              rope{};
    std::array<uint32_t, 3> grid{};
    std::array<uint32_t, 3> box{};
};

struct RopeQuantForm {
    const char*              norm_op;
    const char*              rope_op;
    const char*              quant_op;
    const char*              back_rope_op;
    const char*              back_quant_op;
    ::banz::core::KernelFile kernel;
    const char*              who;       // names the part in its errors
    const char*              log_name;  // and in its log line
    const char*              off_note;  // ends the warning when the kernel is missing
    // False: the launch asks for something the fused kernel does not do.
    bool (*read_norm)(const ::ge::TpcLaunchParams&, NormLaunch&);
    bool (*read_rope)(const ::ge::TpcLaunchParams&, RopeLaunch&);
    bool (*read_quant)(const ::ge::TpcLaunchParams&, QuantLaunch&);
    ::ge::TpcLaunchParams (*fused)(const CardKernel&, const RopeQuantLaunch&);
};

enum class RopeQuantKind : uint8_t { kNone, kLaunch, kAbsorb };

struct RopeQuantAction {
    RopeQuantKind         kind      = RopeQuantKind::kNone;
    int32_t               layer_idx = -1;
    uint64_t              name_hash = 0ULL;
    uint64_t              sig       = 0ULL;
    ::ge::TpcLaunchParams params{};

    // The chain op after an op of `prev_group` (none for an absorbed record), its mix into `seg_sig` and the group after.
    void emit(uint8_t prev_group, std::vector<::ge::ChainOpSpec>& ops, uint64_t& seg_sig, uint8_t& last_group) const {
        if (kind == RopeQuantKind::kAbsorb) {
            last_group = prev_group;
            seg_sig    = part_ops::mix_u64(seg_sig, sig);
            return;
        }
        part_ops::add_tpc_op(params, sig, prev_group, ops, seg_sig, last_group);
    }
};

struct RopeQuantPlan {
    bool                         attempted     = false;
    bool                         usable        = false;
    uint64_t                     epoch         = 0ULL;
    uint32_t                     before_layers = 0u;  // norm, rotation and quant in one
    uint32_t                     behind_layers = 0u;  // rotation back and quant in one
    ::ge::DirectScalCard*        dev           = nullptr;
    std::vector<RopeQuantAction> actions;  // by dispatch index

    const RopeQuantAction* find(const OpDispatchRecord& rec) const noexcept { return planned_action(actions, rec); }
};

// One step to plan.
struct RopeQuantStep {
    const std::vector<OpDispatchRecord>& ops;
    const act::ActivationPlan&           buffers;
    const LiveStepBuffers&               bufs;
    const std::string&                   elfs_dir;
    uint32_t                             rows = 0u;
    uint32_t                             rank = 0u;
    uint64_t                             key  = 0ULL;  // tells steps apart: driver and addresses
};

namespace rope_quant_detail {

using part_ops::block_dtype;
using part_ops::block_va;

inline bool same_block_layout(const ::ge::BlockTpcTensor& a, const ::ge::BlockTpcTensor& b) noexcept {
    return block_va(a) == block_va(b) && block_dtype(a) == block_dtype(b) &&
           a.dim_0_size == b.dim_0_size && a.dim_0_stride == b.dim_0_stride &&
           a.dim_1_size == b.dim_1_size && a.dim_1_stride == b.dim_1_stride &&
           a.dim_2_size == b.dim_2_size && a.dim_2_stride == b.dim_2_stride &&
           a.dim_3_size == b.dim_3_size && a.dim_3_stride == b.dim_3_stride &&
           a.dim_4_size == b.dim_4_size && a.dim_4_stride == b.dim_4_stride;
}

inline bool all_bf16(std::initializer_list<const ::ge::BlockTpcTensor*> tensors) noexcept {
    return std::all_of(tensors.begin(), tensors.end(), [](const auto* t) { return block_dtype(*t) == ::ge::kTpcDtBf16; });
}

inline bool all_bound(std::initializer_list<const ::ge::BlockTpcTensor*> tensors) noexcept {
    return std::all_of(tensors.begin(), tensors.end(), [](const auto* t) { return block_va(*t) != 0ULL; });
}

// The rotation's table and positions fit rows of `width` values.
inline bool rope_fits(const RopeLaunch& r, uint32_t width, uint32_t rows) noexcept {
    const uint32_t w = r.table->dim_0_size;
    return block_dtype(*r.pos) == ::ge::kTpcDtInt32 && block_dtype(*r.table) == ::ge::kTpcDtFp32 && w != 0u &&
           (w % 128u) == 0u && w <= width && r.dim <= w && r.table->dim_1_size != 0u && r.pos->dim_0_size == rows;
}

inline int32_t arena_buffer(const act::ActivationPlan& plan, size_t pos, std::string_view param) noexcept {
    for (const act::ParamBinding& b : plan.records[pos].params) {
        const bool io = b.role == act::Role::In || b.role == act::Role::Out || b.role == act::Role::InOut;
        if (io && b.param == param) return static_cast<int32_t>(b.buffer);
    }
    return -1;
}

// Nothing between the norm and the quant, other than the rotation, touches the rows all three work on.
inline bool rows_untouched(const act::ActivationPlan& plan, size_t norm, size_t rope, size_t quant) noexcept {
    if (norm + 1u == rope && rope + 1u == quant) return true;
    if (norm >= rope || rope >= quant || quant >= plan.records.size()) return false;
    const int32_t rows = arena_buffer(plan, norm, "out");
    if (rows < 0) return false;
    for (size_t pos : {rope, quant}) {
        if (arena_buffer(plan, pos, "input") != rows || arena_buffer(plan, pos, "output") != rows) return false;
    }
    for (size_t k = norm + 1u; k < quant; ++k) {
        if (k == rope) continue;
        for (const act::ParamBinding& b : plan.records[k].params) {
            if (b.role == act::Role::Weight || b.role == act::Role::External) continue;
            if (b.buffer == static_cast<uint32_t>(rows)) return false;
        }
    }
    return true;
}

// One wave over every core; a core reads a row's cos and sin once for as many heads as it gets.
inline std::array<uint32_t, 3> spread_rows(uint32_t heads, uint32_t rows, uint32_t groups) noexcept {
    using part_ops::ceil_div_u32;
    constexpr uint32_t cores = ::banz::kG2DefaultTpcCores;
    if (rows >= cores) return {heads, ceil_div_u32(rows, cores), groups};
    if (static_cast<uint64_t>(rows) * static_cast<uint64_t>(groups) >= cores) {
        return {heads, 1u, ceil_div_u32(groups, std::max(1u, cores / rows))};
    }
    return {ceil_div_u32(heads, std::max(1u, cores / std::max(1u, rows * groups))), 1u, 1u};
}

}  // namespace rope_quant_detail

struct RopeQuantFuse {
    // Tags of the actions' signatures.
    static constexpr uint64_t kTagBefore      = 0x4B56505245504D30ULL;
    static constexpr uint64_t kTagBehind      = 0x4B56505245504D31ULL;
    static constexpr uint64_t kTagRope        = 0x4B56504142535250ULL;
    static constexpr uint64_t kTagQuant       = 0x4B56504142535130ULL;
    static constexpr uint64_t kTagBehindQuant = 0x4B56504142535131ULL;

    RopeQuantForm form;
    KernelText    kern{};
    bool          kern_borrowed = false;
    CardKernel    kern_use{};
    bool          kern_tried = false;
    bool          kern_ready = false;

    uint64_t                                    logged_rows_mask = 0ULL;
    std::unordered_map<uint64_t, RopeQuantPlan> plans;

    explicit RopeQuantFuse(const RopeQuantForm& f) : form(f) {}

    template <class Registry>
    bool load_kernel(::ge::DirectScalCard& dev, const Registry& registry, const std::string& elfs_dir,
                     std::string* err = nullptr) {
        if (kern_ready && kern_use.va != 0ULL) return true;
        if (kern_tried) return false;
        kern_tried = true;
        kern_ready = borrow_or_load_kernel(registry, dev, {form.kernel.name, form.kernel.file, elfs_dir, SlotRule::kOnCard},
                                           PartKernel<KernelText>{kern, kern_borrowed, {kern_use.va, kern_use.hash, kern_use.small_vlm}},
                                           std::string(form.who) + ": ", err);
        return kern_ready;
    }

    // The plan of this step, kept by its key. Null: no layer fits, or the kernel is not there.
    template <class Registry>
    RopeQuantPlan* plan_step(::ge::DirectScalCard& dev, const Registry& registry, const RopeQuantStep& s) {
        if (s.rows == 0u) return nullptr;
        RopeQuantPlan& pi = plans[part_ops::mix_u64(part_ops::mix_u64(s.key, s.rows), s.rank)];
        if (pi.attempted && pi.epoch == dev.kernel_epoch()) return pi.usable ? &pi : nullptr;
        pi           = RopeQuantPlan{};
        pi.attempted = true;
        pi.epoch     = dev.kernel_epoch();
        pi.dev       = &dev;
        std::string why;
        if (!load_kernel(dev, registry, s.elfs_dir, &why)) {
            if (s.rank == 0u && !why.empty()) std::fprintf(stderr, "[WARN] %s (%s)\n", why.c_str(), form.off_note);
            return nullptr;
        }
        pi.epoch = dev.kernel_epoch();
        if (s.ops.empty()) return nullptr;
        pi.actions.resize(dispatch_slots(s.ops));
        for (size_t i = 0u; i < s.ops.size(); ++i) take_before(s, i, pi);
        for (size_t i = 0u; i + 1u < s.ops.size(); ++i) take_behind(s, i, pi);
        pi.usable = pi.before_layers + pi.behind_layers > 0u;
        if (pi.usable && s.rank == 0u) log_once(s.rows, pi);
        return pi.usable ? &pi : nullptr;
    }

    // Into the step's hooks, asked after the ones already there.
    void install_hooks(LiveStepBuffers& bufs, const RopeQuantPlan& pi, StepOpHooks& saved, bool& wrapped) const {
        if (!pi.usable) return;
        save_hooks_once(bufs.op_hooks, saved, wrapped);
        const RopeQuantPlan* plan = &pi;
        const char*          who  = form.who;
        add_part_hooks<HookOrder::kEarlierFirst>(
            bufs.op_hooks, who, [plan](const OpDispatchRecord& rec) { return plan->find(rec); },
            [](const RopeQuantAction* act, const OpDispatchRecord&, const HookChainOut& out, std::string*) {
                act->emit(out.prev_group, out.ops, out.seg_sig, out.last_group);
                return true;
            },
            [plan, who](const RopeQuantAction* act, const OpDispatchRecord&, std::string* err) {
                if (act->kind == RopeQuantKind::kAbsorb) return true;
                if (plan->dev == nullptr || !plan->dev->is_open()) {
                    return part_ops::fail_text(err, std::string(who) + ": device unavailable for non-chained launch");
                }
                return plan->dev->launch_tpc_sync(act->params, nullptr, err);
            });
    }

    void clear(::ge::DirectScalCard& dev) noexcept {
        plans.clear();
        logged_rows_mask = 0ULL;
        if (dev.is_open() && !kern_borrowed && kern.text_alloc.valid()) dev.free_hbm(kern.text_alloc);
        kern          = KernelText{};
        kern_borrowed = false;
        kern_use      = CardKernel{};
        kern_tried    = false;
        kern_ready    = false;
    }

private:
    static bool is_op(const OpDispatchRecord& r, int32_t layer, const char* name) {
        return r.op_kind == StepOpKind::TPC && r.layer_idx == layer && r.op_name == name;
    }

    // Where the rotation behind norm `i` stands, its quant right after it: next to the norm, or later in the layer when
    // the step put other ops of the layer between them. 0: nowhere.
    size_t rope_behind(const std::vector<OpDispatchRecord>& ops, size_t i) const {
        const int32_t layer = ops[i].layer_idx;
        for (size_t j = i + 1u; j + 1u < ops.size() && ops[j].layer_idx == layer; ++j) {
            if (is_op(ops[j], layer, form.rope_op) && is_op(ops[j + 1u], layer, form.quant_op)) return j;
        }
        return 0u;
    }

    bool bound(const RopeQuantStep& s, const OpDispatchRecord& rec, ::ge::TpcLaunchParams& p) const {
        std::string ignored;
        p.kernel_text_hbm_va = kern_use.va;
        return s.bufs.tpc_params_cb(rec, p, &ignored);
    }

    void take_before(const RopeQuantStep& s, size_t i, RopeQuantPlan& pi) const {
        const OpDispatchRecord& norm = s.ops[i];
        if (norm.layer_idx < 0 || !is_op(norm, norm.layer_idx, form.norm_op)) return;
        const size_t j = rope_behind(s.ops, i);
        if (j == 0u || !rope_quant_detail::rows_untouched(s.buffers, i, j, j + 1u)) return;
        const OpDispatchRecord &rope = s.ops[j], &quant = s.ops[j + 1u];
        if (norm.rows == 0u || rope.rows != norm.rows || quant.rows != norm.rows) return;
        ::ge::TpcLaunchParams pn{}, pr{}, pq{};
        if (!bound(s, norm, pn) || !bound(s, rope, pr) || !bound(s, quant, pq)) return;
        RopeQuantLaunch f;
        QuantLaunch     q;
        if (!form.read_norm(pn, f.norm) || !form.read_rope(pr, f.rope) || !form.read_quant(pq, q)) return;
        if (!before_fits(f, q, norm.rows)) return;
        f.grid = {norm.rows, 1u, 1u};
        f.box  = {std::max(1u, part_ops::ceil_div_u32(norm.rows, ::banz::kG2DefaultTpcCores)), 1u, 1u};
        put_launch(norm, kTagBefore, form.fused(kern_use, f), pi);
        put_absorbed(rope, kTagRope, pi);
        put_absorbed(quant, kTagQuant, pi);
        ++pi.before_layers;
    }

    // Three launches in place on the same dense rows; the norm may read a column slice.
    static bool before_fits(const RopeQuantLaunch& f, const QuantLaunch& q, uint32_t rows) noexcept {
        using namespace rope_quant_detail;
        const ::ge::BlockTpcTensor &x = *f.norm.x, &w = *f.norm.weight, &out = *f.norm.out;
        if (!all_bf16({&x, &w, &out, f.rope.in, f.rope.out, q.in, q.out})) return false;
        if (!all_bound({&x, &w, &out, f.rope.pos, f.rope.table})) return false;
        for (const auto* t : {f.rope.in, f.rope.out, q.in, q.out}) {
            if (block_va(*t) != block_va(out)) return false;
        }
        const uint32_t dim = w.dim_0_size;
        if (dim == 0u || (dim % 128u) != 0u || out.dim_1_size != rows || !rope_fits(f.rope, dim, rows)) return false;
        if (x.dim_0_size != dim || x.dim_1_size != rows || x.dim_0_stride != 1u || (rows > 1u && x.dim_1_stride < dim) ||
            x.dim_2_size > 1u || x.dim_3_size > 1u || x.dim_4_size > 1u) {
            return false;
        }
        return w.dim_0_stride == 1u && w.dim_1_size <= 1u && part_ops::is_dense_2d(out, dim, rows) &&
               part_ops::is_dense_4d(*f.rope.in, dim, 1u, 1u, rows) && same_block_layout(*f.rope.in, *f.rope.out) &&
               part_ops::is_dense_3d(*q.in, dim, 1u, rows) && same_block_layout(*q.in, *q.out);
    }

    void take_behind(const RopeQuantStep& s, size_t i, RopeQuantPlan& pi) const {
        const OpDispatchRecord &rope = s.ops[i], &quant = s.ops[i + 1u];
        if (rope.layer_idx < 0 || !is_op(rope, rope.layer_idx, form.back_rope_op) ||
            !is_op(quant, rope.layer_idx, form.back_quant_op) || rope.rows == 0u || quant.rows != rope.rows) {
            return;
        }
        ::ge::TpcLaunchParams pr{}, pq{};
        if (!bound(s, rope, pr) || !bound(s, quant, pq)) return;
        RopeQuantLaunch f;
        QuantLaunch     q;
        if (!form.read_rope(pr, f.rope) || !form.read_quant(pq, q) || !behind_fits(f.rope, q, rope.rows)) return;
        const ::ge::BlockTpcTensor& in = *f.rope.in;
        f.grid = {in.dim_1_size, rope.rows, in.dim_2_size};
        f.box  = rope_quant_detail::spread_rows(in.dim_1_size, rope.rows, in.dim_2_size);
        put_launch(rope, kTagBehind, form.fused(kern_use, f), pi);
        put_absorbed(quant, kTagBehindQuant, pi);
        ++pi.behind_layers;
    }

    // Dense [rows, groups, heads, width]; the quant works in place on the rotation's output, as rows of its own shape.
    static bool behind_fits(const RopeLaunch& r, const QuantLaunch& q, uint32_t rows) noexcept {
        using namespace rope_quant_detail;
        if (!all_bf16({r.in, r.out, q.in, q.out}) || !all_bound({r.in, r.out, r.pos, r.table})) return false;
        if (block_va(*q.in) != block_va(*r.out) || block_va(*q.out) != block_va(*r.out)) return false;
        const uint32_t width = r.in->dim_0_size, heads = r.in->dim_1_size, groups = r.in->dim_2_size;
        if (width == 0u || (width % 128u) != 0u || heads == 0u || groups == 0u || r.in->dim_3_size != rows) return false;
        if (!rope_fits(r, width, rows) || !part_ops::is_dense_4d(*r.in, width, heads, groups, rows) ||
            !part_ops::is_dense_4d(*r.out, width, heads, groups, rows)) {
            return false;
        }
        const uint32_t d0 = q.in->dim_0_size, d1 = q.in->dim_1_size;
        const uint64_t row_values = static_cast<uint64_t>(width) * heads * groups;
        return row_values != 0ULL && d0 != 0u && (d0 % 32u) == 0u && d1 != 0u && static_cast<uint64_t>(d0) * d1 == row_values &&
               part_ops::is_dense_3d(*q.in, d0, d1, rows) && same_block_layout(*q.in, *q.out);
    }

    static void put_launch(const OpDispatchRecord& rec, uint64_t tag, ::ge::TpcLaunchParams p, RopeQuantPlan& pi) {
        const uint64_t sig = part_ops::hash_tpc_launch(tag, p, part_ops::mix_size_stride<4u>);
        pi.actions[rec.dispatch_idx] = {RopeQuantKind::kLaunch, rec.layer_idx, part_ops::hash_text(rec.op_name), sig, std::move(p)};
    }

    static void put_absorbed(const OpDispatchRecord& rec, uint64_t tag, RopeQuantPlan& pi) {
        pi.actions[rec.dispatch_idx] = {RopeQuantKind::kAbsorb, rec.layer_idx, part_ops::hash_text(rec.op_name),
                                        part_ops::mix_u64(tag, static_cast<uint64_t>(rec.dispatch_idx)), {}};
    }

    void log_once(uint32_t rows, const RopeQuantPlan& pi) {
        const uint64_t bit = rows < 64u ? (1ULL << rows) : (1ULL << 63u);
        if ((logged_rows_mask & bit) != 0ULL) return;
        logged_rows_mask |= bit;
        std::fprintf(stderr, "[INFO] %s: active rows=%u mode0=%u layers mode1=%u layers (-%u TPC launches/step)\n",
                     form.log_name, rows, pi.before_layers, pi.behind_layers, pi.before_layers * 2u + pi.behind_layers);
    }
};

}  // namespace banz::core::attention
