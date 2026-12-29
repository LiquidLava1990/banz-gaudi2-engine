// SPDX-License-Identifier: Apache-2.0
#pragma once
// A gated feed forward block (up matrix job, activation, down matrix job) on dense_fp8_gemms.hpp with ONE vector launch
// between its two jobs: the up job's rescale, the activation and the down job's quant, in place of three launches. Any
// model: names, the kernel, how its launch is built and how the activation's launch reads come in as GatedFfnForm.
// A layer runs in one of three ways: op by op inside the step's chain; behind a neighbour that ran the up job already
// and left its rescale here; or moved, as one kept chain the caller starts at another place of the layer, with inputs
// and outputs of its own (GatedFfnStep::moved). Header only, no switch.
#include "banz/core/chain/hook_part.hpp"
#include "banz/core/chain/op_chains.hpp"
#include "banz/core/chain/kernel_text.hpp"
#include "banz/core/chain/part_kernel.hpp"
#include "banz/core/chain/part_ops.hpp"
#include "banz/core/ffn/dense_fp8_gemms.hpp"
#include "banz/step_executor.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <initializer_list>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace banz::core::ffn {

// The one launch between the jobs: rows [rows, 2 * inter] BF16 with row and column scales in, FP8 rows and scales out.
struct GatedMidArgs {
    uint64_t gate_up_va   = 0ULL;
    uint64_t in_scale_va  = 0ULL;
    uint64_t col_scale_va = 0ULL;
    uint64_t out_f8_va    = 0ULL;
    uint64_t out_scale_va = 0ULL;
    uint32_t inter        = 0u;
    uint32_t rows         = 0u;
    uint32_t word         = 0u;  // the activation's own word (GatedActivation)
};

// What the activation's bound launch says.
struct GatedActivation {
    const ::ge::BlockTpcTensor* in   = nullptr;  // BF16 [rows, 2 * inter]
    const ::ge::BlockTpcTensor* out  = nullptr;  // BF16 [rows, inter]
    uint32_t                    word = 0u;
};

struct GatedFfnForm {
    const char*              up_op;
    const char*              act_op;
    const char*              down_op;
    ::banz::core::KernelFile mid;
    const char*              who;         // names the part in its errors
    const char*              log_name;    // and in its log line
    const char*              off_note;    // ends the warning when the kernel is missing
    uint32_t                 least_rows;  // rows the scales between the jobs have room for from the start
    uint32_t                 moved_inter;  // widths a moved layer's own places are made for
    uint32_t                 moved_out;
    bool (*read_activation)(const ::ge::TpcLaunchParams&, GatedActivation&);  // false: not what the mid kernel does
    ::ge::TpcLaunchParams (*mid_launch)(const CardKernel&, const GatedMidArgs&);
};

// What a neighbour did of a layer before this part.
enum class GatedFfnTaken : uint8_t { kNothing, kUpJob, kAll };

struct GatedFfnStep {
    const std::vector<OpDispatchRecord>& ops;
    const LiveStepBuffers&               bufs;
    const std::string&                   elfs_dir;
    uint32_t                             rows = 0u;
    uint32_t                             rank = 0u;
    bool                                 dual = false;  // matrix jobs may go as two halves, one an engine
    uint64_t                             key  = 0ULL;   // tells steps apart: driver, addresses, what the callbacks say
    std::span<const uint8_t>             moved{};       // layers to run as one chain at the caller's place
    std::function<GatedFfnTaken(int32_t)> taken{};
    std::function<bool(int32_t)>          reader_rescales{};  // the down job's reader does its rescale
};

enum class GatedMidKind : uint8_t { kNone, kOps, kMid, kMidBehindAll, kAbsorbed };

struct GatedMidAction {
    GatedMidKind                   kind       = GatedMidKind::kNone;
    int32_t                        layer_idx  = -1;
    uint64_t                       name_hash  = 0ULL;
    uint64_t                       sig        = 0ULL;
    uint8_t                        last_group = ::ge::kScalGroupTpc;
    std::vector<::ge::ChainOpSpec> ops;    // kOps
    ::ge::TpcLaunchParams          mid{};  // kMid, kMidBehindAll
    mutable ::ge::PreparedChain    alone{};

    bool one_launch() const noexcept { return kind == GatedMidKind::kMid || kind == GatedMidKind::kMidBehindAll; }
};

struct GatedMidPlan {
    struct MovedLayer {
        std::vector<::ge::ChainOpSpec> ops;
        mutable ::ge::PreparedChain    chain{};
    };

    bool                                    attempted      = false;
    bool                                    usable         = false;
    bool                                    overlap_active = false;  // some layers are moved
    uint64_t                                epoch          = 0ULL;
    uint64_t                                gemm_epoch     = 0ULL;
    uint32_t                                whole_layers   = 0u;
    uint32_t                                behind_layers  = 0u;  // a neighbour ran the up job
    uint32_t                                overlap_layers = 0u;
    ::ge::DirectScalCard*                   dev            = nullptr;
    ::ge::ChainBuildOptions                 chain_opts{};
    std::vector<GatedMidAction>             actions;  // by dispatch index
    std::unordered_map<int32_t, MovedLayer> moved;
    std::vector<uint8_t>                    overlap_layer_mask;

    const GatedMidAction* find(const OpDispatchRecord& rec) const noexcept { return planned_action(actions, rec); }

    void free_chains(::ge::DirectScalCard& card) noexcept {
        if (card.is_open()) {
            for (GatedMidAction& act : actions) {
                if (act.alone.valid()) card.free_prepared_chain(act.alone);
            }
            for (auto& kv : moved) {
                if (kv.second.chain.valid()) card.free_prepared_chain(kv.second.chain);
            }
        }
        actions.clear();
        moved.clear();
        overlap_layer_mask.clear();
    }
};

namespace gated_mid_detail {

inline uint64_t hash_launch(uint64_t tag, const ::ge::TpcLaunchParams& p) noexcept {
    return part_ops::hash_tpc_launch(tag, p, part_ops::mix_size_stride<2u>);
}

inline uint64_t hash_ops(uint64_t h, const std::vector<::ge::ChainOpSpec>& ops) noexcept {
    using part_ops::mix_u64;
    h = mix_u64(h, static_cast<uint64_t>(ops.size()));
    for (const ::ge::ChainOpSpec& op : ops) {
        h = mix_u64(h, static_cast<uint64_t>(op.engine_group) |
                           (static_cast<uint64_t>(static_cast<uint8_t>(op.wait_before)) << 8u) |
                           (static_cast<uint64_t>(op.flags) << 16u));
        if (op.engine_group == ::ge::kScalGroupTpc) {
            h = hash_launch(h, op.tpc);
        } else if (op.engine_group == ::ge::kScalGroupMme) {
            h = mix_u64(h, static_cast<uint64_t>(reinterpret_cast<uintptr_t>(op.mme_tmpl)));
            for (uint64_t va : {op.mme_addr_a, op.mme_addr_b, op.mme_addr_c}) h = mix_u64(h, va);
        }
    }
    return h;
}

// Sets the wait of the ops that start a run: the first, and the second when it runs beside the first.
inline void set_entry_wait(::ge::ChainOpSpec* ops, size_t n, ::ge::ChainBarrierMode wait) noexcept {
    if (n > 0u) ops[0].wait_before = wait;
    if (n > 1u && (ops[1].flags & ::ge::kChainOpSameGroupAsPrev) != 0u) ops[1].wait_before = wait;
}

// Adds the chain ops of `act` for its record (none for an absorbed one).
inline bool emit(const char* who, const GatedMidAction& act, const OpDispatchRecord& rec, const HookChainOut& out,
                 std::string* err) {
    if (act.kind == GatedMidKind::kAbsorbed) {
        out.last_group = out.prev_group;
        out.seg_sig    = part_ops::mix_u64(out.seg_sig, act.sig);
        return true;
    }
    const bool behind_all = act.kind == GatedMidKind::kMidBehindAll && out.prev_group != 0xFFu;
    const ::ge::ChainBarrierMode entry_wait =
        behind_all ? ::ge::ChainBarrierMode::kWaitAll : part_ops::wait_for_prev_group(out.prev_group);
    if (act.one_launch()) {
        out.ops.push_back(part_ops::tpc_op_after(entry_wait, act.mid));
    } else {
        if (act.ops.empty()) {
            if (err != nullptr) *err = std::string(who) + ": empty op sequence for " + rec.op_name;
            return false;
        }
        const size_t first = out.ops.size();
        out.ops.insert(out.ops.end(), act.ops.begin(), act.ops.end());
        set_entry_wait(out.ops.data() + first, act.ops.size(), entry_wait);
    }
    out.last_group = act.last_group;
    out.seg_sig    = part_ops::mix_entry(out.seg_sig, act.sig, entry_wait, out.prev_group);
    return true;
}

// Launches `chain`, built from `ops()` first when it is not there or is of kernels loaded before.
template <class Ops>
bool launch_kept(::ge::DirectScalCard& dev, ::ge::PreparedChain& chain, const ::ge::ChainBuildOptions& opts,
                 const Ops& ops, std::string* err) {
    if (!chain.valid() || chain.kernel_epoch != dev.kernel_epoch()) {
        if (chain.valid()) dev.free_prepared_chain(chain);
        if (!dev.prepare_chain(ops(), chain, opts, err)) return false;
    }
    if (!part_ops::family_timing_on() && dev.has_async_chain() && chain.in_chain_sob_reset) {
        return dev.launch_chain_async(chain, err);
    }
    return dev.launch_chain_sync(chain, nullptr, err, 10000.0);
}

// Runs the action alone, outside a chain: a kept chain of its own ops.
inline bool launch_alone(::ge::DirectScalCard& dev, const GatedMidAction& act, const ::ge::ChainBuildOptions& opts,
                         std::string* err) {
    if (act.one_launch() && (!dev.has_qman_chain_sync() || part_ops::family_timing_on())) {
        return dev.launch_tpc_sync(act.mid, nullptr, err);
    }
    return launch_kept(dev, act.alone, opts, [&act] {
        std::vector<::ge::ChainOpSpec> ops = act.ops;
        if (act.one_launch()) ops.assign(1u, part_ops::tpc_op_after(::ge::ChainBarrierMode::kNone, act.mid));
        set_entry_wait(ops.data(), ops.size(), ::ge::ChainBarrierMode::kNone);
        return ops;
    }, err);
}

}  // namespace gated_mid_detail

struct GatedFfnMid {
    // Tags of the actions' signatures.
    enum Tag : uint64_t {
        kTagDown       = 0x534D4944444E3031ULL,
        kTagUp         = 0x534D494455503031ULL,
        kTagMid        = 0x534D49444D303031ULL,
        kTagMidBehind  = 0x534D49444F563131ULL,
        kTagAbsorbed   = 0x534D494441425331ULL,
        kTagMovedAway  = 0x534D494441425332ULL,
    };

    GatedFfnForm form;

    KernelText kern{};
    bool       kern_borrowed = false;
    CardKernel kern_use{};
    bool       kern_tried = false;
    bool       kern_ready = false;

    // Row scales of the down job's input, apart from the up job's (the mid launch reads one and writes the other).
    ::ge::HbmAlloc out_row_scale_alloc{};
    uint64_t       out_row_scale_va    = 0ULL;
    uint64_t       out_row_scale_bytes = 0ULL;

    // Moved layers write here: at the caller's place the step's own places still belong to others.
    ::ge::HbmAlloc shared_gu_alloc{};
    uint64_t       shared_gu_va    = 0ULL;
    uint64_t       shared_gu_bytes = 0ULL;
    ::ge::HbmAlloc shared_out_alloc{};
    uint64_t       shared_out_va    = 0ULL;
    uint64_t       shared_out_bytes = 0ULL;

    uint64_t                                   logged_rows_mask = 0ULL;
    std::unordered_map<uint64_t, GatedMidPlan> plans;

    explicit GatedFfnMid(const GatedFfnForm& f) : form(f) {}

    // Before any chain is built: loading a kernel makes every kept chain stale.
    template <class Registry>
    bool load_kernel(::ge::DirectScalCard& dev, const Registry& registry, const std::string& elfs_dir,
                     std::string* err = nullptr) {
        if (!dev.is_open()) return false;
        if (kern_ready && kern_use.va != 0ULL) return true;
        if (kern_tried) return false;
        kern_tried = true;
        kern_ready = borrow_or_load_kernel(registry, dev, {form.mid.name, form.mid.file, elfs_dir, SlotRule::kOnCard},
                                           PartKernel<KernelText>{kern, kern_borrowed, {kern_use.va, kern_use.hash, kern_use.small_vlm}},
                                           std::string(form.who) + ": ", err);
        return kern_ready;
    }

    bool ensure_out_row_scale(::ge::DirectScalCard& dev, uint32_t rows, std::string* err = nullptr) {
        const uint64_t need = scalar::align_up_256(uint64_t(std::max(rows, form.least_rows)) * sizeof(float));
        if (out_row_scale_alloc.valid() && out_row_scale_bytes >= need) return true;
        if (out_row_scale_alloc.valid() && dev.is_open()) drop_plans(dev);
        return make_room(dev, need, out_row_scale_alloc, out_row_scale_va, out_row_scale_bytes, err);
    }

    // The moved layers' own places.
    bool ensure_disjoint_io(::ge::DirectScalCard& dev, uint32_t rows, uint32_t max_inter, uint32_t max_out,
                            std::string* err = nullptr) {
        const uint64_t need_gu  = scalar::align_up_256(uint64_t(rows) * uint64_t(2u * max_inter) * sizeof(uint16_t));
        const uint64_t need_out = scalar::align_up_256(uint64_t(rows) * uint64_t(max_out) * sizeof(uint16_t));
        const bool     grow_gu  = !shared_gu_alloc.valid() || shared_gu_bytes < need_gu;
        const bool     grow_out = !shared_out_alloc.valid() || shared_out_bytes < need_out;
        if (grow_gu && !make_room(dev, need_gu, shared_gu_alloc, shared_gu_va, shared_gu_bytes, err)) return false;
        if (grow_out && !make_room(dev, need_out, shared_out_alloc, shared_out_va, shared_out_bytes, err)) return false;
        if ((grow_gu || grow_out) && dev.is_open()) drop_plans(dev);
        return true;
    }

    // The plan of this step, kept by its key. Null: nothing to fuse, or the kernel or the memory is not there.
    template <class Registry>
    GatedMidPlan* plan_step(::ge::DirectScalCard& dev, const Registry& registry, DenseFp8Gemms& gemms,
                            const GatedFfnStep& s) {
        if (s.rows == 0u || !ready_for(dev, registry, gemms, s)) return nullptr;
        const bool    moves = !s.moved.empty() && !part_ops::family_timing_on();
        GatedMidPlan& pi    = plans[plan_key(gemms, s, moves)];
        if (pi.attempted && pi.epoch == dev.kernel_epoch() && pi.gemm_epoch == gemms.epoch) {
            return pi.usable ? &pi : nullptr;
        }
        pi.free_chains(dev);
        pi            = GatedMidPlan{};
        pi.attempted  = true;
        pi.epoch      = dev.kernel_epoch();
        pi.gemm_epoch = gemms.epoch;
        pi.dev        = &dev;
        pi.chain_opts = chain::op_chain_options(/*mme_b2b=*/true);
        if (s.ops.size() < 3u) return nullptr;
        size_for(s.ops, pi);
        for (size_t i = 0u; i + 2u < s.ops.size(); ++i) {
            Layer l{&s.ops[i], &s.ops[i + 1u], &s.ops[i + 2u]};
            if (matches(l) && bind(gemms, s, moves, l) && build(gemms, s, l)) take(l, pi);
        }
        pi.usable = pi.whole_layers + pi.behind_layers > 0u;
        if (pi.usable && s.rank == 0u) log_once(s.rows, pi);
        return pi.usable ? &pi : nullptr;
    }

    // Starts a moved layer's chain.
    bool launch_moved(::ge::DirectScalCard& dev, const GatedMidPlan& pi, int32_t layer_idx,
                      std::string* err = nullptr) const {
        const auto it = pi.moved.find(layer_idx);
        if (it == pi.moved.end() || it->second.ops.empty()) {
            if (err != nullptr) *err = std::string(form.who) + ": missing overlap bundle for layer " + std::to_string(layer_idx);
            return false;
        }
        const GatedMidPlan::MovedLayer& m = it->second;
        return gated_mid_detail::launch_kept(
            dev, m.chain, pi.chain_opts, [&m]() -> const std::vector<::ge::ChainOpSpec>& { return m.ops; }, err);
    }

    // Into the step's hooks, asked before the ones already there (a neighbour's late rescale is this part's).
    void install_hooks(LiveStepBuffers& bufs, const GatedMidPlan& pi, StepOpHooks& saved, bool& wrapped) const {
        if (!pi.usable) return;
        save_hooks_once(bufs.op_hooks, saved, wrapped);
        const GatedMidPlan* plan = &pi;
        const char*         who  = form.who;
        add_part_hooks<HookOrder::kPartFirst>(
            bufs.op_hooks, who, [plan](const OpDispatchRecord& rec) { return plan->find(rec); },
            [who](const GatedMidAction* act, const OpDispatchRecord& rec, const HookChainOut& out, std::string* err) {
                return gated_mid_detail::emit(who, *act, rec, out, err);
            },
            [plan, who](const GatedMidAction* act, const OpDispatchRecord&, std::string* err) {
                if (act->kind == GatedMidKind::kAbsorbed) return true;
                if (plan->dev == nullptr || !plan->dev->is_open()) {
                    if (err != nullptr) *err = std::string(who) + ": device unavailable for non-chained launch";
                    return false;
                }
                return gated_mid_detail::launch_alone(*plan->dev, *act, plan->chain_opts, err);
            });
    }

    void clear(::ge::DirectScalCard& dev) noexcept {
        for (auto& kv : plans) kv.second.free_chains(dev);
        plans.clear();
        logged_rows_mask = 0ULL;
        drop_room(dev, out_row_scale_alloc, out_row_scale_va, out_row_scale_bytes);
        drop_room(dev, shared_gu_alloc, shared_gu_va, shared_gu_bytes);
        drop_room(dev, shared_out_alloc, shared_out_va, shared_out_bytes);
        DenseFp8Gemms::drop_kernel(dev, {kern, kern_borrowed, {kern_use.va, kern_use.hash, kern_use.small_vlm}});
        kern_tried = false;
        kern_ready = false;
    }

private:
    // One layer while it is planned.
    struct Layer {
        const OpDispatchRecord*              up;
        const OpDispatchRecord*              act;
        const OpDispatchRecord*              down;
        const DenseWeightEntry*              up_w   = nullptr;
        const DenseWeightEntry*              down_w = nullptr;
        bool                                 behind = false;  // a neighbour ran the up job
        bool                                 moved  = false;
        bool                                 reader_rescales = false;
        uint64_t                             up_a_va = 0ULL, up_c_va = 0ULL, down_a_va = 0ULL, down_c_va = 0ULL;
        uint32_t                             word = 0u;
        std::vector<::ge::ChainOpSpec>       up_ops{}, down_ops{};
        ::ge::TpcLaunchParams                mid{};
    };

    static bool make_room(::ge::DirectScalCard& dev, uint64_t need, ::ge::HbmAlloc& at, uint64_t& va, uint64_t& bytes,
                          std::string* err) {
        if (at.valid() && dev.is_open()) dev.free_hbm(at);
        at    = dev.alloc_hbm(need, err);
        va    = at.valid() ? at.dev_va : 0ULL;
        bytes = at.valid() ? need : 0ULL;
        return at.valid();
    }

    static void drop_room(::ge::DirectScalCard& dev, ::ge::HbmAlloc& at, uint64_t& va, uint64_t& bytes) noexcept {
        if (dev.is_open() && at.valid()) dev.free_hbm(at);
        at    = ::ge::HbmAlloc{};
        va    = 0ULL;
        bytes = 0ULL;
    }

    // The plans' launches hold addresses that are gone: they are made anew when asked for.
    void drop_plans(::ge::DirectScalCard& dev) noexcept {
        for (auto& kv : plans) {
            kv.second.free_chains(dev);
            kv.second.attempted = false;
        }
    }

    template <class Registry>
    bool ready_for(::ge::DirectScalCard& dev, const Registry& registry, DenseFp8Gemms& gemms, const GatedFfnStep& s) {
        std::string why;
        const auto  warn = [&](const char* what) {
            if (s.rank == 0u && !why.empty()) std::fprintf(stderr, "[WARN] %s: %s failed: %s\n", form.who, what, why.c_str());
            return false;
        };
        if (!load_kernel(dev, registry, s.elfs_dir, &why)) {
            if (s.rank == 0u && !why.empty()) std::fprintf(stderr, "[WARN] %s (%s)\n", why.c_str(), form.off_note);
            return false;
        }
        if (!ensure_out_row_scale(dev, s.rows, &why)) return warn("out_row_scale alloc");
        if (!gemms.ensure_scratch(dev, s.rows, gemms.max_k, &why)) return warn("dense_fp8 scratch");
        if (s.moved.empty() || part_ops::family_timing_on()) return true;
        return ensure_disjoint_io(dev, s.rows, form.moved_inter, std::max(form.moved_out, gemms.max_k), &why) ||
               warn("disjoint_io alloc");
    }

    uint64_t plan_key(const DenseFp8Gemms& gemms, const GatedFfnStep& s, bool moves) const noexcept {
        uint64_t h = part_ops::kSigSeed;
        for (uint64_t v : std::initializer_list<uint64_t>{
                 s.key, s.rows, s.rank, s.dual ? 1u : 0u, gemms.scratch_a_f8_va, gemms.scratch_row_scale_va, out_row_scale_va,
                 moves ? shared_gu_va : 0u, moves ? shared_out_va : 0u, moves ? s.moved.size() : 0u}) {
            h = part_ops::mix_u64(h, v);
        }
        for (size_t l = 0u; moves && l < s.moved.size(); ++l) {
            if (s.moved[l] != 0u) h = part_ops::mix_u64(h, l + 1u);
        }
        return h;
    }

    static void size_for(const std::vector<OpDispatchRecord>& ops, GatedMidPlan& pi) {
        int32_t last_layer = -1;
        for (const OpDispatchRecord& op : ops) last_layer = std::max(last_layer, op.layer_idx);
        pi.actions.resize(dispatch_slots(ops));
        if (last_layer >= 0) pi.overlap_layer_mask.assign(static_cast<size_t>(last_layer) + 1u, 0u);
    }

    bool matches(const Layer& l) const {
        const auto job = [](const OpDispatchRecord& r, const char* name) {
            return r.op_kind == StepOpKind::MME && !r.rmw_fused && r.op_name == name;
        };
        return job(*l.up, form.up_op) && l.act->op_kind == StepOpKind::TPC && l.act->op_name == form.act_op &&
               job(*l.down, form.down_op) && l.up->layer_idx >= 0 && l.act->layer_idx == l.up->layer_idx &&
               l.down->layer_idx == l.up->layer_idx;
    }

    // The weights, places and activation of the layer; false: it stays as it is.
    bool bind(const DenseFp8Gemms& gemms, const GatedFfnStep& s, bool moves, Layer& l) const {
        const int32_t       lid   = l.up->layer_idx;
        const GatedFfnTaken taken = s.taken ? s.taken(lid) : GatedFfnTaken::kNothing;
        if (taken == GatedFfnTaken::kAll) return false;
        l.behind = taken == GatedFfnTaken::kUpJob;
        l.moved  = moves && !l.behind && static_cast<size_t>(lid) < s.moved.size() && s.moved[static_cast<size_t>(lid)] != 0u;
        l.up_w   = gemms.find(lid, form.up_op);
        l.down_w = gemms.find(lid, form.down_op);
        if (l.up_w == nullptr || l.down_w == nullptr) return false;
        const uint32_t inter = l.down_w->k;
        if (inter == 0u || (inter % 32u) != 0u || l.up_w->n != 2u * inter) return false;
        const auto rows_of = [&s](const OpDispatchRecord& r) { return r.mme_shape.m > 0u ? r.mme_shape.m : s.rows; };
        if (rows_of(*l.up) != s.rows || rows_of(*l.down) != s.rows || l.act->rows != s.rows) return false;
        if (l.moved && !moved_fits(l, s.rows)) return false;
        std::string ignored;
        const auto& at = s.bufs.mme_addrs_cb;
        if (!at(*l.up, l.up_a_va, l.up_c_va, &ignored) || l.up_a_va == 0ULL || l.up_c_va == 0ULL) return false;
        if (!at(*l.down, l.down_a_va, l.down_c_va, &ignored) || l.down_a_va == 0ULL || l.down_c_va == 0ULL) return false;
        if (!bind_activation(s, inter, l)) return false;
        l.reader_rescales = s.reader_rescales && s.reader_rescales(lid);
        return true;
    }

    bool moved_fits(const Layer& l, uint32_t rows) const noexcept {
        const uint64_t gu  = uint64_t(rows) * uint64_t(l.up_w->n) * sizeof(uint16_t);
        const uint64_t out = uint64_t(rows) * uint64_t(l.down_w->n) * sizeof(uint16_t);
        return shared_gu_va != 0ULL && shared_gu_bytes >= gu && shared_out_va != 0ULL && shared_out_bytes >= out;
    }

    // The activation reads the up job's output and writes the down job's input, whole and dense.
    bool bind_activation(const GatedFfnStep& s, uint32_t inter, Layer& l) const {
        ::ge::TpcLaunchParams p{};
        GatedActivation       a;
        std::string           ignored;
        p.kernel_text_hbm_va = kern_use.va;
        if (!s.bufs.tpc_params_cb(*l.act, p, &ignored) || !form.read_activation(p, a)) return false;
        l.word = a.word;
        return part_ops::block_dtype(*a.in) == ::ge::kTpcDtBf16 && part_ops::block_dtype(*a.out) == ::ge::kTpcDtBf16 &&
               part_ops::block_va(*a.in) == l.up_c_va && part_ops::block_va(*a.out) == l.down_a_va &&
               part_ops::is_dense_2d(*a.in, 2u * inter, s.rows) && part_ops::is_dense_2d(*a.out, inter, s.rows);
    }

    // The layer's ops: quant and up job (unless a neighbour ran them), the mid launch, down job and its rescale.
    bool build(DenseFp8Gemms& gemms, const GatedFfnStep& s, Layer& l) const {
        DenseFp8Gemms::DispatchArgs up{};
        up.rows              = s.rows;
        up.a_bf16_va         = l.up_a_va;
        up.c_bf16_va         = l.moved ? shared_gu_va : l.up_c_va;
        up.allow_dual_mme    = s.dual;
        up.skip_post_rescale = true;
        if (!l.behind && !gemms.append_gemm_ops(*l.up_w, up, l.up_ops)) return false;
        DenseFp8Gemms::DispatchArgs down{};
        down.rows              = s.rows;
        down.a_bf16_va         = l.down_a_va;
        down.c_bf16_va         = l.moved ? shared_out_va : l.down_c_va;
        down.row_scale_va      = out_row_scale_va;
        down.allow_dual_mme    = s.dual;
        down.skip_input_quant  = true;
        down.skip_post_rescale = l.reader_rescales;
        down.entry_wait        = ::ge::ChainBarrierMode::kWaitTpc;
        if (!gemms.append_gemm_ops(*l.down_w, down, l.down_ops)) return false;
        l.mid = form.mid_launch(kern_use, {up.c_bf16_va, gemms.scratch_row_scale_va, l.up_w->c_scale_va,
                                           gemms.scratch_a_f8_va, out_row_scale_va, l.down_w->k, s.rows, l.word});
        return true;
    }

    static GatedMidAction action(GatedMidKind kind, const OpDispatchRecord& rec, uint64_t sig) {
        GatedMidAction a{};
        a.kind      = kind;
        a.layer_idx = rec.layer_idx;
        a.name_hash = part_ops::hash_text(rec.op_name);
        a.sig       = sig;
        return a;
    }

    static GatedMidAction absorbed(const OpDispatchRecord& rec, Tag tag) {
        return action(GatedMidKind::kAbsorbed, rec, part_ops::mix_u64(tag, uint64_t(rec.dispatch_idx)));
    }

    static GatedMidAction run_ops(const OpDispatchRecord& rec, Tag tag, std::vector<::ge::ChainOpSpec> ops, uint8_t last) {
        GatedMidAction a = action(GatedMidKind::kOps, rec,
                                  gated_mid_detail::hash_ops(part_ops::mix_u64(tag, uint64_t(rec.layer_idx)), ops));
        a.last_group     = last;
        a.ops            = std::move(ops);
        return a;
    }

    static GatedMidAction run_mid(GatedMidKind kind, const OpDispatchRecord& rec, Tag tag, const ::ge::TpcLaunchParams& p) {
        GatedMidAction a = action(kind, rec, gated_mid_detail::hash_launch(part_ops::mix_u64(tag, uint64_t(rec.layer_idx)), p));
        a.mid            = p;
        return a;
    }

    // Puts the layer into the plan.
    static void take(Layer& l, GatedMidPlan& pi) {
        if (l.moved) return take_moved(l, pi);
        const auto put = [&pi](const OpDispatchRecord& rec, GatedMidAction a) { pi.actions[rec.dispatch_idx] = std::move(a); };
        if (l.behind) {
            put(*l.up, run_mid(GatedMidKind::kMidBehindAll, *l.up, kTagMidBehind, l.mid));
            put(*l.act, absorbed(*l.act, kTagAbsorbed));
            ++pi.behind_layers;
        } else {
            put(*l.up, run_ops(*l.up, kTagUp, std::move(l.up_ops), ::ge::kScalGroupMme));
            put(*l.act, run_mid(GatedMidKind::kMid, *l.act, kTagMid, l.mid));
            ++pi.whole_layers;
        }
        put(*l.down, run_ops(*l.down, kTagDown, std::move(l.down_ops),
                             l.reader_rescales ? ::ge::kScalGroupMme : ::ge::kScalGroupTpc));
    }

    static void take_moved(Layer& l, GatedMidPlan& pi) {
        for (const OpDispatchRecord* rec : {l.up, l.act, l.down}) pi.actions[rec->dispatch_idx] = absorbed(*rec, kTagMovedAway);
        std::vector<::ge::ChainOpSpec> ops = std::move(l.up_ops);
        ops.push_back(part_ops::tpc_op_after(::ge::ChainBarrierMode::kWaitMme, l.mid));
        ops.insert(ops.end(), l.down_ops.begin(), l.down_ops.end());
        const auto lid             = static_cast<size_t>(l.up->layer_idx);
        pi.overlap_layer_mask[lid] = 1u;
        pi.overlap_active          = true;
        pi.moved[l.up->layer_idx]  = {std::move(ops), {}};
        ++pi.overlap_layers;
        ++pi.whole_layers;
    }

    void log_once(uint32_t rows, const GatedMidPlan& pi) {
        const uint64_t bit = rows < 64u ? (1ULL << rows) : (1ULL << 63u);
        if ((logged_rows_mask & bit) != 0ULL) return;
        logged_rows_mask |= bit;
        const uint32_t saved = (pi.whole_layers + pi.behind_layers) * 2u;
        std::fprintf(stderr,
                     "[INFO] %s: active rows=%u mode0=%u overlap1=%u step_overlap=%u (-%u TPC launches & -%u barriers/step)\n",
                     form.log_name, rows, pi.whole_layers, pi.behind_layers, pi.overlap_layers, saved, saved);
    }
};

}  // namespace banz::core::ffn
