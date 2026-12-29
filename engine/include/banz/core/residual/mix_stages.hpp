// SPDX-License-Identifier: Apache-2.0
#pragma once
// The plan of a model's collapse stages around the mixing product (banz/core/residual/stream_mix.hpp), any model:
// [scatter] ... [mixing op] [Sinkhorn on the mixes] [norm of the collapsed row]. Where every check holds the Sinkhorn
// goes into the norm (its `flags |= 16`: 12 tensors, 7 SRFs), the mean squares into the scatter that wrote the stream
// (`mode = 3`, tensor 5), and the mixing op runs in the step's chain, beside the mean squares when they are its own. Late
// mix (core/chain/late_side.hpp): the norm starts beside the mixing product and the Sinkhorn runs behind the next matrix
// job. Mixes and mean squares move to the slab when their arena bytes are in the way. Any stage that does not fit keeps
// its ops. The model gives op names, kernels and what it wants (Wants); no switch is read here.
#include "banz/core/ab_switch.hpp"
#include "banz/core/chain/act_readers.hpp"
#include "banz/core/chain/hook_part.hpp"
#include "banz/core/chain/late_side.hpp"
#include "banz/core/chain/launch_fields.hpp"
#include "banz/core/chain/part_kernel.hpp"
#include "banz/core/chain/part_ops.hpp"
#include "banz/core/residual/stream_mix.hpp"
#include "banz/step_executor.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace banz::core::residual {

inline constexpr uint32_t kHcNormFlagFusedSinkhorn    = 16u;
inline constexpr uint32_t kMeanSquareInScatterMinRows = 1u;

// Which ops make a stage, by name.
struct MixStageForm {
    const char* log_name = "stream mix";
    bool (*sinkhorn_of)(std::string_view mix_op, std::string_view op)   = nullptr;  // the Sinkhorn on that op's mixes
    bool (*norm_of)(std::string_view sinkhorn_op, std::string_view op) = nullptr;  // the norm behind that Sinkhorn
    bool (*is_scatter)(std::string_view op)                            = nullptr;  // writes a stage's stream
};

struct MixStages : StreamMixMme {
    using Rec = OpDispatchRecord;

    MixStageForm stages;

    struct OverlapPlanKey {
        uint64_t plan_key        = 0ULL;
        uint64_t tpc_bind_key    = 0ULL;
        uint64_t hc_norm_va      = 0ULL;
        uint64_t mhc_post_va     = 0ULL;
        size_t   op_count        = 0u;
        uint32_t rows            = 0u;
        uint32_t min_rows        = 0u;
        uint32_t inline_min_rows = 0u;
        uint16_t flags           = 0u;
        size_t   first_op        = 0u;  // the op the step begins at (the driver's step_op_range_begin)

        bool operator==(const OverlapPlanKey&) const noexcept = default;
    };

    struct OverlapPlanKeyHash {
        size_t operator()(const OverlapPlanKey& k) const noexcept {
            uint64_t h = part_ops::kSigSeed;
            for (uint64_t v : {k.plan_key, k.tpc_bind_key, k.hc_norm_va, k.mhc_post_va, uint64_t(k.op_count),
                               (uint64_t(k.rows) << 32u) | k.min_rows, (uint64_t(k.inline_min_rows) << 16u) | k.flags,
                               uint64_t(k.first_op)}) {
                mix_sig(h, v);
            }
            return static_cast<size_t>(h);
        }
    };

    CardKernel hc_norm;       // the norm that can hold the Sinkhorn
    CardKernel hc_mixes_tpc;  // the FP32 mixing kernel
    CardKernel mhc_post;      // the scatter that can make the mean squares

    uint64_t                     fuse_logged_rows_mask    = 0ULL;
    uint64_t                     fuse_ms_logged_rows_mask = 0ULL;
    std::unordered_set<uint32_t> late_logged_plans;  // row widths whose plan line is out
    std::unordered_map<OverlapPlanKey, MixPlan, OverlapPlanKeyHash> overlap_plans;

    explicit MixStages(const StreamMixForm& f, const MixStageForm& s) : StreamMixMme(f), stages(s) {}

    // ---- late mix ----

    // Splits a fused norm launch (12 tensors, 7 SRFs) into the norm alone and the
    // standalone Sinkhorn on the same mixes, mean squares and outputs. False: not that form.
    bool split_fused_norm(const SlotOf& slot_of, const TpcParamsCb& cb, const Rec& sink_rec,
                          const ::ge::TpcLaunchParams& fused, FusedOpEntry& norm, FusedOpEntry& side) const {
        if (fused.tensors.size() != 12u || fused.srfs.size() != 7u ||
            (fused.srfs[1] & kHcNormFlagFusedSinkhorn) == 0u || !plain_tpc_entry(slot_of, cb, sink_rec, side) ||
            side.tpc.tensors.size() != 7u || side.tpc.srfs.size() != 5u) {
            return false;
        }
        for (size_t k = 2u; k < 7u; ++k) {
            if (tensor_va(side.tpc.tensors[k]) != tensor_va(fused.tensors[5u + k])) return false;
        }
        set_tensor_va(side.tpc.tensors[0], scratch_mixes_va);
        set_tensor_va(side.tpc.tensors[1], tensor_va(fused.tensors[6]));
        side = fused_entry(0x4C41544553494E4BULL, sink_rec, std::move(side.tpc));
        norm.tpc = fused;
        norm.tpc.srfs.resize(2u);
        norm.tpc.srfs[1] &= ~kHcNormFlagFusedSinkhorn;
        norm.tpc.tensors.resize(5u);
        norm = fused_entry(0x4C4154454E4F524DULL, sink_rec, std::move(norm.tpc));
        return true;
    }

    // Turns the stage whose mixing op sits at `i` (its three ops hold today's roles) into the late form. `untouched`
    // (first, last, va, bytes): no op of [first, last) touches those arena bytes. False: the stage keeps today's form.
    template <typename Claimed, typename Untouched>
    bool plan_late_stage(const SlotOf& slot_of, const TpcParamsCb& cb, const std::vector<Rec>& ops,
                         size_t i, const Claimed& expanded_upstream, const Untouched& untouched,
                         MixPlan& built) const {
        LateHost      late;
        FusedOpEntry  norm;
        const int64_t host = late_host_pos(ops, i + 2u, expanded_upstream, late.own_op);
        FusedOpEntry& now  = built.fused_entries[static_cast<size_t>(built.fused_idx_by_dispatch[ops[i + 2u].dispatch_idx])];
        if (host < 0 || built.role_by_dispatch[ops[size_t(host)].dispatch_idx] != kRoleNone ||
            uint64_t(ops[i].rows) * model_mixes * sizeof(float) > scratch_mixes_bytes ||
            !split_fused_norm(slot_of, cb, ops[i + 1u], now.tpc, norm, late.side)) {
            return false;
        }
        const size_t end = static_cast<size_t>(host) + 1u;
        for (size_t k : {size_t{1}, size_t{4}, size_t{5}, size_t{6}}) {  // mean squares, pre, post, residual weights
            const auto& t = late.side.tpc.tensors[k];
            if (k == 1u && tensor_va(t) == scratch_ms_va) continue;  // the slab: next written by the next scatter
            if (!untouched(i + 2u, end, tensor_va(t), part_ops::tensor_span_bytes(t))) return false;
        }
        const auto& x = norm.tpc.tensors[0];
        for (size_t k : {size_t{3}, size_t{4}}) {  // the norm writes while the mixing GEMM reads x
            const auto& t = norm.tpc.tensors[k];
            if (span_of(x) & span_of(t)) return false;
        }
        const Rec& h = ops[static_cast<size_t>(host)];
        if (late.own_op && !plain_tpc_entry(slot_of, cb, h, late.own)) return false;
        late.stage = ops[i + 2u].dispatch_idx;
        late.rows  = ops[i].rows;
        now        = std::move(norm);
        built.use_scratch_by_dispatch[ops[i].dispatch_idx] = 1u;
        built.role_by_dispatch[late.stage]                 = kRoleLateNorm;
        built.role_by_dispatch[h.dispatch_idx]             = kRoleLateHost;
        built.late_hosts.emplace(h.dispatch_idx, std::move(late));
        return true;
    }

    // Every stage in the form [mixing GEMM] [absorbed Sinkhorn] [fused norm behind the GEMM]; the number turned late.
    template <typename Claimed, typename Untouched>
    size_t plan_late_mix(const SlotOf& slot_of, const TpcParamsCb& cb, const std::vector<Rec>& ops,
                         const Claimed& expanded_upstream, const Untouched& untouched, MixPlan& built) const {
        size_t turned = 0u;
        for (size_t i = 0u; i + 3u < ops.size(); ++i) {
            if (built.role_for(ops[i]) != kRoleExpandMmeOnly || built.role_for(ops[i + 1u]) != kRoleFusedSinkhorn ||
                built.role_for(ops[i + 2u]) != kRoleFusedNormSerial) {
                continue;
            }
            turned += plan_late_stage(slot_of, cb, ops, i, expanded_upstream, untouched, built) ? 1u : 0u;
        }
        return turned;
    }

    // ---- the step's plan ----

    struct Wants {
        bool in_chain = false, overlap = false, fuse_sinkhorn = false, fuse_ms_post = false, late = false;
        uint32_t min_rows = 0u, inline_min_rows = 0u;
    };

    struct Counts {
        size_t stages = 0u, fused = 0u, overlap = 0u, fp8 = 0u, redir = 0u, va_blocked = 0u;
        size_t ms_cand = 0u, ms_fused = 0u, ms_scratch = 0u;
    };

    // One planning run: the step, what is wanted and the plan being filled.
    struct Planning {
        const LiveStepBuffers&     bufs;
        const std::vector<Rec>&    ops;
        const act::ActivationPlan& aplan;
        uint64_t                   arena;
        size_t                     first_op;
        Wants                      want;
        MixPlan&          built;
        Counts                     n{};
        size_t                     last_ms_reader = chain::kNoOp;  // of the scratch's mean squares

        bool aplan_ok() const { return aplan.records.size() == ops.size(); }
        bool blocked(const Rec& r) const {
            const auto& h = bufs.op_hooks;
            return (h.skip && h.skip(r)) || (h.sync_after && h.sync_after(r)) || (h.async_after && h.async_after(r));
        }
        bool expanded(const Rec& r) const { return bufs.op_hooks.expand_pred && bufs.op_hooks.expand_pred(r); }
        bool replaced(const Rec& r) const { return bufs.op_hooks.replace_pred && bufs.op_hooks.replace_pred(r); }
        bool claimed(const Rec& r) const { return blocked(r) || expanded(r) || replaced(r); }
        bool sole_reader(size_t pos, std::string_view param, size_t reader) const {
            return aplan_ok() && chain::sole_reader(aplan, pos, param) == reader;
        }
        bool untouched(size_t first, size_t last, uint64_t va, uint64_t bytes) const {
            return aplan_ok() && chain::span_untouched(aplan, arena, first, last, va, bytes);
        }
    };

    // One stage: [mixing op i] [Sinkhorn i + 1] [norm i + 2].
    struct Stage {
        size_t                i = 0u;
        ::ge::TpcLaunchParams sink{}, norm{}, mix_tpc{};
        uint64_t arena_ms_va = 0ULL;         // where the graph has the mean squares
        bool mme = false, in_chain = false;  // the mixing op runs as a matrix job, inside the step's chain
        bool fp8_norm = false;               // an upstream part already took the norm (FP8 rows out)
        bool on_scratch = false;             // mixes and mean squares go to the slab
        bool ms_fused = false;               // the scatter before makes the mean squares
    };

    struct Span {
        uint64_t lo = 0ULL;
        uint64_t sz = 0ULL;
        bool operator&(const Span& o) const noexcept { return part_ops::ranges_overlap(lo, sz, o.lo, o.sz); }
    };

    static Span span_of(const ::ge::BlockTpcTensor& t, bool used = true) noexcept {
        return {tensor_va(t), used ? part_ops::tensor_span_bytes(t) : 0ULL};
    }

    // The norm's launch as the step would run it: the driver's own, or the one an upstream part (dense FP8's quant
    // plan with `flags | 8` and FP8 `out_q`) puts into the chain.
    bool norm_launch(const Planning& s, const Rec& rec, Stage& g) const {
        std::string err;
        if (!s.expanded(rec)) {
            if (s.replaced(rec)) return false;
            chain::put_kernel(g.norm, hc_norm.va, hc_norm.hash, hc_norm.small_vlm);
            return s.bufs.tpc_params_cb(rec, g.norm, &err);
        }
        std::vector<::ge::MmeDescriptorTemplate> tmpls;
        std::vector<::ge::ChainOpSpec>           got;
        uint64_t                                 sig  = 0ULL;
        uint8_t                                  last = 0xFFu;
        if (!s.bufs.op_hooks.expand_fn || !s.bufs.op_hooks.expand_fn(rec, ::ge::kScalGroupTpc, tmpls, got, sig, last, &err) ||
            got.size() != 1u || got[0].engine_group != ::ge::kScalGroupTpc || got[0].tpc.kernel_text_hbm_va != hc_norm.va) {
            return false;
        }
        g.norm     = std::move(got[0].tpc);
        g.fp8_norm = true;
        return true;
    }

    bool bind_stage(const Planning& s, Stage& g) const {
        std::string err;
        const Rec&  sink = s.ops[g.i + 1u];
        g.sink.kernel_text_hbm_va = sinkhorn.loaded() ? sinkhorn.va : hc_norm.va;
        return s.bufs.tpc_params_cb(sink, g.sink, &err) && g.sink.tensors.size() >= 7u && g.sink.srfs.size() >= 5u &&
               norm_launch(s, s.ops[g.i + 2u], g) && g.norm.tensors.size() == 5u && g.norm.srfs.size() == 2u &&
               (g.norm.srfs[1] & kHcNormFlagFusedSinkhorn) == 0u && g.norm.grid_size[0] == s.ops[g.i].rows &&
               g.norm.box_size[0] >= 1u;
    }

    // The fused kernel's contract on types and sizes: sink {mixes, ms, scale, base, pre, post, comb}, norm {x, pre,
    // w, out, out_q}.
    static bool stage_fits(const Stage& g, uint32_t rows) noexcept {
        using part_ops::block_dtype;
        const auto &k = g.sink.tensors, &n = g.norm.tensors;
        for (size_t t = 0u; t < 7u; ++t) {
            if (block_dtype(k[t]) != ::ge::kTpcDtFp32) return false;
        }
        const auto oq = (g.norm.srfs[1] & 8u) != 0u ? ::ge::kTpcDtFp8_143 : ::ge::kTpcDtBf16;
        if (block_dtype(n[0]) != ::ge::kTpcDtBf16 || block_dtype(n[1]) != ::ge::kTpcDtFp32 ||
            block_dtype(n[2]) != ::ge::kTpcDtBf16 || block_dtype(n[4]) != oq) {
            return false;
        }
        const auto columns = [&](const ::ge::BlockTpcTensor& t, uint32_t cols) {
            return t.dim_0_size == rows && t.dim_1_size == cols && t.dim_0_stride == 1u && t.dim_1_stride == rows;
        };
        return k[0].dim_0_size == rows && k[0].dim_1_size >= 24u && k[1].dim_0_size >= rows && k[2].dim_0_size >= 3u &&
               k[3].dim_0_size >= 24u && columns(k[4], 4u) && columns(k[5], 4u) && columns(k[6], 16u) &&
               n[4].dim_1_size == rows;
    }

    static bool stage_bound(const Stage& g, uint32_t rows) noexcept {
        const auto &   k = g.sink.tensors, &n = g.norm.tensors;
        const uint32_t flags = g.norm.srfs[1];
        for (size_t t = 0u; t < 7u; ++t) {
            if (tensor_va(k[t]) == 0ULL) return false;
            // Parallel 64-token tile ownership when `rows % 64 == 0` requires 256B base alignment.
            if (t >= 4u && (rows % 64u) == 0u && (tensor_va(k[t]) % 256ULL) != 0ULL) return false;
        }
        return tensor_va(n[0]) != 0ULL && tensor_va(n[2]) != 0ULL && ((flags & 1u) == 0u || tensor_va(n[1]) != 0ULL) &&
               ((flags & 2u) == 0u || tensor_va(n[3]) != 0ULL) && ((flags & 12u) == 0u || tensor_va(n[4]) != 0ULL);
    }

    enum class Places : uint8_t { kClear, kMixesInTheWay, kBlocked };

    // What the fused launch writes against what it reads: only mixes and mean squares can go elsewhere.
    static Places stage_places(const Stage& g, uint32_t rows) noexcept {
        const auto &   k = g.sink.tensors, &n = g.norm.tensors;
        const uint32_t flags = g.norm.srfs[1];
        Span           oq    = span_of(n[4], (flags & 12u) != 0u);
        if ((flags & 8u) != 0u) oq.sz = std::max(oq.sz, uint64_t(n[4].dim_2_stride) + uint64_t(rows) * sizeof(float));
        const Span outs[]  = {span_of(k[4]), span_of(k[5]), span_of(k[6]), span_of(n[3], (flags & 2u) != 0u), oq};
        const Span reads[] = {span_of(n[0]), span_of(n[1], (flags & 1u) != 0u), span_of(n[2]), outs[3], oq, span_of(k[2]), span_of(k[3])};
        for (size_t a = 0u; a < 3u; ++a) {
            for (size_t b = a + 1u; b < 3u; ++b) {
                if (outs[a] & outs[b]) return Places::kBlocked;
            }
            for (const Span& r : reads) {
                if (outs[a] & r) return Places::kBlocked;
            }
        }
        for (size_t a : {size_t{3}, size_t{4}}) {
            if ((outs[a] & reads[5]) || (outs[a] & reads[6])) return Places::kBlocked;
        }
        const Span mixes = span_of(k[0]), ms = span_of(k[1]);
        for (const Span& o : outs) {
            if ((mixes & o) || (ms & o)) return Places::kMixesInTheWay;
        }
        return Places::kClear;
    }

    // Mixes and mean squares onto the slab; the mixing op must be ours to redirect, as a matrix job or as its kernel.
    bool move_to_scratch(const Planning& s, Stage& g) const {
        const Rec&     r0 = s.ops[g.i];
        auto&          k  = g.sink.tensors;
        const uint64_t need_mix = uint64_t(r0.rows) * uint64_t(k[0].dim_1_size) * sizeof(float);
        if (scratch_mixes_va == 0ULL || scratch_ms_va == 0ULL || need_mix > scratch_mixes_bytes ||
            uint64_t(r0.rows) * sizeof(float) > scratch_ms_bytes || !s.sole_reader(g.i, "mixes", g.i + 1u) ||
            !s.sole_reader(g.i, "ms", g.i + 1u)) {
            return false;
        }
        if (!g.mme) {
            std::string err;
            if (!hc_mixes_tpc.loaded() || s.claimed(r0)) return false;
            chain::put_kernel(g.mix_tpc, hc_mixes_tpc.va, hc_mixes_tpc.hash, hc_mixes_tpc.small_vlm);
            auto& t = g.mix_tpc.tensors;
            if (!s.bufs.tpc_params_cb(r0, g.mix_tpc, &err) || t.size() < 4u || tensor_va(t[2]) != tensor_va(k[0]) ||
                tensor_va(t[3]) != tensor_va(k[1])) {
                return false;
            }
            set_tensor_va(t[2], scratch_mixes_va);
            set_tensor_va(t[3], scratch_ms_va);
        }
        set_tensor_va(k[0], scratch_mixes_va);
        set_tensor_va(k[1], scratch_ms_va);
        return g.on_scratch = true;
    }

    // The scatter that wrote stream `x` of the mixing op at `i`, bound and able to make the mean squares too (mode 0 on
    // the whole [H, 4, rows] at `x_va`); -1 with an op of another kind between (Engram layers, a step's first op).
    int64_t scatter_before(const Planning& s, size_t i, const ResolvedOpArgs& a, ::ge::TpcLaunchParams& p) const {
        const Rec& r0 = s.ops[i];
        // Lead ops before `i` (StepOpHooks::lead_pred) rewrite `x`: no norm from before them may serve it.
        if (!s.aplan_ok() || (s.bufs.op_hooks.lead_pred && s.bufs.op_hooks.lead_pred(r0))) return -1;
        // A step that begins past the producer (BANZ_CORE_LADDER_ROWS) never ran it: its norm is not there.
        const size_t at = chain::last_writer_before(s.aplan, s.first_op, i, "x");
        if (at == chain::kNoOp) return -1;
        const Rec& rp = s.ops[at];
        if (rp.op_kind != StepOpKind::TPC || !stages.is_scatter(rp.op_name) || rp.rows != r0.rows ||
            s.claimed(rp) || rp.dispatch_idx >= s.built.role_by_dispatch.size() || s.built.role_for(rp) != kRoleNone) {
            return -1;
        }
        std::string err;
        chain::put_kernel(p, mhc_post.va, mhc_post.hash, mhc_post.small_vlm);
        if (!s.bufs.tpc_params_cb(rp, p, &err) || p.tensors.size() != 5u || p.srfs.size() != 2u ||
            (p.srfs[0] & 0x0Fu) != 0u || p.srfs[1] != 0u) {
            return -1;
        }
        const auto& ty = p.tensors[4];
        const bool  ok = part_ops::block_dtype(ty) == ::ge::kTpcDtBf16 && tensor_va(ty) == a.x_va &&
                        ty.dim_1_size == 4u && ty.dim_2_size == r0.rows && ty.dim_0_size != 0u &&
                        uint64_t(ty.dim_0_size) * 4ULL == uint64_t(a.width) && ty.dim_0_stride == 1u &&
                        ty.dim_1_stride == ty.dim_0_size && ty.dim_2_stride == a.width;
        const bool bound = std::all_of(p.tensors.begin(), p.tensors.end(), [](const auto& t) { return tensor_va(t) != 0ULL; });
        return ok && bound ? static_cast<int64_t>(at) : -1;
    }

    // Where the scatter at `p` may write the mean squares the stage at `i` reads: their own place when nothing lies on
    // it up to there, else the slab's when `may_move`. 0: nowhere.
    uint64_t ms_place(const Planning& s, size_t i, size_t p, const ::ge::TpcLaunchParams& scatter, uint64_t own_va, bool may_move) const {
        const Span own{own_va, uint64_t(s.ops[i].rows) * sizeof(float)};
        const auto hits = [&](const auto& t) { return own & span_of(t); };
        if (own_va != 0ULL && std::none_of(scatter.tensors.begin(), scatter.tensors.end(), hits) &&
            s.untouched(p + 1u, i, own.lo, own.sz)) {
            return own_va;
        }
        const bool slab_free = s.last_ms_reader == chain::kNoOp || p > s.last_ms_reader;
        const bool ok = may_move && scratch_ms_va != 0ULL && own.sz <= scratch_ms_bytes && slab_free && s.sole_reader(i, "ms", i + 1u);
        return ok ? scratch_ms_va : 0ULL;
    }

    // P6-15: the scatter that wrote the stage's `x` also sums the mean squares (`mode = 3`), so the mixing op runs no
    // mean square launch. `own_va`: their place in the arena, 0 when the stage already reads the slab. Returns where
    // they are, 0: not fused.
    uint64_t fuse_ms_post(Planning& s, size_t i, const ResolvedOpArgs& a, uint64_t own_va, bool may_move) const {
        ::ge::TpcLaunchParams p{};
        const Rec& r0 = s.ops[i];
        if (!s.want.fuse_ms_post || r0.rows < kMeanSquareInScatterMinRows) return 0ULL;
        const int64_t at = scatter_before(s, i, a, p);
        const uint64_t va = at < 0 ? 0ULL : ms_place(s, i, size_t(at), p, own_va, may_move);
        if (va == 0ULL) return 0ULL;
        const Rec& rp = s.ops[size_t(at)];
        chain::put_kernel(p, mhc_post.va, mhc_post.hash, mhc_post.small_vlm);
        p.tensors.push_back(::ge::make_tpc_tensor_2d(va, ::ge::kTpcDtFp32, r0.rows, 1u));
        p.srfs[0] = (p.srfs[0] & ~0x0Fu) | 3u;
        // Mode 3 requires begin[0] == 0 so every TPC sweeps the full hidden dim per token.
        const uint32_t box = std::max(1u, (r0.rows + banz::kG2DefaultTpcCores - 1u) / banz::kG2DefaultTpcCores);
        chain::put_grid(p, {1u, r0.rows, 1u, 1u, 1u}, {1u, box, 1u, 1u, 1u});
        s.built.run_instead(rp, kRoleFusedMsPost, fused_entry(0x4D4843504F535433ULL, rp, std::move(p)));
        s.built.post_ms_va_by_dispatch[rp.dispatch_idx] = va;
        ++s.n.ms_fused;
        return va;
    }

    // The mean squares of a stage whose mixing op is a matrix job, taken into the scatter before when that can be.
    void fuse_stage_ms(Planning& s, Stage& g) const {
        if (!s.want.fuse_ms_post || !g.mme) return;
        ++s.n.ms_cand;
        ResolvedOpArgs a{};
        auto&          t_ms   = g.sink.tensors[1];
        const uint64_t own_va = g.arena_ms_va;
        if (!resolve_op_args(s.ops[g.i], s.bufs.tpc_params_cb, a) || !a.write_ms || a.x_va != tensor_va(g.norm.tensors[0]) ||
            a.ms_va != own_va) {
            return;
        }
        const uint64_t va = fuse_ms_post(s, g.i, a, g.on_scratch ? 0ULL : own_va, /*may_move=*/true);
        if (va == 0ULL) return;
        g.ms_fused = true;
        if (va != scratch_ms_va) return;
        set_tensor_va(t_ms, va);
        s.last_ms_reader = g.i + 2u;
        ++s.n.ms_scratch;
    }

    // The stage's three ops: the mixing op, the Sinkhorn inside the norm, the norm with the Sinkhorn.
    void take_stage(Planning& s, Stage& g) const {
        const Rec &r0 = s.ops[g.i], &r1 = s.ops[g.i + 1u], &r2 = s.ops[g.i + 2u];
        ::ge::TpcLaunchParams p = std::move(g.norm);
        chain::put_kernel(p, hc_norm.va, hc_norm.hash, hc_norm.small_vlm);
        const bool fp8 = g.fp8_norm || (p.srfs[1] & 8u) != 0u;
        // 5 mixes_t [R, 24], 6 ms [R], 7 scale [3], 8 base [24], 9 pre_out [R, 4], 10 post_out [R, 4], 11 comb_out [R, 16]
        p.tensors.insert(p.tensors.end(), g.sink.tensors.begin(), g.sink.tensors.begin() + 7);
        p.srfs[1] |= kHcNormFlagFusedSinkhorn;
        // 2 rms_eps, 3 hc_pre_eps, 4 hc_sinkhorn_eps, 5 post_mult, 6 sinkhorn_iters
        p.srfs.insert(p.srfs.end(), g.sink.srfs.begin(), g.sink.srfs.begin() + 5);
        const bool overlap = g.in_chain && !g.ms_fused && s.want.overlap;
        s.built.run_instead(r2, overlap ? kRoleFusedNormOverlap : kRoleFusedNormSerial,
                            fused_entry(0x48434E53494E4B31ULL, r2, std::move(p)));
        if (g.in_chain) {
            s.built.set_role(r0, g.ms_fused ? kRoleExpandMmeOnly : overlap ? kRoleExpandOverlap : kRoleExpandSerial, g.on_scratch);
        } else if (g.mme) {
            s.built.set_role(r0, g.ms_fused ? kRoleReplaceMmeOnly : kRoleReplaceOnly, g.on_scratch);
        } else if (g.on_scratch) {
            s.built.run_instead(r0, kRoleTpcMixRedirect,
                                fused_entry(0x48434D5852445231ULL, r0, std::move(g.mix_tpc)));
        }
        s.built.set_role(r1, kRoleFusedSinkhorn);
        ++s.n.fused;
        s.n.overlap += overlap ? 1u : 0u;
        s.n.fp8 += fp8 ? 1u : 0u;
        s.n.redir += g.on_scratch ? 1u : 0u;
    }

    // The Sinkhorn into the norm. False: the stage keeps its three ops.
    bool fuse_stage(Planning& s, Stage& g) const {
        if (!s.want.fuse_sinkhorn || g.i + 2u >= s.ops.size()) return false;
        const Rec &r0 = s.ops[g.i], &r1 = s.ops[g.i + 1u], &r2 = s.ops[g.i + 2u];
        if (r1.op_kind != StepOpKind::TPC || r2.op_kind != StepOpKind::TPC || r1.layer_idx != r0.layer_idx ||
            r2.layer_idx != r0.layer_idx || r1.rows != r0.rows || r2.rows != r0.rows || r0.rows == 0u ||
            !stages.sinkhorn_of(r0.op_name, r1.op_name) || !stages.norm_of(r1.op_name, r2.op_name) ||
            s.claimed(r1) || s.blocked(r2)) {
            return false;
        }
        ++s.n.stages;
        if (!bind_stage(s, g) || !stage_fits(g, r0.rows) || !stage_bound(g, r0.rows)) return false;
        g.arena_ms_va      = tensor_va(g.sink.tensors[1]);
        const Places where = stage_places(g, r0.rows);
        if (where == Places::kBlocked || (where == Places::kMixesInTheWay && !move_to_scratch(s, g))) {
            ++s.n.va_blocked;
            return false;
        }
        if (g.on_scratch) s.last_ms_reader = g.i + 2u;
        fuse_stage_ms(s, g);
        take_stage(s, g);
        return true;
    }

    // A stage that keeps its Sinkhorn: the matrix job with the mean squares beside it, behind it or in the scatter.
    void plan_plain(Planning& s, const Stage& g) const {
        const Rec&     r0 = s.ops[g.i];
        ResolvedOpArgs a{};
        bool           ms_fused = false;
        if (s.want.fuse_ms_post) {
            ++s.n.ms_cand;
            ms_fused = resolve_op_args(r0, s.bufs.tpc_params_cb, a) && a.write_ms &&
                       fuse_ms_post(s, g.i, a, a.ms_va, /*may_move=*/false) != 0ULL;
        }
        if (!g.in_chain) return s.built.set_role(r0, ms_fused ? kRoleReplaceMmeOnly : kRoleReplaceOnly);
        if (ms_fused) return s.built.set_role(r0, kRoleExpandMmeOnly);
        const Rec* r1      = g.i + 1u < s.ops.size() ? &s.ops[g.i + 1u] : nullptr;
        const bool overlap = s.want.overlap && sinkhorn.loaded() && r1 != nullptr && r1->op_kind == StepOpKind::TPC &&
                             r1->layer_idx == r0.layer_idx && r1->rows == r0.rows &&
                             stages.sinkhorn_of(r0.op_name, r1->op_name) && !s.claimed(*r1);
        if (overlap) s.built.set_role(*r1, kRoleOverlapSinkhorn);
        s.built.set_role(r0, overlap ? kRoleExpandOverlap : kRoleExpandSerial);
    }

    void fill_plan(Planning& s) const {
        for (size_t i = 0u; i < s.ops.size(); ++i) {
            const Rec& r0 = s.ops[i];
            if (r0.op_kind != StepOpKind::TPC || !form.is_mix_op(r0.op_name)) continue;
            Stage g{};
            g.i        = i;
            g.mme      = should_replace(r0, s.want.min_rows);
            g.in_chain = g.mme && s.want.in_chain && r0.rows >= s.want.inline_min_rows && !s.expanded(r0);
            if (!fuse_stage(s, g) && g.mme) plan_plain(s, g);
        }
    }

    template <class Driver>
    void plan_late(Planning& s, const Driver& d) {
        const SlotOf slot_of = [&d](const std::string& name) { return d.registry().find(name); };
        const size_t late = plan_late_mix(
            slot_of, s.bufs.tpc_params_cb, s.ops, [&](const Rec& r) { return s.expanded(r); },
            [&](size_t first, size_t last, uint64_t va, uint64_t bytes) { return s.untouched(first, last, va, bytes); }, s.built);
        if (init_rank == 0u && late_logged_plans.insert(d.rows()).second) {
            std::fprintf(stderr, "[INFO] core late mix: on %zu of %zu stages (norm beside the mix, Sinkhorn "
                         "behind the next matrix job, rows=%u)\n", late, s.n.stages, d.rows());
        }
    }

    // True the first time for a row count (one for all from 63 on).
    static bool first_for(uint64_t& mask, uint32_t rows) noexcept {
        const uint64_t bit = 1ULL << std::min<uint32_t>(rows, 63u);
        return (mask & bit) == 0ULL ? (mask |= bit, true) : false;
    }

    void log_plan(const Planning& s, uint32_t rows) {
        const Counts& n = s.n;
        if (init_rank != 0u) return;
        if (s.want.fuse_sinkhorn && n.stages > 0u && first_for(fuse_logged_rows_mask, rows)) {
            std::fprintf(stderr,
                         "[INFO] %s fuse_sinkhorn: active on %zu/%zu stages "
                         "(-%zu Sinkhorn launches & barriers/step, overlap=%zu, fp8=%zu, "
                         "redir=%zu, va_blocked=%zu, rows=%u)\n",
                         stages.log_name, n.fused, n.stages, n.fused, n.overlap, n.fp8, n.redir, n.va_blocked, rows);
        }
        if (s.want.fuse_ms_post && n.ms_cand > 0u && first_for(fuse_ms_logged_rows_mask, rows)) {
            std::fprintf(stderr,
                         "[INFO] %s fuse_ms_post: active on %zu/%zu stages "
                         "(-%zu mhc_ms_bf16 launches, scratch_ms=%zu, rows=%u)\n",
                         stages.log_name, n.ms_fused, n.ms_cand, n.ms_fused, n.ms_scratch, rows);
        }
    }

    // Hangs the plan into the step's hooks: inside the chain (`expand`, preferred in chained steps) or alone (`replace`,
    // with no chain sync or a profile run), before or behind parts hung earlier. The plan is made once for a driver, arena,
    // binding, kernels and row thresholds and kept. `wants()`: std::optional<Wants>, empty when this graph has no stages.
    template <class Driver, class Asks>
    void hang_stages(::ge::DirectScalCard& dev, const Driver& d, uint64_t arena, LiveStepBuffers& bufs,
                     StepOpHooks& saved_hooks, bool& wrapped_hooks, const Asks& wants) {
        const bool late_turns = chain::g_late_mix_turns.live();
        if (late_turns) ab::set_form(bufs.step_form, ab::kFormLateMix, false);
        if (!ready || !kernels_ready || !dev.is_open() || !bufs.tpc_params_cb) return;
        const std::optional<Wants> want = wants();
        if (!want.has_value() || (d.rows() < want->min_rows && !want->fuse_sinkhorn)) return;
        save_hooks_once(bufs.op_hooks, saved_hooks, wrapped_hooks);
        if (late_turns) ab::set_form(bufs.step_form, ab::kFormLateMix, want->late);
        if (!late_ledger.idle()) std::fprintf(stderr, "[ERROR] core late mix: the step before left a Sinkhorn unrun\n");
        late_ledger.reset();
        const uint64_t plan_key = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&d)) ^ arena;
        install_plan_hooks(dev, bufs.op_hooks, plan_key, &plan_of(dev, d, arena, bufs, plan_key, *want), &bufs.tpc_params_cb);
    }

    template <class Driver>
    const MixPlan& plan_of(const ::ge::DirectScalCard& dev, const Driver& d, uint64_t arena, const LiveStepBuffers& bufs,
                           uint64_t plan_key, const Wants& want) {
        MixPlan& plan = overlap_plans[key_of(d, bufs, plan_key, want)];
        if (!plan.role_by_dispatch.empty() && plan.epoch == dev.kernel_epoch()) return plan;
        MixPlan built{};
        built.epoch = dev.kernel_epoch();
        built.size_for(d.trace().ops);
        Planning s{bufs, d.trace().ops, d.activation_plan(), arena, d.step_op_range_begin(), want, built};
        fill_plan(s);
        if (want.late) plan_late(s, d);
        log_plan(s, d.rows());
        return plan = std::move(built);
    }

    template <class Driver>
    OverlapPlanKey key_of(const Driver& d, const LiveStepBuffers& bufs, uint64_t plan_key, const Wants& w) const {
        const auto& h     = bufs.op_hooks;
        uint16_t    flags = 0u, bit = 1u;
        for (bool on : {w.in_chain, w.overlap, w.fuse_sinkhorn, bool(h.expand_pred), bool(h.replace_pred), bool(h.skip),
                        bool(h.sync_after), bool(h.async_after), w.fuse_ms_post, w.late, bool(h.lead_pred)}) {
            flags = static_cast<uint16_t>(flags | (on ? bit : 0u));
            bit   = static_cast<uint16_t>(bit << 1u);
        }
        return {plan_key, bufs.tpc_bind_key, w.fuse_sinkhorn ? hc_norm.va : 0ULL, w.fuse_ms_post ? mhc_post.va : 0ULL, d.trace().ops.size(), d.rows(),
                w.min_rows, w.inline_min_rows, flags, d.step_op_range_begin()};
    }

    void clear_weights_and_chains(::ge::DirectScalCard& dev) noexcept {
        StreamMixMme::clear_weights_and_chains(dev);
        fuse_logged_rows_mask    = 0ULL;
        fuse_ms_logged_rows_mask = 0ULL;
        overlap_plans.clear();
    }

    void clear(::ge::DirectScalCard& dev) noexcept {
        clear_weights_and_chains(dev);
        StreamMixMme::clear(dev);
        hc_norm      = CardKernel{};
        hc_mixes_tpc = CardKernel{};
        mhc_post     = CardKernel{};
    }
};

}  // namespace banz::core::residual
