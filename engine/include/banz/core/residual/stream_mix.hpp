// SPDX-License-Identifier: Apache-2.0
#pragma once
// The mixing product of a model with several residual streams (hyper connections) as a BF16 matrix job, any model:
// fn [mixes, width] x stream rows [rows, width]^T -> mixes [rows, mixes] FP32, with the rows' mean squares beside it.
// It stands where the graph has its FP32 mixing op: [mixing op] [Sinkhorn on the mixes] [norm of the collapsed row]
// [scatter back]. A plan by dispatch index (MixPlan) says what each of these ops runs; the model's planner fills it,
// with its own kernels' launches where two ops become one. The Sinkhorn may also run late, behind the next matrix job
// (core/chain/late_side.hpp). Kernel names, op names and weight keys come from the model (StreamMixForm). No switch.
#include "banz/core/chain/kernel_text.hpp"
#include "banz/core/chain/late_side.hpp"
#include "banz/core/chain/launch_fields.hpp"
#include "banz/core/chain/op_chains.hpp"
#include "banz/core/chain/part_kernel.hpp"
#include "banz/core/chain/part_ops.hpp"
#include "banz/core/mme_template_find.hpp"
#include "banz/core/scalar.hpp"
#include "banz/direct_roce_nic.hpp"
#include "banz/native_mme_desc.hpp"
#include "banz/step_executor.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace banz::core::residual {

using TpcParamsCb = std::function<bool(const OpDispatchRecord&, ::ge::TpcLaunchParams&, std::string*)>;
using SlotOf      = std::function<const ::ge::TpcKernelSlot*(const std::string&)>;  // a loaded kernel by name

inline constexpr uint32_t kMixMaxRows = 4096u;  // rows the scratch holds

// Mean square of each row: BF16 x [width, rows] -> FP32 [rows].
inline ::ge::TpcLaunchParams make_mean_square_launch(const CardKernel& kernel, uint64_t x_va, uint64_t ms_va,
                                                     uint32_t width, uint32_t rows) {
    ::ge::TpcLaunchParams p{};
    chain::put_kernel(p, kernel.va, kernel.hash, kernel.small_vlm);
    if (rows >= 2u) {
        const uint32_t box = std::max(1u, (rows + banz::kG2DefaultTpcCores - 1u) / banz::kG2DefaultTpcCores);
        chain::put_grid(p, {rows, 1u, 2u}, {box, 1u, 2u});
    } else {
        chain::put_grid(p, {1u, 1u, 1u}, {1u, 1u, 1u});
    }
    p.tensors = {::ge::make_tpc_tensor_2d(x_va, ::ge::kTpcDtBf16, width, rows),
                 ::ge::make_tpc_tensor_2d(ms_va, ::ge::kTpcDtFp32, rows, 1u)};
    return p;
}

// BF16 fn [mixes, width] x [rows, width]^T -> FP32 [mixes, rows].
inline std::optional<::ge::MmeDescriptorTemplate> compile_stream_mix_template(uint32_t mixes, uint32_t width,
                                                                              uint32_t rows,
                                                                              std::string* err = nullptr) {
    const auto refuse = [&](const std::string& why) {
        if (err != nullptr) *err = "hc_mixes_mme: " + why;
        return std::nullopt;
    };
    if (mixes == 0u || width == 0u || rows == 0u) return refuse("zero GEMM dimension");
    if ((width % 64u) != 0u || (mixes % 2u) != 0u) {
        return refuse("unsupported alignment (need width % 64 == 0 and mixes % 2 == 0, got mixes=" +
                      std::to_string(mixes) + ", width=" + std::to_string(width) + ")");
    }
    constexpr uint64_t kMaxI32 = static_cast<uint64_t>(std::numeric_limits<int32_t>::max());
    if (uint64_t(rows) * uint64_t(width) > kMaxI32 || uint64_t(mixes) * uint64_t(width) > kMaxI32 ||
        uint64_t(mixes) * uint64_t(rows) > kMaxI32) {
        return refuse("tensor exceeds 32-bit Gaudi 2 MME coordinate range");
    }
    std::string why;
    auto tmpl = mme::build_template(mme::bf16_shape(mixes, width, rows, ::ge::MmeDType::FP32), {}, &why);
    return tmpl.has_value() ? std::move(tmpl) : refuse("MME template: " + why);
}

// What a planned op runs. Expand: inside the step's chain; replace: alone, outside of it.
inline constexpr uint8_t kRoleNone             = 0u;
inline constexpr uint8_t kRoleExpandSerial     = 1u;   // matrix job, then the mean squares
inline constexpr uint8_t kRoleExpandOverlap    = 2u;   // both at once
inline constexpr uint8_t kRoleOverlapSinkhorn  = 3u;   // the Sinkhorn behind both
inline constexpr uint8_t kRoleReplaceOnly      = 4u;
inline constexpr uint8_t kRoleFusedSinkhorn    = 5u;   // runs nothing: the norm does it
inline constexpr uint8_t kRoleFusedNormOverlap = 6u;   // the norm with the Sinkhorn in it
inline constexpr uint8_t kRoleFusedNormSerial  = 7u;
inline constexpr uint8_t kRoleTpcMixRedirect   = 8u;   // the TPC mixing kernel onto the scratch
inline constexpr uint8_t kRoleExpandMmeOnly    = 9u;   // the matrix job alone: the scatter before made the mean squares
inline constexpr uint8_t kRoleReplaceMmeOnly   = 10u;
inline constexpr uint8_t kRoleFusedMsPost      = 11u;  // the scatter that makes them
inline constexpr uint8_t kRoleLateNorm         = 16u;  // the norm beside the matrix job, no Sinkhorn in it
inline constexpr uint8_t kRoleLateHost         = 17u;  // the op the late Sinkhorn goes out with

inline constexpr bool runs_mix(uint8_t role) noexcept {
    return role == kRoleExpandSerial || role == kRoleExpandOverlap || role == kRoleExpandMmeOnly;
}

inline constexpr bool runs_in_chain(uint8_t role) noexcept {
    return role != kRoleNone && role != kRoleReplaceOnly && role != kRoleReplaceMmeOnly;
}

// A launch built by the planner, with its signature.
struct FusedOpEntry {
    uint64_t              sig = 0ULL;
    ::ge::TpcLaunchParams tpc{};
};

inline FusedOpEntry fused_entry(uint64_t tag, const OpDispatchRecord& rec, ::ge::TpcLaunchParams tpc) {
    FusedOpEntry e;
    e.sig = part_ops::hash_tpc_launch(tag ^ uint64_t(rec.dispatch_idx), tpc, part_ops::mix_sizes_3d);
    e.tpc = std::move(tpc);
    return e;
}

// A late Sinkhorn: its launch, the stage that owes it and, when nobody upstream expands the host op, that op's own.
struct LateHost {
    FusedOpEntry side;
    FusedOpEntry own;
    bool         own_op = false;
    uint32_t     stage  = 0u;  // dispatch index of the stage's norm
    uint32_t     rows   = 0u;
};

struct MixPlan {
    uint64_t                               epoch = 0ULL;
    std::vector<uint8_t>                   role_by_dispatch;
    std::vector<uint8_t>                   use_scratch_by_dispatch;
    std::vector<int32_t>                   fused_idx_by_dispatch;
    std::vector<uint64_t>                  post_ms_va_by_dispatch;
    std::vector<FusedOpEntry>              fused_entries;
    std::unordered_map<uint32_t, LateHost> late_hosts;  // by the host op's dispatch index

    void size_for(const std::vector<OpDispatchRecord>& ops) {
        size_t n = 0u;
        for (const OpDispatchRecord& op : ops) n = std::max(n, size_t(op.dispatch_idx) + 1u);
        role_by_dispatch.assign(n, kRoleNone);
        use_scratch_by_dispatch.assign(n, 0u);
        fused_idx_by_dispatch.assign(n, -1);
        post_ms_va_by_dispatch.assign(n, 0ULL);
    }

    void set_role(const OpDispatchRecord& rec, uint8_t role, bool on_scratch = false) {
        role_by_dispatch[rec.dispatch_idx]        = role;
        use_scratch_by_dispatch[rec.dispatch_idx] = on_scratch ? 1u : 0u;
    }

    // `rec` runs `entry` instead of its own launch.
    void run_instead(const OpDispatchRecord& rec, uint8_t role, FusedOpEntry entry) {
        role_by_dispatch[rec.dispatch_idx]      = role;
        fused_idx_by_dispatch[rec.dispatch_idx] = static_cast<int32_t>(fused_entries.size());
        fused_entries.push_back(std::move(entry));
    }

    uint8_t role_for(const OpDispatchRecord& rec) const noexcept {
        return rec.dispatch_idx < role_by_dispatch.size() ? role_by_dispatch[rec.dispatch_idx] : kRoleNone;
    }

    bool use_scratch_for(const OpDispatchRecord& rec) const noexcept {
        return rec.dispatch_idx < use_scratch_by_dispatch.size() && use_scratch_by_dispatch[rec.dispatch_idx] != 0u;
    }

    const FusedOpEntry* fused_entry_for(const OpDispatchRecord& rec) const noexcept {
        if (rec.dispatch_idx >= fused_idx_by_dispatch.size()) return nullptr;
        const int32_t idx = fused_idx_by_dispatch[rec.dispatch_idx];
        return idx >= 0 && size_t(idx) < fused_entries.size() ? &fused_entries[size_t(idx)] : nullptr;
    }

    uint64_t post_ms_va_for(uint32_t dispatch_idx) const noexcept {
        return dispatch_idx < post_ms_va_by_dispatch.size() ? post_ms_va_by_dispatch[dispatch_idx] : 0ULL;
    }
};

struct StreamMixForm {
    KernelFile  mean_square;    // BF16 rows -> FP32 mean squares
    const char* sinkhorn = "";  // the standalone Sinkhorn's kernel in the registry
    bool (*is_mix_op)(std::string_view op)                              = nullptr;
    std::string (*weight_key)(int32_t layer, std::string_view op_name) = nullptr;  // empty: no such weight
};

// One stored FP32 matrix [mixes, width] on the card.
struct MixSource {
    std::string key;
    uint64_t    f32_va = 0ULL;
};

struct StreamMixMme {
    struct WeightEntry {
        std::string param_key;
        uint64_t    src_f32_va     = 0ULL;
        uint64_t    weight_bf16_va = 0ULL;
        uint32_t    mixes          = 0u;
        uint32_t    width          = 0u;
    };

    struct ResolvedOpArgs {
        const WeightEntry* entry    = nullptr;
        uint64_t           x_va     = 0ULL;
        uint64_t           mixes_va = 0ULL;
        uint64_t           ms_va    = 0ULL;
        uint32_t           mixes    = 0u;
        uint32_t           width    = 0u;
        uint32_t           rows     = 0u;
        bool               write_ms = true;
    };

    struct MmeKey {
        uint32_t mixes = 0u;
        uint32_t width = 0u;
        uint32_t rows  = 0u;

        bool operator==(const MmeKey&) const noexcept = default;
    };

    struct OpChainKey {
        uint64_t    plan_key  = 0ULL;
        int32_t     layer_idx = -1;
        uint32_t    rows      = 0u;
        uint8_t     flags     = 0u;
        std::string op_name;

        bool operator==(const OpChainKey&) const noexcept = default;
    };

    struct KeyHash {
        size_t operator()(const MmeKey& k) const noexcept {
            using part_ops::mix_u64;
            return static_cast<size_t>(mix_u64(mix_u64(mix_u64(part_ops::kSigSeed, k.mixes), k.width), k.rows));
        }
        size_t operator()(const OpChainKey& k) const noexcept {
            using part_ops::mix_u64;
            uint64_t h = mix_u64(mix_u64(part_ops::kSigSeed, k.plan_key), static_cast<uint32_t>(k.layer_idx));
            h          = mix_u64(h, (uint64_t(k.rows) << 8u) | uint64_t(k.flags));
            for (char c : k.op_name) h = mix_u64(h, static_cast<uint8_t>(c));
            return static_cast<size_t>(h);
        }
    };

    StreamMixForm form;

    KernelText ms_kernel{};
    bool       ms_borrowed = false;
    CardKernel ms;
    CardKernel sinkhorn;
    bool       kernels_tried = false;
    bool       kernels_ready = false;

    // One slab: the BF16 matrices, then the scratch for mixes and mean squares that find no place in the arena.
    ::ge::HbmAlloc weight_alloc{};
    uint64_t       weight_alloc_bytes  = 0ULL;
    uint64_t       src_f32_bytes       = 0ULL;
    uint64_t       scratch_mixes_va    = 0ULL;
    uint64_t       scratch_mixes_bytes = 0ULL;
    uint64_t       scratch_ms_va       = 0ULL;
    uint64_t       scratch_ms_bytes    = 0ULL;
    uint32_t       model_mixes         = 0u;
    uint32_t       model_width         = 0u;
    size_t         num_weights         = 0u;

    uint64_t epoch     = 0ULL;
    uint32_t init_rank = 0u;
    bool     ready     = false;

    std::unordered_map<std::string, WeightEntry>                    by_key;
    std::unordered_map<uint64_t, std::string>                       key_by_src_va;
    std::unordered_map<MmeKey, ::ge::MmeDescriptorTemplate, KeyHash> mme_templates;
    std::unordered_map<OpChainKey, ::ge::PreparedChain, KeyHash>    op_chains;

    const MixPlan*               last_installed_plan = nullptr;
    chain::LateLedger            late_ledger;       // the late Sinkhorn the running step still owes
    std::unordered_set<uint32_t> late_logged_runs;  // row widths whose first emitted stage is logged

    explicit StreamMixMme(const StreamMixForm& f) : form(f) {}

    // Where the scatter `dispatch_idx` of the step's plan writes its mean squares, 0: it makes none. A part that
    // takes the scatter over must keep them.
    uint64_t ms_out_va_for_post_op(uint32_t dispatch_idx) const noexcept {
        return last_installed_plan != nullptr ? last_installed_plan->post_ms_va_for(dispatch_idx) : 0ULL;
    }

    static uint64_t tensor_va(const ::ge::BlockTpcTensor& t) noexcept { return part_ops::block_va(t); }
    static void     set_tensor_va(::ge::BlockTpcTensor& t, uint64_t va) noexcept { part_ops::set_block_va(t, va); }
    static void     mix_sig(uint64_t& h, uint64_t v) noexcept { h = part_ops::mix_u64(h, v); }

    const WeightEntry* find_by_key(const std::string& param_key) const noexcept {
        const auto it = param_key.empty() ? by_key.end() : by_key.find(param_key);
        return it == by_key.end() ? nullptr : &it->second;
    }

    const WeightEntry* find(int32_t layer_idx, std::string_view op_name, uint64_t src_f32_va = 0ULL) const {
        if (layer_idx >= 0) {
            if (const WeightEntry* e = find_by_key(form.weight_key(layer_idx, op_name))) return e;
        }
        const auto it = src_f32_va != 0ULL ? key_by_src_va.find(src_f32_va) : key_by_src_va.end();
        return it == key_by_src_va.end() ? nullptr : find_by_key(it->second);
    }

    bool should_replace(const OpDispatchRecord& rec, uint32_t min_rows) const {
        return ready && kernels_ready && rec.op_kind == StepOpKind::TPC && rec.layer_idx >= 0 && rec.rows >= min_rows &&
               form.is_mix_op(rec.op_name) && find(rec.layer_idx, rec.op_name) != nullptr;
    }

    template <class Registry>
    bool ensure_kernels(::ge::DirectScalCard& dev, const Registry& registry, const std::string& elfs_dir,
                        std::string* err = nullptr) {
        sinkhorn = card_kernel(registry, form.sinkhorn);
        if (kernels_ready) return true;
        if (kernels_tried) return false;
        kernels_tried = true;
        kernels_ready = borrow_or_load_kernel(
            registry, dev, {form.mean_square.name, form.mean_square.file, elfs_dir, SlotRule::kOnCard},
            PartKernel<KernelText>{ms_kernel, ms_borrowed, {ms.va, ms.hash, ms.small_vlm}}, "hc_mixes_mme: ", err);
        return kernels_ready;
    }

    // Turns the FP32 matrices into BF16 on the card; sources on one address share the copy. Without a source the part
    // is ready and replaces nothing. False: nothing is held.
    bool init_weights(::ge::DirectScalCard& dev, const std::vector<MixSource>& sources, uint32_t mixes, uint32_t width,
                      uint32_t rank, std::string* err) {
        const uint64_t values = uint64_t(mixes) * uint64_t(width);
        const uint64_t stride = scalar::align_up_256(values * sizeof(uint16_t));
        std::unordered_map<uint64_t, uint64_t> off_by_va;
        std::vector<uint64_t>                  vas;
        for (const MixSource& s : sources) {
            if (off_by_va.emplace(s.f32_va, vas.size() * stride).second) vas.push_back(s.f32_va);
        }
        if (!sources.empty()) {
            if (!alloc_slab(dev, vas.size() * stride, mixes, err) || !convert(dev, vas, off_by_va, values, err)) {
                clear_weights_and_chains(dev);
                return false;
            }
            for (const MixSource& s : sources) {
                if (!by_key.emplace(s.key, WeightEntry{s.key, s.f32_va, weight_alloc.dev_va + off_by_va.at(s.f32_va), mixes, width}).second) continue;
                key_by_src_va.emplace(s.f32_va, s.key);
            }
            src_f32_bytes = uint64_t(vas.size()) * values * sizeof(float);
            num_weights   = vas.size();
            init_rank     = rank;
        }
        model_mixes = mixes;
        model_width = width;
        epoch       = dev.kernel_epoch();
        ready       = true;
        return true;
    }

    const ::ge::MmeDescriptorTemplate* get_or_compile_template(uint32_t mixes, uint32_t width, uint32_t rows,
                                                               std::string* err = nullptr) {
        const MmeKey mk{mixes, width, rows};
        if (const auto it = mme_templates.find(mk); it != mme_templates.end()) return &it->second;
        auto tmpl = compile_stream_mix_template(mixes, width, rows, err);
        return tmpl.has_value() ? &mme_templates.emplace(mk, std::move(*tmpl)).first->second : nullptr;
    }

    bool precompile_bucket(uint32_t rows, std::string* err = nullptr) {
        if (!ready || model_mixes == 0u || model_width == 0u) {
            return refuse(err, "precompile_bucket called before init");
        }
        return get_or_compile_template(model_mixes, model_width, rows, err) != nullptr;
    }

    // Addresses and sizes of a mixing op, read from its bound FP32 launch (x, fn, mixes, mean squares).
    bool resolve_op_args(const OpDispatchRecord& rec, const TpcParamsCb& tpc_params_cb, ResolvedOpArgs& out,
                         std::string* err = nullptr) const {
        if (!ready || !kernels_ready) return refuse(err, "cache not initialized");
        if (!tpc_params_cb) return refuse(err, "missing tpc_params_cb");
        ::ge::TpcLaunchParams orig{};
        orig.kernel_text_hbm_va = ms.loaded() ? ms.va : 1ULL;
        if (!tpc_params_cb(rec, orig, err)) return false;
        const auto& t = orig.tensors;
        if (t.size() < 4u) {
            return refuse(err, "expected 4 tensors on " + rec.op_name + ", got " + std::to_string(t.size()));
        }
        if (part_ops::block_dtype(t[0]) != ::ge::kTpcDtBf16 || part_ops::block_dtype(t[1]) != ::ge::kTpcDtFp32 ||
            part_ops::block_dtype(t[2]) != ::ge::kTpcDtFp32 || part_ops::block_dtype(t[3]) != ::ge::kTpcDtFp32) {
            return refuse(err, "unexpected tensor dtypes on " + rec.op_name);
        }
        const uint32_t width = t[0].dim_0_size, rows = t[0].dim_1_size, mixes = t[1].dim_1_size;
        if (width == 0u || rows == 0u || mixes == 0u || t[1].dim_0_size != width || t[2].dim_0_size != rows ||
            t[2].dim_1_size != mixes || t[3].dim_0_size != rows) {
            return refuse(err, "tensor shape mismatch on " + rec.op_name);
        }
        const bool write_ms = orig.srfs.empty() || (orig.srfs[0] & 1u) != 0u;
        out = {nullptr, tensor_va(t[0]), tensor_va(t[2]), tensor_va(t[3]), mixes, width, rows, write_ms};
        if (out.x_va == 0ULL || tensor_va(t[1]) == 0ULL || out.mixes_va == 0ULL || (write_ms && out.ms_va == 0ULL)) {
            return refuse(err, "zero tensor VA on " + rec.op_name);
        }
        out.entry = find(rec.layer_idx, rec.op_name, tensor_va(t[1]));
        if (out.entry == nullptr) {
            return refuse(err, "missing BF16 weight entry for L" + std::to_string(rec.layer_idx) + "." + rec.op_name);
        }
        if (out.entry->width == width && out.entry->mixes == mixes) return true;
        return refuse(err, "weight shape [" + std::to_string(out.entry->mixes) + "," + std::to_string(out.entry->width) +
                               "] disagrees with op [" + std::to_string(mixes) + "," + std::to_string(width) + "]");
    }

    // The mixing op into the chain being built. `overlap_ms`: the mean squares start with the matrix job (the next op
    // must wait for both groups); `omit_ms`: the op before made them.
    bool expand_op_into_chain(const OpDispatchRecord& rec, const TpcParamsCb& tpc_params_cb, uint8_t prev_group,
                              std::vector<::ge::MmeDescriptorTemplate>& owned_tmpls,
                              std::vector<::ge::ChainOpSpec>& out_ops, uint64_t& seg_sig, uint8_t& out_last_group,
                              std::string* err = nullptr, bool overlap_ms = false, bool use_scratch_mix = false,
                              bool omit_ms = false) {
        ResolvedOpArgs a{};
        if (!resolve_op_args(rec, tpc_params_cb, a, err) || (use_scratch_mix && !redirect_to_scratch(a, err))) return false;
        const ::ge::MmeDescriptorTemplate* tmpl = get_or_compile_template(a.mixes, a.width, a.rows, err);
        if (tmpl == nullptr) return false;
        owned_tmpls.push_back(*tmpl);  // the executor reserved room: earlier pointers into it stay valid
        const ::ge::ChainBarrierMode wait    = part_ops::wait_for_prev_group(prev_group);
        const bool                   with_ms = a.write_ms && !omit_ms;
        append_mix_ops(a, owned_tmpls.back(), wait, with_ms, overlap_ms, out_ops);
        out_last_group = with_ms ? ::ge::kScalGroupTpc : ::ge::kScalGroupMme;

        mix_sig(seg_sig, 0x48434D49584D4D45ULL);  // "HCMIXMME"
        mix_sig(seg_sig, a.entry->weight_bf16_va);
        mix_sig(seg_sig, a.x_va);
        mix_sig(seg_sig, a.mixes_va);
        mix_sig(seg_sig, with_ms ? a.ms_va : 0ULL);
        mix_sig(seg_sig, (uint64_t(a.mixes) << 32u) | uint64_t(a.width));
        mix_sig(seg_sig, (uint64_t(a.rows) << 8u) | (with_ms ? 1ULL : 0ULL) | (with_ms && overlap_ms ? 2ULL : 0ULL) |
                             (omit_ms ? 4ULL : 0ULL));
        mix_sig(seg_sig, with_ms ? ms.hash : 0ULL);
        mix_sig(seg_sig, (uint64_t(static_cast<uint8_t>(wait)) << 8u) | uint64_t(prev_group));
        return true;
    }

    // The op's own Sinkhorn behind the matrix job and the mean squares that ran at once.
    bool expand_sinkhorn_into_chain(const OpDispatchRecord& rec, const TpcParamsCb& tpc_params_cb, uint8_t prev_group,
                                    std::vector<::ge::ChainOpSpec>& out_ops, uint64_t& seg_sig, uint8_t& out_last_group,
                                    std::string* err = nullptr) const {
        ::ge::TpcLaunchParams tp{};
        if (!sinkhorn_launch(rec, tpc_params_cb, tp, err)) return false;
        const ::ge::ChainBarrierMode wait =
            (prev_group == 0xFFu) ? ::ge::ChainBarrierMode::kNone : ::ge::ChainBarrierMode::kWaitAll;
        mix_sig(seg_sig, 0x484353494E4B414CULL);  // "HCSINKAL"
        mix_sig(seg_sig, tp.kernel_text_hbm_va);
        mix_sig(seg_sig, tp.code_hash);
        mix_sig(seg_sig, tp.small_vlm ? 1ULL : 0ULL);
        for (uint32_t g : tp.grid_size) mix_sig(seg_sig, g);
        for (uint32_t b : tp.box_size) mix_sig(seg_sig, b);
        for (const auto& t : tp.tensors) {
            mix_sig(seg_sig, tensor_va(t));
            mix_sig(seg_sig, t.tensor_config);
            mix_sig(seg_sig, part_ops::pair_u32(t.dim_0_size, t.dim_1_size));
            mix_sig(seg_sig, part_ops::pair_u32(t.dim_2_size, t.dim_1_stride));
        }
        for (uint32_t s : tp.srfs) mix_sig(seg_sig, s);
        mix_sig(seg_sig, (uint64_t(static_cast<uint8_t>(wait)) << 8u) | uint64_t(prev_group));
        out_ops.push_back(part_ops::tpc_op_after(wait, tp));
        out_last_group = ::ge::kScalGroupTpc;
        return true;
    }

    // Outside a chain: the matrix job and the mean squares at once, from the op's kept chain.
    bool run_op(::ge::DirectScalCard& dev, uint64_t plan_key, const OpDispatchRecord& rec,
                const TpcParamsCb& tpc_params_cb, std::string* err = nullptr, bool async_launch = true,
                bool use_scratch_mix = false, bool omit_ms = false) {
        ResolvedOpArgs                     a{};
        const ::ge::MmeDescriptorTemplate* tmpl = nullptr;
        const auto resolve = [&] {
            if (!resolve_op_args(rec, tpc_params_cb, a, err) || (use_scratch_mix && !redirect_to_scratch(a, err))) return false;
            tmpl = get_or_compile_template(a.mixes, a.width, a.rows, err);
            return tmpl != nullptr;
        };
        if (!dev.has_qman_chain_sync()) {
            return resolve() &&
                   dev.launch_mme_sync(*tmpl, a.entry->weight_bf16_va, a.x_va, a.mixes_va, nullptr, err) &&
                   (!a.write_ms || omit_ms ||
                    dev.launch_tpc_sync(make_mean_square_launch(ms, a.x_va, a.ms_va, a.width, a.rows), nullptr, err));
        }
        const uint8_t flags = static_cast<uint8_t>((use_scratch_mix ? 1u : 0u) | (omit_ms ? 2u : 0u));
        return run_kept(dev, {plan_key, rec.layer_idx, rec.rows, flags, rec.op_name}, /*mme_b2b=*/true, async_launch, err,
                        [&](std::vector<::ge::ChainOpSpec>& ops) {
                            if (!resolve()) return false;
                            append_mix_ops(a, *tmpl, ::ge::ChainBarrierMode::kNone, a.write_ms && !omit_ms, true, ops);
                            return true;
                        });
    }

    bool run_sinkhorn_op(::ge::DirectScalCard& dev, uint64_t plan_key, const OpDispatchRecord& rec,
                         const TpcParamsCb& tpc_params_cb, std::string* err = nullptr, bool async_launch = true) {
        ::ge::TpcLaunchParams tp{};
        if (!dev.has_qman_chain_sync()) {
            return sinkhorn_launch(rec, tpc_params_cb, tp, err) && dev.launch_tpc_sync(tp, nullptr, err);
        }
        return run_kept(dev, {plan_key, rec.layer_idx, rec.rows, 0u, rec.op_name}, /*mme_b2b=*/false, async_launch, err,
                        [&](std::vector<::ge::ChainOpSpec>& ops) {
                            if (!sinkhorn_launch(rec, tpc_params_cb, tp, err)) return false;
                            ops.push_back(part_ops::tpc_op_after(::ge::ChainBarrierMode::kNone, tp));
                            return true;
                        });
    }

    static bool expand_fused_tpc_into_chain(const FusedOpEntry& entry, uint8_t prev_group, bool force_wait_all,
                                            std::vector<::ge::ChainOpSpec>& out_ops, uint64_t& seg_sig,
                                            uint8_t& out_last_group) {
        const ::ge::ChainBarrierMode wait = (force_wait_all && prev_group != 0xFFu)
                                                ? ::ge::ChainBarrierMode::kWaitAll
                                                : part_ops::wait_for_prev_group(prev_group);
        out_ops.push_back(part_ops::tpc_op_after(wait, entry.tpc));
        out_last_group = ::ge::kScalGroupTpc;
        seg_sig        = part_ops::mix_entry(seg_sig, entry.sig, wait, prev_group);
        return true;
    }

    // A planned launch outside a chain; `role_tag` keeps its chain apart from the op's others.
    bool run_fused_tpc_op(::ge::DirectScalCard& dev, uint64_t plan_key, const OpDispatchRecord& rec,
                          const FusedOpEntry& entry, uint8_t role_tag, std::string* err = nullptr,
                          bool async_launch = true) {
        if (!dev.has_qman_chain_sync()) return dev.launch_tpc_sync(entry.tpc, nullptr, err);
        return run_kept(dev, {plan_key, rec.layer_idx, rec.rows, role_tag, rec.op_name}, /*mme_b2b=*/false, async_launch,
                        err, [&](std::vector<::ge::ChainOpSpec>& ops) {
                            ops.push_back(part_ops::tpc_op_after(::ge::ChainBarrierMode::kNone, entry.tpc));
                            return true;
                        });
    }

    // ---- late Sinkhorn (core/chain/late_side.hpp) ----

    // The op a stage's late Sinkhorn goes out with: the first matrix op behind the norm when upstream expands it, else
    // the TPC op right behind that matrix op. -1: none within reach, the stage keeps today's form.
    template <typename Claimed>
    static int64_t late_host_pos(const std::vector<OpDispatchRecord>& ops, size_t norm_pos,
                                 const Claimed& expanded_upstream, bool& own_op) {
        constexpr size_t kReach = 4u;
        const auto same = [&](size_t k) {
            return k < ops.size() && ops[k].layer_idx == ops[norm_pos].layer_idx;
        };
        size_t m = norm_pos + 1u;
        while (same(m) && m <= norm_pos + kReach && ops[m].op_kind == StepOpKind::TPC) ++m;
        if (!same(m) || m > norm_pos + kReach || ops[m].op_kind != StepOpKind::MME) return -1;
        own_op = !expanded_upstream(ops[m]);
        if (!own_op) return static_cast<int64_t>(m);
        const bool ok = same(m + 1u) && ops[m + 1u].op_kind == StepOpKind::TPC && !expanded_upstream(ops[m + 1u]);
        return ok ? static_cast<int64_t>(m + 1u) : -1;
    }

    // Launch parameters of an op nobody upstream claims, from the driver's own kernel slot.
    static bool plain_tpc_entry(const SlotOf& slot_of, const TpcParamsCb& cb, const OpDispatchRecord& rec, FusedOpEntry& out) {
        const ::ge::TpcKernelSlot* slot = slot_of(rec.tpc_kernel_name);
        if (slot == nullptr || !slot->loaded || slot->hbm_va == 0ULL) return false;
        ::ge::TpcLaunchParams tp{};
        std::string           err;
        chain::put_kernel(tp, *slot);
        tp.grid_size[0] = rec.tpc_grid_x;
        tp.box_size[0]  = 1u;
        if (!cb(rec, tp, &err)) return false;
        out = fused_entry(0x4C4154454F574E31ULL, rec, std::move(tp));
        return true;
    }

    bool owe_late(uint32_t stage, std::string* err) {
        return late_ledger.open(stage) || refuse(err, "the late Sinkhorn of an earlier stage never ran");
    }

    bool settle_late(uint32_t stage, std::string* err) {
        return late_ledger.settle(stage) || refuse(err, "a late Sinkhorn without its norm");
    }

    // The norm of a late stage: beside the mixing GEMM when that is the chain's last op, else behind what came before.
    bool expand_late_norm(const FusedOpEntry& entry, uint32_t stage, uint8_t prev_group,
                          std::vector<::ge::ChainOpSpec>& out_ops, uint64_t& seg_sig, uint8_t& out_last_group,
                          std::string* err) {
        const size_t lead   = chain::last_matrix_lead(out_ops);
        const bool   beside = lead != chain::kNoLead && lead + 1u == out_ops.size() &&
                            out_ops[lead].mme_addr_c == scratch_mixes_va;
        if (!owe_late(stage, err) ||
            !expand_fused_tpc_into_chain(entry, prev_group, false, out_ops, seg_sig, out_last_group)) {
            return false;
        }
        if (beside) chain::join_lead(out_ops.back(), out_ops[lead]);
        mix_sig(seg_sig, beside ? 0x4C41544542455349ULL : 0x4C41544553455249ULL);
        return true;
    }

    // The late Sinkhorn with its host op. `upstream` appends the host op's own ops when the host is expanded there.
    template <typename Upstream>
    bool expand_late_host(const LateHost& late, uint8_t prev_group, std::vector<::ge::ChainOpSpec>& out_ops,
                          uint64_t& seg_sig, uint8_t& out_last_group, std::string* err, const Upstream& upstream) {
        ::ge::ChainOpSpec side{};
        side.engine_group = ::ge::kScalGroupTpc;
        side.tpc          = late.side.tpc;
        size_t from = out_ops.size(), at = 0u;
        if (!settle_late(late.stage, err)) return false;
        if (!late.own_op) {
            if (!upstream()) return false;
        } else if (const size_t lead = chain::last_matrix_lead(out_ops); lead != chain::kNoLead) {
            from = lead;
        }
        const bool tucked = chain::tuck_behind_matrix(out_ops, from, side, at);
        if (init_rank == 0u && late_logged_runs.insert(late.rows).second) {
            std::fprintf(stderr, "[INFO] core late mix: ran at rows=%u, tucked=%d\n", late.rows, tucked ? 1 : 0);
        }
        if (!tucked) {
            if (!expand_fused_tpc_into_chain(late.side, out_ops.empty() ? uint8_t{0xFFu} : prev_group,
                                             /*force_wait_all=*/true, out_ops, seg_sig, out_last_group)) return false;
            prev_group = ::ge::kScalGroupTpc;
        }
        mix_sig(seg_sig, late.side.sig);
        mix_sig(seg_sig, (tucked ? 0x100000000ULL : 0ULL) | uint64_t(out_ops.size() - at));
        return !late.own_op ||
               expand_fused_tpc_into_chain(late.own, prev_group, false, out_ops, seg_sig, out_last_group);
    }

    // The same pair one launch at a time (`replace_fn`), the Sinkhorn first.
    template <typename Upstream>
    bool run_late_host(::ge::DirectScalCard& dev, uint64_t plan_key, const OpDispatchRecord& rec,
                       const LateHost& late, std::string* err, const Upstream& upstream) {
        if (!settle_late(late.stage, err) || !run_fused_tpc_op(dev, plan_key, rec, late.side, kRoleLateHost, err)) {
            return false;
        }
        return late.own_op ? run_fused_tpc_op(dev, plan_key, rec, late.own, kRoleLateNorm, err) : upstream();
    }

    // Puts the plan into the step's hooks, around whatever is there. Every op with a role is claimed for both ways, so
    // that parts put around this one send it here also when the step runs op by op. `tpc_cb` and the plan must outlive
    // the step.
    void install_plan_hooks(::ge::DirectScalCard& dev, StepOpHooks& hooks, uint64_t plan_key, const MixPlan* plan,
                            const TpcParamsCb* tpc_cb) {
        last_installed_plan = plan;
        auto pred  = std::exchange(hooks.expand_pred, nullptr);
        auto fn    = std::exchange(hooks.expand_fn, nullptr);
        auto rpred = std::exchange(hooks.replace_pred, nullptr);
        auto rfn   = std::exchange(hooks.replace_fn, nullptr);

        hooks.expand_pred = [plan, pred](const OpDispatchRecord& rec) -> bool {
            return runs_in_chain(plan->role_for(rec)) || (pred && pred(rec));
        };
        hooks.expand_fn = [this, plan, tpc_cb, pred = std::move(pred), fn = std::move(fn)](
                              const OpDispatchRecord& rec, uint8_t prev_group,
                              std::vector<::ge::MmeDescriptorTemplate>& owned_tmpls,
                              std::vector<::ge::ChainOpSpec>& out_ops, uint64_t& seg_sig, uint8_t& out_last_group,
                              std::string* e) -> bool {
            const auto upstream = [&]() { return fn && fn(rec, prev_group, owned_tmpls, out_ops, seg_sig, out_last_group, e); };
            if (runs_in_chain(plan->role_for(rec))) {
                return expand_role(*plan, rec, *tpc_cb, prev_group, owned_tmpls, out_ops, seg_sig, out_last_group, e, upstream);
            }
            if (pred && fn && pred(rec)) return upstream();
            return refuse(e, "unexpected op in expand_fn: " + rec.op_name);
        };
        hooks.replace_pred = [plan, rpred](const OpDispatchRecord& rec) -> bool {
            return plan->role_for(rec) != kRoleNone || (rpred && rpred(rec));
        };
        hooks.replace_fn = [this, &dev, plan_key, plan, tpc_cb, rpred = std::move(rpred), rfn = std::move(rfn)](
                               const OpDispatchRecord& rec, std::string* e) -> bool {
            if (plan->role_for(rec) != kRoleNone) {
                return run_role(dev, plan_key, *plan, rec, *tpc_cb, e, [&]() { return rfn && rfn(rec, e); });
            }
            if (rpred && rfn && rpred(rec)) return rfn(rec, e);
            return refuse(e, "unexpected op in replace_fn: " + rec.op_name);
        };
    }

    void clear_op_chains(::ge::DirectScalCard& dev) noexcept { chain::free_chains(op_chains, dev); }

    void clear_weights_and_chains(::ge::DirectScalCard& dev) noexcept {
        clear_op_chains(dev);
        if (dev.is_open() && weight_alloc.valid()) dev.free_hbm(weight_alloc);
        weight_alloc        = ::ge::HbmAlloc{};
        weight_alloc_bytes  = 0ULL;
        src_f32_bytes       = 0ULL;
        scratch_mixes_va    = 0ULL;
        scratch_mixes_bytes = 0ULL;
        scratch_ms_va       = 0ULL;
        scratch_ms_bytes    = 0ULL;
        model_mixes         = 0u;
        model_width         = 0u;
        num_weights         = 0u;
        last_installed_plan = nullptr;
        by_key.clear();
        key_by_src_va.clear();
        mme_templates.clear();
        ready = false;
        epoch = 0ULL;
    }

    void clear(::ge::DirectScalCard& dev) noexcept {
        clear_weights_and_chains(dev);
        if (dev.is_open() && !ms_borrowed && ms_kernel.text_alloc.valid()) dev.free_hbm(ms_kernel.text_alloc);
        ms_kernel     = KernelText{};
        ms_borrowed   = false;
        ms            = CardKernel{};
        sinkhorn      = CardKernel{};
        kernels_tried = false;
        kernels_ready = false;
    }

private:
    static bool refuse(std::string* err, const std::string& why) {
        if (err != nullptr) *err = "hc_mixes_mme: " + why;
        return false;
    }

    bool alloc_slab(::ge::DirectScalCard& dev, uint64_t weight_bytes, uint32_t mixes, std::string* err) {
        const uint64_t mixes_off = scalar::align_up_256(weight_bytes);
        const uint64_t mixes_len = scalar::align_up_256(uint64_t(kMixMaxRows) * uint64_t(mixes) * sizeof(float));
        const uint64_t ms_len    = scalar::align_up_256(uint64_t(kMixMaxRows) * sizeof(float));
        const uint64_t total     = std::max<uint64_t>(mixes_off + mixes_len + ms_len, 4096ULL);
        weight_alloc             = dev.alloc_hbm(total, err);
        if (!weight_alloc.valid()) return false;
        weight_alloc_bytes  = total;
        scratch_mixes_va    = weight_alloc.dev_va + mixes_off;
        scratch_mixes_bytes = mixes_len;
        scratch_ms_va       = scratch_mixes_va + mixes_len;
        scratch_ms_bytes    = ms_len;
        return true;
    }

    bool convert(::ge::DirectScalCard& dev, const std::vector<uint64_t>& vas,
                 const std::unordered_map<uint64_t, uint64_t>& off_by_va, uint64_t values, std::string* err) const {
        std::vector<float>    f32(static_cast<size_t>(values));
        std::vector<uint16_t> bf16(static_cast<size_t>(values));
        for (uint64_t va : vas) {
            if (!copy_host(dev, va, reinterpret_cast<uint8_t*>(f32.data()), values * sizeof(float), true, err)) return false;
            for (size_t i = 0u; i < f32.size(); ++i) bf16[i] = scalar::f32_to_bf16_keep_nan(f32[i]);
            if (!copy_host(dev, weight_alloc.dev_va + off_by_va.at(va), reinterpret_cast<uint8_t*>(bf16.data()),
                           values * sizeof(uint16_t), false, err)) {
                return false;
            }
        }
        return true;
    }

    // Host bytes from (`read`) or to the card at `va`, through the card's host scratch.
    static bool copy_host(::ge::DirectScalCard& dev, uint64_t va, uint8_t* host, uint64_t bytes, bool read, std::string* err) {
        const uint64_t cap     = dev.scratch_bytes();
        void*          buffer  = dev.scratch_host_ptr();
        const uint64_t host_va = dev.scratch_dev_va();
        if (cap == 0ULL || buffer == nullptr || host_va == 0ULL) {
            return refuse(err, std::string("DirectScalCard scratch buffer unavailable for ") + (read ? "D2H" : "H2D"));
        }
        for (uint64_t off = 0ULL; off < bytes; off += cap) {
            const uint64_t n = std::min<uint64_t>(cap, bytes - off);
            if (!read) std::memcpy(buffer, host + off, static_cast<size_t>(n));
            const bool ok = read ? dev.memcpy_d2h(host_va, va + off, n, nullptr, err)
                                 : dev.memcpy_h2d(va + off, host_va, n, nullptr, err);
            if (!ok) return false;
            if (read) std::memcpy(host + off, buffer, static_cast<size_t>(n));
        }
        return true;
    }

    bool redirect_to_scratch(ResolvedOpArgs& a, std::string* err) const {
        const uint64_t need_mix = uint64_t(a.rows) * uint64_t(a.mixes) * sizeof(float);
        const uint64_t need_ms  = uint64_t(a.rows) * sizeof(float);
        if (scratch_mixes_va == 0ULL || scratch_ms_va == 0ULL || need_mix > scratch_mixes_bytes || need_ms > scratch_ms_bytes) {
            return refuse(err, "scratch mixes/ms buffer too small for redirect");
        }
        a.mixes_va = scratch_mixes_va;
        a.ms_va    = scratch_ms_va;
        return true;
    }

    // `beside`: the mean squares start with the matrix job, else behind it.
    void append_mix_ops(const ResolvedOpArgs& a, const ::ge::MmeDescriptorTemplate& tmpl, ::ge::ChainBarrierMode wait,
                        bool with_ms, bool beside, std::vector<::ge::ChainOpSpec>& out) const {
        const uint64_t w_va = a.entry->weight_bf16_va;
        out.push_back(part_ops::signaled_mme_op(tmpl, wait, w_va, a.x_va, a.mixes_va));
        part_ops::stamp_mme_b2b(out.back(), w_va, uint64_t(a.mixes) * uint64_t(a.width) * sizeof(uint16_t), a.x_va,
                                uint64_t(a.rows) * uint64_t(a.width) * sizeof(uint16_t), a.mixes_va,
                                uint64_t(a.mixes) * uint64_t(a.rows) * sizeof(float));
        if (!with_ms) return;
        out.push_back(part_ops::tpc_op_after(beside ? wait : ::ge::ChainBarrierMode::kWaitMme,
                                             make_mean_square_launch(ms, a.x_va, a.ms_va, a.width, a.rows)));
        if (beside) out.back().flags = static_cast<uint8_t>(out.back().flags | ::ge::kChainOpSameGroupAsPrev);
    }

    bool sinkhorn_launch(const OpDispatchRecord& rec, const TpcParamsCb& cb, ::ge::TpcLaunchParams& tp, std::string* err) const {
        if (!sinkhorn.loaded()) return refuse(err, std::string(form.sinkhorn) + " kernel not ready");
        if (!cb) return refuse(err, std::string("missing tpc_params_cb for ") + form.sinkhorn);
        chain::put_kernel(tp, sinkhorn.va, sinkhorn.hash, sinkhorn.small_vlm);
        tp.grid_size[0] = rec.tpc_grid_x;
        tp.box_size[0]  = 1u;
        return cb(rec, tp, err);
    }

    // The kept chain of `key`, else built of `add_ops(ops)`. With the chain pool full the ops run once, nothing kept.
    template <class AddOps>
    bool run_kept(::ge::DirectScalCard& dev, const OpChainKey& key, bool mme_b2b, bool async_launch, std::string* err,
                  const AddOps& add_ops) {
        const ::ge::PreparedChain* ch = chain::kept_chain(op_chains, key, dev);
        if (ch == nullptr) {
            std::vector<::ge::ChainOpSpec> ops;
            bool                           ran_temp = false;
            if (!add_ops(ops)) return false;
            ch = ::banz::core::chain::keep_chain(op_chains, key, dev, ops, chain::op_chain_options(mme_b2b), async_launch,
                                                 ran_temp, err);
            if (ch == nullptr) return ran_temp;
        }
        if (async_launch && dev.has_async_chain()) return dev.launch_chain_async(*ch, err);
        return dev.launch_chain_sync(*ch, nullptr, err, 10000.0);
    }

    template <typename Upstream>
    bool expand_role(const MixPlan& plan, const OpDispatchRecord& rec, const TpcParamsCb& cb, uint8_t prev_group,
                     std::vector<::ge::MmeDescriptorTemplate>& owned_tmpls, std::vector<::ge::ChainOpSpec>& out_ops,
                     uint64_t& seg_sig, uint8_t& out_last_group, std::string* e, const Upstream& upstream) {
        const uint8_t role = plan.role_for(rec);
        if (runs_mix(role)) {
            return expand_op_into_chain(rec, cb, prev_group, owned_tmpls, out_ops, seg_sig, out_last_group, e,
                                        role == kRoleExpandOverlap, plan.use_scratch_for(rec), role == kRoleExpandMmeOnly);
        }
        if (role == kRoleOverlapSinkhorn) {
            return expand_sinkhorn_into_chain(rec, cb, prev_group, out_ops, seg_sig, out_last_group, e);
        }
        if (role == kRoleFusedSinkhorn) {
            out_last_group = prev_group;
            mix_sig(seg_sig, 0x48434653534B4950ULL ^ uint64_t(rec.dispatch_idx));
            return true;
        }
        if (role == kRoleLateHost) {
            return expand_late_host(plan.late_hosts.at(rec.dispatch_idx), prev_group, out_ops, seg_sig, out_last_group, e, upstream);
        }
        const FusedOpEntry* entry = plan.fused_entry_for(rec);
        if (entry == nullptr) return refuse(e, "missing fused entry in expand_fn: " + rec.op_name);
        if (role == kRoleLateNorm) {
            return expand_late_norm(*entry, rec.dispatch_idx, prev_group, out_ops, seg_sig, out_last_group, e);
        }
        return expand_fused_tpc_into_chain(*entry, prev_group, role == kRoleFusedNormOverlap, out_ops, seg_sig, out_last_group);
    }

    template <typename Upstream>
    bool run_role(::ge::DirectScalCard& dev, uint64_t plan_key, const MixPlan& plan, const OpDispatchRecord& rec,
                  const TpcParamsCb& cb, std::string* e, const Upstream& upstream) {
        const uint8_t role = plan.role_for(rec);
        if (runs_mix(role) || role == kRoleReplaceOnly || role == kRoleReplaceMmeOnly) {
            return run_op(dev, plan_key, rec, cb, e, /*async_launch=*/true, plan.use_scratch_for(rec),
                          role == kRoleExpandMmeOnly || role == kRoleReplaceMmeOnly);
        }
        if (role == kRoleOverlapSinkhorn) return run_sinkhorn_op(dev, plan_key, rec, cb, e);
        if (role == kRoleFusedSinkhorn) return true;
        if (role == kRoleLateHost) {
            return run_late_host(dev, plan_key, rec, plan.late_hosts.at(rec.dispatch_idx), e, upstream);
        }
        const FusedOpEntry* entry = plan.fused_entry_for(rec);
        if (entry == nullptr) return refuse(e, "missing fused entry in replace_fn: " + rec.op_name);
        if (role == kRoleLateNorm && !owe_late(rec.dispatch_idx, e)) return false;
        return run_fused_tpc_op(dev, plan_key, rec, *entry, role, e);
    }
};

}  // namespace banz::core::residual
