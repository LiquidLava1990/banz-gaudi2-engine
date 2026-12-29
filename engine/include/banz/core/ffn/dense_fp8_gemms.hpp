// SPDX-License-Identifier: Apache-2.0
#pragma once
// A rank's dense GEMMs run as native FP8 matrix jobs, any model: quant launch, matrix job (whole, in two engine halves
// or grouped), rescale launch, put into a running step's chain (expand_op) or run by itself from a kept chain (run_op).
// The quant and the rescale fall away when the op before or behind does them (DispatchArgs). The model gives kernel
// names, the ops with input scratch of their own and the word of its log lines (DenseFp8Form). Header only, no switch.
#include "banz/core/chain/op_chains.hpp"
#include "banz/core/chain/part_kernel.hpp"
#include "banz/core/chain/part_ops.hpp"
#include "banz/core/ffn/fp8_gemm_weights.hpp"

#include <algorithm>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace banz::core::ffn {

// Scratch that only one op's input uses, so that it lives past the next GEMM's own quant.
struct OwnScratchRule {
    std::string_view op;                         // empty: scales only
    uint32_t         k_without_op = UINT32_MAX;  // widest row to hold room for while no weight of the op is there
};

struct DenseFp8Form {
    ::banz::core::KernelFile        conv;  // stored block scaled FP8 -> FP8 with column scales
    ::banz::core::KernelFile        row;   // BF16 rows -> FP8 and the rescale
    std::span<const OwnScratchRule> own_scratch{};
    const char*                     log_name = "dense_fp8";
};

// FP8 rows and their scales.
struct RowScratch {
    uint64_t a_f8_va      = 0ULL;
    uint64_t row_scale_va = 0ULL;
    uint64_t a_f8_bytes   = 0ULL;
    uint64_t scale_bytes  = 0ULL;

    bool holds(const RowScratch& need) const noexcept {
        return a_f8_bytes >= need.a_f8_bytes && scale_bytes >= need.scale_bytes;
    }
};

// The largest room asked for that was there: a step that asks for no more walks no weight again.
struct ScratchRoom {
    uint32_t rows    = 0u;
    uint32_t k       = 0u;
    size_t   weights = 0u;

    bool covers(uint32_t want_rows, uint32_t want_k, size_t have_weights) const noexcept {
        return want_rows != 0u && want_rows <= rows && want_k != 0u && want_k <= k && have_weights == weights;
    }
};

struct DenseFp8Gemms : DenseFp8Weights {
    struct DualMmeTemplates {
        ::ge::MmeDescriptorTemplate coop{};     // both engines on one job
        ::ge::MmeDescriptorTemplate dual_e0{};  // one half of the columns an engine
        ::ge::MmeDescriptorTemplate dual_e1{};
        bool                        has_dual_split = false;
    };

    struct MmeKey {
        uint32_t m                 = 0u;
        uint32_t k                 = 0u;
        uint32_t n                 = 0u;
        uint32_t batch             = 1u;
        uint8_t  mem_a             = 0u;
        uint8_t  allow_dual        = 0u;
        uint8_t  batch_interleaved = 0u;

        bool operator==(const MmeKey&) const noexcept = default;
    };

    struct MmeKeyHash {
        size_t operator()(const MmeKey& k) const noexcept {
            using part_ops::mix_u64;
            uint64_t h = mix_u64(mix_u64(mix_u64(mix_u64(part_ops::kSigSeed, k.m), k.k), k.n), k.batch);
            return static_cast<size_t>(mix_u64(h, (uint64_t(k.mem_a) << 16u) | (uint64_t(k.batch_interleaved) << 8u) |
                                                      uint64_t(k.allow_dual)));
        }
    };

    struct OpChainKey {
        uint64_t    plan_key  = 0ULL;
        int32_t     layer_idx = -1;
        std::string op_name;
        uint64_t    args_sig  = 0ULL;

        bool operator==(const OpChainKey& o) const noexcept {
            return plan_key == o.plan_key && layer_idx == o.layer_idx && args_sig == o.args_sig && op_name == o.op_name;
        }
    };

    struct OpChainKeyHash {
        size_t operator()(const OpChainKey& k) const noexcept {
            using part_ops::mix_u64;
            uint64_t h = mix_u64(part_ops::kSigSeed, k.plan_key);
            h = mix_u64(mix_u64(h, static_cast<uint32_t>(k.layer_idx)), k.args_sig);
            for (char c : k.op_name) h = mix_u64(h, static_cast<uint8_t>(c));
            return static_cast<size_t>(h);
        }
    };

    struct DispatchArgs {
        uint64_t               a_bf16_va         = 0ULL;  // input BF16 [rows, k]
        uint64_t               c_bf16_va         = 0ULL;  // output BF16 [rows, n], rescaled in place
        uint64_t               a_f8_va           = 0ULL;  // FP8 rows and their scales; 0: the scratch here
        uint64_t               row_scale_va      = 0ULL;
        uint32_t               rows              = 0u;
        ::ge::MmeMemorySpace   mem_a             = ::ge::MmeMemorySpace::HBM;
        bool                   allow_dual_mme    = false;
        bool                   skip_input_quant  = false;  // (a_f8_va, row_scale_va) are written by the op before
        bool                   skip_post_rescale = false;  // the op behind rescales
        ::ge::ChainBarrierMode entry_wait        = ::ge::ChainBarrierMode::kNone;
    };

    DenseFp8Form form;

    bool kernels_tried = false;
    bool kernels_ready = false;

    ::ge::HbmAlloc          scratch_alloc{};
    uint64_t                scratch_a_f8_va      = 0ULL;  // every op's input: [rows, max_k] and [groups, rows]
    uint64_t                scratch_row_scale_va = 0ULL;
    uint64_t                scratch_a_f8_bytes   = 0ULL;
    uint64_t                scratch_scale_bytes  = 0ULL;
    std::vector<RowScratch> own_scratch;  // by the form's rules
    std::vector<uint32_t>   own_max_k;

    ScratchRoom             room_seen;    // what `scratch_alloc` was found to have

    uint64_t epoch = 0ULL;
    bool     ready = false;

    std::unordered_map<MmeKey, DualMmeTemplates, MmeKeyHash>            mme_templates;
    std::unordered_map<OpChainKey, ::ge::PreparedChain, OpChainKeyHash> op_chains;

    explicit DenseFp8Gemms(const DenseFp8Form& f)
        : form(f), own_scratch(f.own_scratch.size()), own_max_k(f.own_scratch.size(), 0u) {
        log_name = f.log_name;
    }

    template <class Registry>
    bool ensure_kernels(::ge::DirectScalCard& dev, const Registry& registry, const std::string& elfs_dir,
                        std::string* err = nullptr) {
        if (kernels_ready) return true;
        if (kernels_tried) return false;
        kernels_tried = true;
        if (!load_kernel(dev, registry, form.conv, elfs_dir, {conv_kernel, conv_borrowed, {conv_va, conv_hash, conv_small_vlm}}, err)) {
            return false;
        }
        if (!load_kernel(dev, registry, form.row, elfs_dir, {row_kernel, row_borrowed, {row_va, row_hash, row_small_vlm}}, err)) {
            if (!conv_borrowed && conv_kernel.text_alloc.valid() && dev.is_open()) dev.free_hbm(conv_kernel.text_alloc);
            conv_kernel = KernelText{};
            conv_va     = 0ULL;
            return false;
        }
        kernels_ready = true;
        return true;
    }

    template <class Registry>
    static bool load_kernel(::ge::DirectScalCard& dev, const Registry& registry, const KernelFile& k,
                            const std::string& elfs_dir, PartKernel<KernelText> part, std::string* err) {
        return borrow_or_load_kernel(registry, dev, {k.name, k.file, elfs_dir, SlotRule::kOnCard}, part, "dense_fp8: ",
                                     err);
    }

    // Room for `max_rows` rows of every weight held (and of `k_dim`). A larger one frees the kept chains, which hold
    // its addresses.
    bool ensure_scratch(::ge::DirectScalCard& dev, uint32_t max_rows, uint32_t k_dim = 0u, std::string* err = nullptr) {
        if (scratch_alloc.valid() && room_seen.covers(max_rows, k_dim, entries.size())) return true;
        note_widths();
        const uint32_t use_k = (k_dim > 0u) ? std::max(k_dim, max_k) : max_k;
        if (max_rows == 0u || use_k == 0u) {
            if (err != nullptr) *err = "dense_fp8: zero scratch dimensions";
            return false;
        }
        std::vector<RowScratch> need = scratch_need(max_rows, use_k);
        const std::vector<RowScratch> have = scratch_held();
        bool enough = scratch_alloc.valid();
        for (size_t i = 0u; i < need.size(); ++i) enough = enough && have[i].holds(need[i]);
        if (enough) return room_seen = {max_rows, k_dim, entries.size()}, true;

        clear_op_chains(dev);
        if (scratch_alloc.valid() && dev.is_open()) dev.free_hbm(scratch_alloc);
        forget_scratch();
        uint64_t total = 0ULL;
        for (size_t i = 0u; i < need.size(); ++i) {
            RowScratch& s  = need[i];
            s.a_f8_bytes   = std::max(s.a_f8_bytes, have[i].a_f8_bytes);
            s.scale_bytes  = std::max(s.scale_bytes, have[i].scale_bytes);
            s.a_f8_va      = total;
            s.row_scale_va = total + s.a_f8_bytes;
            total          = s.row_scale_va + s.scale_bytes;
        }
        scratch_alloc = dev.alloc_hbm(scalar::align_up_256(total), err);
        if (!scratch_alloc.valid()) return false;
        take_scratch(need);
        return true;
    }

    // The templates of a job [m, k] x [k, n] (`batch` of them), built on first use.
    const DualMmeTemplates* get_or_compile_template(uint32_t m, uint32_t k, uint32_t n, ::ge::MmeMemorySpace mem_a,
                                                    bool allow_dual_mme, std::string* err = nullptr,
                                                    uint32_t batch = 1u, bool batch_interleaved = false) {
        if (m == 0u || k == 0u || n == 0u) {
            if (err != nullptr) *err = "dense_fp8: zero MME shape dimension";
            return nullptr;
        }
        const uint32_t eff_batch    = std::max<uint32_t>(1u, batch);
        const bool     eff_inter    = (eff_batch > 1u && m > 1u) ? batch_interleaved : false;
        const bool     use_dual_mme = (eff_batch == 1u) && allow_dual_mme && (m >= kDenseFp8DualMmeMinRows);
        const MmeKey   mk{m, k, n, eff_batch, static_cast<uint8_t>(mem_a), static_cast<uint8_t>(use_dual_mme ? 1u : 0u),
                          static_cast<uint8_t>(eff_inter ? 1u : 0u)};
        if (const auto it = mme_templates.find(mk); it != mme_templates.end()) return &it->second;

        ::ge::MmeShapeKey base{};
        base.m                 = m;
        base.k                 = k;
        base.n                 = n;
        base.batch             = eff_batch;
        base.dtype             = ::ge::MmeDType::FP8_143;
        base.out_dtype         = ::ge::MmeDType::BF16;
        base.trans_a           = 0u;
        base.trans_b           = 1u;
        base.batch_interleaved = eff_inter;
        auto coop = compile_dense_fp8_mme_template(base, /*single_engine_independent=*/false, mem_a, err);
        if (!coop.has_value()) return nullptr;
        DualMmeTemplates out{};
        out.coop = std::move(*coop);
        if (use_dual_mme && (n % 1024u) == 0u) add_engine_halves(base, mem_a, out);
        return &mme_templates.emplace(mk, std::move(out)).first->second;
    }

    // The templates of every weight held, for steps of `rows`.
    bool precompile_bucket(uint32_t rows, ::ge::MmeMemorySpace mem_a, bool allow_dual_mme, std::string* err = nullptr) {
        if (!ready) {
            if (err != nullptr) *err = "dense_fp8: precompile_bucket called before init";
            return false;
        }
        std::unordered_set<uint64_t> seen_kng;
        for (const auto& [key, e] : entries) {
            (void)key;
            const uint32_t g   = std::max<uint32_t>(1u, e.groups);
            const uint64_t kng = (uint64_t(e.k) << 32u) ^ (uint64_t(e.n) << 8u) ^ uint64_t(g);
            if (!seen_kng.insert(kng).second) continue;
            if (get_or_compile_template(rows, e.k, e.n, mem_a, allow_dual_mme, err, g, g > 1u && rows > 1u) == nullptr) {
                return false;
            }
        }
        return true;
    }

    // Quant, matrix job, rescale; the first and the last only when `args` does not leave them to a neighbour.
    bool append_gemm_ops(const WeightEntry& entry, const DispatchArgs& args, std::vector<::ge::ChainOpSpec>& out,
                         std::string* err = nullptr) {
        if (!ready || !kernels_ready) return fail_text(err, "dense_fp8: cache not initialized");
        if (args.rows == 0u || args.a_bf16_va == 0ULL || args.c_bf16_va == 0ULL) {
            return fail_text(err, "dense_fp8: invalid dispatch args for " + entry.key);
        }
        RowScratch in{args.a_f8_va, args.row_scale_va};
        if (!pick_scratch(entry, args.rows, in, err)) return false;
        const uint32_t groups  = std::max<uint32_t>(1u, entry.groups);
        const bool     dual    = groups == 1u && args.allow_dual_mme && args.rows >= kDenseFp8DualMmeMinRows;
        const DualMmeTemplates* tmpls = get_or_compile_template(args.rows, entry.k, entry.n, args.mem_a, dual, err,
                                                                groups, groups > 1u && args.rows > 1u);
        if (tmpls == nullptr) return false;
        ::ge::ChainBarrierMode mme_wait = args.entry_wait;
        if (!args.skip_input_quant) {
            out.push_back(part_ops::tpc_op_after(args.entry_wait, quant_launch(entry, args, in, groups)));
            mme_wait = ::ge::ChainBarrierMode::kWaitTpc;
        }
        part_ops::append_fp8_mme_ops({in.a_f8_va, entry.weight_f8_va, args.c_bf16_va, args.rows, entry.k, entry.n, groups},
                                     *tmpls, dual, mme_wait, out);
        if (!args.skip_post_rescale) {
            out.push_back(part_ops::tpc_op_after(::ge::ChainBarrierMode::kWaitMme, rescale_launch(entry, args, in, groups)));
        }
        return true;
    }

    // The same ops into a step's chain being built (StepOpHooks::expand_fn). Ops of one chain may share the scratch:
    // the next quant waits for this rescale, which waited for the matrix job that read it.
    bool expand_op_into_chain(::ge::DirectScalCard& dev, int32_t layer_idx, std::string_view op_name,
                              const DispatchArgs& args, uint8_t prev_group, std::vector<::ge::ChainOpSpec>& out_ops,
                              uint64_t& seg_sig, uint8_t& out_last_group, std::string* err = nullptr) {
        if (!ready || !kernels_ready) return fail_text(err, "dense_fp8: cache not initialized");
        const WeightEntry* entry = entry_with_scratch(dev, layer_idx, op_name, args, err);
        if (entry == nullptr) return false;
        DispatchArgs now   = args;
        now.entry_wait     = part_ops::wait_for_prev_group(prev_group);
        now.allow_dual_mme = args.allow_dual_mme && (args.rows >= kDenseFp8DualMmeMinRows);
        const size_t prev_ops = out_ops.size();
        if (!append_gemm_ops(*entry, now, out_ops, err)) {
            out_ops.resize(prev_ops);
            return false;
        }
        seg_sig        = mix_expanded(seg_sig, *entry, layer_idx, op_name, now);
        out_last_group = args.skip_post_rescale ? ::ge::kScalGroupMme : ::ge::kScalGroupTpc;
        return true;
    }

    // The kept chain of one GEMM in a step plan. When the chain pool is full the ops run once with no kept chain:
    // nullptr with `ran_temp`.
    const ::ge::PreparedChain* prepare_op_chain(::ge::DirectScalCard& dev, uint64_t plan_key, int32_t layer_idx,
                                                std::string_view op_name, const DispatchArgs& args, bool async_launch,
                                                bool& ran_temp, std::string* err = nullptr) {
        ran_temp = false;
        const OpChainKey ck{plan_key, layer_idx, std::string(op_name), args_sig(args)};
        if (const ::ge::PreparedChain* kept = chain::kept_chain(op_chains, ck, dev)) return kept;
        const WeightEntry* entry = entry_with_scratch(dev, layer_idx, op_name, args, err);
        if (entry == nullptr) return nullptr;
        std::vector<::ge::ChainOpSpec> ops;
        ops.reserve(4u);
        if (!append_gemm_ops(*entry, args, ops, err)) return nullptr;
        return ::banz::core::chain::keep_chain(op_chains, ck, dev, ops, chain::op_chain_options(/*mme_b2b=*/true),
                                               async_launch, ran_temp, err);
    }

    bool run_op(::ge::DirectScalCard& dev, uint64_t plan_key, int32_t layer_idx, std::string_view op_name,
                const DispatchArgs& args, std::string* err = nullptr, bool async_launch = true) {
        bool ran_temp = false;
        const ::ge::PreparedChain* ch =
            prepare_op_chain(dev, plan_key, layer_idx, op_name, args, async_launch, ran_temp, err);
        if (ch == nullptr) return ran_temp;
        if (async_launch && dev.has_async_chain()) return dev.launch_chain_async(*ch, err);
        return dev.launch_chain_sync(*ch, nullptr, err, 10000.0);
    }

    void clear_op_chains(::ge::DirectScalCard& dev) noexcept { chain::free_chains(op_chains, dev); }

    void clear_weights_and_chains(::ge::DirectScalCard& dev) noexcept {
        clear_op_chains(dev);
        if (dev.is_open() && scratch_alloc.valid()) dev.free_hbm(scratch_alloc);
        forget_scratch();
        std::fill(own_max_k.begin(), own_max_k.end(), 0u);
        free_weights(dev);
        mme_templates.clear();
        ready = false;
        epoch = 0ULL;
    }

    void clear(::ge::DirectScalCard& dev) noexcept {
        clear_weights_and_chains(dev);
        drop_kernel(dev, {conv_kernel, conv_borrowed, {conv_va, conv_hash, conv_small_vlm}});
        drop_kernel(dev, {row_kernel, row_borrowed, {row_va, row_hash, row_small_vlm}});
        kernels_tried = false;
        kernels_ready = false;
    }

    static void drop_kernel(::ge::DirectScalCard& dev, PartKernel<KernelText> k) noexcept {
        if (dev.is_open() && !k.borrowed && k.owned.text_alloc.valid()) dev.free_hbm(k.owned.text_alloc);
        k.owned         = KernelText{};
        k.borrowed      = false;
        k.use.va        = 0ULL;
        k.use.hash      = 0ULL;
        k.use.small_vlm = false;
    }

private:
    void note_widths() {
        for (const auto& [key, e] : entries) {
            const uint32_t g = std::max(1u, e.groups);
            max_k            = std::max(max_k, g * e.k);
            max_groups       = std::max(max_groups, g);
            const size_t dot = key.find('.');
            if (dot == std::string::npos || dot + 1u >= key.size()) continue;
            const std::string_view op = std::string_view(key).substr(dot + 1u);
            for (size_t i = 0u; i < own_max_k.size(); ++i) {
                if (op == form.own_scratch[i].op) own_max_k[i] = std::max(own_max_k[i], e.k);
            }
        }
    }

    // Sizes only: the scratch of all ops, then the ops with their own.
    std::vector<RowScratch> scratch_need(uint32_t rows, uint32_t use_k) const {
        const auto     f8       = [&](uint32_t k) { return scalar::align_up_256(uint64_t(rows) * uint64_t(k)); };
        const uint64_t g_scales = uint64_t(std::max<uint32_t>(1u, max_groups)) * uint64_t(align_up_64_u32(rows));
        const uint64_t scales   = scalar::align_up_256(uint64_t(rows) * sizeof(float));
        std::vector<RowScratch> need{{0ULL, 0ULL, f8(use_k), scalar::align_up_256(g_scales * sizeof(float))}};
        for (size_t i = 0u; i < own_max_k.size(); ++i) {
            const OwnScratchRule& r = form.own_scratch[i];
            const uint32_t        k = own_max_k[i] > 0u ? own_max_k[i] : std::min(use_k, r.k_without_op);
            need.push_back({0ULL, 0ULL, r.op.empty() ? 0ULL : f8(k), scales});
        }
        return need;
    }

    std::vector<RowScratch> scratch_held() const {
        std::vector<RowScratch> all{{scratch_a_f8_va, scratch_row_scale_va, scratch_a_f8_bytes, scratch_scale_bytes}};
        all.insert(all.end(), own_scratch.begin(), own_scratch.end());
        return all;
    }

    // `at`: offsets in the new allocation.
    void take_scratch(const std::vector<RowScratch>& at) {
        const uint64_t base  = scratch_alloc.dev_va;
        scratch_a_f8_va      = base + at[0].a_f8_va;
        scratch_row_scale_va = base + at[0].row_scale_va;
        scratch_a_f8_bytes   = at[0].a_f8_bytes;
        scratch_scale_bytes  = at[0].scale_bytes;
        for (size_t i = 0u; i < own_scratch.size(); ++i) {
            const RowScratch& s = at[i + 1u];
            own_scratch[i] = {s.a_f8_bytes == 0ULL ? 0ULL : base + s.a_f8_va, base + s.row_scale_va, s.a_f8_bytes, s.scale_bytes};
        }
    }

    void forget_scratch() noexcept {
        room_seen            = {};
        scratch_alloc        = ::ge::HbmAlloc{};
        scratch_a_f8_va      = 0ULL;
        scratch_row_scale_va = 0ULL;
        scratch_a_f8_bytes   = 0ULL;
        scratch_scale_bytes  = 0ULL;
        std::fill(own_scratch.begin(), own_scratch.end(), RowScratch{});
    }

    static void add_engine_halves(const ::ge::MmeShapeKey& base, ::ge::MmeMemorySpace mem_a, DualMmeTemplates& out) {
        ::ge::MmeShapeKey half = base;
        half.n                 = base.n / 2u;
        if (base.m > 1u) half.c_row_stride = base.n;
        if (!dual_mme_shape_eligible(half)) return;
        std::string ignored;
        const auto both = compile_dense_fp8_mme_template(half, /*single_engine_independent=*/true, mem_a, &ignored);
        out.has_dual_split = both.has_value() && split_dual_mme_template(*both, out.dual_e0, out.dual_e1);
    }

    // Fills what the caller left at 0 with the scratch here.
    bool pick_scratch(const WeightEntry& e, uint32_t rows, RowScratch& in, std::string* err) const {
        const uint32_t groups = std::max<uint32_t>(1u, e.groups);
        const uint32_t stride = groups > 1u ? align_up_64_u32(rows) : rows;
        const auto     small  = [&](const char* what) {
            return fail_text(err, std::string("dense_fp8: scratch ") + what + " buffer not allocated or too small for " +
                                      e.key + " (call ensure_scratch or pass caller scratch VAs)");
        };
        if (in.a_f8_va == 0ULL) {
            const uint64_t need = uint64_t(rows) * uint64_t(groups) * uint64_t(e.k);
            if (!scratch_alloc.valid() || scratch_a_f8_bytes < need) return small("a_f8");
            in.a_f8_va = scratch_a_f8_va;
        }
        if (in.row_scale_va == 0ULL) {
            const uint64_t need = uint64_t(groups) * uint64_t(stride) * sizeof(float);
            if (!scratch_alloc.valid() || scratch_scale_bytes < need) return small("row_scale");
            in.row_scale_va = scratch_row_scale_va;
        }
        return true;
    }

    ::ge::TpcLaunchParams quant_launch(const WeightEntry& e, const DispatchArgs& a, const RowScratch& in,
                                       uint32_t groups) const {
        if (groups > 1u) {
            return make_bf16_to_f8_grouped_params(row_va, row_hash, row_small_vlm, a.a_bf16_va, in.a_f8_va,
                                                  in.row_scale_va, e.c_scale_va, e.k, a.rows, groups);
        }
        return make_bf16_to_f8_quant_params(row_va, row_hash, row_small_vlm, a.a_bf16_va, in.a_f8_va, in.row_scale_va,
                                            e.c_scale_va, e.k, a.rows);
    }

    ::ge::TpcLaunchParams rescale_launch(const WeightEntry& e, const DispatchArgs& a, const RowScratch& in,
                                         uint32_t groups) const {
        if (groups > 1u) {
            return make_f8_rescale_grouped_params(row_va, row_hash, row_small_vlm, a.c_bf16_va, a.c_bf16_va,
                                                  in.row_scale_va, e.c_scale_va, e.n, a.rows, groups);
        }
        return make_f8_post_mme_rescale_params(row_va, row_hash, row_small_vlm, a.c_bf16_va, a.c_bf16_va,
                                               in.row_scale_va, e.c_scale_va, e.n, a.rows);
    }

    const WeightEntry* entry_with_scratch(::ge::DirectScalCard& dev, int32_t layer_idx, std::string_view op_name,
                                          const DispatchArgs& args, std::string* err) {
        const WeightEntry* entry = find(layer_idx, op_name);
        if (entry == nullptr) {
            fail_text(err, "dense_fp8: missing weight entry " + dense_op_key(layer_idx, op_name));
            return nullptr;
        }
        if (args.a_f8_va != 0ULL && args.row_scale_va != 0ULL) return entry;
        const uint32_t k = std::max(max_k, std::max<uint32_t>(1u, entry->groups) * entry->k);
        return ensure_scratch(dev, args.rows, k, err) ? entry : nullptr;
    }

    static uint64_t args_sig(const DispatchArgs& a) noexcept {
        uint64_t h = part_ops::kSigSeed;
        for (uint64_t v : {uint64_t(a.rows), a.a_bf16_va, a.c_bf16_va, a.a_f8_va, a.row_scale_va}) h = part_ops::mix_u64(h, v);
        return part_ops::mix_u64(h, uint64_t(a.skip_input_quant ? 1u : 0u) | (uint64_t(a.allow_dual_mme ? 1u : 0u) << 1u) |
                                        (uint64_t(a.skip_post_rescale ? 1u : 0u) << 2u) |
                                        (uint64_t(static_cast<uint8_t>(a.mem_a)) << 8u));
    }

    uint64_t mix_expanded(uint64_t h, const WeightEntry& e, int32_t layer_idx, std::string_view op_name,
                          const DispatchArgs& a) const noexcept {
        using part_ops::mix_u64;
        h = mix_u64(mix_u64(mix_u64(h, 0xDF8C4A19E001ULL), static_cast<uint32_t>(layer_idx)), op_name.size());
        for (char c : op_name) h = mix_u64(h, static_cast<uint8_t>(c));
        for (uint64_t v : {uint64_t(a.rows), a.a_bf16_va, e.weight_f8_va, e.c_scale_va, a.c_bf16_va,
                           a.a_f8_va != 0ULL ? a.a_f8_va : scratch_a_f8_va,
                           a.row_scale_va != 0ULL ? a.row_scale_va : scratch_row_scale_va, row_hash}) {
            h = mix_u64(h, v);
        }
        return mix_u64(h, uint64_t(a.allow_dual_mme ? 1u : 0u) | (uint64_t(a.skip_input_quant ? 1u : 0u) << 1u) |
                              (uint64_t(a.skip_post_rescale ? 1u : 0u) << 2u) |
                              (uint64_t(static_cast<uint8_t>(a.mem_a)) << 8u) |
                              (uint64_t(static_cast<uint8_t>(a.entry_wait)) << 16u));
    }
};

}  // namespace banz::core::ffn
