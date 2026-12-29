// SPDX-License-Identifier: Apache-2.0
#pragma once
// A rank's boot time dense FP8_143 weights (banz/core/ffn/dense_fp8_gemms.hpp) with the plans that fuse the quant and the
// rescale launches around those GEMMs into their neighbours (banz/core/ffn/quant_skip_fill.hpp), any model. `Model` says:
//   Driver, Addrs                         the step driver and the uploaded weights' addresses
//   kForm, kNames                         kernels and scratch of the GEMMs, the ops and kernels of the fused paths
//   switches()                            DenseFusionSwitches, read when a step is planned
//   in_place()                            convert single piece weights where they lie
//   stored(cache, driver, addrs, out, err)   the block FP8 weights to convert
//   bf16(driver, addrs)                   the BF16 GEMMs to convert, none when that path is off
//   fuses_graph(driver)                   only these step graphs are planned
//   sum_may_own_reader(driver, rows)      an exchange may take the op that reads the down product
// The paths, each skipping one launch and one barrier a layer:
//   (a)  a plain BF16 quant writes FP8 rows and scales at once
//   (a2) the inverse rope and the quant behind it run as one kernel that writes FP8 rows a head group
//   (b)  the stream norm ahead of attention, and the one ahead of the FFN, write their quantised output as FP8
//   (c)  the query norm does the same, for every GEMM that reads it
//   (d)  the rope behind the wide query GEMM rescales while it turns
//   (e)  the sum behind the shared expert's down GEMM rescales while it reads
// Every check fails closed: a step that does not fit keeps its launches. Header only, no switch.
#include "banz/core/chain/act_readers.hpp"
#include "banz/core/chain/part_kernel.hpp"
#include "banz/core/chain/part_ops.hpp"
#include "banz/core/ffn/dense_fp8_helpers.hpp"
#include "banz/core/ffn/quant_skip_fill.hpp"
#include "banz/core/ffn/quant_skip_plan.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

namespace banz::core::ffn {

// ---- the numbers of the row switches ----

// A row count of 1 to 4096, 1 when unset. Anything else also gives 1 and is warned about under `tag`.
inline uint32_t skip_quant_min_rows_from(const char* v, const char* name, const char* tag) noexcept {
    if (v == nullptr || v[0] == '\0') return 1u;
    char*               end    = nullptr;
    const unsigned long parsed = std::strtoul(v, &end, 10);
    if (end == v || *end != '\0' || parsed == 0ul || parsed > 4096ul) {
        std::fprintf(stderr, "[WARN] %s %s='%s' ignored (want 1..4096)\n", tag, name, v);
        return 1u;
    }
    return static_cast<uint32_t>(parsed);
}

// The fewest rows whose fused chains go in line; smaller plans run them as chains of their own.
inline uint32_t inline_min_rows_from(const char* v, uint32_t unset) noexcept {
    if (v == nullptr || v[0] < '0' || v[0] > '9') return unset;
    char* end = nullptr;
    const unsigned long parsed = std::strtoul(v, &end, 10);
    if (end == v || *end != '\0' || parsed > 0xFFFFFFFFul) return unset;
    return static_cast<uint32_t>(parsed);
}

// ---- the model's words ----

struct DenseFusionSwitches {
    bool     skip_in          = false;  // paths (a), (b), (c)
    uint32_t skip_in_min_rows = 1u;
    bool     rope_rescales    = false;  // path (d)
    bool     reader_rescales  = false;  // path (e)
    bool     rope_quant       = false;  // path (a2)
};

struct DenseFusionNames {
    std::array<std::string_view, 2> quants;         // (a) the plain quant ops
    RopeQuantNames                  rope_quant;     // (a2) inverse rope, its quant, its GEMM
    std::string_view                attn_norm, ffn_norm;
    std::array<std::string_view, 2> query_norms;    // (c)
    std::string_view                query_gemm;     // (d)
    std::array<std::string_view, 2> ropes;
    std::string_view                down_gemm, down_reader;  // (e)
    // registry names
    const char* norm_kernel       = nullptr;
    const char* fake_quant_kernel = nullptr;
    const char* rope_kernel       = nullptr;
    const char* reader_kernel     = nullptr;
    const char* rope_quant_kernel = nullptr;
    const char* rope_quant_file   = nullptr;
    const char* tag               = nullptr;  // of the plan's log line
};

// The own scratch slabs (DenseFp8Form::own_scratch) in this order: inputs that outlive the next GEMM's quant.
enum FusedScratch : size_t { kQueryScratch = 0u, kFfnScratch = 1u, kDownScratch = 2u };

// The plan with a count for each path and the rescales left to the down product's reader.
struct FusedDensePlan : QuantSkipPlan {
    using ShdownCombineInfo = ReaderRescale;
    uint32_t fused_oa_ops             = 0u;
    uint32_t fused_attn_oa_kvp_ops    = 0u;
    uint32_t fused_mhc_pre_ops        = 0u;
    uint32_t fused_mhc_pre_dead_out   = 0u;
    uint32_t fused_mhc_ffn_ops        = 0u;
    uint32_t fused_mhc_ffn_dead_out   = 0u;
    uint32_t fused_q_norm_ops         = 0u;
    uint32_t fused_qb_rope_ops        = 0u;
    uint32_t fused_shdown_combine_ops = 0u;
    std::vector<ShdownCombineInfo>                 shdown_combines;
    std::unordered_map<int32_t, ShdownCombineInfo> shdown_combine_by_layer;
    std::string_view                               down_reader;  // the op that may rescale

    const ShdownCombineInfo* find_shdown_combine(const OpDispatchRecord& rec) const noexcept {
        if (!usable || rec.op_name != down_reader) return nullptr;
        if (rec.dispatch_idx < shdown_combines.size()) {
            const ShdownCombineInfo& info = shdown_combines[rec.dispatch_idx];
            if (info.active && info.layer_idx == rec.layer_idx) return &info;
        }
        const auto it = shdown_combine_by_layer.find(rec.layer_idx);
        return (it != shdown_combine_by_layer.end() && it->second.active) ? &it->second : nullptr;
    }

    // Where this layer's combine was told to read the shared output, 0: its usual place.
    uint64_t shared_read_va(int32_t layer_idx) const noexcept {
        if (!has_shdown_skip_rescale(layer_idx)) return 0ULL;
        return shdown_combine_by_layer.at(layer_idx).shared_va_override;
    }

    bool has_shdown_skip_rescale(int32_t layer_idx) const noexcept {
        if (!usable || layer_idx < 0) return false;
        const auto it = shdown_combine_by_layer.find(layer_idx);
        return it != shdown_combine_by_layer.end() && it->second.active;
    }

    // The reader's launch reads the scales in its two unread tensors (mode bit 5).
    static void patch_moe_combine_rescale(::ge::TpcLaunchParams& tp,
                                          const ShdownCombineInfo& info) noexcept {
        put_reader_rescale(tp, info);
    }
};

// ---- the weights and their plans ----

template <class Model>
struct DenseFp8CacheOf : DenseFp8Gemms {
    using Driver            = typename Model::Driver;
    using Addrs             = typename Model::Addrs;
    using Kernel            = typename Model::Kernel;
    using ShdownCombineInfo = ReaderRescale;
    using SkipQuantPlan     = FusedDensePlan;
    using Run               = QuantSkipRun;

    static constexpr const DenseFusionNames& names() noexcept { return Model::kNames; }

    // The optional kernel of path (a2).
    Kernel   kvp_kernel{};
    bool     kvp_borrowed  = false;
    uint64_t kvp_va        = 0ULL;
    uint64_t kvp_hash      = 0ULL;
    bool     kvp_small_vlm = false;

    uint64_t                                    skip_quant_logged_rows_mask = 0ULL;
    std::unordered_map<uint64_t, SkipQuantPlan> skip_quant_plans;

    DenseFp8CacheOf() : DenseFp8Gemms(Model::kForm) {}

    bool ensure_kernels(::ge::DirectScalCard& dev, Driver& driver, const std::string& elfs_dir, std::string* err = nullptr) {
        if (kernels_ready) return true;
        if (!DenseFp8Gemms::ensure_kernels(dev, driver.registry(), elfs_dir, err)) return false;
        // A step without it keeps its quant launch.
        (void)load_kernel(dev, driver.registry(), {names().rope_quant_kernel, names().rope_quant_file}, elfs_dir,
                          {kvp_kernel, kvp_borrowed, {kvp_va, kvp_hash, kvp_small_vlm}}, err);
        return true;
    }

    // The card addresses of the pieces of `g`, unless it is held already. False: one is not uploaded.
    template <class Source>
    bool add_stored(const Source& g, const SourceVas& sources, std::vector<StoredGemm>& out, std::string* err) const {
        if (find(g.key) != nullptr) return true;
        StoredGemm s{g.key, g.n, g.k, {}};
        for (const auto& p : g.pieces) {
            if (!has_source(sources, p.weight) || !has_source(sources, p.scale)) {
                if (err != nullptr) *err = "dense_fp8: missing source weight/scale for " + g.key;
                return false;
            }
            s.pieces.push_back({sources.at(p.weight), sources.at(p.scale), p.row, p.col, p.rows, p.cols});
        }
        out.push_back(std::move(s));
        return true;
    }

    // Converts every dense weight of the model at boot.
    bool init(::ge::DirectScalCard& dev, Driver& driver, const Addrs& addrs, const std::string& elfs_dir, uint32_t rank,
              std::string* err = nullptr, bool in_place_single_piece = Model::in_place()) {
        if (ready && epoch == dev.kernel_epoch()) return true;
        clear_weights_and_chains(dev);
        if (!ensure_kernels(dev, driver, elfs_dir, err)) return false;
        std::vector<StoredGemm> gemms;
        const bool              rope_quant = Model::switches().rope_quant && row_va != 0ULL;
        if (!Model::stored(*this, driver, addrs, gemms, err) || !convert_pieces(dev, gemms, rank, err, in_place_single_piece) ||
            (rope_quant && !convert_bf16(dev, Model::bf16(driver, addrs), std::string(names().rope_quant.gemm).c_str(), rank, err))) {
            clear_weights_and_chains(dev);
            return false;
        }
        epoch = dev.kernel_epoch();
        ready = true;
        return true;
    }

    // Whether this layer's down product has one reader, the op that can rescale it, and that op's kernel is loaded.
    static bool can_fuse_shdown_combine(Driver& d, int32_t layer_idx) noexcept {
        if (!Model::switches().reader_rescales || d.traces_batch_diff() || layer_idx < 0) return false;
        if (!Model::fuses_graph(d) || !card_kernel(d.registry(), names().reader_kernel).loaded()) return false;
        const auto& ops   = d.trace().ops;
        const auto& aplan = d.activation_plan();
        if (aplan.records.size() != ops.size()) return false;
        for (size_t i = 0u; i < ops.size(); ++i) {
            const OpDispatchRecord& rec = ops[i];
            if (rec.layer_idx != layer_idx || rec.op_kind != StepOpKind::MME || rec.rmw_fused || rec.op_name != names().down_gemm) {
                continue;
            }
            const size_t c = chain::sole_reader(aplan, i, "C");
            return c < ops.size() && ops[c].op_kind == StepOpKind::TPC && ops[c].layer_idx == layer_idx &&
                   ops[c].op_name == names().down_reader;
        }
        return false;
    }

    // The kernels this step's launches may become, and what the caller says about the shared expert's down product.
    struct Fused {
        CardKernel norm, fake_quant, rope, combine;
        bool       rope_rescales = false;
        bool       defer_combine = false;  // the caller patches the reader itself
        uint64_t   shdown_rs_va  = 0ULL;   // another part owns the down GEMM and leaves its rescale out
        uint64_t   shdown_out_va = 0ULL;
    };

    // Paths (b) and (c). A slab of its own when the scales are read far behind (the query norm with path (d)) or across
    // the FFN's arena.
    static void plan_norm(const Run& s, SkipQuantPlan& c, const Fused& k, size_t i) {
        const std::string& op    = s.ops[i].op_name;
        const bool         attn  = op == names().attn_norm;
        const bool         ffn   = op == names().ffn_norm;
        const bool         query = op == names().query_norms[0] || op == names().query_norms[1];
        if (!attn && !ffn && !query) return;
        NormJob job{(attn || ffn) ? 7u : 4u, attn || ffn};
        if (ffn) job.own_scratch = kFfnScratch;
        if (!attn && !ffn && k.rope_rescales) job.own_scratch = kQueryScratch;
        const auto done = norm_writes_fp8(s, i, k.norm, job);
        if (!done.taken) return;
        ++(attn ? c.fused_mhc_pre_ops : ffn ? c.fused_mhc_ffn_ops : c.fused_q_norm_ops);
        if (attn && !done.bf16_read) ++c.fused_mhc_pre_dead_out;
        if (ffn && !done.bf16_read) ++c.fused_mhc_ffn_dead_out;
    }

    static void plan_input_quants(const Run& s, SkipQuantPlan& c, const Fused& k) {
        for (size_t i = 0u; i < s.ops.size(); ++i) {
            const OpDispatchRecord& rec = s.ops[i];
            if (rec.op_kind != StepOpKind::TPC || rec.dispatch_idx >= c.producers.size() || s.claimed(rec)) continue;
            if (rec.op_name == names().quants[0] || rec.op_name == names().quants[1]) {
                if (quant_in_place(s, i, k.fake_quant)) ++c.fused_oa_ops;
            } else {
                plan_norm(s, c, k, i);
            }
        }
    }

    static void plan_ropes(const Run& s, SkipQuantPlan& c, const Fused& k) {
        if (!k.rope_rescales || k.rope.va == 0ULL) return;
        for (size_t i = 0u; i < s.ops.size(); ++i) {
            if (rope_rescales(s, i, names().query_gemm, names().ropes, k.rope, kQueryScratch)) ++c.fused_qb_rope_ops;
        }
    }

    void plan_rope_quants(const Run& s, SkipQuantPlan& c, const Fused& k) const {
        if (kvp_va == 0ULL || !Model::switches().rope_quant || !scratch_alloc.valid()) return;
        for (size_t i = 0u; i + 2u < s.ops.size(); ++i) {
            if (rope_writes_fp8(s, i, names().rope_quant, {kvp_va, kvp_hash, kvp_small_vlm}, k.fake_quant)) {
                ++c.fused_attn_oa_kvp_ops;
            }
        }
    }

    static void plan_down(const Run& s, SkipQuantPlan& c, const Fused& k) {
        const ReaderRescaleJob job{names().down_gemm, names().down_reader, k.combine, kDownScratch,
                                   k.shdown_rs_va,    k.shdown_out_va,     k.defer_combine};
        for (size_t i = 0u; i < s.ops.size(); ++i) {
            uint32_t            reader = 0u;
            const ReaderRescale info   = reader_rescales(s, i, job, reader);
            if (!info.active) continue;
            c.shdown_combines[reader]                 = info;
            c.shdown_combine_by_layer[info.layer_idx] = info;
            ++c.fused_shdown_combine_ops;
        }
    }

    // The plan of one (driver, arena, bind key, rows), nullptr: the step keeps its launches.
    // `direct_rx_combine_mode`: -1 the caller does not know whether the exchange owns the down product's reader (path (e)
    // stays off where it may), 0 it does not, 1 it does and patches the reader itself. `external_shdown_*`: another part
    // owns the down GEMM and leaves its scales and product there.
    const SkipQuantPlan* plan_skip_quant(::ge::DirectScalCard& dev, Driver& d, uint64_t arena, const LiveStepBuffers& bufs,
                                         uint32_t rank, int direct_rx_combine_mode = -1,
                                         uint64_t external_shdown_rs_va = 0ULL, uint64_t external_shdown_out_va = 0ULL) {
        const uint32_t            rows       = d.rows();
        const DenseFusionSwitches sw         = Model::switches();
        const bool                do_skip_in = skip_in_quant_paths_for_rows(sw.skip_in, rows, sw.skip_in_min_rows);
        const bool                do_rope    = sw.rope_rescales;
        bool                      do_down    = sw.reader_rescales;
        if ((!do_skip_in && !do_rope && !do_down) || !ready || !kernels_ready || row_va == 0ULL || rows == 0u ||
            !dev.is_open() || !dev.has_qman_chain_sync() || !bufs.tpc_params_cb || !bufs.mme_addrs_cb ||
            d.traces_batch_diff() || !Model::fuses_graph(d)) {
            return nullptr;
        }
        // Before the scratch addresses go into the plan's key.
        (void)ensure_scratch(dev, rows, max_k, nullptr);
        const auto& ops   = d.trace().ops;
        const auto& aplan = d.activation_plan();
        if (ops.empty() || aplan.records.size() != ops.size()) return nullptr;

        const auto kernel   = [&](const char* name) { return card_kernel(d.registry(), name); };
        const auto norm     = kernel(names().norm_kernel), fq = kernel(names().fake_quant_kernel);
        const auto rope     = kernel(names().rope_kernel), combine = kernel(names().reader_kernel);
        const bool deferred = direct_rx_combine_mode > 0;
        do_down = do_down && combine.va != 0ULL && !(direct_rx_combine_mode < 0 && Model::sum_may_own_reader(d, rows));

        const uint64_t what = (do_skip_in ? 2ULL : 0ULL) | (do_rope ? 4ULL : 0ULL) | (do_down ? 8ULL : 0ULL) |
                              (deferred ? 16ULL : 0ULL);
        uint64_t key = part_ops::kSigSeed;
        for (uint64_t v : {uint64_t(reinterpret_cast<uintptr_t>(&d)), arena, bufs.tpc_bind_key, uint64_t(rows),
                           uint64_t(rank), what, external_shdown_rs_va, external_shdown_out_va, row_va, kvp_va, norm.va,
                           fq.va, rope.va, combine.va, scratch_a_f8_va, scratch_row_scale_va}) {
            key = part_ops::mix_u64(key, v);
        }
        for (const auto& own : own_scratch) key = part_ops::mix_u64(part_ops::mix_u64(key, own.a_f8_va), own.row_scale_va);
        SkipQuantPlan& pi = skip_quant_plans[key];
        if (!pi.attempted || pi.epoch != dev.kernel_epoch() || pi.df8_epoch != epoch) {
            start_plan(pi, dev, ops, rows);
            fill_plan({bufs, ops, aplan, arena, rows, *this, pi}, pi,
                      {norm, fq, rope, combine, do_rope, deferred, external_shdown_rs_va, external_shdown_out_va}, do_skip_in,
                      do_down);
            if (rank == 0u) log_plan(pi);
        }
        return pi.usable ? &pi : nullptr;
    }

    void start_plan(SkipQuantPlan& pi, ::ge::DirectScalCard& dev, const std::vector<OpDispatchRecord>& ops, uint32_t rows) const {
        pi             = SkipQuantPlan{};
        pi.down_reader = names().down_reader;
        pi.attempted   = true;
        pi.epoch       = dev.kernel_epoch();
        pi.df8_epoch   = epoch;
        pi.rows        = rows;
        pi.dev         = &dev;
        uint32_t max_didx = 0u;
        for (const OpDispatchRecord& op : ops) max_didx = std::max(max_didx, op.dispatch_idx);
        pi.size_for(size_t(max_didx) + 1u);
        pi.shdown_combines.resize(size_t(max_didx) + 1u);
    }

    void fill_plan(const Run& s, SkipQuantPlan& c, const Fused& k, bool do_skip_in, bool do_down) const {
        if (do_skip_in) plan_input_quants(s, c, k);
        plan_ropes(s, c, k);
        if (do_skip_in) plan_rope_quants(s, c, k);
        if (do_down) plan_down(s, c, k);
        c.usable = c.fused_consumers > 0u || c.fused_qb_rope_ops > 0u || c.fused_shdown_combine_ops > 0u;
    }

    // One line for each row count (one for all from 63 on).
    void log_plan(const SkipQuantPlan& pi) {
        const uint64_t bit = 1ULL << std::min<uint32_t>(pi.rows, 63u);
        if (!pi.usable || (skip_quant_logged_rows_mask & bit) != 0ULL) return;
        skip_quant_logged_rows_mask |= bit;
        std::fprintf(stderr,
                     "[INFO] %s skip_in_quant: active rows=%u "
                     "(oa=%u oa_kvp=%u mhc_pre=%u[dead_out=%u] mhc_ffn=%u[dead_out=%u] q_norm=%u qb_rope=%u shdown_comb=%u "
                     "-> -%u TPC launches & barriers/step)\n",
                     names().tag, pi.rows, pi.fused_oa_ops, pi.fused_attn_oa_kvp_ops, pi.fused_mhc_pre_ops, pi.fused_mhc_pre_dead_out,
                     pi.fused_mhc_ffn_ops, pi.fused_mhc_ffn_dead_out, pi.fused_q_norm_ops, pi.fused_qb_rope_ops,
                     pi.fused_shdown_combine_ops,
                     pi.fused_consumers + pi.fused_qb_rope_ops + pi.fused_shdown_combine_ops);
    }

    // Call BEFORE wrapping `bufs.op_hooks` with the dense FP8 consumer hooks, so that producer TPC ops stay in-chain.
    void install_skip_quant_hooks(LiveStepBuffers& bufs, const SkipQuantPlan& plan, StepOpHooks& saved_hooks,
                                  bool& wrapped_hooks) const {
        install_quant_skip_hooks(bufs.op_hooks, plan, saved_hooks, wrapped_hooks);
    }

    void clear_weights_and_chains(::ge::DirectScalCard& dev) noexcept {
        DenseFp8Gemms::clear_weights_and_chains(dev);
        skip_quant_plans.clear();
        skip_quant_logged_rows_mask = 0ULL;
    }

    void clear(::ge::DirectScalCard& dev) noexcept {
        clear_weights_and_chains(dev);
        DenseFp8Gemms::clear(dev);
        drop_kernel(dev, {kvp_kernel, kvp_borrowed, {kvp_va, kvp_hash, kvp_small_vlm}});
    }
};

}  // namespace banz::core::ffn
