// SPDX-License-Identifier: Apache-2.0
#pragma once
// The start of a rank's direct decode: its kernels, the experts' scale table, every layer's weights and caches by address,
// the workspace with the route publish block, the matrix templates of every row bucket, the engine and its expert tiers.
#include "banz/attn_softmax4.hpp"
#include "banz/core/attention/dd_mme_attn.hpp"
#include "banz/core/chain/kernel_text.hpp"
#include "banz/core/chain/launch_fields.hpp"
#include "banz/core/direct/step_engine.hpp"
#include "banz/core/experts/even_spacing.hpp"
#include "banz/core/room_list.hpp"
#include "banz/core/session/direct_experts.hpp"
#include "banz/core/session/direct_live.hpp"

#include <algorithm>
#include <bit>
#include <cctype>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace banz::core::session {

// ---- Clean Unbroken-Chain Direct-SCAL Decode Setup ----
// Route publish block of the Direct-Decode workspace: the tile counts (`dev_route_meta`), the cap=8 tile table
// `[9, 96]` and the cap=32 tile table `[33, 96]`, back to back in HBM and mirrored byte for byte at the head of
// the host mailbox. One PDMA D2H of the block's head therefore brings the counts and every tile's `local_eid`
// to the host (two transfers per layer before). All three sizes are 256 B multiples, so the workspace bump
// allocator (256 B aligned) lays them out at exactly these offsets.
inline constexpr uint64_t kDdRouteCountsBytes    = 256ULL;
inline constexpr uint64_t kDdRouteMetaCap8Raw    = uint64_t(direct::kDirectDecodeCapSmall + 1u) * direct::kDirectDecodeMaxM8Slots * 4ULL;
inline constexpr uint64_t kDdRouteMetaCap32Raw   = uint64_t(direct::kDirectDecodeCapLarge + 1u) * direct::kDirectDecodeMaxM32Slots * 4ULL;
inline constexpr uint64_t kDdRouteMetaCap8Bytes  = direct::dd_align_up(kDdRouteMetaCap8Raw, 256ULL);
inline constexpr uint64_t kDdRouteMetaCap32Bytes = direct::dd_align_up(kDdRouteMetaCap32Raw, 256ULL);
inline constexpr uint64_t kDdRouteMetaCap8Off    = kDdRouteCountsBytes;
inline constexpr uint64_t kDdRouteMetaCap32Off   = kDdRouteMetaCap8Off + kDdRouteMetaCap8Bytes;
inline constexpr size_t   kDdRouteMailboxBytes   = 32768u;
static_assert(kDdRouteMetaCap32Off + kDdRouteMetaCap32Bytes <= kDdRouteMailboxBytes,
              "the host mailbox must mirror the whole route publish block");
static_assert(direct::kDirectDecodeMaxRouteSets * direct::kDirectDecodeRouteSetCountBytes <= kDdRouteCountsBytes,
              "the counts block holds every route set's published words");
static_assert(kDdRouteMetaCap8Bytes == direct::dd_route_meta_table_bytes(direct::kDirectDecodeCapSmall, direct::kDirectDecodeMaxM8Slots) &&
                  kDdRouteMetaCap32Bytes ==
                      direct::dd_route_meta_table_bytes(direct::kDirectDecodeCapLarge, direct::kDirectDecodeMaxM32Slots),
              "a route set's tile tables are spaced by the engine's table sizes");

// Bytes of the route publish block the host needs: the two counts alone, or the counts plus the tile tables
// whose `local_eid` column drives per-expert FP4 Host-ECB patching.
inline constexpr uint64_t dd_route_read_bytes(const chain::CountedRead& rq) noexcept {
    if (!rq.need_tables) return rq.count_bytes();
    return rq.two_tier ? (kDdRouteMetaCap32Off + kDdRouteMetaCap32Raw) : (kDdRouteMetaCap8Off + kDdRouteMetaCap8Raw);
}

// Turns Direct Decode off after a decline (`why`). Past its layout gate (`layout_ok`: 4 ranks, device open, rank set
// up) a switch that must keep it on (`M::keep_refusal`) makes the decline a start refusal instead of the StepExecutor
// fallback: setup reads keep_refusal.
template <class M>
void decline_direct_decode(typename M::Rank& r, bool layout_ok, const std::string& why) {
    r.direct_decode_live.clear(r.card.dev(), r.direct_decode);
    if (layout_ok) r.direct_decode_live.keep_refusal = M::keep_refusal(why);
    if (r.rank == 0u && r.direct_decode_live.keep_refusal.empty()) {
        std::fprintf(stderr, "[WARN] %s direct_decode: disabled (%s); falling back to StepExecutor\n", M::kTag, why.c_str());
    }
}

template <class Vas>
uint64_t va_of(const Vas& vas, const std::string& key) {
    const auto it = vas.find(key);
    return it != vas.end() ? it->second : 0ULL;
}

// The six FP4 tables of each of a layer's `n` experts, by the pack's names, into the layer's weights: how many experts
// were found before the first one with a table missing. `id_of`: the pack's number of the rank's l-th expert.
template <class Rank, class IdOf, class LayerWeights>
uint32_t find_expert_tables(const Rank& r, const std::string& prefix, uint32_t n, IdOf&& id_of, LayerWeights& lw) {
    const auto find = [&](const std::string& key) { return va_of(r.addrs.sources, key); };
    for (uint32_t l = 0u; l < n; ++l) {
        const std::string e = prefix + std::to_string(id_of(l)) + ".";
        const uint64_t    w1 = find(e + "w1.weight"), w3 = find(e + "w3.weight"), w2 = find(e + "w2.weight");
        const uint64_t    s1 = find(e + "w1.scale"), s3 = find(e + "w3.scale"), s2 = find(e + "w2.scale");
        if (w1 == 0ULL || w3 == 0ULL || w2 == 0ULL || s1 == 0ULL || s3 == 0ULL || s2 == 0ULL) return l;
        lw.w1_pk_va[l] = w1;
        lw.w1_st_va[l] = s1;
        lw.w3_pk_va[l] = w3;
        lw.w3_st_va[l] = s3;
        lw.w2_pk_va[l] = w2;
        lw.w2_st_va[l] = s2;
    }
    return n;
}

// Whether a step may name the layer's expert tables by first and step: w3 right behind w1, and each kind evenly spaced.
template <class LayerWeights>
void note_expert_spacing(LayerWeights& lw, uint32_t n, bool all_found, uint64_t w1_bytes, uint64_t s1_bytes) {
    using experts::even_spacing;
    const auto w1 = even_spacing(&lw.w1_pk_va[0], n), s1 = even_spacing(&lw.w1_st_va[0], n);
    const auto w2 = even_spacing(&lw.w2_pk_va[0], n), s2 = even_spacing(&lw.w2_st_va[0], n);
    bool       even = all_found && w1.even && s1.even && w2.even && s2.even;
    for (uint32_t l = 0u; even && l < n; ++l) {
        even = lw.w3_pk_va[l] == lw.w1_pk_va[l] + w1_bytes && lw.w3_st_va[l] == lw.w1_st_va[l] + s1_bytes;
    }
    lw.fp4_contiguous_w13 = even;
    lw.fp4_pk13_va        = w1.first;
    lw.fp4_st13_va        = s1.first;
    lw.fp4_pk2_va         = w2.first;
    lw.fp4_st2_va         = s2.first;
    lw.fp4_w13_stride     = even ? w1.step : 0u;
    lw.fp4_s13_stride     = even ? s1.step : 0u;
    lw.fp4_w2_stride      = even ? w2.step : 0u;
    lw.fp4_s2_stride      = even ? s2.step : 0u;
}

// A direct chain's kernel by name: the one the step executor already holds, else its file, kept in `keep`.
template <class Rank>
bool find_or_load_kernel(Rank& r, const char* sym, direct::DirectDecodeKernelEntry& dst,
                         std::vector<KernelText>& keep, std::string& err) {
    if (const ::ge::TpcKernelSlot* slot = r.driver.executor().tpc_registry().find(sym)) {
        dst.hbm_va    = slot->hbm_va;
        dst.code_hash = (slot->code_hash != 0ULL) ? slot->code_hash : slot->fnv1a_hash;
        dst.small_vlm = slot->image.small_vlm;
#ifdef BANZ_DEVICE_TIMELINE
        if (std::getenv("BANZ_DEVICE_PROBE") != nullptr) {
            std::fprintf(stderr, "DEVICE_SYMBOL,%u,TPC_%llx,%s\n", r.card.dev().module_id(),
                         static_cast<unsigned long long>(slot->hbm_va), sym);
        }
#endif
        return true;
    }
    KernelText loaded{};
    if (!load_roce_kernel_file(r.card.dev(), r.cfg->elfs, (std::string(sym) + ".o").c_str(), loaded, err)) return false;
    dst.hbm_va    = loaded.dev_va();
    dst.code_hash = loaded.code_hash;
    dst.small_vlm = loaded.small_vlm;
    keep.push_back(std::move(loaded));
    return true;
}

// ---- Tail pruning of the expert picks inside the router's launch (direct::RouterTailPrune) ----
// The router built with RT_ROWS4 and RT_TAIL_PRUNE: the plain router's tensors and values, then cumprob and min_topk.
inline constexpr const char* kTailPruneRouter = "banz_route_rows4_prune_f32";

// The rule two switch texts ask for. cumprob: a plain decimal from 0.85 to 0.99, else off. min_topk: one digit from 2 to
// 6, else 4.
inline direct::RouterTailPrune tail_prune_of(const char* cumprob, const char* min_topk) noexcept {
    direct::RouterTailPrune rule{};
    if (min_topk != nullptr && min_topk[0] >= '2' && min_topk[0] <= '6' && min_topk[1] == '\0') {
        rule.min_topk = static_cast<uint32_t>(min_topk[0] - '0');
    }
    if (cumprob == nullptr) return rule;
    const char* const end = cumprob + std::strlen(cumprob);
    double            v   = 0.0;
    const auto        got = std::from_chars(cumprob, end, v, std::chars_format::fixed);
    if (got.ec == std::errc{} && got.ptr == end && v >= 0.85 && v <= 0.99) rule.cumprob = static_cast<float>(v);
    return rule;
}

// The rule a model's own switches ask for: BANZ_<TAG>_MOE_TAIL_PRUNE_CUMPROB and BANZ_<TAG>_MOE_MIN_TOPK, the ones its
// layer by layer path reads.
inline direct::RouterTailPrune tail_prune_from_env(std::string_view tag) {
    std::string name = "BANZ_";
    for (const char c : tag) name += static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    return tail_prune_of(std::getenv((name + "_MOE_TAIL_PRUNE_CUMPROB").c_str()), std::getenv((name + "_MOE_MIN_TOPK").c_str()));
}

// What became of the fused router: not asked for, taken, no such file, or a file that does not load.
enum class TailPruneRouter : uint8_t { kOff, kTaken, kNoFile, kBroken };

// Puts the fused router in the plain one's place in `kb` when `rule` is on and `elfs` holds its file; `load(name, entry)`
// loads a kernel by name. In every other case `kb` keeps the plain router and no rule. The ranks read one folder, so a
// missing file leaves the plain router on all of them.
template <class Load>
TailPruneRouter take_tail_prune_router(const direct::RouterTailPrune& rule, const std::string& elfs, Load&& load,
                                       direct::DirectDecodeKernelBank& kb) {
    if (!rule.on()) return TailPruneRouter::kOff;
    std::error_code ec;
    if (!std::filesystem::is_regular_file(::banz::core::detail::join_elf_path(elfs, (std::string(kTailPruneRouter) + ".o").c_str()), ec)) {
        return TailPruneRouter::kNoFile;
    }
    direct::DirectDecodeKernelEntry fused{};
    if (!load(kTailPruneRouter, fused) || !fused.valid()) return TailPruneRouter::kBroken;
    kb.router_f32   = fused;
    kb.router_prune = rule;
    return TailPruneRouter::kTaken;
}

// The same for the layer by layer path: a binder of the step's launches that gives the op `route` the fused router with
// the plain launch's tensors, grid and five values, then the rule's two.
struct TailPruneBind {
    std::function<bool(const banz::OpDispatchRecord&, ::ge::TpcLaunchParams&, std::string*)> plain;
    std::string             route;
    ::ge::TpcLaunchParams   kernel;  // its kernel fields only
    direct::RouterTailPrune rule;

    bool operator()(const banz::OpDispatchRecord& rec, ::ge::TpcLaunchParams& p, std::string* e) const {
        if (!plain(rec, p, e)) return false;
        if (rec.op_name != route) return true;
        ::banz::core::chain::put_kernel(p, kernel.kernel_text_hbm_va, kernel.code_hash, kernel.small_vlm);
        p.srfs.insert(p.srfs.end(), {std::bit_cast<uint32_t>(rule.cumprob), rule.min_topk});
        return true;
    }
};

// Hangs it into a step's buffers. A driver keeps its buffers from step to step, so a second call changes nothing; the rule
// holds for the whole process, so a launch binds the same way in every step. Call it before anything that prepares chains
// with the router.
template <class Kernel>
void fuse_tail_prune(banz::LiveStepBuffers& bufs, std::string_view route, const Kernel& kernel, float cumprob, uint32_t min_topk) {
    const auto hang = [&](auto& bind) {
        if (!bind || bind.template target<TailPruneBind>() != nullptr) return;
        TailPruneBind fused{std::move(bind), std::string(route), {}, {cumprob, min_topk}};
        ::banz::core::chain::put_kernel(fused.kernel, kernel);
        bind = std::move(fused);
    };
    if (!(cumprob > 0.0f)) return;
    hang(bufs.tpc_params_cb);
    hang(bufs.tpc_plan_bind_cb);
}

// The direct decode's start on a rank, part by part in the order of `start`: the first part that declines says why.
//
// `M`, the model's facts: Rank, Switches, Dims, Scales, KernelNames, PingPong (types); kWorld, kBuckets, kTag, kAttnKeysEnv;
// on(), keep_refusal(why), rank_ready(r, oa_is_fp8, why), model_fits(r, why), pack_fits(cfg, dims, why),
// pingpong_must() (why the ping pong has to be on, else nullptr); the kernels by their names (load_stage_kernel,
// gather_kernel, load_slot_lists, load_pingpong); a layer's weights by the graph's names (dense_weights, param_weights,
// expert_prefix); and the ping pong's switches (direct_experts.hpp).
template <class M>
struct DirectStart {
    using Rank = typename M::Rank;
    using KN   = typename M::KernelNames;
    Rank&                                                 r;
    typename M::Switches                                  cfg = M::Switches::from_env();
    std::string                                           why{};
    bool                                                  layout_ok = false;  // 4 ranks, device open, rank set up
    bool                                                  oa_is_fp8 = false;
    typename M::Dims                                      dims{};
    direct::DirectDecodeKernelBank                            kbank{};
    direct::DirectDecodeVmoeBinding                           vmoe{};
    direct::PingPongKernels                               pingpong{};
    std::vector<direct::DirectDecodeLayerWeights>             layers{};
    direct::DirectDecodeWorkspaceVas                          ws{};
    uint32_t                                              max_r = 0u, attn_keys = 0u;
    std::vector<uint32_t>                                 buckets{};
    std::unordered_map<uint32_t, direct::DirectDecodeMmeBank> banks{};

    bool no(std::string text) {
        why = std::move(text);
        return false;
    }
    bool start(bool setup_ok) {
        static_assert(typename M::Dims{}.local_experts == direct::kDirectDecodeMaxM8Slots,
                      "the cap=8 route tile table holds one tile per local expert");
        return rank_fits(setup_ok) && model_fits() && core_kernels() && switch_kernels() && matrix_attn_kernels() &&
               pingpong_kernels() && expert_scales() && layer_weights() && workspace() && route_mailbox() &&
               pick_buckets() && templates() && engine();
    }

    bool rank_fits(bool setup_ok) {
        layout_ok = setup_ok && r.cfg != nullptr && r.card.dev().is_open() && r.cfg->world == M::kWorld &&
                    r.rank < M::kWorld;
        if (!layout_ok) {
            return no(!setup_ok ? std::string("rank setup failed")
                                : (r.cfg == nullptr || r.cfg->world != M::kWorld) ? "requires TP" + std::to_string(M::kWorld) + " (world=" + std::to_string(M::kWorld) + ")"
                                                                                                   : std::string("device closed"));
        }
        return M::rank_ready(r, oa_is_fp8, why);
    }

    bool model_fits() {
        if (!M::model_fits(r, why)) return false;
        const auto& spec = r.driver.graph().spec();
        dims.num_layers  = spec.num_hidden_layers;
        dims.hidden_size = spec.hidden_size;
        dims.hc_mult     = spec.residual.hc_mult;
        dims.world_size  = r.cfg->world;
        dims.mme_attn    = mme_attn_shape_from_spec(spec.attention, r.cfg->world, dims.mme_attn.key_tile);
        // The pack's routed expert layout: whole experts, a share a rank, or a slice of every one (moe_tp_sharded).
        dims.moe_tp_sharded = r.moe_layout.tp_sharded_moe;
        dims.max_rope_seq   = std::max<uint32_t>(1u, r.views.rope[0].positions);
        dims.kv_ring        = std::max<uint32_t>(1u, r.views.kv[0].ring);
        dims.kv_slots       = std::max<uint32_t>(1u, r.views.kv[0].slots);
        if (!M::pack_fits(cfg, dims, why)) return false;
        if (int64_t(dims.rank_moe_inter()) != r.moe_layout.moe_local_inter ||
            int64_t(dims.rank_experts()) != r.moe_layout.moe_local_experts) {
            return no("pack moe_layout '" + r.moe_layout.tag + "' is not " + std::to_string(dims.rank_experts()) +
                      " experts x " + std::to_string(dims.rank_moe_inter()) + " a rank");
        }
        return true;
    }

    // 1. The decode kernels by name. False only for a `required` one that is missing.
    bool load(const char* sym, direct::DirectDecodeKernelEntry& dst, bool required) {
        std::string kerr;
        if (find_or_load_kernel(r, sym, dst, r.direct_decode_live.loaded_kernels, kerr) || !required) return true;
        return no("missing required decode kernel " + std::string(sym) + ".o: " + kerr);
    }
    auto loader() {
        return [this](const char* sym, direct::DirectDecodeKernelEntry& dst, bool required) { return load(sym, dst, required); };
    }
    bool core_kernels() {
        // The experts' kernel takes an intermediate ending in a 64 wide tail (Mode 1 SwiGLU and the
        // `w2` unpack). An ELF built before that must not be deployed next to a TP4-sharded pack.
        kbank.rmw_inter_tail64 = true;
        if (!load(KN::kHcFusedFp8, kbank.hc_fused_fp8, true) || !load(KN::kAttnGlueBf16, kbank.attn_glue_bf16, true) ||
            !load(KN::kDqPcieSendBf16, kbank.dq_pcie_send_bf16, true) || !load(KN::kMlaPvOqBf16, kbank.mla_pv_oq_bf16, true) ||
            !load(KN::kRouteRmwI32, kbank.route_rmw_i32, true) || !load(KN::kRmw2OpF8, kbank.rmw_2op_f8, true) ||
            !load(KN::kBf16ToF8Row, kbank.bf16_to_f8_row, true) || !load(KN::kHcSinkhornF32, kbank.hc_sinkhorn_f32, true) ||
            !load(KN::kSharedMidF8, kbank.shared_mid_f8, true) || !load(KN::kRouterF32, kbank.router_f32, true)) {
            return false;
        }
        if (!tail_prune_router()) return false;
        (void)load(KN::kCsaPoolF32, kbank.csa_pool_f32, false);
        (void)load(KN::kKvWriteBf16, kbank.kv_write_bf16, false);
        (void)load(KN::kEngramGateBf16, kbank.engram_gate_bf16, false);
        return load(KN::kKvPrepFusedBf16, kbank.kv_prep_fused_bf16, true);
    }
    // The router that prunes its own picks, in the plain router's place while the model's switch is set. False only when
    // its file is there and does not load: this rank would route picks the others drop.
    bool tail_prune_router() {
        const direct::RouterTailPrune rule = tail_prune_from_env(M::kTag);
        std::string                   kerr;
        const auto by_name = [&](const char* sym, direct::DirectDecodeKernelEntry& dst) {
            return find_or_load_kernel(r, sym, dst, r.direct_decode_live.loaded_kernels, kerr);
        };
        const TailPruneRouter got = take_tail_prune_router(rule, r.cfg->elfs, by_name, kbank);
        if (got == TailPruneRouter::kBroken) return no(std::string("tail prune router ") + kTailPruneRouter + ".o: " + kerr);
        if (r.rank == 0u && got == TailPruneRouter::kNoFile) {
            std::fprintf(stderr, "[WARN] %s direct_decode: no %s.o in the kernel folder; the plain router keeps every pick\n",
                         M::kTag, kTailPruneRouter);
        }
        if (r.rank == 0u && got == TailPruneRouter::kTaken) {
            std::fprintf(stderr, "[INFO] %s direct_decode: tail prune inside the router (cumprob %.2f, at least %u experts a row)\n",
                         M::kTag, static_cast<double>(rule.cumprob), rule.min_topk);
        }
        return true;
    }
    // Floor cuts (optional ELFs, each behind its bisect flag): the StepExecutor's collapse kernel folds the stage input
    // quant into the collapse launch, and its planner + FP8 MAC pair run the routed MoE on card.
    bool switch_kernels() {
        if (cfg.attn_compact || cfg.inline_vmoe) (void)load(KN::kHcNormQ32Bf16, kbank.hc_norm_q32, false);
        if (cfg.fused_tpc_ops) {
            auto by_name = loader();
            (void)M::load_stage_kernel(by_name, kbank.hc_stage_q32, r.rank == 0u);
        }
        if (cfg.fused_sinkhorn) (void)load(KN::kDqSinkhornBf16, kbank.dq_sinkhorn_bf16, false);
        if (cfg.inline_vmoe) {
            (void)load(KN::kMoeActivePlanI32, vmoe.active_plan, false);
            (void)load(KN::kVmoeF8, vmoe.vmoe_f8, false);
        }
        return true;
    }
    bool matrix_attn_kernels() {
        if (!cfg.batched_mme_attn) return true;
        const auto load_gather = [&](const KernelFile& from, std::string* err) {
            std::string kerr;
            if (find_or_load_kernel(r, from.name, kbank.kv_gather_bf16, r.direct_decode_live.loaded_kernels, kerr)) return true;
            if (err != nullptr) *err = kerr;
            return false;
        };
        (void)attention::load_gather(M::gather_kernel(), M::fast_gather(), kbank.kv_gather_vectors, load_gather, nullptr);
        // Required with BANZ_ATTN_SOFTMAX4=1: the switch asked for this kernel, so a failed load says why.
        const bool softmax = load(banz::attn_softmax_kernel(), kbank.mme_dsa_softmax_bf16, banz::attn_softmax4_on());
        (void)load(KN::kMmePrefillFlashSink, kbank.mme_prefill_flash_sink, false);
        auto by_name = loader();
        return M::load_slot_lists(by_name, kbank) && softmax;
    }
    bool pingpong_kernels() {
        if (!cfg.ep4_pingpong || dims.moe_tp_sharded) return true;
        auto by_name = loader();
        return M::load_pingpong(by_name, cfg, dims, r.guests != nullptr, kbank.shared_mid_f8, pingpong, why);
    }

    // 2. The PoT per-channel `c_code` / `c_scale` table of every layer's routed experts of this rank.
    bool expert_scales() {
        const uint32_t n = dims.rank_experts(), inter = dims.rank_moe_inter();
        std::vector<typename M::Scales::LayerScaleSource> sources(dims.num_layers);
        for (uint32_t li = 0u; li < dims.num_layers; ++li) {
            auto& src     = sources[li];
            src.layer_idx = static_cast<int32_t>(li);
            src.up_scale_vas.resize(size_t(2u * n), 0ULL);
            src.dn_scale_vas.resize(size_t(n), 0ULL);
            for (uint32_t l = 0u; l < n; ++l) {
                const std::string gid = std::to_string(dims.expert_id(r.rank, l));
                const std::string e   = M::expert_prefix(li) + gid + ".";
                const uint64_t    s1 = va_of(r.addrs.sources, e + "w1.scale"), s3 = va_of(r.addrs.sources, e + "w3.scale"),
                               s2 = va_of(r.addrs.sources, e + "w2.scale");
                if (s1 == 0ULL || s3 == 0ULL || s2 == 0ULL) {
                    return no("missing routed expert FP4 scale VA at L" + std::to_string(li) + " e=" + gid);
                }
                src.up_scale_vas[2u * l]      = s1;
                src.up_scale_vas[2u * l + 1u] = s3;
                src.dn_scale_vas[l]           = s2;
            }
            if (r.guests != nullptr) experts::add_guest_scales(*r.guests, src.layer_idx, src.up_scale_vas, src.dn_scale_vas);
        }
        auto&       scales = r.direct_decode_live.fp8_scales;
        std::string serr;
        if (!scales.ensure_initialized(r.card.dev(), r.driver, r.cfg->elfs, n, dims.hidden_size, inter, sources, r.rank, &serr)) {
            return no("MoeChanScaleTable init failed: " + serr);
        }
        // The chains read an expert's codes as one dense U8 [2 x inter, E] tensor: w3's follow w1's with no gap.
        if (scales.w_up_code_stride != inter || scales.w2_k_blocks != inter / 32u) {
            return no("MoeChanScaleTable was not built at this rank's intermediate " + std::to_string(inter));
        }
        return true;
    }

    // 3. Every layer's `DirectDecodeLayerWeights` strictly from live session VAs (zero dummy VAs).
    bool layer_weights() {
        layers.resize(dims.num_layers);
        for (uint32_t li = 0u; li < dims.num_layers; ++li) {
            direct::DirectDecodeLayerWeights& lw = layers[li];
            if (!M::dense_weights(r, li, oa_is_fp8, lw) || !cache_views(li, lw)) {
                return no("missing dense/hc/gate/kv VA on layer " + std::to_string(li));
            }
            M::param_weights(r, li, lw);
            if (!expert_weights(li, lw)) return false;
            if (!lw.valid()) return no("incomplete DirectDecodeLayerWeights on layer " + std::to_string(li));
        }
        return true;
    }
    // The FP4 weight & scale VAs of every routed expert this rank holds, evenly spaced or each on its own
    // (then patched in place via Host-ECB, with zero extra HBM).
    bool expert_weights(uint32_t li, direct::DirectDecodeLayerWeights& lw) {
        const int32_t  lid = static_cast<int32_t>(li);
        const uint32_t n = dims.rank_experts(), inter = dims.rank_moe_inter();
        const auto&    scales = r.direct_decode_live.fp8_scales;
        lw.expert_start_idx = dims.expert_id(r.rank, 0u);
        lw.local_n_experts  = n;
        lw.fp4_cc13_va      = scales.w1_code_va(lid, 0u);
        lw.fp4_cs13_va      = scales.up_scale_va(lid, 0u);
        lw.fp4_cc2_va       = scales.w2_code_va(lid, 0u);
        lw.fp4_cs2_va       = scales.w2_scale_va(lid, 0u);
        const uint32_t found = find_expert_tables(r, M::expert_prefix(li), n,
                                                  [&](uint32_t l) { return dims.expert_id(r.rank, l); }, lw);
        if (found != n) return no("missing FP4 expert tensor at L" + std::to_string(li) + " l=" + std::to_string(found));
        note_expert_spacing(lw, n, true, uint64_t(inter) * (dims.hidden_size / 2ULL), uint64_t(inter) * (dims.hidden_size / 32ULL));
        return true;
    }
    bool cache_views(uint32_t li, direct::DirectDecodeLayerWeights& lw) const {
        const auto of_layer = [li](const auto& views) {
            return std::find_if(views.begin(), views.end(), [li](const auto& v) { return v.layer == static_cast<int32_t>(li); });
        };
        const auto kv = of_layer(r.views.kv);
        if (kv == r.views.kv.end()) return false;
        lw.kv_ring  = std::max<uint32_t>(1u, kv->ring);
        lw.kv_slots = std::max<uint32_t>(1u, kv->slots);
        // The page slots scale `kv->pool_rows` to `slots * rows_per_slot`, so divide by `kv->slots`
        // to get one chat slot's element stride.
        lw.kv_slot_elem_stride = (kv->slots > 1u) ? ((kv->pool_rows / kv->slots) * kv->kv_row) : (kv->kv_row * lw.kv_ring);
        lw.win_kv_base_va      = kv->cache_va;
        lw.comp_kv_base_va     = kv->pool_va;
        if (const auto tail = of_layer(r.views.tails); tail != r.views.tails.end()) {
            lw.comp_kv_state_va = tail->kv_state_va;
            lw.comp_sc_state_va = tail->score_state_va;
        }
        return true;
    }

    // 4. The workspace slab in HBM and the host side of the route read.
    // Keys a row of the matrix attention: `M::kAttnKeysEnv` when it is a valid step, else by the lists' width.
    uint32_t matrix_attn_keys() const {
        if (!cfg.batched_mme_attn || !r.cfg->split || !kbank.mme_attn_complete()) return 0u;
        if (const char* text = std::getenv(M::kAttnKeysEnv); text != nullptr && text[0] != '\0') {
            char*               end  = nullptr;
            const unsigned long keys = std::strtoul(text, &end, 10);
            if (end != text && *end == '\0' && keys >= direct::kDdMmeAttnKeyStep && keys <= direct::kDdMmeAttnMaxKeys &&
                (keys % direct::kDdMmeAttnKeyStep) == 0ul) {
                return static_cast<uint32_t>(keys);
            }
        }
        uint32_t width = 0u;
        for (const auto& kv : r.views.kv) width = std::max(width, kv.list_width);
        return width > 0u ? direct::DdMmeAttnShape::select_key_bucket(width) : direct::kDdMmeAttnLongKeys;
    }
    void workspace_rooms(RoomList& slab) {
        const uint64_t R = max_r, H = dims.hidden_size, sets = dims.route_sets();
        slab.add_all({{R * dims.hc_mult * H * 2ULL, &ws.x_res_va},   {R * 24ULL * 4ULL, &ws.hc_raw_mixes_va},
                      {R * 4ULL, &ws.hc_ms_va},                      {R * 4ULL * 4ULL, &ws.pre_mix_va},
                      {R * 4ULL * 4ULL, &ws.attn_hc_pre_va},         {R * 4ULL * 4ULL, &ws.attn_hc_post_va},
                      {R * 16ULL * 4ULL, &ws.attn_hc_comb_va},       {R * 4ULL * 4ULL, &ws.ffn_hc_post_va},
                      {R * 16ULL * 4ULL, &ws.ffn_hc_comb_va},        {R * 4ULL, &ws.rope_pos_va},
                      {R * 4ULL, &ws.kv_pos_va},                     {R * 4ULL, &ws.row_slots_va},
                      {R * 4ULL, &ws.is_image_va},                   {R * dims.window_buf_cap * 2ULL, &ws.win_mask_va},
                      {R * dims.comp_tile_w * 2ULL, &ws.comp_mask_r1_va}, {R * dims.comp_tile_w * 2ULL, &ws.comp_mask_r2_va},
                      {R * H, &ws.ffn_x_fp8_va},                     {R * 4ULL, &ws.ffn_x_scale_va},
                      {R * H * 2ULL, &ws.se_out_hbm_va},             {R * 4ULL, &ws.se_hs_hbm_va},
                      {R * dims.topk * 4ULL, &ws.topk_idx_va},       {R * dims.topk * 4ULL, &ws.topk_w_va}});
        // Route publish block: tile counts, cap=8 tile table, cap=32 tile table, back to back (see `kDdRoute*`).
        // A TP4-sharded rank plans four route sets, each with tables of its own behind set 0's (one set on EP4).
        slab.add_all({{kDdRouteCountsBytes, &ws.dev_route_meta_va},
                      {sets * kDdRouteMetaCap8Bytes, &ws.rmw_meta_cap8_va},
                      {sets * kDdRouteMetaCap32Bytes, &ws.rmw_meta_cap32_va},
                      {sets * direct::dd_route_w_table_bytes(direct::kDirectDecodeCapSmall, dims.local_experts), &ws.rmw_w_cap8_va},
                      {sets * direct::dd_route_w_table_bytes(direct::kDirectDecodeCapLarge, direct::kDirectDecodeMaxM32Slots), &ws.rmw_w_cap32_va},
                      {R * H * 4ULL, &ws.comm_acc_f32_va},
                      {R * H * 2ULL, &ws.comm_tx_hbm_va},
                      {R * H * 2ULL, &ws.comm_rx_hbm_va},
                      {R * dims.hc_mult * 4ULL, &ws.zero_post_va}});
        if (attn_keys == 0u) return;
        const uint64_t list_bytes = R * attn_keys * sizeof(int32_t);
        slab.add_all({{list_bytes, &ws.dd_mme_attn_pb_va}, {list_bytes, &ws.dd_mme_attn_sl_va},
                      {R * (attn_keys / 32u) * sizeof(uint32_t), &ws.dd_mme_attn_mask_va}});
    }
    bool workspace() {
        auto& live = r.direct_decode_live;
        max_r      = std::min<uint32_t>(cfg.max_rows, std::max<uint32_t>(direct::kDirectDecodeFewRows, r.max_bucket));
        attn_keys  = matrix_attn_keys();
        RoomList slab(256u, 256u);
        workspace_rooms(slab);
        std::string err;
        live.ws_slab = r.card.dev().alloc_hbm(slab.bytes(), &err);
        if (!live.ws_slab.valid()) return no("workspace HBM alloc failed: " + err);
        slab.place(live.ws_slab.dev_va);
        const auto& rope    = r.views.rope;
        ws.rope_base_tab_va = rope[0].va;
        ws.rope_yarn_tab_va = (rope.size() > 1u && rope[1].va != 0ULL) ? rope[1].va : rope[0].va;
        if (attn_keys > 0u) ws.dd_mme_attn_max_keys = live.mme_attn_keys_per_row = attn_keys;
        // Zero `comm_acc_f32` and `zero_post_va` once at boot (Mode 2 zeroes `comm_acc_f32` each layer), and
        // the route counts block, so the ABI tag word only ever holds what this boot's route kernel wrote.
        const std::vector<uint8_t> zeros(size_t(max_r) * dims.hidden_size * 4u, 0u);
        return (r.card.put(ws.comm_acc_f32_va, zeros.data(), zeros.size(), err) &&
                r.card.put(ws.dev_route_meta_va, zeros.data(), kDdRouteCountsBytes, err) &&
                r.card.put(ws.zero_post_va, zeros.data(), size_t(max_r) * dims.hc_mult * 4u, err)) ||
               no("zero workspace buffers failed: " + err);
    }
    // 32 KiB PCIe-coherent host mailbox mirroring the route publish block (`kDdRoute*`):
    //   +0     : route tile counts {n_cap8 | n_used, n_cap32 | total_rows} (2 x 4 B)
    //   +256   : rmw_meta_cap8  (9 * 96 * 4 = 3,456 B -> local_eid lookup for Host-ECB patching)
    //   +3840  : rmw_meta_cap32 (33 * 96 * 4 = 12,672 B -> local_eid lookup of the cap=32 tier on R>=24)
    bool route_mailbox() {
        std::string err;
        auto&       mailbox = r.direct_decode_live.mailbox;
        if (!mailbox.open(r.card.dev(), kDdRouteMailboxBytes, 0u, HugeHint::Never, err)) {
            return no("route read buffer: " + err);
        }
        uint8_t* const at          = mailbox.at(0u);
        ws.host_rmw_meta_cap8_ptr  = reinterpret_cast<const volatile int32_t*>(at + kDdRouteMetaCap8Off);
        ws.host_rmw_meta_cap32_ptr = reinterpret_cast<const volatile int32_t*>(at + kDdRouteMetaCap32Off);
        return true;
    }

    // 5. The buckets and their Gaudi 2 MME templates (strictly BF16 for MLA QK/PV).
    bool pick_buckets() {
        const bool sums = r.roce_ksob.ready() && r.roce_ksob.bf16_wire_ready();
        for (uint32_t rows : M::kBuckets) {
            if (sums && rows <= max_r) buckets.push_back(rows);
        }
        return !buckets.empty() || no("no eligible decode buckets with ready RoCE kSob BF16");
    }
    bool templates() {
        using mme::fp8_shape;
        constexpr auto kSram = ::ge::MmeMemorySpace::SRAM;
        const uint32_t H = dims.hidden_size, inter = dims.rank_moe_inter();
        std::string    err;
        direct::DirectDecodeMmeBank moe{};  // the RMW-MoE templates of both tiers, the same in every bucket
        if (!mme::build_all({{fp8_shape(8u, H, 2u * inter), kSram, kSram, kSram, &moe.moe_w13_cap8},
                                         {fp8_shape(8u, inter, H), kSram, kSram, kSram, &moe.moe_w2_cap8},
                                         {fp8_shape(32u, H, 2u * inter), kSram, kSram, kSram, &moe.moe_w13_cap32},
                                         {fp8_shape(32u, inter, H), kSram, kSram, kSram, &moe.moe_w2_cap32}}, &err)) {
            return no("RMW-MoE MME template compile failed at intermediate " + std::to_string(inter) + ": " + err);
        }
        for (uint32_t rows : buckets) {
            direct::DirectDecodeMmeBank bank = moe;
            if (!bucket_templates(rows, bank, err)) {
                return no("MME template compile failed for bucket R=" + std::to_string(rows) + ": " + err);
            }
            matrix_attn_templates(rows, bank);
            banks.emplace(rows, std::move(bank));
        }
        return true;
    }
    bool bucket_templates(uint32_t rows, direct::DirectDecodeMmeBank& bank, std::string& err) const {
        using mme::fp8_shape;
        using mme::bf16_shape;
        constexpr auto kHbm = ::ge::MmeMemorySpace::HBM, kSram = ::ge::MmeMemorySpace::SRAM;
        constexpr auto kBf16 = ::ge::MmeDType::BF16, kFp32 = ::ge::MmeDType::FP32;
        const uint32_t H = dims.hidden_size, heads = dims.num_local_heads, head = dims.head_dim, groups = dims.o_local_groups;
        auto oa = oa_is_fp8 ? fp8_shape(rows, dims.o_group_in, dims.o_lora_rank, groups)
                            : bf16_shape(rows, dims.o_group_in, dims.o_lora_rank, kBf16, groups);
        oa.batch_interleaved = groups > 1u && rows > 1u;
        const auto qk = [&](uint32_t keys) { return bf16_shape(heads, head, keys, kBf16, rows, 1u); };
        const auto pv = [&](uint32_t keys) { return bf16_shape(heads, keys, head, kFp32, rows, 0u); };
        if (!mme::build_all(
                {{fp8_shape(rows, H, dims.qa_kv_dim), kSram, kHbm, kSram, &bank.qkv_a},
                 {fp8_shape(rows, dims.q_lora_rank, dims.qb_dim), kSram, kHbm, kSram, &bank.q_b},
                 {oa, kSram, kHbm, kSram, oa_is_fp8 ? &bank.o_a : &bank.o_a_bf16},
                 {fp8_shape(rows, dims.wob_in, H), kSram, kHbm, kSram, &bank.o_b},
                 {fp8_shape(rows, H, 2u * dims.shared_inter), kHbm, kHbm, kSram, &bank.shared_up},
                 {fp8_shape(rows, dims.shared_inter, H), kSram, kHbm, kHbm, &bank.shared_down},
                 {bf16_shape(rows, H, dims.num_routed_experts, kFp32), kSram, kHbm, kSram, &bank.router_bf16},
                 {qk(dims.window_buf_cap), kSram, kHbm, kSram, &bank.mla_qk_w256_bf16},
                 {pv(dims.window_buf_cap), kSram, kHbm, kSram, &bank.mla_pv_w256_bf16},
                 {qk(dims.comp_tile_w), kSram, kHbm, kSram, &bank.mla_qk_w512_bf16},
                 {pv(dims.comp_tile_w), kSram, kHbm, kSram, &bank.mla_pv_w512_bf16}}, &err)) {
            return false;
        }
        auto mix = residual::compile_stream_mix_template(24u, dims.hc_mult * H, rows, &err);
        if (mix.has_value()) bank.hc_proj_bf16 = std::move(*mix);
        return mix.has_value();
    }
    // Optional batched MME paged-attention BGEMMs: a bucket without them keeps
    // the TPC's paged attention.
    void matrix_attn_templates(uint32_t rows, direct::DirectDecodeMmeBank& bank) {
        if (attn_keys == 0u || rows < direct::kDdMmeAttnMinRows || !direct::DdMmeAttnShape::is_bucket(rows)) return;
        constexpr auto                 kSram = ::ge::MmeMemorySpace::SRAM;
        direct::DirectDecodeAttnSramLayout tiles{};
        direct::DdMmeAttnShape             shape{};
        if (!direct::DirectDecodeAttnSramLayout::build(r.card.dev().sram_base_addr(), r.card.dev().sram_size_bytes(), rows, dims,
                                                   tiles, nullptr, /*with_ffn_x_q32=*/false) ||
            !direct::DdMmeAttnShape::plan(dims.mme_attn, rows, attn_keys, direct::DdMmeAttnSramLayout::free_after(tiles), shape)) {
            return;
        }
        ::ge::MmeDescriptorTemplate qk{}, pv{};
        std::string                 err;
        if (mme::build_all({{shape.qk_key(), kSram, kSram, kSram, &qk}, {shape.pv_key(), kSram, kSram, kSram, &pv}}, &err)) {
            bank.dd_mme_attn_keys = attn_keys;
            bank.dd_mme_attn_qk   = std::move(qk);
            bank.dd_mme_attn_pv   = std::move(pv);
        } else if (r.rank == 0u) {
            std::fprintf(stderr,
                         "[WARN] %s direct_decode: batched MME attn BGEMM declined for R=%u K=%u (%s); "
                         "keeping TPC paged attn\n",
                         M::kTag, rows, attn_keys, err.c_str());
        }
    }

    // 6. The engine over the live card, its sums over RoCE kSob BF16 and its route read, and the Host-ECB chains.
    bool engine() {
        direct::DirectDecodeRoceArFn sum = [&r = r](uint64_t src_va, uint64_t dst_va, size_t elems, std::string* e) {
            return r.roce_ksob.allreduce_bf16(src_va, dst_va, elems, /*timeout_ms=*/30000.0, e);
        };
        direct::DirectDecodeBackend backend = direct::DirectDecodeBackend::from_direct_scal_card(r.card.dev());
        // The sums' `prepare_bank_for_submit` orders every doorbell behind compute0 work already
        // submitted on this card (hardware `pre_sig` fence, else its own `wait_chain`), and the kSob wire is the
        // only AllReduce bound here, so the engine does not drain ahead of it.
        backend.collective_orders_after_chains = true;
        const uint64_t to   = r.direct_decode_live.mailbox.dev_va, from = ws.dev_route_meta_va;
        auto*          host = static_cast<uint8_t*>(r.direct_decode_live.mailbox.host);
        // Route read: ONE PDMA D2H of the route publish block head into the host mailbox.
        if (to != 0ULL && host != nullptr && from != 0ULL) {
            backend.read_route_meta_fn = [&r = r, to, host, from](const chain::CountedRead& rq,
                                                                  chain::LayerCounts& out, std::string* e) {
                if (!r.card.dev().memcpy_d2h(to, from, dd_route_read_bytes(rq), nullptr, e)) return false;
                chain::parse_layer_counts(host, rq.sets, out);
                return true;
            };
        }
        std::string err;
        return r.direct_decode.init_multi_bucket(cfg, dims, backend, kbank, banks, layers, ws, std::move(sum), buckets, r.rank, &err) ||
               no(err.empty() ? "DirectDecodeEngine init failed" : err);
    }

    void log() const {
        const auto* bs0 = r.direct_decode.bucket_state(buckets.front());
        std::fprintf(stderr,
                     "[INFO] %s direct_decode: initialized (world=%u, moe=%s %ux%u, shared=replicated %u, max_rows=%u, "
                     "buckets=%zu, ws=%.2f MiB, fp4=%s, oa=%s, fast_ar=%d, roce_ksob_bf16=%d, "
                     "mme_attn_k=%u, ondev_kl=%d, fused_tpc=%d, fused_sink=%d, late_sh=%d)\n",
                     M::kTag, M::kWorld, dims.moe_tp_sharded ? "tp4_sharded" : "ep4", dims.rank_experts(), dims.rank_moe_inter(),
                     dims.shared_inter, max_r, buckets.size(),
                     double(r.direct_decode_live.ws_slab.bytes) / double(1ULL << 20u),
                     (bs0 != nullptr && bs0->use_per_expert_fp4) ? "per_expert_bnzw" : "contiguous",
                     oa_is_fp8 ? "fp8" : "bf16", shm_sum_ready(r) ? 1 : 0,
                     (r.roce_ksob.ready() && r.roce_ksob.bf16_wire_ready()) ? 1 : 0, attn_keys,
                     kbank.dd_kv_keylist.valid() ? 1 : 0, cfg.fused_tpc_ops ? 1 : 0, cfg.fused_sinkhorn ? 1 : 0,
                     cfg.late_shared ? 1 : 0);
    }
};

// Starts the direct decode of a rank, or says why it stays off (keep_refusal: the start is refused).
template <class M>
void start_direct_decode(typename M::Rank& r, bool setup_ok) {
    if (!M::on()) return;
    auto& live = r.direct_decode_live;
    live.clear(r.card.dev(), r.direct_decode);
    DirectStart<M> s{r};
    if (!s.start(setup_ok)) return decline_direct_decode<M>(r, s.layout_ok, s.why.empty() ? "init declined" : s.why);

    live.ready = true;
    const bool copies = s.pingpong.copies;
    if (s.cfg.ep4_pingpong) attach_direct_decode_ep4_pingpong<M>(r, s.dims, std::move(s.pingpong));
    if (copies && !live.ep4_pp_on) {  // the other cards would give this one experts it does not run
        live.keep_refusal = "BANZ_CORE_HOLDER_LIST: the few row expert chain with second copies is off on card " + std::to_string(r.rank);
    }
    if (const char* must = M::pingpong_must(); must != nullptr && !live.ep4_pp_on) {
        return decline_direct_decode<M>(r, s.layout_ok, must);
    }
    if (s.cfg.inline_vmoe) attach_direct_decode_vmoe<M>(r, s.dims, s.layers, std::move(s.vmoe));
    if (r.rank == 0u) s.log();
}

}  // namespace banz::core::session
