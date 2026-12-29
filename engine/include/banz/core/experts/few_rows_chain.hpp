// SPDX-License-Identifier: Apache-2.0
#pragma once
// The routed experts of a step of few rows, on the card, as three rows of the step's own chain: a planner row compacts
// the routed picks, one row runs the up projections with the gate and the route weights, one the down projections,
// straight from the packed FP4 weights in the card's memory. The host reads no route and drains nothing in between.
// Here: which experts a rank holds, one planner set's scratch, the weight windows the kernel reads by one stride, and
// the rows. Tensors and words stand in the order of few_rows_loop.hpp's launches.
// No model: sizes (`Dims`), addresses (`Workspace`, `LayerWeights`) and kernels are the caller's, read by field names.
#include "banz/core/chain/step_rows.hpp"
#include "banz/core/chain/tpc_tensor.hpp"
#include "banz/core/scalar.hpp"
#include "banz/hw_direct_scal.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace banz::core::experts::few_rows_chain {

using chain::RowGrid;
using chain::StepRows;
using rw = chain::RowTensors<false>;

inline constexpr uint32_t kDdVmoeMaxRows        = 16u;
inline constexpr uint32_t kDdVmoeMetaInts       = 64u;   // `kVmoeMetaInts`
inline constexpr uint32_t kDdVmoeMaxPlanExperts = 384u;  // what the planner kernel takes
inline constexpr uint32_t kDdVmoeMaxKernelK     = 8192u; // The FP8 MAC kernel's K ceiling
inline constexpr uint32_t kDdVmoeFlagLinearW    = 1u << 0;
inline constexpr uint32_t kDdVmoeFlagAccumY     = 1u << 1;
inline constexpr uint32_t kDdVmoeFlagQ32Act     = 1u << 2;
inline constexpr uint32_t kDdVmoeFlagMulWInMid  = 1u << 3;
inline constexpr uint32_t kDdVmoeFlagBalancedN  = 1u << 4;
inline constexpr uint32_t kDdVmoeFlagM1SplitRem = 1u << 5;
inline constexpr uint32_t kDdVmoeFlagFp8Mac     = 1u << 6;
inline constexpr uint32_t kDdVmoeFlagHotFp8     = 1u << 7;
inline constexpr uint32_t kDdVmoeWorkerShift    = 8u;
// SOB slots behind the FFN stage's: every planner launch, every Mode 0 and every Mode 1 share one each.
inline constexpr int32_t  kDdVmoeT6_Plan        = 6;
inline constexpr int32_t  kDdVmoeT7_Up          = 7;
inline constexpr int32_t  kDdVmoeT8_Down        = 8;

enum class DdVmoeLayoutKind : uint8_t {
    kEp4 = 0u, // 96 whole experts a rank (`e % 4 == rank`), intermediate 2304
    kTp4 = 1u, // All 384 experts on every rank, each sharded to intermediate 576
};

// Which routed experts a rank holds and how wide its slice of each is. The planner ELF takes at most 128
// local experts a launch, so a rank plans its experts in `groups()` strided sets of `group_experts()`: set g
// holds the experts `e % world == rank` (EP4, one set) or `e % 4 == g` (TP4, four sets, every rank alike).
struct DdVmoeLayout {
    DdVmoeLayoutKind kind    = DdVmoeLayoutKind::kEp4;
    uint32_t         n_local = 96u;
    uint32_t         inter   = 2304u;

    template <class Dims>
    static DdVmoeLayout ep4(const Dims& d) noexcept {
        return DdVmoeLayout{DdVmoeLayoutKind::kEp4, d.local_experts, d.moe_inter};
    }
    template <class Dims>
    static DdVmoeLayout tp4(const Dims& d) noexcept {
        return DdVmoeLayout{DdVmoeLayoutKind::kTp4, d.num_routed_experts,
                            d.moe_inter / std::max(1u, d.world_size)};
    }
    // The layout of the pack `d` describes.
    template <class Dims>
    static DdVmoeLayout of(const Dims& d) noexcept { return d.moe_tp_sharded ? tp4(d) : ep4(d); }
    // Every rank holds every expert under its own id (TP4), or the strided ones `e % world == rank` (EP4).
    constexpr bool     is_tp4() const noexcept { return kind == DdVmoeLayoutKind::kTp4; }
    constexpr uint32_t expert_stride() const noexcept { return is_tp4() ? 1u : 4u; }
    constexpr uint32_t expert_start(uint32_t rank) const noexcept { return is_tp4() ? 0u : rank; }
    constexpr uint32_t groups() const noexcept { return 1u; }
    constexpr uint32_t group_experts() const noexcept { return n_local / groups(); }
    constexpr const char* name() const noexcept { return kind == DdVmoeLayoutKind::kTp4 ? "tp4" : "ep4"; }
};

// The launch guard of the expert kernel (a refused launch writes nothing):
// SWZ-0x100 weights, K a multiple of 256 up to 8192, N a multiple of 32 (Mode 0) or 64 (Mode 1).
inline constexpr bool dd_vmoe_f8_accepts(uint32_t k, uint32_t n, bool mode1, bool is_swz) noexcept {
    return is_swz && k >= 256u && k <= kDdVmoeMaxKernelK && (k % 256u) == 0u && n > 0u &&
           (n % (mode1 ? 64u : 32u)) == 0u;
}

// Why the loaded ELFs cannot run `lay`, or nullptr when they can. `k_tail64` says the loaded Mode 1 takes a
// K that ends in a 64-wide tail (TP4's 576 = 2 x 256 + 64); a kernel built before that refuses the launch and must
// leave the flag false.
template <class Dims>
const char* dd_vmoe_layout_blocker(const DdVmoeLayout& lay, const Dims& d, bool is_swz, bool k_tail64) noexcept {
    if (!is_swz) return "the FP8 MAC kernel needs SWZ-0x100 MXFP4 weights";
    if (lay.n_local == 0u || lay.inter == 0u || (lay.n_local % lay.groups()) != 0u ||
        lay.group_experts() > kDdVmoeMaxPlanExperts) {
        return "the planner takes at most 128 local experts a launch";
    }
    if (!dd_vmoe_f8_accepts(d.hidden_size, lay.inter, /*mode1=*/false, is_swz)) {
        return "the up projection shape (K = hidden, N = intermediate) fails the kernel's launch guard";
    }
    const bool tail64 = k_tail64 && (lay.inter % 256u) == 64u && lay.inter <= kDdVmoeMaxKernelK;
    if (!tail64 && !dd_vmoe_f8_accepts(lay.inter, d.hidden_size, /*mode1=*/true, is_swz)) {
        return "the down projection K (intermediate) is not a multiple of 256: the expert kernel "
               "refuses the launch (needs an ELF with the 64-wide K tail)";
    }
    return nullptr;
}

// One planner set's HBM scratch (few_rows_loop.hpp's `VmoeScratchLayout`), `mid` rows padded to whole 256 B lines.
struct DdVmoeScratchLayout {
    uint64_t active_e_off   = 0ULL;
    uint64_t active_cnt_off = 0ULL;
    uint64_t active_tok_off = 0ULL;
    uint64_t active_w_off   = 0ULL;
    uint64_t meta_out_off   = 0ULL;
    uint64_t mid_off        = 0ULL;
    uint64_t total_bytes    = 0ULL;
    uint32_t max_slots      = 0u;
    uint32_t max_ae         = 0u;
    uint32_t mid_row_elems  = 0u; // BF16 elements between two (slot, expert) rows of `mid`

    static DdVmoeScratchLayout compute(uint32_t rows, uint32_t top_k, uint32_t group_experts,
                                       uint32_t inter) noexcept {
        DdVmoeScratchLayout s{};
        s.max_slots     = std::max(1u, rows);
        s.max_ae        = std::min(group_experts, std::max(1u, rows * top_k));
        s.mid_row_elems = static_cast<uint32_t>(scalar::align_up(inter, 128ULL));
        const uint64_t n = group_experts;
        uint64_t off = 0ULL;
        s.active_e_off   = off; off += scalar::align_up(n * sizeof(int32_t), 256ULL);
        s.active_cnt_off = off; off += scalar::align_up(n * sizeof(int32_t), 256ULL);
        s.active_tok_off = off; off += scalar::align_up(uint64_t(s.max_slots) * n * sizeof(int32_t), 256ULL);
        s.active_w_off   = off; off += scalar::align_up(uint64_t(s.max_slots) * n * sizeof(float), 256ULL);
        s.meta_out_off   = off; off += scalar::align_up(uint64_t(kDdVmoeMetaInts) * sizeof(int32_t), 256ULL);
        s.mid_off        = off;
        off += scalar::align_up(uint64_t(s.mid_row_elems) * s.max_slots * s.max_ae * sizeof(uint16_t), 256ULL);
        s.total_bytes    = off;
        return s;
    }
};

// HBM scratch one rank needs for `rows`-row buckets of `lay`: one planner-set slab per set, back to back.
inline uint64_t dd_vmoe_scratch_bytes(const DdVmoeLayout& lay, uint32_t rows, uint32_t top_k) noexcept {
    return DdVmoeScratchLayout::compute(rows, top_k, lay.group_experts(), lay.inter).total_bytes * lay.groups();
}

// One layer's MXFP4 routed expert weights as the Vector-MoE kernels read them (dim 0 fastest, SWZ-0x100):
//   up_w U8 [H/2, inter, 2, n_local] (w1, w3), up_sc U8 [H/32, inter, 2, n_local],
//   dn_w U8 [inter/2, H, 1, n_local] (w2),     dn_sc U8 [inter/32, H, 1, n_local].
struct DdVmoeWindows {
    ::ge::BlockTpcTensor up_w{};
    ::ge::BlockTpcTensor up_sc{};
    ::ge::BlockTpcTensor dn_w{};
    ::ge::BlockTpcTensor dn_sc{};
    bool                 hot_fp8_on = false;
    ::ge::BlockTpcTensor hot_map{};
    ::ge::BlockTpcTensor up_hot_w{};
    ::ge::BlockTpcTensor up_hot_cs{};
    ::ge::BlockTpcTensor dn_hot_w{};
    ::ge::BlockTpcTensor dn_hot_cs{};

    bool valid() const noexcept {
        const auto there = [](const ::ge::BlockTpcTensor& t) { return chain::tpc_tensor_va(t) != 0ULL; };
        return there(up_w) && there(up_sc) && there(dn_w) && there(dn_sc);
    }
};

// What a session hands its engine to run the routed experts on card. `Kernel`: a loaded kernel (hbm_va, code_hash,
// small_vlm, valid()).
template <class Kernel>
struct DdVmoeBinding {
    Kernel                     active_plan;            // the planner (7 tensors, 5 words)
    Kernel                     vmoe_f8;                // the experts (12 tensors, 4 words)
    DdVmoeLayout               layout{};
    bool                       weights_swz   = true;
    bool                       f8_k_tail64   = false;  // the loaded Mode 1 takes K % 256 == 64
    uint64_t                   scratch_va    = 0ULL;   // zeroed HBM slab
    uint64_t                   scratch_bytes = 0ULL;
    std::vector<DdVmoeWindows> layers;                 // one a layer

    bool kernels_loaded() const noexcept { return active_plan.valid() && vmoe_f8.valid(); }
};

// The uniform 4D window over `parts` matrices of every local expert: `part_vas[l * parts + p]` must sit at
// `base + p * part_stride + l * expert_stride` (the kernels index experts by one stride).
inline bool dd_vmoe_uniform_window(const std::vector<uint64_t>& part_vas, uint32_t row_bytes, uint32_t n_rows,
                                   uint32_t parts, uint32_t n_local, ::ge::BlockTpcTensor& out, std::string* err) {
    auto fail = [err](const char* why) {
        if (err != nullptr) *err = why;
        return false;
    };
    if (parts == 0u || parts > 2u || n_local == 0u || part_vas.size() != size_t(parts) * n_local) {
        return fail("vmoe weights: unexpected matrix count");
    }
    const uint64_t mat_bytes = uint64_t(row_bytes) * n_rows;
    const uint64_t base      = part_vas[0];
    if (base == 0ULL) return fail("vmoe weights: zero base VA");
    const uint64_t p1 = (parts > 1u) ? part_vas[1] : (base + mat_bytes);
    const uint64_t l1 = (n_local > 1u) ? part_vas[parts] : (base + (p1 - base) * parts);
    if (p1 < base || l1 < base) return fail("vmoe weights: descending matrix or expert VAs");
    const uint64_t s2 = p1 - base;
    const uint64_t s3 = l1 - base;
    if (s2 < mat_bytes || s3 < s2 * (parts - 1u) + mat_bytes) return fail("vmoe weights: overlapping strides");
    if (s2 > 0xFFFFFFFFULL || s3 > 0xFFFFFFFFULL) return fail("vmoe weights: expert stride exceeds 32 bits");
    for (uint32_t l = 0u; l < n_local; ++l) {
        for (uint32_t p = 0u; p < parts; ++p) {
            if (part_vas[size_t(l) * parts + p] != base + uint64_t(p) * s2 + uint64_t(l) * s3) {
                return fail("vmoe weights: non-uniform expert spacing (the kernels need one expert stride)");
            }
        }
    }
    out = chain::tpc_tensor_4d_strided(base, ::ge::kTpcDtUint8, row_bytes, n_rows, parts, n_local, row_bytes,
                                        static_cast<uint32_t>(s2), static_cast<uint32_t>(s3));
    return true;
}

// The Vector-MoE weight windows of one layer for `lay`, from the engine's own expert VAs (contiguous `w1 || w3`
// packs or the per-expert `.bnzw` tables): every expert the rank holds, `lay.inter` wide.
template <class LayerWeights, class Dims>
bool build_vmoe_layer_weights(const LayerWeights& lw, const Dims& d, const DdVmoeLayout& lay, DdVmoeWindows& out,
                              std::string* err = nullptr) {
    const uint32_t H = d.hidden_size, I = lay.inter, E = lw.local_n_experts;
    if (E == 0u || E > lw.w1_pk_va.size() || E != lay.n_local) {
        if (err != nullptr) {
            *err = "vmoe weights: local expert count outside [1, 96] (EP4) or not the " +
                   std::to_string(lay.n_local) + " experts of the " + lay.name() + " layout";
        }
        return false;
    }
    std::vector<uint64_t> up_w(size_t(E) * 2u), up_sc(size_t(E) * 2u), dn_w(E), dn_sc(E);
    for (uint32_t l = 0u; l < E; ++l) {
        if (lw.fp4_contiguous_w13) {
            const uint64_t w13 = lw.fp4_w13_stride ? lw.fp4_w13_stride : uint64_t(H / 2u) * (2u * I);
            const uint64_t s13 = lw.fp4_s13_stride ? lw.fp4_s13_stride : uint64_t(H / 32u) * (2u * I);
            const uint64_t w2  = lw.fp4_w2_stride ? lw.fp4_w2_stride : uint64_t(I / 2u) * H;
            const uint64_t s2  = lw.fp4_s2_stride ? lw.fp4_s2_stride : uint64_t(I / 32u) * H;
            up_w[l * 2u]       = lw.fp4_pk13_va + l * w13;
            up_w[l * 2u + 1u]  = up_w[l * 2u] + uint64_t(H / 2u) * I;
            up_sc[l * 2u]      = lw.fp4_st13_va + l * s13;
            up_sc[l * 2u + 1u] = up_sc[l * 2u] + uint64_t(H / 32u) * I;
            dn_w[l]            = lw.fp4_pk2_va + l * w2;
            dn_sc[l]           = lw.fp4_st2_va + l * s2;
        } else {
            up_w[l * 2u]       = lw.w1_pk_va[l];
            up_w[l * 2u + 1u]  = lw.w3_pk_va[l];
            up_sc[l * 2u]      = lw.w1_st_va[l];
            up_sc[l * 2u + 1u] = lw.w3_st_va[l];
            dn_w[l]            = lw.w2_pk_va[l];
            dn_sc[l]           = lw.w2_st_va[l];
        }
    }
    return dd_vmoe_uniform_window(up_w, H / 2u, I, 2u, E, out.up_w, err) &&
           dd_vmoe_uniform_window(up_sc, H / 32u, I, 2u, E, out.up_sc, err) &&
           dd_vmoe_uniform_window(dn_w, I / 2u, H, 1u, E, out.dn_w, err) &&
           dd_vmoe_uniform_window(dn_sc, I / 32u, H, 1u, E, out.dn_sc, err);
}

// The EP4 windows (whole experts, every fourth one a rank).
template <class LayerWeights, class Dims>
bool build_vmoe_ep4_layer_weights(const LayerWeights& lw, const Dims& d, DdVmoeWindows& out,
                                  std::string* err = nullptr) {
    return build_vmoe_layer_weights(lw, d, DdVmoeLayout::ep4(d), out, err);
}

// The same windows with `rows` more records behind the rank's own (guest_records.hpp: second copies at the same stride).
inline void add_window_rows(DdVmoeWindows& w, uint32_t rows) noexcept {
    for (::ge::BlockTpcTensor* t : {&w.up_w, &w.up_sc, &w.dn_w, &w.dn_sc}) t->dim_3_size += rows;
}

struct DdVmoeGroupTensors {
    ::ge::BlockTpcTensor active_e, active_cnt, active_tok, active_w, meta, mid;
    ::ge::BlockTpcTensor hot_map, hot_w, hot_cs; // Unread without the hot-bank flag; bound as the StepExecutor does
};

inline DdVmoeGroupTensors dd_vmoe_group_tensors(uint64_t slab_va, const DdVmoeScratchLayout& sl,
                                                uint32_t group_experts, uint32_t inter) noexcept {
    DdVmoeGroupTensors t{};
    t.active_e   = chain::tpc_tensor_1d(slab_va + sl.active_e_off, ::ge::kTpcDtInt32, group_experts);
    t.active_cnt = chain::tpc_tensor_1d(slab_va + sl.active_cnt_off, ::ge::kTpcDtInt32, group_experts);
    t.active_tok = chain::tpc_tensor_2d(slab_va + sl.active_tok_off, ::ge::kTpcDtInt32, sl.max_slots, group_experts);
    t.active_w   = chain::tpc_tensor_2d(slab_va + sl.active_w_off, ::ge::kTpcDtFp32, sl.max_slots, group_experts);
    t.meta       = chain::tpc_tensor_1d(slab_va + sl.meta_out_off, ::ge::kTpcDtInt32, kDdVmoeMetaInts);
    t.mid        = chain::tpc_tensor_3d_strided(slab_va + sl.mid_off, ::ge::kTpcDtBf16, inter, sl.max_slots,
                                                 sl.mid_row_elems, sl.max_ae, sl.mid_row_elems * sl.max_slots);
    t.hot_map    = chain::tpc_tensor_1d(slab_va, ::ge::kTpcDtInt32, 1u);
    t.hot_w      = chain::tpc_tensor_4d(slab_va, ::ge::kTpcDtFp8_143, 1u, 1u, 1u, 1u);
    t.hot_cs     = chain::tpc_tensor_3d(slab_va, ::ge::kTpcDtFp32, 1u, 1u, 1u);
    return t;
}

// The facts the three Vector-MoE rows share.
template <class Kernel, class Dims, class Workspace>
struct VmoeRows {
    const DdVmoeBinding<Kernel>& b;
    const DdVmoeWindows&         vw;
    const Dims&                  d;
    const Workspace&             ws;
    DdVmoeScratchLayout          sl;
    DdVmoeGroupTensors           gt;
    uint32_t                     rows, n_tpc;

    // The hot bank's three tensors: this side's own, or the unread stand-ins.
    std::vector<::ge::BlockTpcTensor> with_hot(std::vector<::ge::BlockTpcTensor> t, const ::ge::BlockTpcTensor& w,
                                               const ::ge::BlockTpcTensor& cs) const {
        const bool on = vw.hot_fp8_on;
        t.insert(t.end(), {on ? vw.hot_map : gt.hot_map, on ? w : gt.hot_w, on ? cs : gt.hot_cs});
        return t;
    }
    uint32_t flags(uint32_t own, bool by_worker) const noexcept {
        return own | kDdVmoeFlagMulWInMid | kDdVmoeFlagFp8Mac | (vw.hot_fp8_on ? kDdVmoeFlagHotFp8 : 0u) |
               (by_worker ? (kDdVmoeFlagBalancedN | (n_tpc << kDdVmoeWorkerShift)) : 0u);
    }
};

// The planner (7 tensors, 5 words) on one engine: TPC 0, or one the step leaves free.
template <class Rows>
uint32_t vmoe_plan_row(StepRows& r, const Rows& v, uint32_t rank, bool disjoint_cores, uint32_t after) {
    const DdVmoeLayout& lay  = v.b.layout;
    const uint32_t      free = v.rows <= 6u ? 19u : v.rows <= 8u ? 1u : 0u;
    return r.tpc(v.b.active_plan,
                 {rw::i32(v.ws.topk_idx_va, v.d.topk, v.rows), rw::fp32(v.ws.topk_w_va, v.d.topk, v.rows), v.gt.active_e,
                  v.gt.active_cnt, v.gt.active_tok, v.gt.active_w, v.gt.meta},
                 {v.rows, v.d.topk, lay.n_local, lay.is_tp4() ? 0u : rank, lay.is_tp4() ? 1u : v.d.world_size},
                 RowGrid::each(1u), after,
                 {.slot = kDdVmoeT6_Plan, .start = static_cast<int32_t>(disjoint_cores ? free : 0u)});
}

// The expert kernel's Mode 0 (12 tensors, 4 words): up projections + SwiGLU * route weight + per-32 act_quant
// into `mid`. The flat (expert, 128-column) partition runs on all widths >= 128 (including TP4's 576 = 18 tiles).
template <class Rows>
uint32_t vmoe_up_row(StepRows& r, const Rows& v, uint64_t x_q32_va, uint32_t after) {
    const uint32_t tiles = v.b.layout.inter / 32u;
    const bool     flat  = v.n_tpc > 0u && v.n_tpc <= 255u && tiles >= 4u && v.b.layout.n_local <= kDdVmoeMaxPlanExperts;
    RowGrid        g     = RowGrid::each(flat ? v.n_tpc : tiles, flat ? 1u : v.sl.max_ae);
    if (!flat && (tiles % 4u) != 0u) {
        g.box = {4u, 1u, 1u}; // Whole 256 B lines of a padded `mid` row a box: no two TPCs share a line
    } else if (!flat) {
        g.box = {tiles >= v.n_tpc ? (scalar::ceil_div_or_0(tiles, v.n_tpc) + 3u) & ~3u : 4u, v.sl.max_ae, 1u};
    }
    return r.tpc(v.b.vmoe_f8,
                 v.with_hot({rw::bf16(x_q32_va, v.d.hidden_size, v.rows), v.vw.up_w, v.vw.up_sc, v.gt.active_e, v.gt.active_cnt,
                             v.gt.active_tok, v.gt.active_w, v.gt.meta, v.gt.mid}, v.vw.up_hot_w, v.vw.up_hot_cs),
                 {0u /*mode 0*/, v.rows, v.flags(kDdVmoeFlagQ32Act, flat), v.d.swiglu_limit}, g, after,
                 {.slot = kDdVmoeT7_Up});
}

// The expert kernel's Mode 1 (12 tensors, 4 words): down projections of `mid` into the FP32 partial `y`, from zero.
template <class Rows>
uint32_t vmoe_down_row(StepRows& r, const Rows& v, uint32_t after) {
    const uint32_t tiles    = v.d.hidden_size / 64u;
    const bool     balanced = v.n_tpc > 0u && v.n_tpc <= 255u && tiles > v.n_tpc && (tiles % v.n_tpc) != 0u;
    RowGrid        g        = RowGrid::each(balanced ? v.n_tpc : tiles);
    if (!balanced) g.box[0] = std::max(1u, scalar::ceil_div_or_0(tiles, std::max(1u, v.n_tpc)));
    return r.tpc(v.b.vmoe_f8,
                 v.with_hot({v.gt.mid, v.vw.dn_w, v.vw.dn_sc, v.gt.active_e, v.gt.active_cnt, v.gt.active_tok, v.gt.active_w,
                             v.gt.meta, rw::fp32(v.ws.comm_acc_f32_va, v.d.hidden_size, v.rows)}, v.vw.dn_hot_w, v.vw.dn_hot_cs),
                 {1u /*mode 1*/, v.rows, v.flags(balanced && v.rows >= 2u ? kDdVmoeFlagM1SplitRem : 0u, balanced),
                  v.d.swiglu_limit}, g, after, {.slot = kDdVmoeT8_Down});
}

}  // namespace banz::core::experts::few_rows_chain
