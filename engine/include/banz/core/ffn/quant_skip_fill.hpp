// SPDX-License-Identifier: Apache-2.0
#pragma once
// Finds the launches a dense FP8 GEMM can leave to its neighbours (banz/core/ffn/quant_skip_plan.hpp), any model. The
// model names the ops and the kernels; each part here looks at one op of the step and puts it into the plan when every
// check holds, else nothing changes:
//   quant_in_place    a BF16 quant op writes FP8 rows and scales at once (its dead BF16 output, or the shared scratch)
//   norm_writes_fp8   the stream norm writes its quantised output as FP8 rows with scales
//   rope_writes_fp8   the inverse rope and the quant behind it run as one kernel that writes FP8 rows a head group
//   rope_rescales     the rope behind a GEMM rescales while it turns
//   reader_rescales   the sum behind a GEMM rescales while it reads
// Every reader has to be a GEMM that takes the rows, and no buffer in use may lie on a target. Header only, no switch.
#include "banz/core/chain/act_readers.hpp"
#include "banz/core/chain/launch_fields.hpp"
#include "banz/core/chain/part_kernel.hpp"
#include "banz/core/chain/part_ops.hpp"
#include "banz/core/chain/tpc_tensor.hpp"
#include "banz/core/ffn/quant_skip_plan.hpp"
#include "banz/core/scalar.hpp"

#include <algorithm>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace banz::core::ffn {

inline constexpr size_t kNoOwnScratch = ~size_t{0};

// Accepts both 2D `{d0, rows}` and 3D `{d0, 1, rows}` (the view layout bound to a fake quant kernel).
inline bool is_dense_rows(const ::ge::BlockTpcTensor& t, uint32_t d0, uint32_t r) noexcept {
    if (t.dim_0_size != d0 || t.dim_0_stride != 1u || t.dim_3_size > 1u || t.dim_4_size > 1u) return false;
    if (t.dim_1_size == r && t.dim_2_size <= 1u) return (r <= 1u) || (t.dim_1_stride == d0);
    return t.dim_1_size == 1u && t.dim_2_size == r && ((r <= 1u) || (t.dim_2_stride == d0));
}

// One planning run: the step, the GEMMs with their scratch and the plan being filled.
struct QuantSkipRun {
    const LiveStepBuffers&               bufs;
    const std::vector<OpDispatchRecord>& ops;
    const act::ActivationPlan&           aplan;
    uint64_t                             arena;
    uint32_t                             rows;
    const DenseFp8Gemms&                 gemms;
    QuantSkipPlan&                       pi;

    bool claimed(const OpDispatchRecord& rec) const {
        const auto& h = bufs.op_hooks;
        return (h.skip && h.skip(rec)) || (h.expand_pred && h.expand_pred(rec)) || (h.replace_pred && h.replace_pred(rec));
    }
    bool free_producer(const OpDispatchRecord& rec) const {
        return rec.dispatch_idx < pi.producers.size() && !pi.producers[rec.dispatch_idx].active;
    }
    bool launch_of(const OpDispatchRecord& rec, uint64_t kernel_va, ::ge::TpcLaunchParams& p) const {
        std::string err;
        p.kernel_text_hbm_va = kernel_va;
        return bufs.tpc_params_cb(rec, p, &err);
    }
    bool addrs_of(const OpDispatchRecord& rec, uint64_t& a_va, uint64_t& c_va) const {
        std::string err;
        return bufs.mme_addrs_cb(rec, a_va, c_va, &err) && c_va != 0ULL;
    }
    bool     whole_step(const OpDispatchRecord& rec) const { return rec.mme_shape.m == 0u || rec.mme_shape.m == rows; }
    uint64_t scale_bytes() const { return uint64_t(rows) * sizeof(float); }

    // The GEMM `op` at place `i` of a layer, the whole step in one job.
    bool layer_gemm(size_t i, std::string_view op) const {
        const OpDispatchRecord& rec = ops[i];
        return rec.op_kind == StepOpKind::MME && !rec.rmw_fused && rec.layer_idx >= 0 && rec.op_name == op &&
               rec.dispatch_idx < pi.consumers.size() && whole_step(rec);
    }

    // Every reader of `pos`'s output `param` as FP8 rows, or null (see readers_take_fp8).
    const DenseWeightEntry* fp8_readers(size_t pos, const char* param, const ReaderCheck& want, std::vector<size_t>& readers) const {
        chain::collect_readers(aplan, pos, chain::out_buffer_of(aplan, pos, param), readers);
        return readers_take_fp8(gemms, pi, ops, readers, want, bufs.mme_addrs_cb,
                                [&](const OpDispatchRecord& r) { return claimed(r); });
    }

    // The scales a GEMM leaves for the op at `reader`: those it is fed with, else its own slab's. 0: none that live that
    // long (the slab is out of the arena's reach, any other place must stay unwritten up to the reader).
    uint64_t scales_up_to(size_t i, size_t reader, size_t own_scratch) const {
        const RowScratch&        own  = gemms.own_scratch[own_scratch];
        const SkipQuantConsumer& c    = pi.consumers[ops[i].dispatch_idx];
        const uint64_t           need = scale_bytes();
        const bool               held = gemms.scratch_alloc.valid();
        if (!c.active || !c.skip_input_quant) return held && own.scale_bytes >= need ? own.row_scale_va : 0ULL;
        const uint64_t va      = c.row_scale_va;
        const bool     in_slab = held && own.a_f8_va != 0ULL && va >= own.a_f8_va && va + need <= own.row_scale_va + own.scale_bytes;
        return in_slab || chain::span_unwritten(aplan, arena, i + 1u, reader, va, need) ? va : 0ULL;
    }

    // The scales a GEMM leaves for a reader right behind it: those it is fed with, else its own slab's. 0: none.
    uint64_t scales_next(size_t i, size_t own_scratch) const {
        const SkipQuantConsumer& c = pi.consumers[ops[i].dispatch_idx];
        if (c.active && c.skip_input_quant && c.row_scale_va != 0ULL) return c.row_scale_va;
        const RowScratch& own = gemms.own_scratch[own_scratch];
        return gemms.scratch_alloc.valid() && own.scale_bytes >= scale_bytes() ? own.row_scale_va : 0ULL;
    }
};

// ---- a quant op's rows ----

struct Fp8Rows {
    uint64_t f8_va = 0ULL, scales_va = 0ULL, bytes = 0ULL;  // bytes 0: no room
};

// Where the FP8 rows of a BF16 quant [k, rows] go: its own BF16 output when that is apart from the input and holds rows
// and scales, else the scratch of the GEMM right behind it, its only reader.
inline Fp8Rows quant_target(const QuantSkipRun& s, size_t i, uint64_t in_va, uint64_t out_va, uint32_t k) {
    const DenseFp8Gemms& g        = s.gemms;
    const uint64_t       f8_bytes = uint64_t(k) * uint64_t(s.rows), bf_bytes = f8_bytes * sizeof(uint16_t);
    const uint64_t       plane    = scalar::align_up_256(f8_bytes);
    if (!part_ops::ranges_overlap(in_va, bf_bytes, out_va, bf_bytes) && (out_va % 256ULL) == 0ULL &&
        plane + s.scale_bytes() <= bf_bytes) {
        return {out_va, out_va + plane, bf_bytes};
    }
    const bool ok = chain::sole_reader(s.aplan, i, "output") == i + 1u && g.scratch_alloc.valid() &&
                    g.scratch_a_f8_bytes >= f8_bytes && g.scratch_scale_bytes >= s.scale_bytes() &&
                    !part_ops::ranges_overlap(in_va, bf_bytes, g.scratch_a_f8_va, g.scratch_a_f8_bytes) &&
                    !part_ops::ranges_overlap(in_va, bf_bytes, g.scratch_row_scale_va, g.scratch_scale_bytes);
    return ok ? Fp8Rows{g.scratch_a_f8_va, g.scratch_row_scale_va, g.scratch_a_f8_bytes} : Fp8Rows{};
}

// The quant op at `i` writes FP8 rows at once: by its own kernel in the mode that skips the BF16 store (`fake_quant`),
// without that one by the GEMMs' row kernel.
inline bool quant_in_place(const QuantSkipRun& s, size_t i, const CardKernel& fake_quant) {
    const OpDispatchRecord& rec = s.ops[i];
    const DenseFp8Gemms&    g   = s.gemms;
    ::ge::TpcLaunchParams   p{};
    if (!s.launch_of(rec, fake_quant.va != 0ULL ? fake_quant.va : g.row_va, p)) return false;
    if (p.tensors.size() < 2u || p.srfs.empty() || p.srfs[0] != 0u) return false;
    const ::ge::BlockTpcTensor &t_in = p.tensors[0], &t_out = p.tensors[1];
    const uint32_t k = t_in.dim_0_size;
    if (part_ops::block_dtype(t_in) != ::ge::kTpcDtBf16 || part_ops::block_dtype(t_out) != ::ge::kTpcDtBf16 || k == 0u ||
        (k % 32u) != 0u || !is_dense_rows(t_in, k, s.rows) || !is_dense_rows(t_out, k, s.rows)) {
        return false;
    }
    const uint64_t in_va = part_ops::block_va(t_in), out_va = part_ops::block_va(t_out);
    if (in_va == 0ULL || out_va == 0ULL) return false;
    const Fp8Rows to = quant_target(s, i, in_va, out_va, k);
    if (to.bytes == 0ULL) return false;
    std::vector<size_t>     readers;
    const DenseWeightEntry* first = s.fp8_readers(i, "output", {out_va, k, to.f8_va, to.bytes}, readers);
    if (first == nullptr) return false;
    if (fake_quant.va != 0ULL && p.grid_size[0] > 0u) {
        // Dual plane, quad interleaved (`scale_fmt=24`: no BF16 store, it is dead).
        chain::put_kernel(p, fake_quant.va, fake_quant.hash, fake_quant.small_vlm);
        p.box_size[0] = p.grid_size[0];
        p.tensors.resize(2u);
        p.tensors.push_back(::ge::make_tpc_tensor_2d(to.f8_va, ::ge::kTpcDtFp8_143, k, s.rows));
        p.tensors.push_back(::ge::make_tpc_tensor_2d(to.scales_va, ::ge::kTpcDtFp32, s.rows, 1u));
        p.srfs = {24u};
        s.pi.produce(rec, 0x53514F4146513234ULL, std::move(p));  // "SQOAFQ24"
    } else {
        s.pi.produce(rec, 0x53514F414D333031ULL,
                     make_bf16_q32_to_f8_params(g.row_va, g.row_hash, g.row_small_vlm, in_va, to.f8_va, to.scales_va,
                                                first->c_scale_va, k, s.rows));
    }
    for (size_t r : readers) s.pi.feed(s.ops[r], to.f8_va, to.scales_va);
    return true;
}

// ---- the stream norm ----

// `flags`: what the norm's launch must say today. `mean`: it has a plain BF16 output that may be read as well.
// `own_scratch`: a slab of the GEMMs for its rows (read far behind, or across the arena), else its dead BF16 output.
struct NormJob {
    uint32_t flags       = 7u;
    bool     mean        = true;
    size_t   own_scratch = kNoOwnScratch;
};

struct NormTaken {
    bool taken     = false;
    bool bf16_read = false;  // the plain output stays
};

inline uint64_t norm_slab(const QuantSkipRun& s, const NormJob& job, uint64_t need) {
    if (job.own_scratch == kNoOwnScratch || !s.gemms.scratch_alloc.valid()) return 0ULL;
    const RowScratch& own = s.gemms.own_scratch[job.own_scratch];
    const bool        ok  = own.a_f8_va != 0ULL && (own.a_f8_va % 256ULL) == 0ULL && need <= own.a_f8_bytes + own.scale_bytes;
    return ok ? own.a_f8_va : 0ULL;
}

inline bool norm_form_ok(const QuantSkipRun& s, const ::ge::TpcLaunchParams& p, const NormJob& job) {
    if (p.tensors.size() != 5u || p.srfs.size() < 2u || p.srfs[1] != job.flags) return false;
    const ::ge::BlockTpcTensor &t_w = p.tensors[2], &t_oq = p.tensors[4];
    const uint32_t dim = t_w.dim_0_size;
    return part_ops::block_dtype(t_w) == ::ge::kTpcDtBf16 && part_ops::block_dtype(t_oq) == ::ge::kTpcDtBf16 &&
           dim >= 256u && dim <= 8192u && (dim % 128u) == 0u && part_ops::is_dense_2d(t_oq, dim, s.rows);
}

// The norm at `i` (inputs, weight, `out`, `out_q`) writes `out_q` as FP8 rows with scales (`flags | 8`).
inline NormTaken norm_writes_fp8(const QuantSkipRun& s, size_t i, const CardKernel& norm, const NormJob& job) {
    const OpDispatchRecord& rec = s.ops[i];
    ::ge::TpcLaunchParams   p{};
    if (norm.va == 0ULL || !s.launch_of(rec, norm.va, p) || !norm_form_ok(s, p, job)) return {};
    const uint32_t dim   = p.tensors[2].dim_0_size;
    const uint64_t oq_va = part_ops::block_va(p.tensors[4]), plane = scalar::align_up_256(uint64_t(dim) * uint64_t(s.rows));
    uint64_t       dst_bytes = uint64_t(dim) * uint64_t(s.rows) * sizeof(uint16_t);
    if (oq_va == 0ULL || (oq_va % 256ULL) != 0ULL || plane > 0xFFFFFFFFULL || plane + s.scale_bytes() > dst_bytes) return {};
    uint64_t dst_va = norm_slab(s, job, plane + s.scale_bytes());
    if (dst_va != 0ULL) dst_bytes = plane + s.scale_bytes();
    if (dst_va == 0ULL) dst_va = oq_va;

    std::vector<size_t> readers;
    NormTaken           done;  // bf16_read: the plain BF16 output is read (or unknown), it stays
    if (job.mean) {
        const int32_t out = chain::out_buffer_of(s.aplan, i, "out");
        chain::collect_readers(s.aplan, i, out, readers);
        done.bf16_read = out < 0 || !readers.empty();
    }
    const auto hits = [&](size_t t) {
        return part_ops::ranges_overlap(dst_va, dst_bytes, part_ops::block_va(p.tensors[t]), part_ops::tensor_span_bytes(p.tensors[t]));
    };
    if (hits(0u) || ((job.flags & 1u) != 0u && hits(1u)) || hits(2u) || (done.bf16_read && hits(3u))) return {};
    // Every reader of `out_q` must be an unclaimed dense FP8 GEMM, so that it can switch to FP8.
    if (s.fp8_readers(i, "out_q", {oq_va, dim, dst_va, dst_bytes}, readers) == nullptr) return {};

    chain::put_kernel(p, norm.va, norm.hash, norm.small_vlm);
    p.tensors[4]              = ::ge::make_tpc_tensor_2d(dst_va, ::ge::kTpcDtFp8_143, dim, s.rows);
    p.tensors[4].dim_2_size   = 2u;
    p.tensors[4].dim_2_stride = static_cast<uint32_t>(plane);
    p.srfs[1]                 = (job.flags & 1u) | (done.bf16_read ? 2u : 0u) | 8u;
    s.pi.produce(rec, 0x535148434E303038ULL, std::move(p));
    for (size_t r : readers) s.pi.feed(s.ops[r], dst_va, dst_va + plane);
    done.taken = true;
    return done;
}

// ---- a rope that rescales the GEMM before it ----

// The rope runs in place on the BF16 output of `we`, its last four dims whole.
inline bool rope_fits(const QuantSkipRun& s, const ::ge::TpcLaunchParams& p, const DenseWeightEntry& we, uint64_t c_va) {
    if (p.tensors.size() != 4u || p.srfs.size() != 3u || p.srfs[1] != 0u) return false;
    const ::ge::BlockTpcTensor& t = p.tensors[0];
    const uint32_t hd = t.dim_0_size, nh = t.dim_1_size, ng = t.dim_2_size;
    if (hd == 0u || (hd % 128u) != 0u || nh == 0u || ng == 0u || uint64_t(hd) * nh * ng != uint64_t(we.n)) return false;
    for (size_t k : {size_t{0}, size_t{3}}) {
        const ::ge::BlockTpcTensor& b = p.tensors[k];
        if (part_ops::block_dtype(b) != ::ge::kTpcDtBf16 || part_ops::block_va(b) != c_va || b.dim_0_stride != 1u ||
            b.dim_0_size != hd || b.dim_1_size != nh || b.dim_2_size != ng || b.dim_3_size != s.rows ||
            (nh > 1u && b.dim_1_stride != hd) || (ng > 1u && b.dim_2_stride != hd * nh) ||
            (s.rows > 1u && b.dim_3_stride != we.n)) {
            return false;
        }
    }
    return true;
}

// The rope behind the GEMM `gemm` at `i` (one of `ropes`) binds its row and column scales (`grouped | 2`).
inline bool rope_rescales(const QuantSkipRun& s, size_t i, std::string_view gemm, std::span<const std::string_view> ropes,
                          const CardKernel& kernel, size_t own_scratch) {
    const OpDispatchRecord& rec = s.ops[i];
    if (!s.layer_gemm(i, gemm) || s.claimed(rec)) return false;
    const DenseWeightEntry* we = s.gemms.find(rec.layer_idx, rec.op_name);
    uint64_t                a_va = 0ULL, c_va = 0ULL;
    if (we == nullptr || we->c_scale_va == 0ULL || we->n == 0u || !s.addrs_of(rec, a_va, c_va)) return false;
    const size_t at = chain::sole_reader(s.aplan, i, "C");
    if (at == chain::kNoOp) return false;
    const OpDispatchRecord& rope = s.ops[at];
    if (rope.op_kind != StepOpKind::TPC || rope.layer_idx != rec.layer_idx ||
        std::find(ropes.begin(), ropes.end(), std::string_view(rope.op_name)) == ropes.end() || !s.free_producer(rope) ||
        s.claimed(rope)) {
        return false;
    }
    ::ge::TpcLaunchParams p{};
    if (!s.launch_of(rope, kernel.va, p) || !rope_fits(s, p, *we, c_va)) return false;
    const uint64_t rs_va = s.scales_up_to(i, at, own_scratch);
    if (rs_va == 0ULL) return false;
    chain::put_kernel(p, kernel.va, kernel.hash, kernel.small_vlm);
    const uint32_t hd = p.tensors[0].dim_0_size, nh = p.tensors[0].dim_1_size;
    p.tensors.push_back(::ge::make_tpc_tensor_2d(rs_va, ::ge::kTpcDtFp32, s.rows, 1u));
    ::ge::BlockTpcTensor t_cs = ::ge::make_tpc_tensor_2d(we->c_scale_va, ::ge::kTpcDtFp32, hd, nh);
    t_cs.dim_2_size           = p.tensors[0].dim_2_size;
    t_cs.dim_2_stride         = hd * nh;
    p.tensors.push_back(t_cs);
    p.srfs[1] = (p.srfs[1] & 1u) | 2u;
    s.pi.produce(rope, 0x53515142524F5032ULL, std::move(p));
    s.pi.leave_rescale(rec, rs_va);
    return true;
}

// ---- an inverse rope that writes its GEMM's FP8 rows ----

struct RopeQuantNames {
    std::string_view rope, quant, gemm;
};

// The rope's launch is strictly dense [width, heads, parts, rows]; the kernel takes it as [width, heads a group,
// groups, rows], the same bytes, up to 32 vectors a (row, group).
inline bool rope_quant_shape_ok(const ::ge::TpcLaunchParams& p, const DenseWeightEntry& we, uint32_t rows) noexcept {
    const ::ge::BlockTpcTensor &rin = p.tensors[0], &rtbl = p.tensors[2], &rout = p.tensors[3];
    if (part_ops::block_dtype(rin) != ::ge::kTpcDtBf16 || part_ops::block_dtype(rout) != ::ge::kTpcDtBf16 ||
        part_ops::block_dtype(p.tensors[1]) != ::ge::kTpcDtInt32 || part_ops::block_dtype(rtbl) != ::ge::kTpcDtFp32) {
        return false;
    }
    const uint32_t width = rin.dim_0_size, heads = rin.dim_1_size, parts = rin.dim_2_size, tbl_w = rtbl.dim_0_size;
    if (width < 256u || (width % 256u) != 0u || heads == 0u || parts == 0u || we.k < width || (we.k % width) != 0u) {
        return false;
    }
    const uint32_t per_group = we.k / width;
    if (uint64_t(heads) * parts != uint64_t(per_group) * std::max<uint32_t>(1u, we.groups) ||
        per_group * (width / 128u) > 32u) {  // the kernel's vector memory for one (row, group)
        return false;
    }
    return tbl_w != 0u && (tbl_w % 128u) == 0u && tbl_w <= width && p.srfs[2] <= tbl_w && rtbl.dim_1_size != 0u &&
           part_ops::is_dense_4d(rin, width, heads, parts, rows) && part_ops::is_dense_4d(rout, width, heads, parts, rows);
}

inline ::ge::TpcLaunchParams rope_quant_launch(const QuantSkipRun& s, const ::ge::TpcLaunchParams& rope,
                                               const DenseWeightEntry& we, const CardKernel& fused) {
    const uint32_t rows   = s.rows, width = rope.tensors[0].dim_0_size, heads = we.k / width;
    const uint32_t groups = std::max<uint32_t>(1u, we.groups), n_tpc = kG2DefaultTpcCores;
    const uint32_t r_div  = std::max<uint32_t>(1u, n_tpc / std::min<uint32_t>(groups, n_tpc));
    const uint32_t box_r  = uint64_t(rows) * uint64_t(groups) >= uint64_t(n_tpc) ? (rows + r_div - 1u) / r_div : 1u;
    ::ge::TpcLaunchParams p{};
    chain::put_kernel(p, fused.va, fused.hash, fused.small_vlm);
    // All heads of a (row, group) on one core: its largest value needs no exchange.
    chain::put_grid(p, {heads, rows, groups}, {heads, box_r, (groups + n_tpc - 1u) / n_tpc});
    p.tensors = {
        chain::tpc_tensor_4d(part_ops::block_va(rope.tensors[0]), ::ge::kTpcDtBf16, width, heads, groups, rows),
        chain::tpc_tensor_2d_strided(s.gemms.scratch_row_scale_va, ::ge::kTpcDtFp32, rows, groups, align_up_64_u32(rows)),
        rope.tensors[1],
        rope.tensors[2],
        chain::tpc_tensor_4d(s.gemms.scratch_a_f8_va, ::ge::kTpcDtFp8_143, width, heads, groups, rows),
    };
    p.srfs = {3u, 0u, rope.srfs[0], rope.srfs[2]};
    return p;
}

// The shared scratch holds the GEMM's rows and scales and lies on neither the rope's input nor the GEMM's output.
inline bool rope_quant_room(const QuantSkipRun& s, const DenseWeightEntry& we, uint64_t in_va, uint64_t c_va) {
    const DenseFp8Gemms& g        = s.gemms;
    const uint32_t       groups   = std::max<uint32_t>(1u, we.groups);
    const uint64_t       cells    = uint64_t(s.rows) * uint64_t(groups);
    const uint64_t       f8_bytes = cells * uint64_t(we.k), c_bytes = cells * uint64_t(we.n) * sizeof(uint16_t);
    const uint64_t       rs_bytes = uint64_t(groups) * uint64_t(align_up_64_u32(s.rows)) * sizeof(float);
    const auto           on_scratch = [&](uint64_t va, uint64_t bytes) {
        return part_ops::ranges_overlap(va, bytes, g.scratch_a_f8_va, f8_bytes) ||
               part_ops::ranges_overlap(va, bytes, g.scratch_row_scale_va, rs_bytes);
    };
    return g.scratch_a_f8_bytes >= f8_bytes && g.scratch_scale_bytes >= rs_bytes &&
           !on_scratch(in_va, f8_bytes * sizeof(uint16_t)) && !on_scratch(c_va, c_bytes);
}

// The three ops from `i` on are the inverse rope, its quant in place and their GEMM, all of one layer and free.
inline bool rope_quant_gemm(const QuantSkipRun& s, size_t i, const RopeQuantNames& n) {
    const OpDispatchRecord &rope = s.ops[i], &quant = s.ops[i + 1u], &gemm = s.ops[i + 2u];
    return rope.op_kind == StepOpKind::TPC && quant.op_kind == StepOpKind::TPC && gemm.op_kind == StepOpKind::MME &&
           !gemm.rmw_fused && rope.layer_idx >= 0 && quant.layer_idx == rope.layer_idx && gemm.layer_idx == rope.layer_idx &&
           rope.op_name == n.rope && quant.op_name == n.quant && gemm.op_name == n.gemm && s.free_producer(rope) &&
           s.free_producer(quant) && gemm.dispatch_idx < s.pi.consumers.size() &&
           !s.pi.consumers[gemm.dispatch_idx].active && !s.claimed(gemm) && s.whole_step(gemm);
}

// The inverse rope at `i` and the quant behind it run as `fused`, which writes the GEMM's FP8 rows and scales a
// (row, group) into the shared scratch.
inline bool rope_writes_fp8(const QuantSkipRun& s, size_t i, const RopeQuantNames& names, const CardKernel& fused,
                            const CardKernel& fake_quant) {
    if (!rope_quant_gemm(s, i, names)) return false;
    const OpDispatchRecord &rope = s.ops[i], &quant = s.ops[i + 1u], &gemm = s.ops[i + 2u];
    const DenseWeightEntry* we = s.gemms.find(gemm.layer_idx, gemm.op_name);
    if (we == nullptr || we->k == 0u || we->n == 0u) return false;
    if (chain::sole_reader(s.aplan, i + 1u, "output") != i + 2u) return false;
    ::ge::TpcLaunchParams p{}, q{};
    if (!s.launch_of(rope, fused.va, p) || p.tensors.size() < 4u || p.srfs.size() < 3u || p.srfs[1] != 0u ||
        p.srfs[0] > 1u || !rope_quant_shape_ok(p, *we, s.rows)) {
        return false;
    }
    const uint64_t in_va = part_ops::block_va(p.tensors[0]), out_va = part_ops::block_va(p.tensors[3]);
    if (!s.launch_of(quant, fake_quant.va != 0ULL ? fake_quant.va : fused.va, q) || q.tensors.size() < 2u ||
        q.srfs.empty() || q.srfs[0] != 0u || part_ops::block_va(q.tensors[0]) != out_va ||
        part_ops::block_va(q.tensors[1]) != out_va) {
        return false;
    }
    uint64_t a_va = 0ULL, c_va = 0ULL;
    if (!s.addrs_of(gemm, a_va, c_va) || a_va != out_va || !rope_quant_room(s, *we, in_va, c_va)) return false;
    s.pi.produce(rope, 0x53514B56504D3331ULL, rope_quant_launch(s, p, *we, fused));
    s.pi.absorb(quant, 0x53514B5650414253ULL);
    s.pi.feed(gemm, s.gemms.scratch_a_f8_va, s.gemms.scratch_row_scale_va);
    return true;
}

// ---- a sum that rescales the GEMM it adds ----

// The scales the sum behind a GEMM reads itself, and where it reads the GEMM's rows (0: their usual place).
struct ReaderRescale {
    bool     active             = false;
    int32_t  layer_idx          = -1;
    uint64_t row_scale_va       = 0ULL;
    uint64_t col_scale_va       = 0ULL;
    uint64_t shared_va_override = 0ULL;
    uint32_t dim                = 0u;
    uint32_t rows               = 0u;
};

// The sum's launch reads the scales in its two unused tensors (mode bit 32).
inline void put_reader_rescale(::ge::TpcLaunchParams& tp, const ReaderRescale& info) noexcept {
    if (!info.active || tp.tensors.size() < 6u || tp.srfs.empty()) return;
    tp.tensors[0] = ::ge::make_tpc_tensor_2d(info.row_scale_va, ::ge::kTpcDtFp32, info.rows, 1u);
    tp.tensors[1] = ::ge::make_tpc_tensor_2d(info.col_scale_va, ::ge::kTpcDtFp32, info.dim, 1u);
    if (info.shared_va_override != 0ULL) {
        tp.tensors[4].base_addr_low  = static_cast<uint32_t>(info.shared_va_override & 0xFFFFFFFFULL);
        tp.tensors[4].base_addr_high = static_cast<uint32_t>(info.shared_va_override >> 32u);
    }
    tp.srfs[0] |= 32u;
}

struct ReaderRescaleJob {
    std::string_view gemm, reader;
    CardKernel       kernel;                    // the reader's
    size_t           own_scratch = 0u;          // the GEMM's scales when nothing feeds it
    uint64_t         scales_va   = 0ULL;        // not 0: another part runs the GEMM and leaves its scales here
    uint64_t         rows_va     = 0ULL;        // where that part leaves its rows
    bool             reader_elsewhere = false;  // another part launches the reader and puts the rescale in itself
};

// The sum at `at` in the form the rescale fits: mode 1, the GEMM's rows at `c_va`.
inline bool reader_form_ok(const QuantSkipRun& s, const ::ge::TpcLaunchParams& p, uint32_t dim, uint64_t c_va) {
    if (p.tensors.size() < 6u || p.srfs.size() < 2u || (p.srfs[0] & 0x2Fu) != 1u || part_ops::block_va(p.tensors[4]) != c_va) {
        return false;
    }
    constexpr ::ge::TpcTensorDataType kWant[] = {::ge::kTpcDtFp32, ::ge::kTpcDtBf16, ::ge::kTpcDtBf16};  // y, added, out
    for (size_t t = 0u; t < 3u; ++t) {
        if (part_ops::block_dtype(p.tensors[3u + t]) != kWant[t] || !part_ops::is_dense_2d(p.tensors[3u + t], dim, s.rows)) {
            return false;
        }
    }
    return true;
}

// The sum behind the GEMM at `i` rescales it. Gives the reader's dispatch index through `reader_idx`.
inline ReaderRescale reader_rescales(const QuantSkipRun& s, size_t i, const ReaderRescaleJob& job, uint32_t& reader_idx) {
    if (!s.layer_gemm(i, job.gemm)) return {};
    const OpDispatchRecord& rec   = s.ops[i];
    const bool              taken = s.claimed(rec);
    if (taken && job.scales_va == 0ULL) return {};
    const DenseWeightEntry* we = s.gemms.find(rec.layer_idx, rec.op_name);
    uint64_t                a_va = 0ULL, c_va = 0ULL;
    if (we == nullptr || we->groups != 1u || we->c_scale_va == 0ULL || we->n == 0u || (we->n % 64u) != 0u ||
        !s.addrs_of(rec, a_va, c_va)) {
        return {};
    }
    const size_t at = chain::sole_reader(s.aplan, i, "C");
    if (at == chain::kNoOp) return {};
    const OpDispatchRecord& sum = s.ops[at];
    if (sum.op_kind != StepOpKind::TPC || sum.layer_idx != rec.layer_idx || sum.op_name != job.reader ||
        !s.free_producer(sum) || (!job.reader_elsewhere && s.claimed(sum))) {
        return {};
    }
    ::ge::TpcLaunchParams p{};
    if (!s.launch_of(sum, job.kernel.va, p) || !reader_form_ok(s, p, we->n, c_va)) return {};
    const uint64_t rs_va = job.scales_va != 0ULL ? job.scales_va : s.scales_next(i, job.own_scratch);
    if (rs_va == 0ULL) return {};
    const ReaderRescale info{true, rec.layer_idx, rs_va, we->c_scale_va, job.rows_va, we->n, s.rows};
    if (!taken) s.pi.leave_rescale(rec, rs_va);
    if (!job.reader_elsewhere) {
        chain::put_kernel(p, job.kernel.va, job.kernel.hash, job.kernel.small_vlm);
        put_reader_rescale(p, info);
        s.pi.produce(sum, 0x5351534843423333ULL, std::move(p));
    }
    reader_idx = sum.dispatch_idx;
    return info;
}

}  // namespace banz::core::ffn
