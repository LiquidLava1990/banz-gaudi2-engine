// SPDX-License-Identifier: Apache-2.0
// Common gather attention, INT4 slab KV, BF16 queries: a drop-in for banz_qwen4_splitkv_int4_bf16 and its pipe variant
// (same 12 tensors, 7 scalars, index space and output bytes) for every card layout: 8, 4 or 2 query heads per KV head
// (the key-by-key form also takes 1).
//
//   mode 0  linear slab, SWZ INT4   the key loop of banz_attn_gather.h
//   mode 1  merge of the splits     ag_merge below: m and l of each split by vector loads, a skipped split by selects
//
// Paged KV, LIN INT4 and other head counts are not here (the reference kernel has them): such a launch writes nothing,
// so the host picks this kernel only where attn_gather_refusal() in banz/attn_gather.hpp has no objection. Without them
// the text stays small enough to live next to the other step kernels.

// The reference file is included for its reduction, exp and store helpers; its own main is dropped by the compiler.
static void q4skv_live_main(tensor q, tensor k_packed, tensor k_scales, tensor v_packed, tensor v_scales,
                            tensor bt_or_slots, tensor seq_lens, tensor idx_table, tensor out_bf16, tensor out_part,
                            tensor m_part, tensor l_part, float scale, int mode, int num_splits, int q_per_kv,
                            int slot_stride, int k_sparse, int flags);
#define main q4skv_live_main
#include "banz_qwen4_splitkv_int4_bf16.c"
#undef main

// ATTN_GATHER_BLOCK 1 builds the block form (keys 128 at a time; faster, other rounding), 0 the key-by-key form whose
// output is the reference kernel's byte for byte. Two builds, two ELF files: the host's switch picks one.
#ifndef ATTN_GATHER_BLOCK
#define ATTN_GATHER_BLOCK 0
#endif
#if ATTN_GATHER_BLOCK
#include "banz_attn_gather_block.h"
#define AG_BOX_KEYS agb_box_keys
#define AG_FEWEST_HEADS 2
#else
#include "banz_attn_gather.h"
#define AG_BOX_KEYS ag_box_keys
#define AG_FEWEST_HEADS 1
#endif

typedef struct { int rows, num_b, h_q, h_kv, eff_ks, use_slots, emit_part; } ag_cfg;

// The reference box prologue: zero O, load the box's Q heads (zeros for an empty box), reset m and l.
static inline void ag_box_init(tensor q, const int b, const int h_base, const int nonempty,
                               const int heads) {
  const float64 zf   = 0.0f;
  const bfloat128 zb = (bfloat128)0.0bf;
  #pragma clang loop unroll(disable)
  for (int i = 0; i < 32; ++i) {
    g_q4_o[i] = zf;
  }
  #pragma clang loop unroll(disable)
  for (int hh = 0; hh < heads; ++hh) {
    const int h = h_base + hh;
    g_q4_q[(hh << 1) + 0] = (nonempty != 0) ? v_bf16_ld_tnsr_b((int5){0, h, b, 0, 0}, q, 0) : zb;
    g_q4_q[(hh << 1) + 1] = (nonempty != 0) ? v_bf16_ld_tnsr_b((int5){128, h, b, 0, 0}, q, 0) : zb;
  }
  g_q4_ml[0] = (float64)(uint64)0xFF800000u;
  g_q4_ml[1] = (float64)(uint64)0xFF800000u;
  g_q4_ml[2] = zf;
  g_q4_ml[3] = zf;
}

// Partial outputs of one head: linear FP32 O plus m and l of the head's dual group.
static inline void ag_store_part(tensor out_part, tensor m_part, tensor l_part, const int s,
                                  const int hi, const int b, const int ob, const float64 mh,
                                  const float64 lh) {
  const uint64 lid   = read_lane_id_4b_b();
  const float128 lv0 = q4skv_zip_eo(g_q4_o[ob + 0], g_q4_o[ob + 1], lid);
  const float128 lv1 = q4skv_zip_eo(g_q4_o[ob + 2], g_q4_o[ob + 3], lid);
  v_f32_st_tnsr((int5){0,   s, hi, b, 0}, out_part, lv0.v1, 0);
  v_f32_st_tnsr((int5){64,  s, hi, b, 0}, out_part, lv0.v2, 0);
  v_f32_st_tnsr((int5){128, s, hi, b, 0}, out_part, lv1.v1, 0);
  v_f32_st_tnsr((int5){192, s, hi, b, 0}, out_part, lv1.v2, 0);
  v_f32_st_tnsr_partial((int5){s, hi, b, 0, 0}, m_part, mh, 0, 0, 0);
  v_f32_st_tnsr_partial((int5){s, hi, b, 0, 0}, l_part, lh, 0, 0, 0);
}

// Final normalized BF16 output of one head (single split).
static inline void ag_store_bf16(tensor out_bf16, const int hi, const int b, const int ob,
                                  const float64 inv_l) {
  const bfloat128 b0 = convert_float128_to_bfloat128(
      (float128){g_q4_o[ob + 0] * inv_l, g_q4_o[ob + 1] * inv_l}, SW_RHNE);
  const bfloat128 b1 = convert_float128_to_bfloat128(
      (float128){g_q4_o[ob + 2] * inv_l, g_q4_o[ob + 3] * inv_l}, SW_RHNE);
  v_bf16_st_tnsr((int5){0,   hi, b, 0, 0}, out_bf16, b0, 0);
  v_bf16_st_tnsr((int5){128, hi, b, 0, 0}, out_bf16, b1, 0);
}

// The reference box epilogue: stores the heads that exist, 4 to a quad.
static inline void ag_epilogue(tensor out_bf16, tensor out_part, tensor m_part, tensor l_part,
                                const int b, const int s, const int h_base, const int emit_part,
                               const int heads) {
  #pragma clang loop unroll(disable)
  for (int quad = 0; quad < ((heads > 4) ? 2 : 1); ++quad) {
    float64 mr = g_q4_ml[quad];
    float64 lr = g_q4_ml[2 + quad];
    float64 ir = q4skv_rcp_nonneg(lr);
    #pragma clang loop unroll(disable)
    for (int hh = 0; hh < s_i32_min(heads, 4); ++hh) {
      const int hq = (quad << 2) + hh;
      if (emit_part != 0) {
        ag_store_part(out_part, m_part, l_part, s, h_base + hq, b, hq << 2,
                       Q4SKV_BCAST_DG(mr, 0), Q4SKV_BCAST_DG(lr, 0));
      } else {
        ag_store_bf16(out_bf16, h_base + hq, b, hq << 2, Q4SKV_BCAST_DG(ir, 0));
      }
      mr = Q4SKV_ROT_DG(mr);
      lr = Q4SKV_ROT_DG(lr);
      ir = Q4SKV_ROT_DG(ir);
    }
  }
}

// One box: (row b, split s, KV head bx.kv_h) over tokens [bx.w_st, bx.w_end).
static inline void ag_box_run(tensor q, tensor k_packed, tensor k_scales, tensor v_packed,
                               tensor v_scales, tensor idx_table, tensor out_bf16,
                               tensor out_part, tensor m_part, tensor l_part, const ag_box bx,
                               const int s, const int emit_part, const int heads) {
  const int h_base   = bx.kv_h * heads;
  const int nonempty = (bx.w_st < bx.w_end) ? 1 : 0;
  ag_box_init(q, bx.b, h_base, nonempty, heads);
  // A row without a KV slot skips every token in the reference kernel, so the box keeps its prologue state.
  if (nonempty != 0 && bx.lin_base >= 0) AG_BOX_KEYS(idx_table, k_packed, k_scales, v_packed, v_scales, bx, heads);
  ag_epilogue(out_bf16, out_part, m_part, l_part, bx.b, s, h_base, emit_part, heads);
}

// The reference mode-0 input checks for a linear slab; rows == 0 means
// the reference kernel returns without writing anything.
static inline ag_cfg ag_validate(tensor q, tensor k_packed, tensor k_scales, tensor v_packed,
                                   tensor v_scales, tensor bt_or_slots, tensor seq_lens,
                                   tensor idx_table, const int num_splits, const int slot_stride,
                                   const int k_sparse, const int flags, const int heads) {
  ag_cfg cf = {0, (int)get_dim_size(q, 2), (int)get_dim_size(q, 1),
                (int)get_dim_size(k_packed, 1), 0,
                ((flags & Q4SKV_FLAG_USE_SLOT_IDS) != 0) ? 1 : 0,
                ((num_splits > 1) || ((flags & Q4SKV_FLAG_FORCE_PARTIAL) != 0)) ? 1 : 0};
  const int rows = s_i32_min(
      s_i32_min((int)get_dim_size(k_packed, 2), (int)get_dim_size(v_packed, 2)),
      s_i32_min((int)get_dim_size(k_scales, 1), (int)get_dim_size(v_scales, 1)));
  if (num_splits <= 0 || num_splits > Q4SKV_MAX_SPLITS || (int)get_dim_size(q, 0) != 256 ||
      cf.h_q <= 0 || cf.num_b <= 0 || (int)get_dim_size(seq_lens, 0) < cf.num_b) {
    return cf;
  }
  if ((int)get_dim_size(k_packed, 0) < 128 || (int)get_dim_size(v_packed, 0) < 128 ||
      cf.h_kv <= 0 || rows <= 0 || slot_stride <= 0 ||
      (int)get_dim_size(k_scales, 0) < cf.h_kv || (int)get_dim_size(v_scales, 0) < cf.h_kv ||
      (cf.use_slots != 0 && (int)get_dim_size(bt_or_slots, 0) < cf.num_b) ||
      heads * cf.h_kv > cf.h_q) {
    return cf;
  }
  cf.eff_ks = (k_sparse > 0) ? s_i32_min(k_sparse, (int)get_dim_size(idx_table, 0)) : 0;
  if (k_sparse > 0 && (cf.eff_ks <= 0 || (int)get_dim_size(idx_table, 1) < cf.num_b)) return cf;
  cf.rows = rows;
  return cf;
}

// The reference output-shape checks (partials, or the direct BF16 output for a single split).
static inline int ag_outputs_ok(tensor out_bf16, tensor out_part, tensor m_part, tensor l_part,
                                 const ag_cfg cf, const int num_splits) {
  if (cf.emit_part == 0) {
    return ((int)get_dim_size(out_bf16, 0) >= 256 && (int)get_dim_size(out_bf16, 1) >= cf.h_q &&
            (int)get_dim_size(out_bf16, 2) >= cf.num_b) ? 1 : 0;
  }
  return ((int)get_dim_size(out_part, 0) >= 256 && (int)get_dim_size(out_part, 1) >= num_splits &&
          (int)get_dim_size(out_part, 2) >= cf.h_q && (int)get_dim_size(out_part, 3) >= cf.num_b &&
          (int)get_dim_size(m_part, 0) >= num_splits && (int)get_dim_size(m_part, 1) >= cf.h_q &&
          (int)get_dim_size(m_part, 2) >= cf.num_b && (int)get_dim_size(l_part, 0) >= num_splits &&
          (int)get_dim_size(l_part, 1) >= cf.h_q && (int)get_dim_size(l_part, 2) >= cf.num_b)
             ? 1 : 0;
}

// Boxes of one batch row in the reference order (split, then KV head). Returns 1 when the row's work
// exceeds Q4SKV_MAX_WORK, where the reference kernel stops the whole launch.
static inline int ag_row_boxes(tensor q, tensor k_packed, tensor k_scales, tensor v_packed,
                                tensor v_scales, tensor bt_or_slots, tensor seq_lens,
                                tensor idx_table, tensor out_bf16, tensor out_part,
                                tensor m_part, tensor l_part, const ag_cfg cf, const int b,
                                const int num_splits, const int slot_stride, const float scale,
                                const int heads) {
  const int5 beg    = get_index_space_offset();
  const int5 end    = beg + get_index_space_size();
  const int seq_len = s_i32_max(s_i32_ld_g(gen_addr((int5){b, 0, 0, 0, 0}, seq_lens)), 0);
  const int tw      = (seq_len <= 0) ? 0 : ((cf.eff_ks > 0) ? cf.eff_ks : seq_len);
  if (tw > Q4SKV_MAX_WORK) return 1;
  const int c_raw = q4skv_ceil_div(tw, num_splits);
  const int chunk = (tw >= (num_splits << 5)) ? ((c_raw + 7) & ~7) : c_raw;
  const int slot  = (cf.use_slots != 0)
                        ? s_i32_ld_g(gen_addr((int5){b, 0, 0, 0, 0}, bt_or_slots)) : b;
  ag_box bx = {b, 0, 0, 0, cf.eff_ks, seq_len, (slot >= 0) ? (slot * slot_stride) : -1,
                cf.rows, scale};
  const int s_end = s_i32_min(end[1], num_splits);
  const int h_end = s_i32_min(end[0], cf.h_kv);
  #pragma clang loop unroll(disable)
  for (int s = s_i32_max(beg[1], 0); s < s_end; ++s) {
    const int cand = s * chunk;
    bx.w_st        = (chunk > 0 && cand < tw) ? cand : tw;
    bx.w_end       = s_i32_min(bx.w_st + chunk, tw);
    #pragma clang loop unroll(disable)
    for (int kv_h = s_i32_max(beg[0], 0); kv_h < h_end; ++kv_h) {
      bx.kv_h = kv_h;
      ag_box_run(q, k_packed, k_scales, v_packed, v_scales, idx_table, out_bf16, out_part,
                  m_part, l_part, bx, s, cf.emit_part, heads);
    }
  }
  return 0;
}

// One head's running merge: O in 4 linear FP32 vectors, m and l in every lane.
typedef struct { float64 o0, o1, o2, o3, m, l; } ag_merged;

// Adds split s of head h to the merge. A split with l <= 0 has no keys and leaves the state as it was.
static inline ag_merged ag_merge_split(tensor out_part, tensor m_part, tensor l_part, const int s, const int h,
                                       const int b, const ag_merged st, const ag_lanes ln) {
  const float64 zf    = 0.0f;
  const int5 pos      = {s, h, b, 0, 0};
  const float64 ls    = v_f32_ld_g(gen_addr(pos, l_part));
  const float64 dt    = v_f32_ld_g(gen_addr(pos, m_part));
  const float64 mx    = v_f32_sel_eq_f32_b(dt, dt, v_f32_max_b(st.m, dt), dt);
  const float64 mn    = v_f32_sel_grt_f32_b(st.l, zf, mx, dt);
  const float64 bs    = v_f32_sel_eq_u32_b(ln.g8, 1u, dt, st.m);
  const float64 ex    = q4skv_exp_nonpos(v_f32_sel_eq_f32_b(bs, mn, zf, bs - mn));
  const float64 ap    = v_f32_sel_grt_f32_b(st.l, zf, v_f32_shuffle_b(ex, ln.sh_ap, 0, ex), zf);
  const float64 wt    = v_f32_shuffle_b(ex, ln.sh_wt, 0, ex);
  const float64 p0    = v_f32_ld_tnsr_b((int5){0,   s, h, b, 0}, out_part, 0);
  const float64 p1    = v_f32_ld_tnsr_b((int5){64,  s, h, b, 0}, out_part, 0);
  const float64 p2    = v_f32_ld_tnsr_b((int5){128, s, h, b, 0}, out_part, 0);
  const float64 p3    = v_f32_ld_tnsr_b((int5){192, s, h, b, 0}, out_part, 0);
  const ag_merged out = {v_f32_sel_leq_f32_b(ls, zf, st.o0, v_f32_mac_b(wt, p0, st.o0 * ap, 0)),
                         v_f32_sel_leq_f32_b(ls, zf, st.o1, v_f32_mac_b(wt, p1, st.o1 * ap, 0)),
                         v_f32_sel_leq_f32_b(ls, zf, st.o2, v_f32_mac_b(wt, p2, st.o2 * ap, 0)),
                         v_f32_sel_leq_f32_b(ls, zf, st.o3, v_f32_mac_b(wt, p3, st.o3 * ap, 0)),
                         v_f32_sel_leq_f32_b(ls, zf, st.m, mn),
                         v_f32_sel_leq_f32_b(ls, zf, st.l, v_f32_mac_b(st.l, ap, wt * ls, 0))};
  return out;
}

// The reference checks of mode 1; the number of heads to merge, or 0 where it returns without writing.
static inline int ag_merge_heads(tensor out_bf16, tensor out_part, tensor m_part, tensor l_part, const int nb,
                                 const int num_splits) {
  const int hq   = s_i32_min((int)get_dim_size(out_part, 2),
                             s_i32_min((int)get_dim_size(m_part, 1), (int)get_dim_size(l_part, 1)));
  const int s_ok = s_i32_min((int)get_dim_size(out_part, 1),
                             s_i32_min((int)get_dim_size(m_part, 0), (int)get_dim_size(l_part, 0)));
  const int ok   = ((int)get_dim_size(out_part, 0) == 256 && s_ok >= num_splits && hq > 0 && nb > 0 &&
                  (int)get_dim_size(out_bf16, 0) >= 256 && (int)get_dim_size(out_bf16, 1) >= hq &&
                  (int)get_dim_size(out_bf16, 2) >= nb) ? 1 : 0;
  return (ok != 0) ? hq : 0;
}

// Mode 1: the splits of every head of the box merged and normalized to BF16.
static inline void ag_merge(tensor out_bf16, tensor out_part, tensor m_part, tensor l_part, const int num_splits) {
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int nb   = s_i32_min((int)get_dim_size(out_part, 3),
                             s_i32_min((int)get_dim_size(m_part, 2), (int)get_dim_size(l_part, 2)));
  const int hq   = ag_merge_heads(out_bf16, out_part, m_part, l_part, nb, num_splits);
  if (beg[1] > 0 || hq == 0 || num_splits <= 0) return;
  const ag_lanes ln = ag_lane_consts();
  const float64 zf  = 0.0f;
  #pragma clang loop unroll(disable)
  for (int b = s_i32_max(beg[2], 0); b < s_i32_min(end[2], nb); ++b) {
    #pragma clang loop unroll(disable)
    for (int h = s_i32_max(beg[0], 0); h < s_i32_min(end[0], hq); ++h) {
      ag_merged st = {zf, zf, zf, zf, (float64)(uint64)0xFF800000u, zf};
      #pragma clang loop unroll(disable)
      for (int s = 0; s < num_splits; ++s) {
        st = ag_merge_split(out_part, m_part, l_part, s, h, b, st, ln);
      }
      const float64 inv_l = Q4SKV_BCAST_DG(q4skv_rcp_nonneg(st.l), 0);
      v_bf16_st_tnsr((int5){0, h, b, 0, 0}, out_bf16,
                     convert_float128_to_bfloat128((float128){st.o0 * inv_l, st.o1 * inv_l}, SW_LINEAR | SW_RHNE), 0);
      v_bf16_st_tnsr((int5){128, h, b, 0, 0}, out_bf16,
                     convert_float128_to_bfloat128((float128){st.o2 * inv_l, st.o3 * inv_l}, SW_LINEAR | SW_RHNE), 0);
    }
  }
}

// Mode 0 over the box's batch rows.
static inline void ag_gather(tensor q, tensor k_packed, tensor k_scales, tensor v_packed, tensor v_scales,
                             tensor bt_or_slots, tensor seq_lens, tensor idx_table, tensor out_bf16, tensor out_part,
                             tensor m_part, tensor l_part, const float scale, const int num_splits,
                             const int slot_stride, const int k_sparse, const int flags, const int heads) {
  const ag_cfg cf = ag_validate(q, k_packed, k_scales, v_packed, v_scales, bt_or_slots, seq_lens, idx_table,
                                num_splits, slot_stride, k_sparse, flags, heads);
  if (cf.rows <= 0 || ag_outputs_ok(out_bf16, out_part, m_part, l_part, cf, num_splits) == 0) return;
  const int b_beg = s_i32_max(get_index_space_offset()[2], 0);
  const int b_end = s_i32_min(get_index_space_offset()[2] + get_index_space_size()[2], cf.num_b);
  #pragma clang loop unroll(disable)
  for (int b = b_beg; b < b_end; ++b) {
    if (ag_row_boxes(q, k_packed, k_scales, v_packed, v_scales, bt_or_slots, seq_lens, idx_table, out_bf16, out_part,
                     m_part, l_part, cf, b, num_splits, slot_stride, scale, heads) != 0) {
      return;
    }
  }
}

void main(tensor q, tensor k_packed, tensor k_scales, tensor v_packed, tensor v_scales, tensor bt_or_slots,
          tensor seq_lens, tensor idx_table, tensor out_bf16, tensor out_part, tensor m_part, tensor l_part,
          float scale, int mode, int num_splits, int q_per_kv, int slot_stride, int k_sparse, int flags) {
  const int swz_slab = ((flags & (Q4SKV_FLAG_SWIZZLED | Q4SKV_FLAG_PAGED)) == Q4SKV_FLAG_SWIZZLED) ? 1 : 0;
  const int heads_ok = (q_per_kv == 8 || q_per_kv == 4 || q_per_kv == 2 || q_per_kv == AG_FEWEST_HEADS) ? 1 : 0;
  if (mode == 1) {
    ag_merge(out_bf16, out_part, m_part, l_part, num_splits);
  } else if (mode == 0 && swz_slab != 0 && heads_ok != 0) {
    ag_gather(q, k_packed, k_scales, v_packed, v_scales, bt_or_slots, seq_lens, idx_table, out_bf16, out_part, m_part,
              l_part, scale, num_splits, slot_stride, k_sparse, flags, q_per_kv);
  }
}
