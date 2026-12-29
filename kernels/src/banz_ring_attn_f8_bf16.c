// SPDX-License-Identifier: Apache-2.0
// Decode attention for grouped query heads of 128 with separate K and V in FP8 (one FP32 scale a row), over a chat's
// window ring or its whole context. One box is one row, one group of four query heads and one split of the blocks the
// row reads; the merge pass joins the splits. The method is in kernels/common/banz_ring_attn.h.
//
// Position p of a chat lies in column (p / 128) % ring blocks of its table row (ring blocks 0: column p / 128), row
// p % 128 of that block. The rows of a ring that are newer or older than the query's window are masked, so a ring of
// exactly the window works: its first and last block may then be the same one, read twice under opposite masks.
//
// t0 q BF16 [128, heads, rows]                  t1 k, t3 v FP8_143 [128, 128 positions, kv heads, blocks]
// t2 k scales, t4 v scales FP32 [128 positions, kv heads, blocks], above 0
// t5 block table INT32 [cols, rows]             t6 meta INT32 [4, rows], meta[1] = query position, below 0: a free row
// t7 part FP32 [128, heads, rows, splits]       t8 stat FP32 [128, heads / 4, rows, splits]   (splits above 1 only)
// t9 out BF16 [128, heads, rows]
// SRF 0 scale, 1 mode (0 keys, 1 merge), 2 window (0: every key), 3 ring blocks, 4 kv heads, 5 splits.
// Boxes hold whole groups of 4 heads. A free row gives zeros; a launch or a block this kernel cannot read gives NaN.
//
// RS_FP4 (banz_ring_attn_fp4_bf16.c): k and v are 4 bit pages U8 [256, 34 lines, 1, blocks x kv heads], page b x kv
// heads + h for head h of block b (the key rows of common/banz_kv_fp4.h). t2 and t4 are not read.

#ifdef RS_FP4
#include "../common/banz_kv_fp4.h"
static __local__ int g_heads;  // kv heads side by side in the pages
#define RA_EXPAND(T, KVH, PB, FIRST) rs_expand((T), (PB) * g_heads + (KVH), (FIRST))
static inline void rs_expand(tensor t, int page, int first);
#else
#define RA_ROW_SCALES
#define RA_LOAD(AT, T) v_convert_f8_to_bf16_b(v_f8_ld_tnsr_b((AT), (T), SW_UNPACK | SW_UNPCK_8_TO_16, 0, 1))
#define RA_SCALE_EVEN g_ks.v1
#define RA_SCALE_ODD g_ks.v2
#define RA_WEIGH(W0, W1, W2, W3)                                                               \
  do {                                                                                         \
    W0 = W0 * g_vs.v1;                                                                         \
    W1 = W1 * g_vs.v2;                                                                         \
    W2 = W2 * g_vs.v1;                                                                         \
    W3 = W3 * g_vs.v2;                                                                         \
  } while (0)
#define RA_WEIGHT_SUM(R) v_f32_mac_b((R).v1, g_vr.v1, (R).v2 * g_vr.v2, 0)

static __local__ float128 g_ks;  // key scales of the block times the softmax scale, even and odd positions
static __local__ float128 g_vs;  // value scales of the block
static __local__ float128 g_vr;  // and one over them
#endif

#include "../common/banz_ring_attn.h"

#ifdef RS_FP4
static inline void rs_expand(tensor t, int page, int first) {
  const bfloat128 table = kvq_table(KVQ_KEY_HALF);
  #pragma clang loop unroll_count(4)
  for (int r = 0; r < RA_TILE; ++r) g_tile[r] = kvq_ld_key(t, first + r, page, RA_BLK, table);
}
#endif

#define RS_NAN 0x7FC00000u

#ifdef RA_FAULT_EDGE  // planted fault of the test: one key before the window
#define RS_FIRST(LAST, WINDOW) ((LAST) - (WINDOW))
#else
#define RS_FIRST(LAST, WINDOW) ((LAST) - (WINDOW) + 1)
#endif

typedef struct {
  float scale;
  int window, ring, kv_heads, splits, blocks, cols;
} rs_launch;

#ifndef RS_FP4
// 128 values in position order to {even positions, odd positions}.
static inline float128 rs_even_odd(float64 lo, float64 hi) {
  const uint64 l = read_lane_id_4b_b();
  const uint64 j = l & 7u, odd = (l >> 3u) & 1u;
  const uint64 low = v_u32_sel_less_u32_b(j, 4u, 0x80u + 2u * j + odd, 0u);
  const uint64 high = v_u32_sel_less_u32_b(j, 4u, 0x20u, 0xA0u + 2u * (j - 4u) + odd);
  const uchar256 cl = (uchar256)(low * 0x01010101u), ch = (uchar256)(high * 0x01010101u);
  // Every dual group: even positions in group 0, odd ones in group 1; the swapped copy has them the other way round.
  const float64 a = v_f32_shuffle_b(lo, ch, 0, v_f32_shuffle_b(lo, cl, 0, 0));
  const float64 b = v_f32_shuffle_b(hi, ch, 0, v_f32_shuffle_b(hi, cl, 0, 0));
  const float64 as = v_f32_mov_group_b(a, RA_ALL, SW_GROUP0_EN | SW_GROUP1_EN | RA_DGS, 0);
  const float64 bs = v_f32_mov_group_b(b, RA_ALL, SW_GROUP0_EN | SW_GROUP1_EN | RA_DGS, 0);
  float64 e = v_f32_mov_dual_group_all_b(a, RA_ALL, 0, 2, 0, 0, MkWrA(1, 1, 0, 0), 0);
  e = v_f32_mov_dual_group_all_b(as, RA_ALL, 1, 3, 0, 0, MkWrA(2, 2, 0, 0), e);
  e = v_f32_mov_dual_group_all_b(b, RA_ALL, 0, 0, 0, 2, MkWrA(0, 0, 1, 1), e);
  e = v_f32_mov_dual_group_all_b(bs, RA_ALL, 0, 0, 1, 3, MkWrA(0, 0, 2, 2), e);
  float64 o = v_f32_mov_dual_group_all_b(as, RA_ALL, 0, 2, 0, 0, MkWrA(1, 1, 0, 0), 0);
  o = v_f32_mov_dual_group_all_b(a, RA_ALL, 1, 3, 0, 0, MkWrA(2, 2, 0, 0), o);
  o = v_f32_mov_dual_group_all_b(bs, RA_ALL, 0, 0, 0, 2, MkWrA(0, 0, 1, 1), o);
  o = v_f32_mov_dual_group_all_b(b, RA_ALL, 0, 0, 1, 3, MkWrA(0, 0, 2, 2), o);
  return (float128){e, o};
}

static inline float128 rs_scales(tensor t, int kvh, int pb) {
  return rs_even_odd(v_f32_ld_tnsr_b((int5){0, kvh, pb, 0, 0}, t), v_f32_ld_tnsr_b((int5){64, kvh, pb, 0, 0}, t));
}

static inline void rs_load_scales(tensor k_scales, tensor v_scales, int kvh, int pb, float scale) {
  const float128 ks = rs_scales(k_scales, kvh, pb), vs = rs_scales(v_scales, kvh, pb);
  g_ks = (float128){ks.v1 * scale, ks.v2 * scale};
  g_vs = vs;
  g_vr = (float128){tpc_rcp_nonneg_f32(vs.v1), tpc_rcp_nonneg_f32(vs.v2)};
}
#endif

// The rows of the four heads now give NaN, through the merge as well.
static inline void rs_poison(void) {
  #pragma clang loop unroll(full)
  for (int i = 0; i < RA_Q; ++i) g_z[i] = (float64)(uint64)RS_NAN;
}

// Physical block of logical block lb of a row, below 0 when the table has none.
static inline int rs_block(tensor table, int row, int lb, const rs_launch l) {
#ifdef RA_FAULT_RING  // planted fault of the test: the ring one block short
  const int ring = l.ring - 1;
#else
  const int ring = l.ring;
#endif
  const int col = (l.ring > 0) ? lb % ring : lb;
  if (col >= l.cols) return -1;
  const int pb = s_i32_ld_g((__global int *)gen_addr((int5){col, row, 0, 0, 0}, table));
  return (pb < l.blocks) ? pb : -1;
}

// The unnormalised sums of one box: split s of the blocks row `row` reads, up to position `last`.
static inline void rs_keys(tensor k, tensor k_scales, tensor v, tensor v_scales, tensor table, int row, int kvh,
                           int last, int s, const rs_launch l) {
  if (last < 0) return;
  const int first = (l.window > 0) ? s_i32_max(0, RS_FIRST(last, l.window)) : 0;
  const int b0 = first >> 7, n = (last >> 7) - b0 + 1;
  const int end = b0 + n * (s + 1) / l.splits;
  for (int lb = b0 + n * s / l.splits; lb < end; ++lb) {
    const int pb = rs_block(table, row, lb, l);
    if (pb < 0) {
      rs_poison();
      return;
    }
    const int lo = s_i32_max(first - (lb << 7), 0), hi = s_i32_min(last - (lb << 7), RA_BLK - 1);
#ifndef RS_FP4
    rs_load_scales(k_scales, v_scales, kvh, pb, l.scale);
#else
    (void)k_scales;  // the pages carry their scales
    (void)v_scales;
#endif
    ra_dots(k, kvh, pb);
    ra_scores(l.scale, lo, (unsigned int)(hi - lo));
    ra_weights();
    ra_values(v, kvh, pb);
  }
}

// One split's sums: part keeps even channels first, stat the four maxima and weight sums, one head a dual group.
static inline void rs_store(tensor part, tensor stat, int h, int row, int s) {
  float64 z;
  RA_JOIN(z, g_z[0], g_z[1], g_z[2], g_z[3], ra_add);
  RA_FOLD16(z, ra_add);
  v_f32_st_tnsr((int5){0, h >> 2, row, s, 0}, stat, g_max);
  v_f32_st_tnsr((int5){64, h >> 2, row, s, 0}, stat, z);
  #pragma clang loop unroll(full)
  for (int i = 0; i < RA_Q; ++i) {
    v_f32_st_tnsr((int5){0, h + i, row, s, 0}, part, g_out[2 * i]);
    v_f32_st_tnsr((int5){64, h + i, row, s, 0}, part, g_out[2 * i + 1]);
  }
}

static inline void rs_store_out(tensor out, int h, int row, float64 z) {
  const float64 r = tpc_rcp_nonneg_f32(z);
  const float64 rq[RA_Q] = {RA_OF_QUERY(r, 0), RA_OF_QUERY(r, 1), RA_OF_QUERY(r, 2), RA_OF_QUERY(r, 3)};
  #pragma clang loop unroll(full)
  for (int i = 0; i < RA_Q; ++i) {
    const float128 y = {g_out[2 * i] * rq[i], g_out[2 * i + 1] * rq[i]};
    v_bf16_st_tnsr((int5){0, h + i, row, 0, 0}, out, convert_float128_to_bfloat128(y, SW_RHNE));
  }
}

// Joins the splits of four heads: all sums on the largest maximum.
static inline void rs_merge(tensor part, tensor stat, tensor out, int h, int row, int splits) {
  float64 m = RA_LOW, z = 0.0f;
  #pragma clang loop unroll(full)
  for (int i = 0; i < 2 * RA_Q; ++i) g_out[i] = 0.0f;
  #pragma clang loop unroll(disable)
  for (int s = 0; s < splits; ++s) {
    const float64 ms = v_f32_ld_tnsr_b((int5){0, h >> 2, row, s, 0}, stat);
    const float64 zs = v_f32_ld_tnsr_b((int5){64, h >> 2, row, s, 0}, stat);
    const float64 top = v_f32_max_b(m, ms);
    const float64 f = tpc_exp_f32_safe(m - top), fs = tpc_exp_f32_safe(ms - top);
    m = top;
    z = v_f32_mac_b(zs, fs, z * f, 0);
    const float64 fq[RA_Q] = {RA_OF_QUERY(f, 0), RA_OF_QUERY(f, 1), RA_OF_QUERY(f, 2), RA_OF_QUERY(f, 3)};
    const float64 gq[RA_Q] = {RA_OF_QUERY(fs, 0), RA_OF_QUERY(fs, 1), RA_OF_QUERY(fs, 2), RA_OF_QUERY(fs, 3)};
    #pragma clang loop unroll(full)
    for (int i = 0; i < RA_Q; ++i) {
      const float64 e = v_f32_ld_tnsr_b((int5){0, h + i, row, s, 0}, part);
      const float64 o = v_f32_ld_tnsr_b((int5){64, h + i, row, s, 0}, part);
      g_out[2 * i] = v_f32_mac_b(e, gq[i], g_out[2 * i] * fq[i], 0);
      g_out[2 * i + 1] = v_f32_mac_b(o, gq[i], g_out[2 * i + 1] * fq[i], 0);
    }
  }
  rs_store_out(out, h, row, z);
}

// 1 when `t` holds blocks of 128 rows of 128 values in this build's form.
static inline int rs_blocks_ok(tensor t) {
#ifdef RS_FP4
  return kvq_key_rows(t) == RA_BLK;
#else
  return get_dim_size(t, 0) == RA_BLK && get_dim_size(t, 1) == RA_BLK;
#endif
}

static inline int rs_covers(tensor q, tensor k, int5 begin, int5 end, const rs_launch l) {
  const int heads = get_dim_size(q, 1);
  return get_dim_size(q, 0) == RA_BLK && rs_blocks_ok(k) &&
         ((begin[0] | end[0]) & (RA_Q - 1)) == 0 && l.kv_heads > 0 && l.splits > 0 && heads >= RA_Q * l.kv_heads &&
         l.window >= 0 && l.ring >= 0 && (l.ring == 0 || (l.window > 0 && (l.ring << 7) >= l.window));
}

static inline void rs_refuse(tensor out, int5 begin, int5 end) {
  for (int row = begin[1]; row < end[1]; ++row) {
    for (int h = begin[0]; h < end[0]; ++h) {
      v_bf16_st_tnsr((int5){0, h, row, 0, 0}, out, (bfloat128)(ushort128)(unsigned short)0x7FC0);
    }
  }
}

void main(tensor q, tensor k, tensor k_scales, tensor v, tensor v_scales, tensor table, tensor meta, tensor part,
          tensor stat, tensor out, float scale, int mode, int window, int ring, int kv_heads, int splits) {
  const int5 begin = get_index_space_offset(), end = begin + get_index_space_size();
#ifdef RS_FP4
  const int blocks = (kv_heads > 0) ? (int)get_dim_size(k, 3) / kv_heads : 0;
  g_heads = kv_heads;
#else
  const int blocks = get_dim_size(k, 3);
#endif
  const rs_launch l = {scale, window, ring, kv_heads, splits, blocks, get_dim_size(table, 0)};
  if (!rs_covers(q, k, begin, end, l)) {
    // The pass that writes out says so; with splits that is the merge, which gets the same scalars.
    if (mode != 0 || splits <= 1) rs_refuse(out, begin, end);
    return;
  }
  const int per_kv = get_dim_size(q, 1) / kv_heads;
  ra_patterns();
  for (int row = begin[1]; row < end[1]; ++row) {
    for (int h = begin[0]; h < end[0]; h += RA_Q) {
      if (mode != 0) {
        rs_merge(part, stat, out, h, row, splits);
        continue;
      }
      const int last = s_i32_ld_g((__global int *)gen_addr((int5){1, row, 0, 0, 0}, meta));
      for (int s = begin[2]; s < end[2]; ++s) {
        ra_begin(q, h, row);
        rs_keys(k, k_scales, v, v_scales, table, row, h / per_kv, last, s, l);
        if (splits > 1) {
          rs_store(part, stat, h, row, s);
        } else {
          ra_finish(out, h, row);
        }
      }
    }
  }
}
