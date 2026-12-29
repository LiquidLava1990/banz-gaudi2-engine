// SPDX-License-Identifier: Apache-2.0
#ifndef CORE_KV_FP4_H
#define CORE_KV_FP4_H
// Keys, values and latents in FP4 E2M1 pages: the card side of engine/include/banz/core/attention/kv_page_fp4.hpp.
// Pure VPU: no SFU LUT, no .rodata, no scalar global store.

#ifndef KVQ_PACK_ONLY
#include "banz_e2m1.h"
#endif

#ifndef KVQ_INL
#define KVQ_INL static inline __attribute__((always_inline))
#endif

// KVQ_KEY_FINE: the key rows of keys and values no graph rounded before. Their scale byte b stands for the BF16 bits
// 0x3600 + 16 b, as in the latent rows (3 mantissa bits, 2^-19 to 7,680), so a block's largest value lands near code 6
// where a power of two wastes up to half the range. The codes, the lines and the places of the scale bytes are the same.
#define KVQ_LINE 256
#define KVQ_LATENT_HALF ((unsigned short)0x4500u)  // BF16 bits of 0.5 x 2^12: latent scales are read 2^12 too small
#define KVQ_KEY_HALF ((unsigned short)0x3F00u)     // BF16 bits of 0.5
#define KVQ_SWAP_GRP                                                                        \
  (SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | \
   SW_DUAL_GROUP3_EN)
#define KVQ_DUALS (SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)
#define KVQ_TO_G0 (SW_GROUP0_EN | KVQ_DUALS)  // group 1 moved into group 0, group 1 kept
#define KVQ_TO_G1 (SW_GROUP1_EN | KVQ_DUALS)  // group 0 moved into group 1, group 0 kept

#ifdef __TPC__
#define KVQ_LD_STREAM(at, t) v_u8_ld_tnsr_b((at), (t), SW_L0CS)
#else
#define KVQ_LD_STREAM(at, t) v_u8_ld_tnsr_b((at), (t))
#endif

// Rows a block of the pool view `t` holds, at the model's ratios 1 and 2; 0 when `t` holds no FP4 blocks.
KVQ_INL int kvq_latent_rows(tensor t) {
  const int lines = (int)get_dim_size(t, 1);
  if ((int)get_dim_size(t, 0) != KVQ_LINE) return 0;
  return lines == 144 ? 128 : (lines == 72 ? 64 : 0);
}

KVQ_INL int kvq_key_rows(tensor t) {
  const int lines = (int)get_dim_size(t, 1);
  if ((int)get_dim_size(t, 0) != KVQ_LINE) return 0;
  return lines == 34 ? 128 : (lines == 17 ? 64 : 0);
}

// ---- Unpack ----
#ifndef KVQ_PACK_ONLY

// The value of code c in every 16-bit lane with lane % 16 == c, `half` the BF16 bits that stand for 0.5.
KVQ_INL bfloat128 kvq_table(const unsigned short half_bits) {
  return (bfloat128)e2m1_bf16(read_lane_id_2b_b() & (unsigned short)15u, (ushort128)half_bits);
}

// Dual group 0 in every dual group.
KVQ_INL uchar256 kvq_spread(const uchar256 x) {
  return v_u8_mov_dual_group_all_b(x, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
}

// Row `row` of latent block `blk`: its line of 512 codes, and its 32 scale bytes in bytes 0 to 31.
KVQ_INL uchar256 kvq_ld_latent_codes(tensor t, int row, int blk) {
  return KVQ_LD_STREAM(((int5){0, row, 0, blk, 0}), t);
}
KVQ_INL uchar256 kvq_ld_latent_scales(tensor t, int row, int blk, int rows) {
  return v_u8_ld_tnsr_partial_b((int5){(row & 7) << 5, rows + (row >> 3), 0, blk, 0}, t, (char)31, 0, 0);
}

// Shuffle index of chunk 0's scale bytes: the low byte of each 16-bit lane takes byte lane / 16, the high byte none.
KVQ_INL ushort128 kvq_latent_index(void) {
  return (read_lane_id_2b_b() >> (unsigned short)4u) | (unsigned short)0x80u;
}

// Values 128 c to 128 c + 127 of a latent row: `scales` spread (kvq_spread), `table` of KVQ_LATENT_HALF, `index` as
// above. A scale byte b stands for the BF16 bits 0x3000 | b << 4, the scale over 2^12; the table holds the 2^12.
KVQ_INL bfloat128 kvq_latent_chunk(const uchar256 codes, const uchar256 scales, const int c, const bfloat128 table,
                                   const ushort128 index) {
  const ushort128 nib = ((ushort128)codes >> (unsigned short)(c << 2)) & (unsigned short)15u;
  const ushort128 at = index + (unsigned short)(c << 3);
  const ushort128 b = (ushort128)v_u8_shuffle_b(scales, (uchar256)at, 0, (uchar256)(ushort128)(unsigned short)0x0300u);
  const bfloat128 m = v_bf16_shuffle_b(table, (uchar256)(nib | (unsigned short)0x80u), 0, table);
  return v_bf16_mul_b(m, (bfloat128)(b << (unsigned short)4u));
}

// Row `row` of index key block `blk` (`rows` rows a block), 128 values; `table` of KVQ_KEY_HALF.
KVQ_INL bfloat128 kvq_ld_key(tensor t, int row, int blk, int rows, const bfloat128 table) {
  const uchar256 c = v_u8_ld_tnsr_partial_b((int5){(row & 3) << 6, row >> 2, 0, blk, 0}, t, (char)63, 0, 0);
  const uchar256 s = v_u8_ld_tnsr_partial_b((int5){(row & 63) << 2, (rows >> 2) + (row >> 6), 0, blk, 0}, t, (char)3, 0, 0);
  const uint64 dg = read_lane_id_4b_b() >> 4u;
  // Dual group d wants nibble d: shifted to the top of its 16-bit lane, then down, so no neighbour bit survives.
  const ushort128 top = (ushort128)v_u32_shl_b((uint64)kvq_spread(c), (int64)(12u - (dg << 2u)));
  const bfloat128 m = v_bf16_shuffle_b(table, (uchar256)((top >> (unsigned short)12u) | (unsigned short)0x80u), 0, table);
  const ushort128 at = (read_lane_id_2b_b() >> (unsigned short)5u) | (unsigned short)0x80u;
  const ushort128 e = (ushort128)v_u8_shuffle_b(kvq_spread(s), (uchar256)at, 0, 0);
#ifdef KVQ_KEY_FINE
  return v_bf16_mul_b(m, (bfloat128)((e << (unsigned short)4u) + (unsigned short)0x3600u));
#else
  return v_bf16_mul_b(m, (bfloat128)(e << (unsigned short)7u));
#endif
}

#endif
// ---- Pack ----

// The largest value of every 16 lanes of `a`, in each of them, for a vector whose two groups (lanes 0 to 15 and 16 to 31
// of each dual group) hold the same values: a shuffle takes its group bit (index bit 5) from one lane for the whole
// vector (see the LU unpack header), so it may only read a group whose twin holds the same data.
KVQ_INL bfloat128 kvq_max16(bfloat128 a) {
  const ushort128 in = read_lane_id_2b_b() & (unsigned short)15u;
  a = v_bf16_max_b(a, v_bf16_shuffle_b(a, (uchar256)((in ^ (unsigned short)8u) | (unsigned short)0x80u), 0, a));
  a = v_bf16_max_b(a, v_bf16_shuffle_b(a, (uchar256)((in ^ (unsigned short)4u) | (unsigned short)0x80u), 0, a));
  a = v_bf16_max_b(a, v_bf16_shuffle_b(a, (uchar256)((in ^ (unsigned short)2u) | (unsigned short)0x80u), 0, a));
  return v_bf16_max_b(a, v_bf16_shuffle_b(a, (uchar256)((in ^ (unsigned short)1u) | (unsigned short)0x80u), 0, a));
}

// The largest |x| of every 16 lanes, in each of them; `pair` joins the two groups of a dual group (32 values). Without
// `pair` each group is reduced on a copy whose twin group holds it too (as the FP4 fake quant kernel does).
KVQ_INL bfloat128 kvq_amax(const bfloat128 x, const int pair) {
  const bfloat128 a = v_bf16_abs_b(x);
  if (pair) return kvq_max16(v_bf16_max_b(a, v_bf16_mov_group_b(a, 0xFFFFFFFFu, KVQ_SWAP_GRP, 0)));
  const bfloat128 g0 = kvq_max16(v_bf16_mov_group_b(a, 0xFFFFFFFFu, KVQ_TO_G1, a));
  const bfloat128 g1 = kvq_max16(v_bf16_mov_group_b(a, 0xFFFFFFFFu, KVQ_TO_G0, a));
  return v_bf16_mov_group_b(g1, 0xFFFFFFFFu, KVQ_TO_G1, g0);
}

// The E4M3 scale of blocks already on the FP4 grid: amax / 6 as the IEEE quotient (as the fake quant kernel makes it),
// then the next grid value up. Up, not nearest: a block at scale 2 x 2^-9 may peak at 4, and 8 / 6 must give 2 again.
KVQ_INL bfloat128 kvq_scale_e4m3(const bfloat128 amax) {
  const float64 a = v_f32_max_b(v_convert_bf16_to_f32_all_b(amax).v1, 0x1.8p-7f);
  const float64 neg6 = -6.0f, inv6 = 1.0f / 6.0f;
  const float64 q0 = a * inv6;
  const float64 q = v_f32_min_b(v_f32_mac_b(v_f32_mac_b(q0, neg6, a, 0), inv6, q0, 0), 448.0f);
  const float64 p2 = v_f32_max_b((float64)((uint64)q & 0x7F800000u), 0x1p-6f);
  const float64 magic = p2 * 1572864.0f;
  const float64 r = (q + magic) - magic;
  const float64 s = v_f32_sel_grt_f32_b(q, r, r + p2 * 0.125f, r);
  return convert_float128_to_bfloat128((float128){s, s}, SW_RHNE);
}

// The E8M0 scale, as the fake quant kernel's mode 0. A block that peaks at 3 comes back at half the scale and
// twice the codes: the same values.
KVQ_INL bfloat128 kvq_scale_e8m0(const bfloat128 amax) {
  const float64 ratio = v_f32_max_b(v_convert_bf16_to_f32_all_b(amax).v1, 0x1.8p-124f) * (1.0f / 6.0f);
  const uint64 bits = (uint64)ratio;
  const float64 pow2 = (float64)(bits & 0x7F800000u);
  const float64 s = v_f32_sel_eq_u32_b(bits & 0x007FFFFFu, 0u, pow2, pow2 * 2.0f);
  return convert_float128_to_bfloat128((float128){s, s}, SW_RHNE);
}

// The fine scale: amax / 6, up to the next number with 3 mantissa bits, inside the byte's range.
KVQ_INL bfloat128 kvq_scale_fine(const bfloat128 amax) {
  const float64 q = v_convert_bf16_to_f32_all_b(amax).v1 * (1.0f / 6.0f);
  const float64 up = (float64)(((uint64)q + 0x000FFFFFu) & 0xFFF00000u);
  const float64 s = v_f32_min_b(v_f32_max_b(up, 0x1p-19f), 7680.0f);
  return convert_float128_to_bfloat128((float128){s, s}, SW_RHNE);
}

#ifdef KVQ_KEY_FINE
#define KVQ_KEY_SCALE(AMAX) kvq_scale_fine(AMAX)
#define KVQ_KEY_BYTE(S) (((((uint64)(S)) >> 16u) - 0x3600u) >> 4u)
#else
#define KVQ_KEY_SCALE(AMAX) kvq_scale_e8m0(AMAX)
#define KVQ_KEY_BYTE(S) ((uint64)(S) >> 23u)
#endif

// 1 where |x| (bits `a`) is above `mid` x s. Both are positive BF16 numbers, so their bits compare as integers.
KVQ_INL ushort128 kvq_above(const ushort128 a, const bfloat128 s, const bf16 mid) {
  const ushort128 t = (ushort128)v_bf16_mul_b(s, (bfloat128)mid);
  return v_u16_sel_less_u16_b(t, a, (ushort128)(unsigned short)1u, (ushort128)(unsigned short)0u);
}

// The E2M1 code of every lane of x over its scale s; a zero is code 0.
KVQ_INL ushort128 kvq_codes(const bfloat128 x, const bfloat128 s) {
  const ushort128 a = (ushort128)v_bf16_abs_b(x);
  const ushort128 lo = kvq_above(a, s, (bf16)0.25f) + kvq_above(a, s, (bf16)0.75f) + kvq_above(a, s, (bf16)1.25f) +
                       kvq_above(a, s, (bf16)1.75f);
  const ushort128 m = lo + kvq_above(a, s, (bf16)2.5f) + kvq_above(a, s, (bf16)3.5f) + kvq_above(a, s, (bf16)5.0f);
  const ushort128 sign = ((ushort128)x >> (unsigned short)12u) & (unsigned short)8u;
  return v_u16_sel_eq_u16_b(m, (unsigned short)0u, m, m | sign);
}

// The four dual groups' bits joined, in each of them.
KVQ_INL uint64 kvq_or_dual_groups(uint64 x) {
  x = x | v_u32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  return x | v_u32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
}

// Row `r` of src (512 values on the FP4 grid) into row `row` of latent block `blk`.
KVQ_INL void kvq_st_latent(tensor src, int r, tensor dst, int row, int blk, int rows) {
  const uchar256 lid = read_lane_id_1b_b();
  const uchar256 key = (lid & (unsigned char)31u) - (lid >> (unsigned char)5u);  // 8 c on byte 8 c + g of group g
  ushort128 codes = (ushort128)(unsigned short)0u;
  uchar256 sc = (uchar256)(unsigned char)0u;
#pragma clang loop unroll(full)
  for (int c = 0; c < 4; ++c) {
    const bfloat128 x = v_bf16_ld_tnsr_b((int5){c << 7, r, 0, 0, 0}, src);
    const bfloat128 s = kvq_scale_e4m3(kvq_amax(x, 0));
    codes = codes | (kvq_codes(x, s) << (unsigned short)(c << 2));
    const ushort128 b = (((ushort128)s - (unsigned short)0x0600u) >> (unsigned short)4u) & (unsigned short)0xFFu;
    sc = v_u8_sel_eq_u8_b(key, (unsigned char)(c << 3), (uchar256)(b | (b << (unsigned short)8u)), sc);
  }
  v_u8_st_tnsr((int5){0, row, 0, blk, 0}, dst, (uchar256)codes, 0);
  uint64 all = kvq_or_dual_groups((uint64)sc);
  all = all | v_u32_mov_group_b(all, 0xFFFFFFFFu, KVQ_SWAP_GRP, 0);
  v_u8_st_tnsr_partial((int5){(row & 7) << 5, rows + (row >> 3), 0, blk, 0}, dst, (uchar256)all, (char)31, 0, 0);
}

// Accept a register so a producer need not stage a BF16 head in HBM.
KVQ_INL void kvq_st_key_vec(bfloat128 x, tensor dst, int row, int blk, int rows) {
  const uint64 dg = read_lane_id_4b_b() >> 4u;
  const bfloat128 s = KVQ_KEY_SCALE(kvq_amax(x, 1));
  const uint64 codes = kvq_or_dual_groups(v_u32_shl_b((uint64)kvq_codes(x, s), (int64)(dg << 2u)));
  const uint64 e = kvq_or_dual_groups(v_u32_shl_b(KVQ_KEY_BYTE(s), (int64)(dg << 3u)));
  v_u8_st_tnsr_partial((int5){(row & 3) << 6, row >> 2, 0, blk, 0}, dst, (uchar256)codes, (char)63, 0, 0);
  v_u8_st_tnsr_partial((int5){(row & 63) << 2, (rows >> 2) + (row >> 6), 0, blk, 0}, dst, (uchar256)e, (char)3, 0, 0);
}

KVQ_INL void kvq_st_key(tensor src, int r, tensor dst, int row, int blk, int rows) {
  kvq_st_key_vec(v_bf16_ld_tnsr_b((int5){0, r, 0, 0, 0}, src), dst, row, blk, rows);
}

#endif
