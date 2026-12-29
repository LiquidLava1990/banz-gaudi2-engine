// SPDX-License-Identifier: Apache-2.0
// Linear mode 0. Grid [tiles, cols], 256 weights and eight UE8M0 bytes per tile.
#include "../common/banz_e2m1.h"

#define MX_INLINE static inline __attribute__((always_inline))

MX_INLINE uchar256 load_codes(tensor weights, int5 p) {
  // A full unpack puts the next 128 bytes in bits 7:4 of these lanes.
  // Limit the input, since bit 5 controls the source group of the shuffle.
  return v_u8_ld_tnsr_partial_b(p, weights, 127, 0, SW_UNPACK | SW_UNPCK_4_TO_8);
}

MX_INLINE bfloat128 spread(bfloat128 x) {
  return v_bf16_mov_dual_group_all_b(x, 0xffffffffu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
}

MX_INLINE bfloat128 rotate(bfloat128 x) {
  return v_bf16_mov_dual_group_all_b(x, 0xffffffffu, 1, 2, 3, 0, MkWrA(3, 3, 3, 3), 0);
}

MX_INLINE void emit_tile(tensor out, int5 dst, uchar256 codes, uchar256 groups,
                         uchar256 tag, uchar256 ix, bfloat128 lut,
                         bfloat128 scale, bfloat128 half_scale) {
  // In dual group d, build table d in group 0 and table d+4 in group 1.
  const bfloat128 h = v_bf16_shuffle_b(half_scale, ix, 0, half_scale);
  const bfloat128 s = v_bf16_shuffle_b(scale, ix, 0, scale);
  const bfloat128 values = v_bf16_mul_b(v_bf16_mul_b(lut, h), s);

  // Stride 2 writes even bytes. Income supplies bit 5 in the odd bytes.
  // Before reordering, even contains blocks 0,2,4,6 and odd holds 1,3,5,7.
  const uchar256 enabled = codes | tag;
  const uchar256 even = v_u8_unpack_b(enabled, SW_GROUP_0 | SW_STRIDE_2, groups);
  const uchar256 odd = v_u8_unpack_b(enabled, SW_GROUP_1 | SW_STRIDE_2, groups);
  // Gather two dual groups at once. Fill the odd destinations last.
  uchar256 lo = v_u8_mov_dual_group_all_b(even, 0xffffffffu, 0, 0, 1, 1, MkWrA(3, 3, 3, 3), 0);
  uchar256 hi = v_u8_mov_dual_group_all_b(even, 0xffffffffu, 2, 2, 3, 3, MkWrA(3, 3, 3, 3), 0);
  lo = v_u8_mov_dual_group_all_b(odd, 0xffffffffu, 0, 0, 1, 1, MkWrA(0, 3, 0, 3), lo);
  hi = v_u8_mov_dual_group_all_b(odd, 0xffffffffu, 2, 2, 3, 3, MkWrA(0, 3, 0, 3), hi);
  const bfloat128 a = v_bf16_shuffle_b(values, lo, 0, (bfloat128)lo);
  const bfloat128 b = v_bf16_shuffle_b(values, hi, 0, (bfloat128)hi);
  v_bf16_st_tnsr(dst, out, a);
  dst[0] += 128;
  v_bf16_st_tnsr(dst, out, b);
}

#define MX_EMIT(U, IX) do {                                                 \
    emit_tile(out, dst, (U), groups, tag, (IX), lut, sd, hd);                \
    dst[0] += 256;                                                          \
  } while (0)

void main(tensor weights, tensor scales, tensor out, int tiles, int cols,
          int mode, float global_scale) {
  (void)global_scale;
  if (mode != 0 || tiles <= 0 || tiles > 0x7fffff || cols <= 0) return;
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int first = s_i32_max(0, beg[0]);
  const int last = s_i32_min(tiles, end[0]);
  const int limit = s_i32_min(cols, end[1]);
  if (first >= last) return;

  const ushort128 lane = read_lane_id_2b_b();
  const bfloat128 lut = (bfloat128)e2m1_bf16(lane & (unsigned short)15u,
                                             (ushort128)(unsigned short)0x3f00u);
  const uchar256 groups = (read_lane_id_1b_b() >> (unsigned char)2u) & (unsigned char)0x20u;
  const uchar256 tag = groups | (unsigned char)0x80u;
  // Scales are packed as two tiles per 16-lane source group.
  const ushort128 slot = (lane >> (unsigned short)5u) |
                         ((lane & (unsigned short)16u) >> (unsigned short)2u) |
                         (unsigned short)0x80u;
  const uchar256 ix0 = (uchar256)(slot | (slot << (unsigned short)8u));
  const uchar256 ix1 = v_u8_add_b(ix0, (unsigned char)8u);
  const uchar256 ix2 = v_u8_add_b(ix0, (unsigned char)32u);
  const uchar256 ix3 = v_u8_add_b(ix0, (unsigned char)40u);

#pragma clang loop unroll(disable)
  for (int n = s_i32_max(0, beg[1]); n < limit; ++n) {
    int5 src = {first << 7, n, 0, 0, 0};
    int5 dst = {first << 8, n, 0, 0, 0};
#pragma clang loop unroll(disable)
    for (int t = first; t < last; t += 16) {
      const int take = s_i32_min(16, last - t);
      const int5 at = {t << 3, n, 0, 0, 0};
      const int sw = SW_UNPACK | SW_UNPCK_8_TO_16;
      const uchar256 raw = take == 16 ? v_u8_ld_tnsr_b(at, scales, sw)
          : v_u8_ld_tnsr_partial_b(at, scales, (char)((take << 3) - 1), 0, sw);
      const ushort128 e = ((ushort128)raw) & (unsigned short)255u;
      const ushort128 bits = v_u16_sel_eq_u16_b(e, (unsigned short)0u, (unsigned short)0x0080u,
                                                e << (unsigned short)7u);
      bfloat128 sc = (bfloat128)v_u16_sel_eq_u16_b(e, (unsigned short)255u, (unsigned short)0x7fc0u, bits);
      bfloat128 hf = (bfloat128)v_u16_sel_eq_u16_b(e, (unsigned short)0u, (unsigned short)0x3f00u,
                                                  (unsigned short)0x3f80u);
      const int full = take & ~3;
      if (full) {
        uchar256 u0 = load_codes(weights, src); src[0] += 128;
        uchar256 u1 = load_codes(weights, src); src[0] += 128;
        uchar256 u2 = load_codes(weights, src); src[0] += 128;
        uchar256 u3 = load_codes(weights, src); src[0] += 128;
        // Only raw codes cross the loop back edge. Drain without reading ahead.
#pragma clang loop unroll(disable)
        for (int j = 4; j < full; j += 4) {
          const bfloat128 sd = spread(sc), hd = spread(hf);
          sc = rotate(sc);
          hf = rotate(hf);
          const uchar256 next0 = load_codes(weights, src); src[0] += 128;
          const uchar256 next1 = load_codes(weights, src); src[0] += 128;
          MX_EMIT(u0, ix0);
          MX_EMIT(u1, ix1);
          const uchar256 next2 = load_codes(weights, src); src[0] += 128;
          const uchar256 next3 = load_codes(weights, src); src[0] += 128;
          MX_EMIT(u2, ix2);
          MX_EMIT(u3, ix3);
          u0 = next0;
          u1 = next1;
          u2 = next2;
          u3 = next3;
        }
        const bfloat128 sd = spread(sc), hd = spread(hf);
        MX_EMIT(u0, ix0);
        MX_EMIT(u1, ix1);
        MX_EMIT(u2, ix2);
        MX_EMIT(u3, ix3);
        sc = rotate(sc);
        hf = rotate(hf);
      }
      if (take != full) {
        const bfloat128 sd = spread(sc), hd = spread(hf);
#pragma clang loop unroll(disable)
        for (int j = 0; j < take - full; ++j) {
          const uchar256 u = load_codes(weights, src);
          src[0] += 128;
          MX_EMIT(u, j == 0 ? ix0 : (j == 1 ? ix1 : ix2));
        }
      }
    }
  }
}
