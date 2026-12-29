// SPDX-License-Identifier: Apache-2.0
// SWZ-0x100 input, precomputed channel codes. Default output matches SLUT_LU.
// Build separately with -DSWZ_KPERM=0 for natural-order activation consumers.
#include "../common/core_mxfp4_unpack.h"

#ifndef SWZ_KPERM
#define SWZ_KPERM 1
#endif
#define SZ_INLINE static inline __attribute__((always_inline))
#define SZ_LOOP _Pragma("clang loop unroll(disable)")

SZ_INLINE int sz_valid(tensor w, tensor s, tensor o, tensor cc, unsigned int t, unsigned int n) {
  return get_dim_size(w, 0) == (t << 7) && get_dim_size(w, 1) >= n &&
         get_dim_size(s, 0) >= (t << 3) && get_dim_size(s, 1) >= n &&
         get_dim_size(o, 0) >= (t << 8) && get_dim_size(o, 1) >= n &&
         get_dim_size(cc, 0) >= n;
}

#if SWZ_KPERM
// Read exactly 128 packed bytes. A full unpack load can mix the next
// tile into index bits 4 and 5. Keep both halves of each L0 line cached.
#define SZ_LOAD(P,W) v_u8_ld_tnsr_partial_b((P), (W), 127, 0, F8U_LD_LIN4)
typedef struct { uchar256 a, b, c, d; } SzQuad;
SZ_INLINE SzQuad sz_load4(tensor w, int t, int n) {
  int5 p = {t << 7, n, 0, 0, 0};
  SzQuad v;
  v.a = SZ_LOAD(p, w); p[0] += 128;
  v.b = SZ_LOAD(p, w); p[0] += 128;
  v.c = SZ_LOAD(p, w); p[0] += 128;
  v.d = SZ_LOAD(p, w);
  return v;
}
#define SZ_EMIT(V,S) F8U_LIN_QUAD_5OP_D((V).a,(V).b,(V).c,(V).d,S,ix0,ix1,ix2,ix3,lut,d0,d1,d2,d3,o,dst)
#define SZ_ONE f8u_convert_tile
#else
#define SZ_LOAD(P,W) v_u8_ld_tnsr_partial_b((P), (W), 127, 0, 0)
typedef struct { uchar256 a, b; } SzQuad;
SZ_INLINE SzQuad sz_load4(tensor w, int t, int n) {
  int5 p = {t << 7, n, 0, 0, 0};
  SzQuad v;
  v.a = v_u8_ld_tnsr_b(p, w, 0); p[0] += 256;
  v.b = v_u8_ld_tnsr_b(p, w, 0);
  return v;
}
#define SZ_EMIT(V,S) F8U_SWZ_QUAD_65OP_D((V).a,(V).b,S,ix0,ix1,ix2,ix3,lut,d0,d1,d2,d3,o,dst)
#define SZ_ONE f8u_convert_swz_half
#endif

SZ_INLINE void sz_columns(tensor w, tensor s, tensor o, tensor cc, int first, int count,
                          int begin, int end, uchar256 lut, uchar256 pot, uchar256 ix0) {
  const uchar256 ix1 = v_u8_add_b(ix0, (unsigned char)8u);
  const uchar256 ix2 = v_u8_add_b(ix0, (unsigned char)16u);
  const uchar256 ix3 = v_u8_add_b(ix0, (unsigned char)24u);
  // Vector global byte broadcast, issued a column ahead. The final
  // iteration reuses the last valid address, even for one-column boxes.
  uchar256 next_code = v_u8_ld_g(gen_addr((int5){begin,0,0,0,0}, cc));
  SZ_LOOP for (int n = begin; n < end; ++n) {
    const uchar256 code = next_code;
    const int nn = n + 1 < end ? n + 1 : n;
    next_code = v_u8_ld_g(gen_addr((int5){nn,0,0,0,0}, cc));
    const int5 at = {first << 3,n,0,0,0};
    const uchar256 raw = v_u8_ld_tnsr_partial_b(at, s, (char)((count << 3) - 1), 0, 0);
    const uchar256 sc = slut_pot_scales(code, raw, pot);
    int5 dst = {first << 8,n,0,0,0};
    uchar256 d0 = lut, d1 = lut, d2 = lut, d3 = lut;
    // Each complete octet uses one 64-byte scale group. Issue both
    // quads before converting the first, including on the 9-tile path.
    int j = 0;
    SZ_LOOP for (; j + 8 <= count; j += 8) {
      const SzQuad a = sz_load4(w, first + j, n);
      const SzQuad b = sz_load4(w, first + j + 4, n);
      const uchar256 lo = j ? SLUT_REPLICATE(sc, 1, 0) : SLUT_REPLICATE(sc, 0, 0);
      const uchar256 hi = v_u8_mov_group_b(lo, 0xffffffffu, F8U_SWAP_GRP, 0);
      SZ_EMIT(a, lo);
      SZ_EMIT(b, hi);
    }
    // One exact 128-byte read at K=2304. Also covers split X boxes.
    if (j < count) {
      const uchar256 tail = j ? SLUT_REPLICATE(sc, 1, 0) : SLUT_REPLICATE(sc, 0, 0);
      uchar256 ix = ix0;
      SZ_LOOP for (; j < count; ++j) {
        const int5 p = {(first + j) << 7,n,0,0,0};
        const uchar256 u = SZ_LOAD(p,w);
        const uchar256 scale = v_u8_shuffle_b(tail, ix, 0, tail);
        v_f8_st_tnsr(dst, o, SZ_ONE(u, scale, lut), 0);
        dst[0] += 256;
        ix = v_u8_add_b(ix, (unsigned char)8u);
      }
    }
  }
}

void main(tensor in_packed_w, tensor in_scales, tensor out_sram_f8, tensor t_c_code,
          tensor t_c_scale, tensor in_packed_w3, tensor in_scales3, tensor out_sram_f8_w3,
          tensor t_c_code3, int num_tiles_k, int num_cols_n, int mode) {
  (void)t_c_scale;
  const int dual = mode == 3 || mode == 0x103;
  if (!dual && mode != 1 && mode != 0x101) return;
  const int t = num_tiles_k > 0 ? num_tiles_k : (int)(get_dim_size(in_packed_w, 0) >> 7);
  const int n = num_cols_n > 0 ? num_cols_n : (int)get_dim_size(in_packed_w, 1);
  if ((t != 9 && t != 16) || n <= 0 || n > 0x3fffffff) return;
  if (!sz_valid(in_packed_w, in_scales, out_sram_f8, t_c_code, t, n)) return;
  if (dual && !sz_valid(in_packed_w3, in_scales3, out_sram_f8_w3, t_c_code3, t, n)) return;
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int first = s_i32_max(beg[0], 0), count = s_i32_min(end[0], t) - first;
  const int low = s_i32_max(beg[1], 0), high = s_i32_min(end[1], dual ? 2*n : n);
  if (count <= 0 || low >= high || beg[2] || beg[3] || beg[4]) return;
  const uchar256 lane = read_lane_id_1b_b();
  const uchar256 lut = f8u_build_signed_e2m1_lut(lane);
  const uchar256 pot = slut_pot_table(lane);
#if SWZ_KPERM
  // Lane i consumes k = (i >> 1) + 128*(i & 1), so its scale is
  // block (i >> 6) + 4*(i & 1), never i >> 5 as for linear weights.
  const uchar256 ix_hi = v_u8_shr_b(lane, (signed char)6, 0, (uchar256)0, 1, 0);
  const uchar256 ix_lo = v_u8_shl_b(v_u8_and_b(lane, (unsigned char)1u, 0, (uchar256)0, 1, 0), (signed char)2, 0, (uchar256)0, 1, 0);
  const uchar256 ix = v_u8_or_b(v_u8_or_b(ix_hi, ix_lo, 0, (uchar256)0, 1, 0), (unsigned char)0x80u, 0, (uchar256)0, 1, 0);
#else
  const uchar256 ix = (lane >> (unsigned char)5u) | (unsigned char)0x80u;
#endif
  if (low < n)
    sz_columns(in_packed_w, in_scales, out_sram_f8, t_c_code, first, count,
               low, s_i32_min(high, n), lut, pot, ix);
  if (dual && high > n)
    sz_columns(in_packed_w3, in_scales3, out_sram_f8_w3, t_c_code3, first, count,
               s_i32_max(low - n, 0), high - n, lut, pot, ix);
}
