// SPDX-License-Identifier: Apache-2.0
// Linear MXFP4 to FP8_143 (E4M3FN) unpack using precomputed channel codes.
// X is the 256-weight tile, Y is the column. K must be a multiple of 256.
// Keep L0 enabled: two adjacent hardware unpack reads share one 256 B line.
// Zero VLM spills, zero .rodata, metadata LUT flag 0x00.
#include "../common/core_mxfp4_unpack.h"

#define MX_INLINE static inline __attribute__((always_inline))
typedef struct { uchar256 a, b, c, d; } Codes4;

MX_INLINE Codes4 load4(tensor w, int tile, int col) {
  int5 p = {tile << 7, col, 0, 0, 0};
  Codes4 u;
  u.a = v_u8_ld_tnsr_b(p, w, F8U_LD_LIN4); p[0] += 128;
  u.b = v_u8_ld_tnsr_b(p, w, F8U_LD_LIN4); p[0] += 128;
  u.c = v_u8_ld_tnsr_b(p, w, F8U_LD_LIN4); p[0] += 128;
  u.d = v_u8_ld_tnsr_b(p, w, F8U_LD_LIN4);
  return u;
}

#define MX_F8_EMIT(U, SD) \
  F8U_LIN_QUAD_5OP_D((U).a, (U).b, (U).c, (U).d, SD, ix0, ix1, ix2, ix3, lut, d0, d1, d2, d3, out, dst)
#define MX_FULL(U, Q) do {                                                       \
    uchar256 sd = SLUT_REPLICATE(sc, ((Q) >> 1), 0);                             \
    if ((Q) & 1) sd = v_u8_mov_group_b(sd, 0xFFFFFFFFu, F8U_SWAP_GRP, 0);       \
    MX_F8_EMIT(U, sd);                                                           \
  } while (0)

void main(tensor weights, tensor scales, tensor out, tensor channel, int tiles, int cols) {
  if ((int)get_dim_size(channel, 0) < cols) return;
  const uchar256 lane = read_lane_id_1b_b();
  const uchar256 lut = f8u_build_signed_e2m1_lut(lane);
  const uchar256 pot = slut_pot_table(lane);
  const uchar256 ix0 = (lane >> (unsigned char)5u) | (unsigned char)0x80u;
  const uchar256 ix1 = v_u8_add_b(ix0, (unsigned char)8u);
  const uchar256 ix2 = v_u8_add_b(ix0, (unsigned char)16u);
  const uchar256 ix3 = v_u8_add_b(ix0, (unsigned char)24u);

  if (tiles <= 0 || tiles > 0x7fffff || cols <= 0 ||
      (int)get_dim_size(weights, 0) < (tiles << 7) || (int)get_dim_size(weights, 1) < cols ||
      (int)get_dim_size(scales, 0) < (tiles << 3) || (int)get_dim_size(scales, 1) < cols ||
      (int)get_dim_size(out, 0) < (tiles << 8) || (int)get_dim_size(out, 1) < cols) return;

  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int first = s_i32_max(beg[0], 0), last = s_i32_min(end[0], tiles);
  const int limit = s_i32_min(end[1], cols);
  if (first >= last) return;

#pragma clang loop unroll(disable)
  for (int n = s_i32_max(0, beg[1]); n < limit; ++n) {
    const unsigned char cc = s_u8_ld_g(gen_addr((int5){n, 0, 0, 0, 0}, channel));
    int5 dst = {first << 8, n, 0, 0, 0};
#pragma clang loop unroll(disable)
    for (int t = first; t < last; t += 16) {
      const int take = s_i32_min(16, last - t);
      const int5 at = {t << 3, n, 0, 0, 0};
      const uchar256 raw = v_u8_ld_tnsr_partial_b(at, scales, (char)((take << 3) - 1), 0, 0);
      const uchar256 sc = slut_pot_scales((uchar256)cc, raw, pot);
      uchar256 d0 = lut, d1 = lut, d2 = lut, d3 = lut;

      // Complete 4096-weight block: four independent loads before each emit.
      if (take == 16) {
        const Codes4 a = load4(weights, t, n);
        const Codes4 b = load4(weights, t + 4, n);
        MX_FULL(a, 0);
        const Codes4 c = load4(weights, t + 8, n);
        MX_FULL(b, 1);
        const Codes4 d = load4(weights, t + 12, n);
        MX_FULL(c, 2);
        MX_FULL(d, 3);
        continue;
      }

      const int full = take & ~3;
#pragma clang loop unroll(disable)
      for (int j = 0; j < full; j += 4) {
        const Codes4 u = load4(weights, t + j, n);
        uchar256 sd = j < 8 ? SLUT_REPLICATE(sc, 0, 0) : SLUT_REPLICATE(sc, 1, 0);
        if (j & 4) sd = v_u8_mov_group_b(sd, 0xFFFFFFFFu, F8U_SWAP_GRP, 0);
        MX_F8_EMIT(u, sd);
      }
      if (take != full) {
        uchar256 sd = full < 8 ? SLUT_REPLICATE(sc, 0, 0) : SLUT_REPLICATE(sc, 1, 0);
        if (full & 4) sd = v_u8_mov_group_b(sd, 0xFFFFFFFFu, F8U_SWAP_GRP, 0);
#pragma clang loop unroll(disable)
        for (int j = full; j < take; ++j) {
          const uchar256 u = v_u8_ld_tnsr_b((int5){(t + j) << 7, n, 0, 0, 0}, weights, F8U_LD_LIN4);
          const uchar256 ix = v_u8_add_b(ix0, (unsigned char)((j - full) << 3));
          v_f8_st_tnsr(dst, out, f8u_convert_tile(u, v_u8_shuffle_b(sd, ix, 0, sd), lut), 0);
          dst[0] += 256;
        }
      }
    }
  }
}
