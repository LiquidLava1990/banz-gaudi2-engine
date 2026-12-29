// SPDX-License-Identifier: Apache-2.0
#ifndef CORE_MXFP4_UNPACK_H
#define CORE_MXFP4_UNPACK_H
// MXFP4 (E2M1 codes, one power of two scale a block of 32) -> FP8_143 with one scale a column, on the card, any model.
// Two ways with the same bytes: the per lane pipeline (f8u_, F8U_) and the scaled table (slut_, SLUT_).
//
// ---- Per lane pipeline: linear nibbles at 5.0 vector ops a tile, SWZ-0x100 nibbles at 6.5.
//
// Core Hardware FP8 Multiply-Convert Pipeline (per 256-weight = 256 B FP8_143 SRAM tile):
//   - Linear (`F8U_LIN_QUAD_5OP_D`, 5.0 VPU ops / 256 B):
//       LD slot (0 VPU):  u = ld_tnsr UNPCK_4_TO_8 (128B L0-cached)
//       VPU ops 1..5:     o = u|0x80; s = shuffle(sc_dg, ix); w = shuffle(lut, o);
//                         p = mul.f8_143 acc_fp32(w, s); r = convert.f32->f8_143 rhne clip_fp(p)
//   - SWZ-0x100 (`F8U_SWZ_QUAD_65OP_D`, 6.5 VPU ops / 256 B, 2x fewer loads, 256B `SW_L0CS`):
//       LD slot (0 VPU):  b = ld_tnsr SW_L0CS (256B streaming = 2 tiles = 512 weights!)
//       Extract (2.5/t):  lo = b|0x80; hi = (b>>4)|0x80; u0,u1 = mov_dg(hi, lo)
//       Scale+FP8 (4/t):  s = shuffle(sc_dg, ix); w = shuffle(lut, u);
//                         p = mul.f8_143 acc_fp32(w, s); r = convert.f32->f8_143 rhne clip_fp(p)
//
// Unified fast path handles ALL `c_code in [7..254]` (hardware `SW_CLIP_FP` clips `d=0` overflow
// 256/384 -> `0x77` = 240.0) AND OCP MX `bs == 255 -> 0x7F` NaN propagation with 0 fallback branches.
// Pure VPU: 0 B .rodata, 0 SFU LUTs, 0 B static VLM (`small_vlm = 1`), 0 VRF spills.

#include "tpc_math_safe.h"

#define F8U_LD_LIN4  (SW_UNPACK | SW_UNPCK_4_TO_8)
#define F8U_SWAP_GRP                                                                        \
  (SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | \
   SW_DUAL_GROUP3_EN)

// Period-16 signed E2M1 -> exact FP8_143 (bias 7) LUT (register-built, 0 B .rodata):
//   0..7:  +0.0 (0x00), +0.5 (0x30), +1.0 (0x38), +1.5 (0x3C),
//          +2.0 (0x40), +3.0 (0x44), +4.0 (0x48), +6.0 (0x4C)
//   8..15: same magnitudes | 0x80 (-0.0 .. -6.0)
static inline uchar256 f8u_build_signed_e2m1_lut(const uchar256 lid) {
  const uchar256 mag = lid & (unsigned char)7u;
  uchar256 lut = (mag << (unsigned char)2u) + (unsigned char)0x30u;
  lut = v_u8_sel_eq_u8_b(mag, (unsigned char)1u, (unsigned char)0x30u, lut);
  lut = v_u8_sel_eq_u8_b(mag, (unsigned char)0u, (unsigned char)0x00u, lut);
  const uchar256 sgn = v_u8_sel_eq_u8_b(
      lid & (unsigned char)8u, (unsigned char)0u, (unsigned char)0u, (unsigned char)0x80u);
  return lut | sgn;
}

// Per-block PoT FP8_143 scale `2^(6 - sat_sub(cc_vec, raw_sc))` for all `d = cc - bs`:
//   d in [0..12] -> normal FP8_143 `(13 - d) << 3` (`0x68` = 64.0 .. `0x08` = 2^-6)
//   d == 13      -> subnormal `0x04` (2^-7)
//   d == 14      -> subnormal `0x02` (2^-8)
//   d == 15      -> subnormal `0x01` (2^-9)
//   d >= 16      -> `0x00` (0.0)
//   raw_sc == 255 -> `0x7F` (FP8_143 NaN; `w * 0x7F` propagates NaN -> `0x7F`)
static inline uchar256 f8u_make_pot_scales(const uchar256 cc_vec, const uchar256 raw_sc) {
  const uchar256 diff   = v_u8_sub_b(cc_vec, raw_sc, SW_SAT);
  const uchar256 e_norm = v_u8_sub_b((uchar256)(unsigned char)13u, diff, SW_SAT) << (unsigned char)3u;
  uchar256 sc = v_u8_sel_less_u8_b(diff, (unsigned char)13u, e_norm, (uchar256)(unsigned char)0u);
  sc = v_u8_sel_eq_u8_b(diff, (unsigned char)13u, (uchar256)(unsigned char)0x04u, sc);
  sc = v_u8_sel_eq_u8_b(diff, (unsigned char)14u, (uchar256)(unsigned char)0x02u, sc);
  sc = v_u8_sel_eq_u8_b(diff, (unsigned char)15u, (uchar256)(unsigned char)0x01u, sc);
  return v_u8_sel_eq_u8_b(raw_sc, (unsigned char)255u, (uchar256)(unsigned char)0x7Fu, sc);
}

// Single-tile conversion from unpacked `u` in [0..15] (`| 0x80` applied inside).
static inline minifloat256 f8u_convert_tile(const uchar256 u,
                                            const uchar256 sc,
                                            const uchar256 lut) {
  const uchar256 o     = u | (unsigned char)0x80u;
  const minifloat256 w = (minifloat256)v_u8_shuffle_b(lut, o, 0, o);
  const float256 p     = v_f8_mul_acc32_b(w, (minifloat256)sc, 0);
  return convert_float256_to_minifloat256(p, SW_RHNE | SW_CLIP_FP);
}

// Single-tile conversion from 128B SWZ-0x100 half-vector `b_half` (`byte[k] = lo(w[k]) | hi(w[k+128])<<4`).
static inline minifloat256 f8u_convert_swz_half(const uchar256 b_half,
                                                const uchar256 sc,
                                                const uchar256 lut) {
  const uchar256 lo    = b_half | (unsigned char)0x80u;
  const uchar256 hi    = (b_half >> (unsigned char)4u) | (unsigned char)0x80u;
  const uchar256 u0    = v_u8_mov_dual_group_all_b(hi, 0xFFFFFFFFu, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), lo);
  const minifloat256 w = (minifloat256)v_u8_shuffle_b(lut, u0, 0, u0);
  const float256 p     = v_f8_mul_acc32_b(w, (minifloat256)sc, 0);
  return convert_float256_to_minifloat256(p, SW_RHNE | SW_CLIP_FP);
}

// Lockstep 4-tile (1,024 B FP8 out / 512 B linear FP4 in) 5.0-VPU-op linear unpack quad.
#define F8U_LIN_QUAD_5OP_D(U0, U1, U2, U3, SC_DG, IX0, IX1, IX2, IX3, LUT, D0, D1, D2, D3, OUT_T, CO) \
  do {                                                                                                 \
    const uchar256 _o0     = (U0) | (unsigned char)0x80u;                                              \
    const uchar256 _o1     = (U1) | (unsigned char)0x80u;                                              \
    const uchar256 _o2     = (U2) | (unsigned char)0x80u;                                              \
    const uchar256 _o3     = (U3) | (unsigned char)0x80u;                                              \
    const minifloat256 _s0 = (minifloat256)v_u8_shuffle_b((SC_DG), (IX0), 0, (D0));                    \
    const minifloat256 _s1 = (minifloat256)v_u8_shuffle_b((SC_DG), (IX1), 0, (D1));                    \
    const minifloat256 _s2 = (minifloat256)v_u8_shuffle_b((SC_DG), (IX2), 0, (D2));                    \
    const minifloat256 _s3 = (minifloat256)v_u8_shuffle_b((SC_DG), (IX3), 0, (D3));                    \
    const minifloat256 _w0 = (minifloat256)v_u8_shuffle_b((LUT), _o0, 0, _o0);                         \
    const minifloat256 _w1 = (minifloat256)v_u8_shuffle_b((LUT), _o1, 0, _o1);                         \
    const minifloat256 _w2 = (minifloat256)v_u8_shuffle_b((LUT), _o2, 0, _o2);                         \
    const minifloat256 _w3 = (minifloat256)v_u8_shuffle_b((LUT), _o3, 0, _o3);                         \
    const float256 _p0     = v_f8_mul_acc32_b(_w0, _s0, 0);                                            \
    const float256 _p1     = v_f8_mul_acc32_b(_w1, _s1, 0);                                            \
    const float256 _p2     = v_f8_mul_acc32_b(_w2, _s2, 0);                                            \
    const float256 _p3     = v_f8_mul_acc32_b(_w3, _s3, 0);                                            \
    (D0) = (uchar256)convert_float256_to_minifloat256(_p0, SW_RHNE | SW_CLIP_FP);                      \
    (D1) = (uchar256)convert_float256_to_minifloat256(_p1, SW_RHNE | SW_CLIP_FP);                      \
    (D2) = (uchar256)convert_float256_to_minifloat256(_p2, SW_RHNE | SW_CLIP_FP);                      \
    (D3) = (uchar256)convert_float256_to_minifloat256(_p3, SW_RHNE | SW_CLIP_FP);                      \
    v_f8_st_tnsr((CO), (OUT_T), (minifloat256)(D0), 0); (CO)[0] += 256;                                \
    v_f8_st_tnsr((CO), (OUT_T), (minifloat256)(D1), 0); (CO)[0] += 256;                                \
    v_f8_st_tnsr((CO), (OUT_T), (minifloat256)(D2), 0); (CO)[0] += 256;                                \
    v_f8_st_tnsr((CO), (OUT_T), (minifloat256)(D3), 0); (CO)[0] += 256;                                \
  } while (0)

// Lockstep 4-tile (1,024 B FP8 out / 2x 256 B SWZ-0x100 `SW_L0CS` loads) 6.5-VPU-op SWZ unpack quad.
#define F8U_SWZ_QUAD_65OP_D(B0, B1, SC_DG, IX0, IX1, IX2, IX3, LUT, D0, D1, D2, D3, OUT_T, CO)        \
  do {                                                                                                 \
    const uchar256 _lo0    = (B0) | (unsigned char)0x80u;                                              \
    const uchar256 _lo1    = (B1) | (unsigned char)0x80u;                                              \
    const uchar256 _h0e    = ((B0) >> (unsigned char)4u) | (unsigned char)0x80u;                       \
    const uchar256 _h1e    = ((B1) >> (unsigned char)4u) | (unsigned char)0x80u;                       \
    const uchar256 _u0     = v_u8_mov_dual_group_all_b(_h0e, 0xFFFFFFFFu, 0, 0, 0, 1,                  \
                                                       MkWrA(0, 0, 3, 3), _lo0);                       \
    const uchar256 _u1     = v_u8_mov_dual_group_all_b(_lo0, 0xFFFFFFFFu, 2, 3, 0, 0,                  \
                                                       MkWrA(3, 3, 0, 0), _h0e);                       \
    const uchar256 _u2     = v_u8_mov_dual_group_all_b(_h1e, 0xFFFFFFFFu, 0, 0, 0, 1,                  \
                                                       MkWrA(0, 0, 3, 3), _lo1);                       \
    const uchar256 _u3     = v_u8_mov_dual_group_all_b(_lo1, 0xFFFFFFFFu, 2, 3, 0, 0,                  \
                                                       MkWrA(3, 3, 0, 0), _h1e);                       \
    const minifloat256 _s0 = (minifloat256)v_u8_shuffle_b((SC_DG), (IX0), 0, (D0));                    \
    const minifloat256 _s1 = (minifloat256)v_u8_shuffle_b((SC_DG), (IX1), 0, (D1));                    \
    const minifloat256 _s2 = (minifloat256)v_u8_shuffle_b((SC_DG), (IX2), 0, (D2));                    \
    const minifloat256 _s3 = (minifloat256)v_u8_shuffle_b((SC_DG), (IX3), 0, (D3));                    \
    const minifloat256 _w0 = (minifloat256)v_u8_shuffle_b((LUT), _u0, 0, _u0);                         \
    const minifloat256 _w1 = (minifloat256)v_u8_shuffle_b((LUT), _u1, 0, _u1);                         \
    const minifloat256 _w2 = (minifloat256)v_u8_shuffle_b((LUT), _u2, 0, _u2);                         \
    const minifloat256 _w3 = (minifloat256)v_u8_shuffle_b((LUT), _u3, 0, _u3);                         \
    const float256 _p0     = v_f8_mul_acc32_b(_w0, _s0, 0);                                            \
    const float256 _p1     = v_f8_mul_acc32_b(_w1, _s1, 0);                                            \
    const float256 _p2     = v_f8_mul_acc32_b(_w2, _s2, 0);                                            \
    const float256 _p3     = v_f8_mul_acc32_b(_w3, _s3, 0);                                            \
    (D0) = (uchar256)convert_float256_to_minifloat256(_p0, SW_RHNE | SW_CLIP_FP);                      \
    (D1) = (uchar256)convert_float256_to_minifloat256(_p1, SW_RHNE | SW_CLIP_FP);                      \
    (D2) = (uchar256)convert_float256_to_minifloat256(_p2, SW_RHNE | SW_CLIP_FP);                      \
    (D3) = (uchar256)convert_float256_to_minifloat256(_p3, SW_RHNE | SW_CLIP_FP);                      \
    v_f8_st_tnsr((CO), (OUT_T), (minifloat256)(D0), 0); (CO)[0] += 256;                                \
    v_f8_st_tnsr((CO), (OUT_T), (minifloat256)(D1), 0); (CO)[0] += 256;                                \
    v_f8_st_tnsr((CO), (OUT_T), (minifloat256)(D2), 0); (CO)[0] += 256;                                \
    v_f8_st_tnsr((CO), (OUT_T), (minifloat256)(D3), 0); (CO)[0] += 256;                                \
  } while (0)

// Lockstep 2-tile (512 B FP8 out / 1x 256 B SWZ-0x100 load) 6.5-VPU-op SWZ unpack pair.
#define F8U_SWZ_PAIR_65OP_D(BRAW, SC_DG, IX0, IX1, LUT, D0, D1, OUT_T, CO)                             \
  do {                                                                                                 \
    const uchar256 _lo     = (BRAW) | (unsigned char)0x80u;                                            \
    const uchar256 _he     = ((BRAW) >> (unsigned char)4u) | (unsigned char)0x80u;                     \
    const uchar256 _u0     = v_u8_mov_dual_group_all_b(_he, 0xFFFFFFFFu, 0, 0, 0, 1,                   \
                                                       MkWrA(0, 0, 3, 3), _lo);                        \
    const uchar256 _u1     = v_u8_mov_dual_group_all_b(_lo, 0xFFFFFFFFu, 2, 3, 0, 0,                   \
                                                       MkWrA(3, 3, 0, 0), _he);                        \
    const minifloat256 _s0 = (minifloat256)v_u8_shuffle_b((SC_DG), (IX0), 0, (D0));                    \
    const minifloat256 _s1 = (minifloat256)v_u8_shuffle_b((SC_DG), (IX1), 0, (D1));                    \
    const minifloat256 _w0 = (minifloat256)v_u8_shuffle_b((LUT), _u0, 0, _u0);                         \
    const minifloat256 _w1 = (minifloat256)v_u8_shuffle_b((LUT), _u1, 0, _u1);                         \
    const float256 _p0     = v_f8_mul_acc32_b(_w0, _s0, 0);                                            \
    const float256 _p1     = v_f8_mul_acc32_b(_w1, _s1, 0);                                            \
    (D0) = (uchar256)convert_float256_to_minifloat256(_p0, SW_RHNE | SW_CLIP_FP);                      \
    (D1) = (uchar256)convert_float256_to_minifloat256(_p1, SW_RHNE | SW_CLIP_FP);                      \
    v_f8_st_tnsr((CO), (OUT_T), (minifloat256)(D0), 0); (CO)[0] += 256;                                \
    v_f8_st_tnsr((CO), (OUT_T), (minifloat256)(D1), 0); (CO)[0] += 256;                                \
  } while (0)

// ---- Scaled table.
// Scaled-LUT MXFP4 -> FP8_143 unpack for SWZ-0x100 weights (one 256 B load = two 256-weight tiles).
//
// The per-lane kernel decodes every output lane: LUT shuffle, FP8 multiply, FP32 -> FP8 convert.
// Here each tile pair first converts ONE 256-lane scaled LUT: 16 slots of 16 lanes, slot =
// (tile, scale block), lane j = E2M1 code j times that slot's block scale. Each output tile is then a
// single SHUFFLE into it. Every output byte is still convert_rhne_clip(mul_acc32(code byte, scale
// byte)) on the same two FP8 bytes the per-lane kernel uses, so the result is identical; only the
// lane routing changes. Cost per tile pair: 4 index ops + 3 LUT ops + 2 shuffles (+2 group moves for
// full-tile stores) instead of 13.
//
// SHUFFLE rule this part relies on: the source-group bit (index bit 5) is the same for all 32 lanes
// of a destination group. The simulator reads the group bit from the index byte at the selected
// element's position, so lanes of one group must never disagree on it.

// Destination-group parity (index bit 5): lanes 32..63 of every 64-lane dual group.
static inline uchar256 slut_group_bit(const uchar256 lid) {
  return lid & (unsigned char)0x20u;
}

// Full-tile layout: bit 4 selects the second tile of the pair (lanes 128..255 of the load).
static inline uchar256 slut_full_index_bits(const uchar256 lid) {
  return (slut_group_bit(lid) | ((lid >> (unsigned char)3u) & (unsigned char)0x10u)) | (unsigned char)0x80u;
}

// Scale slot selectors for pair q (0..3) of a dual-group-replicated 64-scale source.
// Full-tile layout: dual group dg, row b5, half b4 reads tile 2q + b4, block 2dg + b5.
static inline uchar256 slut_full_slots(const uchar256 lid, const unsigned char q) {
  const uchar256 b4 = (lid >> (unsigned char)4u) & (unsigned char)1u;
  const uchar256 b5 = (lid >> (unsigned char)5u) & (unsigned char)1u;
  const uchar256 dg = lid >> (unsigned char)6u;
  return ((b4 << (unsigned char)3u) + (dg << (unsigned char)1u) + b5 + (unsigned char)(16u * q)) |
         (unsigned char)0x80u;
}

// Half-tile layout: dual groups 0,1 hold tile 2q, dual groups 2,3 tile 2q + 1; half b4 = high
// nibbles (blocks 4..7), row b5 picks the block inside the 64 lanes.
static inline uchar256 slut_half_slots(const uchar256 lid, const unsigned char q) {
  const uchar256 b4 = (lid >> (unsigned char)4u) & (unsigned char)1u;
  const uchar256 b5 = (lid >> (unsigned char)5u) & (unsigned char)1u;
  const uchar256 dg = lid >> (unsigned char)6u;
  const uchar256 pos = ((dg >> (unsigned char)1u) << (unsigned char)3u) + ((dg & (unsigned char)1u) << (unsigned char)1u) +
                       b5 + (b4 << (unsigned char)2u);
  return (pos + (unsigned char)(16u * q)) | (unsigned char)0x80u;
}

// PoT scale table indexed by 15 - d for d = sat(cc - bs) in 0..15, period 16 so the source-group
// bit never matters: j >= 3 -> (j - 2) << 3, j = 2, 1, 0 -> 0x04, 0x02, 0x01 (subnormals).
static inline uchar256 slut_pot_table(const uchar256 lid) {
  const uchar256 j    = lid & (unsigned char)15u;
  const uchar256 norm = (j - (unsigned char)2u) << (unsigned char)3u;
  uchar256 t = v_u8_sel_less_u8_b(j, (unsigned char)3u, (uchar256)(unsigned char)4u, norm);
  t = v_u8_sel_eq_u8_b(j, (unsigned char)1u, (uchar256)(unsigned char)2u, t);
  return v_u8_sel_eq_u8_b(j, (unsigned char)0u, (uchar256)(unsigned char)1u, t);
}

// Same bytes as f8u_make_pot_scales for every (cc, bs): ix = sat(0x8F - d) keeps bit 7 only for
// d <= 15 (table hit); d >= 16 leaves the zero income; bs == 255 -> 0x7F NaN.
static inline uchar256 slut_pot_scales(const uchar256 cc_vec, const uchar256 raw, const uchar256 tbl) {
  const uchar256 diff = v_u8_sub_b(cc_vec, raw, SW_SAT);
  const uchar256 ix   = v_u8_sub_b((uchar256)(unsigned char)0x8Fu, diff, SW_SAT);
  const uchar256 sc   = v_u8_shuffle_b(tbl, ix, 0, (uchar256)(unsigned char)0u);
  return v_u8_sel_eq_u8_b(raw, (unsigned char)255u, (uchar256)(unsigned char)0x7Fu, sc);
}

// Replicates dual group DG (64 scales = 8 tiles) of a scale vector into all four dual groups.
#define SLUT_REPLICATE(SC, DG, INC) \
  v_u8_mov_dual_group_all_b((SC), 0xFFFFFFFFu, (DG), (DG), (DG), (DG), MkWrA(3, 3, 3, 3), (INC))

// Scaled LUT for one tile pair: slot lanes = E2M1 code x slot scale, rounded like the per-lane kernel.
#define SLUT_BUILD(T, SRC, SLOTS, LUT, INC)                                                        \
  do {                                                                                             \
    const minifloat256 _s = (minifloat256)v_u8_shuffle_b((SRC), (SLOTS), 0, (INC));                \
    const float256 _p     = v_f8_mul_acc32_b((minifloat256)(LUT), _s, 0);                          \
    (T) = (uchar256)convert_float256_to_minifloat256(_p, SW_RHNE | SW_CLIP_FP);                    \
  } while (0)

// Full-tile pair: group moves build each tile's index in natural lane order, two 256 B stores.
#define SLUT_PAIR_FULL(B, SRC, SLOTS, LUT, IXB, OUT_T, CO)                                         \
  do {                                                                                             \
    uchar256 _t;                                                                                   \
    const uchar256 _lo = ((B) & (unsigned char)0x0Fu) | (IXB);                                     \
    const uchar256 _hi = ((B) >> (unsigned char)4u) | (IXB);                                       \
    SLUT_BUILD(_t, SRC, SLOTS, LUT, B);                                                            \
    const uchar256 _u0 = v_u8_mov_dual_group_all_b(_hi, 0xFFFFFFFFu, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), _lo); \
    const uchar256 _u1 = v_u8_mov_dual_group_all_b(_lo, 0xFFFFFFFFu, 2, 3, 0, 0, MkWrA(3, 3, 0, 0), _hi); \
    v_f8_st_tnsr((CO), (OUT_T), (minifloat256)v_u8_shuffle_b(_t, _u0, 0, _u0), 0);                 \
    (CO)[0] += 256;                                                                                \
    v_f8_st_tnsr((CO), (OUT_T), (minifloat256)v_u8_shuffle_b(_t, _u1, 0, _u1), 0);                 \
    (CO)[0] += 256;                                                                                \
  } while (0)

// Half-tile pair: low/high 128 B stores place each half directly, no group moves.
#define SLUT_PAIR_HALF(B, SRC, SLOTS, LUT, IXL, IXH, OUT_T, CO)                                    \
  do {                                                                                             \
    uchar256 _t;                                                                                   \
    const uchar256 _lo = ((B) & (unsigned char)0x0Fu) | (IXL);                                     \
    const uchar256 _hi = ((B) >> (unsigned char)4u) | (IXH);                                       \
    SLUT_BUILD(_t, SRC, SLOTS, LUT, B);                                                            \
    const minifloat256 _ol = (minifloat256)v_u8_shuffle_b(_t, _lo, 0, _lo);                       \
    const minifloat256 _oh = (minifloat256)v_u8_shuffle_b(_t, _hi, 0, _hi);                       \
    v_f8_st_tnsr_low((CO), (OUT_T), _ol, 0);                                                       \
    (CO)[0] += 128;                                                                                \
    v_f8_st_tnsr_low((CO), (OUT_T), _oh, 0);                                                       \
    (CO)[0] += 128;                                                                                \
    v_f8_st_tnsr_high((CO), (OUT_T), _ol, 0);                                                      \
    (CO)[0] += 128;                                                                                \
    v_f8_st_tnsr_high((CO), (OUT_T), _oh, 0);                                                      \
    (CO)[0] += 128;                                                                                \
  } while (0)

#endif  // CORE_MXFP4_UNPACK_H
