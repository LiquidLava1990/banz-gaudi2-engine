// Banz F1 Engine: E4M3 block grid (blocks of 32, power of two scales) of BF16 rows, computed in BF16 on 128 lanes.
//
// Same bytes as the FP32 form (fq_chunk in fp8_fake_quant_b32_bf16.c), for these reasons:
// - The scale is a power of two, so |x| / s and the product with s are exact in BF16 as in FP32.
// - ceil(log2(amax / 448)) needs only the BF16 bits: 448 = 1.75 * 2^8, so the exponent goes up when the mantissa is
//   over 1.75 (0x60 of 0x7F), which adding 0x1F carries. 1e-4 has the scale of 2^-14, so 2^-14 is the floor.
// - Adding and taking away 24 * 2^e rounds to 3 mantissa bits in BF16's 8 (1.5 * 2^(e + 4), last place 2^(e - 3)),
//   floored at e = -6 for the subnormal step 2^-9. One rounding, half to even, as in FP32.
// Infinity and NaN run through the same steps in the same order as in FP32.
//
// The block maxima of four chunks are folded into one register (lane l mod 4 = chunk), so the last three fold steps
// and the scale run once for four chunks.
#ifndef BANZ_BLOCK_GRID_H
#define BANZ_BLOCK_GRID_H

#define BGRID_SWAP_GRP                                                                         \
  (SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN |   \
   SW_DUAL_GROUP3_EN)

// Planted faults of the simulator controls: BGRID_FAULT_MAGIC, BGRID_FAULT_FACTOR.
#ifdef BGRID_FAULT_MAGIC
#define BGRID_MAGIC 12.0f  // planted fault: one mantissa bit too many
#else
#define BGRID_MAGIC 24.0f
#endif

typedef struct {
  uchar256 x1, x2, x4, x8;  // lane ^ 1, 2, 4, 8 inside a group of 16
  uchar256 k0, k1, k2, k3;  // lane 0 .. 3 of the dual group everywhere
  bool128 odd, hi;          // lanes with bit 0 set, with bit 1 set
} bgrid_luts;

typedef struct {
  bfloat128 a, b, c, d;
} bgrid_vec4;

typedef struct {
  bfloat128 hi, lo;  // the factor of a row is hi + lo, see bgrid_emit_factor
} bgrid_factor;

// A shuffle index in both bytes of a lane: bits 0-3 the lane of the group, bit 5 the group, bit 7 on.
static inline uchar256 bgrid_lut(const ushort128 lane) {
  const short128 b = (short128)(lane | (unsigned short)0x80);
  return (uchar256)((ushort128)b | (ushort128)v_i16_shl_b(b, 8));
}

static inline bgrid_luts bgrid_make_luts(void) {
  const ushort128 id = (ushort128)read_lane_id_2b_b();
  const ushort128 l = (id & (unsigned short)15) | (ushort128)v_i16_shl_b((short128)(id & (unsigned short)16), 1);
  bgrid_luts t;
  t.x1 = bgrid_lut(l ^ (unsigned short)1);
  t.x2 = bgrid_lut(l ^ (unsigned short)2);
  t.x4 = bgrid_lut(l ^ (unsigned short)4);
  t.x8 = bgrid_lut(l ^ (unsigned short)8);
  t.k0 = bgrid_lut((ushort128)(unsigned short)0);
  t.k1 = bgrid_lut((ushort128)(unsigned short)1);
  t.k2 = bgrid_lut((ushort128)(unsigned short)2);
  t.k3 = bgrid_lut((ushort128)(unsigned short)3);
  t.odd = v_u16_cmp_neq_b(l & (unsigned short)1, (unsigned short)0);
  t.hi = v_u16_cmp_neq_b(l & (unsigned short)2, (unsigned short)0);
  return t;
}

static inline bfloat128 bgrid_fold(const bfloat128 x, const uchar256 lut) {
  return v_bf16_max_b(x, v_bf16_shuffle_b(x, lut, 0, x));
}

// Lanes of p's pick come from b, the others from a; each is the max of its lane and the lane `lut` pairs it with.
static inline bfloat128 bgrid_fold2(const bfloat128 a, const bfloat128 b, const uchar256 lut, const bool128 p) {
  const bfloat128 own = v_bf16_mov_vb(b, 0, a, p, 0);
  const bfloat128 other = v_bf16_shuffle_vb(b, lut, 0, v_bf16_shuffle_b(a, lut, 0, a), p, 0);
  return v_bf16_max_b(own, other);
}

static inline bgrid_vec4 bgrid_abs4(const bgrid_vec4 x) {
  return (bgrid_vec4){v_bf16_abs_b(x.a), v_bf16_abs_b(x.b), v_bf16_abs_b(x.c), v_bf16_abs_b(x.d)};
}

// Block scales of four chunks, folded: lane l mod 4 = chunk.
static inline bfloat128 bgrid_scales(const bgrid_vec4 x4, const bgrid_luts t) {
  const bgrid_vec4 m = bgrid_abs4(x4);
  const bfloat128 ab = bgrid_fold2(m.a, m.b, t.x1, t.odd);
  const bfloat128 cd = bgrid_fold2(m.c, m.d, t.x1, t.odd);
  bfloat128 x = bgrid_fold2(ab, cd, t.x2, t.hi);
  x = bgrid_fold(x, t.x4);
  x = bgrid_fold(x, t.x8);
  x = v_bf16_max_b(x, v_bf16_mov_group_b(x, 0xFFFFFFFFu, BGRID_SWAP_GRP, x));
  x = v_bf16_max_b(x, (bf16)0x1p-14f) * (bf16)0x1p-8f;
  return (bfloat128)(((ushort128)x + (unsigned short)0x1F) & (unsigned short)0x7F80);
}

// Magnitude `m` on the grid of its block scale; inv = 1 / s. The clamp to 448 only ever acts on an infinite block:
// with it such a block ends infinite, as in FP32; without it, not a number (bgrid_finite turns both to 0).
static inline bfloat128 bgrid_round(const bfloat128 m, const bfloat128 s, const bfloat128 inv, const int clamp) {
  const bfloat128 d = clamp ? v_bf16_min_b(m * inv, (bf16)448.0f) : m * inv;
  const bfloat128 e = v_bf16_max_b((bfloat128)((ushort128)d & (unsigned short)0x7F80), (bf16)0x1p-6f);
  const bfloat128 up = v_bf16_mac_b(e, (bf16)BGRID_MAGIC, d, 0);
  return v_bf16_mac_b(e, (bf16)BGRID_MAGIC, up, SW_NEG) * s;
}

// Magnitudes of four chunks on the grids of their folded scales s (signs are the caller's, see bgrid_sign4).
static inline bgrid_vec4 bgrid_round4(const bgrid_vec4 x, const bfloat128 s, const int clamp,
                                      const bgrid_luts t) {
  const bgrid_vec4 m = bgrid_abs4(x);
  // An infinite scale leaves the subtraction with the sign set; the magnitudes need it positive.
  const bfloat128 inv = (bfloat128)(((unsigned short)0x7F00 - (ushort128)s) & (unsigned short)0x7FFF);
  bgrid_vec4 q;
  q.a = bgrid_round(m.a, v_bf16_shuffle_b(s, t.k0, 0, s), v_bf16_shuffle_b(inv, t.k0, 0, inv), clamp);
  q.b = bgrid_round(m.b, v_bf16_shuffle_b(s, t.k1, 0, s), v_bf16_shuffle_b(inv, t.k1, 0, inv), clamp);
  q.c = bgrid_round(m.c, v_bf16_shuffle_b(s, t.k2, 0, s), v_bf16_shuffle_b(inv, t.k2, 0, inv), clamp);
  q.d = bgrid_round(m.d, v_bf16_shuffle_b(s, t.k3, 0, s), v_bf16_shuffle_b(inv, t.k3, 0, inv), clamp);
  return q;
}

static inline bfloat128 bgrid_sign(const bfloat128 q, const bfloat128 x) { return v_bf16_form_fp_num_b(q, x, q, 0); }

static inline bgrid_vec4 bgrid_sign4(const bgrid_vec4 q, const bgrid_vec4 x) {
  return (bgrid_vec4){bgrid_sign(q.a, x.a), bgrid_sign(q.b, x.b), bgrid_sign(q.c, x.c), bgrid_sign(q.d, x.d)};
}

// Grid magnitude q with the sign of x; +0 where q is infinite or not a number.
static inline bfloat128 bgrid_finite(const bfloat128 q, const bfloat128 x) {
  return v_bf16_sel_less_u16_b((ushort128)q, (unsigned short)0x7F80, bgrid_sign(q, x), (bfloat128)(bf16)0.0f);
}

static inline bgrid_vec4 bgrid_finite4(const bgrid_vec4 q, const bgrid_vec4 x) {
  return (bgrid_vec4){bgrid_finite(q.a, x.a), bgrid_finite(q.b, x.b), bgrid_finite(q.c, x.c), bgrid_finite(q.d, x.d)};
}

static inline bfloat128 bgrid_absmax4(const bfloat128 top, const bgrid_vec4 x) {
  const bgrid_vec4 q = bgrid_abs4(x);
  return v_bf16_max_b(top, v_bf16_max_b(v_bf16_max_b(q.a, q.b), v_bf16_max_b(q.c, q.d)));
}

static inline bfloat128 bgrid_f32_to_both(const uint64 v) {
  return (bfloat128)((v & 0xFFFF0000u) | (v >> 16u));
}

// FP8_143 codes of a grid row are RHNE(value * isc), isc = tpc_rcp_nonneg_f32(row max / 240). A grid value has 4
// mantissa bits, and so has the row max, so only 8 mantissas of isc and 15 of the value exist. For each pair a BF16
// factor gives the same code in a BF16 multiply. By the row max's mantissa 8 .. 15: 8, 10 and 12 take the BF16 below
// isc's nearest (isc is a little low there, so its products fall below the middle of two codes), 14 takes the nearest
// and the rest of isc as a second term, the others take the nearest. tests/act_quant/emit_factor.cpp tries every pair.
static inline bgrid_factor bgrid_emit_factor(const float64 row_max, const float64 isc) {
  const uint64 m = ((uint64)row_max >> 20u) & 7u;
  const uint64 near = ((uint64)isc + 0x8000u) & 0xFFFF0000u;
  const uint64 even = v_u32_sel_eq_u32_b(m & 1u, 0u, near - 0x10000u, near);
#ifdef BGRID_FAULT_FACTOR
  const uint64 hi = v_u32_sel_eq_u32_b(m, 6u, near, v_u32_max_b(near, even));
#else
  const uint64 hi = v_u32_sel_eq_u32_b(m, 6u, near, even);
#endif
  const float64 rest = v_f32_sel_eq_u32_b(m, 6u, isc - (float64)near, 0.0f);
  return (bgrid_factor){bgrid_f32_to_both(hi), bgrid_f32_to_both((uint64)rest)};
}

// FP8_143 codes of 256 grid values (finite, |x| at most the row max).
static inline minifloat256 bgrid_codes(const bfloat128 x0, const bfloat128 x1, const bgrid_factor f) {
  const bfloat128 p0 = bgrid_sign(v_bf16_mac_b(x0, f.hi, x0 * f.lo, 0), x0);  // -0 stays -0
  const bfloat128 p1 = bgrid_sign(v_bf16_mac_b(x1, f.hi, x1 * f.lo, 0), x1);
  return convert_bfloat256_to_minifloat256((bfloat256){p0, p1}, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
}

#endif  // BANZ_BLOCK_GRID_H
