// SPDX-License-Identifier: Apache-2.0
// Common gather attention, block form: the keys of one box in blocks of 128 instead of one at a time.
//
// The key-by-key loop (banz_attn_gather.h) spends most of its time on two things a block does once: the horizontal sums
// that turn 64 partial products into one logit, and the rescaling of all running outputs for every new key. Here
//   1 load       128 packed K rows, two to a vector, are transposed so that a vector holds all 128 keys of two bytes;
//   2 logits     every query value times its 128 keys is one BF16 multiply into an FP32 sum: no horizontal sums;
//   3 softmax    one maximum, one rescale of the running output and one exp of 2 vectors for each head and block;
//   4 values     each V row times its BF16 weight, summed in FP32.
// Skipped keys never enter a block, so only the last block has empty slots (weight 0).
//
// Not the same bytes as the reference: the order of the sums differs, and weights are rounded to BF16 before step 4, as
// the matrix engine path does. Same ABI, same index space, same merge of splits.
//
// Shuffles stay inside a group: every lane may only read its own 32 bytes, group moves do the rest.
//
// Slot s of a block is lane s of every BF16 vector over keys: vector s % 64, half s / 64 at load, and the transpose
// exchanges byte lane bits 1 to 6 with the vector number. An FP32 pair holds the even slots in v1, the odd in v2.
#ifndef BANZ_ATTN_GATHER_BLOCK_H
#define BANZ_ATTN_GATHER_BLOCK_H

#include "banz_attn_gather.h"
#include "banz_lane_reduce4.h"

#define AGB_KEYS  128
#define AGB_VECS  64
#define AGB_GROUP 16  // BF16 lanes of a group: the keys one pick of the weight vector reaches

static __local__ uchar256  g_ab_k[AGB_VECS];           // 16 KiB, packed K, transposed in place; later 64 V rows as INT8
static __local__ bfloat128 g_ab_q[Q4SKV_MAX_GQA * 16]; // 32 KiB, 16 Q values, the same in all 8 groups
static __local__ uchar256  g_ab_pick[AGB_GROUP];       // 4 KiB, shuffle index "every lane reads element i of its group"
static __local__ uchar256  g_ab_pick[AGB_GROUP];       // 8 KiB, shuffle index "every lane reads element i"
static __local__ bfloat128 g_ab_w[Q4SKV_MAX_GQA];      // 2 KiB, BF16 weights times the V scale
static __local__ int       g_ab_row[AGB_KEYS];         // slab row of each slot (0 for an empty slot)

typedef struct { float128 k, v, rv; } agb_scales;      // K scale (times the softmax scale), V scale, 1 / V scale
typedef struct { int step, count; } agb_fill;          // next index entry, filled slots

// Number of every byte lane, 0 to 255.
static inline uchar256 agb_byte_lanes(void) {
  return (uchar256)((read_lane_id_4b_b() << 2) * 0x01010101u + 0x03020100u);
}

// Exchange index of byte lane bit `b` (16 at most, so it stays inside a group): `up` takes lanes with the bit set.
// A lane that keeps its value has bit 7 clear but still names its own group: the shuffle reads the group bit of a lane
// from its neighbours' index bytes too (card and simulator alike), so bit 5 must be the lane's own everywhere.
static inline uchar256 agb_swap_index(const unsigned int b, const int up) {
  const uchar256 lane = v_u8_and_b(agb_byte_lanes(), (uchar256)(unsigned char)0x3F);
  const uchar256 has  = v_u8_and_b(lane, (uchar256)(unsigned char)b);
  const uchar256 off  = v_u8_xor_b(lane, (uchar256)(unsigned char)b);
  const uchar256 src  = off | (unsigned char)0x80;
  return up ? v_u8_sel_eq_u8_b(has, (unsigned char)0, off, src) : v_u8_sel_eq_u8_b(has, (unsigned char)0, src, off);
}

// One butterfly: lanes of `a` with the bit set trade places with lanes of `b` without it.
static inline uchar512 agb_swap(const uchar256 a, const uchar256 b, const uchar256 up, const uchar256 down) {
  const uchar512 out = {v_u8_shuffle_b(b, up, 0, a), v_u8_shuffle_b(a, down, 0, b)};
  return out;
}

// The same exchange for byte lane bit 5 (the two groups of every dual group).
static inline uchar512 agb_swap_group(const uchar256 a, const uchar256 b) {
  const uchar512 out = {v_u8_mov_group_b(b, 0xFFFFFFFFu, Q4SKV_G0_TO_G1, a),
                        v_u8_mov_group_b(a, 0xFFFFFFFFu, Q4SKV_G1_TO_G0, b)};
  return out;
}

// The same exchange for byte lane bit 6 (dual groups 0 and 1, 2 and 3).
static inline uchar512 agb_swap_dg(const uchar256 a, const uchar256 b) {
  const uchar512 out = {v_u8_mov_dual_group_all_b(b, 0xFFFFFFFFu, 0, 0, 0, 2, MkWrA(0, 3, 0, 3), a),
                        v_u8_mov_dual_group_all_b(a, 0xFFFFFFFFu, 1, 0, 3, 0, MkWrA(3, 0, 3, 0), b)};
  return out;
}

static inline void agb_store_rows(const int at, const int base, const ag_eight k) {
  g_ab_row[at + 0] = base + k.p0;
  g_ab_row[at + 1] = base + k.p1;
  g_ab_row[at + 2] = base + k.p2;
  g_ab_row[at + 3] = base + k.p3;
  g_ab_row[at + 4] = base + k.p4;
  g_ab_row[at + 5] = base + k.p5;
  g_ab_row[at + 6] = base + k.p6;
  g_ab_row[at + 7] = base + k.p7;
}

// Fills g_ab_row with the next up to 128 keys that exist, skipping the entries the reference kernel skips. Eight good
// entries go in at once; a group with a bad one, and the tail, go one by one.
static inline agb_fill agb_rows(tensor idx_table, const ag_box bx, const int step0, const int end) {
  const unsigned int limit = (unsigned int)s_i32_max(s_i32_min(bx.seq_len, bx.rows - bx.lin_base), 0);
  int step  = step0;
  int count = 0;
  #pragma clang loop unroll(disable)
  while (step < end && count < AGB_KEYS) {
    int slow = 1;
    if (step + 8 <= end && count + 8 <= AGB_KEYS) {
      const ag_eight k = ag_positions(idx_table, step, bx);
      if (k.top < limit) {
        agb_store_rows(count, bx.lin_base, k);
        count += 8;
        step += 8;
        slow = 0;
      }
    }
    #pragma clang loop unroll(disable)
    for (int i = 0; slow != 0 && i < 8 && step < end && count < AGB_KEYS; ++i) {
      const int row   = ag_row(ag_position(idx_table, step, bx), bx);
      g_ab_row[count] = s_i32_max(row, 0);
      count += (row >= 0) ? 1 : 0;
      ++step;
    }
  }
  #pragma clang loop unroll(disable)
  for (int s = count; s < AGB_KEYS; ++s) g_ab_row[s] = 0;
  const agb_fill out = {step, count};
  return out;
}

// K rows of slots i and i + 64 in one vector.
static inline uchar256 agb_load_pair(tensor k_packed, const int kv_h, const int i) {
  const uchar256 lo = v_u8_ld_tnsr_partial_b((int5){0, kv_h, g_ab_row[i], 0, 0}, k_packed, 127, 0, 0);
  return v_u8_ld_tnsr_partial_b((int5){0, kv_h, g_ab_row[i + AGB_VECS], 0, 0}, k_packed, 127, (char)128, 0, lo);
}

// Loads the block's K rows and exchanges byte lane bits 1 to 3 with bits 0 to 2 of the vector number.
static inline void agb_load_keys(tensor k_packed, const int kv_h) {
  const uchar256 u1 = agb_swap_index(2u, 1), d1 = agb_swap_index(2u, 0);
  const uchar256 u2 = agb_swap_index(4u, 1), d2 = agb_swap_index(4u, 0);
  const uchar256 u3 = agb_swap_index(8u, 1), d3 = agb_swap_index(8u, 0);
  #pragma clang loop unroll(disable)
  for (int g = 0; g < AGB_VECS; g += 8) {
    const uchar256 a0 = agb_load_pair(k_packed, kv_h, g + 0), a1 = agb_load_pair(k_packed, kv_h, g + 1);
    const uchar256 a2 = agb_load_pair(k_packed, kv_h, g + 2), a3 = agb_load_pair(k_packed, kv_h, g + 3);
    const uchar256 a4 = agb_load_pair(k_packed, kv_h, g + 4), a5 = agb_load_pair(k_packed, kv_h, g + 5);
    const uchar256 a6 = agb_load_pair(k_packed, kv_h, g + 6), a7 = agb_load_pair(k_packed, kv_h, g + 7);
    const uchar512 b01 = agb_swap(a0, a1, u1, d1), b23 = agb_swap(a2, a3, u1, d1);
    const uchar512 b45 = agb_swap(a4, a5, u1, d1), b67 = agb_swap(a6, a7, u1, d1);
    const uchar512 c02 = agb_swap(b01.v1, b23.v1, u2, d2), c13 = agb_swap(b01.v2, b23.v2, u2, d2);
    const uchar512 c46 = agb_swap(b45.v1, b67.v1, u2, d2), c57 = agb_swap(b45.v2, b67.v2, u2, d2);
    const uchar512 e04 = agb_swap(c02.v1, c46.v1, u3, d3), e15 = agb_swap(c13.v1, c57.v1, u3, d3);
    const uchar512 e26 = agb_swap(c02.v2, c46.v2, u3, d3), e37 = agb_swap(c13.v2, c57.v2, u3, d3);
    g_ab_k[g + 0] = e04.v1; g_ab_k[g + 1] = e15.v1; g_ab_k[g + 2] = e26.v1; g_ab_k[g + 3] = e37.v1;
    g_ab_k[g + 4] = e04.v2; g_ab_k[g + 5] = e15.v2; g_ab_k[g + 6] = e26.v2; g_ab_k[g + 7] = e37.v2;
  }
}

// Exchanges byte lane bits 4 to 6 with bits 3 to 5 of the vector number: vector t then holds bytes 2t and 2t + 1.
static inline void agb_transpose_rest(void) {
  const uchar256 u4 = agb_swap_index(16u, 1), d4 = agb_swap_index(16u, 0);
  #pragma clang loop unroll(disable)
  for (int i = 0; i < 8; ++i) {
    const uchar512 b01 = agb_swap(g_ab_k[i + 0], g_ab_k[i + 8], u4, d4);
    const uchar512 b23 = agb_swap(g_ab_k[i + 16], g_ab_k[i + 24], u4, d4);
    const uchar512 b45 = agb_swap(g_ab_k[i + 32], g_ab_k[i + 40], u4, d4);
    const uchar512 b67 = agb_swap(g_ab_k[i + 48], g_ab_k[i + 56], u4, d4);
    const uchar512 c02 = agb_swap_group(b01.v1, b23.v1), c13 = agb_swap_group(b01.v2, b23.v2);
    const uchar512 c46 = agb_swap_group(b45.v1, b67.v1), c57 = agb_swap_group(b45.v2, b67.v2);
    const uchar512 e04 = agb_swap_dg(c02.v1, c46.v1), e15 = agb_swap_dg(c13.v1, c57.v1);
    const uchar512 e26 = agb_swap_dg(c02.v2, c46.v2), e37 = agb_swap_dg(c13.v2, c57.v2);
    g_ab_k[i + 0]  = e04.v1; g_ab_k[i + 8]  = e15.v1; g_ab_k[i + 16] = e26.v1; g_ab_k[i + 24] = e37.v1;
    g_ab_k[i + 32] = e04.v2; g_ab_k[i + 40] = e15.v2; g_ab_k[i + 48] = e26.v2; g_ab_k[i + 56] = e37.v2;
  }
}

// Scales of every slot, two slots (one FP32 lane of both halves) at a time.
static inline agb_scales agb_load_scales(tensor k_scales, tensor v_scales, const int kv_h, const float scale) {
  const uint64 lane = read_lane_id_4b_b();
  const float64 zf  = 0.0f;
  agb_scales sc     = {{zf, zf}, {zf, zf}, {zf, zf}};
  #pragma clang loop unroll_count(4)
  for (int l = 0; l < AGB_VECS; ++l) {
    const int r0     = g_ab_row[(l << 1) + 0];
    const int r1     = g_ab_row[(l << 1) + 1];
    const float64 k0 = v_f32_ld_g(gen_addr((int5){kv_h, r0 ^ ATTN_GATHER_CONTROL, 0, 0, 0}, k_scales));
    const float64 k1 = v_f32_ld_g(gen_addr((int5){kv_h, r1 ^ ATTN_GATHER_CONTROL, 0, 0, 0}, k_scales));
    const float64 v0 = v_f32_ld_g(gen_addr((int5){kv_h, r0, 0, 0, 0}, v_scales));
    const float64 v1 = v_f32_ld_g(gen_addr((int5){kv_h, r1, 0, 0, 0}, v_scales));
    const bool64 at  = v_u32_cmp_eq_b(lane, (unsigned int)l);
    sc.k.v1 = v_f32_mov_vb(k0, 0, sc.k.v1, at);
    sc.k.v2 = v_f32_mov_vb(k1, 0, sc.k.v2, at);
    sc.v.v1 = v_f32_mov_vb(v0, 0, sc.v.v1, at);
    sc.v.v2 = v_f32_mov_vb(v1, 0, sc.v.v2, at);
  }
  sc.k.v1 = sc.k.v1 * scale;
  sc.k.v2 = sc.k.v2 * scale;
  sc.rv.v1 = q4skv_rcp_nonneg(sc.v.v1);
  sc.rv.v2 = q4skv_rcp_nonneg(sc.v.v2);
  return sc;
}

// One dual group's two groups of `x`, each repeated in all 8 groups, to g_ab_q[at] and [at + 1].
static inline void agb_spread(const bfloat128 x, const int at) {
  g_ab_q[at + 0] = v_bf16_mov_group_b(x, 0xFFFFFFFFu, Q4SKV_G0_TO_G1, x);
  g_ab_q[at + 1] = v_bf16_mov_group_b(x, 0xFFFFFFFFu, Q4SKV_G1_TO_G0, x);
}

// Q of the box's heads, once a box: vector h * 16 + i holds values 16 i to 16 i + 15 of head h. Byte c of a K row is
// dimension c (low nibble) and 128 + c (high nibble).
static inline void agb_expand_q(const int heads) {
  #pragma clang loop unroll(disable)
  for (int i = 0; i < (heads << 1); ++i) {
    const bfloat128 x = g_q4_q[i];
    const int at      = i << 3;
    agb_spread(v_bf16_mov_dual_group_all_b(x, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0), at);
    agb_spread(v_bf16_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0), at + 2);
    agb_spread(v_bf16_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0), at + 4);
    agb_spread(v_bf16_mov_dual_group_all_b(x, 0xFFFFFFFFu, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0), at + 6);
  }
}

// Index i of the table: every lane reads BF16 element i (0 to 15) of its own group (bit 5 names the group).
static inline void agb_make_picks(void) {
  const uchar256 own = v_u8_and_b(agb_byte_lanes(), (uchar256)(unsigned char)0x20);
  #pragma clang loop unroll(disable)
  for (int i = 0; i < AGB_GROUP; ++i) {
    g_ab_pick[i] = own | (uchar256)(unsigned char)(0x80 | i);
  }
}

static inline uchar256 agb_pick(const int i) { return g_ab_pick[i]; }

// Logit sums of 4 heads over 128 keys, kept in the box's Q vectors: agb_expand_q has copied those out.
static inline float128 agb_sums(const int h) {
  const float128 x = {(float64)g_q4_q[(h << 1) + 0], (float64)g_q4_q[(h << 1) + 1]};
  return x;
}

static inline void agb_put_sums(const int h, const float128 x) {
  g_q4_q[(h << 1) + 0] = (bfloat128)x.v1;
  g_q4_q[(h << 1) + 1] = (bfloat128)x.v2;
}

// Adds one K vector (2 bytes, 4 dimensions of 128 keys) to head h's sums. Its Q values are elements at0 and at1 of
// vectors `part` (low nibbles) and 8 + part (high nibbles).
static inline float128 agb_mac4(float128 acc, const int h, const int part, const bfloat256 klo, const bfloat256 khi,
                                const uchar256 at0, const uchar256 at1) {
  const bfloat128 lo = g_ab_q[(h << 4) + part];
  const bfloat128 hi = g_ab_q[(h << 4) + 8 + part];
  acc = v_bf16_mac_acc32_b(v_bf16_shuffle_b(lo, at0, 0, 0), klo.v1, acc);
  acc = v_bf16_mac_acc32_b(v_bf16_shuffle_b(lo, at1, 0, 0), klo.v2, acc);
  acc = v_bf16_mac_acc32_b(v_bf16_shuffle_b(hi, at0, 0, 0), khi.v1, acc);
  return v_bf16_mac_acc32_b(v_bf16_shuffle_b(hi, at1, 0, 0), khi.v2, acc);
}

// Unscaled logits of 4 heads (fewer when `heads` says so) over the block. The inner loop runs over the 8 Q vectors of a
// head at one place inside them, so the shuffle indices stay in registers.
static inline void agb_quad_logits(const int h0, const int heads) {
  const float64 zf = 0.0f;
  float128 a0 = {zf, zf}, a1 = {zf, zf}, a2 = {zf, zf}, a3 = {zf, zf};
  #pragma clang loop unroll(disable)
  for (int i = 0; i < 8; ++i) {
    const uchar256 at0 = agb_pick(i << 1);
    const uchar256 at1 = agb_pick((i << 1) + 1);
    #pragma clang loop unroll(disable)
    for (int part = 0; part < 8; ++part) {
      const char256 raw   = (char256)g_ab_k[(part << 3) + i];
      const bfloat256 klo = v_convert_i8_to_bf16_all_b(((char256)((uchar256)raw << (unsigned char)4)) >> (char)4, 0);
      const bfloat256 khi = v_convert_i8_to_bf16_all_b(raw >> (char)4, 0);
      a0 = agb_mac4(a0, h0, part, klo, khi, at0, at1);
      a1 = agb_mac4(a1, h0 + 1, part, klo, khi, at0, at1);
      if (heads > 2) a2 = agb_mac4(a2, h0 + 2, part, klo, khi, at0, at1);
      if (heads > 2) a3 = agb_mac4(a3, h0 + 3, part, klo, khi, at0, at1);
    }
  }
  agb_put_sums(h0, a0);
  agb_put_sums(h0 + 1, a1);
  if (heads > 2) agb_put_sums(h0 + 2, a2);
  if (heads > 2) agb_put_sums(h0 + 3, a3);
}

// Maximum (or sum) over the 64 lanes of 4 vectors: dual group i of the result holds that of vector i in every lane.
static inline float64 agb_reduce4(const float256 s, const ag_lanes ln, const int want_max) {
  return blr4_reduce4(s, ln.m4, ln.m2, ln.m1, want_max);
}

typedef struct { uint64 slot, count; float64 neg; } agb_mask;  // even slot of each lane, filled slots, minus infinity

// Scaled logits of head h; empty slots get minus infinity.
static inline float128 agb_scaled(const int h, const agb_scales sc, const agb_mask mk) {
  const uint64 n       = mk.count;
  const float128 sums  = agb_sums(h);
  const float128 x     = {v_f32_sel_less_u32_b(mk.slot, n, sums.v1 * sc.k.v1, mk.neg),
                          v_f32_sel_less_u32_b(mk.slot + 1u, n, sums.v2 * sc.k.v2, mk.neg)};
  return x;
}

// Weights of head h from its scaled logits and the new maximum: BF16 times the V scale to g_ab_w. Returns by lane the
// sum of the weights as they were rounded, so the rounding of a key that carries the sum cancels in the division by it.
// The running output of the head is scaled by `keep`.
static inline float64 agb_weigh(const int h, const float128 x, const float64 m, const float64 keep,
                                const agb_scales sc) {
  const float64 e1 = q4skv_exp_nonpos(x.v1 - m);
  const float64 e2 = q4skv_exp_nonpos(x.v2 - m);
  const bfloat128 w = convert_float128_to_bfloat128((float128){e1 * sc.v.v1, e2 * sc.v.v2}, SW_RHNE);
  const float128 wf = v_convert_bf16_to_f32_all_b(w);
  g_ab_w[h] = w;
  g_q4_o[(h << 2) + 0] = g_q4_o[(h << 2) + 0] * keep;
  g_q4_o[(h << 2) + 1] = g_q4_o[(h << 2) + 1] * keep;
  g_q4_o[(h << 2) + 2] = g_q4_o[(h << 2) + 2] * keep;
  g_q4_o[(h << 2) + 3] = g_q4_o[(h << 2) + 3] * keep;
  return v_f32_sel_grt_f32_b(sc.rv.v1, 0.0f, wf.v1 * sc.rv.v1, e1) +
         v_f32_sel_grt_f32_b(sc.rv.v2, 0.0f, wf.v2 * sc.rv.v2, e2);
}

// Softmax of 4 heads (h0 on; fewer when `heads` says so) over the block. m and l stay packed in g_q4_ml, head i of the
// quad in dual group i, as the epilogue reads them; one exp gives the rescale factor of all 4.
static inline void agb_quad_softmax(const int h0, const int heads, const agb_mask mk, const agb_scales sc,
                                    const ag_lanes ln) {
  const float64 zf    = 0.0f;
  const float128 none = {zf, zf};
  const int quad      = h0 >> 2;
  const float128 x0   = agb_scaled(h0, sc, mk);
  const float128 x1   = agb_scaled(h0 + 1, sc, mk);
  const float128 x2   = (heads > 2) ? agb_scaled(h0 + 2, sc, mk) : none;
  const float128 x3   = (heads > 2) ? agb_scaled(h0 + 3, sc, mk) : none;
  const float256 tops = {v_f32_max_b(x0.v1, x0.v2), v_f32_max_b(x1.v1, x1.v2), v_f32_max_b(x2.v1, x2.v2),
                         v_f32_max_b(x3.v1, x3.v2)};
  const float64 m_old = g_q4_ml[quad];
  const float64 m     = v_f32_max_b(m_old, agb_reduce4(tops, ln, 1));
  const float64 keep  = q4skv_exp_nonpos(m_old - m);
  float256 sums = {zf, zf, zf, zf};
  sums.v1 = agb_weigh(h0, x0, Q4SKV_BCAST_DG(m, 0), Q4SKV_BCAST_DG(keep, 0), sc);
  sums.v2 = agb_weigh(h0 + 1, x1, Q4SKV_BCAST_DG(m, 1), Q4SKV_BCAST_DG(keep, 1), sc);
  if (heads > 2) sums.v3 = agb_weigh(h0 + 2, x2, Q4SKV_BCAST_DG(m, 2), Q4SKV_BCAST_DG(keep, 2), sc);
  if (heads > 2) sums.v4 = agb_weigh(h0 + 3, x3, Q4SKV_BCAST_DG(m, 3), Q4SKV_BCAST_DG(keep, 3), sc);
  g_q4_ml[quad]     = m;
  g_q4_ml[2 + quad] = v_f32_mac_b(g_q4_ml[2 + quad], keep, agb_reduce4(sums, ln, 0), 0);
}

// V rows of slots [first, first + 64), nibbles unpacked by the load, where the K rows were.
static inline void agb_load_values(tensor v_packed, const int kv_h, const int first) {
  #pragma clang loop unroll_count(8)
  for (int s = 0; s < AGB_VECS; ++s) {
    g_ab_k[s] = v_u8_ld_tnsr_b((int5){0, kv_h, g_ab_row[first + s], 0, 0}, v_packed, Q4SKV_KV_LD_SW);
  }
}

// One head's running output as the pair of FP32 sums the BF16 multiply writes.
static inline float256 agb_out(const int h) {
  const float256 o = {g_q4_o[(h << 2) + 0], g_q4_o[(h << 2) + 1], g_q4_o[(h << 2) + 2], g_q4_o[(h << 2) + 3]};
  return o;
}

static inline void agb_put(const int h, const float256 o) {
  g_q4_o[(h << 2) + 0] = o.v1;
  g_q4_o[(h << 2) + 1] = o.v2;
  g_q4_o[(h << 2) + 2] = o.v3;
  g_q4_o[(h << 2) + 3] = o.v4;
}

// Weights of 16 slots in all 8 groups: group `odd` of dual group 0 of head h's weights. After the odd group the next
// dual group moves to its place.
static inline bfloat128 agb_weights(const int h, const int odd) {
  const bfloat128 w = g_ab_w[h];
  const bfloat128 d = v_bf16_mov_dual_group_all_b(w, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
  const bool second = (odd != 0);
  g_ab_w[h] = v_bf16_mov_dual_group_all_b(w, 0xFFFFFFFFu, 1, 2, 3, 0, MkWrA(3, 3, 3, 3), w, second, 0);
  const bfloat128 x = v_bf16_mov_group_b(d, 0xFFFFFFFFu, Q4SKV_SWAP_GRP, d, second, 0);
  return v_bf16_mov_group_b(x, 0xFFFFFFFFu, Q4SKV_G0_TO_G1, x);
}

// One V row into one head's output.
static inline float256 agb_add_row(const float256 o, const bfloat128 w, const uchar256 at, const bfloat256 v) {
  const bfloat128 ws = v_bf16_shuffle_b(w, at, 0, 0);
  const float128 a   = v_bf16_mac_acc32_b(ws, v.v1, (float128){o.v1, o.v2});
  const float128 b   = v_bf16_mac_acc32_b(ws, v.v2, (float128){o.v3, o.v4});
  const float256 out = {a.v1, a.v2, b.v1, b.v2};
  return out;
}

typedef struct { float256 h0, h1, h2, h3; } agb_outs;     // running outputs of 4 heads
typedef struct { bfloat128 h0, h1, h2, h3; } agb_ws;      // their weights of 16 slots, in all 8 groups

// 16 V rows from g_ab_k[at] into 4 heads (fewer when `heads` says so).
static inline agb_outs agb_add_rows(agb_outs o, const agb_ws w, const int at, const int heads) {
  #pragma clang loop unroll_count(2)
  for (int s = 0; s < AGB_GROUP; ++s) {
    const bfloat256 v = ag_bf16(g_ab_k[at + s]);
    const uchar256 pk = agb_pick(s);
    o.h0 = agb_add_row(o.h0, w.h0, pk, v);
    o.h1 = agb_add_row(o.h1, w.h1, pk, v);
    if (heads > 2) o.h2 = agb_add_row(o.h2, w.h2, pk, v);
    if (heads > 2) o.h3 = agb_add_row(o.h3, w.h3, pk, v);
  }
  return o;
}

// The V rows in g_ab_k (the first `rows` of them) into 4 heads; an absent head's sums stay zero and are not stored.
static inline void agb_quad_values(const int h0, const int heads, const int rows) {
  const float64 zf   = 0.0f;
  const bfloat128 zb = (bfloat128)0.0bf;
  const float256 z   = {zf, zf, zf, zf};
  agb_outs o = {agb_out(h0), agb_out(h0 + 1), (heads > 2) ? agb_out(h0 + 2) : z,
                (heads > 2) ? agb_out(h0 + 3) : z};
  #pragma clang loop unroll(disable)
  for (int g = 0; (g << 4) < rows; ++g) {
    const agb_ws w = {agb_weights(h0, g & 1), agb_weights(h0 + 1, g & 1),
                      (heads > 2) ? agb_weights(h0 + 2, g & 1) : zb, (heads > 2) ? agb_weights(h0 + 3, g & 1) : zb};
    o = agb_add_rows(o, w, g << 4, heads);
  }
  agb_put(h0, o.h0);
  agb_put(h0 + 1, o.h1);
  if (heads > 2) agb_put(h0 + 2, o.h2);
  if (heads > 2) agb_put(h0 + 3, o.h3);
}

// The steps over 4 heads, built for 4 and for 2 heads a KV head (8 are two passes of 4).
static inline void agb_logits_and_weights(const int h0, const int heads, const agb_mask mk, const agb_scales sc,
                                          const ag_lanes ln) {
  if (heads >= 4) {
    agb_quad_logits(h0, 4);
    agb_quad_softmax(h0, 4, mk, sc, ln);
  } else {
    agb_quad_logits(h0, 2);
    agb_quad_softmax(h0, 2, mk, sc, ln);
  }
}

static inline void agb_values(const int h0, const int heads, const int rows) {
  if (heads >= 4) {
    agb_quad_values(h0, 4, rows);
  } else {
    agb_quad_values(h0, 2, rows);
  }
}

// One block of `count` keys whose rows are in g_ab_row.
static inline void agb_block(tensor k_packed, tensor k_scales, tensor v_packed, tensor v_scales, const ag_box bx,
                             const int count, const int heads) {
  const ag_lanes ln = ag_lane_consts();
  const agb_mask mk = {read_lane_id_4b_b() << 1, (uint64)(unsigned int)count,
                        (float64)(uint64)0xFF800000u};
  agb_load_keys(k_packed, bx.kv_h);
  agb_transpose_rest();
  const agb_scales sc = agb_load_scales(k_scales, v_scales, bx.kv_h, bx.scale);
  #pragma clang loop unroll(disable)
  for (int h0 = 0; h0 < heads; h0 += 4) agb_logits_and_weights(h0, heads, mk, sc, ln);
  #pragma clang loop unroll(disable)
  for (int first = 0; first < count; first += AGB_VECS) {
    agb_load_values(v_packed, bx.kv_h, first);
    #pragma clang loop unroll(disable)
    for (int h0 = 0; h0 < heads; h0 += 4) agb_values(h0, heads, s_i32_min(count - first, AGB_VECS));
  }
}

// All keys of one non-empty box.
static inline void agb_box_keys(tensor idx_table, tensor k_packed, tensor k_scales, tensor v_packed, tensor v_scales,
                                const ag_box bx, const int heads) {
  agb_make_picks();
  agb_expand_q(heads);
  const int end = ag_trimmed_end(idx_table, bx);
  int step      = bx.w_st;
  #pragma clang loop unroll(disable)
  while (step < end) {
    const agb_fill got = agb_rows(idx_table, bx, step, end);
    step = got.step;
    if (got.count > 0) agb_block(k_packed, k_scales, v_packed, v_scales, bx, got.count, heads);
  }
}

#endif  // BANZ_ATTN_GATHER_BLOCK_H
