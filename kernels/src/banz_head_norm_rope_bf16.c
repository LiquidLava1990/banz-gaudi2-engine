// SPDX-License-Identifier: Apache-2.0
// The query and key head rows of a step made ready for the attention, in one launch: each head row of 128 values is
// normed without a weight, y = x / sqrt(mean(x^2) + epsilon), then turned by its row's rope (turn = 1). The bytes are
// those of rms_norm_bf16 with a weight of ones followed by rope_tail_bf16 over all 128 values, for the queries and for
// the keys: y is rounded to BF16 before the turn.
//
// tensors: q BF16 [128, HQ, R], k BF16 [128, HK, R] (any stride a row, so both may lie in one projection's output),
// positions I32 [R], table FP32 [128, P] (64 cosines, then 64 sines a position), q_out BF16 [128, HQ, R] (may be q),
// k_out BF16 [128, HK, R] (may be k), then only for ring = 1: v BF16 [128, HK, R], row_slots I32 [R], k_ring and v_ring
// BF16 [128 * HK, B, 1, slots].
// srfs: epsilon, turn, ring. ring = 1 writes the keys and the values' own bits into their ring rows
// (banz_kv_ring_at.h, the rule of the KV write kernel) in place of k_out.
// Grid {HQ + HK, R}: one index is one head of one row, the queries' heads first. A row whose position is below 0, or not
// in the table when it turns, writes nothing. A head width other than 128 writes nothing; the binder refuses it.
//
// Four heads run side by side and share one reduction and one inverse square root. No table lookup.

#include "../common/tpc_math_safe.h"
#include "../common/banz_kv_ring_at.h"

#define HEADS 4
#define EACH_HEAD _Pragma("clang loop unroll(full)") for (int i = 0; i < HEADS; ++i)
#define OWN_GROUP(g0, g1, g2, g3) v_f32_mov_dual_group_all_b(v, 0xFFFFFFFFu, 0, 1, 2, 3, MkWrA(g0, g1, g2, g3), into)

typedef struct {
  uchar256 m4, m2, m1;
} shuffles_t;

typedef struct {
  float64 cosine, sine;
} turn_t;

// Head h of the launch row lies at `at` + h * `step`.
typedef struct {
  int5 at, step;
} place_t;

static inline shuffles_t read_shuffles(void) {
  const uint64 g = read_lane_id_4b_b() & 7u;
  const shuffles_t s = {(uchar256)((128u + (g ^ 4u)) * 0x01010101u), (uchar256)((128u + (g ^ 2u)) * 0x01010101u),
                        (uchar256)((128u + (g ^ 1u)) * 0x01010101u)};
  return s;
}

static inline float64 put_group(const float64 into, const float64 v, const int i) {
  return i == 0 ? OWN_GROUP(3, 0, 0, 0) : i == 1 ? OWN_GROUP(0, 3, 0, 0) : i == 2 ? OWN_GROUP(0, 0, 3, 0) : OWN_GROUP(0, 0, 0, 3);
}

static inline float64 all_group(const float64 v, const int i) {
  return i == 0 ? v_f32_mov_dual_group_all_b(v, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0)
       : i == 1 ? v_f32_mov_dual_group_all_b(v, 0xFFFFFFFFu, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0)
       : i == 2 ? v_f32_mov_dual_group_all_b(v, 0xFFFFFFFFu, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0)
                : v_f32_mov_dual_group_all_b(v, 0xFFFFFFFFu, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0);
}

// 1 / sqrt(mean of the squares + epsilon) of the four rows in[i], row i in every lane of dual group i.
static inline float64 inverse_rms(const bfloat128 in[HEADS], float epsilon, const shuffles_t s) {
  float64 folded = 0.0f;
  EACH_HEAD {
    const float128 sq = v_bf16_mac_acc32_b(in[i], in[i], (float128){0.0f, 0.0f});
    float64 x = sq.v1 + sq.v2;
    x = x + v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
    x = x + v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
    folded = put_group(folded, x, i);
  }
  folded = folded + v_f32_mov_group_b(folded, 0xFFFFFFFFu,
                                      SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |
                                          SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN,
                                      0);
  folded = folded + v_f32_shuffle_b(folded, s.m4, 0, 0);
  folded = folded + v_f32_shuffle_b(folded, s.m2, 0, 0);
  folded = folded + v_f32_shuffle_b(folded, s.m1, 0, 0);
  return tpc_rsqrt_f32_safe(folded * (1.0f / 128.0f) + epsilon);
}

// Heads first .. end - 1 of one row: normed, turned, stored. A last group of fewer than four repeats its last head.
static inline void ready_heads(tensor from, const place_t src, tensor to, const place_t dst, int first, int end,
                               const turn_t rope, int turn, float epsilon, const shuffles_t s) {
  #pragma clang loop unroll(disable)
  for (int h = first; h < end; h += HEADS) {
    bfloat128 in[HEADS];
    int own[HEADS];
    EACH_HEAD { own[i] = s_i32_min(h + i, end - 1); }
    EACH_HEAD { in[i] = v_bf16_ld_tnsr_b(src.at + src.step * own[i], from); }
    const float64 inv = inverse_rms(in, epsilon, s);
    bfloat128 out[HEADS];
    EACH_HEAD {
      const float64 mine = all_group(inv, i);
      out[i] = convert_float128_to_bfloat128(v_f32_mul_x2_b(v_convert_bf16_to_f32_all_b(in[i]), mine, mine, 0), SW_RHNE);
    }
    if (turn) {
      EACH_HEAD {
        const float128 x = v_convert_bf16_to_f32_all_b(out[i]);
        const float128 y = {x.v1 * rope.cosine - x.v2 * rope.sine, x.v2 * rope.cosine + x.v1 * rope.sine};
        out[i] = convert_float128_to_bfloat128(y, SW_RHNE);
      }
    }
    EACH_HEAD { v_bf16_st_tnsr(dst.at + dst.step * own[i], to, out[i]); }
  }
}

static inline void copy_heads(tensor from, const place_t src, tensor to, const place_t dst, int first, int end) {
  #pragma clang loop unroll(disable)
  for (int h = first; h < end; ++h) {
    v_bf16_st_tnsr(dst.at + dst.step * h, to, v_bf16_ld_tnsr_b(src.at + src.step * h, from));
  }
}

void main(tensor q, tensor k, tensor positions, tensor table, tensor q_out, tensor k_out, tensor v, tensor row_slots,
          tensor k_ring, tensor v_ring, float epsilon, int turn, int ring) {
  if (get_dim_size(q, 0) != 128 || get_dim_size(k, 0) != 128) return;
  if (turn && get_dim_size(table, 0) != 128) return;
  const int q_heads = get_dim_size(q, 1), rows = get_dim_size(q, 2);
  const int max_pos = turn ? get_dim_size(table, 1) : 0x7FFFFFFF;
  const int ring_rows = ring ? get_dim_size(k_ring, 1) : 0, slots = ring ? get_dim_size(k_ring, 3) : 0;
  const int5 begin = get_index_space_offset(), end = begin + get_index_space_size();
  const int r_end = s_i32_min(end[1], rows);
  const int q_end = s_i32_min(end[0], q_heads);
  const int k_first = s_i32_max(begin[0] - q_heads, 0);
  const int k_end = s_i32_min(end[0] - q_heads, get_dim_size(k, 1));
  const shuffles_t s = read_shuffles();
  turn_t rope = {0.0f, 0.0f};
  #pragma clang loop unroll(disable)
  for (int row = begin[1]; row < r_end; ++row) {
    const int pos = kw_i32(positions, row, 0);
    if (pos < 0 || pos >= max_pos) continue;
    if (turn) {
      rope.cosine = v_f32_ld_tnsr_b((int5){0, pos, 0, 0, 0}, table);
      rope.sine = v_f32_ld_tnsr_b((int5){64, pos, 0, 0, 0}, table);
    }
    const place_t line = {{0, 0, row, 0, 0}, {0, 1, 0, 0, 0}};
    ready_heads(q, line, q_out, line, begin[0], q_end, rope, turn, epsilon, s);
    if (k_first >= k_end) continue;
    if (!ring) {
      ready_heads(k, line, k_out, line, k_first, k_end, rope, turn, epsilon, s);
      continue;
    }
    const place_t to = {kw_ring_at(positions, row_slots, row, rows, ring_rows, (ring_rows & (ring_rows - 1)) == 0, slots),
                        {128, 0, 0, 0, 0}};
    if (to.at[3] < 0) continue;
    ready_heads(k, line, k_ring, to, k_first, k_end, rope, turn, epsilon, s);
    copy_heads(v, line, v_ring, to, k_first, k_end);
  }
}
