// SPDX-License-Identifier: Apache-2.0
// The step between two blocks of a layer with norms before and after each block, in one launch:
//   y[d, r]          = x[d, r] / sqrt(mean(x[:, r]^2) + post_eps) * (post_gamma[d] + post_offset)
//   residual_out[d, r] = residual[d, r] + y[d, r]
//   norm_out[d, r]   = residual_out[d, r] / sqrt(mean(residual_out[:, r]^2) + eps) * (gamma[d] + offset)
// Every row of x and of the stream is read once, the stream and the normed row are written once. The bytes are those of
// rms_norm_bf16 followed by residual_add_rms_norm_bf16: y and the stream are rounded to BF16 where those kernels store
// them, an offset of 0 rounds before the weight too, and the squares are summed in the same order.
//
// tensors: x BF16 [D, R], residual BF16 [D, R], post_gamma BF16 [D], gamma BF16 [D], residual_out BF16 [D, R] (may be
// residual), norm_out BF16 [D, R] (may be x). srfs: post_eps, post_offset, eps, offset. Grid {R}: one index is one row.
// D is 1 to 7,680 (four rows are kept on the core); a wider launch writes nothing, the binder refuses it.
//
// Four cells of 128 values run side by side: four rows, or for a row that runs alone four of its tiles. What is left of a
// row's tiles, and a last tile that is a part, run one by one. No table lookup.

#include "../common/tpc_math_safe.h"

static inline float64 lane_sum(float64 x) {
  const uint64 g = read_lane_id_4b_b() & 7u;
  x = x + v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  x = x + v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  x = x + v_f32_mov_group_b(x, 0xFFFFFFFFu,
                            SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN |
                                SW_DUAL_GROUP3_EN,
                            0);
  x = x + v_f32_shuffle_b(x, (uchar256)((128u + (g ^ 4u)) * 0x01010101u), 0, 0);
  x = x + v_f32_shuffle_b(x, (uchar256)((128u + (g ^ 2u)) * 0x01010101u), 0, 0);
  return x + v_f32_shuffle_b(x, (uchar256)((128u + (g ^ 1u)) * 0x01010101u), 0, 0);
}
#define v_f32_reduce_add(x) lane_sum(x)
#include "norm_math.h"

#define CELLS 4
#define MAX_TILES 60
#define EACH_CELL _Pragma("clang loop unroll(full)") for (int i = 0; i < n; ++i)
#define EACH_TILE _Pragma("clang loop unroll(disable)") for (int t = s.first; t < s.end; t += down ? 1 : n)

typedef struct {
  float128 v[CELLS];
} sums_t;

// What a row group keeps on the core: its rows, their sums of squares and their 1 / rms.
typedef struct {
  bfloat128 cell[CELLS * MAX_TILES];
  float128 sum[CELLS];
  float64 inv[CELLS];
} local_t;

__local__ local_t vlm;

// The tiles first .. end - 1 of the rows from `row` on. The inlined passes below take the form as constants: n cells side
// by side, down = 1: cell i is row + i of tile t; down = 0: cell i is tile t + i of the one row. part: the values of a
// part tile, 0 for whole tiles.
typedef struct {
  int row, first, end;
} span_t;

static inline bfloat128 load_cell(int5 at, tensor from, const int part, int tail) {
  if (!part) return v_bf16_ld_tnsr_b(at, from);
  const bfloat128 v = v_bf16_ld_tnsr_partial_b(at, from, (char)(tail - 1), 0);
  return v_bf16_sel_less_u16_b(read_lane_id_2b_b(), (unsigned short)tail, v, (bfloat128)(bf16)0.0f);
}

static inline void store_cell(int5 at, tensor to, bfloat128 value, const int part, int tail) {
  if (!part) {
    v_bf16_st_tnsr(at, to, value);
  } else {
    v_bf16_st_tnsr_partial(at, to, value, (char)(tail - 1), 0);
  }
}

// value * inv * (weight + offset), rounded as rms_norm_bf16 rounds it.
static inline bfloat128 scaled(bfloat128 value, float64 inv, float128 gain, const int two_step) {
  float128 f = v_f32_mul_x2_b(v_convert_bf16_to_f32_all_b(value), inv, inv, 0);
  if (two_step) f = v_convert_bf16_to_f32_all_b(convert_float128_to_bfloat128(f, SW_RHNE));
  return convert_float128_to_bfloat128(v_f32_mul_x2_b(f, gain.v1, gain.v2, 0), SW_RHNE);
}

static inline float128 load_gain(int t, tensor gamma, float offset, const int part, int tail) {
  const float128 w = v_convert_bf16_to_f32_all_b(load_cell((int5){t << 7, 0, 0, 0, 0}, gamma, part, tail));
  return v_f32_add_x2_b(w, offset, offset, 0);
}

// The squares of the cells added to their rows' sums; a row that runs alone adds its tiles in order.
static inline sums_t add_squares(const bfloat128 cell[CELLS], sums_t sum, const int n, const int down) {
  EACH_CELL {
    const int own = down ? i : 0;
    sum.v[own] = v_bf16_mac_acc32_b(cell[i], cell[i], sum.v[own]);
  }
  return sum;
}

#define SUM_ROWS (down ? n : 1)
#define EACH_SUM _Pragma("clang loop unroll(full)") for (int i = 0; i < SUM_ROWS; ++i)
#define CELL_AT(i) ((int5){(down ? t : t + (i)) << 7, down ? s.row + (i) : s.row, 0, 0, 0})
#define KEPT(i) l->cell[down ? t * CELLS + (i) : t + (i)]

// The rows of x kept on the core and their squares.
static inline void read_rows(__local__ local_t* l, tensor x, const span_t s, const int n, const int down, const int part,
                             int tail) {
  sums_t sum;
  EACH_SUM { sum.v[i] = l->sum[i]; }
  EACH_TILE {
    bfloat128 cell[CELLS];
    EACH_CELL { cell[i] = load_cell(CELL_AT(i), x, part, tail); }
    sum = add_squares(cell, sum, n, down);
    EACH_CELL { KEPT(i) = cell[i]; }
  }
  EACH_SUM { l->sum[i] = sum.v[i]; }
}

// The kept rows normed and added to the stream; the stream's rows stay on the core.
static inline void add_rows(__local__ local_t* l, tensor residual, tensor post_gamma, tensor residual_out, float offset,
                            const int two_step, const span_t s, const int n, const int down, const int part, int tail) {
  sums_t sum;
  float64 inv[CELLS];
  EACH_SUM { sum.v[i] = l->sum[i]; }
  EACH_CELL { inv[i] = l->inv[down ? i : 0]; }
  EACH_TILE {
    float128 gain = load_gain(t, post_gamma, offset, part, tail);
    bfloat128 now[CELLS];
    EACH_CELL {
      if (!down && i > 0) gain = load_gain(t + i, post_gamma, offset, part, tail);
      const float128 y = v_convert_bf16_to_f32_all_b(scaled(KEPT(i), inv[i], gain, two_step));
      const float128 old = v_convert_bf16_to_f32_all_b(load_cell(CELL_AT(i), residual, part, tail));
      now[i] = convert_float128_to_bfloat128(v_f32_add_x2_b(y, old.v1, old.v2, 0), SW_RHNE);
    }
    sum = add_squares(now, sum, n, down);
    EACH_CELL { KEPT(i) = now[i]; }
    EACH_CELL { store_cell(CELL_AT(i), residual_out, now[i], part, tail); }
  }
  EACH_SUM { l->sum[i] = sum.v[i]; }
}

static inline void norm_rows(const __local__ local_t* l, tensor gamma, tensor norm_out, float offset, const int two_step,
                             const span_t s, const int n, const int down, const int part, int tail) {
  float64 inv[CELLS];
  EACH_CELL { inv[i] = l->inv[down ? i : 0]; }
  EACH_TILE {
    float128 gain = load_gain(t, gamma, offset, part, tail);
    EACH_CELL {
      if (!down && i > 0) gain = load_gain(t + i, gamma, offset, part, tail);
      store_cell(CELL_AT(i), norm_out, scaled(KEPT(i), inv[i], gain, two_step), part, tail);
    }
  }
}

// One body for every row and both norms: the text stays small, and it runs twice a row only.
static inline void inverse_rms(__local__ local_t* l, float64 inv_width, float eps, int n) {
  #pragma clang loop unroll(disable)
  for (int i = 0; i < n; ++i) {
    l->inv[i] = tpc_rsqrt_f32_safe(norm_sum_squares(l->sum[i]) * inv_width + eps);
    l->sum[i] = (float128){0.0f, 0.0f};
  }
}

// PASS(span, n, down, part) over all tiles of the rows: four rows side by side, or one row's tiles by four, the whole
// tiles left over, and the part tile.
#define ALL_TILES(PASS)                                         \
  if (many) {                                                   \
    PASS(((span_t){row, 0, tiles}), CELLS, 1, 0);               \
  } else {                                                      \
    PASS(((span_t){row, 0, fours}), CELLS, 0, 0);               \
    PASS(((span_t){row, fours, whole}), 1, 0, 0);               \
    if (whole < tiles) PASS(((span_t){row, whole, tiles}), 1, 0, 1); \
  }
#define READ(s, n, down, part) read_rows(l, x, s, n, down, part, tail)
#define ADD(two_step, s, n, down, part) \
  add_rows(l, residual, post_gamma, residual_out, post_offset, two_step, s, n, down, part, tail)
#define ADD_ONE_STEP(s, n, down, part) ADD(0, s, n, down, part)
#define ADD_TWO_STEP(s, n, down, part) ADD(1, s, n, down, part)
#define NORM(two_step, s, n, down, part) norm_rows(l, gamma, norm_out, offset, two_step, s, n, down, part, tail)
#define NORM_ONE_STEP(s, n, down, part) NORM(0, s, n, down, part)
#define NORM_TWO_STEP(s, n, down, part) NORM(1, s, n, down, part)

void main(tensor x, tensor residual, tensor post_gamma, tensor gamma, tensor residual_out, tensor norm_out,
          float post_eps, float post_offset, float eps, float offset) {
  const int width = get_dim_size(x, 0);
  if (width <= 0 || width > MAX_TILES * 128) return;
  const int tiles = (width + 127) >> 7, whole = width >> 7, fours = whole & ~(CELLS - 1);
  const int tail = width & 127;  // the values of a part tile, 0: none
  const float64 inv_width = tpc_rcp_nonneg_f32((float64)(float)width);
  const int5 begin = get_index_space_offset(), end = begin + get_index_space_size();
  const int r_end = s_i32_min(end[0], get_dim_size(x, 1));
  __local__ local_t* const l = &vlm;
  #pragma clang loop unroll(full)
  for (int i = 0; i < CELLS; ++i) l->sum[i] = (float128){0.0f, 0.0f};
  int step;
  #pragma clang loop unroll(disable)
  for (int row = begin[0]; row < r_end; row += step) {
    const int many = (tail == 0) && (row + CELLS <= r_end);
    step = many ? CELLS : 1;
    ALL_TILES(READ)
    inverse_rms(l, inv_width, post_eps, step);
    if (post_offset == 0.0f) {
      ALL_TILES(ADD_TWO_STEP)
    } else {
      ALL_TILES(ADD_ONE_STEP)
    }
    inverse_rms(l, inv_width, eps, step);
    if (offset == 0.0f) {
      ALL_TILES(NORM_TWO_STEP)
    } else {
      ALL_TILES(NORM_ONE_STEP)
    }
  }
}
