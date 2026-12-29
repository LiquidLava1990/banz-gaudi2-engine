// Adds one input to each of up to four streams and writes the streams and their RMS norm:
//   w[s, r]     = 2 * sigmoid(raw[s, r] * inj_scale)
//   h_out[s, r] = bf16(h[s, r] + w[s, r] * y[r])
//   norm[s, r]  = h_out[s, r] / sqrt(mean(h_out[s, r]^2) + epsilon) * (gamma[s] + weight_offset)
// tensors: h BF16 [S * G, R], y BF16 [G, R], raw BF16 [S, R], gamma BF16 [S * G], h_out BF16 [S * G, R] (may be h),
// norm BF16 [S * G, R]. srfs: G, inj_scale, epsilon, weight_offset. Grid {S, R}: one index is one stream of one row.
// G is a multiple of 128 up to 2048, S at most 4; any other shape writes nothing, as the runner's shape check refuses it.
//
// Same bytes as the one stream form: every step keeps its rounding and the squares of a stream are summed in the same
// order. Two 64 lane FP32 vectors an instruction, and a box that holds all four streams runs them side by side, so
// each stream's chain of dependent sums is filled with the other three. No table lookup.

#include "../common/tpc_math_safe.h"

#define TILES 16
#define LANES 4
#define ROWS 4  // rows whose weights are made together
#define GROUPS_ALL (SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)
#define EACH_STREAM _Pragma("clang loop unroll(full)") for (int i = 0; i < streams; ++i)
#define EACH_TILE _Pragma("clang loop unroll(disable)") for (int k = 0; k < tiles; ++k)

typedef struct {
  float128 gain[LANES][TILES];   // gamma + weight_offset
  float64 weight[ROWS][LANES];
  bfloat128 kept[LANES][TILES];  // h_out of the current row
} local_t;

__local__ local_t vlm;

// One vector a stream.
typedef struct {
  float64 v[LANES];
} each_t;

#define OWN_GROUP(g0, g1, g2, g3) v_f32_mov_dual_group_all_b(v, 0xFFFFFFFFu, 0, 1, 2, 3, MkWrA(g0, g1, g2, g3), into)
// Dual group i of v put into dual group i of `into`.
static inline float64 put_group(const float64 into, const float64 v, const int i) {
  return i == 0 ? OWN_GROUP(3, 0, 0, 0) : i == 1 ? OWN_GROUP(0, 3, 0, 0) : i == 2 ? OWN_GROUP(0, 0, 3, 0) : OWN_GROUP(0, 0, 0, 3);
}

// The sum over the 64 lanes of up to four vectors, vector i in every lane of dual group i. Each vector is summed as
// alone: dual groups, group, then lanes.
static inline float64 sum_lanes(const each_t part, const int streams) {
  float64 folded = 0.0f;
  EACH_STREAM {
    float64 x = part.v[i];
    x = x + v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
    x = x + v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
    folded = put_group(folded, x, i);
  }
  const uint64 lane = read_lane_id_4b_b() & 7u;
  folded = folded + v_f32_mov_group_b(folded, 0xFFFFFFFFu, GROUPS_ALL, 0);
  folded = folded + v_f32_shuffle_b(folded, (uchar256)((128u + (lane ^ 4u)) * 0x01010101u), 0, 0);
  folded = folded + v_f32_shuffle_b(folded, (uchar256)((128u + (lane ^ 2u)) * 0x01010101u), 0, 0);
  return folded + v_f32_shuffle_b(folded, (uchar256)((128u + (lane ^ 1u)) * 0x01010101u), 0, 0);
}

// Dual group i of v in all lanes.
static inline float64 spread(const float64 v, const int i) {
  return i == 0 ? v_f32_mov_dual_group_all_b(v, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0)
       : i == 1 ? v_f32_mov_dual_group_all_b(v, 0xFFFFFFFFu, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0)
       : i == 2 ? v_f32_mov_dual_group_all_b(v, 0xFFFFFFFFu, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0)
                : v_f32_mov_dual_group_all_b(v, 0xFFFFFFFFu, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0);
}

#define RAW_ROW(q) \
  const bfloat128 in##q = v_bf16_ld_tnsr_partial_b((int5){0, s_i32_min(row + q, last), 0, 0, 0}, raw, 3, 0); \
  const float64 x##q = convert_bfloat128_to_float128(in##q, SW_LINEAR).v1 * inj_scale; \
  float64 g##q;
#define KEEP_WEIGHTS(q) \
  { \
    float64 all = v_f32_mov_dual_group_all_b(2.0f * g##q, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0); \
    all = v_f32_mov_group_b(all, 0xFFFFFFFFu, GROUPS_ALL & ~SW_GROUP0_EN, all); \
    EACH_STREAM { l->weight[q][i] = v_f32_shuffle_b(all, (uchar256)((0x80u + (unsigned)(first + i)) * 0x01010101u), 0, 0); } \
  }

// weight[q][i] = 2 * sigmoid(raw[first + i, row + q] * inj_scale) in all lanes, for the ROWS rows from `row`.
static inline void load_weights(__local__ local_t* l, tensor raw, int first, int row, int last, float inj_scale,
                                const int streams) {
  RAW_ROW(0) RAW_ROW(1) RAW_ROW(2) RAW_ROW(3)
  TPC_SIGMOID_F32_QUAD(x0, x1, x2, x3, g0, g1, g2, g3);
  KEEP_WEIGHTS(0) KEEP_WEIGHTS(1) KEEP_WEIGHTS(2) KEEP_WEIGHTS(3)
}

static inline void load_gains(__local__ local_t* l, tensor gamma, int first, int tiles, float weight_offset, const int streams) {
  EACH_TILE {
    EACH_STREAM {
      const int5 at = {((first + i) * tiles + k) << 7, 0, 0, 0, 0};
      l->gain[i][k] = v_f32_add_x2_b(v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(at, gamma)), weight_offset, weight_offset, 0);
    }
  }
}

// h_out of one row, kept for its norm; returns 64 partial sums of each stream's squares.
static inline each_t add_row(__local__ local_t* l, tensor h, tensor y, tensor h_out, int first, int row, int tiles,
                             const each_t weight, const int streams) {
  float128 sum[LANES];
  int5 at[LANES], to[LANES];
  const int5 next = {128, 0, 0, 0, 0};
  EACH_STREAM {
    sum[i] = (float128){0.0f, 0.0f};
    at[i] = (int5){(first + i) * (tiles << 7), row, 0, 0, 0};
    to[i] = at[i];
  }
  int5 from = {0, row, 0, 0, 0};
  EACH_TILE {
    float128 old[LANES], now[LANES];
    bfloat128 out[LANES];
    const float128 in = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(from, y, SW_L0CS));
    from = from + next;
    EACH_STREAM {
      old[i] = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(at[i], h, SW_L0CS));
      at[i] = at[i] + next;
    }
    EACH_STREAM { now[i] = v_f32_mac_x2_b(in, weight.v[i], weight.v[i], old[i], 0); }
    EACH_STREAM { out[i] = convert_float128_to_bfloat128(now[i], SW_RHNE); }
    EACH_STREAM { sum[i] = v_bf16_mac_acc32_b(out[i], out[i], sum[i]); }
    EACH_STREAM { l->kept[i][k] = out[i]; }
    EACH_STREAM {
      v_bf16_st_tnsr(to[i], h_out, out[i]);
      to[i] = to[i] + next;
    }
  }
  each_t square;
  EACH_STREAM { square.v[i] = sum[i].v1 + sum[i].v2; }
  return square;
}

static inline void norm_row(const __local__ local_t* l, tensor norm, int first, int row, int tiles, const each_t inv_rms,
                            const int streams) {
  int5 to[LANES];
  const int5 next = {128, 0, 0, 0, 0};
  EACH_STREAM { to[i] = (int5){(first + i) * (tiles << 7), row, 0, 0, 0}; }
  EACH_TILE {
    float128 value[LANES], gain[LANES];
    EACH_STREAM { value[i] = v_convert_bf16_to_f32_all_b(l->kept[i][k]); }
    EACH_STREAM { gain[i] = l->gain[i][k]; }
    EACH_STREAM { value[i] = v_f32_mul_x2_b(value[i], inv_rms.v[i], inv_rms.v[i], 0); }
    EACH_STREAM { value[i] = v_f32_mul_x2_b(value[i], gain[i].v1, gain[i].v2, 0); }
    EACH_STREAM {
      v_bf16_st_tnsr(to[i], norm, convert_float128_to_bfloat128(value[i], SW_RHNE));
      to[i] = to[i] + next;
    }
  }
}

void main(tensor h, tensor y, tensor raw, tensor gamma, tensor h_out, tensor norm, int width, float inj_scale,
          float epsilon, float weight_offset) {
  const int5 begin = get_index_space_offset();
  const int5 end = begin + get_index_space_size();
  if (width <= 0 || width > (TILES << 7) || (width & 127) != 0 || end[0] > LANES) return;
  const int tiles = width >> 7;
  const float64 inv_width = tpc_rcp_nonneg_f32((float64)(float)width);
#define RUN_STREAMS(first, streams)                                                                       \
  load_gains(&vlm, gamma, first, tiles, weight_offset, streams);                                            \
  _Pragma("clang loop unroll(disable)") for (int row = begin[1]; row < end[1]; ++row) {                   \
    const int q = (row - begin[1]) & (ROWS - 1);                                                          \
    if (q == 0) load_weights(&vlm, raw, first, row, end[1] - 1, inj_scale, streams);                      \
    each_t weight;                                                                                        \
    _Pragma("clang loop unroll(full)") for (int i = 0; i < streams; ++i) weight.v[i] = vlm.weight[q][i];  \
    const each_t square = add_row(&vlm, h, y, h_out, first, row, tiles, weight, streams);                   \
    each_t inv_rms;                                                                                       \
    const float64 rms = tpc_rsqrt_f32_safe(sum_lanes(square, streams) * inv_width + epsilon);             \
    _Pragma("clang loop unroll(full)") for (int i = 0; i < streams; ++i) inv_rms.v[i] = spread(rms, i);   \
    norm_row(&vlm, norm, first, row, tiles, inv_rms, streams);                                              \
  }
  if (end[0] - begin[0] == LANES) {
    RUN_STREAMS(0, LANES)
    return;
  }
#pragma clang loop unroll(disable)
  for (int s = begin[0]; s < end[0]; ++s) {
    RUN_STREAMS(s, 1)
  }
}
