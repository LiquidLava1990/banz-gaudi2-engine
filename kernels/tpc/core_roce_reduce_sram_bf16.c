// SPDX-License-Identifier: Apache-2.0
// One work item per 128 BF16 elements. Rank r starts at r * shard_stride_elems
// in the flat receive descriptor. Bind out at rank 0's base or disjointly.
#include "../common/tpc_math_safe.h"

static inline float128 load_full(tensor rx, int col) {
  const bfloat128 x = v_bf16_ld_tnsr_b((int5){col, 0, 0, 0, 0}, rx, SW_L0CS);
  return v_convert_bf16_to_f32_all_b(x);
}

static inline float128 load_tail(tensor rx, int col, char last) {
  const bfloat128 x = v_bf16_ld_tnsr_partial_b((int5){col, 0, 0, 0, 0}, rx, last, 0);
  return convert_bfloat128_to_float128(x, SW_LINEAR);
}

static inline float128 add_pair(float128 a, float128 b) {
  return (float128){a.v1 + b.v1, a.v2 + b.v2};
}

void main(tensor rx_shards, tensor out, int elem_count, int ways, int shard_stride_elems) {
  const int stride = shard_stride_elems;
  if (ways < 2 || ways > 8 || elem_count <= 0 ||
      stride < elem_count || (stride & 127) != 0) return;

  const int capacity = (int)get_dim_size(rx_shards, 0);
  if (capacity < elem_count || (int)get_dim_size(out, 0) < elem_count) return;
  // Compare in whole vectors so even malformed strides cannot overflow.
  // This also proves every scalar rank * stride + col below fits in int.
  if ((ways - 1) * (stride >> 7) > ((capacity - elem_count) >> 7)) return;

  const int5 begin = get_index_space_offset(), size = get_index_space_size();
  const int full = elem_count >> 7;
  const int tail = elem_count & 127;
  const int tiles = full + (tail != 0);
  int tile = begin[0];
  if (tile < 0 || tile >= tiles || size[0] <= 0) return;
  const int end = tile + s_i32_min(size[0], tiles - tile);
  const int stop = s_i32_min(full, end);

  // Dispatch once per box. Each store depends on every input of its tile.
  // Seed from rank 0, never +0.0f, to preserve an all-negative-zero sum.
  if (ways == 2) {
    #pragma clang loop unroll(disable)
    for (; tile < stop; ++tile) {
      const int col = tile << 7;
      const float128 a = load_full(rx_shards, col);
      const float128 b = load_full(rx_shards, col + stride);
      v_bf16_st_tnsr((int5){col, 0, 0, 0, 0}, out,
                     convert_float128_to_bfloat128(add_pair(a, b), SW_RHNE), 0);
    }
  } else if (ways == 4) {
    #pragma clang loop unroll(disable)
    for (; tile < stop; ++tile) {
      const int col = tile << 7;
      const float128 a = load_full(rx_shards, col);
      const float128 b = load_full(rx_shards, col + stride);
      const float128 c = load_full(rx_shards, col + 2 * stride);
      const float128 d = load_full(rx_shards, col + 3 * stride);
      const float128 acc = add_pair(add_pair(add_pair(a, b), c), d);
      v_bf16_st_tnsr((int5){col, 0, 0, 0, 0}, out,
                     convert_float128_to_bfloat128(acc, SW_RHNE), 0);
    }
  } else {
    #pragma clang loop unroll(disable)
    for (; tile < stop; ++tile) {
      const int col = tile << 7;
      float128 acc = load_full(rx_shards, col);
      #pragma clang loop unroll(disable)
      for (int rank = 1; rank < ways; ++rank) {
        acc = add_pair(acc, load_full(rx_shards, col + rank * stride));
      }
      v_bf16_st_tnsr((int5){col, 0, 0, 0, 0}, out,
                     convert_float128_to_bfloat128(acc, SW_RHNE), 0);
    }
  }

  // Only the box containing tile 'full' can reach this partial store.
  if (tile < end) {
    const int col = tile << 7;
    const char last = (char)(tail - 1);
    float128 acc = load_tail(rx_shards, col, last);
    #pragma clang loop unroll(disable)
    for (int rank = 1; rank < ways; ++rank) {
      acc = add_pair(acc, load_tail(rx_shards, col + rank * stride, last));
    }
    v_bf16_st_tnsr_partial((int5){col, 0, 0, 0, 0}, out,
                           convert_float128_to_bfloat128(acc, SW_LINEAR | SW_RHNE), last, 0);
  }
}
