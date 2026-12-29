// SPDX-License-Identifier: Apache-2.0
// Grid {HQ + HK, R}. One owner per head. at[0:2,h,r] is (row, page)
// in two disjoint FP4 pools. The caller guarantees unique valid destinations.
#define KVQ_PACK_ONLY
#define KVQ_KEY_FINE
#include "../common/core_kv_fp4.h"
#include "../common/tpc_math_safe.h"

// Same reduction tree as banz_norm_add_norm_bf16, including the residual pass.
// Generate shuffle masks from the lane ID to avoid constant vectors in .rodata.
static inline float64 lane_sum(float64 x) {
  const uint64 g = read_lane_id_4b_b() & 7u;
  x = x + v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  x = x + v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  x = x + v_f32_mov_group_b(x, 0xFFFFFFFFu, KVQ_SWAP_GRP, 0);
  x = x + v_f32_shuffle_b(x, (uchar256)((128u + (g ^ 4u)) * 0x01010101u), 0, 0);
  x = x + v_f32_shuffle_b(x, (uchar256)((128u + (g ^ 2u)) * 0x01010101u), 0, 0);
  return x + v_f32_shuffle_b(x, (uchar256)((128u + (g ^ 1u)) * 0x01010101u), 0, 0);
}
#define v_f32_reduce_add(x) lane_sum(x)
#include "../src/norm_math.h"
#undef v_f32_reduce_add

static inline bfloat128 ready_head(bfloat128 in, float epsilon, float64 cosine, float64 sine) {
  const float128 sq = v_bf16_mac_acc32_b(in, in, (float128){0.0f, 0.0f});
  const float64 inv = norm_refined_rsqrt(norm_sum_squares(sq) * (1.0f / 128.0f) + epsilon);
  const bfloat128 norm = convert_float128_to_bfloat128(
      v_f32_mul_x2_b(v_convert_bf16_to_f32_all_b(in), inv, inv, 0), SW_RHNE);
  const float128 x = v_convert_bf16_to_f32_all_b(norm);
  const float128 y = {x.v1 * cosine - x.v2 * sine, x.v2 * cosine + x.v1 * sine};
  return convert_float128_to_bfloat128(y, SW_RHNE);
}

#define READ_I32(t, a, b, c) s_i32_ld_g((__global int *)gen_addr((int5){a, b, c, 0, 0}, t))

void main(tensor q, tensor k, tensor v, tensor positions, tensor table, tensor at,
          tensor q_out, tensor k_pages, tensor v_pages, float epsilon) {
  const int nq = get_dim_size(q, 1), nk = get_dim_size(k, 1), rows = get_dim_size(q, 2);
  const int pages = get_dim_size(k_pages, 3), limit = get_dim_size(table, 1);
  if (nq <= 0 || nk <= 0 || rows <= 0 || pages <= 0 || limit <= 0 || nq > 0x7fffffff - nk) return;
  if (get_dim_size(q, 0) != 128 || get_dim_size(k, 0) != 128 || get_dim_size(v, 0) != 128 ||
      get_dim_size(q_out, 0) != 128 || get_dim_size(table, 0) != 128 || get_dim_size(positions, 0) != rows ||
      get_dim_size(q_out, 1) != nq || get_dim_size(v, 1) != nk || get_dim_size(k, 2) != rows ||
      get_dim_size(v, 2) != rows || get_dim_size(q_out, 2) != rows || get_dim_size(at, 0) != 2 ||
      get_dim_size(at, 1) != nk || get_dim_size(at, 2) != rows) return;
  if (kvq_key_rows(k_pages) != 128 || kvq_key_rows(v_pages) != 128 ||
      get_dim_size(k_pages, 2) != 1 || get_dim_size(v_pages, 2) != 1 || get_dim_size(v_pages, 3) != pages) return;

  const int5 begin = get_index_space_offset(), size = get_index_space_size();
  if (begin[0] < 0 || begin[1] < 0 || begin[0] >= nq + nk || begin[1] >= rows ||
      begin[2] != 0 || begin[3] != 0 || begin[4] != 0 || size[0] <= 0 || size[1] <= 0) return;
  const int stop = begin[0] + s_i32_min(size[0], nq + nk - begin[0]);
  const int last = begin[1] + s_i32_min(size[1], rows - begin[1]);
  #pragma clang loop unroll(disable)
  for (int r = begin[1]; r < last; ++r) {
    const int pos = READ_I32(positions, r, 0, 0);
    if (pos < 0 || pos >= limit) continue;
    const float64 cosine = v_f32_ld_tnsr_b((int5){0, pos, 0, 0, 0}, table);
    const float64 sine = v_f32_ld_tnsr_b((int5){64, pos, 0, 0, 0}, table);
    #pragma clang loop unroll(disable)
    for (int i = begin[0]; i < stop; ++i) {
      const int query = i < nq;
      const int h = query ? i : i - nq;
      const int5 coord = {0, h, r, 0, 0};
      const bfloat128 in = query ? v_bf16_ld_tnsr_b(coord, q) : v_bf16_ld_tnsr_b(coord, k);
      const bfloat128 y = ready_head(in, epsilon, cosine, sine);
      if (query) {
        v_bf16_st_tnsr(coord, q_out, y);
      } else {
        const int row = READ_I32(at, 0, h, r), page = READ_I32(at, 1, h, r);
        if (row < 0 || row >= 128 || page < 0 || page >= pages) continue;
        kvq_st_key_vec(y, k_pages, row, page, 128);
        kvq_st_key_vec(v_bf16_ld_tnsr_b(coord, v), v_pages, row, page, 128);
      }
    }
  }
}
