// SPDX-License-Identifier: Apache-2.0
// DeepSeek V4.1, EP4. Dispatch PICK, signal, wait for all producers, then PACK.
// PACK alone accepts the existing dense router output. See WALL2_NOTES.md.
#define OC_E 384
#define OC_L 96
#define OC_K 6
#define OC_R 256
#define OC_OUT (-2147483647 - 1)
#define OC_NONE 2147483647
#ifndef OC_HOST_PACK
#define OC_LOOP _Pragma("clang loop unroll(disable)")
#define OC_ADDR(t,x,y) gen_addr((int5){(x),(y),0,0,0}, t)
#endif
#define OC_PUT(i,v) s_i32_st_g(OC_ADDR(plan,i,0), (v))

#ifndef OC_HOST_PACK
#include "../common/tpc_math_safe.h"

// Same butterfly and corrected quotient as banz_dsv4_lanes.h. Build the
// permutation in registers. No constant masks in global memory.
#define OC_SWAP (SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | \
                 SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)
static inline uchar256 oc_xor(unsigned int bit) {
  const uint64 i = read_lane_id_4b_b();
  return (uchar256)((0x80u | ((i & 8u) << 2u) | ((i & 7u) ^ bit)) * 0x01010101u);
}
#define OC_ADD(a,b) ((a) + (b))
#define OC_FOLD(name,type,ty,op) \
static inline type name(type x) { \
  x = op(x, v_##ty##_mov_dual_group_all_b(x, 0xffffffffu, 1,0,3,2, MkWrA(3,3,3,3), 0)); \
  x = op(x, v_##ty##_mov_dual_group_all_b(x, 0xffffffffu, 2,3,0,1, MkWrA(3,3,3,3), 0)); \
  x = op(x, v_##ty##_mov_group_b(x, 0xffffffffu, OC_SWAP, 0)); \
  x = op(x, v_##ty##_shuffle_b(x, oc_xor(4u), 0, 0)); \
  x = op(x, v_##ty##_shuffle_b(x, oc_xor(2u), 0, 0)); \
  return op(x, v_##ty##_shuffle_b(x, oc_xor(1u), 0, 0)); \
}
OC_FOLD(oc_max, int64, i32, v_i32_max_b)
OC_FOLD(oc_min, int64, i32, v_i32_min_b)
OC_FOLD(oc_sum, float64, f32, OC_ADD)

static inline float64 oc_div(float64 a, float64 b) {
  const float64 r = tpc_rcp_nonneg_f32(b);
  const float64 q = a * r;
  const float64 c = v_f32_mac_b(v_f32_mac_b(-q, b, a, 0), r, q, 0);
  const float64 f = v_f32_sel_grt_u32_b((uint64)b & 0x7fffffffu, 0x7f7fffffu, q, c);
  return v_f32_sel_grt_u32_b((uint64)q & 0x7fffffffu, 0x7f7fffffu, q, f);
}

static inline int64 oc_key(float64 x) {
  const int64 b = (int64)v_f32_sel_eq_f32_b(x, x, x, (float64)(uint64)0x7fffffffu);
  return v_i32_sel_less_i32_b(b, 0, (int64)((uint64)b ^ 0x7fffffffu), b);
}

// Six named score/key pairs keep dynamic vector indexing out of the loop.
#define OC_SIX(f) f(0) f(1) f(2) f(3) f(4) f(5)
#define OC_KEY(i) \
  const int5 at##i = {64*(i),0,0,0,0}; \
  int64 key##i = oc_key(s##i + (image ? v_f32_ld_tnsr_b(at##i, bias_vl) : v_f32_ld_tnsr_b(at##i, bias)));
#define OC_BEST(i) best = v_i32_max_b(best, key##i);
#define OC_ID(i) cand = v_i32_min_b(cand, v_i32_sel_eq_i32_b(key##i, best, lane + 64*(i), OC_NONE));
#define OC_TAKE(i) \
  picked = picked + v_f32_sel_eq_i32_b(lane + 64*(i), id, s##i, 0.0f); \
  key##i = v_i32_sel_eq_i32_b(lane + 64*(i), id, OC_OUT, key##i);

static inline void oc_pick(tensor logits, tensor bias, tensor bias_vl, tensor ids, tensor weights,
                           int image, int row, float inv_temp, float scale, int renorm) {
  const int64 lane = (int64)read_lane_id_4b_b();
  // One copy of the long softplus/sqrt sequence. After six shifts s0..s5
  // contain blocks 0..5 in order. No addressable vector array or scratch.
  float64 s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f, s5 = 0.0f;
  OC_LOOP for (int off = 0; off < OC_E; off += 64) {
    const int5 p = {off,row,0,0,0};
    const float64 x = v_f32_ld_tnsr_b(p, logits) * inv_temp;
    const float64 s = tpc_sqrt_f32_safe(tpc_softplus_f32_safe(x, 1.0f, 20.0f));
    s0 = s1; s1 = s2; s2 = s3; s3 = s4; s4 = s5;
    s5 = v_f32_sel_eq_f32_b(x, x, s, x);
  }
  OC_SIX(OC_KEY)
  int64 out = 0;
  float64 w = 0.0f, sum = 0.0f;
  OC_LOOP for (int k = 0; k < OC_K; ++k) {
    int64 best = OC_OUT;
    OC_SIX(OC_BEST)
    best = oc_max(best);
    int64 cand = OC_NONE;
    OC_SIX(OC_ID)
    const int64 id = oc_min(cand);
    float64 picked = 0.0f;
    OC_SIX(OC_TAKE)
    picked = oc_sum(picked);
    sum = sum + picked;
    out = v_i32_sel_eq_i32_b(lane, k, id, out);
    w = v_f32_sel_eq_i32_b(lane, k, picked, w);
  }
  if (renorm) w = oc_div(w, sum + 1e-20f);
  const int5 at = {0,row,0,0,0};
  v_i32_st_tnsr(at, ids, out, 0);
  v_f32_st_tnsr(at, weights, v_f32_sel_less_i32_b(lane, OC_K, w * scale, 0.0f), 0);
}
#endif

// Explicit scalar local storage. No TPC ever reads another TPC's local state.
static __local__ int oc_count[OC_L];
static __local__ int oc_cursor[OC_L];
static __local__ int oc_height[OC_L];
static __local__ int oc_owner[OC_R * OC_K];

static inline void oc_pack(tensor ids, tensor weights, tensor positions, tensor plan,
                           tensor bkt_tok, tensor route_w, tensor bkt_exp, tensor slot_row,
                           int rows, int eff_rows, int rank, int mask, int check_pos) {
  if (get_dim_size(plan, 0) < 400) return;
  const int cap = get_dim_size(bkt_tok, 0);
  const int pitch = get_dim_size(ids, 0);
  if (rows < 1 || rows > OC_R || eff_rows < 0 || eff_rows > rows || rank < 0 || rank > 3 ||
      (pitch != OC_K && pitch != 64) || get_dim_size(weights, 0) != (unsigned int)pitch ||
      get_dim_size(ids, 1) < (unsigned int)rows || get_dim_size(weights, 1) < (unsigned int)rows ||
      (check_pos && get_dim_size(positions, 0) < (unsigned int)eff_rows) ||
      get_dim_size(slot_row, 0) != OC_K || get_dim_size(slot_row, 1) < (unsigned int)rows ||
      cap < 1 || get_dim_size(route_w, 0) < (unsigned int)cap || get_dim_size(bkt_exp, 0) < (unsigned int)cap ||
      mask < 1 || mask > 127) {
    OC_PUT(0, 0); OC_PUT(1, 0); OC_PUT(2, 2); OC_PUT(3, 0x4f435231);
    cache_flush(0);
    return;
  }
  OC_LOOP for (int l = 0; l < OC_L; ++l) oc_count[l] = 0;
  int total = 0;
  OC_LOOP for (int r = 0; r < rows; ++r) {
    int live = r < eff_rows;
    if (live && check_pos) live = s_i32_ld_g(OC_ADDR(positions,r,0)) >= 0;
    OC_LOOP for (int k = 0; k < OC_K; ++k) {
      const int e = live ? s_i32_ld_g(OC_ADDR(ids,k,r)) : -1;
      int l = -1;
      if ((unsigned int)e < OC_E && (e & 3) == rank) {
        l = e >> 2;
        ++oc_count[l];
        ++total;
      }
      oc_owner[r * OC_K + k] = l;
    }
  }

  // One chunk per expert. Reject unsupported masks or duplicate-induced
  // counts above the largest enabled height before writing any payload.
  int status = 0;
  OC_LOOP for (int g = 0; g < 3; ++g) {
    unsigned int empty = 0;
    OC_LOOP for (int j = 0; j < 32; ++j) {
      const int l = 32 * g + j;
      const int n = oc_count[l];
      int h = 0;
      if (n == 0) empty |= 1u << j;
      else {
        int bit = 1;
        OC_LOOP while (bit <= 64 && ((bit << 2) < n || !(mask & bit))) bit <<= 1;
        if (bit > 64) status = 2;
        else h = bit << 2;
      }
      oc_height[l] = h;
      oc_cursor[l] = -1;
      OC_PUT(16 + l, n);
      OC_PUT(208 + l, h);
    }
    OC_PUT(8 + g, (int)empty);
  }
  int active = 0, required = 0;
  OC_LOOP for (int h = 256; h >= 4; h >>= 1) {
    if (!(mask & (h >> 2))) continue;
    OC_LOOP for (int l = 0; l < OC_L; ++l) {
      if (oc_height[l] != h) continue;
      oc_cursor[l] = required;
      OC_PUT(304 + active, l);
      ++active;
      required += h;
    }
  }
  OC_LOOP for (int i = active; i < OC_L; ++i) OC_PUT(304 + i, -1);
  if (!status && required > cap) status = 1;
  OC_LOOP for (int l = 0; l < OC_L; ++l) {
    const int base = oc_cursor[l];
    OC_PUT(112 + l, base);
    if (status || base < 0) continue;
    OC_LOOP for (int j = oc_count[l]; j < oc_height[l]; ++j) {
      s_i32_st_g(OC_ADDR(bkt_tok,base+j,0), -1);
      s_i32_st_g(OC_ADDR(route_w,base+j,0), 0);
      s_i32_st_g(OC_ADDR(bkt_exp,base+j,0), -1);
    }
  }
  OC_LOOP for (int r = 0; r < rows; ++r) {
    OC_LOOP for (int k = 0; k < OC_K; ++k) {
      const int l = oc_owner[r * OC_K + k];
      int dst = -1;
      if (!status && l >= 0) {
        dst = oc_cursor[l]++;
        const int bits = s_i32_ld_g(OC_ADDR(weights,k,r));
        s_i32_st_g(OC_ADDR(bkt_tok,dst,0), r);
        s_i32_st_g(OC_ADDR(route_w,dst,0), bits);
        s_i32_st_g(OC_ADDR(bkt_exp,dst,0), l);
      }
      s_i32_st_g(OC_ADDR(slot_row,k,r), dst);
    }
  }
  OC_PUT(0, status ? 0 : active); OC_PUT(1, status ? 0 : required);
  OC_PUT(2, status); OC_PUT(3, 0x4f435231);
  OC_PUT(4, total); OC_PUT(5, required); OC_PUT(6, rank); OC_PUT(7, eff_rows);
  OC_LOOP for (int i = 11; i < 16; ++i) OC_PUT(i, 0);
  cache_flush(0);
}

#ifndef OC_HOST_PACK
void main(tensor logits, tensor bias, tensor bias_vl, tensor is_image, tensor positions,
          tensor ids, tensor weights, tensor plan, tensor bkt_tok, tensor route_w,
          tensor bkt_exp, tensor slot_row, int mode, int rows, int eff_rows, int rank,
          int mask, int check_pos, float inv_temp, float scale, int use_vl, int renorm) {
  const int5 lo = get_index_space_offset();
  if (lo[1] || lo[2] || lo[3] || lo[4]) return;
  if (mode == 0) {
    if (rows < 1 || rows > OC_R || get_dim_size(logits, 0) != OC_E ||
        get_dim_size(logits, 1) < (unsigned int)rows || get_dim_size(bias, 0) < OC_E ||
        (use_vl && (get_dim_size(bias_vl, 0) < OC_E || get_dim_size(is_image, 0) < (unsigned int)rows)) ||
        get_dim_size(ids, 0) != 64 || get_dim_size(weights, 0) != 64 ||
        get_dim_size(ids, 1) < (unsigned int)rows || get_dim_size(weights, 1) < (unsigned int)rows) return;
    const int5 hi = lo + get_index_space_size();
    OC_LOOP for (int r = lo[0]; r < hi[0] && r < rows; ++r) {
      const int image = use_vl && s_i32_ld_g(OC_ADDR(is_image,r,0));
      oc_pick(logits, bias, bias_vl, ids, weights, image, r, inv_temp, scale, renorm);
    }
    cache_flush(0);
  } else if (mode == 1 && lo[0] == 0) {
    oc_pack(ids, weights, positions, plan, bkt_tok, route_w, bkt_exp, slot_row,
            rows, eff_rows, rank, mask, check_pos);
  }
}
#endif
