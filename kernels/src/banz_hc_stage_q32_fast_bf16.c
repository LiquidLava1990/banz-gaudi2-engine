// SPDX-License-Identifier: Apache-2.0
// The hc_stage_q32 kernel, the same arithmetic in the same order on every value, scheduled for a core that
// runs one row (direct decode: 6 rows on 6 TPCs). Drop-in: same tensors, SRFs and grid.
//  - The norm weight goes to VLM once per core, 8 loads at a time. The live kernel caches it only when a core has two
//    rows or more; with one row it loads it tile by tile, and each load waits on memory.
//  - The norm, per-32 act_quant and FP8 code loops run 4 tiles at a time, so independent tiles overlap. The live
//    loops run one tile at a time, and each tile is one chain of dependent ops.
//  - Variant HCQ_PREFETCH=1 (banz_hc_stage_q32_fast_pf_bf16) also prefetches the row coefficients and the
//    residual pass one tile pair ahead into the L0 data cache.
//  - Variant HCQ_STEER=1 (banz_hc_stage_steer_q32_bf16) steers a row's 4 streams between the residual update and the
//    ms, collapse and norm (core steering, BANZ_CORE_STEER; banz_steer_row.h): the bytes of the residual update alone,
//    the steer kernel over its rows and this kernel over the steered rows. A row whose gate is 0 keeps its bytes (one pass for both: the code stays under the 64 KiB load limit).
// Each tile's values come from the same ops on the same operands as in hcn_write_f8; the row amax is a max, and the
// residual update, ms and RMSNorm sums run the live code unchanged. So the outputs are the live kernel's, bit for bit.
// Tensors: 0 x_streams 1 h_sub 2 hc_post 3 hc_res 4 pre 5 norm_w 6 ms 7 out_norm 8 out_q32 9 out_f8 [H,R,2] 10 h_peers
//   HCQ_STEER: 11 steer_v BF16 [H], 12 steer_gate FP32 [R] (0 or not finite: the row is not steered)
// SRFs: flags, norm_eps, num_rows (as the live hc_stage_q32). Grid: token rows.
//   HCQ_STEER: 3 steer_flags (bit 0 add, else project out; bit 1 keep the norm), 4 steer_strength

#ifndef HCQ_STEER
#define HCQ_STEER        0   // 1: steer the 4 streams of a row whose gate is on, before ms, collapse and norm
#endif
#if HCQ_STEER
#define HCN_VLM_MAX_CHUNKS 40  // H up to 5120: the 4 streams of a row stay in VLM beside the norm's two rows
#endif
#define BANZ_HCF_NO_MAIN
#define BANZ_HCN_NO_MAIN
#define HCF_COLLAPSE_HALF(X0, X1, X2, X3, P0, P1, P2, P3) \
  ((((0.0f + (P0) * (X0)) + (P1) * (X1)) + (P2) * (X2)) + (P3) * (X3))
#include "banz_dsv4_dec_hc_fused_fp8.c"
#pragma clang fp contract(on)
#include "banz_dsv4_hc_norm_q32_bf16.c"

#define HCS_FLAG_OUT_Q32 (1 << 3)
#define HCQ_W_BATCH      8
#ifndef HCQ_GROUP
#define HCQ_GROUP        4   // tiles in flight in the norm loop (even); HCQ_GROUP / 2 FP8 pairs in the code loop
#endif
#ifndef HCQ_PREFETCH
#define HCQ_PREFETCH     0   // 1: L0 prefetch of the row coefficients and of the residual pass one tile pair ahead
#endif

typedef struct {
  int row;
  int do_q;
} hcq_row_t;

// hcn_write_f8's normalized BF16 value of tile ci.
static inline bfloat128 hcq_norm_bf16(const int ci, const float64 rstd) {
  const float128 y = convert_bfloat128_to_float128(g_hcn_y[ci], 0);
  const float128 w = convert_bfloat128_to_float128(g_hcn_w[ci], 0);
  float128 n;
  n.v1 = w.v1 * (y.v1 * rstd);
  n.v2 = w.v2 * (y.v2 * rstd);
  return convert_float128_to_bfloat128(n, SW_RHNE);
}

// hcn_write_f8's first loop for the `kn` tiles from ci: values of every tile first, then the stores (the q32 copy is
// a predicated store, so the group stays one basic block and its tiles overlap). Returns the running |qbs| max.
static inline bfloat128 hcq_norm_group(tensor out, tensor out_q, const hcq_row_t rw, const float64 rstd, const int ci,
                                       const int kn, bfloat128 vmax, uchar256 m4, uchar256 m2, uchar256 m1) {
  bfloat128 nb[HCQ_GROUP], qb[HCQ_GROUP];
  #pragma clang loop unroll(full)
  for (int k = 0; k < HCQ_GROUP; ++k) nb[k] = hcq_norm_bf16(ci + s_i32_min(k, kn - 1), rstd);
  #pragma clang loop unroll(full)
  for (int k = 0; k < HCQ_GROUP; ++k) qb[k] = hcn_q32_one(nb[k], m4, m2, m1);
  #pragma clang loop unroll(full)
  for (int k = 0; k < HCQ_GROUP; ++k) {
    const int5 at = {(ci + k) << 7, rw.row, 0, 0, 0};
    v_bf16_st_tnsr(at, out, nb[k], 0, k < kn, 0);
    v_bf16_st_tnsr(at, out_q, qb[k], 0, rw.do_q & (k < kn), 0);
    const bfloat128 qbs = hcn_sanitize_bf16(qb[k]);
    g_hcn_y[ci + s_i32_min(k, kn - 1)] = qbs;
    vmax = v_bf16_max_b(vmax, v_bf16_abs_b(qbs));
  }
  return vmax;
}

// hcn_write_f8's FP8 code store for the tile pairs from vi (`kn` tiles, even), 2 pairs at a time.
static inline void hcq_code_group(tensor out_f8, const int row, const int vi, const int kn, const float64 isc) {
  minifloat256 mf[HCQ_GROUP / 2];
  #pragma clang loop unroll(full)
  for (int k = 0; k < HCQ_GROUP / 2; ++k) {
    const int t = vi + s_i32_min(2 * k, kn - 2);
    const bfloat128 q0 = hcn_scale_clamp_rto_bf16(g_hcn_y[t], isc);
    const bfloat128 q1 = hcn_scale_clamp_rto_bf16(g_hcn_y[t + 1], isc);
    mf[k] = convert_bfloat256_to_minifloat256((bfloat256){q0, q1}, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
  }
  #pragma clang loop unroll(full)
  for (int k = 0; k < HCQ_GROUP / 2; ++k) {
    v_f8_st_tnsr((int5){(vi + 2 * k) << 7, row, 0, 0, 0}, out_f8, mf[k], 0, 2 * k < kn, 0);
  }
}

// hcn_write_f8 for hc_stage's flags (2 | 32, plus 4 for the q32 copy; H a multiple of 256).
static inline void hcq_write_f8(tensor out, tensor out_q, tensor out_f8, const hcq_row_t rw, const float64 rstd,
                                const int n_tiles, uchar256 m4, uchar256 m2, uchar256 m1) {
  bfloat128 vmax_bf = (bfloat128)(bf16)0.0f;
  #pragma clang loop unroll(disable)
  for (int ci = 0; ci < n_tiles; ci += HCQ_GROUP) {
    vmax_bf = hcq_norm_group(out, out_q, rw, rstd, ci, s_i32_min(HCQ_GROUP, n_tiles - ci), vmax_bf, m4, m2, m1);
  }

  const float128 vf  = v_convert_bf16_to_f32_all_b(vmax_bf);
  const float64 amax = hcn_sanitize_f32(hcn_all_max(v_f32_max_b(vf.v1, vf.v2), m4, m2, m1));
  const float64 sc   = v_f32_max_b(amax, 1.0e-30f) * (1.0f / 240.0f);
  const float64 isc  = tpc_rcp_nonneg_f32(sc);
  v_f8_st_tnsr_partial((int5){rw.row << 2, 0, 1, 0, 0}, out_f8, (minifloat256)sc, 3, 0, 0);

  #pragma clang loop unroll(disable)
  for (int vi = 0; vi < n_tiles; vi += HCQ_GROUP) {
    hcq_code_group(out_f8, rw.row, vi, s_i32_min(HCQ_GROUP, n_tiles - vi), isc);
  }
}
#pragma clang fp contract(off)

// The norm weight into g_hcn_w, HCQ_W_BATCH loads in flight before the first VLM store.
static inline void hcq_cache_weight(tensor norm_w, const int n_tiles) {
  int t = 0;
  #pragma clang loop unroll(disable)
  for (; t + HCQ_W_BATCH <= n_tiles; t += HCQ_W_BATCH) {
    bfloat128 w[HCQ_W_BATCH];
    #pragma clang loop unroll(full)
    for (int k = 0; k < HCQ_W_BATCH; ++k) w[k] = v_bf16_ld_tnsr_b((int5){(t + k) << 7, 0, 0, 0, 0}, norm_w);
    #pragma clang loop unroll(full)
    for (int k = 0; k < HCQ_W_BATCH; ++k) g_hcn_w[t + k] = w[k];
  }
  #pragma clang loop unroll(disable)
  for (; t < n_tiles; ++t) g_hcn_w[t] = v_bf16_ld_tnsr_b((int5){t << 7, 0, 0, 0, 0}, norm_w);
}

// L0 prefetch of the 4 streams and the sublayer row of the tile pair at `col` (no value changes).
#if HCQ_PREFETCH
static inline void hcq_prefetch_pair(tensor x_streams, tensor h_sub, const int col, const int r) {
  #pragma clang loop unroll(full)
  for (int k = 0; k < 2; ++k) {
    const int c = col + (k << 7);
    prefetch(gen_addr((int5){c, 0, r, 0, 0}, x_streams), 0);
    prefetch(gen_addr((int5){c, 1, r, 0, 0}, x_streams), 0);
    prefetch(gen_addr((int5){c, 2, r, 0, 0}, x_streams), 0);
    prefetch(gen_addr((int5){c, 3, r, 0, 0}, x_streams), 0);
    prefetch(gen_addr((int5){c, r, 0, 0, 0}, h_sub), 0);
  }
}

// L0 prefetch of the coefficient lines of row r (post [R,4], res [R,16], pre [R,4], row fastest).
static inline void hcq_prefetch_coeffs(tensor hc_post, tensor hc_res, tensor pre, const int r) {
  prefetch(gen_addr((int5){r, 0, 0, 0, 0}, hc_post), 0);
  prefetch(gen_addr((int5){r, 3, 0, 0, 0}, hc_post), 0);
  prefetch(gen_addr((int5){r, 0, 0, 0, 0}, hc_res), 0);
  prefetch(gen_addr((int5){r, 8, 0, 0, 0}, hc_res), 0);
  prefetch(gen_addr((int5){r, 15, 0, 0, 0}, hc_res), 0);
  prefetch(gen_addr((int5){r, 0, 0, 0, 0}, pre), 0);
  prefetch(gen_addr((int5){r, 3, 0, 0, 0}, pre), 0);
}
#endif

// The end of a row pass: the 4-stream mean square of row r (when do_ms), the RMSNorm sum of squares (returned).
static inline float64 hcq_end_row(tensor ms_out, const int r, const int do_ms, const float128 xsq, const float128 ss0,
                                  const float128 ss1, const float64 inv_4h, uchar256 m4, uchar256 m2, uchar256 m1) {
  if (do_ms) {
    const uint64 g    = read_lane_id_4b_b() & 7u;
    const uchar256 h4 = hcf_xor_mask(g, 4u);
    const uchar256 h2 = hcf_xor_mask(g, 2u);
    const uchar256 h1 = hcf_xor_mask(g, 1u);
    hcf_store_row_f32(ms_out, r, 0, hcf_reduce_sum(xsq.v1 + xsq.v2, h4, h2, h1) * inv_4h);
  }
  return hcn_all_add((ss0.v1 + ss0.v2) + (ss1.v1 + ss1.v2), m4, m2, m1);
}

#if !HCQ_STEER
// hc_stage_q32's row pass, unchanged: residual update and collapse of every tile pair, the 4-stream ms (stored when
// do_ms) and the RMSNorm sum of squares (returned), each in the live order.
static inline float64 hcq_update_row(tensor x_streams, tensor h_sub, tensor h_peers, tensor ms_out, const int r,
                                     const int n_tiles, const int flags, const float64 inv_4h,
                                     uchar256 m4, uchar256 m2, uchar256 m1) {
  const int bcast  = (flags & HCF_FLAG_POST_BCAST) ? 1 : 0;
  const int do_ms  = (flags & HCF_FLAG_SKIP_MS) ? 0 : 1;
  const int rx_3p  = (flags & HCF_FLAG_DIRECT_RX_3P) ? 1 : 0;
  const int l_rank = (flags & HCF_FLAG_LOCAL_RANK_MASK) >> HCF_FLAG_LOCAL_RANK_SHIFT;
  const float64 zf = (float64)0.0f;
  float128 xsq = {zf, zf}, ss0 = {zf, zf}, ss1 = {zf, zf};
  #pragma clang loop unroll(disable)
  for (int t = 0; t < n_tiles; t += 2) {
#if HCQ_PREFETCH
    hcq_prefetch_pair(x_streams, h_sub, s_i32_min(t + 2, n_tiles - 2) << 7, r);
#endif
    const hcf_tile_res_t a = hcf_update_tile128(x_streams, h_sub, h_peers, t << 7, r, bcast, 0, rx_3p,
                                                l_rank, do_ms, 1, xsq);
    const hcf_tile_res_t b = hcf_update_tile128(x_streams, h_sub, h_peers, (t + 1) << 7, r, bcast, 0, rx_3p,
                                                l_rank, do_ms, 1, a.xsq);
    xsq            = b.xsq;
    g_hcn_y[t]     = a.collapsed;
    g_hcn_y[t + 1] = b.collapsed;
    ss0            = hcn_sq_acc(a.collapsed, ss0);
    ss1            = hcn_sq_acc(b.collapsed, ss1);
  }
  return hcq_end_row(ms_out, r, do_ms, xsq, ss0, ss1, inv_4h, m4, m2, m1);
}

#else
#include "banz_steer_row.h"
static __local__ bfloat128 g_hcq_x[4][HCN_VLM_MAX_CHUNKS];

typedef struct {
  float eff;  // gate * strength; 0: not steered
  int   add;
  int   keep_norm;
} hcq_steer_t;

typedef struct {
  float64 delta[4], scale[4];
} hcq_steer_row_t;

// Each stream's step along the direction (g_hcn_y holds it) and norm factor, from g_hcq_x: the steer kernel's sums.
static inline hcq_steer_row_t hcq_steer_sums(const hcq_steer_t st, const int n_tiles) {
  const float64 zf = (float64)0.0f;
  float128 dv[4] = {{zf, zf}, {zf, zf}, {zf, zf}, {zf, zf}};
  float128 nh[4] = {{zf, zf}, {zf, zf}, {zf, zf}, {zf, zf}};
  float128 nv    = {zf, zf};
  #pragma clang loop unroll(disable)
  for (int t = 0; t < n_tiles; ++t) {
    float128 v = convert_bfloat128_to_float128(g_hcn_y[t], SW_LINEAR);
    v.v1  = st_san(v.v1);
    v.v2  = st_san(v.v2);
    nv.v1 = v_f32_mac_b(v.v1, v.v1, nv.v1, 0);
    nv.v2 = v_f32_mac_b(v.v2, v.v2, nv.v2, 0);
    #pragma clang loop unroll(full)
    for (int s = 0; s < 4; ++s) {
      float128 h = convert_bfloat128_to_float128(g_hcq_x[s][t], SW_LINEAR);
      h.v1     = st_san(h.v1);
      h.v2     = st_san(h.v2);
      dv[s].v1 = v_f32_mac_b(h.v1, v.v1, dv[s].v1, 0);
      dv[s].v2 = v_f32_mac_b(h.v2, v.v2, dv[s].v2, 0);
      nh[s].v1 = v_f32_mac_b(h.v1, h.v1, nh[s].v1, 0);
      nh[s].v2 = v_f32_mac_b(h.v2, h.v2, nh[s].v2, 0);
    }
  }
  const uint64 lid   = read_lane_id_4b_b();
  const uint64 grp   = (lid & 8u) << 2u;
  const uchar256 l4  = (uchar256)((0x80u | grp | ((lid & 7u) ^ 4u)) * 0x01010101u);
  const uchar256 l2  = (uchar256)((0x80u | grp | ((lid & 7u) ^ 2u)) * 0x01010101u);
  const uchar256 l1  = (uchar256)((0x80u | grp | ((lid & 7u) ^ 1u)) * 0x01010101u);
  const float64 eff  = (float64)st.eff;
  const float64 nv_s = st_red_add(nv.v1 + nv.v2, l4, l2, l1);
  hcq_steer_row_t out;
  #pragma clang loop unroll(full)
  for (int s = 0; s < 4; ++s) {
    const float64 dot  = st_red_add(dv[s].v1 + dv[s].v2, l4, l2, l1);
    const float64 nh_s = st_red_add(nh[s].v1 + nh[s].v2, l4, l2, l1);
    out.delta[s] = st.add ? eff : (-eff * dot);
    out.scale[s] = st.keep_norm ? st_norm_scale(eff, out.delta[s], dot, nh_s, nv_s) : (float64)1.0f;
  }
  return out;
}

// hcq_update_row with the steering between the residual update and everything that reads the updated rows.
static inline float64 hcq_steer_row(tensor x_streams, tensor h_sub, tensor h_peers, tensor steer_v, tensor ms_out,
                                    const hcq_steer_t st, const int r, const int n_tiles, const int flags,
                                    const float64 inv_4h, uchar256 m4, uchar256 m2, uchar256 m1) {
  const int bcast  = (flags & HCF_FLAG_POST_BCAST) ? 1 : 0;
  const int do_ms  = (flags & HCF_FLAG_SKIP_MS) ? 0 : 1;
  const int rx_3p  = (flags & HCF_FLAG_DIRECT_RX_3P) ? 1 : 0;
  const int l_rank = (flags & HCF_FLAG_LOCAL_RANK_MASK) >> HCF_FLAG_LOCAL_RANK_SHIFT;
  #pragma clang loop unroll(disable)
  for (int t = 0; t < n_tiles; ++t) {
#if HCQ_PREFETCH
    if ((t & 1) == 0) hcq_prefetch_pair(x_streams, h_sub, s_i32_min(t + 2, n_tiles - 2) << 7, r);
#endif
    const hcf_streams_t x = hcf_mix_tile128(x_streams, h_sub, h_peers, t << 7, r, bcast, 0, rx_3p, l_rank);
    g_hcq_x[0][t] = x.s0;
    g_hcq_x[1][t] = x.s1;
    g_hcq_x[2][t] = x.s2;
    g_hcq_x[3][t] = x.s3;
    g_hcn_y[t]    = v_bf16_ld_tnsr_b((int5){t << 7, 0, 0, 0, 0}, steer_v);
  }
  const hcq_steer_row_t k  = hcq_steer_sums(st, n_tiles);
  const float64         ef = (float64)st.eff;
  const float64         zf = (float64)0.0f;
  float128 xsq = {zf, zf}, ss[2] = {{zf, zf}, {zf, zf}};
  #pragma clang loop unroll(disable)
  for (int t = 0; t < n_tiles; t += 2) {
    #pragma clang loop unroll(full)
    for (int i = 0; i < 2; ++i) {
      const bfloat128 v = g_hcn_y[t + i];
      const hcf_streams_t x = {st_apply_tile(g_hcq_x[0][t + i], v, ef, k.delta[0], k.scale[0]),
                               st_apply_tile(g_hcq_x[1][t + i], v, ef, k.delta[1], k.scale[1]),
                               st_apply_tile(g_hcq_x[2][t + i], v, ef, k.delta[2], k.scale[2]),
                               st_apply_tile(g_hcq_x[3][t + i], v, ef, k.delta[3], k.scale[3])};
      const hcf_tile_res_t a = hcf_finish_tile128(x_streams, x, (t + i) << 7, r, do_ms, 1, xsq);
      xsq            = a.xsq;
      g_hcn_y[t + i] = a.collapsed;
      ss[i]          = hcn_sq_acc(a.collapsed, ss[i]);
    }
  }
  return hcq_end_row(ms_out, r, do_ms, xsq, ss[0], ss[1], inv_4h, m4, m2, m1);
}

// gate * strength of row r; 0: its values pass through unchanged (the steer kernel's rule: a factor or the product 0 or not finite).
static inline float hcq_row_strength(tensor steer_gate, const int r, const float strength) {
  const float g = s_f32_ld_g(gen_addr((int5){r, 0, 0, 0, 0}, steer_gate));
  const float e = g * strength;
  return st_is_finite_f32(e) ? e : 0.0f;
}
#endif  // HCQ_STEER

void main(tensor x_streams, tensor h_sub, tensor hc_post, tensor hc_res, tensor pre, tensor norm_w,
          tensor ms_out, tensor out_norm, tensor out_q32, tensor out_f8, tensor h_peers,
#if HCQ_STEER
          tensor steer_v, tensor steer_gate,
#endif
          int flags, float norm_eps, int num_rows
#if HCQ_STEER
          , int steer_flags, float steer_strength
#endif
) {
  const int H     = (int)get_dim_size(x_streams, 0);
  const int R_cap = (int)get_dim_size(x_streams, 2);
  if (H <= 0 || (H & 255) != 0 || H > HCN_VLM_MAX_CHUNKS * 128) return;
  const int5 beg  = get_index_space_offset();
  const int5 end  = beg + get_index_space_size();
  const int R     = (num_rows > 0) ? s_i32_min(num_rows, R_cap) : R_cap;
  const int r_beg = s_i32_max(beg[0], 0);
  const int r_end = s_i32_min(end[0], R);
  if (r_beg >= r_end || (r_end << 2) > H) return;
  if ((flags & HCF_FLAG_DIRECT_RX_3P) && (int)get_dim_size(h_peers, 2) < 3) return;
#if HCQ_STEER
  if ((int)get_dim_size(steer_v, 0) < H || (int)get_dim_size(steer_gate, 0) < R) return;
#endif

  const int bcast   = (flags & HCF_FLAG_POST_BCAST) ? 1 : 0;
  const int do_q    = (flags & HCS_FLAG_OUT_Q32) ? 1 : 0;
  const int n_tiles = H >> 7;
#if HCQ_PREFETCH
  hcq_prefetch_coeffs(hc_post, hc_res, pre, r_beg);
  hcq_prefetch_pair(x_streams, h_sub, 0, r_beg);
#endif
  hcq_cache_weight(norm_w, n_tiles);
  const uchar256 m4    = dsv4_xor_mask(4u);
  const uchar256 m2    = dsv4_xor_mask(2u);
  const uchar256 m1    = dsv4_xor_mask(1u);
  const float64 d_vec  = (float)H;
  const float64 inv_d  = tpc_rcp_nonneg_f32(d_vec);
  const float64 inv_4h = inv_d * (float64)0.25f;

  #pragma clang loop unroll(disable)
  for (int r = r_beg; r < r_end; ++r) {
    hcf_load_row_coeffs(hc_post, hc_res, pre, r, 1, 1, bcast, 0);
#if HCQ_STEER
    const hcq_steer_t st = {hcq_row_strength(steer_gate, r, steer_strength), steer_flags & ST_FLAG_OP_ADD,
                            steer_flags & ST_FLAG_PRESERVE_NORM};
    const float64 sumsq  = hcq_steer_row(x_streams, h_sub, h_peers, steer_v, ms_out, st, r, n_tiles, flags, inv_4h,
                                         m4, m2, m1);
#else
    const float64 sumsq = hcq_update_row(x_streams, h_sub, h_peers, ms_out, r, n_tiles, flags, inv_4h, m4, m2, m1);
#endif
    const float64 rstd  = hcn_rstd(sumsq, d_vec, inv_d, norm_eps);
    const hcq_row_t rw = {r, do_q};
    hcq_write_f8(out_norm, out_q32, out_f8, rw, rstd, n_tiles, m4, m2, m1);
  }
}
