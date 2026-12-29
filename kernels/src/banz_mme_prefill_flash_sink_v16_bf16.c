// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Clean-Room Gaudi 2 TPC-C Mode-3 FlashAttention Merge & Finalize Kernel
// with DeepSeek V4.1 1214 Attention Sink, vector general path
// (`kernels/src/banz_mme_prefill_flash_sink_v16_bf16.c`).
//
// Same bytes as `banz_mme_prefill_flash_sink_bf16.c`, which it replaces by file swap. The only change: a D=512 group
// of 16 rows that the fast paths refuse (an empty row, a NaN, or rows with and without an old output, which happens
// whenever a group spans two query tokens) no longer runs `pf_merge_general_one` row by row with scalar reads and
// scalar exp2 / reciprocal. Its per-row numbers come from the vectors the group prep already loaded, the scalar steps
// run in all 16 lanes at once (one rounded step per statement, as the scalar code compiles: no fused forms), and
// every row writes through one straight 8-vector body. Same routing of rows as the live kernel.
//
// 100% ABI-identical drop-in replacement for `banz_mme_prefill_flash_bf16.c` Mode 3 (`merge_finalize`):
//   - Same 8 tensors (t0..t7) and 13 scalars; any `mode != 3` writes nothing and returns early.
//   - With `PF_FLAG_SINK` (1 << 16) and `PF_FLAG_FINALIZE`, t6 holds FP32 `[H_q]` sink logits and
//     finalize adds `exp(attn_sink[h] - m)` to `l` before normalize; without `PF_FLAG_SINK` output
//     matches base Mode 3 bit-for-bit.
//   - Turbocharged for D=512 (8 x float64):
//       * 16-row VPU-vectorized online-merge / sink / finalize prep (`pf_vexp2_deg5` + lockstep
//         `pf_vexp2_deg5_pair` for simultaneous merge+sink exp2 + `pf_vrcp`) packs up to 16 rows
//         into `g16 = lid & 15` lanes (G0 = rows 0..7, G1 = rows 8..15), halves exp2/rcp overhead,
//         replaces 2 KiB `g_bcast8` VLM table with register-incremented `bm` (`0 B` VLM!), and
//         collapses per-row NaN checks into a single running `max_abs_bits` check.
//       * Unpredicated direct 8-vector software-pipelined D=512 merge & finalize (overlaps half-1
//         SRAM loads + m4..m7 multiplies with half-0 MAC + BF16 pack + store, zero VRF spills).
//       * Compact bit-exact general path handles D=256 (incl. SWZ), NaN, lt <= 0, and mixed rows.
//
// Compile:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror \
//     -c banz_mme_prefill_flash_sink_bf16.c -o banz_mme_prefill_flash_sink_bf16.o

#define PF_FLAG_SWZ         (1 << 1)
#define PF_FLAG_HEAD_MAJOR  (1 << 2)
#define PF_FLAG_RESET_ACC   (1 << 10)
#define PF_FLAG_FINALIZE    (1 << 11)
#define PF_FLAG_WRITE_ML    (1 << 12)
#define PF_FLAG_SINK        (1 << 16)

#define PF_LOG2E_F32        1.4426950408889634f
#define PF_LN2_F32          0.6931471805599453f
#define PF_NEG_INF_F32      (-1.0e30f)
#define PF_EXP2_MIN_F32     (-125.0f)

#define PF_E2_C1            6.9314718056e-01f
#define PF_E2_C2            2.4022349038e-01f
#define PF_E2_C3            5.5503810138e-02f
#define PF_E2_C4            9.6663685154e-03f
#define PF_E2_C5            1.3381302537e-03f

#define PF_DIM(T, D)        ((int)get_dim_size((T), (D)))
#define PF_INL              static inline __attribute__((always_inline))
#define PF_REF(x)           ((__local__ __typeof__(x) *)&(x))

#define PF_SW_G0_TO_G1 \
  (SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)
#define PF_SW_G1_TO_G0 \
  (SW_GROUP0_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)

// Tiny SLM staging for 16-row VPU-vectorized prep (128 B SLM, 0 B VLM!).
static __local__ int g_q16[16];
static __local__ int g_h16[16];

typedef struct {
  tensor t0, t1, t2, t3, t4, t5, t6, t7;
} PfTensors;

typedef struct {
  int flags, q_start, t_q, kv_h, head_maj, qpk, r_beg, r_en, ql_init, qrem_init;
  int rst_acc, fin_bf, use_sink, unswz, wr_ml, eff_tq, d_head, n_tiles;
} PfMergeCfg;

PF_INL unsigned int pf_abs_bits(float x) {
  union { float f; unsigned int u; } u;
  u.f = x;
  return u.u & 0x7FFFFFFFu;
}

PF_INL int pf_div(int x, int d, int p2, int sh) {
  if (p2 != 0) return x >> sh;
  int q = 0;
  #pragma clang loop unroll(disable)
  while (x >= d) { x -= d; ++q; }
  return q;
}

PF_INL float pf_srcp(float x) {
  if (x != x) return x;
  if (!(x > 0.0f)) return 0.0f;
  union { float f; int i; unsigned int u; } u;
  u.f = x;
  if (u.u >= 0x7f800000u) return 0.0f;
  u.i = 0x7EF127EA - u.i;
  float y = u.f;
  #pragma clang loop unroll(disable)
  for (int i = 0; i < 3; ++i) y = y + y * (1.0f - x * y);
  return y;
}

PF_INL float pf_sexp2_gen(float x, int clamp_neg) {
  if (x != x) return x;
  if (x < PF_EXP2_MIN_F32) return 0.0f;
  union { float f; unsigned int u; } u;
  if (clamp_neg) {
    if (x >= 0.0f) return 1.0f;
  } else if (x >= 128.0f) {
    u.u = 0x7F800000u;
    return u.f;
  }
  const int ni = s_convert_f32_to_i32(x, SW_RHNE);
  const float f = x - s_convert_i32_to_f32(ni, SW_RHNE);
  float p = PF_E2_C5 * f + PF_E2_C4;
  p = p * f + PF_E2_C3;
  p = p * f + PF_E2_C2;
  p = p * f + PF_E2_C1;
  p = p * f + 1.0f;
  u.f = p;
  u.u += ((unsigned int)ni << 23u);
  return u.f;
}

// Pure-VPU Deg-5 `2^x` across all 64 lanes (0 SFU LUTs, <= 1 ULP vs scalar `pf_sexp2_gen`).
PF_INL float64 pf_vexp2_deg5(float64 x, int clamp_neg) {
  const float lim_hi   = clamp_neg ? 0.0f : 128.0f;
  const float64 zf     = (float64)0.0f;
  const float64 hi_v   = clamp_neg ? (float64)1.0f : (float64)(uint64)0x7F800000u;
  const float64 c_hi   = v_f32_sel_geq_f32_b(x, lim_hi, zf, x);
  const float64 c      = v_f32_sel_less_f32_b(x, PF_EXP2_MIN_F32, zf, c_hi);
  const int64 n        = v_convert_f32_to_i32_b(c, SW_RHNE);
  const float64 f      = c - v_convert_i32_to_f32_b(n, SW_RHNE);
  float64 p            = v_f32_mac_b(f, PF_E2_C5, (float64)PF_E2_C4, 0);
  p                    = v_f32_mac_b(p, f, (float64)PF_E2_C3, 0);
  p                    = v_f32_mac_b(p, f, (float64)PF_E2_C2, 0);
  p                    = v_f32_mac_b(p, f, (float64)PF_E2_C1, 0);
  p                    = v_f32_mac_b(p, f, (float64)1.0f, 0);
  const float64 r      = (float64)v_u32_add_b((uint64)p, (uint64)v_i32_shl_b(n, 23));
  const float64 r_hi   = v_f32_sel_geq_f32_b(x, lim_hi, hi_v, r);
  return v_f32_sel_less_f32_b(x, PF_EXP2_MIN_F32, zf, r_hi);
}

// Lockstep 2-way Deg-5 `2^x` (`xa` clamped to `<= 0` for online merge; `xb` unclamped for sink),
// hiding the 5-cycle FMA/convert/sel latency of each lane inside the other (~1.8x faster than serial).
PF_INL float128 pf_vexp2_deg5_pair(float64 xa, float64 xb) {
  const float64 zf     = (float64)0.0f;
  const float64 one_v  = (float64)1.0f;
  const float64 inf_v  = (float64)(uint64)0x7F800000u;
  const float64 ca_hi  = v_f32_sel_geq_f32_b(xa, 0.0f, zf, xa);
  const float64 cb_hi  = v_f32_sel_geq_f32_b(xb, 128.0f, zf, xb);
  const float64 ca     = v_f32_sel_less_f32_b(xa, PF_EXP2_MIN_F32, zf, ca_hi);
  const float64 cb     = v_f32_sel_less_f32_b(xb, PF_EXP2_MIN_F32, zf, cb_hi);
  const int64   na     = v_convert_f32_to_i32_b(ca, SW_RHNE);
  const int64   nb     = v_convert_f32_to_i32_b(cb, SW_RHNE);
  const float64 fa     = ca - v_convert_i32_to_f32_b(na, SW_RHNE);
  const float64 fb     = cb - v_convert_i32_to_f32_b(nb, SW_RHNE);
  const uint64  sa     = (uint64)v_i32_shl_b(na, 23);
  const uint64  sb     = (uint64)v_i32_shl_b(nb, 23);
  float64 pa           = v_f32_mac_b(fa, PF_E2_C5, (float64)PF_E2_C4, 0);
  float64 pb           = v_f32_mac_b(fb, PF_E2_C5, (float64)PF_E2_C4, 0);
  pa                   = v_f32_mac_b(pa, fa, (float64)PF_E2_C3, 0);
  pb                   = v_f32_mac_b(pb, fb, (float64)PF_E2_C3, 0);
  pa                   = v_f32_mac_b(pa, fa, (float64)PF_E2_C2, 0);
  pb                   = v_f32_mac_b(pb, fb, (float64)PF_E2_C2, 0);
  pa                   = v_f32_mac_b(pa, fa, (float64)PF_E2_C1, 0);
  pb                   = v_f32_mac_b(pb, fb, (float64)PF_E2_C1, 0);
  pa                   = v_f32_mac_b(pa, fa, one_v, 0);
  pb                   = v_f32_mac_b(pb, fb, one_v, 0);
  const float64 ra     = (float64)v_u32_add_b((uint64)pa, sa);
  const float64 rb     = (float64)v_u32_add_b((uint64)pb, sb);
  const float64 ra_hi  = v_f32_sel_geq_f32_b(xa, 0.0f, one_v, ra);
  const float64 rb_hi  = v_f32_sel_geq_f32_b(xb, 128.0f, inf_v, rb);
  const float64 oa     = v_f32_sel_less_f32_b(xa, PF_EXP2_MIN_F32, zf, ra_hi);
  const float64 ob     = v_f32_sel_less_f32_b(xb, PF_EXP2_MIN_F32, zf, rb_hi);
  return (float128){oa, ob};
}

// Pure-VPU branchless 3-step Newton reciprocal across all 64 lanes (0 SFU LUTs, <= 1 ULP).
PF_INL float64 pf_vrcp(float64 x) {
  const uint64 xb  = (uint64)x;
  const uint64 ok1 = v_u32_sel_less_u32_b(xb, 0x7F800000u, 1u, 0u);
  const uint64 ok  = v_u32_sel_grt_f32_b(x, 0.0f, ok1, 0u);
  const float64 s  = v_f32_sel_eq_u32_b(ok, 1u, x, (float64)1.0f);
  float64 y        = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)s);
  y                = v_f32_mac_b(y, (float64)1.0f - s * y, y, 0);
  y                = v_f32_mac_b(y, (float64)1.0f - s * y, y, 0);
  y                = v_f32_mac_b(y, (float64)1.0f - s * y, y, 0);
  return v_f32_sel_eq_u32_b(ok, 1u, y, (float64)0.0f);
}

// Fail-closed Mode 3 shape and parameter checks (matches base `pf_merge_cfg`).
PF_INL int pf_merge_cfg_init(const __local__ PfTensors *ten, int flags, int q_per_kv, int q_start,
                             int t_q, int kv_h, __local__ PfMergeCfg *mc) {
  const tensor t0 = ten->t0, t1 = ten->t1, t2 = ten->t2, t3 = ten->t3, t4 = ten->t4, t5 = ten->t5;
  const int5 begin = get_index_space_offset();
  const int5 end   = begin + get_index_space_size();
  const int head_maj = (flags & PF_FLAG_HEAD_MAJOR) ? 1 : 0;
  const int qpk      = (q_per_kv > 0) ? q_per_kv : 1;
  const int qpk_p2   = ((qpk & (qpk - 1)) == 0) ? 1 : 0;
  const int qpk_sh   = qpk_p2 ? (int)s_u32_find_first((unsigned int)qpk, SW_FIND_ONE | SW_LSB) : 0;
  const int r_beg    = s_i32_max(begin[0], 0);
  const int ql_init  = pf_div(r_beg, qpk, qpk_p2, qpk_sh);

  const int d_head   = PF_DIM(t0, 0);
  const int m_rows   = PF_DIM(t0, 1);
  const int rst_acc  = (flags & PF_FLAG_RESET_ACC) ? 1 : 0;
  const int fin_bf   = (flags & PF_FLAG_FINALIZE) ? 1 : 0;
  const int wr_ml    = (fin_bf && (flags & PF_FLAG_WRITE_ML)) ? 1 : 0;
  const int use_sink = (fin_bf && (flags & PF_FLAG_SINK)) ? 1 : 0;

  int bad3 = (int)(d_head != 256 && d_head != 512) + (int)(m_rows <= 0) +
             (int)(PF_DIM(t1, 0) < 4) + (int)(PF_DIM(t1, 1) < m_rows);
  if (!(rst_acc && fin_bf)) {
    bad3 += (int)(PF_DIM(t2, 0) < d_head) + (int)(PF_DIM(t2, 1) < m_rows) +
            (int)(PF_DIM(t3, 0) < 2) + (int)(PF_DIM(t3, 1) < m_rows);
  }
  const int hq_dim = fin_bf ? (head_maj ? PF_DIM(t4, 2) : PF_DIM(t4, 1)) : 0;
  const int tq_dim = fin_bf ? (head_maj ? PF_DIM(t4, 1) : PF_DIM(t4, 2)) : 0;
  if (fin_bf) bad3 += (int)(PF_DIM(t4, 0) < d_head) + (int)(kv_h < 0) + (int)((kv_h + 1) * qpk > hq_dim);
  if (wr_ml) {
    const int m_d1 = PF_DIM(t5, 1), m_d2 = PF_DIM(t5, 2);
    bad3 += (int)(PF_DIM(t5, 0) < 2) + (head_maj ? ((int)(m_d1 < tq_dim) + (int)(m_d2 < hq_dim))
                                                 : ((int)(m_d1 < hq_dim) + (int)(m_d2 < tq_dim)));
  }
  if (use_sink) bad3 += (int)(PF_DIM(ten->t6, 0) < hq_dim);

  mc->flags     = flags;
  mc->q_start   = q_start;
  mc->t_q       = t_q;
  mc->kv_h      = kv_h;
  mc->head_maj  = head_maj;
  mc->qpk       = qpk;
  mc->r_beg     = r_beg;
  mc->r_en      = s_i32_min(end[0], m_rows);
  mc->ql_init   = ql_init;
  mc->qrem_init = r_beg - ql_init * qpk;
  mc->rst_acc   = rst_acc;
  mc->fin_bf    = fin_bf;
  mc->use_sink  = use_sink;
  mc->unswz     = (fin_bf && d_head == 256 && (flags & PF_FLAG_SWZ)) ? 1 : 0;
  mc->wr_ml     = wr_ml;
  mc->eff_tq    = fin_bf ? s_i32_min(t_q, tq_dim) : t_q;
  mc->d_head    = d_head;
  mc->n_tiles   = d_head >> 8;
  return bad3;
}

// Unpredicated direct 8-vector SW-pipelined D=512 steady-state accumulate (`lo > 0, lt > 0, !fin_bf`).
PF_INL void pf_merge_steady_d512(const __local__ PfTensors *ten, uint64 lid,
                                 int r, float64 vao, float64 van, float64 vmn, float64 vln) {
  const tensor t0 = ten->t0, t2 = ten->t2;
  int5 cl = {0, r, 0, 0, 0}, cs = {0, r, 0, 0, 0};
  const float64 a0 = v_f32_ld_tnsr_b(cl, t2); const float64 b0 = v_f32_ld_tnsr_b(cl, t0); cl[0] += 64;
  const float64 a1 = v_f32_ld_tnsr_b(cl, t2); const float64 b1 = v_f32_ld_tnsr_b(cl, t0); cl[0] += 64;
  const float64 a2 = v_f32_ld_tnsr_b(cl, t2); const float64 b2 = v_f32_ld_tnsr_b(cl, t0); cl[0] += 64;
  const float64 a3 = v_f32_ld_tnsr_b(cl, t2); const float64 b3 = v_f32_ld_tnsr_b(cl, t0); cl[0] += 64;
  const float64 m0 = a0 * vao; const float64 a4 = v_f32_ld_tnsr_b(cl, t2);
  const float64 m1 = a1 * vao; const float64 b4 = v_f32_ld_tnsr_b(cl, t0); cl[0] += 64;
  const float64 m2 = a2 * vao; const float64 a5 = v_f32_ld_tnsr_b(cl, t2);
  const float64 m3 = a3 * vao; const float64 b5 = v_f32_ld_tnsr_b(cl, t0); cl[0] += 64;
  const float64 q0 = v_f32_mac_b(b0, van, m0, 0); const float64 a6 = v_f32_ld_tnsr_b(cl, t2);
  const float64 q1 = v_f32_mac_b(b1, van, m1, 0); const float64 b6 = v_f32_ld_tnsr_b(cl, t0); cl[0] += 64;
  const float64 q2 = v_f32_mac_b(b2, van, m2, 0); const float64 a7 = v_f32_ld_tnsr_b(cl, t2);
  const float64 q3 = v_f32_mac_b(b3, van, m3, 0); const float64 b7 = v_f32_ld_tnsr_b(cl, t0);
  v_f32_st_tnsr(cs, t2, q0); cs[0] += 64;
  v_f32_st_tnsr(cs, t2, q1); cs[0] += 64;
  v_f32_st_tnsr(cs, t2, q2); cs[0] += 64;
  v_f32_st_tnsr(cs, t2, q3); cs[0] += 64;
  const float64 m4 = a4 * vao;
  const float64 m5 = a5 * vao;
  const float64 m6 = a6 * vao;
  const float64 m7 = a7 * vao;
  v_f32_st_tnsr(cs, t2, v_f32_mac_b(b4, van, m4, 0)); cs[0] += 64;
  v_f32_st_tnsr(cs, t2, v_f32_mac_b(b5, van, m5, 0)); cs[0] += 64;
  v_f32_st_tnsr(cs, t2, v_f32_mac_b(b6, van, m6, 0)); cs[0] += 64;
  v_f32_st_tnsr(cs, t2, v_f32_mac_b(b7, van, m7, 0));
  v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, ten->t3,
                        v_f32_sel_eq_u32_b(lid, 0u, vmn, vln), 1, 0, 0);
}

// Unpredicated direct 8-vector SW-pipelined D=512 first-tile reset accumulate (`lo == 0, lt > 0, !fin_bf`).
PF_INL void pf_merge_rst_d512(const __local__ PfTensors *ten, uint64 lid,
                              int r, float64 van, float64 vmn, float64 vln) {
  const tensor t0 = ten->t0, t2 = ten->t2;
  int5 cl = {0, r, 0, 0, 0}, cs = {0, r, 0, 0, 0};
  const float64 b0 = v_f32_ld_tnsr_b(cl, t0); cl[0] += 64;
  const float64 b1 = v_f32_ld_tnsr_b(cl, t0); cl[0] += 64;
  const float64 b2 = v_f32_ld_tnsr_b(cl, t0); cl[0] += 64;
  const float64 b3 = v_f32_ld_tnsr_b(cl, t0); cl[0] += 64;
  const float64 q0 = van * b0; const float64 b4 = v_f32_ld_tnsr_b(cl, t0); cl[0] += 64;
  const float64 q1 = van * b1; const float64 b5 = v_f32_ld_tnsr_b(cl, t0); cl[0] += 64;
  const float64 q2 = van * b2; const float64 b6 = v_f32_ld_tnsr_b(cl, t0); cl[0] += 64;
  const float64 q3 = van * b3; const float64 b7 = v_f32_ld_tnsr_b(cl, t0);
  v_f32_st_tnsr(cs, t2, q0); cs[0] += 64;
  v_f32_st_tnsr(cs, t2, q1); cs[0] += 64;
  v_f32_st_tnsr(cs, t2, q2); cs[0] += 64;
  v_f32_st_tnsr(cs, t2, q3); cs[0] += 64;
  v_f32_st_tnsr(cs, t2, van * b4); cs[0] += 64;
  v_f32_st_tnsr(cs, t2, van * b5); cs[0] += 64;
  v_f32_st_tnsr(cs, t2, van * b6); cs[0] += 64;
  v_f32_st_tnsr(cs, t2, van * b7);
  v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, ten->t3,
                        v_f32_sel_eq_u32_b(lid, 0u, vmn, vln), 1, 0, 0);
}

// Unpredicated direct 8-vector SW-pipelined D=512 finalize with running acc (`fin_bf && lo > 0 && lt > 0`).
PF_INL void pf_merge_fin_acc_d512(const __local__ PfTensors *ten, const __local__ PfMergeCfg *mc,
                                  uint64 lid, int r, int q_tok, int h,
                                  float64 vao, float64 van, float64 vmn, float64 vln) {
  const tensor t0 = ten->t0, t2 = ten->t2, t4 = ten->t4;
  const int c1 = mc->head_maj ? q_tok : h;
  const int c2 = mc->head_maj ? h : q_tok;
  int5 cl = {0, r, 0, 0, 0};
  int5 co = {0, c1, c2, 0, 0};

  const float64 a0 = v_f32_ld_tnsr_b(cl, t2); const float64 b0 = v_f32_ld_tnsr_b(cl, t0); cl[0] += 64;
  const float64 a1 = v_f32_ld_tnsr_b(cl, t2); const float64 b1 = v_f32_ld_tnsr_b(cl, t0); cl[0] += 64;
  const float64 a2 = v_f32_ld_tnsr_b(cl, t2); const float64 b2 = v_f32_ld_tnsr_b(cl, t0); cl[0] += 64;
  const float64 a3 = v_f32_ld_tnsr_b(cl, t2); const float64 b3 = v_f32_ld_tnsr_b(cl, t0); cl[0] += 64;
  const float64 m0 = a0 * vao; const float64 a4 = v_f32_ld_tnsr_b(cl, t2);
  const float64 m1 = a1 * vao; const float64 b4 = v_f32_ld_tnsr_b(cl, t0); cl[0] += 64;
  const float64 m2 = a2 * vao; const float64 a5 = v_f32_ld_tnsr_b(cl, t2);
  const float64 m3 = a3 * vao; const float64 b5 = v_f32_ld_tnsr_b(cl, t0); cl[0] += 64;
  const float64 q0 = v_f32_mac_b(van, b0, m0, 0); const float64 a6 = v_f32_ld_tnsr_b(cl, t2);
  const float64 q1 = v_f32_mac_b(van, b1, m1, 0); const float64 b6 = v_f32_ld_tnsr_b(cl, t0); cl[0] += 64;
  const float64 q2 = v_f32_mac_b(van, b2, m2, 0); const float64 a7 = v_f32_ld_tnsr_b(cl, t2);
  const float64 q3 = v_f32_mac_b(van, b3, m3, 0); const float64 b7 = v_f32_ld_tnsr_b(cl, t0);
  v_bf16_st_tnsr(co, t4, convert_float128_to_bfloat128((float128){q0, q1}, SW_LINEAR | SW_RHNE)); co[0] += 128;
  v_bf16_st_tnsr(co, t4, convert_float128_to_bfloat128((float128){q2, q3}, SW_LINEAR | SW_RHNE)); co[0] += 128;
  const float64 q4 = v_f32_mac_b(van, b4, a4 * vao, 0);
  const float64 q5 = v_f32_mac_b(van, b5, a5 * vao, 0);
  const float64 q6 = v_f32_mac_b(van, b6, a6 * vao, 0);
  const float64 q7 = v_f32_mac_b(van, b7, a7 * vao, 0);
  v_bf16_st_tnsr(co, t4, convert_float128_to_bfloat128((float128){q4, q5}, SW_LINEAR | SW_RHNE)); co[0] += 128;
  v_bf16_st_tnsr(co, t4, convert_float128_to_bfloat128((float128){q6, q7}, SW_LINEAR | SW_RHNE));
  if (mc->wr_ml) {
    const float64 ml = v_f32_sel_eq_u32_b(lid, 0u, vmn * PF_LN2_F32, vln);
    v_f32_st_tnsr_partial((int5){0, c1, c2, 0, 0}, ten->t5, ml, 1, 0, 0);
  }
}

// Unpredicated direct 8-vector SW-pipelined D=512 single-tile finalize (`fin_bf && lo == 0 && lt > 0`).
PF_INL void pf_merge_fin_rst_d512(const __local__ PfTensors *ten, const __local__ PfMergeCfg *mc,
                                  uint64 lid, int r, int q_tok, int h,
                                  float64 van, float64 vmn, float64 vln) {
  const tensor t0 = ten->t0, t4 = ten->t4;
  const int c1 = mc->head_maj ? q_tok : h;
  const int c2 = mc->head_maj ? h : q_tok;
  int5 cl = {0, r, 0, 0, 0};
  int5 co = {0, c1, c2, 0, 0};

  const float64 b0 = v_f32_ld_tnsr_b(cl, t0); cl[0] += 64;
  const float64 b1 = v_f32_ld_tnsr_b(cl, t0); cl[0] += 64;
  const float64 b2 = v_f32_ld_tnsr_b(cl, t0); cl[0] += 64;
  const float64 b3 = v_f32_ld_tnsr_b(cl, t0); cl[0] += 64;
  const float64 q0 = van * b0; const float64 b4 = v_f32_ld_tnsr_b(cl, t0); cl[0] += 64;
  const float64 q1 = van * b1; const float64 b5 = v_f32_ld_tnsr_b(cl, t0); cl[0] += 64;
  const float64 q2 = van * b2; const float64 b6 = v_f32_ld_tnsr_b(cl, t0); cl[0] += 64;
  const float64 q3 = van * b3; const float64 b7 = v_f32_ld_tnsr_b(cl, t0);
  v_bf16_st_tnsr(co, t4, convert_float128_to_bfloat128((float128){q0, q1}, SW_LINEAR | SW_RHNE)); co[0] += 128;
  v_bf16_st_tnsr(co, t4, convert_float128_to_bfloat128((float128){q2, q3}, SW_LINEAR | SW_RHNE)); co[0] += 128;
  const float64 q4 = van * b4;
  const float64 q5 = van * b5;
  const float64 q6 = van * b6;
  const float64 q7 = van * b7;
  v_bf16_st_tnsr(co, t4, convert_float128_to_bfloat128((float128){q4, q5}, SW_LINEAR | SW_RHNE)); co[0] += 128;
  v_bf16_st_tnsr(co, t4, convert_float128_to_bfloat128((float128){q6, q7}, SW_LINEAR | SW_RHNE));
  if (mc->wr_ml) {
    const float64 ml = v_f32_sel_eq_u32_b(lid, 0u, vmn * PF_LN2_F32, vln);
    v_f32_st_tnsr_partial((int5){0, c1, c2, 0, 0}, ten->t5, ml, 1, 0, 0);
  }
}

// Single-instance general fallback for D=256 (incl. SWZ), 0..3 tail rows, and rare NaN / lt <= 0 / q_oob rows.
PF_INL void pf_merge_general_one(const __local__ PfTensors *ten, const __local__ PfMergeCfg *mc,
                                 uint64 lid, float64 zf, bfloat128 zb, int r, int q_tok, int h) {
  const int fin_bf = mc->fin_bf, rst_acc = mc->rst_acc;
  if (fin_bf && (q_tok < 0 || q_tok >= mc->eff_tq)) return;
  const tensor t0 = ten->t0, t1 = ten->t1, t2 = ten->t2, t3 = ten->t3, t4 = ten->t4;
  const float mo = rst_acc ? PF_NEG_INF_F32 : s_f32_ld_g(gen_addr((int5){0, r, 0, 0, 0}, t3));
  const float lo = rst_acc ? 0.0f           : s_f32_ld_g(gen_addr((int5){1, r, 0, 0, 0}, t3));
  const float mt = s_f32_ld_g(gen_addr((int5){0, r, 0, 0, 0}, t1));
  const float lt = s_f32_ld_g(gen_addr((int5){1, r, 0, 0, 0}, t1));
  const float ps = s_f32_ld_g(gen_addr((int5){2, r, 0, 0, 0}, t1));
  const int nan_row = ((int)(mo != mo) + (int)(lo != lo) + (int)(mt != mt) +
                       (int)(lt != lt) + (int)(ps != ps)) != 0 ? 1 : 0;
  if (!nan_row && lt <= 0.0f && !rst_acc && !fin_bf) return;

  float mn = PF_NEG_INF_F32, ln = 0.0f, ao = 0.0f, an = 0.0f;
  if (nan_row) {
    mn = mo + lo + mt + lt + ps;
    ln = mn;
  } else if (lo > 0.0f && lt > 0.0f) {
    const int gt = (mt > mo) ? 1 : 0;
    mn = gt ? mt : mo;
    const float e = (mt == mo) ? 1.0f : pf_sexp2_gen(gt ? (mo - mt) : (mt - mo), 1);
    ao = gt ? e : 1.0f;
    an = gt ? 1.0f : e;
    ln = lo * ao + lt * an;
  } else if (lo > 0.0f) {
    mn = mo; ln = lo; ao = 1.0f;
  } else if (lt > 0.0f) {
    mn = mt; ln = lt; an = 1.0f;
  }

  if (mc->use_sink && !nan_row && ln > 0.0f) {
    ln += pf_sexp2_gen(s_f32_ld_g(gen_addr((int5){h, 0, 0, 0, 0}, ten->t6)) * PF_LOG2E_F32 - mn, 0);
  }
  const float inv_ls = fin_bf ? pf_srcp(ln) : 1.0f;
  const float64 vao  = (float64)(ao * inv_ls);
  const float64 van  = (float64)(an * ps * inv_ls);
  const int c1 = mc->head_maj ? q_tok : h;
  const int c2 = mc->head_maj ? h : q_tok;
  const int unswz = mc->unswz;

  #pragma clang loop unroll(disable)
  for (int ti = 0; ti < mc->n_tiles; ++ti) {
    const int col = ti << 8;
    bfloat128 b0 = zb, b1 = zb;
    #pragma clang loop unroll(disable)
    for (int p = 0; p < 2; ++p) {
      const int cc = col + (p << 7);
      float64 v0 = zf, v1 = zf;
      #pragma clang loop unroll(disable)
      for (int q = 0; q < 2; ++q) {
        const int cq = cc + (q << 6);
        float64 vq = nan_row ? (float64)mn : zf;
        if (!nan_row && lo > 0.0f) vq = v_f32_ld_tnsr_b((int5){cq, r, 0, 0, 0}, t2) * vao;
        if (!nan_row && lt > 0.0f) vq = v_f32_mac_b(van, v_f32_ld_tnsr_b((int5){cq, r, 0, 0, 0}, t0), vq, 0);
        if (!fin_bf) v_f32_st_tnsr((int5){cq, r, 0, 0, 0}, t2, vq);
        else if (q == 0) v0 = vq;
        else v1 = vq;
      }
      if (fin_bf) {
        const bfloat128 bc = convert_float128_to_bfloat128((float128){v0, v1}, SW_LINEAR | SW_RHNE);
        if (p == 0) b0 = bc; else b1 = bc;
      }
    }
    if (fin_bf) {
      if (unswz) {
        const float128 e0 = v_convert_bf16_to_f32_all_b(b0);
        const float128 e1 = v_convert_bf16_to_f32_all_b(b1);
        b0 = convert_float128_to_bfloat128((float128){e0.v1, e1.v1}, SW_LINEAR | SW_RHNE);
        b1 = convert_float128_to_bfloat128((float128){e0.v2, e1.v2}, SW_LINEAR | SW_RHNE);
      }
      v_bf16_st_tnsr((int5){col,       c1, c2, 0, 0}, t4, b0);
      v_bf16_st_tnsr((int5){col + 128, c1, c2, 0, 0}, t4, b1);
    }
  }
  if (!fin_bf) {
    const float64 ml = v_f32_sel_eq_u32_b(lid, 0u, (float64)mn, (float64)ln);
    v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, t3, ml, 1, 0, 0);
  } else if (mc->wr_ml) {
    const float64 ml = v_f32_sel_eq_u32_b(lid, 0u, (float64)(mn * PF_LN2_F32), (float64)ln);
    v_f32_st_tnsr_partial((int5){0, c1, c2, 0, 0}, ten->t5, ml, 1, 0, 0);
  }
}

// `pf_sexp2_gen` in all lanes: the same steps, each rounded on its own, and the same edge cases.
PF_INL float64 pf_vexp2_gen(float64 x, int clamp_neg) {
  const int64 n = v_convert_f32_to_i32_b(x, SW_RHNE);
  const float64 f = x - v_convert_i32_to_f32_b(n, SW_RHNE);
  float64 p = f * PF_E2_C5;
  p = p + PF_E2_C4;
  p = p * f;
  p = p + PF_E2_C3;
  p = p * f;
  p = p + PF_E2_C2;
  p = p * f;
  p = p + PF_E2_C1;
  p = p * f;
  p = p + 1.0f;
  float64 r = (float64)v_u32_add_b((uint64)p, (uint64)v_i32_shl_b(n, 23));
  r = clamp_neg ? v_f32_sel_geq_f32_b(x, 0.0f, (float64)1.0f, r)
                : v_f32_sel_geq_f32_b(x, 128.0f, (float64)(uint64)0x7F800000u, r);
  r = v_f32_sel_less_f32_b(x, PF_EXP2_MIN_F32, (float64)0.0f, r);
  return v_f32_sel_neq_f32_b(x, x, x, r);
}

// `pf_srcp` in all lanes: NaN stays, x <= 0 and infinity give 0, else 3 Newton steps each rounded on its own.
PF_INL float64 pf_vsrcp_gen(float64 x) {
  const float64 zf = (float64)0.0f;
  float64 y = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)x);
  #pragma clang loop unroll(disable)
  for (int i = 0; i < 3; ++i) {
    float64 t = x * y;
    t = 1.0f - t;
    t = y * t;
    y = y + t;
  }
  y = v_f32_sel_grt_f32_b(x, 0.0f, y, zf);
  y = v_f32_sel_eq_f32_b(x, (float64)(uint64)0x7F800000u, zf, y);
  return v_f32_sel_neq_f32_b(x, x, x, y);
}

// Row code bits of the general path: NaN row, old output used, new output used.
#define PF_G_NAN   1u
#define PF_G_OLD   2u
#define PF_G_NEW   4u

typedef struct {
  float64 ao, an, mn, ln;
  uint64 code;
} PfGenPlan;

typedef struct {
  float64 mt, lt, ps, mo, lo, sk;
} PfGenIn;

// Both sides have weight: the lower top is scaled to the higher one (`lo > 0 && lt > 0` of the scalar path).
PF_INL PfGenPlan pf_gen_both(const __local__ PfGenIn *in) {
  const float64 one = (float64)1.0f;
  const float64 d   = v_f32_sel_grt_f32_b(in->mt, in->mo, in->mo - in->mt, in->mt - in->mo);
  const float64 e   = v_f32_sel_eq_f32_b(in->mt, in->mo, one, pf_vexp2_gen(d, 1));
  PfGenPlan b;
  b.mn = v_f32_sel_grt_f32_b(in->mt, in->mo, in->mt, in->mo);
  b.ao = v_f32_sel_grt_f32_b(in->mt, in->mo, e, one);
  b.an = v_f32_sel_grt_f32_b(in->mt, in->mo, one, e);
  const float64 wo = in->lo * b.ao;
  const float64 wn = in->lt * b.an;
  b.ln = wn + wo;
  b.code = 0u;
  return b;
}

// Per-row factors of `pf_merge_general_one`, lane k (and k + 16, 32, 48) = row k of the group.
PF_INL PfGenPlan pf_gen_plan(const __local__ PfGenIn *in, int use_sink) {
  const float64 zf = (float64)0.0f, one = (float64)1.0f, neg = (float64)PF_NEG_INF_F32;
  float64 nanf = v_f32_sel_neq_f32_b(in->mo, in->mo, one, zf);
  nanf = v_f32_sel_neq_f32_b(in->lo, in->lo, one, nanf);
  nanf = v_f32_sel_neq_f32_b(in->mt, in->mt, one, nanf);
  nanf = v_f32_sel_neq_f32_b(in->lt, in->lt, one, nanf);
  nanf = v_f32_sel_neq_f32_b(in->ps, in->ps, one, nanf);
  float64 sum = in->mo + in->lo;
  sum = sum + in->mt;
  sum = sum + in->lt;
  sum = sum + in->ps;
  const PfGenPlan bo = pf_gen_both(in);
  const float64 mb = bo.mn, ab = bo.ao, nb = bo.an, lb = bo.ln;
  const float64 lt = in->lt, lo = in->lo;
  PfGenPlan p;
  p.mn = v_f32_sel_grt_f32_b(lo, 0.0f, v_f32_sel_grt_f32_b(lt, 0.0f, mb, in->mo), v_f32_sel_grt_f32_b(lt, 0.0f, in->mt, neg));
  p.ln = v_f32_sel_grt_f32_b(lo, 0.0f, v_f32_sel_grt_f32_b(lt, 0.0f, lb, lo), v_f32_sel_grt_f32_b(lt, 0.0f, lt, zf));
  p.ao = v_f32_sel_grt_f32_b(lo, 0.0f, v_f32_sel_grt_f32_b(lt, 0.0f, ab, one), zf);
  p.an = v_f32_sel_grt_f32_b(lt, 0.0f, v_f32_sel_grt_f32_b(lo, 0.0f, nb, one), zf);
  const uint64 code = v_u32_or_b(v_u32_sel_grt_f32_b(lo, 0.0f, PF_G_OLD, 0u),
                                 v_u32_sel_grt_f32_b(lt, 0.0f, PF_G_NEW, 0u));
  p.code = v_u32_sel_grt_f32_b(nanf, 0.0f, PF_G_NAN, code);
  p.mn = v_f32_sel_grt_f32_b(nanf, 0.0f, sum, p.mn);
  p.ln = v_f32_sel_grt_f32_b(nanf, 0.0f, sum, p.ln);
  p.ao = v_f32_sel_grt_f32_b(nanf, 0.0f, zf, p.ao);
  p.an = v_f32_sel_grt_f32_b(nanf, 0.0f, zf, p.an);
  if (use_sink) {
    float64 t = in->sk * PF_LOG2E_F32;
    t = t - p.mn;
    const float64 ls = p.ln + pf_vexp2_gen(t, 0);
    p.ln = v_f32_sel_grt_f32_b(nanf, 0.0f, p.ln, v_f32_sel_grt_f32_b(p.ln, 0.0f, ls, p.ln));
  }
  return p;
}

// Final factors: divide by the weight on the last tile, as `ao * inv_ls` and `an * ps * inv_ls` round.
PF_INL void pf_gen_factors(__local__ PfGenPlan *p, float64 ps, int fin_bf) {
  const float64 inv = fin_bf ? pf_vsrcp_gen(p->ln) : (float64)1.0f;
  p->ao = p->ao * inv;
  float64 an = p->an * ps;
  p->an = an * inv;
}

// One output vector of a general row: old * ao when the old output counts, plus an * new when the new one does.
PF_INL float64 pf_gen_vec(float64 a, float64 b, float64 base, float64 vao, float64 van, uint64 code) {
  const float64 old = v_f32_sel_eq_u32_b(v_u32_and_b(code, PF_G_OLD), 0u, base, a * vao);
#ifdef V16_NEG_CONTROL
  const float64 sum = v_f32_sel_eq_u32_b(v_u32_and_b(code, PF_G_OLD), 0u, van * b, v_f32_mac_b(van, b, old, 0));
#else
  const float64 sum = v_f32_mac_b(van, b, old, 0);
#endif
  return v_f32_sel_eq_u32_b(v_u32_and_b(code, PF_G_NEW), 0u, old, sum);
}

// A general row into the running output (`!fin_bf`): 8 vectors of D=512, then its top and weight.
PF_INL void pf_gen_row_acc(const __local__ PfTensors *ten, uint64 lid, int r, int rst_acc,
                           float64 vao, float64 van, float64 vmn, float64 vln, uint64 code) {
  const tensor t0 = ten->t0, t2 = ten->t2;
  const float64 base = v_f32_sel_eq_u32_b(v_u32_and_b(code, PF_G_NAN), 0u, (float64)0.0f, vmn);
  int5 c = {0, r, 0, 0, 0};
  #pragma clang loop unroll(full)
  for (int k = 0; k < 8; ++k) {
    const float64 a = rst_acc ? base : v_f32_ld_tnsr_b(c, t2);
    const float64 b = v_f32_ld_tnsr_b(c, t0);
    v_f32_st_tnsr(c, t2, pf_gen_vec(a, b, base, vao, van, code));
    c[0] += 64;
  }
  v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, ten->t3, v_f32_sel_eq_u32_b(lid, 0u, vmn, vln), 1, 0, 0);
}

// A general row on the last tile (`fin_bf`): 8 vectors of D=512 packed to BF16 at its token and head.
PF_INL void pf_gen_row_fin(const __local__ PfTensors *ten, const __local__ PfMergeCfg *mc, uint64 lid, int r,
                           int q_tok, int h, float64 vao, float64 van, float64 vmn, float64 vln, uint64 code) {
  const tensor t0 = ten->t0, t2 = ten->t2, t4 = ten->t4;
  const int c1 = mc->head_maj ? q_tok : h;
  const int c2 = mc->head_maj ? h : q_tok;
  const float64 base = v_f32_sel_eq_u32_b(v_u32_and_b(code, PF_G_NAN), 0u, (float64)0.0f, vmn);
  int5 c = {0, r, 0, 0, 0}, co = {0, c1, c2, 0, 0};
  #pragma clang loop unroll(full)
  for (int k = 0; k < 4; ++k) {
    const float64 a0 = mc->rst_acc ? base : v_f32_ld_tnsr_b(c, t2);
    const float64 b0 = v_f32_ld_tnsr_b(c, t0);
    c[0] += 64;
    const float64 a1 = mc->rst_acc ? base : v_f32_ld_tnsr_b(c, t2);
    const float64 b1 = v_f32_ld_tnsr_b(c, t0);
    c[0] += 64;
    const float128 q = {pf_gen_vec(a0, b0, base, vao, van, code), pf_gen_vec(a1, b1, base, vao, van, code)};
    v_bf16_st_tnsr(co, t4, convert_float128_to_bfloat128(q, SW_LINEAR | SW_RHNE));
    co[0] += 128;
  }
  if (mc->wr_ml) {
    const float64 ml = v_f32_sel_eq_u32_b(lid, 0u, vmn * PF_LN2_F32, vln);
    v_f32_st_tnsr_partial((int5){0, c1, c2, 0, 0}, ten->t5, ml, 1, 0, 0);
  }
}

// Lane k of a group vector to all lanes, for row k (k < 16): the half's 8 rows sit in both lane groups first.
PF_INL float64 pf_gen_lane(float64 v, int hf, uchar256 bm) {
  const float64 h = (hf == 0) ? v_f32_mov_group_b(v, 0xFFFFFFFFu, PF_SW_G0_TO_G1, v)
                              : v_f32_mov_group_b(v, 0xFFFFFFFFu, PF_SW_G1_TO_G0, v);
  return v_f32_shuffle_b(h, bm, 0, 0);
}

// Row h_off + k of a refused group, unless bit h_off + k of skip is set (a middle tile without keys for that row: the
// scalar path returns before writing anything).
PF_INL void pf_gen_row(const __local__ PfTensors *ten, const __local__ PfMergeCfg *mc, uint64 lid, int r,
                       int hf, int k, uchar256 bm, const __local__ PfGenPlan *p) {
  const int h_off = hf << 3;
  const float64 vao = pf_gen_lane(p->ao, hf, bm), van = pf_gen_lane(p->an, hf, bm);
  const float64 vmn = pf_gen_lane(p->mn, hf, bm), vln = pf_gen_lane(p->ln, hf, bm);
  const uint64 code = (uint64)pf_gen_lane((float64)p->code, hf, bm);
  if (mc->fin_bf) {
    pf_gen_row_fin(ten, mc, lid, r + h_off + k, g_q16[h_off + k], g_h16[h_off + k], vao, van, vmn, vln, code);
  } else {
    pf_gen_row_acc(ten, lid, r + h_off + k, mc->rst_acc, vao, van, vmn, vln, code);
  }
}

// The n rows of a group that the fast paths refuse, in the scalar general path's numbers.
PF_INL void pf_gen_group(const __local__ PfTensors *ten, const __local__ PfMergeCfg *mc, uint64 lid,
                         uchar256 bm_base, int r, int n, int skip, const __local__ PfGenIn *in) {
  PfGenPlan p = pf_gen_plan(in, mc->use_sink);
  pf_gen_factors(PF_REF(p), in->ps, mc->fin_bf);
  #pragma clang loop unroll(disable)
  for (int hf = 0; hf < ((n > 8) ? 2 : 1); ++hf) {
    uchar256 bm = bm_base;
    #pragma clang loop unroll(disable)
    for (int k = 0; k < s_i32_min(8, n - (hf << 3)); ++k) {
      if (((skip >> ((hf << 3) + k)) & 1) == 0) pf_gen_row(ten, mc, lid, r, hf, k, bm, PF_REF(p));
      bm = v_u8_add_b(bm, (unsigned char)1u);
    }
  }
}

void main(tensor t0, tensor t1, tensor t2, tensor t3,
          tensor t4, tensor t5, tensor t6, tensor t7,
          int mode, int flags, float scale_log2e,
          int tile_len, int q_per_kv, int q_start, int k_start,
          int t_q, int t_kv, int q_offset, int kv_h, int window_size,
          float softcap) {
  (void)scale_log2e; (void)tile_len; (void)k_start; (void)t_kv;
  (void)q_offset; (void)window_size; (void)softcap;
  if (mode != 3) return;

  const PfTensors ten = {t0, t1, t2, t3, t4, t5, t6, t7};
  PfMergeCfg mc;
  if (pf_merge_cfg_init(PF_REF(ten), flags, q_per_kv, q_start, t_q, kv_h, PF_REF(mc)) != 0) return;
  if (mc.r_beg >= mc.r_en) return;

  const uint64 lid   = read_lane_id_4b_b();
  const float64 zf   = (float64)0.0f;
  const bfloat128 zb = (bfloat128)(bf16)0.0f;

  const int fin_bf   = mc.fin_bf;
  const int rst_acc  = mc.rst_acc;
  const int use_sink = mc.use_sink;
  const int is_d512  = (mc.d_head == 512) ? 1 : 0;
  const int eff_tq   = mc.eff_tq;
  const int qpk      = mc.qpk;
  const int h_base   = kv_h * qpk;
  const int r_en     = mc.r_en;

  const uint64   g16     = lid & 15u;
  const uint64   grp_bit = (lid & 8u) << 2u;
  const uchar256 bm_base = (uchar256)((0x80u | grp_bit) * 0x01010101u);

  int ql_cur = mc.ql_init;
  int qr_cur = mc.qrem_init;
  int r = mc.r_beg;

  #pragma clang loop unroll(disable)
  while (r < r_en) {
    int fb_n = 1;
    if (is_d512) {
      const int n = s_i32_min(16, r_en - r);
      fb_n = n;
      int ql_t = ql_cur, qr_t = qr_cur;
      int q_ok = 1;
      int bad_row = 0;
      int skip_bits = 0;
      int any_lo_pos = 0;
      int all_lo_pos = rst_acc ? 0 : 1;

      float64 v_mt = zf, v_lt = zf, v_ps = (float64)1.0f;
      float64 v_mo = (float64)PF_NEG_INF_F32, v_lo = zf, v_sk = zf;

      if (fin_bf) {
        #pragma clang loop unroll(disable)
        for (int k = 0; k < n; ++k) {
          const int qt = q_start + ql_t;
          const int h  = h_base + qr_t;
          if (++qr_t == qpk) { qr_t = 0; ++ql_t; }
          g_q16[k] = qt;
          g_h16[k] = h;
          if (qt < 0 || qt >= eff_tq) q_ok = 0;
        }
      }

      if (q_ok) {
        int5 c_t1_0 = {0, r, 0, 0, 0};
        int5 c_t1_1 = {1, r, 0, 0, 0};
        int5 c_t1_2 = {2, r, 0, 0, 0};
        int5 c_t3_0 = {0, r, 0, 0, 0};
        int5 c_t3_1 = {1, r, 0, 0, 0};
        unsigned int max_abs_bits = 0u;
        if (!rst_acc && !use_sink) {
          // Software-pipelined 16-row steady-state prep (0 branch/jmpr inside loop, overlaps gen_addr -> ld_g!).
          void __global__ *a_mt = gen_addr(c_t1_0, t1); c_t1_0[1] += 1;
          void __global__ *a_lt = gen_addr(c_t1_1, t1); c_t1_1[1] += 1;
          void __global__ *a_ps = gen_addr(c_t1_2, t1); c_t1_2[1] += 1;
          void __global__ *a_mo = gen_addr(c_t3_0, t3); c_t3_0[1] += 1;
          void __global__ *a_lo = gen_addr(c_t3_1, t3); c_t3_1[1] += 1;
          #pragma clang loop unroll(disable)
          for (int k = 0; k < n; ++k) {
            const float mt = s_f32_ld_g(a_mt);
            const float lt = s_f32_ld_g(a_lt);
            const float ps = s_f32_ld_g(a_ps);
            const float mo = s_f32_ld_g(a_mo);
            const float lo = s_f32_ld_g(a_lo);
            a_mt = gen_addr(c_t1_0, t1); c_t1_0[1] += 1;
            a_lt = gen_addr(c_t1_1, t1); c_t1_1[1] += 1;
            a_ps = gen_addr(c_t1_2, t1); c_t1_2[1] += 1;
            a_mo = gen_addr(c_t3_0, t3); c_t3_0[1] += 1;
            a_lo = gen_addr(c_t3_1, t3); c_t3_1[1] += 1;

            const unsigned int ku = (unsigned int)k;
            v_mt = v_f32_sel_eq_u32_b(g16, ku, (float64)mt, v_mt);
            v_lt = v_f32_sel_eq_u32_b(g16, ku, (float64)lt, v_lt);
            v_ps = v_f32_sel_eq_u32_b(g16, ku, (float64)ps, v_ps);
            v_mo = v_f32_sel_eq_u32_b(g16, ku, (float64)mo, v_mo);
            v_lo = v_f32_sel_eq_u32_b(g16, ku, (float64)lo, v_lo);

            const int lp = (lo > 0.0f) ? 1 : 0;
            any_lo_pos |= lp;
            all_lo_pos &= lp;
            if (!(lt > 0.0f)) bad_row = 1;
            const unsigned int ab0 = s_u32_max(pf_abs_bits(mt), pf_abs_bits(ps));
            const unsigned int ab1 = s_u32_max(pf_abs_bits(mo), pf_abs_bits(lo));
            max_abs_bits = s_u32_max(max_abs_bits, s_u32_max(ab0, ab1));
            // A row with no keys in this tile and no NaN: the scalar path leaves it untouched.
            if (lt <= 0.0f && s_u32_max(ab0, ab1) <= 0x7F800000u) skip_bits |= 1 << k;
          }
        } else if (!rst_acc && use_sink) {
          // Software-pipelined 16-row finalize-with-sink prep (0 branch/jmpr inside loop!).
          void __global__ *a_mt = gen_addr(c_t1_0, t1); c_t1_0[1] += 1;
          void __global__ *a_lt = gen_addr(c_t1_1, t1); c_t1_1[1] += 1;
          void __global__ *a_ps = gen_addr(c_t1_2, t1); c_t1_2[1] += 1;
          void __global__ *a_mo = gen_addr(c_t3_0, t3); c_t3_0[1] += 1;
          void __global__ *a_lo = gen_addr(c_t3_1, t3); c_t3_1[1] += 1;
          #pragma clang loop unroll(disable)
          for (int k = 0; k < n; ++k) {
            const float mt = s_f32_ld_g(a_mt);
            const float lt = s_f32_ld_g(a_lt);
            const float ps = s_f32_ld_g(a_ps);
            const float mo = s_f32_ld_g(a_mo);
            const float lo = s_f32_ld_g(a_lo);
            const float sk = s_f32_ld_g(gen_addr((int5){g_h16[k], 0, 0, 0, 0}, t6));
            a_mt = gen_addr(c_t1_0, t1); c_t1_0[1] += 1;
            a_lt = gen_addr(c_t1_1, t1); c_t1_1[1] += 1;
            a_ps = gen_addr(c_t1_2, t1); c_t1_2[1] += 1;
            a_mo = gen_addr(c_t3_0, t3); c_t3_0[1] += 1;
            a_lo = gen_addr(c_t3_1, t3); c_t3_1[1] += 1;

            const unsigned int ku = (unsigned int)k;
            v_mt = v_f32_sel_eq_u32_b(g16, ku, (float64)mt, v_mt);
            v_lt = v_f32_sel_eq_u32_b(g16, ku, (float64)lt, v_lt);
            v_ps = v_f32_sel_eq_u32_b(g16, ku, (float64)ps, v_ps);
            v_mo = v_f32_sel_eq_u32_b(g16, ku, (float64)mo, v_mo);
            v_lo = v_f32_sel_eq_u32_b(g16, ku, (float64)lo, v_lo);
            v_sk = v_f32_sel_eq_u32_b(g16, ku, (float64)sk, v_sk);

            const int lp = (lo > 0.0f) ? 1 : 0;
            any_lo_pos |= lp;
            all_lo_pos &= lp;
            if (!(lt > 0.0f)) bad_row = 1;
            const unsigned int ab0 = s_u32_max(pf_abs_bits(mt), pf_abs_bits(ps));
            const unsigned int ab1 = s_u32_max(pf_abs_bits(mo), pf_abs_bits(lo));
            max_abs_bits = s_u32_max(max_abs_bits, s_u32_max(s_u32_max(ab0, ab1), pf_abs_bits(sk)));
          }
        } else {
          // Software-pipelined 16-row first-tile reset prep (rst_acc == 1).
          void __global__ *a_mt = gen_addr(c_t1_0, t1); c_t1_0[1] += 1;
          void __global__ *a_lt = gen_addr(c_t1_1, t1); c_t1_1[1] += 1;
          void __global__ *a_ps = gen_addr(c_t1_2, t1); c_t1_2[1] += 1;
          #pragma clang loop unroll(disable)
          for (int k = 0; k < n; ++k) {
            const float mt = s_f32_ld_g(a_mt);
            const float lt = s_f32_ld_g(a_lt);
            const float ps = s_f32_ld_g(a_ps);
            a_mt = gen_addr(c_t1_0, t1); c_t1_0[1] += 1;
            a_lt = gen_addr(c_t1_1, t1); c_t1_1[1] += 1;
            a_ps = gen_addr(c_t1_2, t1); c_t1_2[1] += 1;

            const unsigned int ku = (unsigned int)k;
            v_mt = v_f32_sel_eq_u32_b(g16, ku, (float64)mt, v_mt);
            v_lt = v_f32_sel_eq_u32_b(g16, ku, (float64)lt, v_lt);
            v_ps = v_f32_sel_eq_u32_b(g16, ku, (float64)ps, v_ps);
            if (!(lt > 0.0f)) bad_row = 1;
            max_abs_bits = s_u32_max(max_abs_bits, s_u32_max(pf_abs_bits(mt), pf_abs_bits(ps)));
            if (use_sink) {
              const float sk = s_f32_ld_g(gen_addr((int5){g_h16[k], 0, 0, 0, 0}, t6));
              max_abs_bits = s_u32_max(max_abs_bits, pf_abs_bits(sk));
              v_sk = v_f32_sel_eq_u32_b(g16, ku, (float64)sk, v_sk);
            }
          }
        }
        if (max_abs_bits > 0x7F800000u) bad_row = 1;
      }

      const int uniform_lo = (all_lo_pos != 0) || (any_lo_pos == 0);
      if (q_ok && bad_row == 0 && uniform_lo) {
        ql_cur = ql_t;
        qr_cur = qr_t;

        float64 v_mn = v_mt;
        float64 v_ln = v_lt;
        float64 v_ao = zf;
        float64 v_anps = v_ps;
        float64 v_vsx = zf;
        int sink_done = 0;

        if (all_lo_pos) {
          const uint64 gt  = v_u32_sel_grt_f32_b(v_mt, v_mo, 1u, 0u);
          v_mn             = v_f32_sel_eq_u32_b(gt, 1u, v_mt, v_mo);
          const float64 vd = v_f32_sel_eq_u32_b(gt, 1u, v_mo - v_mt, v_mt - v_mo);
          float64 ve_raw;
          if (fin_bf && use_sink) {
            const float64 vs_arg = v_f32_mac_b(v_sk, PF_LOG2E_F32, zf - v_mn, 0);
            const float128 ep    = pf_vexp2_deg5_pair(vd, vs_arg);
            ve_raw               = ep.v1;
            v_vsx                = ep.v2;
            sink_done            = 1;
          } else {
            ve_raw = pf_vexp2_deg5(vd, 1);
          }
          const float64 ve = v_f32_sel_eq_f32_b(v_mt, v_mo, (float64)1.0f, ve_raw);
          v_ao             = v_f32_sel_eq_u32_b(gt, 1u, ve, (float64)1.0f);
          const float64 va = v_f32_sel_eq_u32_b(gt, 1u, (float64)1.0f, ve);
          v_ln             = v_f32_mac_b(v_lt, va, v_lo * v_ao, 0);
          v_anps           = va * v_ps;
        }

        if (fin_bf) {
          if (use_sink) {
            if (!sink_done) {
              v_vsx = pf_vexp2_deg5(v_f32_mac_b(v_sk, PF_LOG2E_F32, zf - v_mn, 0), 0);
            }
            v_ln = v_f32_sel_grt_f32_b(v_ln, 0.0f, v_ln + v_vsx, v_ln);
          }
          const float64 vinv = pf_vrcp(v_ln);
          v_ao               = v_ao * vinv;
          v_anps             = v_anps * vinv;
        }

        // Dispatch up to two 8-row halves (hf 0 = G0 replicated to G1; hf 1 = G1 replicated to G0).
        const int n_halves = (n > 8) ? 2 : 1;
        #pragma clang loop unroll(disable)
        for (int hf = 0; hf < n_halves; ++hf) {
          const int h_off = hf << 3;
          const int h_cnt = s_i32_min(8, n - h_off);
          const float64 h_ao = (hf == 0)
              ? v_f32_mov_group_b(v_ao,   0xFFFFFFFFu, PF_SW_G0_TO_G1, v_ao)
              : v_f32_mov_group_b(v_ao,   0xFFFFFFFFu, PF_SW_G1_TO_G0, v_ao);
          const float64 h_an = (hf == 0)
              ? v_f32_mov_group_b(v_anps, 0xFFFFFFFFu, PF_SW_G0_TO_G1, v_anps)
              : v_f32_mov_group_b(v_anps, 0xFFFFFFFFu, PF_SW_G1_TO_G0, v_anps);
          const float64 h_mn = (hf == 0)
              ? v_f32_mov_group_b(v_mn,   0xFFFFFFFFu, PF_SW_G0_TO_G1, v_mn)
              : v_f32_mov_group_b(v_mn,   0xFFFFFFFFu, PF_SW_G1_TO_G0, v_mn);
          const float64 h_ln = (hf == 0)
              ? v_f32_mov_group_b(v_ln,   0xFFFFFFFFu, PF_SW_G0_TO_G1, v_ln)
              : v_f32_mov_group_b(v_ln,   0xFFFFFFFFu, PF_SW_G1_TO_G0, v_ln);
          uchar256 bm = bm_base;

          if (!fin_bf) {
            if (all_lo_pos) {
              #pragma clang loop unroll(disable)
              for (int k = 0; k < h_cnt; ++k) {
                pf_merge_steady_d512(PF_REF(ten), lid, r + h_off + k,
                                     v_f32_shuffle_b(h_ao, bm, 0, 0),
                                     v_f32_shuffle_b(h_an, bm, 0, 0),
                                     v_f32_shuffle_b(h_mn, bm, 0, 0),
                                     v_f32_shuffle_b(h_ln, bm, 0, 0));
                bm = v_u8_add_b(bm, (unsigned char)1u);
              }
            } else {
              #pragma clang loop unroll(disable)
              for (int k = 0; k < h_cnt; ++k) {
                pf_merge_rst_d512(PF_REF(ten), lid, r + h_off + k,
                                  v_f32_shuffle_b(h_an, bm, 0, 0),
                                  v_f32_shuffle_b(h_mn, bm, 0, 0),
                                  v_f32_shuffle_b(h_ln, bm, 0, 0));
                bm = v_u8_add_b(bm, (unsigned char)1u);
              }
            }
          } else {
            if (all_lo_pos) {
              #pragma clang loop unroll(disable)
              for (int k = 0; k < h_cnt; ++k) {
                pf_merge_fin_acc_d512(PF_REF(ten), PF_REF(mc), lid, r + h_off + k,
                                      g_q16[h_off + k], g_h16[h_off + k],
                                      v_f32_shuffle_b(h_ao, bm, 0, 0),
                                      v_f32_shuffle_b(h_an, bm, 0, 0),
                                      v_f32_shuffle_b(h_mn, bm, 0, 0),
                                      v_f32_shuffle_b(h_ln, bm, 0, 0));
                bm = v_u8_add_b(bm, (unsigned char)1u);
              }
            } else {
              #pragma clang loop unroll(disable)
              for (int k = 0; k < h_cnt; ++k) {
                pf_merge_fin_rst_d512(PF_REF(ten), PF_REF(mc), lid, r + h_off + k,
                                      g_q16[h_off + k], g_h16[h_off + k],
                                      v_f32_shuffle_b(h_an, bm, 0, 0),
                                      v_f32_shuffle_b(h_mn, bm, 0, 0),
                                      v_f32_shuffle_b(h_ln, bm, 0, 0));
                bm = v_u8_add_b(bm, (unsigned char)1u);
              }
            }
          }
        }
        r += n;
        continue;
      }
      if (q_ok) {  // refused group: the general path's numbers, all rows at once
        const int skip = fin_bf ? 0 : skip_bits;
        if (skip != (1 << n) - 1) {
          const PfGenIn gi = {v_mt, v_lt, v_ps, v_mo, v_lo, v_sk};
          pf_gen_group(PF_REF(ten), PF_REF(mc), lid, bm_base, r, n, skip, PF_REF(gi));
        }
        ql_cur = ql_t;
        qr_cur = qr_t;
        r += n;
        continue;
      }
    }

    #pragma clang loop unroll(disable)
    for (int k = 0; k < fb_n; ++k) {
      int qt = 0, h = 0;
      if (fin_bf) {
        qt = q_start + ql_cur;
        h  = h_base + qr_cur;
        if (++qr_cur == qpk) { qr_cur = 0; ++ql_cur; }
      }
      pf_merge_general_one(PF_REF(ten), PF_REF(mc), lid, zf, zb, r + k, qt, h);
    }
    r += fb_n;
  }
}
