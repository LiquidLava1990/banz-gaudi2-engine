// Q4.40: Fast pure-VPU BF16-accurate sigmoid QUAD (0 SFU LUTs, 0 LN2 muls, 1 NR step).
// Drop-in override for q4_sigmoid_exact.h via `-include q4_sigmoid_p2.h`.
//   SIG_P2_MODE=3: base-2 deg-4 minimax + R3(d) + 1 NR  (max_rel=1.13e-4, sig_bf16_diff=16/34194 vs live 11)
//   SIG_P2_MODE=2: base-2 deg-4 minimax + R2(d) + 1 NR  (max_rel=1.49e-4, sig_bf16_diff=64/34194)
//   SIG_P2_MODE=4: base-2 deg-4 minimax + 0x7EF127EA + 2 NR (max_rel=4.78e-5, sig_bf16_diff=21/34194)
#ifndef Q4_SIGMOID_EXACT_H
#define Q4_SIGMOID_EXACT_H

#ifndef SIG_P2_MODE
#define SIG_P2_MODE 3
#endif

#define Q4_P2_E0 1.00000005f
#define Q4_P2_E1 6.93127259e-01f
#define Q4_P2_E2 2.40222116e-01f
#define Q4_P2_E3 5.58755724e-02f
#define Q4_P2_E4 9.67077315e-03f

#define Q4_P2_R3_C0  2.94198506f
#define Q4_P2_R3_C1 -3.14341517f
#define Q4_P2_R3_C2  1.44126874f
#define Q4_P2_R3_C3 -2.40039949e-01f

#define Q4_P2_R2_C0  2.14274837f
#define Q4_P2_R2_C1 -1.48441482f
#define Q4_P2_R2_C2  3.33044483e-01f

#define Q4_SIGMOID_F32_QUAD_EXACT(x0, x1, x2, x3, o0, o1, o2, o3) do { \
  const float64 _sx0 = (x0), _sx1 = (x1), _sx2 = (x2), _sx3 = (x3); \
  const uint64 _ab0 = (uint64)_sx0 & 0x7fffffffu; \
  const uint64 _ab1 = (uint64)_sx1 & 0x7fffffffu; \
  const uint64 _ab2 = (uint64)_sx2 & 0x7fffffffu; \
  const uint64 _ab3 = (uint64)_sx3 & 0x7fffffffu; \
  const float64 _in0 = -(float64)_ab0, _in1 = -(float64)_ab1; \
  const float64 _in2 = -(float64)_ab2, _in3 = -(float64)_ab3; \
  const float64 _t0 = v_f32_max_b(_in0, -87.33654022f) * TPC_LOG2E_F32; \
  const float64 _t1 = v_f32_max_b(_in1, -87.33654022f) * TPC_LOG2E_F32; \
  const float64 _t2 = v_f32_max_b(_in2, -87.33654022f) * TPC_LOG2E_F32; \
  const float64 _t3 = v_f32_max_b(_in3, -87.33654022f) * TPC_LOG2E_F32; \
  int64 _n0 = v_convert_f32_to_i32_b(_t0, SW_RHNE); \
  int64 _n1 = v_convert_f32_to_i32_b(_t1, SW_RHNE); \
  int64 _n2 = v_convert_f32_to_i32_b(_t2, SW_RHNE); \
  int64 _n3 = v_convert_f32_to_i32_b(_t3, SW_RHNE); \
  const float64 _r0 = _t0 - v_convert_i32_to_f32_b(_n0, SW_RHNE); \
  const float64 _r1 = _t1 - v_convert_i32_to_f32_b(_n1, SW_RHNE); \
  const float64 _r2 = _t2 - v_convert_i32_to_f32_b(_n2, SW_RHNE); \
  const float64 _r3 = _t3 - v_convert_i32_to_f32_b(_n3, SW_RHNE); \
  const float64 _s0 = _r0 * _r0, _s1 = _r1 * _r1, _s2 = _r2 * _r2, _s3 = _r3 * _r3; \
  const float64 _p0 = v_f32_mac_b(_s0, v_f32_mac_b(_s0, Q4_P2_E4, v_f32_mac_b(_r0, Q4_P2_E3, Q4_P2_E2, 0), 0), v_f32_mac_b(_r0, Q4_P2_E1, Q4_P2_E0, 0), 0); \
  const float64 _p1 = v_f32_mac_b(_s1, v_f32_mac_b(_s1, Q4_P2_E4, v_f32_mac_b(_r1, Q4_P2_E3, Q4_P2_E2, 0), 0), v_f32_mac_b(_r1, Q4_P2_E1, Q4_P2_E0, 0), 0); \
  const float64 _p2 = v_f32_mac_b(_s2, v_f32_mac_b(_s2, Q4_P2_E4, v_f32_mac_b(_r2, Q4_P2_E3, Q4_P2_E2, 0), 0), v_f32_mac_b(_r2, Q4_P2_E1, Q4_P2_E0, 0), 0); \
  const float64 _p3 = v_f32_mac_b(_s3, v_f32_mac_b(_s3, Q4_P2_E4, v_f32_mac_b(_r3, Q4_P2_E3, Q4_P2_E2, 0), 0), v_f32_mac_b(_r3, Q4_P2_E1, Q4_P2_E0, 0), 0); \
  const float64 _e0 = v_f32_sel_less_f32_b(_in0, -87.33654022f, 0.0f, (float64)v_i32_add_b((int64)_p0, v_i32_shl_b(_n0, 23))); \
  const float64 _e1 = v_f32_sel_less_f32_b(_in1, -87.33654022f, 0.0f, (float64)v_i32_add_b((int64)_p1, v_i32_shl_b(_n1, 23))); \
  const float64 _e2 = v_f32_sel_less_f32_b(_in2, -87.33654022f, 0.0f, (float64)v_i32_add_b((int64)_p2, v_i32_shl_b(_n2, 23))); \
  const float64 _e3 = v_f32_sel_less_f32_b(_in3, -87.33654022f, 0.0f, (float64)v_i32_add_b((int64)_p3, v_i32_shl_b(_n3, 23))); \
  const float64 _d0 = 1.0f + _e0, _d1 = 1.0f + _e1, _d2 = 1.0f + _e2, _d3 = 1.0f + _e3; \
  float64 _y0, _y1, _y2, _y3; \
  if (SIG_P2_MODE == 4) { \
    _y0 = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)_d0); \
    _y1 = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)_d1); \
    _y2 = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)_d2); \
    _y3 = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)_d3); \
    _y0 = v_f32_mac_b(_y0, 1.0f - _d0 * _y0, _y0, 0); \
    _y1 = v_f32_mac_b(_y1, 1.0f - _d1 * _y1, _y1, 0); \
    _y2 = v_f32_mac_b(_y2, 1.0f - _d2 * _y2, _y2, 0); \
    _y3 = v_f32_mac_b(_y3, 1.0f - _d3 * _y3, _y3, 0); \
    _y0 = v_f32_mac_b(_y0, 1.0f - _d0 * _y0, _y0, 0); \
    _y1 = v_f32_mac_b(_y1, 1.0f - _d1 * _y1, _y1, 0); \
    _y2 = v_f32_mac_b(_y2, 1.0f - _d2 * _y2, _y2, 0); \
    _y3 = v_f32_mac_b(_y3, 1.0f - _d3 * _y3, _y3, 0); \
  } else if (SIG_P2_MODE == 3) { \
    const float64 _ds0 = _d0 * _d0, _ds1 = _d1 * _d1, _ds2 = _d2 * _d2, _ds3 = _d3 * _d3; \
    _y0 = v_f32_mac_b(_ds0, v_f32_mac_b(_d0, Q4_P2_R3_C3, Q4_P2_R3_C2, 0), v_f32_mac_b(_d0, Q4_P2_R3_C1, Q4_P2_R3_C0, 0), 0); \
    _y1 = v_f32_mac_b(_ds1, v_f32_mac_b(_d1, Q4_P2_R3_C3, Q4_P2_R3_C2, 0), v_f32_mac_b(_d1, Q4_P2_R3_C1, Q4_P2_R3_C0, 0), 0); \
    _y2 = v_f32_mac_b(_ds2, v_f32_mac_b(_d2, Q4_P2_R3_C3, Q4_P2_R3_C2, 0), v_f32_mac_b(_d2, Q4_P2_R3_C1, Q4_P2_R3_C0, 0), 0); \
    _y3 = v_f32_mac_b(_ds3, v_f32_mac_b(_d3, Q4_P2_R3_C3, Q4_P2_R3_C2, 0), v_f32_mac_b(_d3, Q4_P2_R3_C1, Q4_P2_R3_C0, 0), 0); \
    _y0 = v_f32_mac_b(_y0, 1.0f - _d0 * _y0, _y0, 0); \
    _y1 = v_f32_mac_b(_y1, 1.0f - _d1 * _y1, _y1, 0); \
    _y2 = v_f32_mac_b(_y2, 1.0f - _d2 * _y2, _y2, 0); \
    _y3 = v_f32_mac_b(_y3, 1.0f - _d3 * _y3, _y3, 0); \
  } else { \
    _y0 = v_f32_mac_b(_d0, v_f32_mac_b(_d0, Q4_P2_R2_C2, Q4_P2_R2_C1, 0), Q4_P2_R2_C0, 0); \
    _y1 = v_f32_mac_b(_d1, v_f32_mac_b(_d1, Q4_P2_R2_C2, Q4_P2_R2_C1, 0), Q4_P2_R2_C0, 0); \
    _y2 = v_f32_mac_b(_d2, v_f32_mac_b(_d2, Q4_P2_R2_C2, Q4_P2_R2_C1, 0), Q4_P2_R2_C0, 0); \
    _y3 = v_f32_mac_b(_d3, v_f32_mac_b(_d3, Q4_P2_R2_C2, Q4_P2_R2_C1, 0), Q4_P2_R2_C0, 0); \
    _y0 = v_f32_mac_b(_y0, 1.0f - _d0 * _y0, _y0, 0); \
    _y1 = v_f32_mac_b(_y1, 1.0f - _d1 * _y1, _y1, 0); \
    _y2 = v_f32_mac_b(_y2, 1.0f - _d2 * _y2, _y2, 0); \
    _y3 = v_f32_mac_b(_y3, 1.0f - _d3 * _y3, _y3, 0); \
  } \
  const float64 _o0r = v_f32_sel_geq_f32_b(_sx0, 0.0f, _y0, _e0 * _y0); \
  const float64 _o1r = v_f32_sel_geq_f32_b(_sx1, 0.0f, _y1, _e1 * _y1); \
  const float64 _o2r = v_f32_sel_geq_f32_b(_sx2, 0.0f, _y2, _e2 * _y2); \
  const float64 _o3r = v_f32_sel_geq_f32_b(_sx3, 0.0f, _y3, _e3 * _y3); \
  (o0) = v_f32_sel_grt_u32_b(_ab0, 0x7f800000u, _sx0, _o0r); \
  (o1) = v_f32_sel_grt_u32_b(_ab1, 0x7f800000u, _sx1, _o1r); \
  (o2) = v_f32_sel_grt_u32_b(_ab2, 0x7f800000u, _sx2, _o2r); \
  (o3) = v_f32_sel_grt_u32_b(_ab3, 0x7f800000u, _sx3, _o3r); \
} while (0)

#endif
