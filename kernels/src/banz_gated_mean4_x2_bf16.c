// Gated mean of four streams, two 64 lane FP32 vectors an instruction:
//   out[r, c] = scale * sum over s of sigmoid(a[r, s * H + c]) * b[r, s * H + c]
// tensors: a, b BF16 [4 * H, R]; third tensor unused; out BF16 [H, R]. srfs: mode (unused), H, scale.
// Grid {H / 128, R}: one index is 128 columns of one row.
//
// Same bytes as the one vector form (sigmoid by 2^n * p(r), then 1 / (1 + e) by two Newton steps):
// - each FP32 step keeps its rounding; only |a|, the clamp and n are formed another way, and those forms give the same
//   sigmoid bits for every one of the 65,536 BF16 inputs (kernels/tests/gated_mean4 runs them all).
// - the four streams are summed in the order 0, 1, 2, 3.
// No table lookup, no local memory.

#include "../common/tpc_math_safe.h"

#define EXP2_C0 1.00000005f
#define EXP2_C1 6.93127259e-01f
#define EXP2_C2 2.40222116e-01f
#define EXP2_C3 5.58755724e-02f
#define EXP2_C4 9.67077315e-03f
#define EXP_LOWEST (-87.33654022f)
#define ROUND_MAGIC 12582912.0f  // 1.5 * 2^23: adding it leaves round(t) in the low bits
#define RECIP_SEED 0x7EF127EA

// Two streams are worked at a time, in two parts: HEAD (loads to the reciprocal's seed) and TAIL (reciprocal, gate and
// sum). The tail of one pair runs beside the head of the next, so the waits of its dependent chain are filled.
#define PAIR(M) M(0) M(1)
// The other pair is next, one tile on once both are done.
#define NEXT_PAIR(i) \
  const int5 used##i = at##i; \
  at##i = other##i; \
  other##i = used##i + next;

#define LOAD(i) \
  const bfloat128 a##i = v_bf16_ld_tnsr_b(at##i, a_in, SW_L0CS); \
  const bfloat128 b##i = v_bf16_ld_tnsr_b(at##i, b_in, SW_L0CS); \
  NEXT_PAIR(i)
// low = -|a|. A NaN in a is put in b's place, so it reaches the sum.
#define NEG_ABS(i) \
  const bfloat128 low##i = (bfloat128)((short128)a##i | (short)0x8000); \
  const float128 m##i = v_convert_bf16_to_f32_all_b(low##i);
#define SCALE_LOG2(i) const float128 t##i = v_f32_mul_x2_b(m##i, TPC_LOG2E_F32, TPC_LOG2E_F32, 0);
#define ROUND_N(i) const float128 k##i = v_f32_add_x2_b(t##i, ROUND_MAGIC, ROUND_MAGIC, 0);
#define FLOAT_N(i) const float128 n##i = v_f32_add_x2_b(k##i, -ROUND_MAGIC, -ROUND_MAGIC, 0);
#define REST(i) const float128 r##i = v_f32_sub_x2_b(t##i, n##i.v1, n##i.v2, 0);
#define SQUARE(i) const float128 q##i = v_f32_mul_x2_b(r##i, r##i.v1, r##i.v2, 0);
#define POLY_LOW(i) \
  float128 hi##i = v_f32_madd_x2_vvsv_b(r##i, c3, EXP2_C2, c3, 0); \
  float128 lo##i = v_f32_madd_x2_vvsv_b(r##i, c1, EXP2_C0, c1, 0);
#define POLY_MID(i) hi##i = v_f32_mac_x2_b(q##i, EXP2_C4, EXP2_C4, hi##i, 0);
#define POLY_TOP(i) lo##i = v_f32_mac_x2_b(q##i, hi##i.v1, hi##i.v2, lo##i, 0);
#define EXP_HALF(i, v) \
  v_f32_sel_less_f32_b(m##i.v, EXP_LOWEST, 0.0f, \
                       (float64)v_i32_add_b((int64)lo##i.v, v_i32_shl_b((int64)k##i.v, 23)))
#define KEEP(i) \
  e##i = (float128){EXP_HALF(i, v1), EXP_HALF(i, v2)}; \
  sign##i = a##i; \
  in##i = v_bf16_sel_grt_u16_b((ushort128)low##i, (unsigned short)0xFF80, a##i, b##i);
#define HEAD \
  { \
    PAIR(LOAD) PAIR(NEG_ABS) PAIR(SCALE_LOG2) PAIR(ROUND_N) PAIR(FLOAT_N) PAIR(REST) \
    PAIR(SQUARE) PAIR(POLY_LOW) PAIR(POLY_MID) PAIR(POLY_TOP) PAIR(KEEP) PAIR(ONE_PLUS) \
  }

// d = 1 + e and the first guess of 1 / d
#define ONE_PLUS(i) \
  d##i = v_f32_add_x2_b(e##i, 1.0f, 1.0f, 0); \
  y##i = (float128){(float64)v_i32_sub_b((int64)RECIP_SEED, (int64)d##i.v1), \
                   (float64)v_i32_sub_b((int64)RECIP_SEED, (int64)d##i.v2)};
// y += y * (1 - d * y), the product rounded before the subtraction
#define NEWTON(i) \
  { \
    const float128 dy = v_f32_mul_x2_b(d##i, y##i.v1, y##i.v2, 0); \
    const float128 err = v_f32_sub_x2_b(dy, 1.0f, 1.0f, SW_NEG); \
    y##i = v_f32_mac_x2_b(y##i, err.v1, err.v2, y##i, 0); \
  }
#define GATE(i) \
  const float128 ey##i = v_f32_mul_x2_b(e##i, y##i.v1, y##i.v2, 0); \
  const float128 x##i = v_convert_bf16_to_f32_all_b(sign##i); \
  const float128 g##i = {v_f32_sel_geq_f32_b(x##i.v1, 0.0f, y##i.v1, ey##i.v1), \
                         v_f32_sel_geq_f32_b(x##i.v2, 0.0f, y##i.v2, ey##i.v2)};
#define ADD_STREAM(i) \
  const float128 v##i = v_convert_bf16_to_f32_all_b(in##i); \
  acc = v_f32_mac_x2_b(g##i, v##i.v1, v##i.v2, acc, 0);
#define TAIL \
  { PAIR(NEWTON) PAIR(NEWTON) PAIR(GATE) PAIR(ADD_STREAM) }

void main(tensor a_in, tensor b_in, tensor unused, tensor out, int mode, int width, float scale) {
  (void)unused;
  (void)mode;
  const int5 begin = get_index_space_offset();
  const int5 end = begin + get_index_space_size();
  const int tiles = end[0] - begin[0];
  const int first = begin[0] << 7;
  const int5 next = {128, 0, 0, 0, 0};
  const float64 c1 = EXP2_C1, c3 = EXP2_C3;
#pragma clang loop unroll(disable)
  for (int row = begin[1]; row < end[1]; ++row) {
    int5 at0 = {first, row, 0, 0, 0};
    int5 at1 = {first + width, row, 0, 0, 0};
    int5 other0 = {first + 2 * width, row, 0, 0, 0};
    int5 other1 = {first + 3 * width, row, 0, 0, 0};
    int5 to = at0;
    int5 step = {0, 0, 0, 0, 0};
    int5 other_step = next;
    float128 d0, d1, y0, y1, e0, e1, acc = {0.0f, 0.0f};
    bfloat128 sign0, sign1, in0, in1;
    HEAD
#pragma clang loop unroll(disable)
    for (int part = 0; part < 2 * tiles; ++part) {
      const _Bool second = (part & 1) != 0;
      TAIL
      HEAD  // the last one reads two tiles past this box, inside the streams, and is not used
      const float128 mean = v_f32_mul_x2_b(acc, scale, scale, 0);
      v_bf16_st_tnsr(to, out, convert_float128_to_bfloat128(mean, SW_RHNE), 0, second, 0);
      acc.v1 = v_f32_mov_b(0.0f, 0, acc.v1, second, 0);
      acc.v2 = v_f32_mov_b(0.0f, 0, acc.v2, second, 0);
      to = to + step;
      const int5 now = step;
      step = other_step;
      other_step = now;
    }
  }
}
