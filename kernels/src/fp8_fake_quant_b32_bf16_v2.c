// Banz F1 Engine: fp8_fake_quant_b32_bf16 with the block grid and the FP8 emit in BF16 (common/banz_block_grid.h).
//
// Same tensors, SRF, index space and bytes as fp8_fake_quant_b32_bf16.c (its head has the contract); loaded in its
// place by BANZ_TPC_VARIANTS=fp8_fake_quant_b32_bf16:fp8_fake_quant_b32_bf16_v2. Not the same bytes: a block that
// holds a NaN, whose max depends on the order of the elements in both.
// One loop serves every form: two rows side by side, four chunks of each a trip. A trip rounds its chunks while it
// loads the next ones and folds their maxima, so no step waits for another. A last single row, and an FP8 row of 3,104
// to 6,144 columns (it fills the VLM alone), is done twice.
#include "../common/banz_block_grid.h"
#include "../common/tpc_math_safe.h"

#define FQ_VLM_VECS 48  // chunks in the VLM: 12 KiB (< 16 KiB small_vlm ceiling), a row of 6,144 or two of 3,072
#define FQ_WRITE_BF16 1
#define FQ_WRITE_FP8 2

static __local__ bfloat128 g_fq_rows[FQ_VLM_VECS];

typedef struct {
  int first, chunks, width;  // the member's chunks [first, chunks) of a row and the row's width
  int form, cache;           // FQ_WRITE_*; the quantized rows wait in the VLM for their FP8 factor
  int second;                // where the second row starts in the VLM; 0: a trip's two rows are the same one
} fq_job;

typedef struct {
  int5 at;   // {0, d1, d2, d3}
  int flat;  // row of the FP8 outputs
} fq_place;

typedef struct {
  bgrid_vec4 x0, x1;  // four chunks of either row
  bfloat128 s0, s1;   // their folded block scales
} fq_trip;

typedef struct {
  bfloat128 a, b;  // largest magnitude so far of either row
} fq_tops;

// Chunk c of the row at `at`; 0 past the member's last chunk and past the row's last column.
static inline bfloat128 fq_load(tensor t, int5 at, const int c, const fq_job j) {
  at[0] = c << 7;
  const int left = j.width - at[0];
  if (c >= j.chunks) return (bfloat128)(bf16)0.0f;
  if (left >= 128) return v_bf16_ld_tnsr_b(at, t, SW_L0CS);
  return v_bf16_ld_tnsr_partial_b(at, t, (char)(left - 1), 0);
}

static inline void fq_store(tensor t, int5 at, const int c, const fq_job j, const bfloat128 v) {
  at[0] = c << 7;
  const int left = j.width - at[0];
  if (c >= j.chunks) return;
  if (left >= 128) {
    v_bf16_st_tnsr(at, t, v);
  } else {
    v_bf16_st_tnsr_partial(at, t, v, (char)(left - 1), 0);
  }
}

static inline bgrid_vec4 fq_load4(tensor t, int5 at, const int c, const fq_job j, const int full) {
  bgrid_vec4 x;
  if (!full) {
    return (bgrid_vec4){fq_load(t, at, c, j), fq_load(t, at, c + 1, j), fq_load(t, at, c + 2, j),
                        fq_load(t, at, c + 3, j)};
  }
  at[0] = c << 7;
  x.a = v_bf16_ld_tnsr_b(at, t, SW_L0CS);
  at[0] += 128;
  x.b = v_bf16_ld_tnsr_b(at, t, SW_L0CS);
  at[0] += 128;
  x.c = v_bf16_ld_tnsr_b(at, t, SW_L0CS);
  at[0] += 128;
  x.d = v_bf16_ld_tnsr_b(at, t, SW_L0CS);
  return x;
}

static inline void fq_store4(tensor t, int5 at, const int c, const fq_job j, const int full, const bgrid_vec4 v) {
  if (!full) {
    fq_store(t, at, c, j, v.a);
    fq_store(t, at, c + 1, j, v.b);
    fq_store(t, at, c + 2, j, v.c);
    fq_store(t, at, c + 3, j, v.d);
    return;
  }
  at[0] = c << 7;
  v_bf16_st_tnsr(at, t, v.a);
  at[0] += 128;
  v_bf16_st_tnsr(at, t, v.b);
  at[0] += 128;
  v_bf16_st_tnsr(at, t, v.c);
  at[0] += 128;
  v_bf16_st_tnsr(at, t, v.d);
}

static inline fq_trip fq_read(tensor t, const fq_place r0, const fq_place r1, const int c, const fq_job j,
                              const int full, const bgrid_luts l) {
  fq_trip k;
  k.x0 = fq_load4(t, r0.at, c, j, full);
  k.x1 = fq_load4(t, r1.at, c, j, full);
  k.s0 = bgrid_scales(k.x0, l);
  k.s1 = bgrid_scales(k.x1, l);
  return k;
}

static inline void fq_keep(const int c, const bgrid_vec4 v) {
  g_fq_rows[c] = v.a;
  g_fq_rows[c + 1] = v.b;
  g_fq_rows[c + 2] = v.c;
  g_fq_rows[c + 3] = v.d;
}

static inline fq_tops fq_write(tensor output, const fq_place r0, const fq_place r1, const int c, const fq_job j,
                               const int full, const fq_trip k, fq_tops top, const bgrid_luts l) {
  const int clamp = j.form & FQ_WRITE_BF16;
  const bgrid_vec4 q0 = bgrid_round4(k.x0, k.s0, clamp, l), q1 = bgrid_round4(k.x1, k.s1, clamp, l);
  if (j.form & FQ_WRITE_BF16) {
    fq_store4(output, r0.at, c, j, full, bgrid_sign4(q0, k.x0));
    fq_store4(output, r1.at, c, j, full, bgrid_sign4(q1, k.x1));
  }
  if (j.form & FQ_WRITE_FP8) {
    const bgrid_vec4 f0 = bgrid_finite4(q0, k.x0), f1 = bgrid_finite4(q1, k.x1);
    if (j.cache) {
      fq_keep(c, f0);
      fq_keep(j.second + c, f1);
    }
    top.a = bgrid_absmax4(top.a, f0);
    top.b = bgrid_absmax4(top.b, f1);
  }
  return top;
}

// Trips of whole chunks: [first, end), end - first a multiple of 4.
static inline fq_tops fq_whole(tensor input, tensor output, const fq_place r0, const fq_place r1, const int end,
                               const fq_job j, const bgrid_luts l) {
  fq_tops top = {(bfloat128)(bf16)0.0f, (bfloat128)(bf16)0.0f};
  if (end <= j.first) return top;
  fq_trip k = fq_read(input, r0, r1, j.first, j, 1, l);
  int c = j.first;
  #pragma clang loop unroll(disable)
  for (; c + 4 < end; c += 4) {
    const fq_trip next = fq_read(input, r0, r1, c + 4, j, 1, l);
    top = fq_write(output, r0, r1, c, j, 1, k, top, l);
    k = next;
  }
  return fq_write(output, r0, r1, c, j, 1, k, top, l);
}

// The block grid of two rows: BF16 store, or for the FP8 forms the finite rows and their largest magnitudes. The forms
// a step runs (BF16; FP8 from the VLM) have whole trips of their own, the rest takes the loop for part rows.
static inline fq_tops fq_grid(tensor input, tensor output, const fq_place r0, const fq_place r1, const fq_job j,
                              const bgrid_luts l) {
  const int n = s_i32_max(s_i32_min(j.chunks, j.width >> 7) - j.first, 0);
  const int whole = j.first + ((n >> 2) << 2);
  fq_job fixed = j;
  fq_tops top = {(bfloat128)(bf16)0.0f, (bfloat128)(bf16)0.0f};
  int c = j.first;
  if (j.form == FQ_WRITE_BF16) {
    fixed.form = FQ_WRITE_BF16;
    fixed.cache = 0;
    top = fq_whole(input, output, r0, r1, whole, fixed, l);
    c = whole;
  } else if (j.form == FQ_WRITE_FP8 && j.cache) {
    fixed.form = FQ_WRITE_FP8;
    fixed.cache = 1;
    top = fq_whole(input, output, r0, r1, whole, fixed, l);
    c = whole;
  }
  #pragma clang loop unroll(disable)
  for (; c < j.chunks; c += 4) {
    top = fq_write(output, r0, r1, c, j, 0, fq_read(input, r0, r1, c, j, 0, l), top, l);
  }
  return top;
}

// Largest magnitude of row 0 in every lane of v1, of row 1 in every lane of v2.
static inline float128 fq_row_max(const fq_tops top, const bgrid_luts l) {
  bfloat128 x = bgrid_fold2(top.a, top.b, l.x1, l.odd);
  x = bgrid_fold(bgrid_fold(bgrid_fold(x, l.x2), l.x4), l.x8);
  x = v_bf16_max_b(x, v_bf16_mov_group_b(x, 0xFFFFFFFFu, BGRID_SWAP_GRP, x));
  x = v_bf16_max_b(x, v_bf16_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), x));
  x = v_bf16_max_b(x, v_bf16_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), x));
  return v_convert_bf16_to_f32_all_b(x);
}

static inline bgrid_factor fq_scale_row(tensor out_f8_sc, const int flat, const float64 row_max) {
  const float64 sc = v_f32_max_b(row_max, 1.0e-30f) * (1.0f / 240.0f);
  v_f32_st_tnsr_partial((int5){flat, 0, 0, 0, 0}, out_f8_sc, sc, 0, 0, 0);
  return bgrid_emit_factor(row_max, tpc_rcp_nonneg_f32(sc));
}

static inline void fq_store_f8(tensor out_f8, const int col, const int flat, const int width, const minifloat256 v) {
  const int5 at = {col, flat, 0, 0, 0};
  if (width - col >= 256) {
    v_f8_st_tnsr(at, out_f8, v, 0);
  } else {
    v_f8_st_tnsr_partial(at, out_f8, v, (char)(width - col - 1), 0, 0);
  }
}

static inline void fq_emit_cached(tensor out_f8, const int flat0, const int flat1, const int width,
                                  const int second, const bgrid_factor f0, const bgrid_factor f1) {
  int5 a0 = {0, flat0, 0, 0, 0}, a1 = {0, flat1, 0, 0, 0};
  int i = 0;
  #pragma clang loop unroll(disable)
  for (; (i << 7) + 512 <= width; i += 4) {
    const int k = second + i;
    const bfloat128 x0 = g_fq_rows[i], x1 = g_fq_rows[i + 1], x2 = g_fq_rows[i + 2], x3 = g_fq_rows[i + 3];
    const bfloat128 y0 = g_fq_rows[k], y1 = g_fq_rows[k + 1], y2 = g_fq_rows[k + 2], y3 = g_fq_rows[k + 3];
    const minifloat256 p0 = bgrid_codes(x0, x1, f0), p1 = bgrid_codes(x2, x3, f0);
    const minifloat256 q0 = bgrid_codes(y0, y1, f1), q1 = bgrid_codes(y2, y3, f1);
    v_f8_st_tnsr(a0, out_f8, p0, 0);
    v_f8_st_tnsr(a1, out_f8, q0, 0);
    a0[0] += 256;
    a1[0] += 256;
    v_f8_st_tnsr(a0, out_f8, p1, 0);
    v_f8_st_tnsr(a1, out_f8, q1, 0);
    a0[0] += 256;
    a1[0] += 256;
  }
  #pragma clang loop unroll(disable)
  for (; (i << 7) < width; i += 2) {
    const int k = second + i;
    fq_store_f8(out_f8, i << 7, flat0, width, bgrid_codes(g_fq_rows[i], g_fq_rows[i + 1], f0));
    fq_store_f8(out_f8, i << 7, flat1, width, bgrid_codes(g_fq_rows[k], g_fq_rows[k + 1], f1));
  }
}

// Rows wider than the VLM cache: a second read, of the BF16 output when it was written (it may lie on the input). That
// one is on its grid and stays as it is: a block that overflowed to infinity would not survive a second rounding.
static inline void fq_emit_stream(tensor input, tensor output, tensor out_f8, const fq_place r, const fq_job j,
                                  const bgrid_factor f, const bgrid_luts l) {
  #pragma clang loop unroll(disable)
  for (int c = 0; c < j.chunks; c += 4) {
    const int done = j.form & FQ_WRITE_BF16;
    const bgrid_vec4 x = done ? fq_load4(output, r.at, c, j, 0) : fq_load4(input, r.at, c, j, 0);
    const bgrid_vec4 q = bgrid_finite4(done ? bgrid_abs4(x) : bgrid_round4(x, bgrid_scales(x, l), 0, l), x);
    const int col = c << 7;
    fq_store_f8(out_f8, col, r.flat, j.width, bgrid_codes(q.a, q.b, f));
    if (col + 256 < j.width) fq_store_f8(out_f8, col + 256, r.flat, j.width, bgrid_codes(q.c, q.d, f));
  }
}

static inline void fq_two_rows(tensor input, tensor output, tensor out_f8, tensor out_f8_sc, const fq_place r0,
                               const fq_place r1, const fq_job j, const bgrid_luts l) {
  const fq_tops top = fq_grid(input, output, r0, r1, j, l);
  if (!(j.form & FQ_WRITE_FP8)) return;
  const float128 m = fq_row_max(top, l);
  const bgrid_factor f0 = fq_scale_row(out_f8_sc, r0.flat, m.v1), f1 = fq_scale_row(out_f8_sc, r1.flat, m.v2);
  if (j.cache) {
    fq_emit_cached(out_f8, r0.flat, r1.flat, j.width, j.second, f0, f1);
    return;
  }
  #pragma clang loop unroll(disable)
  for (int k = 0; k < 2; ++k) {
    fq_emit_stream(input, output, out_f8, k ? r1 : r0, j, k ? f1 : f0, l);
  }
}

static inline int fq_form(const int scale_fmt) {
  if (scale_fmt == 0) return FQ_WRITE_BF16;
  if (scale_fmt == 8) return FQ_WRITE_BF16 | FQ_WRITE_FP8;
  return scale_fmt == 24 ? FQ_WRITE_FP8 : 0;
}

static inline int fq_same_dims(tensor a, tensor b) {
  int same = 1;
  #pragma clang loop unroll(full)
  for (int d = 0; d < 4; ++d) same &= (int)((int)get_dim_size(a, d) == (int)get_dim_size(b, d));
  return same;
}

// The next row of the member's box after r: dim 1 first, then 2, then 3.
static inline fq_place fq_next(fq_place r, const int5 begin, const int5 end, const int d1, const int d2) {
  r.at[1] += 1;
  if (r.at[1] >= end[1]) {
    r.at[1] = begin[1];
    r.at[2] += 1;
    if (r.at[2] >= end[2]) {
      r.at[2] = begin[2];
      r.at[3] += 1;
    }
  }
  r.flat = r.at[1] + (r.at[2] + r.at[3] * d2) * d1;
  return r;
}

void main(tensor input, tensor output, tensor out_f8, tensor out_f8_sc, int scale_fmt) {
  const int width = get_dim_size(input, 0), form = fq_form(scale_fmt);
  if (form == 0 || width <= 0 || (width & 31) != 0 || !fq_same_dims(input, output)) return;
  const int d1 = get_dim_size(input, 1), d2 = get_dim_size(input, 2), d3 = get_dim_size(input, 3);
  const int5 begin = get_index_space_offset();
  int5 end = begin + get_index_space_size();
  const int chunks = (width + 127) >> 7;
  // The FP8 forms need whole rows a member and room for every row in both FP8 outputs.
  const int f8_ok = begin[0] == 0 && end[0] >= chunks && (int)get_dim_size(out_f8, 0) >= width &&
                    (int)get_dim_size(out_f8, 1) >= d1 * d2 * d3 && (int)get_dim_size(out_f8_sc, 0) >= d1 * d2 * d3;
  if ((form & FQ_WRITE_FP8) && !f8_ok) return;
  end[1] = s_i32_min(end[1], d1);
  end[2] = s_i32_min(end[2], d2);
  end[3] = s_i32_min(end[3], d3);
  if (begin[1] >= end[1] || begin[2] >= end[2]) return;
  const int rows = (end[1] - begin[1]) * (end[2] - begin[2]) * (end[3] - begin[3]);
  const int cache = (form & FQ_WRITE_FP8) && width <= FQ_VLM_VECS * 128;
  const int pairs = !cache || width <= FQ_VLM_VECS * 64;
  const fq_job j = {begin[0], s_i32_min(end[0], chunks), width, form, cache, pairs ? FQ_VLM_VECS / 2 : 0};
  const bgrid_luts l = bgrid_make_luts();
  fq_place r = {{0, begin[1], begin[2], begin[3], 0}, begin[1] + (begin[2] + begin[3] * d2) * d1};
  #pragma clang loop unroll(disable)
  for (int i = 0; i < rows; i += 1 + pairs) {
#ifdef FQ_FAULT_LAST_ROW
    if (i + 1 == rows) return;  // planted fault: an odd last row is left out
#endif
    const fq_place r1 = (pairs && i + 1 < rows) ? fq_next(r, begin, end, d1, d2) : r;
    fq_two_rows(input, output, out_f8, out_f8_sc, r, r1, j, l);
    r = fq_next(r1, begin, end, d1, d2);
  }
}
