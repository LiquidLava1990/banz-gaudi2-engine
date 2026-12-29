// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: CompactMoE MXFP4 -> FP8_143 SRAM unpack with scaled-LUT hot paths
// (`banz_dsv4_mxfp4_unpack_sram_f8_slut.c`).
//
// Same ABI, launch geometry, modes and output bytes as `banz_dsv4_mxfp4_unpack_sram_f8_fast_swz.c`.
// Only the two hot cases change: SWZ-0x100 single or dual launches whose box covers all of K = 5120
// (W13) or K = 2304 (W2). They run the scaled-LUT column loops of `banz_dsv4_deq_ep4_slut_impl.h`
// (one LUT convert per tile pair, then one shuffle per tile; method in `banz_dsv4_f8_unpack_slut.h`).
// Every other launch (Mode 0, Mode 2, the K = 576 tail, partial K boxes, bad dims) runs the live
// kernel's own main(), included below under internal linkage, so those paths stay byte for byte.
// SLUT_HALF 0: full 256 B stores (slut). The kernels lane builds the same file with -DSLUT_HALF=1
// (128 B half stores, no group moves: slut_half) into its own ELF dir under the same name.
// SLUT_LU=1 (banz_dsv4_mxfp4_unpack_sram_f8_slut_lu.c, BANZ_DSV41_CM_SLUT_LU=1): the hot paths write K permuted
// inside every 256 tile (banz_dsv4_deq_ep4_slut_impl.h). Mode 0 (channel scales, no weight bytes) still runs
// the live main; every other launch that is not hot fills its box with FP8 NaN (cm_lu_refuse) instead of
// natural-order weights, so a launch the host checks missed gives NaN rows, never near-right numbers.
#ifndef SLUT_HALF
#define SLUT_HALF 0
#endif
#include "banz_dsv4_deq_ep4_slut_impl.h"

static void cm_live_main(tensor in_packed_w, tensor in_scales, tensor out_sram_f8, tensor t_c_code,
                         tensor t_c_scale, tensor in_packed_w3, tensor in_scales3, tensor out_sram_f8_w3,
                         tensor t_c_code3, int num_tiles_k, int num_cols_n, int mode);
#define main cm_live_main
#include "banz_dsv4_mxfp4_unpack_sram_f8_fast_swz.c"
#undef main

// The live kernel's dimension checks for one weight set of a whole-K hot launch (no 64-wide tail).
static inline int cm_slut_dims_ok(tensor w, tensor s, tensor o, tensor cc, const unsigned int tk,
                                  const unsigned int nc) {
  return get_dim_size(w, 0) == (tk << 7u) && get_dim_size(w, 1) >= nc &&
         get_dim_size(s, 0) >= (tk << 3u) && get_dim_size(s, 1) >= nc &&
         get_dim_size(o, 0) >= (tk << 8u) && get_dim_size(o, 1) >= nc && get_dim_size(cc, 0) >= nc;
}

// Scaled-LUT unpack of columns [beg, end) of one weight set; tiles_k is 20 or 9.
static inline void cm_slut_columns(tensor w, tensor s, tensor cc, tensor o, const int beg, const int end,
                                   const int tiles_k) {
  if (beg >= end) return;
  const uchar256 lid = read_lane_id_1b_b();
  const uchar256 lut = f8u_build_signed_e2m1_lut(lid);
  const uchar256 tbl = slut_pot_table(lid);
#if SLUT_LU
  const uchar256 ix0 = slut_lu_ix(lid, 0u);
  const uchar256 ix1 = slut_lu_ix(lid, 1u);
  const uchar256 sl0 = slut_lu_slots(lid, 0u);
  const uchar256 sl1 = slut_lu_slots(lid, 1u);
  const uchar256 sl2 = slut_lu_slots(lid, 2u);
  const uchar256 sl3 = slut_lu_slots(lid, 3u);
  if (tiles_k == 20) {
    slut_lu_k5120(w, s, cc, o, beg, end, end, 1, 0, 0, 0, 0, lut, tbl, ix0, ix1, sl0, sl1, sl2, sl3);
  } else {
    slut_lu_k2304(w, s, cc, o, beg, end, end, 1, 0, 0, 0, 0, lut, tbl, ix0, ix1, sl0, sl1, sl2, sl3);
  }
#else
  const uchar256 ixl = SLUT_IXL(lid);
  const uchar256 ixh = SLUT_IXH(lid);
  const uchar256 sl0 = SLUT_SLOTS(lid, 0u);
  const uchar256 sl1 = SLUT_SLOTS(lid, 1u);
  const uchar256 sl2 = SLUT_SLOTS(lid, 2u);
  const uchar256 sl3 = SLUT_SLOTS(lid, 3u);
  if (tiles_k == 20) {
    slut_unpack_k5120(w, s, cc, o, beg, end, end, 1, 0, 0, 0, 0, lut, tbl, ixl, ixh, sl0, sl1, sl2, sl3);
  } else {
    slut_unpack_k2304(w, s, cc, o, beg, end, end, 1, 0, 0, 0, 0, lut, tbl, ixl, ixh, sl0, sl1, sl2, sl3);
  }
#endif
}

// Runs a hot launch and returns 1, or returns 0 without touching memory (the live main runs instead).
static inline int cm_slut_hot(tensor in_packed_w, tensor in_scales, tensor out_sram_f8, tensor t_c_code,
                              tensor in_packed_w3, tensor in_scales3, tensor out_sram_f8_w3, tensor t_c_code3,
                              const int num_tiles_k, const int num_cols_n, const int mode) {
  const int is_dual = (mode == 3 || mode == 0x103) ? 1 : 0;
  if (!is_dual && mode != 1 && mode != 0x101) return 0;
  const int tiles_k = (num_tiles_k > 0) ? num_tiles_k : ((int)get_dim_size(in_packed_w, 0) >> 7);
  const int cols_n  = (num_cols_n > 0) ? num_cols_n : (int)get_dim_size(in_packed_w, 1);
  if ((tiles_k != 20 && tiles_k != 9) || cols_n <= 0 || cols_n > 0x3FFFFFFF) return 0;
  const unsigned int tk = (unsigned int)tiles_k, nc = (unsigned int)cols_n;
  if (!cm_slut_dims_ok(in_packed_w, in_scales, out_sram_f8, t_c_code, tk, nc)) return 0;
  if (is_dual && !cm_slut_dims_ok(in_packed_w3, in_scales3, out_sram_f8_w3, t_c_code3, tk, nc)) return 0;

  const int5 idx_start = get_index_space_offset();
  const int5 idx_end   = idx_start + get_index_space_size();
  if (idx_start[0] > 0 || idx_end[0] < tiles_k) return 0;
  const int n_begin = s_i32_max(idx_start[1], 0);
  const int n_end   = s_i32_min(idx_end[1], is_dual ? (cols_n << 1) : cols_n);
  cm_slut_columns(in_packed_w, in_scales, t_c_code, out_sram_f8, n_begin, s_i32_min(n_end, cols_n), tiles_k);
  if (is_dual) {
    cm_slut_columns(in_packed_w3, in_scales3, t_c_code3, out_sram_f8_w3, s_i32_max(n_begin - cols_n, 0),
                    s_i32_min(n_end - cols_n, cols_n), tiles_k);
  }
  return 1;
}

#if SLUT_LU
// FP8_143 NaN into every tile of the launch box: column n of a dual launch at or past cols_n is w3's.
static inline void cm_lu_refuse(tensor o, tensor o3, const int dual, const int cols_n) {
  const int5 b = get_index_space_offset();
  const int5 e = b + get_index_space_size();
  const minifloat256 nan8 = (minifloat256)((uchar256)(unsigned char)0x7Fu);
  #pragma clang loop unroll(disable)
  for (int n = b[1]; n < e[1]; ++n) {
    const int w3 = dual && n >= cols_n;
    #pragma clang loop unroll(disable)
    for (int t = b[0]; t < e[0]; ++t) {
      if (w3) {
        v_f8_st_tnsr((int5){t << 8, n - cols_n, 0, 0, 0}, o3, nan8, 0);
      } else {
        v_f8_st_tnsr((int5){t << 8, n, 0, 0, 0}, o, nan8, 0);
      }
    }
  }
}
#endif

void main(tensor in_packed_w,
          tensor in_scales,
          tensor out_sram_f8,
          tensor t_c_code,
          tensor t_c_scale,
          tensor in_packed_w3,
          tensor in_scales3,
          tensor out_sram_f8_w3,
          tensor t_c_code3,
          int num_tiles_k,
          int num_cols_n,
          int mode) {
  if (cm_slut_hot(in_packed_w, in_scales, out_sram_f8, t_c_code, in_packed_w3, in_scales3, out_sram_f8_w3,
                  t_c_code3, num_tiles_k, num_cols_n, mode)) {
    return;
  }
#if SLUT_LU
  if (mode != 0) {
    const int cols_n = (num_cols_n > 0) ? num_cols_n : (int)get_dim_size(in_packed_w, 1);
    cm_lu_refuse(out_sram_f8, out_sram_f8_w3, (mode == 3 || mode == 0x103) ? 1 : 0, cols_n);
    return;
  }
#endif
  cm_live_main(in_packed_w, in_scales, out_sram_f8, t_c_code, t_c_scale, in_packed_w3, in_scales3,
               out_sram_f8_w3, t_c_code3, num_tiles_k, num_cols_n, mode);
}
