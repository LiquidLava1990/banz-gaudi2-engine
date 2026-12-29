// SPDX-License-Identifier: Apache-2.0
#ifndef BANZ_DSV4_DEQ_EP4_COMMON_H
#define BANZ_DSV4_DEQ_EP4_COMMON_H
// Shared frame of the scaled-LUT DeepSeek V4.1 EP4 ping-pong MXFP4 -> FP8_143 SRAM dequantizers:
// dynamic expert batch from exp_meta, 24-TPC block split, 4D strided weights, and the generic
// any-K (multiple of 64) SWZ-0x100 path. Same contract and same bytes as the frame of
// banz_dsv4_mxfp4_deq_ep4_fast_swz_f8.c, which stays untouched so the live kernel keeps its ELF.

#include "banz_dsv4_f8_unpack_fast.h"

#define EP4FS_N_TPCS 24
#define EP4FS_MAX_B  8

static inline int ep4fs_div24(const int x) {
  const int q = x >> 3;
  return (int)(((unsigned int)q * 21846u) >> 16u);
}

// Generic arbitrary-K (multiple of 64) 4D-strided SWZ-0x100 column range.
static inline void ep4fs_unpack_swz_general(tensor t_w_packed, tensor t_w_scales, tensor t_w_ccode,
                                            tensor t_out_sram, const int col_beg, const int col_end,
                                            const int n_part_cols, const int n_parts,
                                            const int e_w, const int e_s, const int e_c, const int side,
                                            const int k_dim, const uchar256 lut, const uchar256 blk_id) {
  const int n_tiles    = k_dim >> 8;
  const int has_tail64 = ((k_dim & 255) == 64) ? 1 : 0;

  #pragma clang loop unroll(disable)
  for (int n = col_beg; n < col_end; ++n) {
    const int part = (n_parts > 1 && n >= n_part_cols) ? 1 : 0;
    const int cn   = part ? (n - n_part_cols) : n;

    const unsigned char cc_b = s_u8_ld_g(gen_addr((int5){n, e_c, 0, 0, 0}, t_w_ccode));
    const uchar256 cc_vec = (uchar256)cc_b;
    int5 cp = {0, cn, part, e_w, 0};
    int5 cs = {0, cn, part, e_s, 0};
    int5 co = {0, n,  side, 0,   0};
    int tile = 0;
    #pragma clang loop unroll(disable)
    while (tile < n_tiles) {
      const int rem  = n_tiles - tile;
      const int take = (rem >= 8) ? 8 : rem;
      const uchar256 raw_sc = v_u8_ld_tnsr_partial_b(cs, t_w_scales, (char)((take << 3) - 1), 0, 0);
      cs[0] += (take << 3);
      const uchar256 sc_all = f8u_make_pot_scales(cc_vec, raw_sc);
      const uchar256 sc_dg  = v_u8_mov_dual_group_all_b(sc_all, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
      uchar256 ix = blk_id;
      #pragma clang loop unroll(disable)
      for (int s = 0; s < take; ++s) {
        const uchar256 bh = v_u8_ld_tnsr_partial_b(cp, t_w_packed, 127, 0, 0);
        cp[0] += 128;
        const uchar256 s0 = v_u8_shuffle_b(sc_dg, ix, 0, sc_dg);
        ix = v_u8_add_b(ix, (unsigned char)8u);
        v_f8_st_tnsr(co, t_out_sram, f8u_convert_swz_half(bh, s0, lut), 0);
        co[0] += 256;
      }
      tile += take;
    }
    if (has_tail64) {
      const uchar256 raw_sc = v_u8_ld_tnsr_partial_b(cs, t_w_scales, 1, 0, 0);
      const uchar256 sc_all = f8u_make_pot_scales(cc_vec, raw_sc);
      const uchar256 sc_dg  = v_u8_mov_dual_group_all_b(sc_all, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
      const uchar256 u_lin  = v_u8_ld_tnsr_b(cp, t_w_packed, F8U_LD_LIN4);
      const uchar256 s0     = v_u8_shuffle_b(sc_dg, blk_id, 0, sc_dg);
      v_f8_st_tnsr_partial(co, t_out_sram, f8u_convert_tile(u_lin, s0, lut), 63, 0, 0);
    }
  }
}

// Batch size clamp of one launch: SRF batch_B within [1, EP4FS_MAX_B] and the output's slot count.
static inline int ep4fs_batch(tensor t_out_sram, const int batch_B) {
  const int out_b = get_dim_size(t_out_sram, 2);
  const int B = (batch_B > EP4FS_MAX_B) ? EP4FS_MAX_B : ((batch_B < 1) ? 1 : batch_B);
  return (out_b > 0 && B > out_b) ? out_b : B;
}

// Valid slots of the dynamic expert batch: expert ids >= 0 in exp_meta[slot_base .. slot_base + B).
// A macro because TPC-C cannot pass function-scope arrays to a helper (address space mismatch).
#define EP4FS_VALID_SLOTS(T_META, SLOT_BASE, B, E_TAB, S_TAB, N_VALID)                              \
  do {                                                                                              \
    const int _lim = get_dim_size((T_META), 0);                                                     \
    _Pragma("clang loop unroll(disable)")                                                           \
    for (int _b = 0; _b < (B); ++_b) {                                                              \
      const int _idx = (SLOT_BASE) + _b;                                                            \
      if (_idx < 0 || _idx >= _lim) break;                                                          \
      const int _e = s_i32_ld_g(gen_addr((int5){_idx, 0, 0, 0, 0}, (T_META)));                      \
      if (_e >= 0) {                                                                                \
        (E_TAB)[(N_VALID)] = _e;                                                                    \
        (S_TAB)[(N_VALID)] = _b;                                                                    \
        ++(N_VALID);                                                                                \
      }                                                                                             \
    }                                                                                               \
  } while (0)

// The columns of a K without a hot loop; a kernel whose hot loops write another K order puts its refusal here.
#ifndef EP4FS_OTHER_K
#define EP4FS_OTHER_K                                                                               \
  ep4fs_unpack_swz_general(t_w_packed, t_w_scales, t_w_ccode, t_out_sram, col_beg, col_end,         \
                           n_part_cols, n_parts, e_w, e_s, e_c, side, k_dim, lut, blk_id)
#endif

// Runs every (expert, column block) range of this TPC's share, split exactly like the live kernel.
// Expects in scope: the five tensors, e_tab, s_tab, n_valid, n_blks, blk_shift, total_blks,
// n_part_cols, n_parts, k_dim, multi_ew, multi_es, multi_ec, lut, blk_id. HOT5120 / HOT2304 are the
// K=5120 and K=2304 calls; any other K takes EP4FS_OTHER_K.
#define EP4FS_RUN_BLOCKS(HOT5120, HOT2304)                                                          \
  do {                                                                                              \
    const int5 _st = get_index_space_offset();                                                      \
    const int5 _en = _st + get_index_space_size();                                                  \
    const int _tid_end = s_i32_min(_en[0], EP4FS_N_TPCS);                                           \
    _Pragma("clang loop unroll(disable)")                                                           \
    for (int tid = _st[0]; tid < _tid_end; ++tid) {                                                 \
      const int u_beg = ep4fs_div24(tid * total_blks);                                              \
      const int u_end = (tid + 1 == EP4FS_N_TPCS) ? total_blks : ep4fs_div24((tid + 1) * total_blks); \
      int vi = 0;                                                                                   \
      int blk = u_beg;                                                                              \
      _Pragma("clang loop unroll(disable)")                                                         \
      while (blk >= n_blks) { blk -= n_blks; ++vi; }                                                \
      int rem = u_end - u_beg;                                                                      \
      _Pragma("clang loop unroll(disable)")                                                         \
      while (rem > 0 && vi < n_valid) {                                                             \
        const int take    = (rem < n_blks - blk) ? rem : (n_blks - blk);                            \
        const int col_beg = blk << blk_shift;                                                       \
        const int col_end = (blk + take) << blk_shift;                                              \
        const int side    = s_tab[vi];                                                              \
        const int e_w     = multi_ew ? e_tab[vi] : 0;                                               \
        const int e_s     = multi_es ? e_tab[vi] : 0;                                               \
        const int e_c     = multi_ec ? e_tab[vi] : 0;                                               \
        if (k_dim == 5120) {                                                                        \
          HOT5120;                                                                                  \
        } else if (k_dim == 2304) {                                                                 \
          HOT2304;                                                                                  \
        } else {                                                                                    \
          EP4FS_OTHER_K;                                                                            \
        }                                                                                           \
        rem -= take;                                                                                \
        blk = 0;                                                                                    \
        ++vi;                                                                                       \
      }                                                                                             \
    }                                                                                               \
  } while (0)

#endif  // BANZ_DSV4_DEQ_EP4_COMMON_H
