// SPDX-License-Identifier: Apache-2.0
// Hot paths of the scaled-LUT EP4 dequantizers (included once per kernel; SLUT_HALF selects the
// store layout: 0 = full 256 B tiles via group moves, 1 = 128 B low/high stores, no group moves).
//
// Both column loops are software pipelined: the scale vector and the first two packed loads of
// column n + 1 are issued inside column n, so a column starts on ready data instead of waiting on
// the load -> scale -> replicate chain. The last column reloads itself (in range, never stored).
#ifndef SLUT_HALF
#error "define SLUT_HALF (0 or 1) before including banz_dsv4_deq_ep4_slut_impl.h"
#endif

#if defined(SLUT_LU) && SLUT_LU  // no natural-order bytes beside K-permuted ones: any other K comes out as FP8 NaN
#define EP4FS_OTHER_K slut_lu_refuse(t_out_sram, col_beg, col_end, side, k_dim)
#endif
#include "banz_dsv4_deq_ep4_common.h"
#include "banz_dsv4_f8_unpack_slut.h"

#if SLUT_HALF
#define SLUT_PAIR(B, SRC, SLOTS) SLUT_PAIR_HALF(B, SRC, SLOTS, lut, ixl, ixh, t_out_sram, co)
#define SLUT_SLOTS(LID, Q)       slut_half_slots((LID), (Q))
#define SLUT_IXL(LID)            (slut_group_bit(LID) | (unsigned char)0x80u)
#define SLUT_IXH(LID)            (slut_group_bit(LID) | (unsigned char)0x90u)
#else
#define SLUT_PAIR(B, SRC, SLOTS) SLUT_PAIR_FULL(B, SRC, SLOTS, lut, ixl, t_out_sram, co)
#define SLUT_SLOTS(LID, Q)       slut_full_slots((LID), (Q))
#define SLUT_IXL(LID)            slut_full_index_bits(LID)
#define SLUT_IXH(LID)            slut_full_index_bits(LID)
#endif

// Load coordinate of output column N in a [K/x, part_cols, parts, E] weight or scale tensor.
// SLUT_ONE_PART=1 (the EP4 LU loops, SLUT_LU_RUN): the caller cuts its columns at the part edge and hands each run its
// own part (n_parts) and that part's first column (n_part_cols). The part and the expert then stay the same over the
// loop, and written this way the compiler sets them once before it: 14 to 18 bundles a column less (simulator).
#ifndef SLUT_ONE_PART
#define SLUT_ONE_PART 0
#endif
static inline int5 slut_col(const int n, const int n_part_cols, const int n_parts, const int e) {
#if SLUT_ONE_PART
  int5 at = {0, 0, n_parts, e, 0};
  at[1] = n - n_part_cols;
  return at;
#else
  const int part = (n_parts > 1 && n >= n_part_cols) ? 1 : 0;
  return (int5){0, part ? (n - n_part_cols) : n, part, e, 0};
#endif
}

// SLUT_CC_VEC (engine lane bench copy, speed4 2026-12-22): how the column code is read.
//   0: one scalar global read (live);
//   1: one vector global read (v_u8_ld_g puts the byte in all 256 lanes; same value, same bytes out);
//   2: no read at all, the code is computed from the column number (timing only, wrong bytes).
#ifndef SLUT_CC_VEC
#define SLUT_CC_VEC 0
#endif
#if SLUT_CC_VEC == 1
typedef uchar256 slut_cc_t;
static inline uchar256 slut_ccode(tensor t_w_ccode, const int c, const int e_c) {
  return v_u8_ld_g(gen_addr((int5){c, e_c, 0, 0, 0}, t_w_ccode));
}
#elif SLUT_CC_VEC == 2
typedef unsigned char slut_cc_t;
static inline unsigned char slut_ccode(tensor t_w_ccode, const int c, const int e_c) {
  (void)t_w_ccode;
  return (unsigned char)((c + e_c) & 3);
}
#else
typedef unsigned char slut_cc_t;
// Column code of column C (one scalar global read).
static inline unsigned char slut_ccode(tensor t_w_ccode, const int c, const int e_c) {
  return s_u8_ld_g(gen_addr((int5){c, e_c, 0, 0, 0}, t_w_ccode));
}
#endif

// FP8 block scales of column N for its column code CC_B (one 256 B load; lanes past K/32 hold
// padding and are never read).
static inline uchar256 slut_col_scales(tensor t_w_scales, const slut_cc_t cc_b, const int n,
                                       const int n_part_cols, const int n_parts, const int e_s,
                                       const uchar256 tbl) {
  const uchar256 raw = v_u8_ld_tnsr_b(slut_col(n, n_part_cols, n_parts, e_s), t_w_scales, 0);
  return slut_pot_scales((uchar256)cc_b, raw, tbl);
}

// SLUT_CC_AHEAD 1 reads each column's code one loop trip early (two columns ahead), so the read
// overlaps a whole column. The card stalls about 27 cycles on a scalar global read the simulator
// does not time (web GW_HW_TPC_CODEGEN_TRAPS item 2); read in the same trip, the code reached its
// first use 17 bundles later. The broadcast of this column's code comes before the next read, so
// both live in one scalar register (no copy right after the read). 0 keeps the old order and bytes.
#ifndef SLUT_CC_AHEAD
#define SLUT_CC_AHEAD 0
#endif
#if SLUT_CC_AHEAD
#define SLUT_CC_DECL(BEG, END) \
  slut_cc_t cc_ahead = slut_ccode(t_w_ccode, ((BEG) + 1 < (END)) ? (BEG) + 1 : (BEG), e_c)
#define SLUT_CC_TAKE(DST, N, NN, END)      \
  const uchar256 DST = (uchar256)cc_ahead; \
  cc_ahead = slut_ccode(t_w_ccode, ((N) + 2 < (END)) ? (N) + 2 : (NN), e_c)
#define SLUT_CC_SCALES(CC, NN) \
  slut_pot_scales((CC), v_u8_ld_tnsr_b(slut_col((NN), n_part_cols, n_parts, e_s), t_w_scales, 0), tbl)
#else
#define SLUT_CC_DECL(BEG, END) (void)0
#define SLUT_CC_TAKE(DST, N, NN, END) const slut_cc_t DST = slut_ccode(t_w_ccode, (NN), e_c)
#define SLUT_CC_SCALES(CC, NN) slut_col_scales(t_w_scales, (CC), (NN), n_part_cols, n_parts, e_s, tbl)
#endif

// Last tile of an odd tile count (128 packed bytes in lanes 0..127): slot half 0 of pair q = 0.
static inline void slut_last_tile(const uchar256 bh, const uchar256 src, const uchar256 slots,
                                  const uchar256 lut, const uchar256 ixl, const uchar256 ixh,
                                  tensor t_out_sram, int5 co) {
  uchar256 t;
  const uchar256 lo = (bh & (unsigned char)0x0Fu) | ixl;
  const uchar256 hi = (bh >> (unsigned char)4u) | ixh;
  SLUT_BUILD(t, src, slots, lut, bh);
#if SLUT_HALF
  v_u8_st_tnsr_low(co, t_out_sram, v_u8_shuffle_b(t, lo, 0, lo), 0);
  co[0] += 128;
  v_u8_st_tnsr_low(co, t_out_sram, v_u8_shuffle_b(t, hi, 0, hi), 0);
#else
  const uchar256 u0 = v_u8_mov_dual_group_all_b(hi, 0xFFFFFFFFu, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), lo);
  v_f8_st_tnsr(co, t_out_sram, (minifloat256)v_u8_shuffle_b(t, u0, 0, u0), 0);
#endif
}

#define SLUT_HOT_PARAMS                                                                            \
  tensor t_w_packed, tensor t_w_scales, tensor t_w_ccode, tensor t_out_sram,                       \
  const int col_beg, const int col_end, const int n_part_cols, const int n_parts,                  \
  const int e_w, const int e_s, const int e_c, const int side,                                     \
  const uchar256 lut, const uchar256 tbl, const uchar256 ixl, const uchar256 ixh,                  \
  const uchar256 sl0, const uchar256 sl1, const uchar256 sl2, const uchar256 sl3

#define SLUT_HOT_ARGS                                                                              \
  t_w_packed, t_w_scales, t_w_ccode, t_out_sram, col_beg, col_end, n_part_cols, n_parts,           \
  e_w, e_s, e_c, side, lut, tbl, ixl, ixh, sl0, sl1, sl2, sl3

// W13 hot path (K=5120: 160 scales, 10 SWZ loads = 10 tile pairs per column).
static inline void slut_unpack_k5120(SLUT_HOT_PARAMS) {
  (void)ixh;
  int5 cp = slut_col(col_beg, n_part_cols, n_parts, e_w);
  uchar256 b0 = v_u8_ld_tnsr_b(cp, t_w_packed, SW_L0CS); cp[0] += 256;
  uchar256 b1 = v_u8_ld_tnsr_b(cp, t_w_packed, SW_L0CS);
  uchar256 sc = slut_col_scales(t_w_scales, slut_ccode(t_w_ccode, col_beg, e_c), col_beg, n_part_cols,
                                n_parts, e_s, tbl);
  SLUT_CC_DECL(col_beg, col_end);
  #pragma clang loop unroll(disable)
  for (int n = col_beg; n < col_end; ++n) {
    const int nn = (n + 1 < col_end) ? n + 1 : n;
    const uchar256 r0 = SLUT_REPLICATE(sc, 0, b0);
    const uchar256 r1 = SLUT_REPLICATE(sc, 1, b1);
    const uchar256 r2 = SLUT_REPLICATE(sc, 2, sc);
    SLUT_CC_TAKE(cc_nn, n, nn, col_end);
    sc = SLUT_CC_SCALES(cc_nn, nn);
    int5 co = {0, n, side, 0, 0};
    cp = slut_col(n, n_part_cols, n_parts, e_w);
    cp[0] = 512;
    SLUT_PAIR(b0, r0, sl0); b0 = v_u8_ld_tnsr_b(cp, t_w_packed, SW_L0CS); cp[0] += 256;
    SLUT_PAIR(b1, r0, sl1); b1 = v_u8_ld_tnsr_b(cp, t_w_packed, SW_L0CS); cp[0] += 256;
    SLUT_PAIR(b0, r0, sl2); b0 = v_u8_ld_tnsr_b(cp, t_w_packed, SW_L0CS); cp[0] += 256;
    SLUT_PAIR(b1, r0, sl3); b1 = v_u8_ld_tnsr_b(cp, t_w_packed, SW_L0CS); cp[0] += 256;
    SLUT_PAIR(b0, r1, sl0); b0 = v_u8_ld_tnsr_b(cp, t_w_packed, SW_L0CS); cp[0] += 256;
    SLUT_PAIR(b1, r1, sl1); b1 = v_u8_ld_tnsr_b(cp, t_w_packed, SW_L0CS); cp[0] += 256;
    SLUT_PAIR(b0, r1, sl2); b0 = v_u8_ld_tnsr_b(cp, t_w_packed, SW_L0CS); cp[0] += 256;
    SLUT_PAIR(b1, r1, sl3); b1 = v_u8_ld_tnsr_b(cp, t_w_packed, SW_L0CS);
    cp = slut_col(nn, n_part_cols, n_parts, e_w);
    SLUT_PAIR(b0, r2, sl0); b0 = v_u8_ld_tnsr_b(cp, t_w_packed, SW_L0CS); cp[0] += 256;
    SLUT_PAIR(b1, r2, sl1); b1 = v_u8_ld_tnsr_b(cp, t_w_packed, SW_L0CS);
  }
}

// W2 hot path (K=2304: 72 scales, 4 SWZ loads + 1 half load = 4 tile pairs + 1 last tile).
static inline void slut_unpack_k2304(SLUT_HOT_PARAMS) {
  int5 cp = slut_col(col_beg, n_part_cols, n_parts, e_w);
  uchar256 b0 = v_u8_ld_tnsr_b(cp, t_w_packed, 0); cp[0] += 256;
  uchar256 b1 = v_u8_ld_tnsr_b(cp, t_w_packed, 0);
  uchar256 sc = slut_col_scales(t_w_scales, slut_ccode(t_w_ccode, col_beg, e_c), col_beg, n_part_cols,
                                n_parts, e_s, tbl);
  SLUT_CC_DECL(col_beg, col_end);
  #pragma clang loop unroll(disable)
  for (int n = col_beg; n < col_end; ++n) {
    const int nn = (n + 1 < col_end) ? n + 1 : n;
    const uchar256 r0 = SLUT_REPLICATE(sc, 0, b0);
    const uchar256 r1 = SLUT_REPLICATE(sc, 1, sc);
    SLUT_CC_TAKE(cc_nn, n, nn, col_end);
    sc = SLUT_CC_SCALES(cc_nn, nn);
    int5 co = {0, n, side, 0, 0};
    cp = slut_col(n, n_part_cols, n_parts, e_w);
    cp[0] = 1024;
    const uchar256 bh = v_u8_ld_tnsr_partial_b(cp, t_w_packed, 127, 0, 0);
    cp[0] = 512;
    SLUT_PAIR(b0, r0, sl0); b0 = v_u8_ld_tnsr_b(cp, t_w_packed, 0); cp[0] += 256;
    SLUT_PAIR(b1, r0, sl1); b1 = v_u8_ld_tnsr_b(cp, t_w_packed, 0);
    cp = slut_col(nn, n_part_cols, n_parts, e_w);
    SLUT_PAIR(b0, r0, sl2); b0 = v_u8_ld_tnsr_b(cp, t_w_packed, 0); cp[0] += 256;
    SLUT_PAIR(b1, r0, sl3); b1 = v_u8_ld_tnsr_b(cp, t_w_packed, 0);
    slut_last_tile(bh, r1, sl0, lut, ixl, ixh, t_out_sram, co);
  }
}

// SLUT_LU (speed4 engine lane, ds3e): nibble split in the load unit. 0: live (the vector
// unit splits each byte, 4 half stores a tile pair). 1: each 128 B tile load uses SW_UNPCK_4_TO_8, so lane
// 2j holds k = j and lane 2j + 1 holds k = j + 128 of the 256 tile (the SWZ-0x100 byte holds exactly that
// pair); one OR, one shuffle and one 256 B store a tile. The output is K PERMUTED inside every 256 tile in
// the same way, so the GEMM's other operand must be permuted to match (BANZ_MOE_KPERM, F8R_KPERM: the
// activation FP8 store without SW_LINEAR puts the same pair in lanes 2j, 2j + 1). Not bit-exact with live.
#ifndef SLUT_LU
#define SLUT_LU 0
#endif
#if SLUT_LU
#if !SLUT_HALF || !SLUT_CC_AHEAD || SLUT_CC_VEC != 1
#error "SLUT_LU builds on SLUT_HALF=1, SLUT_CC_AHEAD=1 and SLUT_CC_VEC=1 (the live flags plus the vector code read)"
#endif
// Table lane j = 64 dg + 32 tile + 16 half + code: code x scale of block 8 tile + 4 half + dg of pair q.
// A shuffle reads its own dual group; bit 4 may differ lane by lane, bit 5 is one value a vector (card
// probe card_skv/run_20261222_210743: bit 4 adds 16 on every lane, bit 5 follows the group).
static inline uchar256 slut_lu_slots(const uchar256 lid, const unsigned char q) {
  const uchar256 dg   = lid >> (unsigned char)6u;
  const uchar256 tile = (lid >> (unsigned char)5u) & (unsigned char)1u;
  const uchar256 hf   = (lid >> (unsigned char)4u) & (unsigned char)1u;  // which half of the 256 tile
  return ((tile << (unsigned char)3u) + (hf << (unsigned char)2u) + dg + (unsigned char)(16u * q)) |
         (unsigned char)0x80u;
}

// Index bits of the first (IX0) and second (IX1) tile of a pair: valid, half = lane parity, tile.
static inline uchar256 slut_lu_ix(const uchar256 lid, const unsigned char tile) {
  return ((lid & (unsigned char)1u) << (unsigned char)4u) | (unsigned char)(0x80u | (tile << 5u));
}

// Income of every lane-complete move or shuffle in this path: a zero constant, never a live value. A live
// income came out overwritten (sim_lu/lu_probe5.c: the unpacked tile read back as table bytes).
#define SLUT_LU_ZERO ((uchar256)(unsigned char)0u)

// One tile: a 128 B PARTIAL load (size 127). A full 256 B unpack load returns the nibble of byte j + 128 in
// the high half of each lane (sim_lu/lu_probe9.c), which would corrupt index bits 4 and 5; the partial load
// leaves them zero, so no mask is needed.
#define SLUT_LU_LD(CP, SW) v_u8_ld_tnsr_partial_b((CP), t_w_packed, 127, 0, SW_UNPACK | SW_UNPCK_4_TO_8 | (SW))

// One tile: shuffle table T by index IX (its own income), one 256 B store.
#define SLUT_LU_TILE(T, IX)                                                                        \
  do {                                                                                             \
    v_f8_st_tnsr(co, t_out_sram, (minifloat256)v_u8_shuffle_b((T), (IX), 0, (IX)), 0);             \
    co[0] += 256;                                                                                  \
  } while (0)

// Scaled LUT of one tile pair (scales only, no load): built one pair ahead of its use. In the simulator a
// shuffle 5 bundles after the convert that wrote its table read wrong lanes (sim_lu/lu_probe2.c, probe3).
#define SLUT_LU_TABLE(T, SRC, SLOTS) SLUT_BUILD(T, SRC, SLOTS, lut, SLUT_LU_ZERO)

// Both tiles of a pair from table T and unpacked loads U0, U1; NEXT builds the next pair's table first.
#define SLUT_LU_TILES(T, U0, U1)                                                                   \
  do {                                                                                             \
    SLUT_LU_TILE(T, (U0) | ix0);                                                                   \
    SLUT_LU_TILE(T, (U1) | ix1);                                                                   \
  } while (0)

// Loads tile pair P of the column at CP into U0, U1 (two 128 B loads) and moves CP past it.
#define SLUT_LU_LOAD2(U0, U1, CP, SW)                                                              \
  do {                                                                                             \
    (U0) = SLUT_LU_LD(CP, SW);                                                                     \
    (CP)[0] += 128;                                                                                \
    (U1) = SLUT_LU_LD(CP, SW);                                                                     \
    (CP)[0] += 128;                                                                                \
  } while (0)

// Pair step: build the next table (SRC_N, SLOTS_N), write the current pair from T, load the pair after.
#define SLUT_LU_STEP(T, SRC_N, SLOTS_N, CP, SW)                                                    \
  do {                                                                                             \
    uchar256 _tn;                                                                                  \
    SLUT_LU_TABLE(_tn, SRC_N, SLOTS_N);                                                            \
    SLUT_LU_TILES(T, a0, a1);                                                                      \
    SLUT_LU_LOAD2(a0, a1, CP, SW);                                                                 \
    (T) = _tn;                                                                                     \
  } while (0)

#define SLUT_LU_PARAMS                                                                             \
  tensor t_w_packed, tensor t_w_scales, tensor t_w_ccode, tensor t_out_sram,                       \
  const int col_beg, const int col_end, const int n_part_cols, const int n_parts,                  \
  const int e_w, const int e_s, const int e_c, const int side,                                     \
  const uchar256 lut, const uchar256 tbl, const uchar256 ix0, const uchar256 ix1,                  \
  const uchar256 sl0, const uchar256 sl1, const uchar256 sl2, const uchar256 sl3

// W13 (K = 5120: 10 tile pairs a column), one pair of loads ahead, each table one pair ahead.
static inline void slut_lu_k5120(SLUT_LU_PARAMS) {
  int5 cp = slut_col(col_beg, n_part_cols, n_parts, e_w);
  uchar256 a0, a1;
  SLUT_LU_LOAD2(a0, a1, cp, SW_L0CS);
  uchar256 sc = slut_col_scales(t_w_scales, slut_ccode(t_w_ccode, col_beg, e_c), col_beg, n_part_cols,
                                n_parts, e_s, tbl);
  SLUT_CC_DECL(col_beg, col_end);
  #pragma clang loop unroll(disable)
  for (int n = col_beg; n < col_end; ++n) {
    const int nn = (n + 1 < col_end) ? n + 1 : n;
    const uchar256 r0 = SLUT_REPLICATE(sc, 0, SLUT_LU_ZERO);
    const uchar256 r1 = SLUT_REPLICATE(sc, 1, SLUT_LU_ZERO);
    const uchar256 r2 = SLUT_REPLICATE(sc, 2, SLUT_LU_ZERO);
    SLUT_CC_TAKE(cc_nn, n, nn, col_end);
    sc = SLUT_CC_SCALES(cc_nn, nn);
    int5 co = {0, n, side, 0, 0};
    cp = slut_col(n, n_part_cols, n_parts, e_w);
    cp[0] = 256;
    uchar256 t;
    SLUT_LU_TABLE(t, r0, sl0);
    SLUT_LU_STEP(t, r0, sl1, cp, SW_L0CS);
    SLUT_LU_STEP(t, r0, sl2, cp, SW_L0CS);
    SLUT_LU_STEP(t, r0, sl3, cp, SW_L0CS);
    SLUT_LU_STEP(t, r1, sl0, cp, SW_L0CS);
    SLUT_LU_STEP(t, r1, sl1, cp, SW_L0CS);
    SLUT_LU_STEP(t, r1, sl2, cp, SW_L0CS);
    SLUT_LU_STEP(t, r1, sl3, cp, SW_L0CS);
    SLUT_LU_STEP(t, r2, sl0, cp, SW_L0CS);
    SLUT_LU_STEP(t, r2, sl1, cp, SW_L0CS);
    cp = slut_col(nn, n_part_cols, n_parts, e_w);
    SLUT_LU_TILES(t, a0, a1);
    SLUT_LU_LOAD2(a0, a1, cp, SW_L0CS);
  }
}

// W2 (K = 2304: 4 tile pairs + 1 last tile a column), one pair of loads ahead, each table one pair ahead.
static inline void slut_lu_k2304(SLUT_LU_PARAMS) {
  int5 cp = slut_col(col_beg, n_part_cols, n_parts, e_w);
  uchar256 a0, a1;
  SLUT_LU_LOAD2(a0, a1, cp, 0);
  uchar256 sc = slut_col_scales(t_w_scales, slut_ccode(t_w_ccode, col_beg, e_c), col_beg, n_part_cols,
                                n_parts, e_s, tbl);
  SLUT_CC_DECL(col_beg, col_end);
  #pragma clang loop unroll(disable)
  for (int n = col_beg; n < col_end; ++n) {
    const int nn = (n + 1 < col_end) ? n + 1 : n;
    const uchar256 r0 = SLUT_REPLICATE(sc, 0, SLUT_LU_ZERO);
    const uchar256 r1 = SLUT_REPLICATE(sc, 1, SLUT_LU_ZERO);
    SLUT_CC_TAKE(cc_nn, n, nn, col_end);
    sc = SLUT_CC_SCALES(cc_nn, nn);
    int5 co = {0, n, side, 0, 0};
    cp = slut_col(n, n_part_cols, n_parts, e_w);
    cp[0] = 256;
    uchar256 t;
    SLUT_LU_TABLE(t, r0, sl0);
    SLUT_LU_STEP(t, r0, sl1, cp, 0);
    SLUT_LU_STEP(t, r0, sl2, cp, 0);
    SLUT_LU_STEP(t, r0, sl3, cp, 0);
    const uchar256 ul = SLUT_LU_LD(cp, 0);
    cp = slut_col(nn, n_part_cols, n_parts, e_w);
    SLUT_LU_STEP(t, r1, sl0, cp, 0);
    SLUT_LU_TILE(t, ul | ix0);
  }
}

// Columns [col_beg, col_end) of one bank side as FP8 NaN: a K (a multiple of 64) the LU loops do not cover.
static inline void slut_lu_refuse(tensor t_out_sram, const int col_beg, const int col_end, const int side,
                                  const int k_dim) {
  const minifloat256 nan8 = (minifloat256)((uchar256)(unsigned char)0x7Fu);
  #pragma clang loop unroll(disable)
  for (int n = col_beg; n < col_end; ++n) {
    #pragma clang loop unroll(disable)
    for (int k = 0; k < k_dim; k += 64) {
      v_f8_st_tnsr_partial((int5){k, n, side, 0, 0}, t_out_sram, nan8, 63, 0, 0);
    }
  }
}

// One launch's column range through an LU loop, cut at the edge between its two parts (W1 and W3).
#define SLUT_LU_RUN(LOOP)                                                                          \
  do {                                                                                             \
    const int _cut = (n_parts > 1) ? s_i32_min(s_i32_max(col_beg, n_part_cols), col_end) : col_end; \
    if (col_beg < _cut) SLUT_LU_PART(LOOP, col_beg, _cut, 0, 0);                                   \
    if (_cut < col_end) SLUT_LU_PART(LOOP, _cut, col_end, n_part_cols, 1);                         \
  } while (0)
#define SLUT_LU_PART(LOOP, BEG, END, FIRST, PART)                                                  \
  LOOP(t_w_packed, t_w_scales, t_w_ccode, t_out_sram, (BEG), (END), (FIRST), (PART),               \
       e_w, e_s, e_c, side, lut, tbl, ix0, ix1, sl0, sl1, sl2, sl3)
#endif  // SLUT_LU

// Kernel body: valid slots, launch geometry, then this TPC's share (main() in each kernel file).
static inline void slut_deq_main(tensor t_w_packed, tensor t_w_scales, tensor t_w_ccode,
                                 tensor t_exp_meta, tensor t_out_sram, const int slot_base,
                                 const int batch_B) {
  int e_tab[EP4FS_MAX_B];
  int s_tab[EP4FS_MAX_B];
  int n_valid = 0;
  EP4FS_VALID_SLOTS(t_exp_meta, slot_base, ep4fs_batch(t_out_sram, batch_B), e_tab, s_tab, n_valid);
  if (n_valid == 0) return;

  const int k_dim       = get_dim_size(t_out_sram, 0);
  const int n_cols      = get_dim_size(t_out_sram, 1);
  const int n_part_cols = get_dim_size(t_w_packed, 1);
  const int n_parts     = get_dim_size(t_w_packed, 2);
  if (k_dim <= 0 || (k_dim & 63) != 0 || n_cols <= 0 || n_part_cols <= 0) return;

  const int blk_shift  = ((n_cols & 3) == 0) ? 2 : 0;
  const int n_blks     = n_cols >> blk_shift;
  const int total_blks = n_valid * n_blks;
  const int multi_ew   = (get_dim_size(t_w_packed, 3) > 1) ? 1 : 0;
  const int multi_es   = (get_dim_size(t_w_scales, 3) > 1) ? 1 : 0;
  const int multi_ec   = (get_dim_size(t_w_ccode,  1) > 1) ? 1 : 0;

  const uchar256 lid    = read_lane_id_1b_b();
  const uchar256 lut    = f8u_build_signed_e2m1_lut(lid);
  const uchar256 tbl    = slut_pot_table(lid);
#if SLUT_LU
  const uchar256 ix0    = slut_lu_ix(lid, 0u);
  const uchar256 ix1    = slut_lu_ix(lid, 1u);
  const uchar256 sl0    = slut_lu_slots(lid, 0u);
  const uchar256 sl1    = slut_lu_slots(lid, 1u);
  const uchar256 sl2    = slut_lu_slots(lid, 2u);
  const uchar256 sl3    = slut_lu_slots(lid, 3u);
  EP4FS_RUN_BLOCKS(SLUT_LU_RUN(slut_lu_k5120), SLUT_LU_RUN(slut_lu_k2304));
#else
  const uchar256 blk_id = (lid >> (unsigned char)5u) | (unsigned char)0x80u;
  const uchar256 ixl    = SLUT_IXL(lid);
  const uchar256 ixh    = SLUT_IXH(lid);
  const uchar256 sl0    = SLUT_SLOTS(lid, 0u);
  const uchar256 sl1    = SLUT_SLOTS(lid, 1u);
  const uchar256 sl2    = SLUT_SLOTS(lid, 2u);
  const uchar256 sl3    = SLUT_SLOTS(lid, 3u);
  EP4FS_RUN_BLOCKS(slut_unpack_k5120(SLUT_HOT_ARGS), slut_unpack_k2304(SLUT_HOT_ARGS));
#endif
}
