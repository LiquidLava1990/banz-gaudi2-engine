// Key scoring with slots on the vector lanes and dots summed in dim order (variant of a decode key score kernel, loaded
// through BANZ_TPC_VARIANTS; same tensors, scalars, index space and bytes). For row r and slot s below the row's reach:
//   score[s, r] = bf16(sum over h of bf16(relu(bf16(q[:, h, r] . key(s))) * bf16(w[h, r] * w_scale))),
// heads summed in order in FP32 from +0; slots from the reach to the end of their 128 slot tile get -inf.
// Why the bytes are the lane tree's: q and keys are 4 bit values with one power of two scale per 32 dims. With e the
// exponent of a 32 dim block's largest magnitude, a dot whose q spread (largest minus smallest e) plus key spread is at
// most KX_SPREAD has every partial sum exact in FP32 in ANY order (engine/include/banz/core/key_search/
// idx_score_mme_check.hpp holds the proof), so 128 fused BF16 steps a dot give the FP32 value of the tree.
// The guard: every tile compares each key's spread with the chunk's largest q spread and every exponent with a range
// that keeps products normal. A tile that fails is scored again by the lane tree body (banz_key_score_tile.h).
// The vector verdict reaches a branch through a squeeze counter: failing lanes squeeze words into the tile about to be
// stored. Each launch member first squeezes one known word; if the counter does not show it, the member uses the lane
// tree for all its tiles, so a counter that cannot be read costs time and never bytes.
// Keys of a tile are turned once (vector d holds dim d of 128 slots) and serve all rows of a chunk that read them.
// Tensors: q BF16 [128, H, R], w BF16 [H, R], positions I32 [R] (-1: padding row, untouched),
//   block_tables I32 [MB, R], keys BF16 [128, B, 1, N], cand I32 [MC, R] (read only when use_cand), scores BF16 [S, R].
// SRFs: ratio, use_cand (0 or 1), w_scale. Reach: C = (pos + 1) / ratio; n = C, or 8 * min(ceil(C / 8), MC).
// Index space {S / 128, R}, members in any order. Refused launches write nothing (idx_launch_ok).
// KEY_SCORE_EXACT_NEG_CONTROL (simulator control only): the guard never fails a tile.
#define IDX_KEY_DIM 128
#define IDX_KEY_ROWS(keys) (int)get_dim_size(keys, 1)
#include "banz_key_score_tile.h"

#define KX_UNROLL _Pragma("unroll")
#define KX_HEADS 32   // head slots of a row chunk: 8 KiB of SLM
#define KX_ROWS 4     // rows of a chunk at most
#define KX_SPREAD 10  // q spread plus key spread
#define KX_EXP_LO 69  // biased exponents of block maxima: products stay normal, sums below 2^104
#define KX_EXP_HI 174

static __local__ unsigned int g_kq[KX_HEADS * 64];  // [head group of 8][dim pair][head]: two BF16 values a word
static __local__ ushort128 g_kqs[2];                // [0] largest key spread the chunk's q allows, [1] 1: no key passes
static __local__ int g_kblk[16], g_krow[16], g_knv; // groups the turned keys were built from (g_knv < 0: none)
static __local__ int g_cC[KX_ROWS], g_ctn[KX_ROWS];  // compressed rows and end tile of each chunk row (0: skipped)
static __local__ int g_want;                        // counter bytes a good tile shows (4 with the known word in it)
static __local__ int g_sh;                          // log2 of the page rows
static __local__ int g_live;                        // 0: no counter, or page rows not a power of two: every tile takes the lane tree

// The turned keys share the lane tree's oct buffer (32 KiB); its values are kept as raw bits.
#define KX_GET(d) ((uint64)g_oct[(d)])
#define KX_PUT(d, v) g_oct[(d)] = (float64)(v)

#define KX_ALL 0xFFFFFFFFu
#define KX_DGS (SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)

// One turn stage: vector a (slot bit clear) and b (set) trade a's lanes with the dim bit set for b's with it clear.
#define KX_TRADE(a, b, TO_A, TO_B)  \
  do {                              \
    const uint64 a_ = (a);         \
    (a) = TO_A((b), a_);            \
    (b) = TO_B(a_, (b));            \
  } while (0)
#define KX_A6(x, in) v_u32_mov_dual_group_all_b(x, KX_ALL, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), in)
#define KX_B6(x, in) v_u32_mov_dual_group_all_b(x, KX_ALL, 2, 3, 0, 0, MkWrA(3, 3, 0, 0), in)
#define KX_A5(x, in) v_u32_mov_dual_group_all_b(x, KX_ALL, 0, 0, 0, 2, MkWrA(0, 3, 0, 3), in)
#define KX_B5(x, in) v_u32_mov_dual_group_all_b(x, KX_ALL, 1, 0, 3, 0, MkWrA(3, 0, 3, 0), in)
#define KX_A4(x, in) v_u32_mov_group_b(x, KX_ALL, SW_GROUP1_EN | KX_DGS, in)
#define KX_B4(x, in) v_u32_mov_group_b(x, KX_ALL, SW_GROUP0_EN | KX_DGS, in)
#define KX_A3(x, in) v_u32_shuffle_b(x, m3a, 0, in)
#define KX_B3(x, in) v_u32_shuffle_b(x, m3b, 0, in)
#define KX_A2(x, in) v_u32_shuffle_b(x, m2a, 0, in)
#define KX_B2(x, in) v_u32_shuffle_b(x, m2b, 0, in)
#define KX_A1(x, in) v_u32_shuffle_b(x, m1a, 0, in)
#define KX_B1(x, in) v_u32_shuffle_b(x, m1b, 0, in)
#define KX_A0(x, in) (uint64)v_bf16_shuffle_b((bfloat128)(x), m0a, 0, (bfloat128)(in))
#define KX_B0(x, in) (uint64)v_bf16_shuffle_b((bfloat128)(x), m0b, 0, (bfloat128)(in))

// Shuffle index of 32 bit lanes: read the lane `bit` away, written only where the lane's bit is set (or clear). Lanes that
// are not written keep the source group bit: the shuffle takes a group's source from its first lane, written or not.
static inline uchar256 kx_mask32(unsigned int bit, unsigned int set) {
  const uint64 lid = read_lane_id_4b_b();
  const uint64 sel = v_u32_sel_eq_u32_b(lid & bit, set ? bit : 0u, 0x80u, 0u) | ((lid & 8u) << 2u) | ((lid & 7u) ^ bit);
  return (uchar256)(sel * 0x01010101u);
}

// The same for 16 bit lanes one apart (halfword lanes 2 lid and 2 lid + 1).
static inline uchar256 kx_mask16(unsigned int set) {
  const uint64 lid = read_lane_id_4b_b();
  const uint64 src = ((lid & 8u) << 2u) | ((lid & 7u) << 1u);
  return (uchar256)((src * 0x01010101u) | 0x00000101u | (set ? 0x80800000u : 0x00008080u));
}

static inline uint64 kx_load(int5 c, tensor keys) {
#ifdef __TPC__
  return (uint64)v_bf16_ld_tnsr_b(c, keys, 0, SW_L0CS);
#else
  return (uint64)v_bf16_ld_tnsr_b(c, keys);
#endif
}

// The eight keys of slot group g (rows g_row[g] .. + 7 of one page; slots past the reach read the page too).
#define KX_LOAD8(v, g)                                       \
  do {                                                       \
    int5 c_ = {0, g_row[(g)], 0, g_blk[(g)], 0};             \
    KX_UNROLL                                                \
    for (int k_ = 0; k_ < 8; ++k_) {                         \
      (v)[k_] = kx_load(c_, keys);                           \
      c_[1] += 1;                                            \
    }                                                        \
  } while (0)

// Slot bits 0..2 against dim bits 0..2: one slot group at a time, the next one loading meanwhile.
static void kx_turn_low(tensor keys) {
  const uchar256 m0a = kx_mask16(1u), m0b = kx_mask16(0u);
  const uchar256 m1a = kx_mask32(1u, 1u), m1b = kx_mask32(1u, 0u), m2a = kx_mask32(2u, 1u), m2b = kx_mask32(2u, 0u);
  uint64 v[8], next[8];
  KX_LOAD8(next, 0);
#pragma clang loop unroll(disable)
  for (int g = 0; g < 16; ++g) {
    KX_UNROLL
    for (int k = 0; k < 8; ++k) v[k] = next[k];
    const int gn = (g + 1) & 15;
    KX_LOAD8(next, gn);
    KX_UNROLL
    for (int k = 0; k < 8; k += 2) KX_TRADE(v[k], v[k + 1], KX_A0, KX_B0);
    KX_UNROLL
    for (int k = 0; k < 4; ++k) KX_TRADE(v[(k & 1) + 2 * (k & 2)], v[(k & 1) + 2 * (k & 2) + 2], KX_A1, KX_B1);
    KX_UNROLL
    for (int k = 0; k < 4; ++k) KX_TRADE(v[k], v[k + 4], KX_A2, KX_B2);
    KX_UNROLL
    for (int k = 0; k < 8; ++k) KX_PUT(8 * g + k, v[k]);
  }
}

static inline ushort128 kx_mag(uint64 x) { return v_u16_shl_b((ushort128)x, 1, 0); }

// Slot bits 3..6 against dim bits 3..6, and the largest magnitude (sign shifted out) of each 32 dim block a slot.
static void kx_turn_high(ushort128 am[4]) {
  const uchar256 m3a = kx_mask32(4u, 1u), m3b = kx_mask32(4u, 0u);
  KX_UNROLL
  for (int b = 0; b < 4; ++b) am[b] = 0;
#pragma clang loop unroll(disable)
  for (int k = 0; k < 8; ++k) {
    uint64 v[16];
    KX_UNROLL
    for (int m = 0; m < 16; ++m) v[m] = KX_GET(k + 8 * m);
    KX_UNROLL
    for (int m = 0; m < 16; m += 2) KX_TRADE(v[m], v[m + 1], KX_A3, KX_B3);
    KX_UNROLL
    for (int m = 0; m < 8; ++m) KX_TRADE(v[(m & 1) + 2 * (m & 6)], v[(m & 1) + 2 * (m & 6) + 2], KX_A4, KX_B4);
    KX_UNROLL
    for (int m = 0; m < 8; ++m) KX_TRADE(v[(m & 3) + 2 * (m & 4)], v[(m & 3) + 2 * (m & 4) + 4], KX_A5, KX_B5);
    KX_UNROLL
    for (int m = 0; m < 8; ++m) KX_TRADE(v[m], v[m + 8], KX_A6, KX_B6);
    KX_UNROLL
    for (int m = 0; m < 16; ++m) {
      KX_PUT(k + 8 * m, v[m]);
      am[m >> 2] = v_u16_max_b(am[m >> 2], kx_mag(v[m]));
    }
  }
}

// Squeezes one word a failing lane pair into the tile at c, 63 at most (the known word may be there already).
static void kx_guard(const ushort128 am[4], int5 c, tensor scores) {
  ushort128 hi = 0, lo = KX_EXP_HI;
  KX_UNROLL
  for (int b = 0; b < 4; ++b) {
    const ushort128 e = v_u16_shr_b(am[b], 8, 0);
    hi = v_u16_max_b(hi, e);
    lo = v_u16_min_b(lo, v_u16_sel_eq_u16_b(am[b], 0, KX_EXP_HI, e));
  }
  ushort128 bad = v_u16_sel_grt_u16_b(hi, lo + g_kqs[0], 1, 0);
  bad = v_u16_sel_grt_u16_b(hi, KX_EXP_HI, 1, bad);
  bad = v_u16_sel_less_u16_b(lo, KX_EXP_LO, 1, bad) | g_kqs[1];
  const uint64 lid = read_lane_id_4b_b();
  bad = v_u16_sel_less_u16_b((ushort128)((lid * 0x20002u) + 0x10000u), (unsigned short)g_nv, bad, 0);
#ifdef KEY_SCORE_EXACT_NEG_CONTROL
  bad = 0;
#endif
  uint64 word = (uint64)bad;
  word = word | v_u32_shuffle_b(word, lane_xor_mask(1u), 0, 0);
  word = v_u32_sel_eq_u32_b(lid, 63u, 0u, word);
  v_u32_st_tnsr_sqz(c, scores, 0, word, 0, from_bool64(v_u32_cmp_neq_b(word, 0u)));
}

// Pages and first rows of the 16 slot groups of tile t (g_blk, g_row) and its valid slots (g_nv), as idx_tile_groups gives
// them, for pages of 2^sh rows. Slot group g reads compressed rows 8 b .. 8 b + 7, b = 16 t + g or its candidate block.
static void kx_groups(int t, int row, int C, int use_cand, int sh, tensor bt, tensor cand) {
  const int mb = (int)get_dim_size(bt, 0), nb = (C + 7) >> 3;
  int nv = C - 128 * t;
#pragma clang loop unroll(disable)
  for (int g = 0; g < 16; g += 8) {
    int b[8], pg[8];
    KX_UNROLL
    for (int i = 0; i < 8; ++i) b[i] = 16 * t + g + i;
    if (use_cand) {
      KX_UNROLL
      for (int i = 0; i < 8; ++i) b[i] = s_i32_ld_g(gen_addr((int5){16 * t + g + i, row, 0, 0, 0}, cand));
    }
    KX_UNROLL
    for (int i = 0; i < 8; ++i) {
      const unsigned int u = (unsigned int)b[i];  // -1: past every row
      const int ok = u < (unsigned int)nb;
      b[i] = ok ? b[i] : 0;
      if (use_cand) g_row[g + i] = ok ? (C - 8 * b[i] < 8 ? C - 8 * b[i] : 8) : 0;
      pg[i] = b[i] >> (sh - 3);
      pg[i] = pg[i] < mb ? pg[i] : 0;
    }
    if (use_cand) {
      nv = g == 0 ? 0 : nv;
      KX_UNROLL
      for (int i = 0; i < 8; ++i) nv += g_row[g + i];
    }
    KX_UNROLL
    for (int i = 0; i < 8; ++i) pg[i] = s_i32_ld_g(gen_addr((int5){pg[i], row, 0, 0, 0}, bt));
    KX_UNROLL
    for (int i = 0; i < 8; ++i) {
      g_blk[g + i] = pg[i];
      g_row[g + i] = (8 * b[i]) & ((1 << sh) - 1);
    }
  }
  g_nv = nv < 128 ? nv : 128;
}

// Loads and turns the keys of the current groups unless they are the turned ones already and were guarded that far.
static void kx_keys(int5 c, tensor keys, tensor scores) {
  int differ = g_knv < g_nv;
#pragma clang loop unroll(disable)
  for (int g = 0; g < 16; g += 8) {
    KX_UNROLL
    for (int i = 0; i < 8; ++i) differ |= (g_kblk[g + i] ^ g_blk[g + i]) | (g_krow[g + i] ^ g_row[g + i]);
  }
  if (!differ) return;
#pragma clang loop unroll(disable)
  for (int g = 0; g < 16; g += 8) {
    KX_UNROLL
    for (int i = 0; i < 8; ++i) {
      g_kblk[g + i] = g_blk[g + i];
      g_krow[g + i] = g_row[g + i];
    }
  }
  g_knv = g_nv;
  ushort128 am[4];
  kx_turn_low(keys);
  kx_turn_high(am);
  kx_guard(am, c, scores);
}

static inline bf16 kx_bf16(unsigned int w) {
  union { unsigned int u; bf16 b[2]; } c;
  c.u = w;
  return c.b[0];
}

// Head sums of eight heads (staged head slots from h8) over the turned tile, added to acc in head order (a missing head
// has zero q and weight and adds +0).
static float128 kx_heads8(float128 acc, int h8) {
  float128 a[8];
  KX_UNROLL
  for (int i = 0; i < 8; ++i) {
    a[i].v1 = 0.0f;
    a[i].v2 = 0.0f;
  }
  const int at = 64 * h8;
#pragma clang loop unroll_count(2)
  for (int l = 0; l < 64; ++l) {
    const bfloat128 k0 = (bfloat128)KX_GET(2 * l), k1 = (bfloat128)KX_GET(2 * l + 1);
    unsigned int w[8];
    KX_UNROLL
    for (int i = 0; i < 8; ++i) w[i] = g_kq[at + 8 * l + i];
    KX_UNROLL
    for (int i = 0; i < 8; ++i) a[i] = v_bf16_mac_acc32_b(k0, kx_bf16(w[i]), a[i], 0);
    KX_UNROLL
    for (int i = 0; i < 8; ++i) a[i] = v_bf16_mac_acc32_b(k1, kx_bf16(w[i] >> 16), a[i], 0);
  }
  KX_UNROLL
  for (int i = 0; i < 8; ++i) {
    const float64 wh = g_w[h8 + i];
    a[i] = idx_bf16_round(a[i]);
    a[i].v1 = v_f32_max_b(a[i].v1, 0.0f) * wh;
    a[i].v2 = v_f32_max_b(a[i].v2, 0.0f) * wh;
    a[i] = idx_bf16_round(a[i]);
  }
  KX_UNROLL
  for (int i = 0; i < 8; ++i) {
    acc.v1 = acc.v1 + a[i].v1;
    acc.v2 = acc.v2 + a[i].v2;
  }
  return acc;
}

// Largest value over the 64 lanes, in every lane.
static inline uint64 kx_all_max(uint64 x) {
  x = v_u32_max_b(x, v_u32_mov_dual_group_all_b(x, KX_ALL, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
  return v_u32_max_b(x, v_u32_mov_dual_group_all_b(x, KX_ALL, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
}

// Exponent spread of one q head in every lane; 0x1000 when an exponent is out of range.
static inline uint64 kx_q_spread(bfloat128 q) {
  const uint64 x = (uint64)q;
  uint64 am = v_u32_max_b(x & 0x7FFFu, (x >> 16u) & 0x7FFFu);
  am = v_u32_max_b(am, v_u32_mov_group_b(am, KX_ALL, LANE_SWAP_GRP, 0));
  am = v_u32_max_b(am, v_u32_shuffle_b(am, lane_xor_mask(4u), 0, 0));
  am = v_u32_max_b(am, v_u32_shuffle_b(am, lane_xor_mask(2u), 0, 0));
  am = v_u32_max_b(am, v_u32_shuffle_b(am, lane_xor_mask(1u), 0, 0));
  const uint64 e = am >> 7u;
  const uint64 hi = kx_all_max(e);
  const uint64 lo = KX_EXP_HI - kx_all_max(v_u32_sel_eq_u32_b(am, 0u, 0u, KX_EXP_HI - v_u32_min_b(e, KX_EXP_HI)));
  const uint64 sp = v_u32_sel_grt_u32_b(lo, hi, 0u, hi - lo);
  return v_u32_sel_grt_u32_b(hi, KX_EXP_HI, 0x1000u, v_u32_sel_less_u32_b(lo, KX_EXP_LO, 0x1000u, sp));
}

// Stages chunk row k (launch row `row`): q words into SLM, the lane tree's q and weights; returns the larger q spread.
static uint64 kx_stage_row(int k, int row, int H, float w_scale, uint64 spread, tensor q, tensor w) {
  const int base = k * ((H + 7) & ~7);
  idx_stage_row_at(row, base, H, w_scale, q, w);
#pragma clang loop unroll(disable)
  for (int h = H; h < ((H + 7) & ~7); ++h) {
    g_w[base + h] = 0.0f;
#pragma clang loop unroll(disable)
    for (int l = 0; l < 64; ++l) g_kq[64 * (base + (h & ~7)) + (h & 7) + 8 * l] = 0u;
  }
#pragma clang loop unroll(disable)
  for (int h = 0; h < H; ++h) {
    const int at = 64 * (base + (h & ~7)) + (h & 7);
#pragma clang loop unroll(disable)
    for (int l = 0; l < 64; l += 8) {
      unsigned int x[8];
      KX_UNROLL
      for (int i = 0; i < 8; ++i) x[i] = s_u32_ld_g((__global__ unsigned int*)gen_addr((int5){2 * (l + i), h, row, 0, 0}, q));
      KX_UNROLL
      for (int i = 0; i < 8; ++i) g_kq[at + 8 * (l + i)] = x[i];
    }
    const int5 cq = {0, h, row, 0, 0};
    spread = v_u32_max_b(spread, kx_q_spread(v_bf16_ld_tnsr_b(cq, q)));
  }
  return spread;
}

// Reach of a row: compressed rows and tiles in this member; 0 tiles for a padding row or a reach past the scores.
static void kx_row_reach(int k, int row, int t0, int t1, int ratio, int use_cand, int st, tensor positions, tensor cand) {
  const int5 cp = {row, 0, 0, 0, 0};
  const int pos = s_i32_ld_g(gen_addr(cp, positions));
  const int C = pos < 0 ? 0 : (pos + 1) / ratio, nb = (C + 7) / 8, mc = (int)get_dim_size(cand, 0);
  const int need = ((use_cand ? 8 * (nb < mc ? nb : mc) : C) + 127) / 128;
  const int tn = need < t1 ? need : t1;
  g_cC[k] = C;
  g_ctn[k] = (pos < 0 || need > st || t0 >= tn) ? 0 : tn;
}

// The tile's scores as the lane tree body stores them: bf16 of the head sums below g_nv, -inf from there on.
static inline void kx_store(int5 c, float128 acc, tensor scores) {
  const int64 s = (int64)(read_lane_id_4b_b() << 1u);
  const float64 none = idx_f32_bits(0xFF800000u);
  acc.v1 = v_f32_sel_less_i32_b(s, g_nv, acc.v1, none);
  acc.v2 = v_f32_sel_less_i32_b(s + 1, g_nv, acc.v2, none);
  v_bf16_st_tnsr(c, scores, convert_float128_to_bfloat128(acc, SW_RHNE));
}

// Scores of chunk row k's tile t from the turned keys, or from the lane tree when the guard failed it.
static void kx_tile(int k, int row, int t, int H, int use_cand, tensor bt, tensor keys, tensor cand,
                    tensor scores) {
  const int base = k * ((H + 7) & ~7);
  int good = g_live;
  if (good) {
    const int5 c = {128 * t, row, 0, 0, 0};
    kx_groups(t, row, g_cC[k], use_cand, g_sh, bt, cand);
    kx_keys(c, keys, scores);
    float128 acc;
    acc.v1 = 0.0f;
    acc.v2 = 0.0f;
#pragma clang loop unroll(disable)
    for (int h = 0; h < H; h += 8) acc = kx_heads8(acc, base + h);
    const int n = s_i32_mov_sqz_lo(0, 0);  // read after the sums: the store it counts was a tile's work ago
    good = n == g_want;
    g_live = n >= g_want;
    if (n != 0) reset_sqz_cntr(0, 0, 1, 0);
    g_want = 0;
    if (good) kx_store(c, acc, scores);
  }
  if (!good) {
    idx_score_tile_at(t, row, base, g_cC[k], H, use_cand, bt, cand, keys, scores);
    g_knv = -1;  // the lane tree wrote over the turned keys
  }
}

// Stages the rows r0 .. r0 + rn - 1 of a chunk; returns the last tile end of its rows.
static int kx_stage(int r0, int rn, int t0, int t1, int H, int ratio, int use_cand, float w_scale, tensor q, tensor w,
                    tensor positions, tensor cand, tensor scores) {
  int tmax = 0;
  uint64 spread = 0u;
#pragma clang loop unroll(disable)
  for (int k = 0; k < rn; ++k) {
    kx_row_reach(k, r0 + k, t0, t1, ratio, use_cand, (int)get_dim_size(scores, 0) / 128, positions, cand);
    if (g_ctn[k] == 0) continue;
    tmax = g_ctn[k] > tmax ? g_ctn[k] : tmax;
    spread = kx_stage_row(k, r0 + k, H, w_scale, spread, q, w);
  }
  g_kqs[0] = (ushort128)(v_u32_sel_grt_u32_b(spread, KX_SPREAD, 0u, KX_SPREAD - spread) * 0x10001u);
  g_kqs[1] = (ushort128)v_u32_sel_grt_u32_b(spread, KX_SPREAD, 0x10001u, 0u);
  g_knv = -1;
  return tmax;
}

#ifdef KEY_SCORE_EXACT_DIRTY
// Simulator only: local memory and the squeeze counter as an earlier launch may leave them.
static void kx_dirty(void) {
#pragma clang loop unroll(disable)
  for (int i = 0; i < 128; ++i) g_oct[i] = idx_f32_bits(0x7FC12345u);
#pragma clang loop unroll(disable)
  for (int i = 0; i < 32; ++i) g_q1[i] = g_q2[i] = g_w[i] = idx_f32_bits(0xFF812345u);
#pragma clang loop unroll(disable)
  for (int i = 0; i < KX_HEADS * 64; ++i) g_kq[i] = 0x7FC0FF80u;
  g_kqs[0] = g_kqs[1] = 0xFFFF;
  g_nv = g_knv = 128;
  g_live = 0;
  reset_sqz_cntr(0, 0x1234, 1, 0);
}
#endif

void main(tensor q, tensor w, tensor positions, tensor block_tables, tensor keys, tensor cand, tensor scores,
          int ratio, int use_cand, float w_scale) {
  if (!idx_launch_ok(q, w, keys, cand, scores, ratio, use_cand)) return;
  const int5 off = get_index_space_offset(), size = get_index_space_size();
  const int H = (int)get_dim_size(q, 1), t0 = off[0], r1 = off[1] + size[1];
  const int fit = KX_HEADS / ((H + 7) & ~7), chunk = fit < KX_ROWS ? fit : KX_ROWS;
#ifdef KEY_SCORE_EXACT_DIRTY
  kx_dirty();
#endif
  const int bsz = IDX_KEY_ROWS(keys);
  g_sh = 3;
#pragma clang loop unroll(disable)
  while ((1 << g_sh) < bsz) ++g_sh;
  g_live = (1 << g_sh) == bsz;
  g_want = -1;
  reset_sqz_cntr(0, 0, 1, 0);
#pragma clang loop unroll(disable)
  for (int r0 = off[1]; r0 < r1; r0 += chunk) {
    const int rn = r1 - r0 < chunk ? r1 - r0 : chunk;
    const int tmax = kx_stage(r0, rn, t0, t0 + size[0], H, ratio, use_cand, w_scale, q, w, positions, cand, scores);
#pragma clang loop unroll(disable)
    for (int t = t0; t < tmax; ++t) {
#pragma clang loop unroll(disable)
      for (int k = 0; k < rn; ++k) {
        if (t >= g_ctn[k]) continue;
        if (g_want < 0) {  // the known word, in the first tile this member stores
          const int5 c = {128 * t, r0 + k, 0, 0, 0};
          v_u32_st_tnsr_sqz(c, scores, 0, 0u, 0, from_bool64(v_u32_cmp_eq_b(read_lane_id_4b_b(), 0u)));
          g_want = 4;
        }
        kx_tile(k, r0 + k, t, H, use_cand, block_tables, keys, cand, scores);
      }
    }
  }
}
