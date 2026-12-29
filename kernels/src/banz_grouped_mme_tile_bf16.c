// SPDX-License-Identifier: Apache-2.0
// The vector side of decode attention on the matrix engine for grouped heads of 128, any model with separate K and V in
// FP8 with one FP32 scale a row (the memory of banz_ring_attn_f8_bf16.c). A wave is a list of items; an item is one tile
// of keys of one unit, a unit is the query heads of `share` rows of one chat (positions rising; 1: any row) on one key head. Host side, launch order and buffers:
// engine/include/banz/core/attention/grouped_mme_attn.hpp. The softmax between the two matrix jobs is
// banz_mme_dsa_softmax_bf16.c, one mask bit a key.
//
// Mode 0, gather: index = block of 128 keys of the wave's tiles. Rows widen to BF16 times their scale; the writer keeps
//   the scales as BF16 values (a scale with more bits rounds here, and its error is the same over the whole key). Keys outside the
//   row's window or past its position give zero rows (from a page: any finite rows) and a clear mask bit; a block the table lacks gives NaN values with
//   its mask bits set, so the row's result is NaN, never a plausible answer. The key launch (side 0) also writes the
//   mask and copies each item's queries.
//   t0 rows FP8_143 [128, 128 positions, kv heads, blocks]   t1 scales FP32 [128 positions, kv heads, blocks]
//   t2 items INT32 [2, items]: unit (below 0: empty item), first block   t3 block table INT32 [cols, rows]
//   t4 meta INT32 [4, rows], meta[1] = query position, below 0: a free row
//   t5 tile BF16 [128, tile keys x items]   t6 mask INT32 [tile keys / 32, share x items], one a row
//   t7 q BF16 [128, heads, rows]            t8 queries of the items BF16 [128, heads an item, items]
// Mode 1, merge: index = {head of the unit, unit}. Joins the unit's items of the wave to its running sums.
//   t0 values FP32 [128, heads an item, items]   t1 softmax stats FP32 [4, heads an item, items]: log2 maximum, sum
//   t2 units INT32 [4, units]: first item, items, blocks the plan covers   t3, t7 unused
//   t4 meta   t5 sums FP32 [128, heads an item, units]   t6 running stats FP32 [2, heads an item, units]
//   t8 out BF16 [128, heads, rows]
// GM_LINES (banz_grouped_mme_lines_fp4_bf16) adds mode 2, the merge of banz_grouped_merge_lines.h, and its gather writes
//   the masks of a block that every row of a unit reads whole without reading each row's position.
// GM_FP4 (banz_grouped_mme_tile_fp4_bf16): t0 holds 4 bit pages of 128 rows of one key head, UINT8 [256, 34, 1, blocks x
// kv heads] with their scales inside (banz_kv_fp4.h, key rows), t1 is not read. Every value is exact in BF16.
// SRF 0 mode, 1 side (0 keys, 1 values) or merge flags (1 first wave, 2 last wave), 2 blocks a tile, 3 window (0: every
// key), 4 ring blocks (0: no ring), 5 kv heads, 6 share. "Heads an item" are those of all its rows, row by row.

#include "../common/tpc_math_safe.h"
#ifdef GM_FP4
#include "../common/banz_kv_fp4.h"
#define GM_BLOCKS(T, KV_HEADS) ((int)get_dim_size((T), 3) / (KV_HEADS))
#else
#define GM_BLOCKS(T, KV_HEADS) get_dim_size((T), 3)
#endif

#define GM_ROWS 128
#define GM_ALL 0xFFFFFFFFu
#define GM_LOW (-1.0e30f)
#define GM_LN2 0.6931471805599453f
#define GM_FIRST 1
#define GM_LAST 2
#define GM_DGS (SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)
#define GM_LOAD(AT, T) v_convert_f8_to_bf16_b(v_f8_ld_tnsr_b((AT), (T), SW_UNPACK | SW_UNPCK_8_TO_16, 0, 1))
#define GM_INT(T, A, B) s_i32_ld_g((__global int *)gen_addr((int5){(A), (B), 0, 0, 0}, (T)))

typedef struct {
  int side, tile_blocks, window, ring, kv_heads, share;
} gm_launch;

// The rows of one block a query reads: physical block (below 0: the table has none) and positions lo to hi (lo above hi: none).
typedef struct {
  int pb, lo, hi;
} gm_block;

static inline int gm_first_key(int last, int window) { return (window > 0) ? s_i32_max(0, last - window + 1) : 0; }

// `first`: the first key of the unit's first row, `last` and `row` its last row's.
static inline gm_block gm_find(tensor table, int row, int rel, int first, int last, int blocks, const gm_launch l) {
  gm_block b = {-1, 1, 0};
  if (last < 0) return b;
  const int lb = (first >> 7) + rel;
  if (lb > (last >> 7)) return b;
#ifdef GM_FAULT_EDGE  // planted fault of the test: the newest key is lost
  b.hi = s_i32_min(last - 1 - (lb << 7), GM_ROWS - 1);
#else
  b.hi = s_i32_min(last - (lb << 7), GM_ROWS - 1);
#endif
  b.lo = s_i32_max(first - (lb << 7), 0);
  const int col = (l.ring > 0) ? lb % l.ring : lb;
  const int pb = (col < (int)get_dim_size(table, 0)) ? GM_INT(table, col, row) : -1;
  b.pb = (pb < blocks) ? pb : -1;
  return b;
}

static inline void gm_fill(tensor tile, int at, bfloat128 x) {
  int5 to = {0, at, 0, 0, 0};
  #pragma clang loop unroll(disable)
  for (int i = 0; i < GM_ROWS; ++i) {
    v_bf16_st_tnsr(to, tile, x);
    to[1] += 1;
  }
}

#ifdef GM_FP4
#ifndef GM_NEXT_ROW  // from the tile row of a page's row to that of the next; R: the row modulo 4
#define GM_NEXT_ROW(TO, R) (TO)[1] += 1
#endif
// Row R of the four in `line` (dual group R; nibble d of its lanes is dual group d of the row) times its four scales.
#define GM_PAGE_ROW(R)                                                                                    \
  do {                                                                                                    \
    const uint64 c = (uint64)v_u8_mov_dual_group_all_b(line, GM_ALL, R, R, R, R, MkWrA(3, 3, 3, 3), 0);    \
    const ushort128 nib = ((ushort128)v_u32_shl_b(c, up) >> (unsigned short)12u) | (unsigned short)0x80u; \
    const ushort128 e = (ushort128)v_u8_shuffle_b(scales, (uchar256)at_scale, 0, 0);                      \
    const bfloat128 s = (bfloat128)((e << (unsigned short)4u) + (unsigned short)0x3600u);                 \
    v_bf16_st_tnsr(to, tile, v_bf16_mul_b(v_bf16_shuffle_b(table, (uchar256)nib, 0, table), s));          \
    at_scale = at_scale + (unsigned short)0x0404u;                                                        \
    GM_NEXT_ROW(to, R);                                                                                   \
  } while (0)

// Sixteen rows, whose scales are dual group D of `sixtyfour`.
#define GM_PAGE_ROWS16(D)                                                                                 \
  do {                                                                                                    \
    const uchar256 scales = v_u8_mov_dual_group_all_b(sixtyfour, GM_ALL, D, D, D, D, MkWrA(3, 3, 3, 3), 0); \
    ushort128 at_scale = first_scale;                                                                     \
    _Pragma("clang loop unroll(disable)") for (int i = 0; i < 4; ++i) {                                   \
      const uchar256 line = v_u8_ld_tnsr_b(from, pages);                                                  \
      from[1] += 1;                                                                                       \
      GM_PAGE_ROW(0);                                                                                     \
      GM_PAGE_ROW(1);                                                                                     \
      GM_PAGE_ROW(2);                                                                                     \
      GM_PAGE_ROW(3);                                                                                     \
    }                                                                                                     \
  } while (0)

// A whole page, four rows a line. Every code is a finite number, so rows the mask hides may hold what the page does.
static inline void gm_page(tensor pages, tensor tile, int page, int at) {
  const bfloat128 table = kvq_table(KVQ_KEY_HALF);
  const int64 up = (int64)(12u - ((read_lane_id_4b_b() >> 4u) << 2u));
  // Byte 4 r + d of the sixteen rows on dual group d. The high bytes take none, yet carry the same index: a shuffle reads
  // its group bit from one lane for the whole vector.
  const ushort128 first_scale = (ushort128)((read_lane_id_1b_b() >> (unsigned char)6u) | (uchar256)(ushort128)(unsigned short)0x0080u);
  int5 to = {0, at, 0, 0, 0}, from = {0, 0, 0, page, 0};
  #pragma clang loop unroll(disable)
  for (int upper = 0; upper < 2; ++upper) {
    const uchar256 sixtyfour = v_u8_ld_tnsr_b((int5){0, GM_ROWS / 4 + upper, 0, page, 0}, pages);
    GM_PAGE_ROWS16(0);
    GM_PAGE_ROWS16(1);
    GM_PAGE_ROWS16(2);
    GM_PAGE_ROWS16(3);
  }
}
#else
// Sixteen rows whose scales fill every group of s.
static inline void gm_rows16(tensor rows, tensor tile, int5 from, int5 to, bfloat128 s, uchar256 code) {
  #pragma clang loop unroll(disable)
  for (int i = 0; i < 4; ++i) {
    const bfloat128 a = GM_LOAD(from, rows); from[1] += 1;
    const bfloat128 b = GM_LOAD(from, rows); from[1] += 1;
    const bfloat128 c = GM_LOAD(from, rows); from[1] += 1;
    const bfloat128 d = GM_LOAD(from, rows); from[1] += 1;
    const bfloat128 sa = (bfloat128)v_u8_shuffle_b((uchar256)s, code, 0, 0); code = code + (unsigned char)2;
    const bfloat128 sb = (bfloat128)v_u8_shuffle_b((uchar256)s, code, 0, 0); code = code + (unsigned char)2;
    const bfloat128 sc = (bfloat128)v_u8_shuffle_b((uchar256)s, code, 0, 0); code = code + (unsigned char)2;
    const bfloat128 sd = (bfloat128)v_u8_shuffle_b((uchar256)s, code, 0, 0); code = code + (unsigned char)2;
    v_bf16_st_tnsr(to, tile, v_bf16_mul_b(a, sa)); to[1] += 1;
    v_bf16_st_tnsr(to, tile, v_bf16_mul_b(b, sb)); to[1] += 1;
    v_bf16_st_tnsr(to, tile, v_bf16_mul_b(c, sc)); to[1] += 1;
    v_bf16_st_tnsr(to, tile, v_bf16_mul_b(d, sd)); to[1] += 1;
  }
}

// A block the query reads in part, row by row: the rows outside lo to hi are stored as zeros and never read.
static inline void gm_part(tensor rows, tensor scales, tensor tile, int kvh, int at, const gm_block b) {
  #pragma clang loop unroll(disable)
  for (int j = 0; j < GM_ROWS; ++j) {
    bfloat128 x = (bfloat128)(bf16)0.0f;
    if (j >= b.lo && j <= b.hi) {
      const float s = s_f32_ld_g((__global float *)gen_addr((int5){j, kvh, b.pb, 0, 0}, scales));
      x = v_bf16_mul_b(GM_LOAD(((int5){0, j, kvh, b.pb, 0}), rows), s_convert_f32_to_bf16(s, SW_RHNE));
    }
    v_bf16_st_tnsr((int5){0, at + j, 0, 0, 0}, tile, x);
  }
}

#define GM_DUAL(D)                                                                             \
  do {                                                                                         \
    const bfloat128 dg = v_bf16_mov_dual_group_all_b(all, GM_ALL, D, D, D, D, MkWrA(3, 3, 3, 3), 0); \
    const bfloat128 g0 = v_bf16_mov_group_b(dg, GM_ALL, SW_GROUP1_EN | GM_DGS, dg);            \
    const bfloat128 g1 = v_bf16_mov_group_b(dg, GM_ALL, SW_GROUP0_EN | GM_DGS, dg);            \
    gm_rows16(rows, tile, from, to, g0, code);                                                 \
    from[1] += 16; to[1] += 16;                                                                \
    gm_rows16(rows, tile, from, to, g1, code);                                                 \
    from[1] += 16; to[1] += 16;                                                                \
  } while (0)

static inline void gm_widen(tensor rows, tensor scales, tensor tile, int kvh, int at, const gm_block b) {
  const float128 f = {v_f32_ld_tnsr_b((int5){0, kvh, b.pb, 0, 0}, scales), v_f32_ld_tnsr_b((int5){64, kvh, b.pb, 0, 0}, scales)};
  const bfloat128 all = convert_float128_to_bfloat128(f, SW_LINEAR | SW_RHNE);
  const uchar256 code = (read_lane_id_1b_b() & (unsigned char)33) | (unsigned char)0x80;
  int5 from = {0, 0, kvh, b.pb, 0}, to = {0, at, 0, 0, 0};
  GM_DUAL(0);
  GM_DUAL(1);
  GM_DUAL(2);
  GM_DUAL(3);
}
#endif

// The low n bits, n from 0 to 32.
static inline unsigned int gm_low(int n) {
  if (n >= 32) return GM_ALL;
  return (n <= 0) ? 0u : (1u << (unsigned int)n) - 1u;
}

static inline void gm_mask(tensor mask, int line, int tile_block, int lo, int hi) {
  const uint64 lane = read_lane_id_4b_b();
  uint64 w = 0u;
  #pragma clang loop unroll(full)
  for (int i = 0; i < 4; ++i) {
    w = v_u32_sel_eq_u32_b(lane, (unsigned int)i, (uint64)(gm_low(hi + 1 - 32 * i) & ~gm_low(lo - 32 * i)), w);
  }
  v_i32_st_tnsr_partial((int5){4 * tile_block, line, 0, 0, 0}, mask, (int64)w, 3, 0, 0);
}

// The mask of each row of an item over one block that begins at position `base`; b: the keys all its rows read there.
static inline void gm_masks(tensor mask, tensor meta, int item, int tile_block, int row, int base, const gm_block b,
                            const gm_launch l) {
  if (l.share == 1 || b.lo > b.hi) {
    for (int i = 0; i < l.share; ++i) gm_mask(mask, item * l.share + i, tile_block, b.lo, b.hi);
    return;
  }
  #pragma clang loop unroll(disable)
  for (int i = 0; i < l.share; ++i) {
    const int last = GM_INT(meta, 1, row + i);
#ifdef GM_FAULT_SHARE  // planted fault of the test: every row reads what the last one does
    gm_mask(mask, item * l.share + i, tile_block, b.lo, b.hi);
    (void)last; (void)base;
#else
    const int lo = s_i32_max(gm_first_key(last, l.window) - base, 0);
    gm_mask(mask, item * l.share + i, tile_block, lo, s_i32_min(last - base, b.hi));
#endif
  }
}

static inline void gm_queries(tensor q, tensor tile_q, int item, int unit, int row, int kvh, int share) {
  const int all = get_dim_size(tile_q, 1), heads = all / share;
  #pragma clang loop unroll(disable)
  for (int r = 0, h = 0, at = 0; at < all; ++at) {
    const bfloat128 x = (unit < 0) ? (bfloat128)(bf16)0.0f : v_bf16_ld_tnsr_b((int5){0, kvh * heads + h, row + r, 0, 0}, q);
    v_bf16_st_tnsr((int5){0, at, item, 0, 0}, tile_q, x);
    if (++h == heads) h = 0, ++r;
  }
}

static inline void gm_gather(tensor rows, tensor scales, tensor items, tensor table, tensor meta, tensor tile, tensor mask,
                             tensor q, tensor tile_q, int at, const gm_launch l) {
  const int item = at / l.tile_blocks, block = at - item * l.tile_blocks;
  const int unit = GM_INT(items, 0, item);
  const int group = (unit < 0) ? 0 : unit / l.kv_heads, kvh = (unit < 0) ? 0 : unit - group * l.kv_heads;
  const int row = group * l.share, end = row + l.share - 1;
  const int last = (unit < 0) ? -1 : GM_INT(meta, 1, end);
  const int first = gm_first_key((unit < 0 || l.share == 1) ? last : GM_INT(meta, 1, row), l.window);
  const int rel = GM_INT(items, 1, item) + block;
  const gm_block b = gm_find(table, end, rel, first, last, GM_BLOCKS(rows, l.kv_heads), l);
  if (l.side == 0) {
#ifdef GM_LINES
    // A block between the start of the newest row's window and the oldest row's last key: every row reads it whole.
    const int base = ((first >> 7) + rel) << 7;
    if (l.share > 1 && b.lo <= b.hi && gm_first_key(last, l.window) <= base && GM_INT(meta, 1, row) - base >= GM_ROWS - 1) {
      for (int i = 0; i < l.share; ++i) gm_mask(mask, item * l.share + i, block, 0, GM_ROWS - 1);
    } else
#endif
    gm_masks(mask, meta, item, block, row, ((first >> 7) + rel) << 7, b, l);
    if (block == 0) gm_queries(q, tile_q, item, unit, row, kvh, l.share);
  }
  if (b.lo > b.hi) {
    gm_fill(tile, at << 7, (bfloat128)(bf16)0.0f);
  } else if (b.pb < 0) {
    gm_fill(tile, at << 7, (bfloat128)(ushort128)(unsigned short)(l.side ? 0x7FC0 : 0));
#ifdef GM_FP4
  } else {
    (void)scales;  // the pages carry them
    gm_page(rows, tile, b.pb * l.kv_heads + kvh, at << 7);
  }
#else
  } else if (b.lo > 0 || b.hi < GM_ROWS - 1) {
    gm_part(rows, scales, tile, kvh, at << 7, b);
  } else {
    gm_widen(rows, scales, tile, kvh, at << 7, b);
  }
#endif
}

static inline float gm_stat(tensor t, int i, int h, int at) {
  return s_f32_ld_g((__global float *)gen_addr((int5){i, h, at, 0, 0}, t));
}

static inline void gm_store_out(tensor out, int h, int row, float64 lo, float64 hi, float sum, int covered) {
  bfloat128 y = (bfloat128)(ushort128)(unsigned short)0x7FC0;
  if (covered) {
    const float64 r = (sum > 0.0f) ? tpc_rcp_nonneg_f32((float64)sum) : (float64)0.0f;
    y = convert_float128_to_bfloat128((float128){lo * r, hi * r}, SW_LINEAR | SW_RHNE);
  }
  v_bf16_st_tnsr((int5){0, h, row, 0, 0}, out, y);
}

// The plan's tiles hold every key of the row, counted from the unit's first row, and the ring holds the window.
static inline int gm_covered(tensor units, tensor meta, int unit, int row, int first_row, const gm_launch l) {
  const int last = GM_INT(meta, 1, row);
  if (l.ring > 0 && (l.ring << 7) < l.window) return 0;
  return last < 0 || (last >> 7) - (gm_first_key(GM_INT(meta, 1, first_row), l.window) >> 7) < GM_INT(units, 2, unit);
}

static inline void gm_merge(tensor values, tensor stats, tensor units, tensor meta, tensor sums, tensor run, tensor out,
                            int h, int unit, const gm_launch l) {
  const int first = GM_INT(units, 0, unit), n = GM_INT(units, 1, unit);
  const int fresh = l.side & GM_FIRST, final = l.side & GM_LAST;
  if (n == 0 && !fresh && !final) return;
  float m = fresh ? GM_LOW : gm_stat(run, 0, h, unit), sum = fresh ? 0.0f : gm_stat(run, 1, h, unit);
  float64 lo = 0.0f, hi = 0.0f;
  if (!fresh) {
    lo = v_f32_ld_tnsr_b((int5){0, h, unit, 0, 0}, sums);
    hi = v_f32_ld_tnsr_b((int5){64, h, unit, 0, 0}, sums);
  }
  #pragma clang loop unroll(disable)
  for (int i = first; i < first + n; ++i) {
    const float mi = gm_stat(stats, 0, h, i), li = gm_stat(stats, 1, h, i);
    if (li == 0.0f) continue;
    const float top = s_f32_max(m, mi);
    const float old = (sum > 0.0f) ? tpc_scalar_exp_f32_safe((m - top) * GM_LN2) : 0.0f;
#ifdef GM_FAULT_MERGE  // planted fault of the test: a later item is not put on the common maximum
    const float add = 1.0f;
#else
    const float add = tpc_scalar_exp_f32_safe((mi - top) * GM_LN2);
#endif
    m = top;
    sum = sum * old + li * add;
    lo = v_f32_mac_b(v_f32_ld_tnsr_b((int5){0, h, i, 0, 0}, values), add, lo * old, 0);
    hi = v_f32_mac_b(v_f32_ld_tnsr_b((int5){64, h, i, 0, 0}, values), add, hi * old, 0);
  }
  if (final) {
    const int group = unit / l.kv_heads, kvh = unit - group * l.kv_heads, heads = (int)get_dim_size(values, 1) / l.share;
    const int nth = h / heads, from = group * l.share, row = from + nth;
    gm_store_out(out, kvh * heads + h - nth * heads, row, lo, hi, sum, gm_covered(units, meta, unit, row, from, l));
    return;
  }
  v_f32_st_tnsr((int5){0, h, unit, 0, 0}, sums, lo);
  v_f32_st_tnsr((int5){64, h, unit, 0, 0}, sums, hi);
  const float64 ms = v_f32_sel_eq_u32_b(read_lane_id_4b_b(), 0u, (float64)m, (float64)sum);
  v_f32_st_tnsr_partial((int5){0, h, unit, 0, 0}, run, ms, 1, 0, 0);
}

#ifdef GM_LINES
#include "../common/banz_grouped_merge_lines.h"
#endif

void main(tensor t0, tensor t1, tensor t2, tensor t3, tensor t4, tensor t5, tensor t6, tensor t7, tensor t8, int mode,
          int side, int tile_blocks, int window, int ring, int kv_heads, int share) {
  const int5 begin = get_index_space_offset(), end = begin + get_index_space_size();
  const gm_launch l = {side, tile_blocks, window, ring, kv_heads, share};
  if (mode == 0) {
    #pragma clang loop unroll(disable)
    for (int at = begin[0]; at < end[0]; ++at) gm_gather(t0, t1, t2, t3, t4, t5, t6, t7, t8, at, l);
    return;
  }
#ifdef GM_LINES
  if (mode == 2) {
    #pragma clang loop unroll(disable)
    for (int u = begin[1]; u < end[1]; ++u) gm_unit_lines(t0, t1, t2, t4, t5, t6, t8, begin[0], end[0], tile_blocks + u, l);
    return;
  }
#endif
  const int heads = s_i32_min(end[0], get_dim_size(t0, 1)), units = s_i32_min(end[1], get_dim_size(t2, 1));
  #pragma clang loop unroll(disable)
  for (int u = begin[1]; u < units; ++u) {
    #pragma clang loop unroll(disable)
    for (int h = begin[0]; h < heads; ++h) gm_merge(t0, t1, t2, t4, t5, t6, t8, h, u, l);
  }
}
