// Slot list of the decode attention's keys, in vectors (any model with a window ring and paged KV rows): for every query
// row the page and the row of each key it reads, in order and without gaps, and one mask bit a key. Same tensors, scalars,
// grid and bytes as the scalar key list kernel it stands in for (BANZ_KV_SLOT_LIST_VECTOR, banz/core/attention/
// kv_slot_list.hpp); held byte for byte by kernels/tests/kv_slot_list.
//
// A row's keys: its window, oldest first, as page ~slot and ring row (an entry past the position or the kept rows is
// left out); then its picks, list entries W, W + 1, .. (mode 1) or the rows W to kv_len - 1 themselves (mode 0), each
// through the row's block table. A pick outside W to kv_len, a block past the table and a page outside the pool are
// left out. Cut at K, padded with page 0 and slot -1.
//
// How: 64 entries a pass, no branch an entry. A squeeze store writes the lanes that stay behind each other (one byte
// counter for pages, one for slots; the counters are never read back: the count is a lane sum). The counters are set to 0
// once, at entry: a reset does not wait for the squeeze stores before it, so between two rows it would overtake them on a
// card (the simulator never shows it). Every row writes K entries, kept ones and pads, so the core's rows are one stream.
// The block table is read as vectors of 64; each of its 8 groups of 8 pages is looked up with a shuffle, for all list
// vectors of a pass, over the table vectors the row's kept rows reach.
// Scalar reads: four words a row. Vector stores only, so no scalar store and no cache flush.
//
// Tensors: row_slots I32 [R], seq_meta I32 [4, R] ([0] kv_len, [1] position, below 0 idle, [3] listed), sparse_list
//   I32 [L, R], block_table I32 [B, R], out_pb I32 [K, R], out_sl I32 [K, R], out_mask U32 [K / 32, R].
// Scalars: rows, K (a multiple of 128 up to 8,192), mode, window, ring rows, ring slots, rows a page, pages in the pool.
// Index space {R}. Refused launches write nothing.
#include "banz_lane_scan.h"

#define SL_PASS 8  // list vectors looked up together

// What one row's passes need.
typedef struct {
  int row, K, mode;
  int len, q_pos;             // kept rows and position
  int window, ring, page;     // window entries, ring rows, ~slot
  int win_end, list_end;      // window entries looked at; list entries looked at (window and picks)
  int page_rows, page_shift;  // page_shift below 0: not a power of two, then
  int page_part;              // floor(2^31 / page_rows)
  int blocks, tables, pages;  // blocks of the table row, vectors of it to sweep, pages of the pool
  int cut;                    // 1: more than K entries are possible
  int5 pb_at, sl_at;          // where the squeeze stores of the row start counting (sl_stream_at)
} SlotRow;

static __local__ int64 g_page[SL_PASS], g_slot[SL_PASS], g_group[SL_PASS];
static __local__ uchar256 g_lane[SL_PASS];

static inline int sl_min(int a, int b) { return a < b ? a : b; }
static inline int sl_max(int a, int b) { return a > b ? a : b; }
static inline int sl_mod(int a, int m) { return (m & (m - 1)) == 0 ? (a & (m - 1)) : (a % m); }

static inline int sl_word(int a, int b, tensor t) {
  const int5 c = {a, b, 0, 0, 0};
  return s_i32_ld_g(gen_addr(c, t));
}

// Coordinate from which a squeeze store lands on the row's entries when the counter already stands at the K entries of each
// of the `done` rows before it: first row of the core, and the columns past K that those rows have.
static inline int5 sl_stream_at(int first, int done, int K, tensor out) {
  const int cols = (int)get_dim_size(out, 0), gap = done * (cols - K);
  int5 at = {0, first, 0, 0, 0};
  if (gap > 0) {
    at[0] = gap % cols;
    at[1] = first + gap / cols;
  }
  return at;
}

// Writes the lanes with keep = 1 behind the row's entries so far; returns the lane tally of kept entries.
static inline int64 sl_append(SlotRow w, int64 tally, int64 keep, int64 page, int64 slot, tensor out_pb, tensor out_sl) {
  if (w.cut) keep = v_i32_sel_less_i32_b(lane_sum(tally) + lane_before(keep), w.K, keep, 0);
  const bool256 on = from_bool64(v_i32_cmp_neq_b(keep, 0));
  v_i32_st_tnsr_sqz(w.pb_at, out_pb, 0, page, 0, on);
  v_i32_st_tnsr_sqz(w.sl_at, out_sl, 1, slot, 0, on);
  return tally + keep;
}

// The window's entries, oldest first: entry e of the window lies `back` positions behind the row.
static inline int64 sl_window(SlotRow w, int64 tally, tensor out_pb, tensor out_sl) {
  const int qw = sl_mod(w.q_pos, w.window), qr = w.ring == w.window ? qw : sl_mod(w.q_pos, w.ring);
#pragma clang loop unroll(disable)
  for (int s = 0; s < w.win_end; s += 64) {
    const int64 i = (int64)read_lane_id_4b_b() + s;
    int64 e = i + qw + 1;
    e = v_i32_sel_geq_i32_b(e, w.window, e - w.window, e);
    int64 back = qw - e;
    back = v_i32_sel_less_i32_b(back, 0, back + w.window, back);
    int64 at = qr - back;
    at = v_i32_sel_less_i32_b(at, 0, at + w.ring, at);
    int64 keep = v_i32_sel_less_i32_b(i, w.win_end, 1, 0);
    keep = v_i32_sel_leq_i32_b(e, w.q_pos, keep, 0);
    keep = v_i32_sel_less_i32_b(e, w.len, keep, 0);
    tally = sl_append(w, tally, keep, w.page, at, out_pb, out_sl);
  }
  return tally;
}

// x / d for x from 0 to 2^31 - 1 and d no power of two, exact: x times part = floor(2^31 / d), shifted down 31, is the
// quotient or one less. The high word of the product comes from 16 bit halves.
static inline int64 sl_divide(int64 x, int d, int part) {
  const uint64 a = (uint64)(x << 1), al = a & 0xFFFFu, ah = a >> 16;
  const unsigned int ml = (unsigned int)part & 0xFFFFu, mh = (unsigned int)part >> 16;
  const uint64 u = ah * ml + ((al * ml) >> 16);
  const uint64 v = al * mh + (u & 0xFFFFu);
  const int64 q = (int64)(ah * mh + (u >> 16) + (v >> 16));
  return v_i32_sel_geq_i32_b(x - q * d, d, q + 1, q);
}

// List entries s .. s + 63 as block and row of the page; block -1 where the entry is left out.
static inline void sl_load(SlotRow w, int j, int s, tensor list) {
  const int64 i = (int64)read_lane_id_4b_b() + s;
  const int5 c = {s, w.row, 0, 0, 0};
  int64 e = w.mode ? v_i32_ld_tnsr_b(c, list) : i;
  e = v_i32_sel_less_i32_b(e, w.len, e, -1);
  e = v_i32_sel_less_i32_b(i, w.list_end, e, -1);
  const int64 x = e - w.window;
  int64 blk = w.page_shift >= 0 ? x >> w.page_shift : sl_divide(v_i32_max_b(x, 0), w.page_rows, w.page_part);
  g_slot[j] = x - blk * w.page_rows;
  blk = v_i32_sel_less_i32_b(blk, w.blocks, blk, -1);
  blk = v_i32_sel_less_i32_b(x, 0, -1, blk);
  g_group[j] = blk >> 3;
  g_lane[j] = (uchar256)(((blk & 7) | 0x80) * 0x01010101);
  g_page[j] = -1;
}

// Table vector t (blocks 64 t ..) into the n list vectors of the pass: its lanes 0 to 7 and 8 to 15 of dual group d are
// block groups 2 d and 2 d + 1; bit 5 of a shuffle index picks between the two, the same for every lane.
static inline void sl_look_up(SlotRow w, int t, int n, tensor table) {
  const int5 c = {64 * t, w.row, 0, 0, 0};
  const int64 x = v_i32_ld_tnsr_b(c, table);
  const int64 d0 = v_i32_mov_dual_group_all_b(x, LANE_ALL, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
  const int64 d1 = v_i32_mov_dual_group_all_b(x, LANE_ALL, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
  const int64 d2 = v_i32_mov_dual_group_all_b(x, LANE_ALL, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0);
  const int64 d3 = v_i32_mov_dual_group_all_b(x, LANE_ALL, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0);
#pragma clang loop unroll(disable)
  for (int j = 0; j < n; ++j) {
    const uchar256 lo = g_lane[j], hi = lo | (uchar256)0x20;
    const int64 g = g_group[j] - 8 * t;
    int64 p = g_page[j];
    p = v_i32_shuffle_vb(d0, lo, 0, p, v_i32_cmp_eq_b(g, 0));
    p = v_i32_shuffle_vb(d0, hi, 0, p, v_i32_cmp_eq_b(g, 1));
    p = v_i32_shuffle_vb(d1, lo, 0, p, v_i32_cmp_eq_b(g, 2));
    p = v_i32_shuffle_vb(d1, hi, 0, p, v_i32_cmp_eq_b(g, 3));
    p = v_i32_shuffle_vb(d2, lo, 0, p, v_i32_cmp_eq_b(g, 4));
    p = v_i32_shuffle_vb(d2, hi, 0, p, v_i32_cmp_eq_b(g, 5));
    p = v_i32_shuffle_vb(d3, lo, 0, p, v_i32_cmp_eq_b(g, 6));
    p = v_i32_shuffle_vb(d3, hi, 0, p, v_i32_cmp_eq_b(g, 7));
    g_page[j] = p;
  }
}

// The picks behind the window, SL_PASS list vectors at a time.
static inline int64 sl_picks(SlotRow w, int64 tally, tensor list, tensor table, tensor out_pb, tensor out_sl) {
#pragma clang loop unroll(disable)
  for (int s = w.window; s < w.list_end; s += 64 * SL_PASS) {
    const int n = sl_min((w.list_end - s + 63) >> 6, SL_PASS);
#pragma clang loop unroll(disable)
    for (int j = 0; j < n; ++j) sl_load(w, j, s + 64 * j, list);
#pragma clang loop unroll(disable)
    for (int t = 0; t < w.tables; ++t) sl_look_up(w, t, n, table);
#pragma clang loop unroll(disable)
    for (int j = 0; j < n; ++j) {
      const int64 page = g_page[j];
      int64 keep = v_i32_sel_less_i32_b(page, w.pages, 1, 0);
      keep = v_i32_sel_less_i32_b(page, 0, 0, keep);
      tally = sl_append(w, tally, keep, page, g_slot[j], out_pb, out_sl);
    }
  }
  return tally;
}

// Pads behind the kept entries up to K, then the mask words: the low n bits of the row.
static inline void sl_finish(SlotRow w, int64 tally, tensor out_pb, tensor out_sl, tensor out_mask) {
  const int64 n = lane_sum(tally), lid = (int64)read_lane_id_4b_b();
  const int64 left = w.K - n;
#pragma clang loop unroll(disable)
  for (int i = 0; i < w.K; i += 64) {
    const bool256 on = from_bool64(v_i32_cmp_less_b(lid + i, left));
    v_i32_st_tnsr_sqz(w.pb_at, out_pb, 0, 0, 0, on);
    v_i32_st_tnsr_sqz(w.sl_at, out_sl, 1, -1, 0, on);
  }
  const int words = w.K >> 5;
#pragma clang loop unroll(disable)
  for (int i = 0; i < words; i += 64) {
    const int64 bits = n - ((lid + i) << 5);
    uint64 m = v_u32_shl_b(1u, bits) - 1u;
    m = v_u32_sel_geq_i32_b(bits, 32, LANE_ALL, m);
    m = v_u32_sel_leq_i32_b(bits, 0, 0u, m);
    const int5 c = {i, w.row, 0, 0, 0};
    v_u32_st_tnsr_partial(c, out_mask, m, sl_min(words - i, 64) - 1, 0);
  }
}

// The picks' bounds of an active row: the last block its kept rows reach inside the table sets the sweep's length.
static inline SlotRow sl_pick_bounds(SlotRow w, int listed) {
  if (w.page_rows <= 0 || w.pages <= 0 || w.blocks <= 0 || w.len <= w.window || listed <= w.window) return w;
  const int far = w.len - 1 - w.window;
  const int last = sl_min(w.page_shift >= 0 ? far >> w.page_shift : far / w.page_rows, w.blocks - 1);
  w.tables = (last >> 6) + 1;
  w.list_end = w.mode ? listed : sl_min(listed, w.window + (last + 1) * w.page_rows);
  return w;
}

// Row w.row's constants; an idle row keeps no entries (win_end and list_end 0).
static inline SlotRow sl_row(SlotRow w, int ring_slots, tensor row_slots, tensor seq_meta, tensor list, tensor table) {
  w.len = sl_word(0, w.row, seq_meta);
  w.q_pos = sl_word(1, w.row, seq_meta);
  int listed = w.len;
  if (w.mode) listed = w.row < (int)get_dim_size(list, 1) ? sl_min(sl_word(3, w.row, seq_meta), (int)get_dim_size(list, 0)) : 0;
  const int slot = sl_word(w.row, 0, row_slots);
  w.page = ~slot;
  w.blocks = w.row < (int)get_dim_size(table, 1) ? (int)get_dim_size(table, 0) : 0;
  w.win_end = w.list_end = w.tables = 0;
  if (w.q_pos >= 0 && w.len > 0 && listed > 0) {
    if (w.window > 0 && w.ring > 0 && slot >= 0 && slot < ring_slots) w.win_end = w.mode ? sl_min(w.window, listed) : w.window;
    w = sl_pick_bounds(w, listed);
  }
  w.cut = w.win_end + sl_max(w.list_end - w.window, 0) > w.K;
  return w;
}

// Whether the scalars and the outputs' widths are ones the contract takes.
static inline int sl_launch_ok(int rows, int K, int mode, tensor seq_meta, tensor out_pb, tensor out_sl, tensor out_mask) {
  if (rows <= 0 || K < 128 || K > 8192 || (K & 127) != 0 || (mode != 0 && mode != 1)) return 0;
  return (int)get_dim_size(seq_meta, 0) >= 4 && (int)get_dim_size(out_pb, 0) >= K && (int)get_dim_size(out_sl, 0) >= K &&
         (int)get_dim_size(out_mask, 0) >= (K >> 5);
}

void main(tensor row_slots, tensor seq_meta, tensor sparse_list, tensor block_table, tensor out_pb, tensor out_sl,
          tensor out_mask, int rows, int k_keys, int mode, int win_size, int ring_rows, int ring_slots, int block_tokens,
          int num_cache_blocks) {
  if (!sl_launch_ok(rows, k_keys, mode, seq_meta, out_pb, out_sl, out_mask)) return;
  int r_end = sl_min(rows, sl_min((int)get_dim_size(row_slots, 0), (int)get_dim_size(seq_meta, 1)));
  r_end = sl_min(r_end, sl_min((int)get_dim_size(out_pb, 1), sl_min((int)get_dim_size(out_sl, 1), (int)get_dim_size(out_mask, 1))));
  const int5 off = get_index_space_offset(), size = get_index_space_size();
  r_end = sl_min(r_end, off[0] + size[0]);
  cache_invalidate(SW_D | SW_RST_D_PREF);  // the rows' words are new every step at the same place
  SlotRow w;
  w.K = k_keys;
  w.mode = mode;
  w.window = sl_max(win_size, 0);
  w.ring = ring_rows;
  w.page_rows = block_tokens;
  w.page_shift = -1;
  if (block_tokens > 0 && (block_tokens & (block_tokens - 1)) == 0) {
    w.page_shift = (int)s_u32_find_first((unsigned int)block_tokens, SW_FIND_ONE | SW_LSB);
  }
  w.page_part = w.page_shift < 0 && block_tokens > 0 ? 0x7FFFFFFF / block_tokens : 0;
  w.pages = num_cache_blocks;
  const int first = sl_max(off[0], 0);
  reset_sqz_cntr(0, 0);
  reset_sqz_cntr(1, 0);
#pragma clang loop unroll(disable)
  for (int r = first; r < r_end; ++r) {
    w.row = r;
    w.pb_at = sl_stream_at(first, r - first, k_keys, out_pb);
    w.sl_at = sl_stream_at(first, r - first, k_keys, out_sl);
    w = sl_row(w, ring_slots, row_slots, seq_meta, sparse_list, block_table);
    int64 tally = 0;
    if (w.win_end > 0) tally = sl_window(w, tally, out_pb, out_sl);
    if (w.list_end > 0) tally = sl_picks(w, tally, sparse_list, block_table, out_pb, out_sl);
    sl_finish(w, tally, out_pb, out_sl, out_mask);
  }
}
