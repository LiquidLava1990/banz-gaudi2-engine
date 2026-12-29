// Key list emit in vectors (any model with a top-k key index): one row's selection (the select launch's bits and meta)
// into its list in slot order, which is position order. Same tensors, scalars, grid and bytes as the emit kernels it
// stands in for (kernels/common/banz_key_list_emit.h has the contract); held byte for byte by
// kernels/tests/key_list_squeeze.
//
// Mode 0 (top-k list): every slot above T and the first m slots equal to T become entries entry0, entry0 + 1, .. valued
//   position + voff, where the position of slot s is s, or cand[s / 8, r] * 8 + s % 8 with candidates; positions at or past
//   C (or without a candidate block) give -1.
// Mode 1 (candidate blocks): the kept blocks' ids, ascending; the select marks a block at its first slot.
// Entries behind the last one get -1 up to L; entries below entry0 and padding rows (position -1) keep their bytes.
//
// How: a batch of 1,024 slots is one vector of words, word 8 g + c (lane c of group g) for slots 128 c + 16 g + i: above
// bits low, equal bits high. The budget m goes over the words by a running count (kq_limit). Then 64 slots a pass: a
// shuffle gives each dual group its word, each lane tests its own bit, a squeeze store writes the kept lanes behind each
// other. Mode 1 has 2 flags a word: they fold into one word a lane first, 2 passes a batch instead of 16.
// One stream a core: the squeeze counter is set once, at entry, before the first store. A reset does not wait for the
// squeeze stores before it, so between two rows it overtakes them on a card (results/VECLIST2_CAUSE.md; the simulator
// never shows it), and a first coordinate other than 0 is not safe either. So every row writes its whole line behind the
// line before it, from the first row's coordinate 0 on: entries below entry0, and padding rows between two rows, go
// through the stream with the bytes they hold (nobody else writes the list while this runs: the host fills it before the
// step). Padding rows before the first and behind the last row are not touched.
// Taken from the select as it writes them: at most K kept slots, no bits in a word without a summary flag (so the
// summary is not read). Scalar reads: four words a row. Vector stores only.
//
// Tensors: positions I32 [R], meta I32 [64, R] (m, K, n), bits I32 [W, R], summ I32 [Ws, R], cand I32 [MC, R] (read only by
//   mode 0 with candidates), list I32 [L, R]. Scalars: mode, ratio, use_cand, entry0, voff. Index space {1, R}.
// Refused launches write nothing (meta narrower than 4, entry0 outside 0..L, mode or use_cand not 0 or 1, ratio below 1);
// a row whose n needs more words than bits or summ hold, or more candidate entries than MC, keeps no entries.
#include "banz_lane_scan.h"

#define KQ_KEEP _Pragma("clang loop unroll(disable)")
#define KQ_FORM static inline __attribute__((always_inline))

// What one row's batches need.
typedef struct {
  int use_cand, voff;
  int row, C;
  int batches, m, room;  // batches to walk, budget of equal slots, entries from entry0 to L
  int cut;               // 1: more than `room` slots may be kept
  int5 at;               // the stream's start: the line of the core's first row
} KqRow;

static inline int kq_word(int a, int b, tensor t) {
  const int5 c = {a, b, 0, 0, 0};
  return s_i32_ld_g(gen_addr(c, t));
}

static inline int64 kq_count(int64 x) { return (int64)v_u32_popcnt_b((uint64)x, SW_COUNT_ONES) & 0xFF; }

// Whether a word holds at most `left` set bits under `mask`: 1 or 0.
static inline int64 kq_fits(int64 word, int64 mask, int64 left) {
  return v_i32_sel_leq_i32_b(kq_count(word & mask), left, 1, 0);
}

// The lowest `left` set bits of each 16 bit word (all when it has no more): its longest prefix that holds no more, found
// to 4 bits, then to the bit.
static inline int64 kq_lowest(int64 word, int64 count, int64 left) {
  int64 pos = (kq_fits(word, 0xF, left) + kq_fits(word, 0xFF, left) + kq_fits(word, 0xFFF, left)) << 2;
  const int64 end = v_i32_shl_b(1, pos);
  pos = pos + kq_fits(word, end * 2 - 1, left) + kq_fits(word, end * 4 - 1, left) + kq_fits(word, end * 8 - 1, left);
  return v_i32_sel_leq_i32_b(count, left, word, word & (v_i32_shl_b(1, pos) - 1));
}

// Two batches' kept bits and the set bits of the row up to their end.
typedef struct {
  int64 a, b, seen;
} KqPair;

// What is left of `left` for each word after the words before it in slot order.
static inline int64 kq_left(int64 count, int64 left) {
  const int64 above = lane_groups_onto(0, count);  // the same lane in the groups before
  const int64 lanes = lane_groups_sum(count);     // the lane in all groups
  return left - above - (lane_group_scan(lanes) - lanes);
}

// Keeps the first `limit` set bits of a row over its batches, in slot order; w.seen: set bits of the batches before.
KQ_FORM KqPair kq_limit(KqPair w, int limit) {
  const int64 na = kq_count(w.a), nb = kq_count(w.b);
  const int64 left = limit - w.seen, more = left - lane_sum(na);
  w.a = kq_lowest(w.a, na, kq_left(na, left));
  w.b = kq_lowest(w.b, nb, kq_left(nb, more));
  w.seen = limit - more + lane_sum(nb);
  return w;
}

// One pass: lanes whose bit is set in `none` are left out.
KQ_FORM void kq_store(KqRow w, int64 none, int64 bit, int64 value, tensor list) {
  v_i32_st_tnsr_sqz(w.at, list, 0, value, 0, from_bool64(v_i32_cmp_eq_b(none, bit, SW_MASK_EQ_ZERO)));
}

// Mode 1: block ids of batch b.
KQ_FORM void kq_blocks(KqRow w, int b, int64 take, tensor list) {
  const int64 lid = (int64)read_lane_id_4b_b(), group = lid >> 3;
  const int64 flags = (take & 1) | ((take >> 7) & 2);
  const int64 none = ~lane_groups_sum(v_i32_shl_b(flags, group << 1));  // bit i of lane c: block 16 c + i
  const int64 bit = v_i32_shl_b(1, lid & 15), dual = lid >> 4, id = lid + 128 * b;
  kq_store(w, v_i32_shuffle_b(none, lane_pick(dual), 0, 0), bit, id, list);
  kq_store(w, v_i32_shuffle_b(none, lane_pick(dual + 4), 0, 0), bit, id + 64, list);
}

// Mode 0: the 512 slots from `first` on, 128 a pair of passes. word: shuffle index of the first pair's words, the others
// are the lanes behind; ids: the slots' 64 block ids, turned by a dual group a pair.
KQ_FORM void kq_turn(KqRow w, int64 lo, int64 hi, uchar256 word, int64 first, int64 ids, int use_cand, tensor list) {
  const int64 lid = (int64)read_lane_id_4b_b(), bit = v_i32_shl_b(1, lid & 15);
  const uchar256 block = (uchar256)((0x80 | (lid >> 3)) * 0x01010101);
#pragma clang loop unroll(full)
  for (int c = 0; c < 4; ++c) {
    int64 p0 = first + lid + 128 * c, p1 = p0 + 64;
    if (use_cand) {
      const int64 here = v_i32_mov_dual_group_all_b(ids, LANE_ALL, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
      const int64 b0 = v_i32_shuffle_b(here, block, 0, 0), b1 = v_i32_shuffle_b(here, block | (uchar256)0x20, 0, 0);
      p0 = v_i32_sel_less_i32_b(b0, 0, w.C, (b0 << 3) + (lid & 7));  // no block: as past C
      p1 = v_i32_sel_less_i32_b(b1, 0, w.C, (b1 << 3) + (lid & 7));
      ids = v_i32_mov_dual_group_all_b(ids, LANE_ALL, 1, 2, 3, 0, MkWrA(3, 3, 3, 3), 0);
    }
    const uchar256 from = word + (uchar256)c;
    kq_store(w, v_i32_shuffle_b(lo, from, 0, 0), bit, v_i32_sel_less_i32_b(p0, w.C, p0 + w.voff, -1), list);
    kq_store(w, v_i32_shuffle_b(hi, from, 0, 0), bit, v_i32_sel_less_i32_b(p1, w.C, p1 + w.voff, -1), list);
  }
}

// Mode 0: positions of batches b and b + 1, half a batch a turn. A turn's passes take 128 slots a lane of the words, 64
// from groups 0 to 3 and 64 from groups 4 to 7.
KQ_FORM void kq_slots(KqRow w, int b, KqPair take, tensor cand, tensor list) {
  const int64 lid = (int64)read_lane_id_4b_b();
  uchar256 word = (uchar256)((0x80 | ((lid & 16) << 1)) * 0x01010101);  // dual group d: lane 0 of group d % 2
  int64 none = ~take.a, first = 1024 * b;
  KQ_KEEP
  for (int turn = 0; turn < 4; ++turn) {
    const int64 lo = v_i32_mov_dual_group_all_b(none, LANE_ALL, 0, 0, 1, 1, MkWrA(3, 3, 3, 3), 0);
    const int64 hi = v_i32_mov_dual_group_all_b(none, LANE_ALL, 2, 2, 3, 3, MkWrA(3, 3, 3, 3), 0);
    if (w.use_cand) {
      const int5 at = {128 * b + 64 * turn, w.row, 0, 0, 0};
      kq_turn(w, lo, hi, word, first, v_i32_ld_tnsr_b(at, cand), 1, list);
    } else {
      kq_turn(w, lo, hi, word, first, 0, 0, list);
    }
    word = word ^ (uchar256)4;  // the other four lanes
    first = first + 512;
    if (turn == 1) none = ~take.b;
  }
}

// The kept entries of a row, two batches a turn (built once a mode); returns their number as a tally over the lanes.
KQ_FORM int64 kq_row(int mode, KqRow w, tensor bits, tensor cand, tensor list) {
  int64 tally = 0;
  KqPair equal, listed;
  equal.seen = listed.seen = 0;
  KQ_KEEP
  for (int b = 0; b < w.batches; b += 2) {
    const int5 at = {64 * b, w.row, 0, 0, 0}, next = {64 * b + 64, w.row, 0, 0, 0};
    const int64 wa = v_i32_ld_tnsr_b(at, bits), wb = v_i32_ld_tnsr_b(next, bits, 0, 0, b + 1 < w.batches);
    equal.a = (wa >> 16) & 0xFFFF;
    equal.b = (wb >> 16) & 0xFFFF;
    equal = kq_limit(equal, w.m);
    listed.a = (wa & 0xFFFF) | equal.a;
    listed.b = (wb & 0xFFFF) | equal.b;
    if (w.cut) listed = kq_limit(listed, w.room);
    tally = tally + kq_count(listed.a) + kq_count(listed.b);
    if (mode) {
      kq_blocks(w, b, listed.a, list);
      kq_blocks(w, b + 1, listed.b, list);
    } else {
      kq_slots(w, b, listed, cand, list);
    }
  }
  return tally;
}

// -1 behind the entries, up to L.
static inline void kq_tail(KqRow w, int64 tally, tensor list) {
  int64 left = w.room - lane_sum(tally) - (int64)read_lane_id_4b_b();
  KQ_KEEP
  for (int i = 0; i < w.room; i += 64) {
    v_i32_st_tnsr_sqz(w.at, list, 0, -1, 0, from_bool64(v_i32_cmp_grt_b(left, 0)));
    left = left - 64;
  }
}

// The first n entries of line `line` once more, as they are.
static inline void kq_same(KqRow w, int line, int n, tensor list) {
  const int64 lid = (int64)read_lane_id_4b_b();
  KQ_KEEP
  for (int i = 0; i < n; i += 64) {
    const int5 at = {i, line, 0, 0, 0};
    v_i32_st_tnsr_sqz(w.at, list, 0, v_i32_ld_tnsr_b(at, list), 0, from_bool64(v_i32_cmp_less_b(lid, n - i)));
  }
}

// Batches of n slots, 0 when they do not fit the bitmap, summary and candidate tensors.
static inline int kq_batches(int n, int use_cand, tensor bits, tensor summ, tensor cand) {
  const int nbt = (n + 1023) >> 10;
  if (n < 0 || (int)get_dim_size(bits, 0) < 64 * nbt || (int)get_dim_size(summ, 0) < 64 * ((nbt + 15) >> 4)) return 0;
  return use_cand && (int)get_dim_size(cand, 0) < ((n + 7) >> 3) ? 0 : nbt;
}

void main(tensor positions, tensor meta, tensor bits, tensor summ, tensor cand, tensor list, int mode, int ratio,
          int use_cand, int entry0, int voff) {
  if ((int)get_dim_size(meta, 0) < 4 || entry0 < 0 || entry0 >= (int)get_dim_size(list, 0) || ratio < 1) return;
  if ((mode != 0 && mode != 1) || (use_cand != 0 && use_cand != 1)) return;
  const int5 off = get_index_space_offset(), size = get_index_space_size();
  const int end = off[1] + size[1];
  KqRow w;
  w.use_cand = !mode && use_cand;
  w.voff = voff;
  w.room = (int)get_dim_size(list, 0) - entry0;
  int next = -1;  // the line the stream stands at; -1 before the first row
  reset_sqz_cntr(0, 0);
  KQ_KEEP
  for (int row = off[1]; row < end; ++row) {
    const int pos = kq_word(row, 0, positions);
    if (pos < 0) continue;
    const int K = kq_word(1, row, meta);
    if (next < 0) {
      const int5 at = {0, row, 0, 0, 0};
      w.at = at;
      next = row;
    }
    w.row = row;
    w.C = (pos + 1) / ratio;
    w.m = kq_word(0, row, meta);
    w.cut = K > w.room;
    w.batches = K > 0 ? kq_batches(kq_word(2, row, meta), w.use_cand, bits, summ, cand) : 0;
    KQ_KEEP
    for (; next < row; ++next) kq_same(w, next, w.room + entry0, list);
    kq_same(w, row, entry0, list);
    kq_tail(w, mode ? kq_row(1, w, bits, cand, list) : kq_row(0, w, bits, cand, list), list);
    next = row + 1;
  }
}
