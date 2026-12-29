// Key list emit, short entry path (any model with a top-k key index): one row's selection (the select launch's bits,
// summary and meta) into its list in slot order, which is position order. Same contract and bytes as the live emit
// kernel it replaces through BANZ_TPC_VARIANTS. What differs: the live kernel takes 5 or 6 branches an entry (grid
// test, vector or single store, flush test, value by mode), each with its delay slots. Here a word whose entries all
// fit the open 64 entry vector (scalar popcount) goes through one loop per value form with no flush or grid test;
// only the word that fills the vector, or a list off the 64 entry grid, takes the entry by entry path.
// Mode 0 (top-k list): every slot above T and the first m slots equal to T become entries entry0, entry0 + 1, ..
//   valued position + voff, where the position of slot s is s, or cand[s / 8, r] * 8 + s % 8 with candidates;
//   positions at or past C (or without a candidate block) give -1.
// Mode 1 (candidate blocks): the kept blocks' ids, ascending.
// Every entry after the last one written gets -1 up to L; entries below entry0 and padding rows (position -1) are
// never written.
// Tensors: positions I32 [R], meta I32 [64, R] (m, K, n), bits I32 [W, R], summ I32 [Ws, R], cand I32 [MC, R]
//   (read only by mode 0 with candidates), list I32 [L, R]. Word w of batch b covers slots 1024 b + 128 (w % 8) +
//   16 (w / 8): above bits low, equal bits high; summary bit (w % 16) of word 64 (b / 16) + b % 16 + 16 (w / 16).
// The row state sits in kernel globals as in the live kernel; the compiler keeps them in registers (checked: no
// local memory access but the tensor descriptors in either build).
#ifndef BANZ_KEY_LIST_EMIT_H
#define BANZ_KEY_LIST_EMIT_H

static __local__ int   kl_st[4];  // [0] next entry, [1] equal slots left, [2] open vector's first entry (-1), [3] held
static __local__ int64 kl_vbuf;   // the open 64 entry vector (one 256 B store when full)

// The row walk is built once per value form (mode 1; mode 0 with candidates; mode 0 plain): key_list_emit_rows passes
// mode and use_cand as constants into these always inlined parts, so the per word and per entry form tests fold away.
#define KL_FORM static inline __attribute__((always_inline))

static inline int kl_ld(tensor t, int a, int row) {
  const int5 c = {a, row, 0, 0, 0};
  return s_i32_ld_g(gen_addr(c, t));
}

// One entry, the general way: into the open vector (stored when full) or, off the 64 entry grid, alone.
static inline void kl_push(int val, int row, int L, tensor list) {
  const int e = kl_st[0];
  if (e >= L) return;
  if (kl_st[3] == 0 && (e & 63) == 0 && e + 64 <= L) kl_st[2] = e;
  kl_st[0] = e + 1;
  if (kl_st[2] < 0) {
    const int5 c = {e, row, 0, 0, 0};
    s_i32_st_g(gen_addr(c, list), val);
    return;
  }
  kl_vbuf = v_i32_sel_eq_u32_b(read_lane_id_4b_b(), (unsigned int)kl_st[3], (int64)val, kl_vbuf);
  if (kl_st[3] + 1 < 64) {
    kl_st[3] += 1;
    return;
  }
  const int5 c = {kl_st[2], row, 0, 0, 0};
  v_i32_st_tnsr(c, list, kl_vbuf);
  kl_st[3] = 0;
  kl_st[2] = (e + 1 + 64 <= L) ? (e + 1) : -1;
}

// The value of slot s (bit i of its word) under the mode: block id, or position + voff, -1 past C.
static inline int kl_value(int s, int i, int cb0, int cb1, int C, int mode, int use_cand, int voff) {
  if (mode) return s >> 3;
  int p = s;
  if (use_cand) {
    const int cb = (i < 8) ? cb0 : cb1;
    p = cb < 0 ? -1 : 8 * cb + (s & 7);
  }
  return (p >= 0 && p < C) ? (p + voff) : -1;
}

static inline int kl_count(int take) { return (int)s_u32_popcnt((unsigned int)take, SW_COUNT_ONES); }

static inline int kl_first(int bits) { return (int)s_u32_find_first((unsigned int)bits, SW_FIND_ONE | SW_LSB); }

// All `take` bits of a word into lanes lane, lane + 1, .. of v, which has room for them (no flush, no grid test):
// one loop per value form.
static inline int64 kl_bits(int64 v, uint64 lid, int lane, int take, int slot0, int cb0, int cb1, int C, int mode,
                            int use_cand, int voff) {
  if (mode) {
    for (; take != 0; take &= take - 1, ++lane)
      v = v_i32_sel_eq_u32_b(lid, (unsigned int)lane, (int64)((slot0 + kl_first(take)) >> 3), v);
  } else if (!use_cand) {
    for (; take != 0; take &= take - 1, ++lane) {
      const int p = slot0 + kl_first(take);
      v = v_i32_sel_eq_u32_b(lid, (unsigned int)lane, (int64)(p < C ? p + voff : -1), v);
    }
  } else {
    for (; take != 0; take &= take - 1, ++lane) {
      const int i = kl_first(take);
      v = v_i32_sel_eq_u32_b(lid, (unsigned int)lane, (int64)kl_value(slot0 + i, i, cb0, cb1, C, 0, 1, voff), v);
    }
  }
  return v;
}

// Whether cnt more entries fit the open vector with no flush and stay inside the list.
static inline int kl_room(int cnt, int L) { return kl_st[2] >= 0 && kl_st[3] + cnt < 64 && kl_st[0] + cnt <= L; }

// The open vector took cnt entries.
static inline void kl_took(int64 v, int cnt) {
  kl_vbuf = v;
  kl_st[3] += cnt;
  kl_st[0] += cnt;
}

// One 16 slot word: its above bits plus equal bits while the budget lasts, in slot order.
KL_FORM void kl_word(int word, int slot0, int cb0, int cb1, int row, int C, int mode, int use_cand, int voff,
                    tensor list) {
  const int L = (int)get_dim_size(list, 0);
  int take = word & 0xFFFF, eq = (word >> 16) & 0xFFFF;
  for (; eq != 0 && kl_st[1] > 0; kl_st[1] -= 1) {
    take |= eq & -eq;
    eq &= eq - 1;
  }
  const int cnt = kl_count(take);
  if (kl_room(cnt, L)) {
    kl_took(kl_bits(kl_vbuf, read_lane_id_4b_b(), kl_st[3], take, slot0, cb0, cb1, C, mode, use_cand, voff), cnt);
    return;
  }
  while (take != 0 && kl_st[0] < L) {
    const int i = kl_first(take);
    take &= take - 1;
    kl_push(kl_value(slot0 + i, i, cb0, cb1, C, mode, use_cand, voff), row, L, list);
  }
}

// Chunk c of batch b (slots 1024 b + 128 c ..): the flagged words in group order (`fl` bit g for group g, word
// 8 g + c); with candidates, a word's two block ids only where its taken slots need them.
KL_FORM void kl_chunk(int b, int c, int fl, int row, int C, int mode, int use_cand, int voff, tensor bits, tensor cand,
                     tensor list) {
  const int L = (int)get_dim_size(list, 0);
  for (; fl != 0 && kl_st[0] < L; fl &= fl - 1) {
    const int g = kl_first(fl);
    const int word = kl_ld(bits, 64 * b + 8 * g + c, row), slot0 = 1024 * b + 128 * c + 16 * g;
    const int need = (!mode && use_cand) ? word | (word >> 16) : 0;  // slots that may be taken
    const int cb0 = (need & 0xFF) ? kl_ld(cand, slot0 >> 3, row) : -1;
    const int cb1 = (need & 0xFF00) ? kl_ld(cand, (slot0 >> 3) + 1, row) : -1;
    kl_word(word, slot0, cb0, cb1, row, C, mode, use_cand, voff, list);
  }
}

// Batch b (slots 1024 b ..): chunk c ascending, then group g; word 8 g + c, flagged in the summary words.
KL_FORM void kl_batch(int b, int row, int C, int mode, int use_cand, int voff, tensor bits, tensor summ, tensor cand,
                     tensor list) {
  const int sb = 64 * (b >> 4) + (b & 15);
  const int f0 = kl_ld(summ, sb, row), f1 = kl_ld(summ, sb + 16, row);
  const int f2 = kl_ld(summ, sb + 32, row), f3 = kl_ld(summ, sb + 48, row);
  if ((f0 | f1 | f2 | f3) == 0) return;
  for (int c = 0; c < 8 && kl_st[0] < (int)get_dim_size(list, 0); ++c) {
    // Group g's flag: bit (8 g + c) % 16 of summary word g / 2.
    const int fl = ((f0 >> c) & 1) | (((f0 >> (c + 8)) & 1) << 1) | (((f1 >> c) & 1) << 2) |
                   (((f1 >> (c + 8)) & 1) << 3) | (((f2 >> c) & 1) << 4) | (((f2 >> (c + 8)) & 1) << 5) |
                   (((f3 >> c) & 1) << 6) | (((f3 >> (c + 8)) & 1) << 7);
    if (fl != 0) kl_chunk(b, c, fl, row, C, mode, use_cand, voff, bits, cand, list);
  }
}

// Whether n slots fit the bitmap, summary and candidate tensors.
static inline int kl_fits(int n, int mode, int use_cand, tensor bits, tensor summ, tensor cand) {
  const int nbt = (n + 1023) / 1024;
  if (n < 0 || (int)get_dim_size(bits, 0) < 64 * nbt || (int)get_dim_size(summ, 0) < 64 * ((nbt + 15) / 16)) return 0;
  return mode || !use_cand || (int)get_dim_size(cand, 0) >= (n + 7) / 8;
}

// After the last entry: the open vector padded with -1 as one store, then -1 up to L.
static void kl_tail(int row, int L, tensor list) {
  const int64 neg1 = -1;
  int e = kl_st[0];
  if (kl_st[2] >= 0 && kl_st[3] > 0) {
    const int64 out_v = v_i32_sel_less_i32_b((int64)read_lane_id_4b_b(), kl_st[3], kl_vbuf, neg1);
    const int5 c = {kl_st[2], row, 0, 0, 0};
    v_i32_st_tnsr(c, list, out_v);
    e = kl_st[2] + 64;
  }
  for (; (e & 63) != 0 && e < L; ++e) {
    const int5 c = {e, row, 0, 0, 0};
    s_i32_st_g(gen_addr(c, list), -1);
  }
  for (; e + 64 <= L; e += 64) {
    const int5 c = {e, row, 0, 0, 0};
    v_i32_st_tnsr(c, list, neg1);
  }
  for (; e < L; ++e) {
    const int5 c = {e, row, 0, 0, 0};
    s_i32_st_g(gen_addr(c, list), -1);
  }
}

KL_FORM void kl_row(int row, int mode, int ratio, int use_cand, int entry0, int voff, tensor positions, tensor meta,
                   tensor bits, tensor summ, tensor cand, tensor list) {
  const int pos = kl_ld(positions, row, 0);
  if (pos < 0) return;
  const int L = (int)get_dim_size(list, 0), C = (pos + 1) / ratio, K = kl_ld(meta, 1, row), n = kl_ld(meta, 2, row);
  kl_st[0] = entry0;
  kl_st[1] = kl_ld(meta, 0, row);
  kl_st[2] = ((entry0 & 63) == 0 && entry0 + 64 <= L) ? entry0 : -1;
  kl_st[3] = 0;
  const int batches = (K > 0 && kl_fits(n, mode, use_cand, bits, summ, cand)) ? (n + 1023) / 1024 : 0;
  for (int b = 0; b < batches && kl_st[0] < L; ++b) kl_batch(b, row, C, mode, use_cand, voff, bits, summ, cand, list);
  kl_tail(row, L, list);
}

// Refused launches write nothing (meta narrower than 4, entry0 outside 0..L, mode or use_cand not 0 or 1, ratio
// below 1); a row whose n needs more bits or summ words than the tensors hold, or more candidate entries than MC,
// keeps no entries (all -1 from entry0). Index space {1, R}: one member per row.
static inline void key_list_emit_rows(tensor positions, tensor meta, tensor bits, tensor summ, tensor cand,
                                      tensor list, int mode, int ratio, int use_cand, int entry0, int voff) {
  if ((int)get_dim_size(meta, 0) < 4 || entry0 < 0 || entry0 > (int)get_dim_size(list, 0) || ratio < 1) return;
  if ((mode != 0 && mode != 1) || (use_cand != 0 && use_cand != 1)) return;
  const int5 off = get_index_space_offset(), size = get_index_space_size();
  const int  end = off[1] + size[1];
  // Mode 1 never reads use_cand (values are block ids, kl_fits passes on mode), so it is built with 0.
  if (mode) {
    for (int row = off[1]; row < end; ++row) kl_row(row, 1, ratio, 0, entry0, voff, positions, meta, bits, summ, cand, list);
  } else if (use_cand) {
    for (int row = off[1]; row < end; ++row) kl_row(row, 0, ratio, 1, entry0, voff, positions, meta, bits, summ, cand, list);
  } else {
    for (int row = off[1]; row < end; ++row) kl_row(row, 0, ratio, 0, entry0, voff, positions, meta, bits, summ, cand, list);
  }
}

#endif  // BANZ_KEY_LIST_EMIT_H
