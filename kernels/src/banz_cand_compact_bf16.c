// Per row compact after a union score, any model with per row candidate lists: each row's own scores out of its
// group's union scores into the layout its pick reads today (slot 8 i + k holds the score of key own[i] * 8 + k,
// -inf from the last own slot to the end of that 128 slot tile, nothing past it). A score depends on (row, key)
// alone, so the result is byte for byte the per row score's. Host reference: engine/include/banz/core/cand_union.hpp
// (banz::core::cand_compact_row).
// Tensors: uscores I32 [SU / 2, R] (BF16 pairs, row r holds its group's union slots), union I32 [UC, G] (ascending, -1
//   after the last), rowgroup I32 [R] (the row's group, below 0 for padding: the row is untouched), lists I32 [MC, R]
//   (the row's own list), out I32 [S / 2, R] (BF16 pairs, today's layout), rmeta I32 [R] (own blocks not found in the
//   union: 0 is exact, else the row's out is not to be read; -1 when its tile end passes S).
// No SRFs. Index space {1, R}: one member a row. 8 keys a block: 4 pair words, copied as words.

#define CC_NEG_INF_PAIR ((int)0xFF80FF80u)

static inline int cc_ld(tensor t, int a, int b) {
  const int5 c = {a, b, 0, 0, 0};
  return s_i32_ld_g(gen_addr(c, t));
}

static inline void cc_st(tensor t, int a, int b, int v) {
  const int5 c = {a, b, 0, 0, 0};
  s_i32_st_g(gen_addr(c, t), v);
}

// Entries of the row's own list before its first -1.
static int cc_own_len(tensor lists, int row) {
  const int mc = (int)get_dim_size(lists, 0);
  int n = 0;
  while (n < mc && cc_ld(lists, n, row) >= 0) ++n;
  return n;
}

static void cc_row(int row, tensor us, tensor uni, tensor rowgroup, tensor lists, tensor out, tensor rmeta) {
  const int g = cc_ld(rowgroup, row, 0);
  if (g < 0) return;
  const int uc = (int)get_dim_size(uni, 0), su2 = (int)get_dim_size(us, 0), s2 = (int)get_dim_size(out, 0);
  const int n = cc_own_len(lists, row), end2 = (n * 8 + 127) / 128 * 64;
  if (end2 > s2) {
    cc_st(rmeta, row, 0, -1);
    return;
  }
  int j = 0, miss = 0;
  for (int i = 0; i < n; ++i) {
    const int b = cc_ld(lists, i, row);
    int u = j < uc ? cc_ld(uni, j, g) : -1;
    while (u >= 0 && u < b) {
      j += 1;
      u = j < uc ? cc_ld(uni, j, g) : -1;
    }
    if (u != b || 4 * j + 4 > su2) {
      miss += 1;
      continue;
    }
#ifdef CAND_COMPACT_NEG_CONTROL
    const int src = (j + 1 < uc && 4 * j + 8 <= su2) ? j + 1 : j;  // planted fault: one union entry late
#else
    const int src = j;
#endif
    for (int w = 0; w < 4; ++w) cc_st(out, 4 * i + w, row, cc_ld(us, 4 * src + w, row));
  }
  for (int w = 4 * n; w < end2; ++w) cc_st(out, w, row, CC_NEG_INF_PAIR);
  cc_st(rmeta, row, 0, miss);
}

void main(tensor us, tensor uni, tensor rowgroup, tensor lists, tensor out, tensor rmeta) {
  const int5 off = get_index_space_offset(), size = get_index_space_size();
  for (int row = off[1]; row < off[1] + size[1]; ++row) cc_row(row, us, uni, rowgroup, lists, out, rmeta);
}
