// Candidate list union, any model with per row candidate lists: one ascending list without repeats for each group of
// rows (a chat's rows), so the group's keys are gathered and scored once. Host reference and exactness rule:
// engine/include/banz/core/cand_union.hpp (banz::core::cand_union).
// Tensors: lists I32 [MC, R] (row r's list ascending, -1 after the last), groups I32 [2, G] (first row, rows; at most
//   8 rows, 0 rows an empty group), union I32 [UC, G] (the group's union ascending, -1 after the last), meta I32
//   [4, G] (count written, 1 when the union passed UC and was cut there, the longest own list or -1 when cut, 0).
// No SRFs. Index space {1, G}: one member a group. A group of more than 8 rows or past R writes count 0 and
//   overflow 1. Merge of the rows' heads, one scalar step an output entry.

#define CU_MAX_ROWS 8
#define CU_END 0x7FFFFFFF

static __local__ int g_head[CU_MAX_ROWS];
static __local__ int g_cur[CU_MAX_ROWS];

static inline int cu_ld(tensor t, int a, int b) {
  const int5 c = {a, b, 0, 0, 0};
  return s_i32_ld_g(gen_addr(c, t));
}

static inline void cu_st(tensor t, int a, int b, int v) {
  const int5 c = {a, b, 0, 0, 0};
  s_i32_st_g(gen_addr(c, t), v);
}

// Row k's entry at its head, CU_END past its last.
static inline int cu_next(tensor lists, int mc, int row, int head) {
  if (head >= mc) return CU_END;
  const int v = cu_ld(lists, head, row);
  return v < 0 ? CU_END : v;
}

static void cu_meta(tensor meta, int g, int count, int over, int own) {
  cu_st(meta, 0, g, count);
  cu_st(meta, 1, g, over);
  cu_st(meta, 2, g, over ? -1 : own);
  cu_st(meta, 3, g, 0);
}

static void cu_group(int g, tensor lists, tensor groups, tensor uni, tensor meta) {
  const int mc = (int)get_dim_size(lists, 0), R = (int)get_dim_size(lists, 1), uc = (int)get_dim_size(uni, 0);
  const int row0 = cu_ld(groups, 0, g), rows = cu_ld(groups, 1, g);
  if (rows < 0 || rows > CU_MAX_ROWS || row0 < 0 || row0 + rows > R) {
    cu_meta(meta, g, 0, 1, -1);
    return;
  }
  for (int k = 0; k < rows; ++k) {
    g_head[k] = 0;
    g_cur[k]  = cu_next(lists, mc, row0 + k, 0);
  }
  int count = 0, over = 0, own = 0;
  while (1) {
    int mn = CU_END;
    for (int k = 0; k < rows; ++k) mn = g_cur[k] < mn ? g_cur[k] : mn;
    if (mn == CU_END) break;
    if (count == uc) {
      over = 1;
      break;
    }
    cu_st(uni, count, g, mn);
    count += 1;
    for (int k = 0; k < rows; ++k) {
      if (g_cur[k] != mn) continue;
      g_head[k] += 1;
      g_cur[k] = cu_next(lists, mc, row0 + k, g_head[k]);
      if (g_cur[k] == CU_END) own = g_head[k] > own ? g_head[k] : own;
    }
  }
  for (int i = count; i < uc; ++i) cu_st(uni, i, g, -1);
  cu_meta(meta, g, count, over, own);
}

void main(tensor lists, tensor groups, tensor uni, tensor meta) {
  const int5 off = get_index_space_offset(), size = get_index_space_size();
  for (int g = off[1]; g < off[1] + size[1]; ++g) cu_group(g, lists, groups, uni, meta);
}
