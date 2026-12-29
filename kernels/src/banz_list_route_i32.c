// Banz F1 Engine: list route kernel (`banz_list_route_i32.c`).
//
// Turns one step's expert picks and weights into what our engine firmware's job list reads (arc_fw/fw_list/
// banz_list_abi.h): the active job count, the ascending job indices, the per job token tables and the slot row the
// combine reads, all on the card, so the list starts only the needed experts without a trip to the host. Every
// output is written before the op ends, so the op's completion signal is the list's route signal.
//
// Picks are never dropped: bad input writes an error count (above any job count, so the firmware refuses the list
// with BANZ_LIST_ERR_COUNT and pushes no job). A negative id is an empty pick (list_route_abi.hpp), as the host plan
// reads it.
//
// Tensors (dim 0 fastest):
//   0 topk_ids  I32 [K, R]          global expert id of pick k of row r
//   1 topk_w    F32 [K, R]          its weight (copied as bits)
//   2 variants  I32 [5, V]          the superset chain's M variants, V 1..8: M (ascending, 1..256, at most M max),
//                                   job base, job stride, first row base, first row stride; local expert e in
//                                   variant v is job base + e * job stride (< n_jobs), its rows in the combine start
//                                   at row base + e * row stride (< 2^24); both strides at least 1 when n_local > 1
//                                   (the host keeps jobs and rows of different variants apart)
//   3 list      I32 [16 + ceil(n_jobs / 2)]  count at element 0, ascending u16 job indices from byte 64 (an odd
//                                   count leaves 0xFFFF in the next u16)
//   4 job_tok   I32 [M max, n_jobs] rows of an active job's picks in order, -1 up to its M
//   5 job_w     F32 [M max, n_jobs] their weights, 0.0f up to its M
//   6 slot_row  I32 [K, R]          first row of the pick's job plus its position, -1 for another card's expert, an
//                                   empty pick or a row at or past the step's rows
//   7 step_rows I32 [1]             rows of this step, 0..R (the chain is built once for the bucket of R rows; the
//                                   host or an earlier op writes the step's rows here)
// Scalars: rows R (1..256, the bucket), top_k (1..64, R * top_k <= 2048), n_experts, n_local (1..512), base, stride
//   (a power of 2, at most 4096). Global expert g is local expert l when g == base + l * stride (TP: 0, 1; EP blocked:
//   rank * n_local, 1; EP strided: rank, world). n_jobs = the job tables' dim 1 (<= 4096), M max their dim 0.
// A routed local expert runs its variant of the smallest M that holds its count; its picks keep row order (row r,
// then pick k). Inactive jobs' columns, rows past R and picks past top_k stay unwritten; ids of rows at or past the
// step's rows are not read.
// Error count 0x80000000 | reason << 16 | min(n, 0xFFFF), in this order: 1 bad scalar, tensor size or step rows;
// 16 malformed variant table; 2 expert ids at or above n_experts (n of them, every card's picks); 8 routed experts
// above the largest M (n of them): nothing else written. 4 weights of this card's picks that are not finite (n of
// them): everything else written as without the error.
//
// Reads: the ids as one in-order scalar walk, the variant table once, this card's weights as scalar reads.
// Writes: one lane per pick into each job table, padding as vector stores, one store a slot row line.
// Index space {1}: one TPC; 10,924 B static SLM, no static VLM.

#define LR_MAX_ROWS 256
#define LR_MAX_PICKS 2048
#define LR_MAX_K 64
#define LR_MAX_LOCAL 512
#define LR_MAX_JOBS 4096
#define LR_MAX_VARIANTS 8
#define LR_MAX_M 256
#define LR_MAX_STRIDE 4096           /* keeps the low bits of id - base clear of bit 32 in lr_local */
#define LR_LANES 64
#define LR_ORDER_AT 16               /* I32 elements before the order: byte 64 */
#define LR_ROW_LIMIT (1 << 24)
#define LR_EXP_MASK 0x7F800000
#define LR_ERR_PARAM 1
#define LR_ERR_ID 2
#define LR_ERR_WEIGHT 4
#define LR_ERR_TABLE 8
#define LR_ERR_VARIANTS 16
#define LR_K_MASK 63                 /* local pick entry: k | r << 6 | local expert << 14 */
#define LR_R_SHIFT 6
#define LR_R_MASK 255
#define LR_E_SHIFT 14
#define LR_CNT_MASK 0xFFF            /* expert word: picks | variant << 12 | next position << 16 */
#define LR_V_SHIFT 12
#define LR_Q_SHIFT 16

static __local__ int g_pick[LR_MAX_PICKS];   // this card's picks in row order
static __local__ int g_ep[LR_MAX_LOCAL];     // per local expert: picks, chosen variant, next table position
static __local__ unsigned g_bits[LR_MAX_JOBS / 32];
static __local__ int g_var[5 * LR_MAX_VARIANTS];
static __local__ int g_n[3];                 // local picks, routed experts, weights that are not finite

static inline int lr_err(int reason, int n) {
  return (int)(0x80000000u | ((unsigned)reason << 16) | (unsigned)s_i32_min(n, 0xFFFF));
}

static inline int lr_dim(tensor t, int d) { return (int)get_dim_size(t, d); }

static inline int lr_sizes_ok(tensor ids, tensor w, tensor var, tensor list, tensor tok, tensor wt, tensor slot_row,
                              tensor step_rows, int rows, int top_k) {
  const int n_jobs = s_i32_min(lr_dim(tok, 1), lr_dim(wt, 1)), nv = lr_dim(var, 1);
  if (lr_dim(ids, 0) < top_k || lr_dim(ids, 1) < rows || lr_dim(w, 0) < top_k || lr_dim(w, 1) < rows) return 0;
  if (lr_dim(slot_row, 0) < top_k || lr_dim(slot_row, 1) < rows || lr_dim(step_rows, 0) < 1) return 0;
  if (lr_dim(var, 0) < 5 || nv < 1 || nv > LR_MAX_VARIANTS || lr_dim(tok, 0) < 1 || lr_dim(wt, 0) < 1) return 0;
  return n_jobs >= 1 && n_jobs <= LR_MAX_JOBS && lr_dim(list, 0) >= LR_ORDER_AT + ((n_jobs + 1) >> 1);
}

static inline int lr_scalars_ok(int rows, int top_k, int n_experts, int n_local, int base, int stride) {
  if (rows < 1 || rows > LR_MAX_ROWS || top_k < 1 || top_k > LR_MAX_K || rows * top_k > LR_MAX_PICKS) return 0;
  return n_experts >= 1 && n_local >= 1 && n_local <= LR_MAX_LOCAL && base >= 0 && stride >= 1 &&
         stride <= LR_MAX_STRIDE && (stride & (stride - 1)) == 0;
}

// first + a * s < limit for first < limit <= 2^24 and a <= 511, without overflowing 32 bits.
static inline int lr_affine_below(int first, int a, int s, int limit) {
  if (a == 0) return 1;
  if (s >= limit || a * (s >> 8) >= (1 << 16)) return 0;
  return first + a * s < limit;
}

// The variant table into local memory; 0 when an entry is out of its range.
static inline int lr_read_variants(tensor var, int n_local, int n_jobs, int cap) {
  const int nv = lr_dim(var, 1), a = n_local - 1;
  int prev_m = 0;
  for (int v = 0; v < nv; ++v) {
    int f[5];
    for (int i = 0; i < 5; ++i) f[i] = s_i32_ld_g(gen_addr((int5){i, v, 0, 0, 0}, var));
    if (f[0] <= prev_m || f[0] > cap || f[1] < 0 || f[2] < 0 || f[3] < 0 || f[4] < 0) return 0;
    if (f[1] >= n_jobs || f[3] >= LR_ROW_LIMIT || (a > 0 && (f[2] < 1 || f[4] < 1))) return 0;
    if (!lr_affine_below(f[1], a, f[2], n_jobs) || !lr_affine_below(f[3], a, f[4], LR_ROW_LIMIT)) return 0;
    for (int i = 0; i < 5; ++i) g_var[5 * v + i] = f[i];
    prev_m = f[0];
  }
  return 1;
}

static inline void lr_clear(int n_local, int words) {
  for (int e = 0; e < n_local; ++e) g_ep[e] = 0;
  for (int i = 0; i < words; ++i) g_bits[i] = 0;
}

// Local expert of global id `id`, or a value >= n_local: t = (id - base) >> shift with the low bits (below the
// stride, at most 12 of them) moved to bits 20..31, so one compare tests both; a negative id (an empty pick) sets
// every bit.
static inline unsigned lr_local(unsigned id, unsigned base, unsigned mask, unsigned shift) {
  const unsigned u = id - base;
  return (u >> shift) | ((u & mask) << 20) | (unsigned)((int)id >> 31);
}

// Appends pick (k, r) to g_pick when local and `live`; returns the new count.
static inline int lr_keep(int n, unsigned t, int k, int row_bits, int n_local, int live) {
  g_pick[n] = k | row_bits | (int)(t << LR_E_SHIFT);
  return n + ((t < (unsigned)n_local) & live);
}

// The ids of the step's rows as one in-order walk, four reads issued together, branch free: this card's picks into
// g_pick (k | r << 6 | local expert << 14), their number in g_n[0]. Returns the largest id seen (signed, -1 when
// every pick is empty).
static inline int lr_read_picks(tensor ids, int live, int top_k, int base, int stride, int n_local) {
  const unsigned mask = (unsigned)stride - 1u, b = (unsigned)base;
  const unsigned shift = s_u32_find_first((unsigned)stride, SW_FIND_ONE | SW_LSB);
  const int last = top_k - 1;
  int top = -1, n = 0;
  for (int r = 0; r < live; ++r) {
    const int row_bits = r << LR_R_SHIFT;
    for (int k = 0; k < top_k; k += 4) {
      const int k1 = s_i32_min(k + 1, last), k2 = s_i32_min(k + 2, last), k3 = s_i32_min(k + 3, last);
      const int i0 = s_i32_ld_g(gen_addr((int5){k, r, 0, 0, 0}, ids));
      const int i1 = s_i32_ld_g(gen_addr((int5){k1, r, 0, 0, 0}, ids));
      const int i2 = s_i32_ld_g(gen_addr((int5){k2, r, 0, 0, 0}, ids));
      const int i3 = s_i32_ld_g(gen_addr((int5){k3, r, 0, 0, 0}, ids));
      top = s_i32_max(s_i32_max(top, i0), s_i32_max(s_i32_max(i1, i2), i3));
      n = lr_keep(n, lr_local((unsigned)i0, b, mask, shift), k, row_bits, n_local, 1);
      n = lr_keep(n, lr_local((unsigned)i1, b, mask, shift), k + 1, row_bits, n_local, k + 1 <= last);
      n = lr_keep(n, lr_local((unsigned)i2, b, mask, shift), k + 2, row_bits, n_local, k + 2 <= last);
      n = lr_keep(n, lr_local((unsigned)i3, b, mask, shift), k + 3, row_bits, n_local, k + 3 <= last);
    }
  }
  g_n[0] = n;
  return top;
}

// Ids at or above n_experts among the step's rows, counted on the error path only.
static inline int lr_bad_ids(tensor ids, int live, int top_k, int n_experts) {
  int bad = 0;
  for (int r = 0; r < live; ++r) {
    for (int k = 0; k < top_k; ++k) bad += s_i32_ld_g(gen_addr((int5){k, r, 0, 0, 0}, ids)) >= n_experts;
  }
  return bad;
}

// Picks of each local expert into the count field of g_ep.
static inline void lr_count(void) {
  const int n = g_n[0];
  for (int i = 0; i < n; ++i) {
    const int e = g_pick[i] >> LR_E_SHIFT;
    g_ep[e] = g_ep[e] + 1;
  }
}

// Each routed expert's variant (the first whose M holds its picks) and its job bit; returns the routed experts no
// variant holds, the routed count in g_n[1].
static inline int lr_choose(int n_local, int nv) {
  int over = 0, routed = 0;
  for (int e = 0; e < n_local; ++e) {
    const int c = g_ep[e] & LR_CNT_MASK;
    if (c == 0) continue;
    int v = 0;
    while (v < nv && g_var[5 * v] < c) ++v;
    over += v == nv;
    routed += 1;
    g_ep[e] = c | (v << LR_V_SHIFT);
    if (v < nv) {
      const int j = g_var[5 * v + 1] + e * g_var[5 * v + 2];
      g_bits[j >> 5] = g_bits[j >> 5] | (1u << (j & 31));
    }
  }
  g_n[1] = routed;
  return over;
}

// One pick (k, r) of local expert e: its table lanes (row, weight bits) and a weight that is not finite counted in
// g_n[2]; returns the row's slot row line with lane k set.
static inline int64 lr_emit_pick(tensor w, tensor tok, tensor wt, int x, int r, int64 lane, int64 line) {
  const int k = x & LR_K_MASK, e = x >> LR_E_SHIFT, ep = g_ep[e];
  const int v = (ep >> LR_V_SHIFT) & 15, q = ep >> LR_Q_SHIFT;
  const int j = g_var[5 * v + 1] + e * g_var[5 * v + 2];
  const int first = g_var[5 * v + 3] + e * g_var[5 * v + 4];
  const int wb = s_i32_ld_g(gen_addr((int5){k, r, 0, 0, 0}, w));
  g_ep[e] = ep + (1 << LR_Q_SHIFT);
  g_n[2] = g_n[2] + ((wb & LR_EXP_MASK) == LR_EXP_MASK);
  const int64 rv = v_i32_sel_eq_i32_b(lane, lane, r, r);
  const int64 wv = v_i32_sel_eq_i32_b(lane, lane, wb, wb);
  v_i32_st_tnsr_partial((int5){q, j, 0, 0, 0}, tok, rv, (char)0, 0, 0);
  v_f32_st_tnsr_partial((int5){q, j, 0, 0, 0}, wt, (float64)wv, (char)0, 0, 0);
  return v_i32_sel_eq_i32_b(lane, k, first + q, line);
}

// Every row of the bucket in order: the local picks of the row into the tables, then the row's slot row line
// (-1 where no local pick is).
static inline void lr_emit_rows(tensor w, tensor tok, tensor wt, tensor slot_row, int rows, int top_k) {
  const int64 lane = (int64)read_lane_id_4b_b();
  const int n = g_n[0];
  int i = 0;
  for (int r = 0; r < rows; ++r) {
    int64 line = -1;
    while (i < n && ((g_pick[i] >> LR_R_SHIFT) & LR_R_MASK) == r) {
      line = lr_emit_pick(w, tok, wt, g_pick[i], r, lane, line);
      ++i;
    }
    v_i32_st_tnsr_partial((int5){0, r, 0, 0, 0}, slot_row, line, (char)(top_k - 1), 0, 0);
  }
}

// -1 and 0.0f from each active job's count up to its M, 64 lanes a store.
static inline void lr_pad(tensor tok, tensor wt, int n_local) {
  const int64 none = -1;
  const float64 zero = 0.0f;
  for (int e = 0; e < n_local; ++e) {
    const int ep = g_ep[e], c = ep & LR_CNT_MASK;
    if (c == 0) continue;
    const int v = (ep >> LR_V_SHIFT) & 15, m = g_var[5 * v];
    const int j = g_var[5 * v + 1] + e * g_var[5 * v + 2];
    for (int h = c; h < m; h += LR_LANES) {
      const int len = s_i32_min(LR_LANES, m - h);
      v_i32_st_tnsr_partial((int5){h, j, 0, 0, 0}, tok, none, (char)(len - 1), 0, 0);
      v_f32_st_tnsr_partial((int5){h, j, 0, 0, 0}, wt, zero, (char)(len - 1), 0, 0);
    }
  }
}

// Active job indices in ascending order from byte 64, two to a word.
static inline void lr_write_order(tensor list, int words) {
  int n = 0, low = 0;
  for (int i = 0; i < words; ++i) {
    unsigned b = g_bits[i];
    while (b != 0) {
      const int j = i * 32 + (int)s_u32_find_first(b, SW_FIND_ONE | SW_LSB);
      if ((n & 1) != 0) s_i32_st_g(gen_addr((int5){LR_ORDER_AT + (n >> 1), 0, 0, 0, 0}, list), low | (j << 16));
      low = j;
      b &= b - 1u;
      ++n;
    }
  }
  if ((n & 1) != 0) s_i32_st_g(gen_addr((int5){LR_ORDER_AT + (n >> 1), 0, 0, 0, 0}, list), low | (int)0xFFFF0000);
}

// The step's rows from its tensor, -1 when outside 0..rows.
static inline int lr_live_rows(tensor step_rows, int rows) {
  const int live = s_i32_ld_g(gen_addr((int5){0, 0, 0, 0, 0}, step_rows));
  return (live < 0 || live > rows) ? -1 : live;
}

// The error word of the checks before any output is written, 0 when the picks can be routed.
static inline int lr_check(tensor ids, tensor w, tensor var, tensor list, tensor tok, tensor wt, tensor slot_row,
                           tensor step_rows, int rows, int top_k, int n_experts, int n_local, int base, int stride) {
  if (!lr_scalars_ok(rows, top_k, n_experts, n_local, base, stride) ||
      !lr_sizes_ok(ids, w, var, list, tok, wt, slot_row, step_rows, rows, top_k)) {
    return lr_err(LR_ERR_PARAM, 0);
  }
  const int live = lr_live_rows(step_rows, rows);
  if (live < 0) return lr_err(LR_ERR_PARAM, 0);
  const int n_jobs = s_i32_min(lr_dim(tok, 1), lr_dim(wt, 1));
  const int cap = s_i32_min(LR_MAX_M, s_i32_min(lr_dim(tok, 0), lr_dim(wt, 0)));
  if (!lr_read_variants(var, n_local, n_jobs, cap)) return lr_err(LR_ERR_VARIANTS, 0);
  lr_clear(n_local, (n_jobs + 31) >> 5);
  if (lr_read_picks(ids, live, top_k, base, stride, n_local) >= n_experts) {
    return lr_err(LR_ERR_ID, lr_bad_ids(ids, live, top_k, n_experts));
  }
  lr_count();
  const int over = lr_choose(n_local, lr_dim(var, 1));
  return over != 0 ? lr_err(LR_ERR_TABLE, over) : 0;
}

void main(tensor topk_ids, tensor topk_w, tensor variants, tensor list, tensor job_tok, tensor job_w,
          tensor slot_row, tensor step_rows, int rows, int top_k, int n_experts, int n_local, int base, int stride) {
  const int5 lo = get_index_space_offset();
  if (lo[0] != 0 || lo[1] != 0 || lo[2] != 0 || lr_dim(list, 0) < 1) return;
  const int err = lr_check(topk_ids, topk_w, variants, list, job_tok, job_w, slot_row, step_rows, rows, top_k,
                           n_experts, n_local, base, stride);
  if (err == 0) {
    const int n_jobs = s_i32_min(lr_dim(job_tok, 1), lr_dim(job_w, 1));
    g_n[2] = 0;
    lr_emit_rows(topk_w, job_tok, job_w, slot_row, rows, top_k);
    lr_pad(job_tok, job_w, n_local);
    lr_write_order(list, (n_jobs + 31) >> 5);
  }
  const int bad_w = err == 0 ? g_n[2] : 0;
  const int count = err != 0 ? err : (bad_w != 0 ? lr_err(LR_ERR_WEIGHT, bad_w) : g_n[1]);
  const int64 lane = (int64)read_lane_id_4b_b();
  v_i32_st_tnsr_partial((int5){0, 0, 0, 0, 0}, list, v_i32_sel_eq_i32_b(lane, lane, count, count), (char)0, 0, 0);
  cache_flush(0);
}
