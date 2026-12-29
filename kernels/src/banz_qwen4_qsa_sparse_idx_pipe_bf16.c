// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: banz_qwen4_qsa_sparse_idx_bf16 with an interleaved mode 1 (index scores) and a
// vector-store mode 3 (idx_table rows). Same ABI, grid and output bytes as the live kernel (proved
// byte for byte in the TPC simulator). Modes 0 and 2 run the live kernel's own body.
//
// The live mode 1 scores one 4-token pool per loop trip. A score is one dependency chain of about
// 35 vector ops (convert, 4 dot products, the 4-head lane reduction, ReLU sum), so most bundles of
// a trip wait on the op before. Here each trip scores 4 pools whose chains are independent, so the
// scheduler fills those waits with the other pools' ops, and the 4 pools of the next trip are
// loaded one trip ahead. Each score is still the live ops on the same operands in the same order;
// only lanes the live partial store skips may hold other values.
//
// The live mode 3 writes each of a row's budget (2,048) idx_table entries with its own scalar store.
// Here the entries collect in one 64-lane register and leave as one vector store per 64 entries. A
// row is still the live series of ascending token runs, then -1 padding, with the live cuts; only
// the store width changes.

static inline __attribute__((always_inline)) void qsa_live_main(tensor qk_proj, tensor q_ln, tensor k_ln, tensor q_normed, tensor k_ring,
                          tensor k_pool, tensor pos_or_len, tensor slot_ids, tensor scores_bf16,
                          tensor gt_bits, tensor eq_bits, tensor tau_meta, tensor idx_table, int mode,
                          int num_batch, int num_splits, int budget, int tail_keep_pools, int flags,
                          float eps, float w_off, float inv_d);
#define main qsa_live_main
#include "banz_qwen4_qsa_sparse_idx_bf16.c"
#undef main

typedef struct { float64 h0a, h0b, h1a, h1b, h2a, h2b, h3a, h3b; } qsi_q;
typedef struct { bfloat128 k0, k1, k2, k3; } qsi_kc;
typedef struct { uchar256 m4, m2, m1; } qsi_masks;
typedef struct { float64 s0, s1, s2, s3; } qsi_sc;
typedef struct { int slot, b, p_beg, p_end; } qsi_span;
typedef struct { int max_pools, b_cap; } qsi_dims;
typedef struct { int ties_all, head_p, n_pools, pick_h; } qsi_tau;

// The live score of one pool: 4 head dots, the 4-head lane reduction, ReLU and the head sum.
static inline float64 qsi_score(const qsi_q q, const bfloat128 kb, const qsi_masks mk) {
  const float128 kf = v_convert_bf16_to_f32_all_b(kb);
  const float64 d0  = v_f32_mac_b(q.h0a, kf.v1, q.h0b * kf.v2, 0);
  const float64 d1  = v_f32_mac_b(q.h1a, kf.v1, q.h1b * kf.v2, 0);
  const float64 d2  = v_f32_mac_b(q.h2a, kf.v1, q.h2b * kf.v2, 0);
  const float64 d3  = v_f32_mac_b(q.h3a, kf.v1, q.h3b * kf.v2, 0);
  return qsa_relu_sum4(qsa_reduce4_f32(d0, d1, d2, d3, mk.m4, mk.m2, mk.m1));
}

// Pools p .. p+3 of the slot, each clamped to the span's last pool so no load leaves the span.
static inline qsi_kc qsi_load(tensor k_pool, const int p, const qsi_span sp) {
  const int last = sp.p_end - 1;
  qsi_kc c;
  c.k0 = v_bf16_ld_tnsr_b((int5){0, s_i32_min(p + 0, last), sp.slot, 0, 0}, k_pool, 0);
  c.k1 = v_bf16_ld_tnsr_b((int5){0, s_i32_min(p + 1, last), sp.slot, 0, 0}, k_pool, 0);
  c.k2 = v_bf16_ld_tnsr_b((int5){0, s_i32_min(p + 2, last), sp.slot, 0, 0}, k_pool, 0);
  c.k3 = v_bf16_ld_tnsr_b((int5){0, s_i32_min(p + 3, last), sp.slot, 0, 0}, k_pool, 0);
  return c;
}

static inline qsi_sc qsi_score4(const qsi_q q, const qsi_kc c, const qsi_masks mk) {
  qsi_sc s;
  s.s0 = qsi_score(q, c.k0, mk);
  s.s1 = qsi_score(q, c.k1, mk);
  s.s2 = qsi_score(q, c.k2, mk);
  s.s3 = qsi_score(q, c.k3, mk);
  return s;
}

// The live 4-score store: lanes 0..3 = scores 0..3, BF16 round-to-nearest-even, cnt elements.
static inline void qsi_store(tensor scores_bf16, const int p, const int b, const qsi_sc s,
                             const int cnt, const uint64 lid) {
  const float64 zf   = (float64)0.0f;
  const float64 p01  = v_f32_sel_eq_u32_b(lid, 0u, s.s0, s.s1);
  const float64 p23  = v_f32_sel_eq_u32_b(lid, 2u, s.s2, s.s3);
  const float64 v4   = v_f32_sel_less_u32_b(lid, 2u, p01, p23);
  const bfloat128 b4 = convert_float128_to_bfloat128((float128){v4, zf}, SW_LINEAR | SW_RHNE);
  v_bf16_st_tnsr_partial((int5){p, b, 0, 0, 0}, scores_bf16, b4, (char)(cnt - 1), 0, 0);
}

// Pools [p_beg, p_end) of one row: score the current 4 while the next 4 load.
static inline void qsi_span_run(tensor k_pool, tensor scores_bf16, const qsi_q q,
                                const qsi_masks mk, const uint64 lid, const qsi_span sp) {
  qsi_kc cur = qsi_load(k_pool, sp.p_beg, sp);
  #pragma clang loop unroll(disable)
  for (int p = sp.p_beg; p < sp.p_end; p += 4) {
    const qsi_kc nxt = qsi_load(k_pool, p + 4, sp);
    qsi_store(scores_bf16, p, sp.b, qsi_score4(q, cur, mk), s_i32_min(4, sp.p_end - p), lid);
    cur = nxt;
  }
}

static inline qsi_q qsi_load_q(tensor q_normed, const int b) {
  const float128 q0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, 0, b, 0, 0}, q_normed, 0));
  const float128 q1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, 1, b, 0, 0}, q_normed, 0));
  const float128 q2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, 2, b, 0, 0}, q_normed, 0));
  const float128 q3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, 3, b, 0, 0}, q_normed, 0));
  const qsi_q q = {q0.v1, q0.v2, q1.v1, q1.v2, q2.v1, q2.v2, q3.v1, q3.v2};
  return q;
}

static inline qsi_dims qsi_dims_of(tensor k_pool, tensor scores_bf16) {
  const qsi_dims d = {s_i32_min((int)get_dim_size(k_pool, 1), (int)get_dim_size(scores_bf16, 0)),
                      (int)get_dim_size(k_pool, 2)};
  return d;
}

// The live mode 1 input checks; 0 means the live kernel returns without writing anything.
static inline int qsi_mode1_ok(tensor q_normed, tensor k_pool, tensor pos_or_len, tensor slot_ids,
                               tensor scores_bf16, const int num_batch, const int num_splits,
                               const int use_slots, const qsi_dims dm) {
  int ok = (num_splits > 0 && dm.max_pools > 0 && dm.b_cap > 0) ? 1 : 0;
  ok &= ((int)get_dim_size(q_normed, 0) >= QSA_HEAD_DIM && (int)get_dim_size(q_normed, 1) >= QSA_NUM_HEADS &&
         (int)get_dim_size(q_normed, 2) >= num_batch) ? 1 : 0;
  ok &= ((int)get_dim_size(k_pool, 0) >= QSA_HEAD_DIM && (int)get_dim_size(scores_bf16, 1) >= num_batch &&
         (int)get_dim_size(pos_or_len, 0) >= num_batch) ? 1 : 0;
  ok &= (use_slots == 0 || (int)get_dim_size(slot_ids, 0) >= num_batch) ? 1 : 0;
  return ok;
}

// Head pools of row b (the live n_pools / tail / pick rule), 0 when the live kernel skips the row.
static inline int qsi_head_pools(const int reach_len, const int max_pools, const int budget,
                                 const int tail_keep_pools) {
  const int want_pools = budget >> 2;
  const int n_pools    = s_i32_min((reach_len + 3) >> 2, max_pools);
  const int tk         = s_i32_min(s_i32_min(n_pools, want_pools), tail_keep_pools);
  const int head_p     = n_pools - tk;
  const int pick_h     = s_i32_min(n_pools, want_pools) - tk;
  return (reach_len <= budget || head_p <= pick_h || head_p <= 0) ? 0 : head_p;
}

// One row over this box's splits; the split edges are the live 4-pool-aligned ones.
static inline void qsi_row(tensor q_normed, tensor k_pool, tensor scores_bf16, const int b,
                           const int slot, const int head_p, const int num_splits, const int sp_b,
                           const int sp_e, const qsi_masks mk, const uint64 lid) {
  const qsi_q q        = qsi_load_q(q_normed, b);
  const int c4_per_s   = qsa_ceil_div((head_p + 3) >> 2, num_splits);
  #pragma clang loop unroll(disable)
  for (int s = sp_b; s < sp_e; ++s) {
    const qsi_span sp = {slot, b, (s * c4_per_s) << 2, s_i32_min(((s + 1) * c4_per_s) << 2, head_p)};
    if (sp.p_beg < sp.p_end) qsi_span_run(k_pool, scores_bf16, q, mk, lid, sp);
  }
}

static inline void qsi_mode1(tensor q_normed, tensor k_pool, tensor pos_or_len, tensor slot_ids,
                             tensor scores_bf16, const int num_batch, const int num_splits,
                             const int budget, const int tail_keep_pools, const int use_slots) {
  const qsi_dims dm = qsi_dims_of(k_pool, scores_bf16);
  if (qsi_mode1_ok(q_normed, k_pool, pos_or_len, slot_ids, scores_bf16, num_batch, num_splits, use_slots, dm) == 0) {
    return;
  }
  const int5 beg      = get_index_space_offset();
  const int5 end      = beg + get_index_space_size();
  const int sp_b = s_i32_max(beg[0], 0), sp_e = s_i32_min(end[0], num_splits);
  const int b_b = s_i32_max(beg[1], 0), b_e = s_i32_min(end[1], num_batch);
  const uint64 lid    = read_lane_id_4b_b();
  const uint64 g8     = lid & 7u;
  const uint64 grp    = (lid & 8u) << 2u;
  const qsi_masks mk  = {(uchar256)((0x80u | grp | (g8 ^ 4u)) * 0x01010101u),
                         (uchar256)((0x80u | grp | (g8 ^ 2u)) * 0x01010101u),
                         (uchar256)((0x80u | grp | (g8 ^ 1u)) * 0x01010101u)};
  #pragma clang loop unroll(disable)
  for (int b = b_b; b < b_e && sp_b < sp_e; ++b) {
    const int slot      = qsa_resolve_slot(slot_ids, b, use_slots, dm.b_cap);
    const int reach_len = s_i32_ld_g(gen_addr((int5){b, 0, 0, 0, 0}, pos_or_len));
    const int head_p    = (slot < 0) ? 0 : qsi_head_pools(reach_len, dm.max_pools, budget, tail_keep_pools);
    if (head_p > 0) qsi_row(q_normed, k_pool, scores_bf16, b, slot, head_p, num_splits, sp_b, sp_e, mk, lid);
  }
}

// Entries [w, w + n) of row b get t, t + 1, ... (step 1) or -1 (step 0). acc holds the 64-entry
// window of entry w, whose entries before w are already set; each window that fills is stored.
static inline int64 qsi_run(tensor idx_table, int64 acc, const int b, const int w, const int t,
                            const int n, const int step, const uint64 lid) {
  #pragma clang loop unroll(disable)
  for (int done = 0; done < n;) {
    const int at  = w + done;
    const int lo  = at & 63;
    const int k   = s_i32_min(n - done, 64 - lo);
    const int64 v = (step != 0) ? (int64)(lid + (unsigned int)(t + done - lo)) : (int64)(-1);
    acc = v_i32_sel_less_u32_b(lid - (unsigned int)lo, (unsigned int)k, v, acc);
    done += k;
    if (lo + k == 64) v_i32_st_tnsr((int5){at - lo, b, 0, 0, 0}, idx_table, acc);
  }
  return acc;
}

// Entries [w, budget) get -1, then the last, partly filled window is stored.
static inline void qsi_finish(tensor idx_table, int64 acc, const int b, const int w, const int budget,
                              const uint64 lid) {
  const int64 full = qsi_run(idx_table, acc, b, w, 0, budget - w, 0, lid);
  if ((budget & 63) != 0) {
    v_i32_st_tnsr_partial((int5){budget & ~63, b, 0, 0, 0}, idx_table, full, (char)((budget & 63) - 1), 0, 0);
  }
}

// One picked pool's n tokens t0 .. at entry w. A whole pool inside one window (the common case) is one
// select, plus the store when it fills the window; cut pools and window edges take qsi_run.
static inline int64 qsi_pick(tensor idx_table, int64 acc, const int b, const int w, const int t0, const int n,
                             const uint64 lid) {
  const int lo = w & 63;
  if (n != 4 || lo > 60) return (n > 0) ? qsi_run(idx_table, acc, b, w, t0, n, 1, lid) : acc;
  const int64 out = v_i32_sel_less_u32_b(lid - (unsigned int)lo, 4u, (int64)(lid + (unsigned int)(t0 - lo)), acc);
  if (lo == 60) v_i32_st_tnsr((int5){w - 60, b, 0, 0, 0}, idx_table, out);
  return out;
}

// The live tie rule: the first `ties` set bits of ew, lowest first.
static inline unsigned int qsi_keep_ties(unsigned int ew, const int ties) {
  unsigned int keep = 0u;
  int left = ties;
  #pragma clang loop unroll(disable)
  while (ew != 0u && left > 0) {
    const unsigned int bm = 1u << s_u32_find_first(ew, SW_FIND_ONE | SW_LSB);
    keep |= bm;
    ew ^= bm;
    left -= 1;
  }
  return keep;
}

static inline int qsi_bit_count(unsigned int x) {
  int n = 0;
  #pragma clang loop unroll(disable)
  while (x != 0u) {
    x &= x - 1u;
    n += 1;
  }
  return n;
}

// The live head picks (gt bits, then the first ties_all eq bits, ascending, up to head_cap entries),
// then the tail pools [head_p, n_pools) up to budget, then -1 to budget.
static inline void qsi_select_row(tensor gt_bits, tensor eq_bits, tensor idx_table, const int b,
                                  const int reach_len, const int budget, const qsi_tau tau, const uint64 lid) {
  const int n_words  = (tau.head_p + 31) >> 5;
  const int head_cap = s_i32_min(tau.pick_h << 2, budget);
  int ties_rem = s_i32_max(tau.ties_all, 0);
  int64 acc = (int64)(-1);
  int w = 0;
  #pragma clang loop unroll(disable)
  for (int wd = 0; wd < n_words && w < head_cap; ++wd) {
    const unsigned int gw   = s_u32_ld_g(gen_addr((int5){wd, b, 0, 0, 0}, gt_bits));
    const unsigned int ew   = (ties_rem > 0) ? s_u32_ld_g(gen_addr((int5){wd, b, 0, 0, 0}, eq_bits)) : 0u;
    const unsigned int keep = qsi_keep_ties(ew, ties_rem);
    unsigned int sel = gw | keep;
    ties_rem -= qsi_bit_count(keep);
    #pragma clang loop unroll(disable)
    while (sel != 0u && w < head_cap) {
      const unsigned int bit = s_u32_find_first(sel, SW_FIND_ONE | SW_LSB);
      const int t0 = ((wd << 5) + (int)bit) << 2;
      sel ^= 1u << bit;
      acc = qsi_pick(idx_table, acc, b, w, t0, s_i32_min(s_i32_min(reach_len, t0 + 4) - t0, head_cap - w), lid);
      w += s_i32_max(s_i32_min(s_i32_min(reach_len, t0 + 4) - t0, head_cap - w), 0);
    }
  }
  // The tail pools' tokens are one ascending run: [4 head_p, min(reach_len, 4 n_pools)).
  const int reach_pools = (reach_len >> 2) + (((reach_len & 3) != 0) ? 1 : 0);
  const int tail_end    = (tau.n_pools >= reach_pools) ? reach_len : (tau.n_pools << 2);
  const int n_tail      = s_i32_min(s_i32_max(tail_end - (tau.head_p << 2), 0), budget - w);
  acc = qsi_run(idx_table, acc, b, w, tau.head_p << 2, n_tail, 1, lid);
  qsi_finish(idx_table, acc, b, w + n_tail, budget, lid);
}

// One idx_table row: all tokens when the row fits the budget or the live checks fail, else the picks.
static inline void qsi_mode3_row(tensor pos_or_len, tensor gt_bits, tensor eq_bits, tensor tau_meta,
                                 tensor idx_table, const int b, const int budget, const int max_words,
                                 const uint64 lid) {
  const int reach_len = s_i32_ld_g(gen_addr((int5){b, 0, 0, 0, 0}, pos_or_len));
  const int64 none    = (int64)(-1);
  if (reach_len <= budget) {
    const int n = s_i32_max(reach_len, 0);
    qsi_finish(idx_table, qsi_run(idx_table, none, b, 0, 0, n, 1, lid), b, n, budget, lid);
    return;
  }
  qsi_tau tau;
  tau.ties_all = s_i32_ld_g(gen_addr((int5){1, b, 0, 0, 0}, tau_meta));
  tau.head_p   = s_i32_ld_g(gen_addr((int5){2, b, 0, 0, 0}, tau_meta));
  tau.n_pools  = s_i32_ld_g(gen_addr((int5){3, b, 0, 0, 0}, tau_meta));
  tau.pick_h   = s_i32_min(tau.n_pools, budget >> 2) - (tau.n_pools - tau.head_p);
  if (tau.head_p <= tau.pick_h || tau.pick_h <= 0 || ((tau.head_p + 31) >> 5) > max_words) {
    qsi_finish(idx_table, qsi_run(idx_table, none, b, 0, 0, budget, 1, lid), b, budget, budget, lid);
    return;
  }
  qsi_select_row(gt_bits, eq_bits, idx_table, b, reach_len, budget, tau, lid);
}

static inline void qsi_mode3(tensor pos_or_len, tensor gt_bits, tensor eq_bits, tensor tau_meta,
                             tensor idx_table, const int num_batch, const int budget) {
  if ((int)get_dim_size(idx_table, 0) < budget || (int)get_dim_size(idx_table, 1) < num_batch ||
      (int)get_dim_size(pos_or_len, 0) < num_batch || (int)get_dim_size(tau_meta, 0) < 4 ||
      (int)get_dim_size(tau_meta, 1) < num_batch) {
    return;
  }
  const int max_words = s_i32_min((int)get_dim_size(gt_bits, 0), (int)get_dim_size(eq_bits, 0));
  const int5 beg      = get_index_space_offset();
  const int5 end      = beg + get_index_space_size();
  const int b_b = s_i32_max(beg[0], 0), b_e = s_i32_min(end[0], num_batch);
  if (b_b >= b_e) return;
  cache_invalidate(SW_D | SW_RST_D_PREF);
  const uint64 lid = read_lane_id_4b_b();
  #pragma clang loop unroll(disable)
  for (int b = b_b; b < b_e; ++b) qsi_mode3_row(pos_or_len, gt_bits, eq_bits, tau_meta, idx_table, b, budget, max_words, lid);
  cache_flush(0);
}

void main(tensor qk_proj,
          tensor q_ln,
          tensor k_ln,
          tensor q_normed,
          tensor k_ring,
          tensor k_pool,
          tensor pos_or_len,
          tensor slot_ids,
          tensor scores_bf16,
          tensor gt_bits,
          tensor eq_bits,
          tensor tau_meta,
          tensor idx_table,
          int mode,
          int num_batch,
          int num_splits,
          int budget,
          int tail_keep_pools,
          int flags,
          float eps,
          float w_off,
          float inv_d) {
  // Each live call gets a constant mode, so the build keeps only that mode's live code; any mode
  // outside 0..3, or bad arguments in modes 1 and 3, write nothing, as in the live kernel.
#define QSI_LIVE(M)                                                                                   \
  qsa_live_main(qk_proj, q_ln, k_ln, q_normed, k_ring, k_pool, pos_or_len, slot_ids, scores_bf16, gt_bits, \
                eq_bits, tau_meta, idx_table, (M), num_batch, num_splits, budget, tail_keep_pools, flags, eps, \
                w_off, inv_d)
  const int args_ok = ((flags & ~QSA_FLAGS_MASK) == 0 && num_batch > 0 && budget > 0 && (budget & 3) == 0 &&
                       tail_keep_pools >= 0) ? 1 : 0;
  if (mode == 0) {
    QSI_LIVE(0);
  } else if (mode == 1 && args_ok != 0) {
    qsi_mode1(q_normed, k_pool, pos_or_len, slot_ids, scores_bf16, num_batch, num_splits, budget, tail_keep_pools,
              ((flags & QSA_FLAG_USE_SLOT_IDS) != 0) ? 1 : 0);
  } else if (mode == 2) {
    QSI_LIVE(2);
  } else if (mode == 3 && args_ok != 0) {
    qsi_mode3(pos_or_len, gt_bits, eq_bits, tau_meta, idx_table, num_batch, budget);
  }
#undef QSI_LIVE
}
