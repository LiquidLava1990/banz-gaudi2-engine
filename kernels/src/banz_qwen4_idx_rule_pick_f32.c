// Picks of the Qwen4 attention index by the model's rule (Qwen4MoeTextQSAIndexer), for rows of a writing step: every finished
// group is scored in FP32 (4 head products, negatives to 0, sum), the budget / 4 best win, the lowest group first on a tie,
// and the row's own unfinished group (0 to 3 tokens) comes on top of the budget. No group is forced in.
// Mode 0 scores; mode 1 finds each row's threshold, marks the winners and writes the own tokens. The live index kernel's mode 3
// then turns the marks into table entries [0, budget), with t9 as its lengths and no forced newest groups.
//
// Tensors: t0 q BF16 [128, 4, rows], t1 keys BF16 [128, groups, slots]: both from banz_qwen4_idx_rule_bf16
//          t2 pos I32 [rows]    t3 slot I32 [rows]    t4 scores FP32 [groups, rows], groups a multiple of 128
//          t5 gt, t6 eq U32 [words, rows]: score above / at the threshold    t7 tau I32 [4, rows]: 0, ties, groups, groups
//          t8 table I32 [budget + 64, rows]: own tokens at [budget, budget + 3), then -1
//          t9 seen I32 [rows]: tokens in finished groups up to and including the row
// SRFs: mode, rows, splits (mode 0), budget. Index space: mode 0 {splits, rows}, mode 1 {rows}.
// The order of the scores does not need the model's division by sqrt(128).

static inline __attribute__((always_inline)) void qsa_live_main(tensor, tensor, tensor, tensor, tensor, tensor, tensor, tensor, tensor,
                                                                tensor, tensor, tensor, tensor, int, int, int, int, int, int, float,
                                                                float, float);
#define main qsa_live_main
#include "banz_qwen4_qsa_sparse_idx_bf16.c"  // its lane sums, bit packing and ceiling division
#undef main

typedef struct { uint64 lane; uchar256 m4, m2, m1; } IpLanes;
typedef struct { int row, groups, pick; } IpRow;
typedef struct { int slot, row, from, to; } IpSpan;
typedef struct { float128 h0, h1, h2, h3; } IpQuery;
typedef struct { bfloat128 k0, k1, k2, k3; } IpKeys;

static inline IpLanes ip_lanes(void) {
  IpLanes n;
  n.lane = read_lane_id_4b_b();
  const uint64 in8 = n.lane & 7u, high = (n.lane & 8u) << 2u;
  n.m4 = (uchar256)((0x80u | high | (in8 ^ 4u)) * 0x01010101u);
  n.m2 = (uchar256)((0x80u | high | (in8 ^ 2u)) * 0x01010101u);
  n.m1 = (uchar256)((0x80u | high | (in8 ^ 1u)) * 0x01010101u);
  return n;
}

static inline int ip_get(int at, tensor t) { return s_i32_ld_g(gen_addr((int5){at, 0, 0, 0, 0}, t)); }

static inline float128 ip_head(int head, int row, tensor q) {
  return v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, head, row, 0, 0}, q, 0));
}

static inline IpQuery ip_query(int row, tensor q) {
  const IpQuery out = {ip_head(0, row, q), ip_head(1, row, q), ip_head(2, row, q), ip_head(3, row, q)};
  return out;
}

static inline bfloat128 ip_key(int at, const IpSpan sp, tensor keys) {
  return v_bf16_ld_tnsr_b((int5){0, s_i32_min(at, sp.to - 1), sp.slot, 0, 0}, keys, 0);
}

// Keys at .. at + 3, held to the span's last key, so no load leaves the tensor.
static inline IpKeys ip_keys(int at, const IpSpan sp, tensor keys) {
  const IpKeys out = {ip_key(at, sp, keys), ip_key(at + 1, sp, keys), ip_key(at + 2, sp, keys), ip_key(at + 3, sp, keys)};
  return out;
}

static inline float64 ip_dot(const float128 q, const float128 k) { return v_f32_mac_b(q.v1, k.v1, q.v2 * k.v2, 0); }

// One group's score, in every lane.
static inline float64 ip_group(const IpQuery q, bfloat128 raw, const IpLanes n) {
  const float128 k = v_convert_bf16_to_f32_all_b(raw);
  return qsa_relu_sum4(qsa_reduce4_f32(ip_dot(q.h0, k), ip_dot(q.h1, k), ip_dot(q.h2, k), ip_dot(q.h3, k),
                                       n.m4, n.m2, n.m1));
}

// Four groups a trip, their keys loaded one trip ahead. sp.from is a multiple of 64, so every store starts at one.
static inline void ip_score_span(const IpQuery q, const IpSpan sp, const IpLanes n, tensor keys, tensor scores) {
  const uint64 in4 = n.lane & 3u, four = n.lane >> 2u;
  IpKeys cur = ip_keys(sp.from, sp, keys);
  float64 line = 0.0f;
#pragma clang loop unroll(disable)
  for (int p = sp.from; p < sp.to; p += 4) {
    const IpKeys next = ip_keys(p + 4, sp, keys);
    const float64 s01 = v_f32_sel_eq_u32_b(in4, 0u, ip_group(q, cur.k0, n), ip_group(q, cur.k1, n));
    const float64 s23 = v_f32_sel_eq_u32_b(in4, 2u, ip_group(q, cur.k2, n), ip_group(q, cur.k3, n));
    line = v_f32_sel_eq_u32_b(four, (unsigned int)((p >> 2) & 15), v_f32_sel_less_u32_b(in4, 2u, s01, s23), line);
    if ((p & 63) == 60 || p + 4 >= sp.to) v_f32_st_tnsr((int5){p & ~63, sp.row, 0, 0, 0}, scores, line);
    cur = next;
  }
}

static inline void ip_score(int rows, int splits, int budget, const IpLanes n, tensor q, tensor keys, tensor positions, tensor slots,
                            tensor scores) {
  const int5 at = get_index_space_offset(), size = get_index_space_size();
  const int s_end = s_i32_min(at[0] + size[0], splits), end = s_i32_min(at[1] + size[1], rows);
  const int cap = s_i32_min((int)get_dim_size(keys, 1), (int)get_dim_size(scores, 0));
#pragma clang loop unroll(disable)
  for (int row = at[1]; row < end; ++row) {
    const int seen = (ip_get(row, positions) + 1) & ~3, slot = ip_get(row, slots);
    if (seen <= budget || (seen >> 2) > cap || slot < 0 || slot >= (int)get_dim_size(keys, 2)) continue;
    const int part = qsa_ceil_div(((seen >> 2) + 63) >> 6, splits) << 6;
    const IpQuery query = ip_query(row, q);
#pragma clang loop unroll(disable)
    for (int s = at[0]; s < s_end; ++s) {
      const IpSpan sp = {slot, row, s * part, s_i32_min((s + 1) * part, seen >> 2)};
      if (sp.from < sp.to) ip_score_span(query, sp, n, keys, scores);
    }
  }
}

// Scores from group p on as whole numbers in the same order; lanes past the last group give 0, and no load leaves the row.
static inline uint64 ip_order(int p, const IpRow r, const IpLanes n, tensor scores) {
  const uint64 bits = (uint64)v_f32_ld_tnsr_b((int5){s_i32_min(p, (r.groups - 1) & ~63), r.row, 0, 0, 0}, scores) & 0x7FFFFFFFu;
  return v_u32_sel_less_u32_b(n.lane + (unsigned int)p, (unsigned int)r.groups, bits, 0u);
}

static inline uint64 ip_reached(uint64 x, uint64 t) { return v_u32_sel_geq_u32_b(x, t, 1u, 0u); }

static inline int64 ip_total(uint64 count, const IpLanes n) { return qsa_red_add_i32((int64)count, n.m4, n.m2, n.m1); }

// The pick-th largest score, two bits a pass; every lane holds it.
static inline uint64 ip_threshold(const IpRow r, const IpLanes n, tensor scores) {
  uint64 base = 0u;
#pragma clang loop unroll(disable)
  for (int shift = 30; shift >= 0; shift -= 2) {
    const unsigned int step = 1u << shift;
    const uint64 t1 = base + step, t2 = t1 + step, t3 = t2 + step;
    uint64 c1 = 0u, c2 = 0u, c3 = 0u;
#pragma clang loop unroll(disable)
    for (int p = 0; p < r.groups; p += 256) {
      const uint64 a = ip_order(p, r, n, scores), b = ip_order(p + 64, r, n, scores);
      const uint64 c = ip_order(p + 128, r, n, scores), d = ip_order(p + 192, r, n, scores);
      c1 = c1 + (ip_reached(a, t1) + ip_reached(b, t1)) + (ip_reached(c, t1) + ip_reached(d, t1));
      c2 = c2 + (ip_reached(a, t2) + ip_reached(b, t2)) + (ip_reached(c, t2) + ip_reached(d, t2));
      c3 = c3 + (ip_reached(a, t3) + ip_reached(b, t3)) + (ip_reached(c, t3) + ip_reached(d, t3));
    }
    uint64 best = v_u32_sel_geq_i32_b(ip_total(c1, n), r.pick, t1, base);
    best = v_u32_sel_geq_i32_b(ip_total(c2, n), r.pick, t2, best);
    base = v_u32_sel_geq_i32_b(ip_total(c3, n), r.pick, t3, best);
  }
  return base;
}

// 64 yes / no values as 16 bits in each dual group.
static inline uint64 ip_bits(uint64 marked, const IpLanes n) { return qsa_red_or_dg16(marked, n.m4, n.m2, n.m1); }

// Marks the scores above and at the threshold; returns how many are above, in every lane.
static inline int64 ip_mark(const IpRow r, uint64 threshold, const IpLanes n, tensor scores, tensor gt, tensor eq) {
  const uint64 bit = v_u32_shl_b((uint64)1u, (int64)(n.lane & 15u));
  uint64 above = 0u;
#pragma clang loop unroll(disable)
  for (int p = 0; p < r.groups; p += 128) {
    const uint64 a = ip_order(p, r, n, scores), b = ip_order(p + 64, r, n, scores);
    const uint64 in_a = v_u32_sel_less_u32_b(n.lane + (unsigned int)p, (unsigned int)r.groups, bit, 0u);
    const uint64 in_b = v_u32_sel_less_u32_b(n.lane + (unsigned int)(p + 64), (unsigned int)r.groups, bit, 0u);
    above = above + v_u32_sel_grt_u32_b(a, threshold, 1u, 0u) + v_u32_sel_grt_u32_b(b, threshold, 1u, 0u);
    const uint64 gt4 = qsa_pack_4words(ip_bits(v_u32_sel_grt_u32_b(a, threshold, in_a, 0u), n),
                                       ip_bits(v_u32_sel_grt_u32_b(b, threshold, in_b, 0u), n), n.lane);
    const uint64 eq4 = qsa_pack_4words(ip_bits(v_u32_sel_eq_u32_b(a, threshold, in_a, 0u), n),
                                       ip_bits(v_u32_sel_eq_u32_b(b, threshold, in_b, 0u), n), n.lane);
    const char last = (char)(((s_i32_min(r.groups - p, 128) + 31) >> 5) - 1);
    v_u32_st_tnsr_partial((int5){p >> 5, r.row, 0, 0, 0}, gt, gt4, last, 0, 0);
    v_u32_st_tnsr_partial((int5){p >> 5, r.row, 0, 0, 0}, eq, eq4, last, 0, 0);
  }
  return ip_total(above, n);
}

static inline void ip_select(int rows, int budget, const IpLanes n, tensor positions, tensor scores, tensor gt, tensor eq, tensor tau,
                             tensor table, tensor seen_out) {
  const int5 at = get_index_space_offset(), size = get_index_space_size();
  const int end = s_i32_min(at[0] + size[0], rows);
  const int cap = s_i32_min((int)get_dim_size(scores, 0), s_i32_min((int)get_dim_size(gt, 0), (int)get_dim_size(eq, 0)) << 5);
#pragma clang loop unroll(disable)
  for (int row = at[0]; row < end; ++row) {
    const int tokens = ip_get(row, positions) + 1, seen = tokens & ~3;
    const IpRow r = {row, seen >> 2, budget >> 2};
    const int64 own = v_i32_sel_less_u32_b(n.lane, (unsigned int)(tokens & 3), (int64)n.lane + seen, (int64)(-1));
    v_i32_st_tnsr((int5){budget, row, 0, 0, 0}, table, own);
    v_i32_st_tnsr_partial((int5){row, 0, 0, 0, 0}, seen_out, (int64)seen, 0, 0, 0);
    int64 ties = 0;
    if (r.groups > r.pick && r.groups <= cap) ties = r.pick - ip_mark(r, ip_threshold(r, n, scores), n, scores, gt, eq);
    const int64 meta = v_i32_sel_eq_u32_b(n.lane, 1u, ties, v_i32_sel_geq_u32_b(n.lane, 2u, (int64)r.groups, (int64)0));
    v_i32_st_tnsr_partial((int5){0, row, 0, 0, 0}, tau, meta, 3, 0, 0);
  }
}

void main(tensor q, tensor keys, tensor positions, tensor slots, tensor scores, tensor gt, tensor eq, tensor tau, tensor table, tensor seen,
          int mode, int rows, int splits, int budget) {
  cache_invalidate(SW_D | SW_RST_D_PREF);
  const IpLanes n = ip_lanes();
  if (mode == 0) ip_score(rows, splits, budget, n, q, keys, positions, slots, scores);
  else ip_select(rows, budget, n, positions, scores, gt, eq, tau, table, seen);
}
