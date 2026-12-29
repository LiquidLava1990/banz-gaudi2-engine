// SPDX-License-Identifier: Apache-2.0
// Common gather attention over a slab KV cache: the token loop of one box, for 8, 4, 2 or 1 query heads per KV head.
//
// One box is one batch row, one split of its keys and one KV head. The query heads of that KV head are handled in
// quads (one dual group of a vector per head); a layout with 4 or fewer heads per KV head runs one quad and skips the
// work of absent heads, so every card layout uses the same loop. Keys come from an index list or are dense, up to the
// row's length; positions are plain 32 bit slab rows, so a chat may hold 262,144 of them and more.
//
// Every floating-point operation, its operands and its order per accumulator are those of the reference kernel
// banz_qwen4_splitkv_int4_bf16.c, so all outputs are the same bytes. What differs is only how data arrives: K, V and
// their scales are loaded one key ahead and the index entry two ahead, and the scales are read by vector loads
// (v_f32_ld_g, value in every lane), because a scalar read of a random row stops the core until it returns.
//
// ag_keys takes the head count as a compile-time constant, so each count gets its own straight-line loop; ag_box_keys
// picks the loop at run time and everything around it exists once.
#ifndef BANZ_ATTN_GATHER_H
#define BANZ_ATTN_GATHER_H

#ifndef ATTN_GATHER_CONTROL
#define ATTN_GATHER_CONTROL 0  // 1: reads the neighbour row's K scale (the test control that must fail)
#endif

typedef struct { float64 m0, m1, l0, l1; } ag_state;     // softmax state of both quads
typedef struct { float64 m, l, ap, wt; } ag_soft;        // one quad's softmax step
typedef struct { float64 d0, d1; } ag_logits;            // scaled QK logits of both quads
typedef struct { uchar256 k, v; float64 ks, vs; } ag_key; // one key's K and V and their scales (in every lane)
typedef struct { uint64 g8; uchar256 m4, m2, m1, sh_ap, sh_wt; } ag_lanes;
typedef struct { int b, kv_h, w_st, w_end, eff_ks, seq_len, lin_base, rows; float scale; } ag_box;

// Lane constants of the reductions and softmax broadcasts.
static inline ag_lanes ag_lane_consts(void) {
  const uint64 lid    = read_lane_id_4b_b();
  const uint64 base_g = (0x80u | ((lid & 8u) << 2u)) * 0x01010101u;
  const uint64 g8_b   = base_g | ((lid & 7u) * 0x01010101u);
  const ag_lanes ln   = {lid & 7u,
                         (uchar256)(g8_b ^ 0x04040404u),
                         (uchar256)(g8_b ^ 0x02020202u),
                         (uchar256)(g8_b ^ 0x01010101u),
                         (uchar256)base_g,
                         (uchar256)(base_g + 0x01010101u)};
  return ln;
}

// Index entry of a step (dense mode loads entry 0, so the load is always in range).
static inline int ag_position(tensor idx_table, const int step, const ag_box bx) {
  const int sparse = (bx.eff_ks > 0) ? 1 : 0;
  const int raw    = s_i32_ld_g(gen_addr((int5){sparse ? step : 0, sparse ? bx.b : 0, 0, 0, 0}, idx_table));
  return sparse ? raw : step;
}

// Slab row of a position, or -1 where the key is skipped (branch free).
static inline int ag_row(const int kp, const ag_box bx) {
  const int row      = bx.lin_base + kp;
  const int in_len   = ((unsigned int)kp < (unsigned int)bx.seq_len) ? 1 : 0;
  const int in_slab  = ((unsigned int)row < (unsigned int)bx.rows) ? 1 : 0;
  const int has_slot = (bx.lin_base >= 0) ? 1 : 0;
  return ((in_len & in_slab & has_slot) != 0) ? row : -1;
}

// Positions of 8 steps from `step`; `top` and `low` are the largest and smallest as unsigned
// numbers, so one compare tells whether all 8 exist, or none does.
typedef struct { int p0, p1, p2, p3, p4, p5, p6, p7; unsigned int top, low; } ag_eight;

static inline ag_eight ag_positions(tensor idx_table, const int step, const ag_box bx) {
  ag_eight k = {step, step + 1, step + 2, step + 3, step + 4, step + 5, step + 6, step + 7, 0u, 0u};
  if (bx.eff_ks > 0) {
    __global int *at = (__global int *)gen_addr((int5){step, bx.b, 0, 0, 0}, idx_table);
    k.p0 = s_i32_ld_g_inc(&at, 0);
    k.p1 = s_i32_ld_g_inc(&at, 0);
    k.p2 = s_i32_ld_g_inc(&at, 0);
    k.p3 = s_i32_ld_g_inc(&at, 0);
    k.p4 = s_i32_ld_g_inc(&at, 0);
    k.p5 = s_i32_ld_g_inc(&at, 0);
    k.p6 = s_i32_ld_g_inc(&at, 0);
    k.p7 = s_i32_ld_g_inc(&at, 0);
  }
  const unsigned int a = s_u32_max(s_u32_max((unsigned int)k.p0, (unsigned int)k.p1),
                                   s_u32_max((unsigned int)k.p2, (unsigned int)k.p3));
  const unsigned int b = s_u32_max(s_u32_max((unsigned int)k.p4, (unsigned int)k.p5),
                                   s_u32_max((unsigned int)k.p6, (unsigned int)k.p7));
  const unsigned int c = s_u32_min(s_u32_min((unsigned int)k.p0, (unsigned int)k.p1),
                                   s_u32_min((unsigned int)k.p2, (unsigned int)k.p3));
  const unsigned int d = s_u32_min(s_u32_min((unsigned int)k.p4, (unsigned int)k.p5),
                                   s_u32_min((unsigned int)k.p6, (unsigned int)k.p7));
  k.top = s_u32_max(a, b);
  k.low = s_u32_min(c, d);
  return k;
}

// End of the box without the empty entries at its end: a chat shorter than the pick count leaves the rest of its list
// at -1, and walking those costs as much as real keys.
static inline int ag_trimmed_end(tensor idx_table, const ag_box bx) {
  int end  = bx.w_end;
  int more = (bx.eff_ks > 0) ? 1 : 0;
  #pragma clang loop unroll(disable)
  while (more != 0 && end - bx.w_st > 8) {
    more = (ag_positions(idx_table, end - 8, bx).low >= (unsigned int)s_i32_max(bx.seq_len, 0)) ? 1 : 0;
    end -= more << 3;
  }
  return end;
}

// One key's K, V and scales (a skipped key reads row 0: in range, never used).
static inline ag_key ag_fetch(tensor k_packed, tensor k_scales, tensor v_packed, tensor v_scales, const int kv_h,
                              const int row) {
  const int r      = s_i32_max(row, 0);
  const ag_key key = {v_u8_ld_tnsr_b((int5){0, kv_h, r, 0, 0}, k_packed, Q4SKV_KV_LD_SW),
                      v_u8_ld_tnsr_b((int5){0, kv_h, r, 0, 0}, v_packed, Q4SKV_KV_LD_SW),
                      v_f32_ld_g(gen_addr((int5){kv_h, r ^ ATTN_GATHER_CONTROL, 0, 0, 0}, k_scales)),
                      v_f32_ld_g(gen_addr((int5){kv_h, r, 0, 0, 0}, v_scales))};
  return key;
}

// SWZ INT4 nibbles (one unpacked load) to BF16.
static inline bfloat256 ag_bf16(const uchar256 raw) {
  const char256 i8 = ((char256)(raw << (unsigned char)4)) >> (char)4;
  return v_convert_i8_to_bf16_all_b(i8, 0);
}

// One head's 64 partial sums over D = 256 (Q vectors g_q4_q[qi], g_q4_q[qi + 1]).
static inline float64 ag_dot(const int qi, const bfloat256 kbf) {
  const float64 zf = 0.0f;
  float128 p       = v_bf16_mac_acc32_b(g_q4_q[qi], kbf.v1, (float128){zf, zf});
  p                = v_bf16_mac_acc32_b(g_q4_q[qi + 1], kbf.v2, p);
  return p.v1 + p.v2;
}

// Scaled QK logits of one quad (heads qb / 2 on): dual group i holds head i; absent heads give 0.
static inline float64 ag_quad_logits(const int qb, const int heads, const bfloat256 kbf, const float64 ks,
                                     const ag_lanes ln) {
  const float64 zf = 0.0f;
  const float64 s0 = ag_dot(qb, kbf);
  const float64 s1 = (heads > 1) ? ag_dot(qb + 2, kbf) : zf;
  const float64 s2 = (heads > 2) ? ag_dot(qb + 4, kbf) : zf;
  const float64 s3 = (heads > 2) ? ag_dot(qb + 6, kbf) : zf;
  return q4skv_reduce4(s0, s1, s2, s3, ln.m4, ln.m2, ln.m1) * ks;
}

// Online-softmax step of one quad; m and l keep their values when `on` is false (a skipped key).
static inline ag_soft ag_softmax(const float64 dt, const float64 ms, const float64 ls, const ag_lanes ln,
                                 const bool on) {
  const float64 zf = 0.0f;
  const float64 mx = v_f32_sel_eq_f32_b(dt, dt, v_f32_max_b(ms, dt), dt);
  const float64 mn = v_f32_sel_grt_f32_b(ls, zf, mx, dt, 0, ms, on, 0);
  const float64 bs = v_f32_sel_eq_u32_b(ln.g8, 1u, dt, ms);
  const float64 ea = v_f32_sel_eq_f32_b(bs, mn, zf, bs - mn);
  const float64 ex = q4skv_exp_nonpos(ea);
  const float64 ap = v_f32_sel_grt_f32_b(ls, zf, v_f32_shuffle_b(ex, ln.sh_ap, 0, ex), zf);
  const float64 wt = v_f32_shuffle_b(ex, ln.sh_wt, 0, ex);
  const ag_soft st = {mn, v_f32_mov_b(v_f32_mac_b(ls, ap, wt, 0), 0, ls, on, 0), ap, wt};
  return st;
}

// O update o = o * ah + wh * v of one FP32 vector; o is kept when `on` is false.
static inline float64 ag_o_vec(const float64 o, const float64 ah, const float64 wh, const float64 v, const bool on) {
  return v_f32_mac_b(wh, v, v_f32_mul_b(o, ah, 0, o, on, 0), 0, on, 0);
}

// O update of one head (4 FP32 vectors at g_q4_o[ob]) with its broadcast weights.
static inline void ag_o_head(const int ob, const float64 ah, const float64 wh, const float256 v, const bool on) {
  g_q4_o[ob + 0] = ag_o_vec(g_q4_o[ob + 0], ah, wh, v.v1, on);
  g_q4_o[ob + 1] = ag_o_vec(g_q4_o[ob + 1], ah, wh, v.v2, on);
  g_q4_o[ob + 2] = ag_o_vec(g_q4_o[ob + 2], ah, wh, v.v3, on);
  g_q4_o[ob + 3] = ag_o_vec(g_q4_o[ob + 3], ah, wh, v.v4, on);
}

// O update of one quad: head i takes dual group i of the quad's ap and wt * vs vectors.
static inline void ag_o_quad(const int ob, const int heads, const float64 ar, const float64 wr, const float256 v,
                             const bool on) {
  ag_o_head(ob, Q4SKV_BCAST_DG(ar, 0), Q4SKV_BCAST_DG(wr, 0), v, on);
  if (heads > 1) ag_o_head(ob + 4, Q4SKV_BCAST_DG(ar, 1), Q4SKV_BCAST_DG(wr, 1), v, on);
  if (heads > 2) {
    ag_o_head(ob + 8, Q4SKV_BCAST_DG(ar, 2), Q4SKV_BCAST_DG(wr, 2), v, on);
    ag_o_head(ob + 12, Q4SKV_BCAST_DG(ar, 3), Q4SKV_BCAST_DG(wr, 3), v, on);
  }
}

// Scaled QK logits of one key for the box's heads.
static inline ag_logits ag_key_logits(const ag_key key, const float scale, const ag_lanes ln, const int heads) {
  const float64 zf    = 0.0f;
  const bfloat256 kbf = ag_bf16(key.k);
  const float64 ks    = key.ks * scale;
  const ag_logits dt  = {ag_quad_logits(0, heads, kbf, ks, ln),
                         (heads > 4) ? ag_quad_logits(8, heads, kbf, ks, ln) : zf};
  return dt;
}

// Softmax and O heads of one key with known logits, predicated on `on` (a skipped key leaves m, l and O untouched).
static inline ag_state ag_finish(const ag_logits dt, const uchar256 v_raw, const float64 vs, const ag_state st,
                                 const ag_lanes ln, const bool on, const int heads) {
  const ag_soft s0    = ag_softmax(dt.d0, st.m0, st.l0, ln, on);
  const ag_soft none  = {st.m1, st.l1, st.m1, st.l1};
  const ag_soft s1    = (heads > 4) ? ag_softmax(dt.d1, st.m1, st.l1, ln, on) : none;
  const bfloat256 vbf = ag_bf16(v_raw);
  const float128 vf0  = v_convert_bf16_to_f32_all_b(vbf.v1);
  const float128 vf1  = v_convert_bf16_to_f32_all_b(vbf.v2);
  const float256 v    = {vf0.v1, vf0.v2, vf1.v1, vf1.v2};
  ag_o_quad(0, heads, s0.ap, s0.wt * vs, v, on);
  if (heads > 4) ag_o_quad(16, heads, s1.ap, s1.wt * vs, v, on);
  const ag_state out = {s0.m, s1.m, s0.l, s1.l};
  return out;
}

// Key loop of one non-empty box, one basic block per iteration. Iteration i computes the logits of key i while it
// finishes key i - 1 (softmax and O), so the two dependency chains overlap; one extra iteration drains the last key and
// the first finish is predicated off. m and l live in g_q4_ml[0..3] on entry and exit.
static inline void ag_keys(tensor idx_table, tensor k_packed, tensor k_scales, tensor v_packed, tensor v_scales,
                           const ag_box bx, const int heads) {
  const ag_lanes ln = ag_lane_consts();
  const int end     = ag_trimmed_end(idx_table, bx);
  const int last    = end - 1;
  ag_state st       = {g_q4_ml[0], g_q4_ml[1], g_q4_ml[2], g_q4_ml[3]};
  int row           = ag_row(ag_position(idx_table, bx.w_st, bx), bx);
  ag_key next       = ag_fetch(k_packed, k_scales, v_packed, v_scales, bx.kv_h, row);
  int kp_next       = ag_position(idx_table, s_i32_min(bx.w_st + 1, last), bx);
  const float64 zf  = 0.0f;
  ag_logits dt      = {zf, zf};
  uchar256 v_prev   = next.v;
  float64 vs_prev   = next.vs;
  bool on_prev      = 0;
  #pragma clang loop unroll(disable)
  for (int step = bx.w_st; step <= end; ++step) {
    const bool on    = (row >= 0) && (step < end);
    const ag_key key = next;
    row     = ag_row(kp_next, bx);
    next    = ag_fetch(k_packed, k_scales, v_packed, v_scales, bx.kv_h, row);
    kp_next = ag_position(idx_table, s_i32_min(step + 2, last), bx);
    st      = ag_finish(dt, v_prev, vs_prev, st, ln, on_prev, heads);
    dt      = ag_key_logits(key, bx.scale, ln, heads);
    v_prev  = key.v;
    vs_prev = key.vs;
    on_prev = on;
  }
  g_q4_ml[0] = st.m0;
  g_q4_ml[1] = st.m1;
  g_q4_ml[2] = st.l0;
  g_q4_ml[3] = st.l1;
}

// The key loop of the launch's head count.
static inline void ag_box_keys(tensor idx_table, tensor k_packed, tensor k_scales, tensor v_packed, tensor v_scales,
                               const ag_box bx, const int heads) {
  if (heads == 8) {
    ag_keys(idx_table, k_packed, k_scales, v_packed, v_scales, bx, 8);
  } else if (heads == 4) {
    ag_keys(idx_table, k_packed, k_scales, v_packed, v_scales, bx, 4);
  } else if (heads == 2) {
    ag_keys(idx_table, k_packed, k_scales, v_packed, v_scales, bx, 2);
  } else {
    ag_keys(idx_table, k_packed, k_scales, v_packed, v_scales, bx, 1);
  }
}

#endif  // BANZ_ATTN_GATHER_H
