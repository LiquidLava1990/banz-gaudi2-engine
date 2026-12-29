// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Qwen4 split-KV INT4 decode attention with a scheduled token loop
// (`banz_qwen4_splitkv_int4_pipe_bf16.c`, drop-in for banz_qwen4_splitkv_int4_bf16, same ABI).
//
// The live kernel spends most of each token waiting: the two GQA quads and the eight O-head
// updates run as rolled loops, every O head waits on a chain of dual-group rotations, the
// online-softmax state round-trips through VLM, and each token's index, K, V and scale loads are
// issued only when the token starts, so every token also waits on global memory.
//
// For the live configuration (mode 0, linear slab, SWZ INT4, 8 Q heads per KV head) this kernel
// runs a straight-line token body instead: both quads and all eight heads unrolled, each head's
// softmax weights taken straight from its own dual group (the bytes the rotation chain delivers),
// softmax state in registers, and loads issued ahead (K, V and scales one token ahead, the index
// entry two tokens ahead). Every floating-point operation, its operands and its order per
// accumulator are the live kernel's, so all outputs are the same bytes. Every other
// configuration (mode 1, paged KV, LIN INT4, other GQA ratios) runs the live kernel unchanged.

static void q4skv_live_main(tensor q, tensor k_packed, tensor k_scales, tensor v_packed,
                            tensor v_scales, tensor bt_or_slots, tensor seq_lens,
                            tensor idx_table, tensor out_bf16, tensor out_part, tensor m_part,
                            tensor l_part, float scale, int mode, int num_splits, int q_per_kv,
                            int slot_stride, int k_sparse, int flags);
#define main q4skv_live_main
#include "banz_qwen4_splitkv_int4_bf16.c"
#undef main

typedef struct { float64 m0, m1, l0, l1; } q4p_ml;       // softmax state of both quads
typedef struct { float64 m, l, ap, wt; } q4p_sm;         // one quad's softmax step
typedef struct { float64 d0, d1; } q4p_dt;               // scaled QK logits of both quads
typedef struct { uchar256 k, v; } q4p_kv;                // one token's K and V
typedef struct { float k, v; } q4p_sc;                   // one token's K and V scales
typedef struct { uint64 g8; uchar256 m4, m2, m1, sh_ap, sh_wt; } q4p_lanes;
typedef struct { int b, kv_h, w_st, w_end, eff_ks, seq_len, lin_base, rows; float scale; } q4p_box;
typedef struct { int rows, num_b, h_q, h_kv, eff_ks, use_slots, emit_part; } q4p_cfg;

// Lane constants of the live kernel's reductions and softmax broadcasts.
static inline q4p_lanes q4p_lane_consts(void) {
  const uint64 lid    = read_lane_id_4b_b();
  const uint64 base_g = (0x80u | ((lid & 8u) << 2u)) * 0x01010101u;
  const uint64 g8_b   = base_g | ((lid & 7u) * 0x01010101u);
  const q4p_lanes ln  = {lid & 7u,
                         (uchar256)(g8_b ^ 0x04040404u),
                         (uchar256)(g8_b ^ 0x02020202u),
                         (uchar256)(g8_b ^ 0x01010101u),
                         (uchar256)base_g,
                         (uchar256)(base_g + 0x01010101u)};
  return ln;
}

// Index entry of a step (dense mode loads entry 0, so the load is always in range).
static inline int q4p_kp(tensor idx_table, const int step, const q4p_box bx) {
  const int sparse = (bx.eff_ks > 0) ? 1 : 0;
  const int raw    = s_i32_ld_g(gen_addr((int5){sparse ? step : 0, sparse ? bx.b : 0, 0, 0, 0},
                                         idx_table));
  return sparse ? raw : step;
}

// Slab row of an index entry, or -1 where the live kernel skips the token (branch free).
static inline int q4p_row(const int kp, const q4p_box bx) {
  const int row      = bx.lin_base + kp;
  const int in_len   = ((unsigned int)kp < (unsigned int)bx.seq_len) ? 1 : 0;
  const int in_slab  = ((unsigned int)row < (unsigned int)bx.rows) ? 1 : 0;
  const int has_slot = (bx.lin_base >= 0) ? 1 : 0;
  return ((in_len & in_slab & has_slot) != 0) ? row : -1;
}

// One token's K and V (a skipped token reads row 0: in range, never used).
static inline q4p_kv q4p_fetch_kv(tensor k_packed, tensor v_packed, const int kv_h,
                                  const int row) {
  const int r     = s_i32_max(row, 0);
  const q4p_kv kv = {v_u8_ld_tnsr_b((int5){0, kv_h, r, 0, 0}, k_packed, Q4SKV_KV_LD_SW),
                     v_u8_ld_tnsr_b((int5){0, kv_h, r, 0, 0}, v_packed, Q4SKV_KV_LD_SW)};
  return kv;
}

// One token's K and V scales (row 0 for a skipped token, as above).
static inline q4p_sc q4p_fetch_sc(tensor k_scales, tensor v_scales, const int kv_h,
                                  const int row) {
  const int r     = s_i32_max(row, 0);
  const q4p_sc sc = {s_f32_ld_g(gen_addr((int5){kv_h, r, 0, 0, 0}, k_scales)),
                     s_f32_ld_g(gen_addr((int5){kv_h, r, 0, 0, 0}, v_scales))};
  return sc;
}

// SWZ INT4 nibbles (one unpacked load) to BF16, exactly as the live kernel converts them.
static inline bfloat256 q4p_bf16(const uchar256 raw) {
  const char256 i8 = ((char256)(raw << (unsigned char)4)) >> (char)4;
  return v_convert_i8_to_bf16_all_b(i8, 0);
}

// Scaled QK logits of one quad (Q vectors g_q4_q[qb .. qb + 7]): dual group i holds head i.
static inline float64 q4p_qk(const int qb, const bfloat256 kbf, const float ks,
                             const q4p_lanes ln) {
  const float64 zf    = 0.0f;
  const float128 z128 = {zf, zf};
  float128 p0 = v_bf16_mac_acc32_b(g_q4_q[qb + 0], kbf.v1, z128);
  float128 p1 = v_bf16_mac_acc32_b(g_q4_q[qb + 2], kbf.v1, z128);
  float128 p2 = v_bf16_mac_acc32_b(g_q4_q[qb + 4], kbf.v1, z128);
  float128 p3 = v_bf16_mac_acc32_b(g_q4_q[qb + 6], kbf.v1, z128);
  p0 = v_bf16_mac_acc32_b(g_q4_q[qb + 1], kbf.v2, p0);
  p1 = v_bf16_mac_acc32_b(g_q4_q[qb + 3], kbf.v2, p1);
  p2 = v_bf16_mac_acc32_b(g_q4_q[qb + 5], kbf.v2, p2);
  p3 = v_bf16_mac_acc32_b(g_q4_q[qb + 7], kbf.v2, p3);
  return q4skv_reduce4(p0.v1 + p0.v2, p1.v1 + p1.v2, p2.v1 + p2.v2, p3.v1 + p3.v2,
                       ln.m4, ln.m2, ln.m1) * ks;
}

// The live kernel's online-softmax step of one quad. m and l keep their values when `on` is
// false (a token the live kernel skips).
static inline q4p_sm q4p_softmax(const float64 dt, const float64 ms, const float64 ls,
                                 const q4p_lanes ln, const bool on) {
  const float64 zf = 0.0f;
  const float64 mx = v_f32_sel_eq_f32_b(dt, dt, v_f32_max_b(ms, dt), dt);
  const float64 mn = v_f32_sel_grt_f32_b(ls, zf, mx, dt, 0, ms, on, 0);
  const float64 bs = v_f32_sel_eq_u32_b(ln.g8, 1u, dt, ms);
  const float64 ea = v_f32_sel_eq_f32_b(bs, mn, zf, bs - mn);
  const float64 ex = q4skv_exp_nonpos(ea);
  const float64 ap = v_f32_sel_grt_f32_b(ls, zf, v_f32_shuffle_b(ex, ln.sh_ap, 0, ex), zf);
  const float64 wt = v_f32_shuffle_b(ex, ln.sh_wt, 0, ex);
  const q4p_sm st  = {mn, v_f32_mov_b(v_f32_mac_b(ls, ap, wt, 0), 0, ls, on, 0), ap, wt};
  return st;
}

// O update o = o * ah + wh * v of one FP32 vector; o is kept when `on` is false.
static inline float64 q4p_o_vec(const float64 o, const float64 ah, const float64 wh,
                                const float64 v, const bool on) {
  return v_f32_mac_b(wh, v, v_f32_mul_b(o, ah, 0, o, on, 0), 0, on, 0);
}

// O update of one head (4 FP32 vectors at g_q4_o[ob]) with its broadcast weights.
static inline void q4p_o_head(const int ob, const float64 ah, const float64 wh,
                              const float128 vf0, const float128 vf1, const bool on) {
  g_q4_o[ob + 0] = q4p_o_vec(g_q4_o[ob + 0], ah, wh, vf0.v1, on);
  g_q4_o[ob + 1] = q4p_o_vec(g_q4_o[ob + 1], ah, wh, vf0.v2, on);
  g_q4_o[ob + 2] = q4p_o_vec(g_q4_o[ob + 2], ah, wh, vf1.v1, on);
  g_q4_o[ob + 3] = q4p_o_vec(g_q4_o[ob + 3], ah, wh, vf1.v2, on);
}

// O update of one quad: head i takes dual group i of the quad's ap and wt * vs vectors.
static inline void q4p_o_quad(const int ob, const float64 ar, const float64 wr,
                              const float128 vf0, const float128 vf1, const bool on) {
  q4p_o_head(ob + 0,  Q4SKV_BCAST_DG(ar, 0), Q4SKV_BCAST_DG(wr, 0), vf0, vf1, on);
  q4p_o_head(ob + 4,  Q4SKV_BCAST_DG(ar, 1), Q4SKV_BCAST_DG(wr, 1), vf0, vf1, on);
  q4p_o_head(ob + 8,  Q4SKV_BCAST_DG(ar, 2), Q4SKV_BCAST_DG(wr, 2), vf0, vf1, on);
  q4p_o_head(ob + 12, Q4SKV_BCAST_DG(ar, 3), Q4SKV_BCAST_DG(wr, 3), vf0, vf1, on);
}

// Scaled QK logits of one token for both quads.
static inline q4p_dt q4p_logits(const uchar256 k_raw, const float k_scale, const float scale,
                                const q4p_lanes ln) {
  const bfloat256 kbf = q4p_bf16(k_raw);
  const float ks      = k_scale * scale;
  const q4p_dt dt     = {q4p_qk(0, kbf, ks, ln), q4p_qk(8, kbf, ks, ln)};
  return dt;
}

// Softmax of both quads, then all eight O heads, for one token with known logits. Predicated on
// `on`, so a token the live kernel skips leaves m, l and O untouched without a branch.
static inline q4p_ml q4p_finish(const q4p_dt dt, const uchar256 v_raw, const float v_scale,
                                const q4p_ml st, const q4p_lanes ln, const bool on) {
  const q4p_sm s0     = q4p_softmax(dt.d0, st.m0, st.l0, ln, on);
  const q4p_sm s1     = q4p_softmax(dt.d1, st.m1, st.l1, ln, on);
  const bfloat256 vbf = q4p_bf16(v_raw);
  const float128 vf0  = v_convert_bf16_to_f32_all_b(vbf.v1);
  const float128 vf1  = v_convert_bf16_to_f32_all_b(vbf.v2);
  q4p_o_quad(0,  s0.ap, s0.wt * v_scale, vf0, vf1, on);
  q4p_o_quad(16, s1.ap, s1.wt * v_scale, vf0, vf1, on);
  const q4p_ml out = {s0.m, s1.m, s0.l, s1.l};
  return out;
}

// Token loop of one non-empty box, one basic block per iteration. Iteration i computes the QK
// logits of token i while it finishes token i - 1 (softmax and O), so the two dependency chains
// overlap; one extra iteration drains the last token and the first finish is predicated off.
// K, V and scales of token i + 1 and the index entry of token i + 2 are in flight meanwhile.
// m and l live in g_q4_ml[0..3] on entry and exit.
static inline void q4p_tokens(tensor idx_table, tensor k_packed, tensor k_scales,
                              tensor v_packed, tensor v_scales, const q4p_box bx) {
  const q4p_lanes ln = q4p_lane_consts();
  const int last     = bx.w_end - 1;
  q4p_ml st          = {g_q4_ml[0], g_q4_ml[1], g_q4_ml[2], g_q4_ml[3]};
  int row            = q4p_row(q4p_kp(idx_table, bx.w_st, bx), bx);
  q4p_kv nx_kv       = q4p_fetch_kv(k_packed, v_packed, bx.kv_h, row);
  q4p_sc nx_sc       = q4p_fetch_sc(k_scales, v_scales, bx.kv_h, row);
  int kp_next        = q4p_kp(idx_table, s_i32_min(bx.w_st + 1, last), bx);
  const float64 zf   = 0.0f;
  q4p_dt dt          = {zf, zf};  // placeholders: the first finish is predicated off
  uchar256 v_prev    = nx_kv.v;
  float vs_prev      = nx_sc.v;
  bool on_prev       = 0;
  #pragma clang loop unroll(disable)
  for (int step = bx.w_st; step <= bx.w_end; ++step) {
    const bool on   = (row >= 0) && (step < bx.w_end);
    const q4p_kv kv = nx_kv;
    const q4p_sc sc = nx_sc;
    row     = q4p_row(kp_next, bx);
    nx_kv   = q4p_fetch_kv(k_packed, v_packed, bx.kv_h, row);
    nx_sc   = q4p_fetch_sc(k_scales, v_scales, bx.kv_h, row);
    kp_next = q4p_kp(idx_table, s_i32_min(step + 2, last), bx);
    st      = q4p_finish(dt, v_prev, vs_prev, st, ln, on_prev);
    dt      = q4p_logits(kv.k, sc.k, bx.scale, ln);
    v_prev  = kv.v;
    vs_prev = sc.v;
    on_prev = on;
  }
  g_q4_ml[0] = st.m0;
  g_q4_ml[1] = st.m1;
  g_q4_ml[2] = st.l0;
  g_q4_ml[3] = st.l1;
}

// The live box prologue: zero O, load the 8 Q heads (zeros for an empty box), reset m and l.
static inline void q4p_box_init(tensor q, const int b, const int h_base, const int nonempty) {
  const float64 zf   = 0.0f;
  const bfloat128 zb = (bfloat128)0.0bf;
  #pragma clang loop unroll(disable)
  for (int i = 0; i < 32; ++i) {
    g_q4_o[i] = zf;
  }
  #pragma clang loop unroll(disable)
  for (int hh = 0; hh < Q4SKV_MAX_GQA; ++hh) {
    const int h = h_base + hh;
    g_q4_q[(hh << 1) + 0] = (nonempty != 0) ? v_bf16_ld_tnsr_b((int5){0, h, b, 0, 0}, q, 0) : zb;
    g_q4_q[(hh << 1) + 1] = (nonempty != 0) ? v_bf16_ld_tnsr_b((int5){128, h, b, 0, 0}, q, 0) : zb;
  }
  g_q4_ml[0] = (float64)(uint64)0xFF800000u;
  g_q4_ml[1] = (float64)(uint64)0xFF800000u;
  g_q4_ml[2] = zf;
  g_q4_ml[3] = zf;
}

// Partial outputs of one head: linear FP32 O plus m and l of the head's dual group.
static inline void q4p_store_part(tensor out_part, tensor m_part, tensor l_part, const int s,
                                  const int hi, const int b, const int ob, const float64 mh,
                                  const float64 lh) {
  const uint64 lid   = read_lane_id_4b_b();
  const float128 lv0 = q4skv_zip_eo(g_q4_o[ob + 0], g_q4_o[ob + 1], lid);
  const float128 lv1 = q4skv_zip_eo(g_q4_o[ob + 2], g_q4_o[ob + 3], lid);
  v_f32_st_tnsr((int5){0,   s, hi, b, 0}, out_part, lv0.v1, 0);
  v_f32_st_tnsr((int5){64,  s, hi, b, 0}, out_part, lv0.v2, 0);
  v_f32_st_tnsr((int5){128, s, hi, b, 0}, out_part, lv1.v1, 0);
  v_f32_st_tnsr((int5){192, s, hi, b, 0}, out_part, lv1.v2, 0);
  v_f32_st_tnsr_partial((int5){s, hi, b, 0, 0}, m_part, mh, 0, 0, 0);
  v_f32_st_tnsr_partial((int5){s, hi, b, 0, 0}, l_part, lh, 0, 0, 0);
}

// Final normalized BF16 output of one head (single split).
static inline void q4p_store_bf16(tensor out_bf16, const int hi, const int b, const int ob,
                                  const float64 inv_l) {
  const bfloat128 b0 = convert_float128_to_bfloat128(
      (float128){g_q4_o[ob + 0] * inv_l, g_q4_o[ob + 1] * inv_l}, SW_RHNE);
  const bfloat128 b1 = convert_float128_to_bfloat128(
      (float128){g_q4_o[ob + 2] * inv_l, g_q4_o[ob + 3] * inv_l}, SW_RHNE);
  v_bf16_st_tnsr((int5){0,   hi, b, 0, 0}, out_bf16, b0, 0);
  v_bf16_st_tnsr((int5){128, hi, b, 0, 0}, out_bf16, b1, 0);
}

// The live box epilogue for 2 quads of 4 heads.
static inline void q4p_epilogue(tensor out_bf16, tensor out_part, tensor m_part, tensor l_part,
                                const int b, const int s, const int h_base, const int emit_part) {
  #pragma clang loop unroll(disable)
  for (int quad = 0; quad < 2; ++quad) {
    float64 mr = g_q4_ml[quad];
    float64 lr = g_q4_ml[2 + quad];
    float64 ir = q4skv_rcp_nonneg(lr);
    #pragma clang loop unroll(disable)
    for (int hh = 0; hh < 4; ++hh) {
      const int hq = (quad << 2) + hh;
      if (emit_part != 0) {
        q4p_store_part(out_part, m_part, l_part, s, h_base + hq, b, hq << 2,
                       Q4SKV_BCAST_DG(mr, 0), Q4SKV_BCAST_DG(lr, 0));
      } else {
        q4p_store_bf16(out_bf16, h_base + hq, b, hq << 2, Q4SKV_BCAST_DG(ir, 0));
      }
      mr = Q4SKV_ROT_DG(mr);
      lr = Q4SKV_ROT_DG(lr);
      ir = Q4SKV_ROT_DG(ir);
    }
  }
}

// One box: (row b, split s, KV head bx.kv_h) over tokens [bx.w_st, bx.w_end).
static inline void q4p_box_run(tensor q, tensor k_packed, tensor k_scales, tensor v_packed,
                               tensor v_scales, tensor idx_table, tensor out_bf16,
                               tensor out_part, tensor m_part, tensor l_part, const q4p_box bx,
                               const int s, const int emit_part) {
  const int h_base   = bx.kv_h * Q4SKV_MAX_GQA;
  const int nonempty = (bx.w_st < bx.w_end) ? 1 : 0;
  q4p_box_init(q, bx.b, h_base, nonempty);
  // A row without a KV slot skips every token in the live kernel, so the box keeps its prologue state.
  if (nonempty != 0 && bx.lin_base >= 0) q4p_tokens(idx_table, k_packed, k_scales, v_packed, v_scales, bx);
  q4p_epilogue(out_bf16, out_part, m_part, l_part, bx.b, s, h_base, emit_part);
}

// The live mode-0 input checks for a linear slab with 8 Q heads per KV head; rows == 0 means
// the live kernel returns without writing anything.
static inline q4p_cfg q4p_validate(tensor q, tensor k_packed, tensor k_scales, tensor v_packed,
                                   tensor v_scales, tensor bt_or_slots, tensor seq_lens,
                                   tensor idx_table, const int num_splits, const int slot_stride,
                                   const int k_sparse, const int flags) {
  q4p_cfg cf = {0, (int)get_dim_size(q, 2), (int)get_dim_size(q, 1),
                (int)get_dim_size(k_packed, 1), 0,
                ((flags & Q4SKV_FLAG_USE_SLOT_IDS) != 0) ? 1 : 0,
                ((num_splits > 1) || ((flags & Q4SKV_FLAG_FORCE_PARTIAL) != 0)) ? 1 : 0};
  const int rows = s_i32_min(
      s_i32_min((int)get_dim_size(k_packed, 2), (int)get_dim_size(v_packed, 2)),
      s_i32_min((int)get_dim_size(k_scales, 1), (int)get_dim_size(v_scales, 1)));
  if (num_splits <= 0 || num_splits > Q4SKV_MAX_SPLITS || (int)get_dim_size(q, 0) != 256 ||
      cf.h_q <= 0 || cf.num_b <= 0 || (int)get_dim_size(seq_lens, 0) < cf.num_b) {
    return cf;
  }
  if ((int)get_dim_size(k_packed, 0) < 128 || (int)get_dim_size(v_packed, 0) < 128 ||
      cf.h_kv <= 0 || rows <= 0 || slot_stride <= 0 ||
      (int)get_dim_size(k_scales, 0) < cf.h_kv || (int)get_dim_size(v_scales, 0) < cf.h_kv ||
      (cf.use_slots != 0 && (int)get_dim_size(bt_or_slots, 0) < cf.num_b) ||
      Q4SKV_MAX_GQA * cf.h_kv > cf.h_q) {
    return cf;
  }
  cf.eff_ks = (k_sparse > 0) ? s_i32_min(k_sparse, (int)get_dim_size(idx_table, 0)) : 0;
  if (k_sparse > 0 && (cf.eff_ks <= 0 || (int)get_dim_size(idx_table, 1) < cf.num_b)) return cf;
  cf.rows = rows;
  return cf;
}

// The live output-shape checks (partials, or the direct BF16 output for a single split).
static inline int q4p_outputs_ok(tensor out_bf16, tensor out_part, tensor m_part, tensor l_part,
                                 const q4p_cfg cf, const int num_splits) {
  if (cf.emit_part == 0) {
    return ((int)get_dim_size(out_bf16, 0) >= 256 && (int)get_dim_size(out_bf16, 1) >= cf.h_q &&
            (int)get_dim_size(out_bf16, 2) >= cf.num_b) ? 1 : 0;
  }
  return ((int)get_dim_size(out_part, 0) >= 256 && (int)get_dim_size(out_part, 1) >= num_splits &&
          (int)get_dim_size(out_part, 2) >= cf.h_q && (int)get_dim_size(out_part, 3) >= cf.num_b &&
          (int)get_dim_size(m_part, 0) >= num_splits && (int)get_dim_size(m_part, 1) >= cf.h_q &&
          (int)get_dim_size(m_part, 2) >= cf.num_b && (int)get_dim_size(l_part, 0) >= num_splits &&
          (int)get_dim_size(l_part, 1) >= cf.h_q && (int)get_dim_size(l_part, 2) >= cf.num_b)
             ? 1 : 0;
}

// Boxes of one batch row in the live order (split, then KV head). Returns 1 when the row's work
// exceeds Q4SKV_MAX_WORK, where the live kernel stops the whole launch.
static inline int q4p_row_boxes(tensor q, tensor k_packed, tensor k_scales, tensor v_packed,
                                tensor v_scales, tensor bt_or_slots, tensor seq_lens,
                                tensor idx_table, tensor out_bf16, tensor out_part,
                                tensor m_part, tensor l_part, const q4p_cfg cf, const int b,
                                const int num_splits, const int slot_stride, const float scale) {
  const int5 beg    = get_index_space_offset();
  const int5 end    = beg + get_index_space_size();
  const int seq_len = s_i32_max(s_i32_ld_g(gen_addr((int5){b, 0, 0, 0, 0}, seq_lens)), 0);
  const int tw      = (seq_len <= 0) ? 0 : ((cf.eff_ks > 0) ? cf.eff_ks : seq_len);
  if (tw > Q4SKV_MAX_WORK) return 1;
  const int c_raw = q4skv_ceil_div(tw, num_splits);
  const int chunk = (tw >= (num_splits << 5)) ? ((c_raw + 7) & ~7) : c_raw;
  const int slot  = (cf.use_slots != 0)
                        ? s_i32_ld_g(gen_addr((int5){b, 0, 0, 0, 0}, bt_or_slots)) : b;
  q4p_box bx = {b, 0, 0, 0, cf.eff_ks, seq_len, (slot >= 0) ? (slot * slot_stride) : -1,
                cf.rows, scale};
  const int s_end = s_i32_min(end[1], num_splits);
  const int h_end = s_i32_min(end[0], cf.h_kv);
  #pragma clang loop unroll(disable)
  for (int s = s_i32_max(beg[1], 0); s < s_end; ++s) {
    const int cand = s * chunk;
    bx.w_st        = (chunk > 0 && cand < tw) ? cand : tw;
    bx.w_end       = s_i32_min(bx.w_st + chunk, tw);
    #pragma clang loop unroll(disable)
    for (int kv_h = s_i32_max(beg[0], 0); kv_h < h_end; ++kv_h) {
      bx.kv_h = kv_h;
      q4p_box_run(q, k_packed, k_scales, v_packed, v_scales, idx_table, out_bf16, out_part,
                  m_part, l_part, bx, s, cf.emit_part);
    }
  }
  return 0;
}

void main(tensor q,
          tensor k_packed,
          tensor k_scales,
          tensor v_packed,
          tensor v_scales,
          tensor bt_or_slots,
          tensor seq_lens,
          tensor idx_table,
          tensor out_bf16,
          tensor out_part,
          tensor m_part,
          tensor l_part,
          float scale,
          int mode,
          int num_splits,
          int q_per_kv,
          int slot_stride,
          int k_sparse,
          int flags) {
  const int layout = flags & (Q4SKV_FLAG_SWIZZLED | Q4SKV_FLAG_PAGED);
  if (mode != 0 || q_per_kv != Q4SKV_MAX_GQA || layout != Q4SKV_FLAG_SWIZZLED) {
    q4skv_live_main(q, k_packed, k_scales, v_packed, v_scales, bt_or_slots, seq_lens, idx_table,
                    out_bf16, out_part, m_part, l_part, scale, mode, num_splits, q_per_kv,
                    slot_stride, k_sparse, flags);
    return;
  }
  const q4p_cfg cf = q4p_validate(q, k_packed, k_scales, v_packed, v_scales, bt_or_slots,
                                  seq_lens, idx_table, num_splits, slot_stride, k_sparse, flags);
  if (cf.rows <= 0 || q4p_outputs_ok(out_bf16, out_part, m_part, l_part, cf, num_splits) == 0) {
    return;
  }
  const int b_beg = s_i32_max(get_index_space_offset()[2], 0);
  const int b_end = s_i32_min(get_index_space_offset()[2] + get_index_space_size()[2], cf.num_b);
  #pragma clang loop unroll(disable)
  for (int b = b_beg; b < b_end; ++b) {
    if (q4p_row_boxes(q, k_packed, k_scales, v_packed, v_scales, bt_or_slots, seq_lens,
                      idx_table, out_bf16, out_part, m_part, l_part, cf, b, num_splits,
                      slot_stride, scale) != 0) {
      return;
    }
  }
}
