// Banz F1 Engine: DeepSeek V4.1 MoE router on FP32 logits with a per-row text or image correction bias.
//
// Per row (the 1214 Gate.forward, model.py:811-829):
//   s[e] = sqrt(softplus(logits[e] * inv_temp))                       (softplus threshold 20, as torch)
//   ids = the top_k experts of s[e] + bias[e], or + bias_vl[e] on image rows
//   w[k] = s[ids[k]] / (sum_k s[ids[k]] + 1e-20) * route_scale          (renorm == 0 or top_k == 1 skips the division)
// The bias only picks experts; the weights come from the unbiased scores.
// Selection follows torch.topk on CUDA: keys rank by their radix order (SortingRadixSelect.cuh), so every NaN ties
// above +inf, and a tie at the cutoff keeps the lower id ("the first seen set", TensorTopK.cu). Non-finite values
// flow as in model.py: a NaN key is picked and makes every weight NaN; a +inf score gives weights NaN, 0, ..., 0;
// a -inf logit scores 0. Taken and padded lanes hold RT_OUT, a key no float maps to, so -inf keys stay eligible.
//
// Tensors (dim 0 fastest):
//   0 logits   F32 [E, N]  gate GEMM output in FP32 (x.float() @ W.float()^T), E <= 512
//   1 bias     F32 [E]     correction bias of text rows
//   2 bias_vl  F32 [E]     correction bias of image rows (read only for rows with is_image != 0)
//   3 is_image I32 [N]     1 inside an image span (unread when use_vl == 0)
//   4 topk_ids I32 [K, N]  selected global expert ids, K = min(top_k, E, 16)
//   5 topk_w   F32 [K, N]  routing weights
// SRFs: top_k (6), inv_temp (1.0f), route_scale (1.5f), use_vl, renorm (1)
// Index space: {N}; one member per row.
#include "tpc_math_safe.h"
#include "banz_dsv4_lanes.h"

#define RT_MAXV 8
#define RT_OUT (-2147483647 - 1)  // INT32_MIN: below the radix key of every float, -inf included
#define RT_NONE 2147483647        // INT32_MAX: no candidate id

typedef struct {
  int64 key[RT_MAXV];      // radix order of s + bias, or RT_OUT once taken or past the last expert
  float64 score[RT_MAXV];  // unbiased scores s
  int64 id;                // the expert taken last, in every lane
  float64 w;               // its unbiased score, in every lane
} rt_row;

static inline int64 rt_ids(int v) { return (int64)read_lane_id_4b_b() + v * 64; }

// CUDA's radix key of a float as a signed INT32 (SortingRadixSelect.cuh: NaN on top, sign-flipped magnitudes),
// so v_i32_max_b ranks keys exactly as torch.topk on CUDA.
static inline int64 rt_radix_key(float64 v) {
  const int64 b = (int64)v_f32_sel_eq_f32_b(v, v, v, (float64)(uint64)0x7FFFFFFFu);
  return v_i32_sel_less_i32_b(b, 0, (int64)((uint64)b ^ 0x7FFFFFFFu), b);
}

// s = sqrt(softplus(x)) with a NaN logit kept NaN (+inf gives +inf and -inf gives 0 through the helpers).
static inline float64 rt_score(float64 x) {
  const float64 s = tpc_sqrt_f32_safe(tpc_softplus_f32_safe(x, 1.0f, 20.0f));
  return v_f32_sel_eq_f32_b(x, x, s, x);
}

#ifdef __TPC__
#define RT_LD_F32(at, t) v_f32_ld_tnsr_b(at, t, 0, SW_L0CS)
static __local__ float64 g_rt_bias[RT_MAXV];
static __local__ float64 g_rt_bias_vl[RT_MAXV];
#else
#define RT_LD_F32(at, t) v_f32_ld_tnsr_b(at, t)
static float64 g_rt_bias[RT_MAXV];
static float64 g_rt_bias_vl[RT_MAXV];
#endif

static inline rt_row rt_scores(tensor logits, int image, int row, int experts, int nvec, float inv_temp) {
  rt_row r;
  for (int v = 0; v < nvec; ++v) {
    const int5 at = {v * 64, row, 0, 0, 0};
    r.score[v] = rt_score(RT_LD_F32(at, logits) * inv_temp);
    const float64 b = image ? g_rt_bias_vl[v] : g_rt_bias[v];
    r.key[v] = v_i32_sel_less_i32_b(rt_ids(v), experts, rt_radix_key(r.score[v] + b), RT_OUT);
  }
  r.id = 0;
  r.w = 0.0f;
  return r;
}

// Takes the best eligible expert (lowest id on a tie) into r.id and r.w and retires its key.
static inline rt_row rt_take(rt_row r, int nvec) {
  int64 m = r.key[0];
  for (int v = 1; v < nvec; ++v) m = v_i32_max_b(m, r.key[v]);
  m = dsv4_all_max_i32(m);
  int64 cand = RT_NONE;
  for (int v = 0; v < nvec; ++v) cand = v_i32_min_b(cand, v_i32_sel_eq_i32_b(r.key[v], m, rt_ids(v), RT_NONE));
  r.id = dsv4_all_min_i32(cand);
  float64 s = 0.0f;
  for (int v = 0; v < nvec; ++v) {
    const int64 ids = rt_ids(v);
    s = s + v_f32_sel_eq_i32_b(ids, r.id, r.score[v], 0.0f);
    r.key[v] = v_i32_sel_eq_i32_b(ids, r.id, RT_OUT, r.key[v]);
  }
  r.w = dsv4_all_add(s);
  return r;
}

// The picked weights over their sum.
static inline float64 rt_renormed(float64 ws, float64 sum) { return dsv4_div(ws, sum + 1e-20f); }

static inline void rt_select(rt_row r, tensor ids_out, tensor w_out, int row, int top_k, int nvec, float scale,
                             int renorm) {
  const int64 lane = (int64)read_lane_id_4b_b();
  int64 ids = 0;
  float64 ws = 0.0f, sum = 0.0f;
  for (int k = 0; k < top_k; ++k) {
    r = rt_take(r, nvec);
    sum = sum + r.w;
    ids = v_i32_sel_eq_i32_b(lane, k, r.id, ids);
    ws = v_f32_sel_eq_i32_b(lane, k, r.w, ws);
  }
  if (renorm && top_k > 1) ws = rt_renormed(ws, sum);
  ws = ws * scale;
  const int5 at = {0, row, 0, 0, 0};
  v_i32_st_tnsr_partial(at, ids_out, ids, (char)(top_k - 1), 0, 0);
  v_f32_st_tnsr_partial(at, w_out, ws, (char)(top_k - 1), 0, 0);
}

// RT_ROWS4 (build flag, banz_route_rows4_f32): four rows abreast. In rt_take every maximum, minimum and sum over the
// lanes waits for the one before it, so one row alone leaves most slots empty; the rows are independent and fill them.
// Each row gets the values of rt_scores, rt_take and rt_select, so the bytes are the same. The experts go two vectors a
// trip (an odd count gets an empty vector: keys RT_OUT, scores 0), and the pass that retires a key also finds the next
// maximum. A group past the last row repeats that row and stores the same bytes again; a row left alone takes the
// one row loop. Under RT_ROWS4_MIN rows a core the fetch of the second loop's code costs more than it wins, so writing
// steps stay in the one row loop.
#ifndef RT_ROWS4
#define RT_ROWS4 0
#endif
#ifndef RT_ROWS4_MIN
#define RT_ROWS4_MIN 12
#endif
#ifndef RT_ROWS4_CTL
#define RT_ROWS4_CTL 0
#endif
#if RT_ROWS4
#include "banz_lanes.h"
#define RT_G 4
#define RT_UNROLL _Pragma("unroll")
#define RT_EACH(g) RT_UNROLL for (int g = 0; g < RT_G; ++g)
#define RT_ONE_TRIP _Pragma("clang loop unroll(disable)")
static __local__ int64 g_rt_key4[RT_MAXV][RT_G];
static __local__ float64 g_rt_score4[RT_MAXV][RT_G];

typedef struct { int row[RT_G], image[RT_G]; } rt_who4;
typedef struct { int64 r[RT_G]; } rt_i4;    // one vector a row
typedef struct { float64 r[RT_G]; } rt_f4;

// x of every row reduced over all lanes, one step of all four rows after the other.
#define RT_FOLD4(name, type, ty, OP)                                                                                  \
  static inline type name(type x) {                                                                                   \
    const uchar256 m4 = lane_xor_mask(4u), m2 = lane_xor_mask(2u), m1 = lane_xor_mask(1u);                            \
    RT_EACH(g) x.r[g] = OP(x.r[g], v_##ty##_mov_dual_group_all_b(x.r[g], 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));\
    RT_EACH(g) x.r[g] = OP(x.r[g], v_##ty##_mov_dual_group_all_b(x.r[g], 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));\
    RT_EACH(g) x.r[g] = OP(x.r[g], v_##ty##_mov_group_b(x.r[g], 0xFFFFFFFFu, LANE_SWAP_GRP, 0));                      \
    RT_EACH(g) x.r[g] = OP(x.r[g], v_##ty##_shuffle_b(x.r[g], m4, 0, 0));                                             \
    RT_EACH(g) x.r[g] = OP(x.r[g], v_##ty##_shuffle_b(x.r[g], m2, 0, 0));                                             \
    RT_EACH(g) x.r[g] = OP(x.r[g], v_##ty##_shuffle_b(x.r[g], m1, 0, 0));                                             \
    return x;                                                                                                         \
  }
RT_FOLD4(rt_max4, rt_i4, i32, v_i32_max_b)
RT_FOLD4(rt_min4, rt_i4, i32, v_i32_min_b)
#define RT_ADD(a, b) ((a) + (b))
RT_FOLD4(rt_add4, rt_f4, f32, RT_ADD)

// Scores and keys of four rows; returns the highest key of each lane.
static inline rt_i4 rt_scores4(tensor logits, rt_who4 who, int experts, int nvec, float inv_temp) {
  rt_i4 top;
  RT_EACH(g) {
    top.r[g] = RT_OUT;
    g_rt_key4[nvec - 1 + (nvec & 1)][g] = RT_OUT;
    g_rt_score4[nvec - 1 + (nvec & 1)][g] = 0.0f;
  }
  RT_ONE_TRIP for (int v = 0; v < nvec; ++v) {
    const int64 ids = rt_ids(v);
    RT_EACH(g) {
      const int5 at = {v * 64, who.row[g], 0, 0, 0};
      const float64 s = rt_score(RT_LD_F32(at, logits) * inv_temp);
      const float64 b = who.image[g] ? g_rt_bias_vl[v] : g_rt_bias[v];
      const int64 key = v_i32_sel_less_i32_b(ids, experts, rt_radix_key(s + b), RT_OUT);
      g_rt_score4[v][g] = s;
      g_rt_key4[v][g] = key;
      top.r[g] = v_i32_max_b(top.r[g], key);
    }
  }
  return top;
}

typedef struct {
  rt_i4 id, top;  // the expert taken last, in every lane; the highest key left, by lane
  rt_f4 w;        // its unbiased score, in every lane
} rt_took4;

// rt_take of four rows, `top` the highest key of each lane.
static inline rt_took4 rt_take4(rt_i4 top, int nvec) {
  rt_took4 out;
  const rt_i4 m = rt_max4(top);
  RT_EACH(g) { out.id.r[g] = RT_NONE; out.top.r[g] = RT_OUT; out.w.r[g] = 0.0f; }
  RT_ONE_TRIP for (int v = 0; v < nvec; v += 2) {
    RT_EACH(g) {
      const int64 a = v_i32_sel_eq_i32_b(g_rt_key4[v][g], m.r[g], rt_ids(v), RT_NONE);
      const int64 b = v_i32_sel_eq_i32_b(g_rt_key4[v + 1][g], m.r[g], rt_ids(v + 1), RT_NONE);
      out.id.r[g] = v_i32_min_b(out.id.r[g], v_i32_min_b(a, b));
    }
  }
  out.id = rt_min4(out.id);
  RT_ONE_TRIP for (int v = 0; v < nvec; v += 2) {
    RT_UNROLL for (int u = v; u < v + 2; ++u) {
      const int64 ids = rt_ids(u);
      RT_EACH(g) {
        const int64 key = v_i32_sel_eq_i32_b(ids, out.id.r[g], RT_OUT, g_rt_key4[u][g]);
        out.w.r[g] = out.w.r[g] + v_f32_sel_eq_i32_b(ids, out.id.r[g], g_rt_score4[u][g], 0.0f);
        out.top.r[g] = v_i32_max_b(out.top.r[g], key);
        g_rt_key4[u][g] = key;
      }
    }
  }
  out.w = rt_add4(out.w);
  return out;
}

static inline void rt_select4(tensor ids_out, tensor w_out, rt_who4 who, rt_i4 top, int top_k, int nvec, float scale,
                              int renorm) {
  const int64 lane = (int64)read_lane_id_4b_b();
  rt_i4 ids;
  rt_f4 ws, sum;
  RT_EACH(g) { ids.r[g] = 0; ws.r[g] = 0.0f; sum.r[g] = 0.0f; }
  RT_ONE_TRIP for (int k = 0; k < top_k; ++k) {
    const rt_took4 took = rt_take4(top, nvec);
    top = took.top;
    RT_EACH(g) {
      sum.r[g] = sum.r[g] + took.w.r[g];
      ids.r[g] = v_i32_sel_eq_i32_b(lane, k, took.id.r[g], ids.r[g]);
      ws.r[g] = v_f32_sel_eq_i32_b(lane, k, took.w.r[g], ws.r[g]);
    }
  }
  if (renorm && top_k > 1) RT_EACH(g) ws.r[g] = rt_renormed(ws.r[g], sum.r[g]);
#if RT_ROWS4_CTL
  ws.r[RT_G - 1] = ws.r[0];  // planted fault: the last row of a group takes the first one's weights
#endif
  RT_EACH(g) {
    const int5 at = {0, who.row[g], 0, 0, 0};
    v_i32_st_tnsr_partial(at, ids_out, ids.r[g], (char)(top_k - 1), 0, 0);
    v_f32_st_tnsr_partial(at, w_out, ws.r[g] * scale, (char)(top_k - 1), 0, 0);
  }
}
#endif

void main(tensor logits, tensor bias, tensor bias_vl, tensor is_image, tensor topk_ids, tensor topk_w, int top_k,
          float inv_temp, float route_scale, int use_vl, int renorm) {
  const int5 begin = get_index_space_offset();
  const int5 end = begin + get_index_space_size();
  const int experts = get_dim_size(logits, 0);
  const int rows = get_dim_size(logits, 1);
  const int r_end = end[0] < rows ? end[0] : rows;
  if (begin[0] >= r_end || experts <= 0) return;
  int nvec = (experts + 63) >> 6;
  if (nvec > RT_MAXV) nvec = RT_MAXV;
  for (int v = 0; v < nvec; ++v) {
    const int5 at_b = {v * 64, 0, 0, 0, 0};
    g_rt_bias[v] = v_f32_ld_tnsr_b(at_b, bias);
    if (use_vl) g_rt_bias_vl[v] = v_f32_ld_tnsr_b(at_b, bias_vl);
  }
  const int cap = experts < 16 ? experts : 16;
  const int k = top_k < 1 ? 1 : (top_k > cap ? cap : top_k);
  int next = begin[0];
#if RT_ROWS4
  const int groups = r_end - next >= RT_ROWS4_MIN;
  RT_ONE_TRIP for (; groups && next + 1 < r_end; next += RT_G) {
    rt_who4 who;
    RT_EACH(g) {
      who.row[g] = s_i32_min(next + g, r_end - 1);
      const int5 at_i = {who.row[g], 0, 0, 0, 0};
      who.image[g] = use_vl ? s_i32_ld_g(gen_addr(at_i, is_image)) : 0;
    }
    const rt_i4 top = rt_scores4(logits, who, experts, nvec, inv_temp);
    rt_select4(topk_ids, topk_w, who, top, k, nvec, route_scale, renorm);
  }
#endif
  for (int row = next; row < r_end; ++row) {
    const int5 at_m = {row, 0, 0, 0, 0};
    const int image = use_vl ? s_i32_ld_g(gen_addr(at_m, is_image)) : 0;
    rt_select(rt_scores(logits, image, row, experts, nvec, inv_temp), topk_ids, topk_w, row, k, nvec,
              route_scale, renorm);
  }
}
