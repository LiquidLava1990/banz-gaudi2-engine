// DeepSeek V4.1 indexer scores of one TP rank for decode rows (model.py Indexer.forward, the einsum, relu, weights
// and head sum before the all_reduce). For row r and slot s below the row's reach n:
//   score[s, r] = bf16(sum over h of bf16(relu(bf16(q[:, h, r] . key(s))) * bf16(w[h, r] * w_scale))),
// heads summed in order in FP32 from +0; slots from n to the end of their 128 slot tile get -inf.
// The dot is an FP32 lane tree over the 128 dims: exact for the FP4 (E8M0 per 32) query and key whenever every
// partial sum fits FP32, and model.py's einsum rounds that exact dot to BF16 the same way.
// Slot to key: without candidates slot s is compressed row s; with candidates slot s is compressed row
// cand[s / 8, r] * 8 + s % 8 (cand: the kept blocks ascending, -1 after the last, so the valid slots are a prefix).
// Compressed row ci is keys[:, ci % B, 0, block_tables[ci / B, r]].
// Tensors: q BF16 [128, H, R] (RoPE'd, FP4 fake quantized), w BF16 [H, R] (weights_proj(x), unscaled),
//   positions I32 [R] (-1: padding row, untouched), block_tables I32 [MB, R], keys BF16 [128, B, 1, N],
//   cand I32 [MC, R] (read only when use_cand), scores BF16 [S, R].
// SRFs: ratio (compress ratio), use_cand (0 or 1), w_scale (softmax_scale * index_n_heads^-0.5).
// Reach: C = (pos + 1) / ratio; n = C, or 8 * min(ceil(C / 8), MC) with candidates.
// Index space {S / 128, R}: one 128 slot tile of one row per index, members in any order.
// Refused launches write nothing: q or keys not 128 wide, H outside 1..32, w narrower than H, B not a positive
//   multiple of 8, S not a multiple of 128, ratio below 1, or candidates with MC not a multiple of 16.
#include "banz_dsv4_lanes.h"
#ifdef IDX_FP4
#include "banz_dsv41_kv_fp4.h"
#define IDX_KEY_DIM KVQ_LINE
#define IDX_KEY_ROWS(keys) kvq_key_rows(keys)
static __local__ float64 g_lk[16];     // the eight keys of one oct, even and odd values
static __local__ bfloat128 g_ktab[1];  // the FP4 code table
#else
#define IDX_KEY_DIM 128
#define IDX_KEY_ROWS(keys) (int)get_dim_size(keys, 1)
#endif

#include "banz_key_score_tile.h"

// 4-row tiled score for a full tile (nv == 128) with identical block_tables across r0..r0+3 (use_cand == 0, H <= 8).
// Uses a single non-unrolled loop over T=0..1, step=0..7 so code size stays compact (~75 KiB) in TPC I-cache
// while computing bit-exact idx_fold_lo(p0..p7) in-place across g_oct[0..127] with 4x fewer HBM key loads.
static void idx_score_tile_4rows(int t, int r0, int H, tensor keys, tensor scores) {
  const int total_h = 4 * H;
  g_nv = 128;
#pragma clang loop unroll(disable)
  for (int T = 0; T < 2; ++T) {
    const int base = T * 32;
#pragma clang loop unroll(disable)
    for (int step = 0; step < 8; ++step) {
      int u_rev = 0, mode = 0, d_off = 0, s1_off = 0, s2_off = 0;
      if (step == 1) { u_rev = 4; mode = 1; }
      else if (step == 2) { u_rev = 2; d_off = 32; }
      else if (step == 3) { u_rev = 6; mode = 2; s1_off = 32; }
      else if (step == 4) { u_rev = 1; d_off = 32; }
      else if (step == 5) { u_rev = 5; mode = 1; d_off = 32; }
      else if (step == 6) { u_rev = 3; d_off = 64; }
      else if (step == 7) { u_rev = 7; mode = 3; s1_off = 32; s2_off = 64; }
      const int so = 2 * u_rev + T, hb = so >> 3, off = so & 7;
#ifdef IDX_FP4
      idx_stage_leaves(hb, off, keys);
#endif
      const float128 k0 = idx_leaf(0, hb, off, keys), k1 = idx_leaf(1, hb, off, keys);
      const float128 k2 = idx_leaf(2, hb, off, keys), k3 = idx_leaf(3, hb, off, keys);
      const float128 k4 = idx_leaf(4, hb, off, keys), k5 = idx_leaf(5, hb, off, keys);
      const float128 k6 = idx_leaf(6, hb, off, keys), k7 = idx_leaf(7, hb, off, keys);
      const int dst = base + d_off, s1 = base + s1_off, s2 = base + s2_off;
      #pragma clang loop unroll(disable)
      for (int i = 0; i < total_h; ++i) {
        const float64 q1 = g_q1[i], q2 = g_q2[i];
        const float64 p = idx_fold_hi(idx_dot_part(q1, q2, k0), idx_dot_part(q1, q2, k1), idx_dot_part(q1, q2, k2),
                                      idx_dot_part(q1, q2, k3), idx_dot_part(q1, q2, k4), idx_dot_part(q1, q2, k5),
                                      idx_dot_part(q1, q2, k6), idx_dot_part(q1, q2, k7));
        if (mode == 0) {
          g_oct[dst + i] = p;
        } else if (mode == 1) {
          g_oct[dst + i] = idx_comb2(g_oct[dst + i], p);
        } else if (mode == 2) {
          g_oct[dst + i] = idx_comb1(g_oct[dst + i], idx_comb2(g_oct[s1 + i], p));
        } else {
          const float64 c1 = idx_comb1(g_oct[s1 + i], idx_comb2(g_oct[s2 + i], p));
          g_oct[dst + i] = idx_comb0(g_oct[dst + i], c1);
        }
      }
    }
  }
  #pragma clang loop unroll(disable)
  for (int k = 0; k < 4; ++k) {
    const int base_h = k * H;
    float128 acc;
    acc.v1 = 0.0f;
    acc.v2 = 0.0f;
    #pragma clang loop unroll(disable)
    for (int h = 0; h < H; ++h) {
      float128 d;
      d.v1 = g_oct[base_h + h];
      d.v2 = g_oct[32 + base_h + h];
      d = idx_bf16_round(d);
      d.v1 = v_f32_max_b(d.v1, 0.0f) * g_w[base_h + h];
      d.v2 = v_f32_max_b(d.v2, 0.0f) * g_w[base_h + h];
      d = idx_bf16_round(d);
      acc.v1 = acc.v1 + d.v1;
      acc.v2 = acc.v2 + d.v2;
    }
    const int5 c = {128 * t, r0 + k, 0, 0, 0};
    v_bf16_st_tnsr(c, scores, convert_float128_to_bfloat128(acc, SW_RHNE));
  }
}

// Check if rows r0..r0+3 share identical block_tables entries on full tile t (use_cand == 0) and populate g_blk/g_row.
static int idx_tile_groups_4rows(int t, int r0, int min_C, tensor bt, int bsz) {
  const int ci0 = 128 * t;
  const int ci1 = ci0 + 127;
  if (ci1 >= min_C) return 0;
  const int mb = (int)get_dim_size(bt, 0);
  const int lb0 = ci0 / bsz;
  const int lb1 = ci1 / bsz;
  if (lb1 >= mb) return 0;
  for (int lb = lb0; lb <= lb1; ++lb) {
    const int5 c0 = {lb, r0, 0, 0, 0};
    const int b0 = s_i32_ld_g(gen_addr(c0, bt));
    for (int k = 1; k < 4; ++k) {
      const int5 ck = {lb, r0 + k, 0, 0, 0};
      if (s_i32_ld_g(gen_addr(ck, bt)) != b0) return 0;
    }
  }
  int last = -1, blk = 0;
  for (int g = 0; g < 16; ++g) {
    const int ci = ci0 + 8 * g;
    const int lb = ci / bsz;
    if (lb != last) {
      const int5 c = {lb, r0, 0, 0, 0};
      blk = s_i32_ld_g(gen_addr(c, bt));
      last = lb;
    }
    g_blk[g] = blk;
    g_row[g] = ci % bsz;
  }
  return 1;
}

// Check if rows r0..r0+3 share identical cand[] and block_tables[] entries on full tile t (use_cand == 1)
// and populate g_blk/g_row. Enables 4x HBM key reuse on candidate-pruned layers (L24/28/32/36) with 0-ULP parity.
static int idx_tile_groups_4rows_cand(int t, int r0, int min_C, tensor bt, tensor cand, int bsz) {
  const int mb = (int)get_dim_size(bt, 0);
  int last_lb = -1, last_blk = 0;
#pragma clang loop unroll(disable)
  for (int g = 0; g < 16; ++g) {
    const int cg = 16 * t + g;
    const int5 cc0 = {cg, r0, 0, 0, 0};
    const int cb0 = s_i32_ld_g(gen_addr(cc0, cand));
    if (cb0 < 0 || 8 * cb0 + 7 >= min_C) return 0;
    for (int k = 1; k < 4; ++k) {
      const int5 cck = {cg, r0 + k, 0, 0, 0};
      if (s_i32_ld_g(gen_addr(cck, cand)) != cb0) return 0;
    }
    const int ci = 8 * cb0;
    const int lb = ci / bsz;
    if (lb >= mb) return 0;
    if (lb != last_lb) {
      const int5 cb_at0 = {lb, r0, 0, 0, 0};
      const int b0 = s_i32_ld_g(gen_addr(cb_at0, bt));
      for (int k = 1; k < 4; ++k) {
        const int5 cb_atk = {lb, r0 + k, 0, 0, 0};
        if (s_i32_ld_g(gen_addr(cb_atk, bt)) != b0) return 0;
      }
      last_lb = lb;
      last_blk = b0;
    }
    g_blk[g] = last_blk;
    g_row[g] = ci % bsz;
  }
  return 1;
}

void main(tensor q, tensor w, tensor positions, tensor block_tables, tensor keys, tensor cand, tensor scores,
          int ratio, int use_cand, float w_scale) {
  if (!idx_launch_ok(q, w, keys, cand, scores, ratio, use_cand)) return;
#ifdef IDX_FP4
  g_ktab[0] = kvq_table(KVQ_KEY_HALF);
#endif
  const int5 off = get_index_space_offset(), size = get_index_space_size();
  const int H = (int)get_dim_size(q, 1), mc = (int)get_dim_size(cand, 0), st = (int)get_dim_size(scores, 0) / 128;
  const int bsz = IDX_KEY_ROWS(keys);
  const int row_end = off[1] + size[1];
  const int t_end_cap = off[0] + size[0];
  int row = off[1];
  if (H <= 8) {
    while (row + 3 < row_end) {
      int pos4[4], C4[4], tn4[4];
      int all_ok = 1;
      int min_C = 0x7FFFFFFF;
      int max_tn = off[0];
      for (int k = 0; k < 4; ++k) {
        const int5 cp = {row + k, 0, 0, 0, 0};
        const int p = s_i32_ld_g(gen_addr(cp, positions));
        const int C = p < 0 ? 0 : (p + 1) / ratio;
        const int nb = (C + 7) / 8;
        const int need = use_cand ? (8 * (nb < mc ? nb : mc) + 127) / 128 : (C + 127) / 128;
        const int tn = need < t_end_cap ? need : t_end_cap;
        pos4[k] = p;
        C4[k] = C;
        tn4[k] = tn;
        if (p < 0 || need > st || off[0] >= tn) {
          all_ok = 0;
        } else {
          if (C < min_C) min_C = C;
          if (tn > max_tn) max_tn = tn;
        }
      }
      if (!all_ok || min_C < 128) {
        break; // Handled uniformly by the single-row tail loop below (cuts duplicate inline .text < 64 KiB)
      }
      for (int k = 0; k < 4; ++k) idx_stage_row_at(row + k, k * H, H, w_scale, q, w);
      for (int t = off[0]; t < max_tn; ++t) {
        const int grouped = use_cand ? idx_tile_groups_4rows_cand(t, row, min_C, block_tables, cand, bsz)
                                     : idx_tile_groups_4rows(t, row, min_C, block_tables, bsz);
        if (grouped) {
          idx_score_tile_4rows(t, row, H, keys, scores);
        } else {
          #pragma clang loop unroll(disable)
          for (int k = 0; k < 4; ++k) {
            if (t < tn4[k]) idx_score_tile_at(t, row + k, k * H, C4[k], H, use_cand, block_tables, cand, keys, scores);
          }
        }
      }
      row += 4;
    }
  }
  for (; row < row_end; ++row) {
    const int5 cp = {row, 0, 0, 0, 0};
    const int pos = s_i32_ld_g(gen_addr(cp, positions));
    const int C = pos < 0 ? 0 : (pos + 1) / ratio, nb = (C + 7) / 8;
    const int need = (8 * (nb < mc ? nb : mc) * use_cand + C * (1 - use_cand) + 127) / 128;
    const int tn = need < t_end_cap ? need : t_end_cap;
    if (pos < 0 || need > st || off[0] >= tn) continue;
    idx_stage_row(row, H, w_scale, q, w);
    for (int t = off[0]; t < tn; ++t) idx_score_tile(t, row, C, H, use_cand, block_tables, cand, keys, scores);
  }
}
