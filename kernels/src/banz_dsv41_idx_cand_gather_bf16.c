// DeepSeek V4.1 candidate index layers above 16K positions: each row's candidate scores gathered from dense
// position scores (banz/core/key_search/idx_cand_dense.hpp, BANZ_DSV41_IDX_CAND_DENSE). Same values as idx_score_bf16 with
// candidates: in 128-slot tile t of row r, group g is valid when cb = cand[16 t + g, r] >= 0, 8 cb < C and
// 8 cb < pos_lim (block tables cover pos_lim = MB * B positions); nv adds min(8, C - 8 cb) per valid group; slot
// s_loc < nv is dense[8 cand[16 t + s_loc / 8, r] + s_loc % 8, r], every other slot BF16 -inf. C = pos + 1
// (candidate layers have ratio 1; the host refuses other ratios).
// Tensors: dense BF16 [Sd, R] (Sd >= 8 x the largest candidate block + 8), positions I32 [R] (-1: padding row,
// untouched), cand I32 [MC, R], out BF16 [S, R]. SRF: pos_lim. Index space {S / 128, R}.
// Per tile: the 16 candidate blocks are read with independent scalar loads first, then the 16 vector loads
// (one per group, at 8 cb - 8 g so the group's 8 values land in lanes 8 g .. 8 g + 7); no load waits on another.

#define CG_NEG_INF 0xFF80u

// Slots one group adds to nv: min(8, C - 8 cb) when valid, else 0.
static inline int cg_group_nv(int cb, int C, int pos_lim) {
  const int ci = 8 * cb;
  if (cb < 0 || ci >= C || ci >= pos_lim) return 0;
#ifdef CG_NEG_CONTROL
  return 8;
#else
  return (C - ci < 8) ? (C - ci) : 8;
#endif
}

static void cg_tile(int t, int row, int C, int pos_lim, tensor dense, tensor cand, tensor out) {
  const int mc = (int)get_dim_size(cand, 0);
  int cb[16];
#pragma unroll
  for (int g = 0; g < 16; ++g) {
    const int cg = 16 * t + g;
    const int5 c = {cg < mc ? cg : mc - 1, row, 0, 0, 0};
    const int v = s_i32_ld_g(gen_addr(c, cand));
    cb[g] = cg < mc ? v : -1;
  }
  int nv = 0;
#pragma unroll
  for (int g = 0; g < 16; ++g) nv += cg_group_nv(cb[g], C, pos_lim);
  const ushort128 lid = read_lane_id_2b_b();
  const ushort128 grp = lid >> 3;
  ushort128 acc = CG_NEG_INF;
#pragma unroll
  for (int g = 0; g < 16; ++g) {
    if (cb[g] < 0 || 8 * g >= nv) continue;
    const int5 at = {8 * cb[g] - 8 * g, row, 0, 0, 0};
    acc = v_u16_sel_eq_u16_b(grp, (unsigned short)g, v_u16_ld_tnsr_b(at, dense), acc);
  }
  acc = v_u16_sel_less_u16_b(lid, (unsigned short)nv, acc, (unsigned short)CG_NEG_INF);
  const int5 o = {128 * t, row, 0, 0, 0};
  v_u16_st_tnsr(o, out, acc);
}

void main(tensor dense, tensor positions, tensor cand, tensor out, int pos_lim) {
  if ((int)get_dim_size(out, 0) % 128 != 0 || (int)get_dim_size(cand, 0) < 1 || pos_lim < 0) return;
  const int5 off = get_index_space_offset(), size = get_index_space_size();
  for (int row = off[1]; row < off[1] + size[1]; ++row) {
    const int5 cp = {row, 0, 0, 0, 0};
    const int pos = s_i32_ld_g(gen_addr(cp, positions));
    if (pos < 0) continue;
    for (int t = off[0]; t < off[0] + size[0]; ++t) cg_tile(t, row, pos + 1, pos_lim, dense, cand, out);
  }
}
