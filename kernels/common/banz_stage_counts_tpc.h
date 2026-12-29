// SPDX-License-Identifier: Apache-2.0
// Stage counts writer for the second build of a pack kernel (BANZ_PACK_STAGE_COUNTS=1): one count word per list
// section, the core part banz/core/stage_counts.hpp, sheet core/sheets/stage_counts.md. Any expert model's pack kernel
// that knows its active expert slot count can call it once per TPC id.
//
// Block in the config tensor at word 198: magic; own slot | slots << 8 | sections << 16; row base; then first stages,
// batch shifts and jobs, one word per section each. Rows in the latch tensor from the row base: slot m = count row
// (lane s = stages section s runs) then log row (the same counts, lane 63 = n_act). TPC tid writes slots tid,
// tid + n_tpcs, ...: its own slot gets the counts, every other slot's count row goes back to full (the jobs), so a list
// that reads a slot before its launch wrote runs every stage. No magic: nothing is written.
#ifndef BANZ_STAGE_COUNTS_TPC_H
#define BANZ_STAGE_COUNTS_TPC_H

#define BANZ_COUNT_CFG        198
#define BANZ_COUNT_MAGIC      0x53544731
#define BANZ_COUNT_SLOT_WORDS 128

static inline int banz_count_ld_i32(tensor t, int d0) {
  return s_i32_ld_g(gen_addr((int5){d0, 0, 0, 0, 0}, t));
}

static inline void banz_stage_counts_write(tensor t_cfg, tensor t_rows, int tid, int n_tpcs, int n_act) {
  if (banz_count_ld_i32(t_cfg, BANZ_COUNT_CFG) != BANZ_COUNT_MAGIC) return;
  const int w1    = banz_count_ld_i32(t_cfg, BANZ_COUNT_CFG + 1);
  const int own   = w1 & 0xFF;
  const int slots = (w1 >> 8) & 0xFF;
  const int n_sec = (w1 >> 16) & 0xFF;
  if (tid >= slots || n_sec <= 0 || n_sec > 63) return;
  const int   row0  = banz_count_ld_i32(t_cfg, BANZ_COUNT_CFG + 2);
  const int   at    = BANZ_COUNT_CFG + 3;
  const int64 lanes = (int64)read_lane_id_4b_b();
  const int64 first = v_i32_ld_tnsr_b((int5){at, 0, 0, 0, 0}, t_cfg);
  const int64 shift = v_i32_ld_tnsr_b((int5){at + n_sec, 0, 0, 0, 0}, t_cfg);
  const int64 jobs  = v_i32_ld_tnsr_b((int5){at + 2 * n_sec, 0, 0, 0, 0}, t_cfg);
  // ceil(n_act / batch) - first stage, clamped to [0, jobs]; batch = 1 << shift.
  const int64 batch  = v_i32_shl_b((int64)1, shift);
  const int64 need   = v_i32_shr_b(v_i32_sub_b(v_i32_add_b((int64)n_act, batch), (int64)1), shift);
  const int64 cnt    = v_i32_min_b(v_i32_max_b(v_i32_sub_b(need, first), (int64)0), jobs);
  const int64 v_cnt  = v_i32_sel_less_i32_b(lanes, n_sec, cnt, (int64)0);
  const int64 v_full = v_i32_sel_less_i32_b(lanes, n_sec, jobs, (int64)0);
  #pragma clang loop unroll(disable)
  for (int m = tid; m < slots; m += n_tpcs) {
    const int w = row0 + m * BANZ_COUNT_SLOT_WORDS;
    v_i32_st_tnsr((int5){w, 0, 0, 0, 0}, t_rows, (m == own) ? v_cnt : v_full, 0);
    if (m == own) {
      v_i32_st_tnsr((int5){w + 64, 0, 0, 0, 0}, t_rows, v_i32_sel_eq_i32_b(lanes, 63, n_act, v_cnt), 0);
    }
  }
}

#endif  // BANZ_STAGE_COUNTS_TPC_H
