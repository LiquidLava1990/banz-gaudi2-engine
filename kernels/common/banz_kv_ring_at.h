// SPDX-License-Identifier: Apache-2.0
// The ring row a step's row writes, shared by the kernels that write KV rings: position p lands in row p % B of its chat
// slot, and a ring row written twice in one launch goes to the newest token.
#ifndef BANZ_KV_RING_AT_H
#define BANZ_KV_RING_AT_H

#define KW_DIM(t, i) ((int)get_dim_size(t, i))

// The I32 element {a, b} of t.
static inline int kw_i32(tensor t, int a, int b) {
  return s_i32_ld_g(gen_addr((int5){a, b, 0, 0, 0}, t));
}

// 1 when launch row `row` holds position q of chat slot `slot`.
static inline int kw_holds(tensor positions, tensor row_slots, int row, int rows, int q, int slot) {
  if (row >= rows) return 0;
  return (int)(kw_i32(positions, row, 0) == q) & (int)(kw_i32(row_slots, row, 0) == slot);
}

// Where row `row` lands in its slot's ring, {0, p % B, 0, slot, 0}; at[3] = -1 leaves the row untouched.
static inline int5 kw_ring_at(tensor positions, tensor row_slots, int row, int rows, int ring, int ring_pow2,
                              int n_slots) {
  int5      at   = {0, 0, 0, -1, 0};
  const int p    = kw_i32(positions, row, 0);
  const int slot = kw_i32(row_slots, row, 0);
  if (p < 0 || slot < 0 || slot >= n_slots) return at;
  if (kw_holds(positions, row_slots, row + ring, rows, p + ring, slot)) return at;
  at[1] = ring_pow2 ? (p & (ring - 1)) : (p % ring);
  at[3] = slot;
  return at;
}

#endif
