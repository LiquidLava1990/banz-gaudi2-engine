// SPDX-License-Identifier: Apache-2.0
// Second holder choice inside a pack program (core, no model names): the card's side of
// engine/include/banz/core/experts/holder_device.hpp, which gives the words of tensor t_holder. Each present expert
// counts once at its owner; the present copied ones are taken out again and then given WHOLE, in list order, to the
// holder with less planned (ties to the owner). Every card runs the same pass on the same picks, so all agree with no
// message. A pick counts when its token is active, its id is in [0, n_experts) and its weight bits - 1 are below
// 0x7F800000 (above 0, +inf included), as the pack's own filter; the ids that count stay in local memory for the
// pack's own pass, so nothing is loaded twice. Scalar only; 2, 4 or 8 cards, the owner of id g is g % cards.
#ifndef BANZ_HOLDER_PICK_TPC_H
#define BANZ_HOLDER_PICK_TPC_H

#define BANZ_HP_ENTRIES   16
#define BANZ_HP_FIXED_AT  16
#define BANZ_HP_PICKS     64
#define BANZ_HP_SEEN      32  // words: ids below 1,024
#define BANZ_HP_SLOTS     8   // copies a card and layer: slots behind the own ones

static __local__ int g_hp_gid[BANZ_HP_PICKS];      // the step's picks, row after row; -1 where one does not count
static __local__ int g_hp_seen[BANZ_HP_SEEN];
static __local__ int g_hp_present[BANZ_HP_ENTRIES];
static __local__ int g_hp_away[BANZ_HP_ENTRIES];   // own slots whose expert another card runs in this step
static __local__ int g_hp_in_gid[BANZ_HP_ENTRIES]; // copies this card runs in this step: id and slot
static __local__ int g_hp_in_slot[BANZ_HP_ENTRIES];

typedef struct { int on, n_away, n_in; } BanzHolderPick;

static inline int banz_hp_ld(tensor t, int d0, int d1) {
  return s_i32_ld_g(gen_addr((int5){d0, d1, 0, 0, 0}, t));
}

// The planned work of cards 0 to 3 in one register, 4 to 7 in the other, a byte a card. No branch: every core runs this
// before the first gather, and a taken branch costs more than the sums.
#define BANZ_HP_ADD(lo, hi, c, v)  do { const int by_ = (v) << (((c) & 3) << 3); const int up_ = -((c) >> 2); \
                                        lo += by_ & ~up_; hi += by_ & up_; } while (0)
#define BANZ_HP_OF(lo, hi, c)      ((((c) < 4 ? (lo) : (hi)) >> (((c) & 3) << 3)) & 255)

static inline BanzHolderPick banz_hp_choose(tensor t_holder, tensor t_idx, tensor t_w, tensor t_act, int use_act,
                                            int J, int R, int rank, int cards, int shift, int n_experts) {
  BanzHolderPick p = {0, 0, 0};
  int entry = banz_hp_ld(t_holder, 0, 0);
  if (entry < 0 || shift < 1 || shift > 3 || J * R > BANZ_HP_PICKS || n_experts > 32 * BANZ_HP_SEEN) return p;
  p.on = 1;
  const int words = (n_experts + 31) >> 5;
  #pragma clang loop unroll(disable)
  for (int s = 0; s < words; ++s) g_hp_seen[s] = 0;
  int lo = banz_hp_ld(t_holder, BANZ_HP_FIXED_AT, 0);
  int hi = banz_hp_ld(t_holder, BANZ_HP_FIXED_AT + 1, 0);
  int n = 0;
  #pragma clang loop unroll(disable)
  for (int t = 0; t < R; ++t) {
    const int active = (use_act && banz_hp_ld(t_act, t, 0) == 0) ? 0 : 1;
    #pragma clang loop unroll(disable)
    for (int j = 0; j < J; ++j, ++n) {
      const int gid = banz_hp_ld(t_idx, j, t);
      const unsigned int wu = (unsigned int)banz_hp_ld(t_w, j, t);
      const int in_set = (unsigned int)gid < (unsigned int)n_experts ? active : 0;
      const int ok     = (wu - 1u) < 0x7F800000u ? in_set : 0;
      const int g      = ok ? gid : 0;
      const int word   = g_hp_seen[g >> 5];
      const int first  = ok & ~(word >> (g & 31));
      g_hp_seen[g >> 5] = word | (ok << (g & 31));
      g_hp_gid[n]       = ok ? gid : -1;
      const int c = g & (cards - 1);
      BANZ_HP_ADD(lo, hi, c, first);
    }
  }
  int n_present = 0;
  #pragma clang loop unroll(disable)
  for (int i = 0; i < BANZ_HP_ENTRIES; ++i) {
    entry = banz_hp_ld(t_holder, i, 0);
    if (entry < 0) break;
    const int present = (g_hp_seen[(entry & 1023) >> 5] >> (entry & 31)) & 1;
    const int owner   = (entry >> 10) & 7;
    g_hp_present[n_present] = entry;
    n_present += present;
    BANZ_HP_ADD(lo, hi, owner, -present);
  }
  #pragma clang loop unroll(disable)
  for (int i = 0; i < n_present; ++i) {
    entry = g_hp_present[i];
    const int owner = (entry >> 10) & 7;
    const int extra = (entry >> 13) & 7;
    const int moves = BANZ_HP_OF(lo, hi, extra) < BANZ_HP_OF(lo, hi, owner) ? 1 : 0;
    const int card  = moves ? extra : owner;
    BANZ_HP_ADD(lo, hi, card, 1);
    if (!moves) continue;
    if (owner == rank) g_hp_away[p.n_away++] = (entry & 1023) >> shift;
    if (extra == rank) {
      g_hp_in_gid[p.n_in]    = entry & 1023;
      g_hp_in_slot[p.n_in++] = (entry >> 16) & 255;
    }
  }
  return p;
}

// The slot of the copy of `gid` this card runs in this step, -1: none.
static inline int banz_hp_in(int gid, int n_in) {
  #pragma clang loop unroll(disable)
  for (int i = 0; i < n_in; ++i) {
    if (g_hp_in_gid[i] == gid) return g_hp_in_slot[i];
  }
  return -1;
}

#endif  // BANZ_HOLDER_PICK_TPC_H
