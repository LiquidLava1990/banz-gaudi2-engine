// SPDX-License-Identifier: Apache-2.0
#ifndef BANZ_E2M1_H
#define BANZ_E2M1_H

// BF16 bits of E2M1 code c (0..15) times 2^(e - 127), base = (e - 1) << 7 (the bits of 0.5 x 2^(e - 127)). Code 8
// gives -0.0, as the reference dequant does.
static inline ushort128 e2m1_bf16(const ushort128 c, const ushort128 base) {
  const ushort128 m = c & (unsigned short)7u;
  const ushort128 t = (m << (unsigned short)6u) + base;
  const ushort128 t1 = v_u16_sel_eq_u16_b(m, (unsigned short)1u, base, t);
  const ushort128 t0 = v_u16_sel_eq_u16_b(m, (unsigned short)0u, (ushort128)(unsigned short)0u, t1);
  return v_u16_sel_less_u16_b(c, (unsigned short)8u, t0, t0 | (unsigned short)0x8000u);
}

#endif
