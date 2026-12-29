// SPDX-License-Identifier: Apache-2.0
// Five tensors, count and mode as in the row gather. Grid X counts 128-value
// vectors (4 * count). Use boxes divisible by 16 when there is enough work.
// CORE_KV_IDENTITY is a separate object for host-proven consecutive page rows.
#include "../common/tpc_math_safe.h"
#include "../common/core_kv_fp4.h"

typedef struct { int page, slot; } Entry;
typedef struct { Entry a, b, c, d; } Entries;
typedef struct { uchar256 a, b, c, d, sa, sb, sc, sd; } Batch;

KVQ_INL Entry entry_at(tensor pages, tensor slots, int i, int rows) {
#ifdef CORE_KV_IDENTITY
  (void)pages;
  (void)slots;
  return (Entry){i >> (rows == 128 ? 7 : 6), i & (rows - 1)};
#else
  (void)rows;
  const int5 at = {i, 0, 0, 0, 0};
  const int p = s_i32_ld_g(gen_addr(at, pages));
  const int s = s_i32_ld_g(gen_addr(at, slots));
  return (Entry){p, s};
#endif
}

KVQ_INL Entries read_entries(tensor pages, tensor slots, int i, int rows) {
  return (Entries){entry_at(pages, slots, i, rows), entry_at(pages, slots, i + 1, rows),
                   entry_at(pages, slots, i + 2, rows), entry_at(pages, slots, i + 3, rows)};
}

KVQ_INL int all_pages(Entries e) {
  return (e.a.page | e.b.page | e.c.page | e.d.page |
          e.a.slot | e.b.slot | e.c.slot | e.d.slot) >= 0;
}

KVQ_INL Batch fetch4(tensor pool, Entries e, int rows) {
  Batch v;
  v.a = kvq_ld_latent_codes(pool, e.a.slot, e.a.page);
  v.b = kvq_ld_latent_codes(pool, e.b.slot, e.b.page);
  v.c = kvq_ld_latent_codes(pool, e.c.slot, e.c.page);
  v.d = kvq_ld_latent_codes(pool, e.d.slot, e.d.page);
#ifdef CORE_KV_IDENTITY
  // The caller aligns every batch to four rows. No scale read crosses a line.
  const uchar256 s = v_u8_ld_tnsr_partial_b(
      (int5){(e.a.slot & 7) << 5, rows + (e.a.slot >> 3), 0, e.a.page, 0}, pool, 127, 0, 0);
  v.sa = kvq_spread(s);
  v.sb = v_u8_mov_group_b(v.sa, 0xFFFFFFFFu, KVQ_SWAP_GRP, 0);
  v.sc = v_u8_mov_dual_group_all_b(s, 0xFFFFFFFFu, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
  v.sd = v_u8_mov_group_b(v.sc, 0xFFFFFFFFu, KVQ_SWAP_GRP, 0);
#else
  v.sa = kvq_spread(kvq_ld_latent_scales(pool, e.a.slot, e.a.page, rows));
  v.sb = kvq_spread(kvq_ld_latent_scales(pool, e.b.slot, e.b.page, rows));
  v.sc = kvq_spread(kvq_ld_latent_scales(pool, e.c.slot, e.c.page, rows));
  v.sd = kvq_spread(kvq_ld_latent_scales(pool, e.d.slot, e.d.page, rows));
#endif
  return v;
}

KVQ_INL void emit4(tensor out, int row, Batch v, bfloat128 table, ushort128 ix) {
#pragma clang loop unroll(full)
  for (int c = 0; c < 4; ++c) {
    const bfloat128 a = kvq_latent_chunk(v.a, v.sa, c, table, ix);
    const bfloat128 b = kvq_latent_chunk(v.b, v.sb, c, table, ix);
    const bfloat128 d = kvq_latent_chunk(v.c, v.sc, c, table, ix);
    const bfloat128 f = kvq_latent_chunk(v.d, v.sd, c, table, ix);
    int5 dst = {c << 7, row, 0, 0, 0};
    v_bf16_st_tnsr(dst, out, a); dst[1]++;
    v_bf16_st_tnsr(dst, out, b); dst[1]++;
    v_bf16_st_tnsr(dst, out, d); dst[1]++;
    v_bf16_st_tnsr(dst, out, f);
  }
}

// A box edge may own just part of a row. Negative slots override ring tags.
KVQ_INL void emit_row(tensor pool, tensor ring, tensor out, Entry e, int row, int rows,
                      int first, int stop, bfloat128 table, ushort128 ix) {
  if (e.slot >= 0 && e.page >= 0 && rows != 0) {
    const uchar256 code = kvq_ld_latent_codes(pool, e.slot, e.page);
    const uchar256 s = kvq_spread(kvq_ld_latent_scales(pool, e.slot, e.page, rows));
#pragma clang loop unroll(disable)
    for (int c = first; c < stop; ++c)
      v_bf16_st_tnsr((int5){c << 7, row, 0, 0, 0}, out, kvq_latent_chunk(code, s, c, table, ix));
  } else {
#pragma clang loop unroll(disable)
    for (int c = first; c < stop; ++c) {
      bfloat128 x = (bfloat128)(bf16)0.0f;
      if (e.slot >= 0 && e.page < 0)
        x = v_bf16_ld_tnsr_b((int5){c << 7, e.slot, 0, ~e.page, 0}, ring, SW_L0CS);
      v_bf16_st_tnsr((int5){c << 7, row, 0, 0, 0}, out, x);
    }
  }
}

void main(tensor pool, tensor ring, tensor pages, tensor slots, tensor out, int count, int mode) {
  if (mode != 0 || count <= 0 || (int)get_dim_size(out, 0) < 512) return;
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int n = s_i32_min(s_i32_min(count, (int)get_dim_size(out, 1)),
                          s_i32_min((int)get_dim_size(pages, 0), (int)get_dim_size(slots, 0)));
  if (n <= 0 || n > 0x1fffffff) return;
  const int lo = s_i32_max(0, beg[0]), hi = s_i32_min(n << 2, end[0]);
  if (lo >= hi) return;
  const int rows = kvq_latent_rows(pool);
  const bfloat128 table = kvq_table(KVQ_LATENT_HALF);
  const ushort128 ix = kvq_latent_index();
  int i = lo >> 2;
  const int whole = hi >> 2;
  if (lo & 3) {
    emit_row(pool, ring, out, entry_at(pages, slots, i, rows), i, rows,
             lo & 3, s_i32_min(4, hi - (i << 2)), table, ix);
    ++i;
  }
#ifdef CORE_KV_IDENTITY
  while ((i & 3) && i < whole) {
    emit_row(pool, ring, out, entry_at(pages, slots, i, rows), i, rows, 0, 4, table, ix);
    ++i;
  }
#endif
  // Carry the first non-page batch into the fallback without reloading its lists.
  if (i + 4 <= whole) {
    Entries e = read_entries(pages, slots, i, rows);
#pragma clang loop unroll(disable)
    while (i + 4 <= whole) {
      if (rows && all_pages(e)) {
        Batch pending = fetch4(pool, e, rows);
        i += 4;
#pragma clang loop unroll(disable)
        while (i + 4 <= whole) {
          e = read_entries(pages, slots, i, rows);
          if (!all_pages(e)) break;
          const Batch next = fetch4(pool, e, rows);
          emit4(out, i - 4, pending, table, ix);
          pending = next;
          i += 4;
        }
        emit4(out, i - 4, pending, table, ix);
      } else {
        emit_row(pool, ring, out, e.a, i, rows, 0, 4, table, ix);
        emit_row(pool, ring, out, e.b, i + 1, rows, 0, 4, table, ix);
        emit_row(pool, ring, out, e.c, i + 2, rows, 0, 4, table, ix);
        emit_row(pool, ring, out, e.d, i + 3, rows, 0, 4, table, ix);
        i += 4;
        if (i + 4 <= whole) e = read_entries(pages, slots, i, rows);
      }
    }
  }
  for (; (i << 2) < hi; ++i)
    emit_row(pool, ring, out, entry_at(pages, slots, i, rows), i, rows,
             0, s_i32_min(4, hi - (i << 2)), table, ix);
}
