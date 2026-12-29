// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: banz_dsv4_kv_gather_bf16 mode 0 over FP4 pages. Copies `count` latent rows as BF16 [512, count] into a
// contiguous tile: entry i is row u_sl[i] of page u_pb[i] (k_cache U8 [256, lines, 1, pages], banz_dsv41_kv_fp4.h), or of
// chat slot ~u_pb[i]'s window ring (win_cache BF16) when u_pb[i] is below 0; a u_sl below 0 writes zeros.
// The launch is the BF16 build's (5 tensors, SRFs count and mode, index space {count}). It writes nothing in the FP8
// modes 1 and 2, which the runner refuses with FP4 pages. A page row over a BF16 k_cache reads as zeros.
//
// Rows go four at a time while four entries in a row are all page rows, all ring rows or all empty: the next four rows' loads are
// issued before the four ahead of them are unpacked and stored, and the sixteen unpacks of four rows overlap, so neither
// the memory's nor the vector unit's latency is waited for.
#include "../common/tpc_math_safe.h"
#include "../common/banz_dsv41_kv_fp4.h"
#include "../common/banz_row_quad.h"

// Four entries of the key list.
typedef struct {
  int pb0, sl0, pb1, sl1, pb2, sl2, pb3, sl3;
} KvgEntries;

// Codes and scale bytes of four page rows.
typedef struct {
  uchar256 c0, s0, c1, s1, c2, s2, c3, s3;
} KvgCodes4;

KVQ_INL int kvg_entry(tensor list, int i) { return s_i32_ld_g(gen_addr((int5){i, 0, 0, 0, 0}, list)); }

KVQ_INL KvgEntries kvg_entries(tensor u_pb, tensor u_sl, int i) {
  KvgEntries e;
  e.sl0 = kvg_entry(u_sl, i);     e.pb0 = kvg_entry(u_pb, i);
  e.sl1 = kvg_entry(u_sl, i + 1); e.pb1 = kvg_entry(u_pb, i + 1);
  e.sl2 = kvg_entry(u_sl, i + 2); e.pb2 = kvg_entry(u_pb, i + 2);
  e.sl3 = kvg_entry(u_sl, i + 3); e.pb3 = kvg_entry(u_pb, i + 3);
  return e;
}

KVQ_INL int kvg_all_pages(const KvgEntries e) {
  return ((e.sl0 | e.sl1 | e.sl2 | e.sl3) | (e.pb0 | e.pb1 | e.pb2 | e.pb3)) >= 0;
}

KVQ_INL int kvg_all_ring(const KvgEntries e) {
  return (e.sl0 | e.sl1 | e.sl2 | e.sl3) >= 0 && (e.pb0 & e.pb1 & e.pb2 & e.pb3) < 0;
}

KVQ_INL KvgCodes4 kvg_ld_codes4(tensor k_cache, const KvgEntries e, int rows) {
  KvgCodes4 q;
  q.c0 = kvq_ld_latent_codes(k_cache, e.sl0, e.pb0);
  q.s0 = kvq_ld_latent_scales(k_cache, e.sl0, e.pb0, rows);
  q.c1 = kvq_ld_latent_codes(k_cache, e.sl1, e.pb1);
  q.s1 = kvq_ld_latent_scales(k_cache, e.sl1, e.pb1, rows);
  q.c2 = kvq_ld_latent_codes(k_cache, e.sl2, e.pb2);
  q.s2 = kvq_ld_latent_scales(k_cache, e.sl2, e.pb2, rows);
  q.c3 = kvq_ld_latent_codes(k_cache, e.sl3, e.pb3);
  q.s3 = kvq_ld_latent_scales(k_cache, e.sl3, e.pb3, rows);
  return q;
}

// Tile rows `row` to `row` + 3 from their codes and scale bytes.
KVQ_INL void kvg_st_codes4(tensor k_out, int row, const KvgCodes4 q, const bfloat128 table, const ushort128 index) {
  const uchar256 s0 = kvq_spread(q.s0), s1 = kvq_spread(q.s1), s2 = kvq_spread(q.s2), s3 = kvq_spread(q.s3);
#pragma clang loop unroll(full)
  for (int c = 0; c < 4; ++c) {
    const bfloat128 v0 = kvq_latent_chunk(q.c0, s0, c, table, index);
    const bfloat128 v1 = kvq_latent_chunk(q.c1, s1, c, table, index);
    const bfloat128 v2 = kvq_latent_chunk(q.c2, s2, c, table, index);
    const bfloat128 v3 = kvq_latent_chunk(q.c3, s3, c, table, index);
    int5 to = {c << 7, row, 0, 0, 0};
    v_bf16_st_tnsr(to, k_out, v0); to[1] += 1;
    v_bf16_st_tnsr(to, k_out, v1); to[1] += 1;
    v_bf16_st_tnsr(to, k_out, v2); to[1] += 1;
    v_bf16_st_tnsr(to, k_out, v3);
  }
}

// The page rows from entry i on, four at a time, up to `end` or the first four that are not all page rows; returns the
// first entry left.
KVQ_INL int kvg_run_pages(tensor k_cache, tensor u_pb, tensor u_sl, tensor k_out, int i, int end, int rows,
                          const bfloat128 table, const ushort128 index) {
  KvgEntries e = kvg_entries(u_pb, u_sl, i);
  if (rows == 0 || !kvg_all_pages(e)) return i;
  KvgCodes4 pend = kvg_ld_codes4(k_cache, e, rows);
#pragma clang loop unroll(disable)
  for (i += 4; i < end; i += 4) {
    e = kvg_entries(u_pb, u_sl, i);
    if (!kvg_all_pages(e)) break;
    const KvgCodes4 next = kvg_ld_codes4(k_cache, e, rows);
    kvg_st_codes4(k_out, i - 4, pend, table, index);
    pend = next;
  }
  kvg_st_codes4(k_out, i - 4, pend, table, index);
  return i;
}

// The same for window ring rows, which are BF16 already.
KVQ_INL int kvg_run_ring(tensor win_cache, tensor u_pb, tensor u_sl, tensor k_out, int i, int end) {
  KvgEntries e = kvg_entries(u_pb, u_sl, i);
  if (!kvg_all_ring(e)) return i;
  KvgQuad pend = kvg_load4_static(win_cache, e.sl0, ~e.pb0, e.sl1, ~e.pb1, e.sl2, ~e.pb2, e.sl3, ~e.pb3);
#pragma clang loop unroll(disable)
  for (i += 4; i < end; i += 4) {
    e = kvg_entries(u_pb, u_sl, i);
    if (!kvg_all_ring(e)) break;
    const KvgQuad next = kvg_load4_static(win_cache, e.sl0, ~e.pb0, e.sl1, ~e.pb1, e.sl2, ~e.pb2, e.sl3, ~e.pb3);
    kvg_store4_fwd(k_out, i - 4, pend);
    pend = next;
  }
  kvg_store4_fwd(k_out, i - 4, pend);
  return i;
}

// The same for empty entries: rows of zeros.
KVQ_INL int kvg_run_empty(tensor u_sl, tensor k_out, int i, int end) {
  const bfloat128 zero = (bf16)0.0f;
#pragma clang loop unroll(disable)
  for (; i < end; i += 4) {
    const int all = kvg_entry(u_sl, i) & kvg_entry(u_sl, i + 1) & kvg_entry(u_sl, i + 2) & kvg_entry(u_sl, i + 3);
    if (all >= 0) break;
    kvg_store4_fwd(k_out, i, (KvgQuad){zero, zero, zero, zero, zero, zero, zero, zero, zero, zero, zero, zero, zero, zero, zero, zero});
  }
  return i;
}

// One entry of any kind.
KVQ_INL void kvg_one(tensor k_cache, tensor win_cache, tensor k_out, int i, int pb, int sl, int rows,
                     const bfloat128 table, const ushort128 index) {
  if (sl < 0 || pb < 0 || rows == 0) {
    kvg_copy1(win_cache, win_cache, k_out, i, pb, pb < 0 ? sl : -1, (bfloat128)(bf16)0.0f);
    return;
  }
  const uchar256 codes = kvq_ld_latent_codes(k_cache, sl, pb);
  const uchar256 scales = kvq_spread(kvq_ld_latent_scales(k_cache, sl, pb, rows));
#pragma clang loop unroll(full)
  for (int c = 0; c < 4; ++c) {
    v_bf16_st_tnsr((int5){c << 7, i, 0, 0, 0}, k_out, kvq_latent_chunk(codes, scales, c, table, index));
  }
}

void main(tensor k_cache, tensor win_cache, tensor u_pb, tensor u_sl, tensor k_out, int count, int mode) {
  if (mode != 0 || (int)get_dim_size(k_out, 0) < 512) return;
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int n_in = s_i32_min((int)get_dim_size(u_pb, 0), (int)get_dim_size(u_sl, 0));
  const int lim = s_i32_min(count, s_i32_min(n_in, (int)get_dim_size(k_out, 1)));
  const int i0 = s_i32_max(beg[0], 0), i1 = s_i32_min(end[0], lim);
  if (i0 >= i1) return;
  const int rows = kvq_latent_rows(k_cache);
  const bfloat128 table = kvq_table(KVQ_LATENT_HALF);
  const ushort128 index = kvq_latent_index();
  const int i4 = i0 + ((i1 - i0) & ~3);
  int i = i0;
#pragma clang loop unroll(disable)
  while (i < i1) {
    const int from = i;
    if (i < i4) i = kvg_run_pages(k_cache, u_pb, u_sl, k_out, i, i4, rows, table, index);
    if (i < i4) i = kvg_run_ring(win_cache, u_pb, u_sl, k_out, i, i4);
    if (i < i4) i = kvg_run_empty(u_sl, k_out, i, i4);
    if (i != from) continue;
    const int stop = s_i32_min(i + 4, i1);
#pragma clang loop unroll(disable)
    for (; i < stop; ++i) {
      kvg_one(k_cache, win_cache, k_out, i, kvg_entry(u_pb, i), kvg_entry(u_sl, i), rows, table, index);
    }
  }
}
