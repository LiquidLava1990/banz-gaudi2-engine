// SPDX-License-Identifier: Apache-2.0
// Second half of the 24 engine expert router: writes the head of the plan, the packed rows with their pads and the packed
// row of every pick, from what part 1 left in `work` and `plan`. The tensors, the values and the stages are in
// core_moe_route_24tpc.h. Stage: PACK.
#include "core_moe_route_24tpc.h"

static LOCAL int          cursor[384];
static LOCAL unsigned int seen[12];

// The next n packed rows of expert e, in the order of the picks. The first time an expert comes its first row is read
// from `work`; `seen` holds one bit an expert, so no word is read that was not written.
static inline int reserve_rows(tensor work, int p, int e, int n) {
    if (e < 0) return -1;
    const int          i   = e >> 5;
    const unsigned int bit = 1u << (e & 31);
    const int          dst = (seen[i] & bit) ? cursor[e] : LD(work, e, ROUTE24_CURSOR + p);
    seen[i] |= bit;
    cursor[e] = dst + n;
    return dst;
}

// Pick k of row r: its row, its expert and its weight, moved as bits (a NaN stays the same NaN).
#define EMIT_PICK(k, e)                                 \
    do {                                                \
        const int d = reserve_rows(work, p, e, 1);      \
        if (d >= 0) {                                   \
            ST(tok, d, 0, r);                           \
            ST(exp, d, 0, e);                           \
            PUT_N(rw, d, 0, 1, permute(w, k));          \
            dst = EQ(lane, k, d, dst);                  \
        }                                               \
    } while (0)

// The six picks of row r, w its weights.
static inline void scatter_row(tensor ids, tensor tok, tensor rw, tensor exp, tensor slot, tensor work, int64 w, int r,
                               int p, int world, int rank) {
    const int   e0 = route24_owner(LD(ids, 0, r), world, rank), e1 = route24_owner(LD(ids, 1, r), world, rank);
    const int   e2 = route24_owner(LD(ids, 2, r), world, rank), e3 = route24_owner(LD(ids, 3, r), world, rank);
    const int   e4 = route24_owner(LD(ids, 4, r), world, rank), e5 = route24_owner(LD(ids, 5, r), world, rank);
    const int64 lane = LANES;
    if (e0 == e1 && e0 == e2 && e0 == e3 && e0 == e4 && e0 == e5) {
        if (e0 < 0) {
            PUT_N(slot, 0, r, ROUTE24_TOP_K, -1);
            return;
        }
        const int d = reserve_rows(work, p, e0, ROUTE24_TOP_K);
        PUT_N(tok, d, 0, ROUTE24_TOP_K, r);
        PUT_N(rw, d, 0, ROUTE24_TOP_K, w);
        PUT_N(exp, d, 0, ROUTE24_TOP_K, e0);
        PUT_N(slot, 0, r, ROUTE24_TOP_K, lane + d);
        return;
    }
    int64 dst = -1;
    EMIT_PICK(0, e0);
    EMIT_PICK(1, e1);
    EMIT_PICK(2, e2);
    EMIT_PICK(3, e3);
    EMIT_PICK(4, e4);
    EMIT_PICK(5, e5);
    PUT_N(slot, 0, r, ROUTE24_TOP_K, dst);
}
#undef EMIT_PICK

// Line 0 of the plan (RouteBucketHead). The block sums of `work` hold padded rows, picks, active, kept and checksum in
// lanes 0..4; one word a member holds its weights that are not finite: first row << 12 | how many.
static inline void publish(tensor plan, tensor work, int groups, int ne, int cap, int seq) {
    const int64 lane = LANES;
    int64       m    = 0;
    LOOP for (int j = 0; j < groups; ++j) m = ADD_MOD(m, VLD(work, 64 * j, ROUTE24_SUM));
    const int64 diag  = GT(lane, ROUTE24_MEMBERS - 1, ROUTE24_MAX_BUCKET << 12, VLD(work, 0, ROUTE24_BAD));
    const int64 bad   = route24_sum64(diag & 4095);
    int64       first = SHR(diag, 12);
    LOOP for (int b = 1; b < 64; b <<= 1) {
        const int64 peer = permute(first, b);
        first            = MINV(first, peer);
    }
    const int64 total  = route24_sum64(EQ(lane, 0, m, 0));
    const int64 active = route24_sum64(EQ(lane, 2, m, 0));
    int64       head   = EQ(lane, 0, (int)ROUTE24_MAGIC, 0);
    head               = EQ(lane, 1, GT(total, cap, 1, 0), head);
    head               = EQ(lane, 2, seq, head);
    head               = EQ(lane, 3, permute(m, 2), head);
    head               = EQ(lane, 4, total, head);
    head               = EQ(lane, 5, active, head);
    head               = EQ(lane, 6, ne - active, head);
    head               = EQ(lane, 7, EQ(first, ROUTE24_MAX_BUCKET, -1, first), head);
    head               = EQ(lane, 8, bad, head);
    head               = EQ(lane, 9, permute(permute(m, 8), 2), head);
    head               = EQ(lane, 10, permute(permute(m, 8), 6), head);
    VST(plan, 0, 0, head);
    LOOP for (int j = 1; j < groups; ++j) VST(plan, 64 * j, 0, (int64)0);
}

// 1 when the packed rows are more than the tables hold; then no member writes a row. The sums are read only when the
// tables could be too small at all (an expert's pads are at most 255 rows).
static inline int over_cap(tensor work, int rows, int ne, int cap, int groups) {
    if (cap >= rows * ROUTE24_TOP_K + ne * 255) return 0;
    int total = 0;
    LOOP for (int j = 0; j < groups; ++j) total += LD(work, j * 64, ROUTE24_SUM);
    return total > cap;
}

// The pads behind the rows of experts p, p + 24, ...
static inline void write_pads(tensor plan, tensor tok, tensor rw, tensor exp, tensor work, int ne, int p) {
    LOOP for (int e = p; e < ne; e += ROUTE24_MEMBERS) {
        const int h = LD(work, e, ROUTE24_PAD);
        if (!h) continue;
        const int n = LD(plan, e, 1);
        if (h == n) continue;
        const int off = LD(plan, e, 2);
        LOOP for (int i = n; i < h; i += 64) {
            const int len = h - i < 64 ? h - i : 64;
            PUT_N(tok, off + i, 0, len, -1);
            PUT_N(rw, off + i, 0, len, 0);
            PUT_N(exp, off + i, 0, len, -1);
        }
    }
}

static inline void pack(tensor ids, tensor weights, tensor plan, tensor tok, tensor rw, tensor exp, tensor slot,
                        tensor work, int rows, int bucket, int ne, int rank, int world, int cap, int seq, int p,
                        int groups) {
    if (!p) publish(plan, work, groups, ne, cap, seq);
    if (over_cap(work, rows, ne, cap, groups)) return;
    write_pads(plan, tok, rw, exp, work, ne, p);
    const int start = route24_cut(rows, p), end = route24_cut(rows, p + 1);
    if (start < end) {
        LOOP for (int i = 0; i < (ne >> 5); ++i) seen[i] = 0u;
        LOOP for (int r = start; r < end; ++r)
            scatter_row(ids, tok, rw, exp, slot, work, VLD(weights, 0, r), r, p, world, rank);
    }
    LOOP for (int r = rows + p; r < bucket; r += ROUTE24_MEMBERS) PUT_N(slot, 0, r, ROUTE24_TOP_K, -1);
}

void ROUTE24_ENTRY(tensor ids, tensor weights, tensor last, tensor plan, tensor tok, tensor rw, tensor exp, tensor slot,
                   tensor work, int rows, int top_k, int ne, int rank, int world, int cap, int mask, int seq, int stage) {
    const int5 lo   = get_index_space_offset();
    const int5 size = get_index_space_size();
    if (!route24_box_ok(lo, size) || stage != ROUTE24_PACK) return;
    if (!route24_accepts(ids, weights, last, plan, tok, rw, exp, slot, work, rows, top_k, ne, rank, world, cap, mask)) return;
    const int bucket = (int)get_dim_size(ids, 1);
    const int groups = world == 1 ? 6 : 2;
    LOOP for (int p = lo[0]; p < lo[0] + size[0]; ++p)
        pack(ids, weights, plan, tok, rw, exp, slot, work, rows, bucket, ne, rank, world, cap, seq, p, groups);
    cache_flush(0);
}
