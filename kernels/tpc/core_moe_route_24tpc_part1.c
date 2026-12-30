// SPDX-License-Identifier: Apache-2.0
// First half of the 24 engine expert router: counts the picks of every expert and lays the packed rows out. The tensors,
// the values and the stages are in core_moe_route_24tpc.h. Stages: HIST, PREFIX, FUSED (both in one).
#include "core_moe_route_24tpc.h"

static LOCAL int64 count_v[6], before_v[6];

// Height n rounded up to whole runs of the heights `mask` allows (bit b: 4 << b rows), the tail in the smallest that fits.
static inline int64 padded(int64 n, int mask) {
    int top = 4;
    LOOP for (int h = 4; h <= 256; h <<= 1)
        if (mask & (h >> 2)) top = h;
    const int64 rem  = n & (top - 1);
    int64       tail = top;
    LOOP for (int h = 256; h >= 4; h >>= 1)
        if (mask & (h >> 2)) tail = GT(rem, h, tail, h);
    return (n - rem) + EQ(rem, 0, 0, tail);
}

// First packed row of every expert of a block: the heights of all experts that go before it (higher first, then the lower
// number). One XOR permutation a step brings all 64 lanes past each other; the low nine bits hold the reversed number.
static inline int64 offsets(int block, int groups, int64 height) {
    const int64 lane = LANES;
    const int64 key  = SHL(height, 9) + (383 - (lane + 64 * block));
    int64       off  = 0;
    LOOP for (int j = 0; j < groups; ++j) {
        int64 peer = SHL(count_v[j], 9) + (383 - (lane + 64 * j));
        off        = off + GT(peer, key, SHR(peer, 9), 0);
        LOOP for (int i = 1; i < 64; ++i) {
            peer = permute(peer, i & -i);
            off  = off + GT(peer, key, SHR(peer, 9), 0);
        }
    }
    return EQ(height, 0, -1, off);
}

// The same when every expert fits one run: a walk over the heights instead of all pairs. Each butterfly adds the half
// before to the lanes on its right alone, so equal heights stay in ascending order.
static inline int64 short_offsets(int block, int groups, int64 height, int mask, int picks) {
    const int64 lane = LANES;
    int64       off  = 0;
    LOOP for (int h = 4; h <= 256; h <<= 1) {
        if (!(mask & (h >> 2))) continue;
        int64 all = 0, prior = 0;
        LOOP for (int j = 0; j < groups; ++j) {
            int64 t = EQ(count_v[j], h, h, 0);
            if (j == block) {
                LOOP for (int b = 1; b < 64; b <<= 1) {
                    const int64 peer = permute(t, b);
                    prior            = prior + EQ(lane & b, 0, 0, peer);
                    t                = t + peer;
                }
            } else {
                t = route24_sum64(t);
                if (j < block) prior = prior + t;
            }
            all = all + t;
        }
        off = off + GT((int64)h, height, all, EQ(height, h, prior, 0));
        if (h >= picks) break;
    }
    return EQ(height, 0, -1, off);
}

// Sum of (expert + 1) * (first row + 1) over the block, modulo 2^32: the head's layout_sum.
static inline int64 checksum(int64 off, int64 e) {
    int64 v = 0;
    LOOP for (int b = 0; b < 9; ++b) v = v + EQ((e + 1) & (1 << b), 0, 0, SHL(off + 1, b));
    return route24_sum64(v);
}

// 1 in every lane when one of the row's six weights is not finite.
static inline int64 row_is_broken(tensor weights, int r) {
    const int64 w      = VLD(weights, 0, r);
    int64       broken = EQ(w & 0x7f800000, 0x7f800000, 1, 0);
    broken             = GT(LANES, 5, 0, broken);
    broken             = broken | permute(broken, 1);
    broken             = broken | permute(broken, 2);
    return broken | permute(broken, 4);
}

// One histogram of the row's six picks.
static inline void count_row(tensor ids, int r, int world, int rank) {
    const int64 lane = LANES;
    UNROLL_PICKS for (int k = 0; k < ROUTE24_TOP_K; ++k) {
        const int e = route24_owner(LD(ids, k, r), world, rank);
        if (e >= 0) {
            const int j = e >> 6;
            count_v[j]  = count_v[j] + EQ(lane, e & 63, 1, 0);
        }
    }
}

// The plan's lines and the sums of one block of 64 experts; its first member writes them.
static inline void write_block(tensor last, tensor plan, tensor work, int x, int64 n, int64 height, int64 off) {
    const int64 lane   = LANES;
    const int64 active = GT(n, 0, 1, 0);
    const int64 kept   = EQ(VLD(last, x, 0), 0, 0, active);
    VST(last, x, 0, active);
    VST(plan, x, 1, n);
    VST(plan, x, 2, off);
    VST(plan, x, 3, 1 - active);
    VST(plan, x, 4, active + kept + kept);
    VST(work, x, ROUTE24_PAD, height);
    int64 meta = route24_sum64(height);
    meta       = EQ(lane, 1, route24_sum64(n), meta);
    meta       = EQ(lane, 2, route24_sum64(active), meta);
    meta       = EQ(lane, 3, route24_sum64(kept), meta);
    meta       = EQ(lane, 4, checksum(off, lane + x), meta);
    VST(work, x, ROUTE24_SUM, meta);
}

// Member p counts the rows of all members (FUSED), its own (HIST) or adds the counts up (PREFIX); with the totals it
// writes the first packed rows of `groups` members for its block of experts.
static inline void build(tensor ids, tensor weights, tensor last, tensor plan, tensor work, int rows, int world, int rank,
                         int mask, int stage, int p, int groups) {
    const int block = groups == 2 ? (p & 1) : p - (p >= 18 ? 18 : p >= 12 ? 12 : p >= 6 ? 6 : 0);
    const int x     = 64 * block;
    const int q0    = p - block;  // the first of the `groups` members this one writes for
    int64     bad = 0, first = ROUTE24_MAX_BUCKET;
    LOOP for (int j = 0; j < groups; ++j) count_v[j] = 0;
    const int begin = stage == ROUTE24_HIST ? p : 0;
    const int end   = stage == ROUTE24_HIST ? p + 1 : ROUTE24_MEMBERS;
    LOOP for (int q = begin; q < end; ++q) {
        if (stage != ROUTE24_HIST && q >= q0 && q < q0 + groups) before_v[q - q0] = count_v[block];
        if (stage == ROUTE24_PREFIX) {
            LOOP for (int j = 0; j < groups; ++j) count_v[j] = count_v[j] + VLD(work, 64 * j, q);
            continue;
        }
        const int stop = route24_cut(rows, q + 1);
        LOOP for (int r = route24_cut(rows, q); r < stop; ++r) {
            if (q == p) {
                const int64 broken = row_is_broken(weights, r);
                first              = EQ(broken, 1, MINV(first, r), first);
                bad                = bad + broken;
            }
            count_row(ids, r, world, rank);
        }
    }
    if (stage != ROUTE24_PREFIX) PUT_N(work, p, ROUTE24_BAD, 1, SHL(first, 12) + bad);
    if (stage == ROUTE24_HIST) {
        LOOP for (int j = 0; j < groups; ++j) VST(work, 64 * j, p, count_v[j]);
        return;
    }
    const int64 n = count_v[block];
    LOOP for (int j = 0; j < groups; ++j) count_v[j] = padded(count_v[j], mask);
    const int64 height = count_v[block];
    const int   picks  = rows * ROUTE24_TOP_K;
    const int   one    = (mask & 64)   ? 256
                         : (mask & 32) ? 128
                         : (mask & 16) ? 64
                         : (mask & 8)  ? 32
                         : (mask & 4)  ? 16
                         : (mask & 2)  ? 8
                                       : 4;
    const int64 off    = picks <= one ? short_offsets(block, groups, height, mask, picks) : offsets(block, groups, height);
    LOOP for (int j = 0; j < groups; ++j) VST(work, x, ROUTE24_CURSOR + q0 + j, off + before_v[j]);
    if (q0 == 0) write_block(last, plan, work, x, n, height, off);
}

void ROUTE24_ENTRY(tensor ids, tensor weights, tensor last, tensor plan, tensor tok, tensor rw, tensor exp, tensor slot,
                   tensor work, int rows, int top_k, int ne, int rank, int world, int cap, int mask, int seq, int stage) {
    const int5 lo   = get_index_space_offset();
    const int5 size = get_index_space_size();
    (void)seq;
    if (!route24_box_ok(lo, size) || stage < ROUTE24_HIST || stage > ROUTE24_FUSED) return;
    if (!route24_accepts(ids, weights, last, plan, tok, rw, exp, slot, work, rows, top_k, ne, rank, world, cap, mask)) return;
    const int groups = world == 1 ? 6 : 2;
    LOOP for (int p = lo[0]; p < lo[0] + size[0]; ++p)
        build(ids, weights, last, plan, work, rows, world, rank, mask, stage, p, groups);
    cache_flush(0);
}
