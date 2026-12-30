// SPDX-License-Identifier: Apache-2.0
// What both halves of the 24 engine expert router share (core_moe_route_24tpc_part1.c, core_moe_route_24tpc_part2.c).
// One kernel with every stage is past the 64 KB of code one Gaudi 2 TPC launch may have, so it is two: part 1 counts and
// plans, part 2 packs the rows. The numbers travel between them in the `work` table alone.
//
//   few rows    part 1 FUSED -> part 2 PACK
//   many rows   part 1 HIST -> part 1 PREFIX -> part 2 PACK      each arrow a wait for all 24 members
//
// Index space [24], one member a box. The first eight tensors and eight values are those of the "MRB1" contract
// (engine/include/banz/core/chain/route_bucket.hpp); the ninth of each is the router's own: the table and the stage.
//
//   0 ids     i32 [6, bucket]  picks, -1 or a foreign expert is skipped      in
//   1 weights i32 [6, bucket]  bits of their f32 weights, copied as they are in
//   2 last    i32 [line]       nonzero: the expert had rows the last time    in, out (part 1)
//   3 plan    i32 [line, 5]    head, counts, row_off, skip, keep             out (lines 1..4 part 1, head part 2)
//   4 tok     i32 [cap]        row of the packed row, -1 in the pads         out (part 2)
//   5 rw      i32 [cap]        the bits of its weight, 0 in the pads         out (part 2)
//   6 exp     i32 [cap]        its expert, -1 in the pads                    out (part 2)
//   7 slot    i32 [6, bucket]  packed row of the pick, -1 without one        out (part 2)
//   8 work    i32 [line, 51]   between the stages, on a 256 byte boundary
//   values: rows, top_k, ne, rank, world, cap, mask, seq, stage
//
// `work`: lines 0..23 counts of a member's rows (HIST) | 24..47 the first packed row of member and expert | 48 padded
// height of the expert | 49 sums for the head | 50 weights that are not finite, one word a member.
// BANZ_ROUTE24_HOST_SIM: the host test brings its own LD, VLD, permute and the rest and runs the same lines.
#ifndef BANZ_CORE_MOE_ROUTE_24TPC_H
#define BANZ_CORE_MOE_ROUTE_24TPC_H

#ifndef BANZ_ROUTE24_HOST_SIM
#define LOOP _Pragma("clang loop unroll(disable)")
#define UNROLL_PICKS _Pragma("clang loop unroll(full)")
#define AT(x, y) ((int5){(x), (y), 0, 0, 0})
#define LD(t, x, y) s_i32_ld_g(gen_addr(AT(x, y), t))
#define ST(t, x, y, v) s_i32_st_g(gen_addr(AT(x, y), t), (v))
#define VLD(t, x, y) v_i32_ld_tnsr_b(AT(x, y), t)
#define VST(t, x, y, v) v_i32_st_tnsr(AT(x, y), t, (v), 0)
#define PUT_N(t, x, y, n, v) v_i32_st_tnsr_partial(AT(x, y), t, (int64)(v), (char)((n) - 1), 0, 0)
#define LANES ((int64)read_lane_id_4b_b())
#define EQ(a, b, c, d) v_i32_sel_eq_i32_b((a), (b), (c), (d))
#define GT(a, b, c, d) v_i32_sel_grt_i32_b((a), (b), (c), (d))
#define MINV(a, b) v_i32_min_b((a), (b))
#define SHL(a, n) v_i32_shl_b((a), (n))
#define SHR(a, n) v_i32_shr_b((a), (n))
#define ADD_MOD(a, b) ((int64)v_u32_add_b((uint64)(a), (uint64)(b)))
#define ROUTE24_ENTRY main
#define LOCAL __local__
#define ROUTE24_SWAP_GROUPS                                                                                                 \
    (SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)

// Lane i of the answer is lane i ^ bit of x; bit is any number below 8, or 8, 16 or 32.
static inline int64 permute(int64 x, int bit) {
    if (bit < 8) {
        const uint64   i = read_lane_id_4b_b();
        const uchar256 m =
            (uchar256)((0x80u | ((i & 8u) << 2u) | ((i & 7u) ^ (unsigned int)bit)) * 0x01010101u);
        return v_i32_shuffle_b(x, m, 0, 0);
    }
    if (bit == 8) return v_i32_mov_group_b(x, 0xffffffffu, ROUTE24_SWAP_GROUPS, 0);
    if (bit == 16) return v_i32_mov_dual_group_all_b(x, 0xffffffffu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
    return v_i32_mov_dual_group_all_b(x, 0xffffffffu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
}
#endif  // BANZ_ROUTE24_HOST_SIM

enum {
    ROUTE24_HIST = 0,    // part 1
    ROUTE24_PREFIX = 1,  // part 1
    ROUTE24_FUSED = 2,   // part 1
    ROUTE24_PACK = 3,    // part 2
    ROUTE24_MEMBERS = 24,
    ROUTE24_TOP_K = 6,
    ROUTE24_MAX_BUCKET = 2048,
    ROUTE24_CURSOR = 24,  // lines of `work`
    ROUTE24_PAD = 48,
    ROUTE24_SUM = 49,
    ROUTE24_BAD = 50,
    ROUTE24_WORK_LINES = 51
};
#define ROUTE24_MAGIC 0x4D524231u  // "MRB1"

// First row of member p: floor(rows * p / 24), exact through 49152.
static inline int route24_cut(int rows, int p) { return (int)(((unsigned int)(rows * p) * 43691u) >> 20); }

// This card's number of expert `id`, -1 when another card has it or there is none.
static inline int route24_owner(int id, int world, int rank) {
    if ((unsigned int)id >= 384u) return -1;
    if (world == 1) return id;
    return (id & 3) == rank ? id >> 2 : -1;
}

// Every lane holds the sum of all 64, modulo 2^32.
static inline int64 route24_sum64(int64 v) {
    LOOP for (int bit = 1; bit < 64; bit <<= 1) v = ADD_MOD(v, permute(v, bit));
    return v;
}

// The descriptors a stage takes: dense, sizes of the contract. Else no member writes a word; the host refuses the same
// asks before it sends them.
static inline int route24_accepts(tensor ids, tensor weights, tensor last, tensor plan, tensor tok, tensor rw, tensor exp,
                                  tensor slot, tensor work, int rows, int top_k, int ne, int rank, int world, int cap,
                                  int mask) {
    const unsigned int bucket = get_dim_size(ids, 1);
    const unsigned int line   = world == 1 ? 384u : 128u;
    if (rows < 0 || !bucket || bucket > (unsigned int)ROUTE24_MAX_BUCKET || (unsigned int)rows > bucket) return 0;
    if (top_k != ROUTE24_TOP_K || !((world == 1 && ne == 384) || (world == 4 && ne == 96))) return 0;
    if (rank < 0 || rank >= world || mask < 1 || mask > 127 || cap < 0) return 0;
    if (get_dim_size(ids, 0) != 6u || get_dim_size(weights, 0) != 6u || get_dim_size(weights, 1) < bucket) return 0;
    if (get_dim_size(slot, 0) != 6u || get_dim_size(slot, 1) < bucket) return 0;
    if (get_dim_size(tok, 0) < (unsigned int)cap || get_dim_size(rw, 0) < (unsigned int)cap) return 0;
    if (get_dim_size(exp, 0) < (unsigned int)cap) return 0;
    if (get_dim_size(plan, 0) != line || get_dim_size(plan, 1) < 5u || get_dim_size(last, 0) < line) return 0;
    return get_dim_size(work, 0) >= line && get_dim_size(work, 1) >= (unsigned int)ROUTE24_WORK_LINES;
}

// Members [offset, offset + size) of the 24 and nothing in the other directions.
static inline int route24_box_ok(int5 lo, int5 size) {
    if (lo[1] || lo[2] || lo[3] || lo[4] || lo[0] < 0 || lo[0] >= ROUTE24_MEMBERS) return 0;
    if (size[1] != 1 || size[2] != 1 || size[3] != 1 || size[4] != 1) return 0;
    return size[0] >= 1 && size[0] <= ROUTE24_MEMBERS - lo[0];
}

#endif  // BANZ_CORE_MOE_ROUTE_24TPC_H
